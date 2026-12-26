"""LichtFeld Python control module for Gaussian splatting"""

from collections.abc import Callable, Sequence
import enum
from typing import Annotated, TypeAlias, overload

from numpy.typing import NDArray
import typing_extensions

from . import (
    animation as animation,
    app as app,
    build_info as build_info,
    capture as capture,
    diagnostics as diagnostics,
    io as io,
    keymap as keymap,
    log as log,
    mcp as mcp,
    media as media,
    mesh as mesh,
    nn as nn,
    nodes as nodes,
    ops as ops,
    packages as packages,
    pipeline as pipeline,
    plugins as plugins,
    scene as scene,
    scripts as scripts,
    selection as selection,
    shaders as shaders,
    slam as slam,
    ui as ui,
    undo as undo
)
from .scene import (
    cancel_collision as cancel_collision,
    export_collision as export_collision,
    generate_collision as generate_collision,
    get_collision_state as get_collision_state,
    set_walk_settings as set_walk_settings
)


class Error(RuntimeError):
    """
    Base class for every typed LichtFeld error crossing the Python boundary. Derives RuntimeError for backward compatibility. Carries .code, .domain, .user_message, .operation_id, .retryable, .details, and .context. Presentation fields .message_key and .message_details are included when provided.
    """

class InvalidArgumentError(Error, ValueError):
    """Raised for InvalidArgument / BoundsViolation errors."""

class NotFoundError(Error, FileNotFoundError):
    """Raised for NotFound errors; also a FileNotFoundError."""

class CancelledError(Error):
    """Raised when an operation was cancelled."""

class ResourceError(Error):
    """
    Raised for ResourceExhausted errors (memory/disk/queue). Carries .requested_bytes / .available_bytes (int or None).
    """

class RenderMode(enum.Enum):
    SPLATS = 0

    POINTS = 1

    RINGS = 2

    CENTERS = 3

class OperatorResult(enum.Enum):
    FINISHED = 0

    CANCELLED = 1

    RUNNING = 2

class ProjectOpenOutcome(enum.Enum):
    OPENED = 0

    DEFERRED = 2

    RECOVERY_PROMPT_PENDING = 1

class Hook(enum.Enum):
    training_start = 0

    iteration_start = 1

    pre_optimizer_step = 2

    post_step = 3

    training_end = 4

    save_start = 5

    save_end = 6

class ControlSession:
    def __init__(self) -> None: ...

    def on_training_start(self, arg: Callable, /) -> None:
        """Register training start callback"""

    def on_iteration_start(self, arg: Callable, /) -> None:
        """Register iteration start callback"""

    def on_pre_optimizer_step(self, arg: Callable, /) -> None:
        """Register pre-optimizer callback"""

    def on_post_step(self, arg: Callable, /) -> None:
        """Register post-step callback"""

    def on_training_end(self, arg: Callable, /) -> None:
        """Register training end callback"""

    def on_save_start(self, arg: Callable, /) -> None:
        """
        Register a callback called for each project file the trainer saves, before that save's on_save_end; it receives the save's dict
        """

    def on_save_end(self, arg: Callable, /) -> None:
        """
        Register a callback called once a project file is written, or failed; it receives the save's dict
        """

    def clear(self) -> None:
        """Unregister all callbacks"""

class ScopedHandler:
    def __init__(self) -> None: ...

    def on_training_start(self, callback: Callable) -> None:
        """Register training start callback"""

    def on_iteration_start(self, callback: Callable) -> None:
        """Register iteration start callback"""

    def on_pre_optimizer_step(self, callback: Callable) -> None:
        """Register pre-optimizer callback"""

    def on_post_step(self, callback: Callable) -> None:
        """Register post-step callback"""

    def on_training_end(self, callback: Callable) -> None:
        """Register training end callback"""

    def on_save_start(self, callback: Callable) -> None:
        """Register save start callback"""

    def on_save_end(self, callback: Callable) -> None:
        """Register save end callback"""

    def clear(self) -> None:
        """Unregister all callbacks"""

class Context:
    def __init__(self) -> None: ...

    @property
    def iteration(self) -> int:
        """Current iteration count"""

    @property
    def max_iterations(self) -> int:
        """Maximum iteration count"""

    @property
    def loss(self) -> float:
        """Current training loss value"""

    @property
    def num_gaussians(self) -> int:
        """Number of Gaussians in the model"""

    @property
    def is_refining(self) -> bool:
        """Whether training is in refinement phase"""

    @property
    def is_training(self) -> bool:
        """Whether training is currently running"""

    @property
    def is_paused(self) -> bool:
        """Whether training is paused"""

    @property
    def phase(self) -> str:
        """Current training phase name"""

    @property
    def strategy(self) -> str:
        """Active training strategy name"""

    def refresh(self) -> None:
        """Update cached snapshot from current state"""

class Gaussians:
    def __init__(self) -> None: ...

    @property
    def count(self) -> int:
        """Total number of Gaussians"""

    @property
    def sh_degree(self) -> int:
        """Current active SH degree"""

    @property
    def max_sh_degree(self) -> int:
        """Maximum SH degree"""

class Optimizer:
    def __init__(self) -> None: ...

    def scale_lr(self, factor: float) -> None:
        """Scale learning rate by factor"""

    def set_lr(self, value: float) -> None:
        """Set learning rate"""

    def get_lr(self) -> float:
        """Get current learning rate"""

class Model:
    def __init__(self) -> None: ...

    def clamp(self, attr: str, min: float | None = None, max: float | None = None) -> None:
        """Clamp attribute values"""

    def scale(self, attr: str, factor: float) -> None:
        """Scale attribute by factor"""

    def set(self, attr: str, value: float) -> None:
        """Set attribute value"""

class Session:
    def __init__(self) -> None: ...

    def optimizer(self) -> Optimizer:
        """Get optimizer view"""

    def model(self) -> Model:
        """Get model view"""

    def pause(self) -> None:
        """Pause training"""

    def resume(self) -> None:
        """Resume training"""

    def request_stop(self) -> None:
        """Request training stop"""

def context() -> Context:
    """Get current training context"""

def gaussians() -> Gaussians:
    """Get Gaussians info"""

def session() -> Session:
    """Get training session"""

def trainer_state() -> str:
    """Get trainer state"""

def trainer_saving_model() -> bool:
    """Whether the terminal stop/completion model save is in progress"""

def finish_reason() -> str | None:
    """Get finish reason if training finished"""

def trainer_error() -> str | None:
    """Get trainer error message"""

def trainer_error_key() -> str | None:
    """Get the optional localization key for the trainer error message"""

def prepare_training_from_scene() -> None:
    """Initialize trainer from existing scene cameras and point cloud"""

def start_training() -> None:
    """
    Start training with current parameters. Returns after dispatch on the viewer thread; other callers wait for initialization. Asynchronous failures are reported through training state.
    """

def training_start_overwrite_conflict() -> int | None:
    """Return the blocking training-start overwrite conflict, if any"""

def pause_training() -> None:
    """Pause the current training run"""

def resume_training() -> None:
    """Resume a paused training run"""

def project_training_session_state() -> dict:
    """Return the stored training-session restore state for the open project"""

def restore_training_session(then_start: bool = False) -> None:
    """Hydrate the stored training session on demand"""

def training_get_state() -> dict:
    """
    Return the live trainer state, or the stored session when the trainer is not hydrated
    """

def stop_training() -> None:
    """Stop the current training run"""

def reset_training() -> None:
    """Reset training state to initial"""

def is_training_active() -> bool:
    """Whether training is starting, running, or paused"""

def new_project(discard_changes: bool = False, stop_training: bool = False) -> None:
    """Clear all project state and start a new project"""

def project_create(path: str, discard_changes: bool = False, stop_training: bool = False, overwrite: bool = False) -> bool:
    """Create and bind a new .licht project at path"""

def project_create_pending() -> bool:
    """Whether a stop-then-create is queued and has not bound yet"""

def project_embed_dataset() -> None:
    """Embed the active project's external dataset verbatim"""

def project_save(wait: bool = False, regenerate_preview: bool = True) -> bool:
    """Save the active .licht project, prompting for a path when needed"""

def project_save_as(path: str = '', wait: bool = False) -> bool:
    """Save the active project to a new .licht path"""

def project_save_as_for_training_start(path: str = '', wait: bool = False) -> bool:
    """Save a clean project for a new training run"""

def project_get_license() -> dict | None:
    """Return the license metadata for the active project, or None"""

def project_set_license(identifier: str, notice: str = '') -> None:
    """Set the license metadata for the active project"""

def project_clear_license() -> None:
    """Clear the license metadata for the active project"""

def project_set_preview(png_bytes: bytes, wait: bool = False, path: str = '', project_uuid: str = '') -> bool:
    """Write a thumbnail onto the active project without saving unsaved edits"""

def project_poll_write() -> dict:
    """Return the active .licht project write state"""

def project_open(path: str = '', discard_changes: bool = False, stop_training: bool = False, keep_asset_manager_open: bool = False) -> ProjectOpenOutcome:
    """Open a .licht project"""

def project_compact() -> None:
    """Compact the active .licht project in the background"""

def project_cancel_cleanup() -> None: ...

def project_clean(destination: str = '', expected_commit: str = '') -> bool:
    """
    Clean the active saved project in the background, preserving its current resume point
    """

def project_write_training_copy(destination: str, progress: object | None = None, cancel: object | None = None) -> io.DatasetEmbedResult:
    """
    Write a new untrained project from the pending parameters with the loaded dataset embedded; it blocks, so call it off the UI thread
    """

def project_is_dirty() -> bool:
    """Return whether the active project has unsaved chapters"""

def project_has_path() -> bool:
    """Return whether the active project has a bound .licht path"""

def project_is_blank() -> bool:
    """
    Return whether the active project is a clean, empty bound .licht project
    """

def project_path() -> str | None:
    """Return the active project's bound .licht path, or None"""

def project_uuid() -> str | None:
    """Return the active project UUID (kept across saves), or None"""

def project_can_embed_dataset() -> bool:
    """Return whether the active project can embed its external dataset"""

def project_recent_files() -> list[str]:
    """Return the most-recently-used .licht project paths"""

def project_clear_recent_files() -> None:
    """Clear the most-recently-used .licht project list"""

def project_remove_recent_file(path: str) -> None:
    """Remove one path from the most-recently-used .licht project list"""

def project_autosave_recovery_disposition(path: str) -> str:
    """
    Return autosave recovery disposition for a .licht master path ("none", "offer", "stale_deleted", "invalid", "ambiguous", "busy", "unavailable")
    """

def project_reopen_last_enabled() -> bool:
    """Return whether the last project is reopened at startup"""

def project_set_reopen_last(enabled: bool) -> None:
    """Enable or disable reopening the last project at startup"""

def project_auto_save_on_close_enabled() -> bool:
    """Return whether dirty projects are saved automatically on close"""

def project_set_auto_save_on_close(enabled: bool) -> None:
    """Enable or disable automatic project save on close"""

def project_embed_dataset_by_default_enabled() -> bool: ...

def project_set_embed_dataset_by_default(enabled: bool) -> None:
    """Set whether new projects copy datasets into the project by default"""

def project_autosave_interval_seconds() -> int:
    """Return the timed project autosave interval in seconds"""

def project_set_autosave_interval_seconds(seconds: int) -> None:
    """
    Set the timed project autosave interval in seconds; zero disables the timer trigger
    """

def clear_scene() -> None:
    """Remove all nodes from the scene"""

def switch_to_edit_mode() -> None:
    """Switch from training to edit mode"""

def apple_reframe_available() -> bool:
    """Whether Apple photo reconstruction is ready on this Mac"""

def load_file(path: str, is_dataset: bool = False, output_path: str = '', init_path: str = '', centralize_dataset: str = 'off', max_width: int | None = None, apply_auto_crop: bool = False, min_track_length: int | None = None, stop_training: bool = False, discard_changes: bool = False, replace: bool = False, images_folder: str = '', temporal_capture: bool = False, preserve_view: bool = False) -> None:
    """
    Load a file (PLY, checkpoint) or dataset into the scene. preserve_view applies to dataset imports.
    """

def load_files(paths: Sequence[str], stop_training: bool = False, discard_changes: bool = False, replace: bool = False, _user_batch: bool = False) -> None:
    """Import splat and mesh files as one ordered batch."""

def load_config_file(path: str) -> None:
    """Load a JSON configuration file."""

def load_checkpoint_for_training(checkpoint_path: str, dataset_path: str, output_path: str) -> None:
    """
    Load a checkpoint for training with specified dataset and output paths.
    """

def request_exit() -> None:
    """Request application exit (shows confirmation if needed)."""

def save_and_exit() -> None:
    """Save the named project explicitly and exit after the save succeeds."""

def save_as_and_exit() -> None:
    """
    Choose a project path, save explicitly, and exit after the save succeeds.
    """

def stop_save_and_exit() -> None:
    """Stop training if needed, save the project explicitly, then exit."""

def cancel_exit() -> None:
    """Cancel the pending application exit."""

def force_exit() -> None:
    """Explicitly discard unsaved changes and exit."""

def load_gallery_scene(nodes: list, name: str, hidden: bool = False) -> None:
    """
    Load verified gallery nodes on the managed import worker, then attach a complete group. Nodes contain path, affine transform and shDegree. A failed or canceled batch adds no group.
    """

def prepare_gallery_scene(path: str, payload_format: str = 'ply', sog_version: int = 3) -> None:
    """
    Publish visible splats and appearance into a fresh native .licht file. The selected PLY, SOG, SSOG or SPZ v4 data and HDR assets are embedded; training and editor state are excluded.
    """

def prepare_gallery_project(source_path: str, destination: str, payload_format: str = 'sog', expected_commit_uuid: str = '', sog_version: int = 3) -> None:
    """
    Prepare a saved .licht project on the managed export worker without opening it in the editor. Destination must be a fresh staging directory. Poll ui.get_export_state() for progress, errors and commit_uuid.
    """

def export_scene(format: int, path: str, node_names: Sequence[str], sh_degree: int, rad_flip_y: bool = False, rad_streamable: bool = True, spz_version: int = 4, include_provenance: bool = True, *, apply_modifiers: bool = True, lod_levels: int = 4, lod_ratio: float = 0.5, chunk_count_k: int = 512, chunk_extent: float = 16.0, chunk_min_k: int = 8, kmeans_iterations: int = 10, output_fps: float | None = None, motion_tolerance: float | None = None, opacity_tolerance: float | None = None, sog_version: int = 3) -> None:
    """
    Export scene nodes to file or directory. Format: 0=PLY, 1=SOG, 2=SPZ, 3=HTML, 4=USD, 5=USDZ NuRec, 6=RAD, 7=COLMAP, 8=SSOG, 13=GLB, 14=TRiGS, 15=ASOG, 16=Voxel Schematic. For SSOG, path names a .ssog bundle or directory; lod_levels, lod_ratio, chunk_count_k, chunk_extent, chunk_min_k and kmeans_iterations control its LODs and chunks. sog_version is 2 (legacy) or 3 (default) and applies to SOG and SSOG. spz_version is 3 (legacy gzip) or 4 (zstd, default) and is only used for SPZ. include_provenance (default true) writes a full provenance stamp into the format metadata slot; when false, a minimal build stamp is still embedded. apply_modifiers (default true) exports the evaluated Node Editor result; false exports the stored payload. Ignored for COLMAP and SPZ v3. output_fps supplies a frame rate for temporal ASOG or TRiGS export when absent from the source. motion_tolerance sets the maximum sampled position error in scene units. opacity_tolerance accepts the maximum per-Gaussian alpha error from a cutoff change for ASOG or PLY.
    """

def save_config_file(path: str) -> None:
    """Save current training configuration to a JSON file."""

def has_trainer() -> bool:
    """Check if a trainer instance exists"""

def loss_buffer() -> list[float]:
    """Get the recent loss history as a list of floats"""

def push_loss_to_element(arg0: ui.rml.RmlElement, arg1: Sequence[float], /) -> tuple:
    """Push loss data to a loss-graph element, returns (data_min, data_max)"""

def psnr_buffer() -> list[float]:
    """Get the recent PSNR history as a list of floats"""

def push_psnr_to_element(arg0: ui.rml.RmlElement, arg1: Sequence[float], /) -> tuple:
    """Push PSNR data to a psnr-graph element, returns (data_min, data_max)"""

def trainer_elapsed_seconds() -> float:
    """Get elapsed training time in seconds"""

def trainer_eta_seconds() -> float:
    """Get estimated remaining time in seconds (-1 if unavailable)"""

def trainer_strategy_type() -> str:
    """Get training strategy type (mcmc, default, etc.)"""

def trainer_is_gut_enabled() -> bool:
    """Check if GUT is enabled"""

def trainer_max_gaussians() -> int:
    """Get maximum number of gaussians"""

def trainer_densification_vram() -> dict | None:
    """
    Gaussians that fit in VRAM and the VRAM each new one takes, as of the last refine (None before the first)
    """

def trainer_num_splats() -> int:
    """Get current number of splats"""

def trainer_current_iteration() -> int:
    """Get current iteration"""

def trainer_total_iterations() -> int:
    """Get total iterations"""

def trainer_current_loss() -> float:
    """Get current loss"""

def set_vram_profiler_enabled(enabled: bool) -> None:
    """Enable or disable the live VRAM diagnostics profiler"""

def get_vram_profiler_enabled() -> bool:
    """Return whether the live VRAM diagnostics profiler is enabled"""

def vram_owner_breakdown() -> dict:
    """Return a sampled process VRAM breakdown by owner category"""

def set_node_visibility(name: str, visible: bool) -> None:
    """Set visibility of a scene node by name"""

def set_camera_training_enabled(name: str, enabled: bool) -> None:
    """Enable or disable a camera for training by name"""

def set_camera_training_flags(flags: Sequence[tuple[str, bool]]) -> None:
    """Enable or disable multiple cameras for training in a single batch"""

def remove_disabled_cameras(camera_group_id: int) -> int:
    """Remove disabled direct camera children and return their count"""

def camera_selection_start(operation: str, camera_group_id: int, percentage: float = 25.0, every_n: int = 2, overlap: float = 65.0, coverage: float = 40.0, cropbox_id: int = 0, sharpness_threshold: float = 10.0) -> dict:
    """
    Start a cancellable camera-group selection job. Blurry selects enabled cameras visually without changing training flags; other operations update training selection on completion.
    """

def camera_selection_status() -> dict:
    """Return the camera-selection job status without changing the scene."""

def camera_selection_cancel() -> bool:
    """
    Request cancellation. Returns true only when a running job accepted the request.
    """

def remove_node(name: str, keep_children: bool = False) -> None:
    """Remove a scene node by name"""

def select_node(name: str) -> None:
    """Select a scene node by name"""

def add_to_selection(name: str) -> None:
    """Add a node to the current selection"""

def select_nodes(names: Sequence[str]) -> None:
    """Select multiple nodes at once"""

def deselect_all() -> None:
    """Deselect all scene nodes"""

def reparent_node(name: str, new_parent: str) -> None:
    """Move a node under a new parent node"""

def rename_node(old_name: str, new_name: str) -> None:
    """Rename a scene node"""

def add_group(name: str, parent: str = '') -> None:
    """Add a group node to the scene"""

def get_selected_node_transform() -> list[float] | None:
    """Get transform matrix (16 floats, column-major) of selected node"""

def set_selected_node_transform(matrix: Sequence[float]) -> None:
    """Set transform matrix (16 floats, column-major) of selected node"""

def get_selection_center() -> list[float] | None:
    """Get center of current selection (local space)"""

def get_selection_visualizer_world_center() -> list[float] | None:
    """Get center of current selection in visualizer-world space"""

def get_selection_world_center() -> list[float] | None:
    """
    Deprecated: get center of current selection in legacy data-world space; use get_selection_visualizer_world_center()
    """

def has_scene() -> bool:
    """Check if a scene is loaded"""

def has_selection() -> bool:
    """Check if a node is selected"""

def get_selected_node_names() -> list[str]:
    """Get names of all selected nodes"""

def get_selected_node_name() -> str:
    """Get name of primary selected node"""

def can_transform_selection() -> bool:
    """Check if selected node can be transformed"""

def get_num_gaussians() -> int:
    """Get number of active gaussians in scene"""

def get_node_transform(name: str) -> list[float] | None:
    """Get node transform matrix (16 floats, column-major)"""

def get_node_source_path(name: str) -> str | None:
    """Get original source path for a node if available"""

def get_colmap_export_info() -> tuple[str, str] | None:
    """
    Get the source sparse folder and COLMAP extension, or None when unavailable. The folder is empty for in-memory SLAM.
    """

def get_colmap_sparse_source_path() -> str | None:
    """Get the loaded dataset's COLMAP sparse metadata folder if available"""

def get_node_visualizer_world_transform(name: str) -> list[float] | None:
    """Get node visualizer-world transform matrix (16 floats, column-major)"""

def commit_node_transforms(node_names: Sequence[str], old_transforms: Sequence[Sequence[float]]) -> None:
    """
    Record a completed preview edit as one undo step using its original local transforms
    """

def set_node_transform(name: str, matrix: Sequence[float], *, record_history: bool = True) -> None:
    """
    Set node transform matrix (16 floats, column-major). Disable record_history for previews committed with commit_node_transforms.
    """

def set_node_visualizer_world_transform(name: str, matrix: Sequence[float], *, record_history: bool = True) -> None:
    """
    Set node visualizer-world transform matrix (16 floats, column-major). Disable record_history for previews committed with commit_node_transforms.
    """

def bake_selected_node_transforms() -> int:
    """
    Bake selected SPLAT, POINTCLOUD, and MESH node transforms into their payloads
    """

def capture_selection_transforms() -> dict:
    """Capture transforms of all selected nodes"""

def decompose_transform(matrix: Sequence[float]) -> dict:
    """Decompose transform into translation, rotation, scale"""

def compose_transform(translation: Sequence[float], euler_deg: Sequence[float], scale: Sequence[float]) -> list[float]:
    """
    Compose transform matrix from translation, euler angles (degrees), and scale
    """

def load_icon(name: str) -> int:
    """
    Load an icon texture from assets/icon/{name}.png, returns UI texture ID
    """

def free_icon(texture_id: int) -> None:
    """Free an icon texture"""

def reset_camera() -> None:
    """Reset the active view's camera."""

def set_vr_active(active: bool) -> None:
    """
    Enter or exit VR viewing; raises RuntimeError with the VR status when VR is unavailable
    """

def detect_vr() -> None:
    """Look again for a VR headset that was connected after startup"""

def recenter_vr() -> None:
    """Put the VR view back at the desktop camera"""

def focus_selection() -> bool:
    """Frame the selection or the whole scene in the active view."""

def go_home() -> None:
    """Move the active viewport to its home view"""

def set_home() -> None:
    """Make the active viewport's current view its home view"""

def reset_home() -> None:
    """
    Restore the default home view of the active viewport and move the camera there
    """

def get_camera_navigation_mode() -> str:
    """
    Get the active camera navigation mode ('orbit', 'trackball', 'fpv', or 'drone')
    """

def set_camera_navigation_mode(mode: str) -> None:
    """Set the active camera navigation mode"""

def get_new_project_navigation_up_axis() -> str:
    """Get the navigation vertical used only for new projects"""

def get_new_project_align_grid() -> bool:
    """
    Get whether new projects start with a grid perpendicular to their navigation vertical
    """

def set_new_project_navigation_defaults(axis: str, align_grid: bool) -> None:
    """Set new-project defaults without modifying the current project"""

def get_navigation_up_axis() -> str:
    """Get the project navigation vertical: legacy_y or data_z"""

def set_navigation_up_axis(axis: str, align_grid: bool = False) -> None:
    """
    Set the project navigation vertical without transforming scene data or camera poses; optionally align both panel grids
    """

def get_camera_view_snap_enabled() -> bool:
    """Check whether camera axis-view snapping is enabled"""

def set_camera_view_snap_enabled(enabled: bool) -> None:
    """Enable or disable camera axis-view snapping"""

def get_zoom_toward_cursor_enabled() -> bool:
    """Check whether camera zoom moves toward the point under the cursor"""

def set_zoom_toward_cursor_enabled(enabled: bool) -> None:
    """
    Enable or disable zooming toward the point under the cursor instead of the view center
    """

def file_associations_status() -> list:
    """
    Return whether LichtFeld Studio is registered as a handler for each known file extension (Windows only)
    """

def file_association_set(extension: str, enabled: bool) -> bool:
    """
    Register or unregister LichtFeld Studio as a handler for one file extension (Windows only)
    """

def toggle_fullscreen() -> None:
    """Toggle fullscreen mode"""

def is_fullscreen() -> bool:
    """Check if the window is in fullscreen mode"""

def get_graphics_capabilities() -> dict:
    """Return graphics capabilities used to gate rendering controls"""

def get_vulkan_capabilities() -> dict:
    """Deprecated alias for get_graphics_capabilities"""

def toggle_side_dock(side: str) -> None:
    """Toggle the left or right side dock."""

def toggle_ui() -> None:
    """Toggle UI overlay visibility"""

def toggle_vram_hud() -> None:
    """
    Toggle the VRAM diagnostics HUD overlay (requires vram profiler enabled)
    """

def toggle_perf_hud_expanded() -> None:
    """Toggle the performance HUD between its full and compact views"""

def is_perf_hud_visible() -> bool:
    """True when the performance HUD is currently shown"""

def toggle_split_viewport() -> None:
    """
    Open a second 3D viewport beside the one under the pointer, or close it again
    """

def get_render_mode() -> RenderMode:
    """Get current render mode (Splats, Points, Rings, Centers)"""

def set_render_mode(mode: RenderMode) -> None:
    """Set the render mode (Splats, Points, Rings, Centers)"""

def is_orthographic() -> bool:
    """Check if orthographic projection is active"""

def get_viewport_display_mode() -> str:
    """Get viewport display mode: rgb, depth, or normal"""

def set_viewport_display_mode(mode: str) -> None:
    """Set viewport display mode independently of the selector visibility"""

def get_render_mode_controls_open() -> bool:
    """Return whether the viewport render-mode selector is open."""

def set_render_mode_controls_open(open: bool) -> None:
    """Open or close the render-mode selector without changing the view"""

def get_depth_view() -> bool:
    """Check if depth-map view is active"""

def set_depth_view(enabled: bool) -> None:
    """Enable or disable depth-map view"""

def get_depth_view_range() -> tuple[float, float]:
    """Get depth-map visualization range: (near, far)"""

def set_depth_view_range(depth_min: float, depth_max: float) -> None:
    """Set depth-map visualization range"""

def get_depth_view_mode() -> str:
    """Get depth-map visualization mode: 'palette' or 'gray'"""

def set_depth_view_mode(mode: str) -> None:
    """Set depth-map visualization mode"""

def set_orthographic(ortho: bool, extent_world: float | None = None) -> None:
    """
    Enable or disable orthographic projection, optionally setting its vertical world extent
    """

def on_training_start(callback: Callable) -> Callable:
    """Decorator for training start handler"""

def on_iteration_start(callback: Callable) -> Callable:
    """Decorator for iteration start handler"""

def on_post_step(callback: Callable) -> Callable:
    """Decorator for post-step handler"""

def on_pre_optimizer_step(callback: Callable) -> Callable:
    """Decorator for pre-optimizer handler"""

def on_training_end(callback: Callable) -> Callable:
    """Decorator for training end handler"""

def on_save_start(callback: Callable) -> Callable:
    """
    Decorator for a handler called for each project file the trainer saves, before that save's on_save_end
    """

def on_save_end(callback: Callable) -> Callable:
    """
    Decorator for a handler called once a project file is written, or failed
    """

def tensor_backend_selftest(backend: str) -> None:
    """
    Allocate, dispatch a small corpus, read back, shut the backend down, and reinitialize
    """

class ReduceOp(enum.Enum):
    SUM = 0

    MEAN = 1

    MAX = 2

    MIN = 3

    PROD = 4

    ANY = 5

    ALL = 6

    STD = 7

    VAR = 8

    ARGMAX = 9

    ARGMIN = 10

    COUNT_NONZERO = 11

    NORM = 12

class Tensor:
    def __init__(self) -> None: ...

    @property
    def shape(self) -> tuple:
        """Tensor shape as tuple"""

    @property
    def ndim(self) -> int:
        """Number of dimensions"""

    @property
    def numel(self) -> int:
        """Total number of elements"""

    @property
    def device(self) -> str:
        """
        Device: 'cpu', 'cuda', 'vulkan' or 'metal' according to the tensor backend
        """

    @property
    def backend(self) -> str:
        """
        Backend: 'cpu' for CPU tensors, 'cuda', 'vulkan' or 'metal' for GPU tensors
        """

    @property
    def dtype(self) -> str:
        """Data type"""

    @property
    def is_contiguous(self) -> bool:
        """Whether memory is contiguous"""

    @property
    def is_cuda(self) -> bool:
        """Whether tensor is on CUDA"""

    def clone(self) -> Tensor:
        """Deep copy of tensor"""

    def cpu(self) -> Tensor:
        """Move tensor to CPU"""

    def cuda(self) -> Tensor:
        """Move tensor to CUDA"""

    def gpu(self) -> Tensor:
        """Move tensor to GPU"""

    def contiguous(self) -> Tensor:
        """Make tensor contiguous"""

    def sync(self) -> None:
        """Wait for GPU work on this tensor's backend"""

    def size(self, dim: int) -> int:
        """Size of dimension"""

    def item(self) -> float:
        """Extract scalar value"""

    def float_(self) -> float:
        """Extract as float"""

    def int_(self) -> int:
        """Extract as int"""

    def bool_(self) -> bool:
        """Extract as bool"""

    def numpy(self, copy: bool = True) -> object:
        """Convert to NumPy array"""

    def tolist(self) -> object:
        """Convert tensor to nested Python lists"""

    def count_nonzero(self) -> int:
        """Count non-zero elements"""

    @staticmethod
    def from_numpy(arr: Annotated[NDArray, dict(device='cpu')], copy: bool = True) -> Tensor:
        """Create tensor from NumPy array"""

    @staticmethod
    def zeros(shape: Sequence[int], device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create tensor filled with zeros"""

    @staticmethod
    def ones(shape: Sequence[int], device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create tensor filled with ones"""

    @staticmethod
    def full(shape: Sequence[int], value: float, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create tensor filled with value"""

    @overload
    @staticmethod
    def arange(end: int | float, *, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create 1D tensor with values from 0 to end"""

    @overload
    @staticmethod
    def arange(start: int | float, end: int | float, step: int | float = 1, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create 1D tensor with values from start to end"""

    @staticmethod
    def linspace(start: float, end: float, steps: int, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create 1D tensor with evenly spaced values"""

    @overload
    @staticmethod
    def eye(n: int, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create identity matrix"""

    @overload
    @staticmethod
    def eye(m: int, n: int, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create m x n matrix with ones on diagonal"""

    def __dlpack__(self, stream: object | None = None) -> typing_extensions.CapsuleType:
        """Export as DLPack capsule"""

    def __dlpack_device__(self) -> tuple:
        """Get DLPack device tuple"""

    @staticmethod
    def from_dlpack(obj: object) -> Tensor:
        """Create tensor from DLPack capsule or object"""

    def __getitem__(self, key: object | None) -> Tensor:
        """Get item/slice"""

    def __setitem__(self, key: object | None, value: object) -> None:
        """Set item/slice"""

    @overload
    def __add__(self, arg: Tensor, /) -> Tensor:
        """Add tensor"""

    @overload
    def __add__(self, arg: float, /) -> Tensor:
        """Add scalar"""

    def __radd__(self, arg: float, /) -> Tensor:
        """Reverse add scalar"""

    @overload
    def __iadd__(self, arg: Tensor, /) -> Tensor:
        """In-place add tensor"""

    @overload
    def __iadd__(self, arg: float, /) -> Tensor:
        """In-place add scalar"""

    @overload
    def __sub__(self, arg: Tensor, /) -> Tensor:
        """Subtract tensor"""

    @overload
    def __sub__(self, arg: float, /) -> Tensor:
        """Subtract scalar"""

    def __rsub__(self, arg: float, /) -> Tensor:
        """Reverse subtract scalar"""

    @overload
    def __isub__(self, arg: Tensor, /) -> Tensor:
        """In-place subtract tensor"""

    @overload
    def __isub__(self, arg: float, /) -> Tensor:
        """In-place subtract scalar"""

    @overload
    def __mul__(self, arg: Tensor, /) -> Tensor:
        """Multiply tensor"""

    @overload
    def __mul__(self, arg: float, /) -> Tensor:
        """Multiply scalar"""

    def __rmul__(self, arg: float, /) -> Tensor:
        """Reverse multiply scalar"""

    @overload
    def __imul__(self, arg: Tensor, /) -> Tensor:
        """In-place multiply tensor"""

    @overload
    def __imul__(self, arg: float, /) -> Tensor:
        """In-place multiply scalar"""

    @overload
    def __truediv__(self, arg: Tensor, /) -> Tensor:
        """Divide tensor"""

    @overload
    def __truediv__(self, arg: float, /) -> Tensor:
        """Divide scalar"""

    def __rtruediv__(self, arg: float, /) -> Tensor:
        """Reverse divide scalar"""

    @overload
    def __itruediv__(self, arg: Tensor, /) -> Tensor:
        """In-place divide tensor"""

    @overload
    def __itruediv__(self, arg: float, /) -> Tensor:
        """In-place divide scalar"""

    def fill_(self, arg: float, /) -> Tensor:
        """Fill tensor with value in-place"""

    def zero_(self) -> Tensor:
        """Zero tensor in-place"""

    def __neg__(self) -> Tensor:
        """Negate"""

    def __abs__(self) -> Tensor:
        """Absolute value"""

    def sigmoid(self) -> Tensor:
        """Sigmoid activation"""

    def exp(self) -> Tensor:
        """Exponential"""

    def log(self) -> Tensor:
        """Natural logarithm"""

    def sqrt(self) -> Tensor:
        """Square root"""

    def relu(self) -> Tensor:
        """ReLU activation"""

    def sin(self) -> Tensor:
        """Sine"""

    def cos(self) -> Tensor:
        """Cosine"""

    def tan(self) -> Tensor:
        """Tangent"""

    def tanh(self) -> Tensor:
        """Hyperbolic tangent"""

    def floor(self) -> Tensor:
        """Floor"""

    def ceil(self) -> Tensor:
        """Ceiling"""

    def round(self) -> Tensor:
        """Round to nearest"""

    def abs(self) -> Tensor:
        """Absolute value"""

    @overload
    def __eq__(self, arg: Tensor, /) -> Tensor:
        """Equal tensor"""

    @overload
    def __eq__(self, arg: float, /) -> Tensor:
        """Equal scalar"""

    @overload
    def __ne__(self, arg: Tensor, /) -> Tensor:
        """Not equal tensor"""

    @overload
    def __ne__(self, arg: float, /) -> Tensor:
        """Not equal scalar"""

    @overload
    def __lt__(self, arg: Tensor, /) -> Tensor:
        """Less than tensor"""

    @overload
    def __lt__(self, arg: float, /) -> Tensor:
        """Less than scalar"""

    @overload
    def __le__(self, arg: Tensor, /) -> Tensor:
        """Less equal tensor"""

    @overload
    def __le__(self, arg: float, /) -> Tensor:
        """Less equal scalar"""

    @overload
    def __gt__(self, arg: Tensor, /) -> Tensor:
        """Greater than tensor"""

    @overload
    def __gt__(self, arg: float, /) -> Tensor:
        """Greater than scalar"""

    @overload
    def __ge__(self, arg: Tensor, /) -> Tensor:
        """Greater equal tensor"""

    @overload
    def __ge__(self, arg: float, /) -> Tensor:
        """Greater equal scalar"""

    def __and__(self, arg: Tensor, /) -> Tensor:
        """Logical AND"""

    def __or__(self, arg: Tensor, /) -> Tensor:
        """Logical OR"""

    def __invert__(self) -> Tensor:
        """Logical NOT"""

    def sum(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Sum reduction"""

    def mean(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Mean reduction"""

    def max(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Max reduction"""

    def min(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Min reduction"""

    def sum_scalar(self) -> float:
        """Sum all elements to scalar"""

    def mean_scalar(self) -> float:
        """Mean of all elements as scalar"""

    def max_scalar(self) -> float:
        """Max of all elements as scalar"""

    def min_scalar(self) -> float:
        """Min of all elements as scalar"""

    def reshape(self, shape: Sequence[int]) -> Tensor:
        """Reshape tensor"""

    def view(self, shape: Sequence[int]) -> Tensor:
        """View tensor with new shape"""

    def squeeze(self, dim: int | None = None) -> Tensor:
        """Remove size-1 dimensions"""

    def unsqueeze(self, dim: int) -> Tensor:
        """Add size-1 dimension"""

    def transpose(self, dim0: int, dim1: int) -> Tensor:
        """Transpose dimensions"""

    def permute(self, dims: Sequence[int]) -> Tensor:
        """Permute dimensions"""

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor:
        """Flatten dimensions"""

    def expand(self, sizes: Sequence[int]) -> Tensor:
        """Expand tensor to larger size"""

    def repeat(self, repeats: Sequence[int]) -> Tensor:
        """Repeat tensor along dimensions"""

    def t(self) -> Tensor:
        """Transpose 2D tensor"""

    def log2(self) -> Tensor:
        """Base-2 logarithm"""

    def log10(self) -> Tensor:
        """Base-10 logarithm"""

    def log1p(self) -> Tensor:
        """Log(1 + x)"""

    def exp2(self) -> Tensor:
        """2^x"""

    def rsqrt(self) -> Tensor:
        """Reciprocal square root"""

    def square(self) -> Tensor:
        """Element-wise square"""

    def asin(self) -> Tensor:
        """Arc sine"""

    def acos(self) -> Tensor:
        """Arc cosine"""

    def atan(self) -> Tensor:
        """Arc tangent"""

    def sinh(self) -> Tensor:
        """Hyperbolic sine"""

    def cosh(self) -> Tensor:
        """Hyperbolic cosine"""

    def trunc(self) -> Tensor:
        """Truncate to integer"""

    def sign(self) -> Tensor:
        """Sign of elements"""

    def reciprocal(self) -> Tensor:
        """1/x"""

    def gelu(self) -> Tensor:
        """GELU activation"""

    def swish(self) -> Tensor:
        """Swish activation"""

    def isnan(self) -> Tensor:
        """Check for NaN"""

    def isinf(self) -> Tensor:
        """Check for infinity"""

    def isfinite(self) -> Tensor:
        """Check for finite values"""

    @overload
    def pow(self, exponent: float) -> Tensor:
        """Power with scalar exponent"""

    @overload
    def pow(self, exponent: Tensor) -> Tensor:
        """Power with tensor exponent"""

    def __pow__(self, arg: float, /) -> Tensor:
        """Power operator"""

    def prod(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Product reduction"""

    def std(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Standard deviation"""

    def var(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Variance"""

    def argmax(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Index of maximum"""

    def argmin(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Index of minimum"""

    def all(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Check if all true"""

    def any(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Check if any true"""

    def norm(self, p: float = 2.0) -> Tensor:
        """Lp norm"""

    def norm_scalar(self, p: float = 2.0) -> float:
        """Lp norm as scalar"""

    def sort(self, dim: int = -1, descending: bool = False) -> tuple:
        """Sort tensor values along a dimension and return (values, indices)"""

    def index_select(self, dim: int, indices: Tensor) -> Tensor:
        """Select along dimension by indices"""

    def gather(self, dim: int, indices: Tensor) -> Tensor:
        """Gather values along dimension"""

    def masked_select(self, mask: Tensor) -> Tensor:
        """Select elements where mask is true"""

    def masked_fill(self, mask: Tensor, value: float) -> Tensor:
        """Fill elements where mask is true"""

    def masked_fill_(self, mask: Tensor, value: float) -> Tensor:
        """In-place fill elements where mask is true"""

    def nonzero(self) -> Tensor:
        """Indices of non-zero elements"""

    def index_add_(self, dim: int, indices: Tensor, src: Tensor) -> Tensor:
        """Add src into this tensor at indices along a dimension"""

    def matmul(self, other: Tensor) -> Tensor:
        """Matrix multiplication"""

    def mm(self, other: Tensor) -> Tensor:
        """Matrix multiplication (2D)"""

    def bmm(self, other: Tensor) -> Tensor:
        """Batched matrix multiplication"""

    def dot(self, other: Tensor) -> Tensor:
        """Dot product"""

    def __matmul__(self, arg: Tensor, /) -> Tensor:
        """Matrix multiplication operator"""

    def clamp(self, min: float, max: float) -> Tensor:
        """Clamp values to range"""

    def maximum(self, other: Tensor) -> Tensor:
        """Element-wise maximum"""

    def minimum(self, other: Tensor) -> Tensor:
        """Element-wise minimum"""

    def to(self, dtype: str) -> Tensor:
        """Convert to specified dtype"""

    @staticmethod
    def rand(shape: Sequence[int], device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create tensor with uniform random values [0, 1)"""

    @staticmethod
    def randn(shape: Sequence[int], device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create tensor with normal random values"""

    @staticmethod
    def empty(shape: Sequence[int], device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create uninitialized tensor"""

    @staticmethod
    def randint(low: int, high: int, shape: Sequence[int], device: str = 'cuda') -> Tensor:
        """Create tensor with random integers"""

    @staticmethod
    def zeros_like(other: Tensor) -> Tensor:
        """Create zeros tensor like other"""

    @staticmethod
    def ones_like(other: Tensor) -> Tensor:
        """Create ones tensor like other"""

    @staticmethod
    def rand_like(other: Tensor) -> Tensor:
        """Create random tensor like other"""

    @staticmethod
    def randn_like(other: Tensor) -> Tensor:
        """Create normal random tensor like other"""

    @staticmethod
    def empty_like(other: Tensor) -> Tensor:
        """Create uninitialized tensor like other"""

    @staticmethod
    def full_like(other: Tensor, value: float) -> Tensor:
        """Create filled tensor like other"""

    @staticmethod
    def cat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
        """Concatenate tensors"""

    @staticmethod
    def stack(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
        """Stack tensors"""

    @staticmethod
    def where(condition: Tensor, x: Tensor, y: Tensor) -> Tensor:
        """Conditional select"""

    @staticmethod
    def normal(shape: Sequence[int], mean: float = 0.0, std: float = 1.0, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """
        Create Float32 normal random values with given mean and standard deviation
        """

    @staticmethod
    def bernoulli(shape: Sequence[int], p: float = 0.5, device: str = 'cuda', dtype: str = 'float32') -> Tensor:
        """Create random zeros and ones with probability p of one"""

    @staticmethod
    def multinomial(weights: Tensor, num_samples: int, replacement: bool = False, seed: int | None = None) -> Tensor:
        """
        Sample indices from 1D weights; an explicit seed leaves the global RNG unchanged
        """

    @staticmethod
    def diag(diagonal: Tensor) -> Tensor:
        """Create a square matrix from a 1D diagonal"""

    def cdist(self, other: Tensor, p: float = 2.0) -> Tensor:
        """Pairwise p-norm distances between rows"""

    def normalize(self, dim: int = -1, eps: float = 9.999999960041972e-13) -> Tensor:
        """
        Standardize by mean and population std plus eps; dim=-1 reduces all elements
        """

    def mod(self, other: Tensor) -> Tensor:
        """Element-wise fmod with a tensor divisor (sign follows dividend)"""

    def clamp_(self, min: float, max: float) -> Tensor:
        """In-place clamp values to range"""

    def clamp_min_(self, min: float) -> Tensor:
        """In-place clamp to a lower bound"""

    def reduce(self, op: ReduceOp, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Reduce using ReduceOp; dim=None reduces all elements"""

    def all_close(self, other: Tensor, rtol: float = 9.999999747378752e-06, atol: float = 9.99999993922529e-09) -> bool:
        """Whether all values are close within absolute and relative tolerance"""

    def allclose(self, other: Tensor, rtol: float = 9.999999747378752e-06, atol: float = 9.99999993922529e-09) -> bool:
        """Alias for all_close"""

    def nonzero_split(self) -> list[Tensor]:
        """Nonzero indices as one tensor per dimension"""

    def linear(self, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        """
        Linear transform with optional bias; weight is [out_features, in_features]
        """

    def conv1x1(self, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        """
        NCHW 1x1 convolution with optional bias; weight is [out_channels, in_channels]
        """

    def where_into_(self, condition: Tensor, value: float, source: Tensor) -> Tensor:
        """
        Write value where condition is true and source elsewhere into this tensor
        """

    def gather_lazy(self, indices: Tensor) -> Tensor:
        """
        Gather flat Int32 indices and return the evaluated tensor on the source backend
        """

    @property
    def reserved_allocation_bytes(self) -> int | None:
        """Reserved backing storage size in bytes, or None when unknown"""

    def validate(self) -> dict:
        """Inspect NaN/Inf counts and finite min/max/mean; returns a dict"""

    def diff(self, other: Tensor, tolerance: float = 9.999999747378752e-06) -> dict:
        """
        Compare shape, dtype and values; returns a dict of difference statistics
        """

    def stats(self) -> dict:
        """Return a dict of min/max/mean/population std and tensor metadata"""

    def __repr__(self) -> str:
        """String representation"""

    def __array__(self, dtype: object | None = None) -> object:
        """Return numpy array view (zero-copy for CPU contiguous tensors)"""

def mesh_to_splat(mesh_name: str, sigma: float = 0.6499999761581421, quality: float = 0.5, max_resolution: int = 1024, light_dir: tuple[float, float, float] | None = None, light_intensity: float = 0.699999988079071, ambient: float = 0.4000000059604645) -> None:
    """Request mesh-to-splat conversion for a mesh node."""

def is_mesh2splat_active() -> bool:
    """Check if a mesh-to-splat conversion is currently running"""

def get_mesh2splat_progress() -> float:
    """Get mesh-to-splat conversion progress (0.0 to 1.0)"""

def get_mesh2splat_stage() -> str:
    """Get mesh-to-splat conversion stage text"""

def get_mesh2splat_error() -> str:
    """
    Get error message from last mesh-to-splat conversion (empty on success)
    """

class SplatSimplifyMergeTree:
    @property
    def source_means(self) -> Tensor:
        """Filtered source means tensor [N, 3]"""

    @property
    def source_sh0(self) -> Tensor:
        """Filtered source SH0 tensor [N, 1, 3]"""

    @property
    def source_shN(self) -> Tensor:
        """Filtered source higher-order SH tensor [N, K, 3]"""

    @property
    def source_scaling(self) -> Tensor:
        """Filtered source scaling tensor [N, 3] in log-space"""

    @property
    def source_rotation(self) -> Tensor:
        """Filtered source rotation tensor [N, 4]"""

    @property
    def source_opacity(self) -> Tensor:
        """Filtered source opacity tensor [N, 1] in logit-space"""

    @property
    def source_active_sh_degree(self) -> int:
        """Active SH degree of the filtered source splat"""

    @property
    def source_max_sh_degree(self) -> int:
        """Maximum SH degree of the filtered source splat"""

    @property
    def source_scene_scale(self) -> float:
        """Scene scale of the filtered source splat"""

    @property
    def target_count(self) -> int:
        """Requested target count before pruning"""

    @property
    def post_prune_count(self) -> int:
        """Count remaining after opacity pruning"""

    @property
    def requested_ratio(self) -> float:
        """Requested simplify ratio"""

    @property
    def requested_lod_base(self) -> float:
        """Requested LOD base factor"""

    @property
    def requested_opacity_prune_threshold(self) -> float:
        """Requested opacity prune threshold"""

    @property
    def final_roots(self) -> list[int]:
        """Tree node ids that survive into the simplified output"""

    @property
    def pruned_leaf_ids(self) -> list[int]:
        """Leaf ids removed during the initial opacity prune"""

    @property
    def merge_left(self) -> list[int]:
        """Left child id for each merge node"""

    @property
    def merge_right(self) -> list[int]:
        """Right child id for each merge node"""

    @property
    def merge_pass(self) -> list[int]:
        """Zero-based simplify pass index for each merge node"""

    def leaf_count(self) -> int:
        """Number of source leaves in the tree"""

    def merge_count(self) -> int:
        """Number of merge nodes in the tree"""

class SplatSimplifyResult:
    @property
    def splat_data(self) -> scene.SplatData:
        """Simplified output splat data"""

    @property
    def merge_tree(self) -> SplatSimplifyMergeTree:
        """Merge tree describing how the output was formed"""

def simplify_splats(source_name: str, ratio: float = 0.1, lod_base: float = 2.0, opacity_prune_threshold: float = 0.10000000149011612) -> None:
    """Simplify a splat node asynchronously and create a new output node."""

def simplify_splat_data_with_history(source: scene.SplatData, ratio: float = 0.1, lod_base: float = 2.0, opacity_prune_threshold: float = 0.10000000149011612, progress: object | None = None) -> SplatSimplifyResult:
    """
    Synchronously simplify SplatData and return both the simplified output and its merge tree.
    """

def cancel_splat_simplify() -> None:
    """Cancel the active splat simplification job"""

def is_splat_simplify_active() -> bool:
    """Check if a splat simplification job is currently running"""

def get_splat_simplify_progress() -> float:
    """Get splat simplification progress (0.0 to 1.0)"""

def get_splat_simplify_stage() -> str:
    """Get splat simplification stage text"""

def get_splat_simplify_error() -> str:
    """Get the last splat simplification error (empty on success)"""

class ViewInfo:
    @property
    def rotation(self) -> Tensor: ...

    @property
    def translation(self) -> Tensor: ...

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def fov_x(self) -> float: ...

    @property
    def fov_y(self) -> float: ...

    @property
    def orthographic(self) -> bool: ...

    @property
    def ortho_scale(self) -> float: ...

    @property
    def ortho_view_extent_world(self) -> float:
        """
        Vertical view extent in world units (Blender-compatible orthographic scale). Larger when zoomed out, smaller when zoomed in.
        """

    @property
    def position(self) -> tuple[float, float, float]:
        """Camera position as (x, y, z) tuple"""

class ViewportRender:
    @property
    def image(self) -> Tensor: ...

    @property
    def screen_positions(self) -> Tensor | None: ...

def get_viewport_render() -> ViewportRender | None:
    """
    Get the most recently captured CPU-visible viewport render if available (does not force GPU readback)
    """

def capture_viewport() -> ViewportRender | None:
    """
    Capture viewport render explicitly (may read back from GPU; clones data, safe to use from background threads)
    """

def export_viewport_image(path: str, format: str = '', width: int = 0, height: int = 0, transparent: bool = False, jpeg_quality: int = 95, include_provenance: bool = True, dof_supersampling: int = 1, dof_samples: int = 1, progress: Callable | None = None) -> dict:
    """
    Export the active viewport image to PNG or JPEG.

    Args:
        path: Output path. The selected format extension is enforced when needed.
        format: 'png', 'jpg', or empty to infer from path.
        width: Target width in pixels. If zero with a positive height, preserves viewport aspect.
        height: Target height in pixels. If both dimensions are zero, captures the current viewport.
        transparent: For PNG only, export straight RGBA from the preview renderer.
        jpeg_quality: JPEG compression quality in [1, 100].
        include_provenance: When true, writes a full Comment stamp on PNG and JPEG; when false, a minimal build stamp is still embedded.
        dof_supersampling: Integer render scale from 1 to 4. Values above 1 preserve the
            requested output size and require an opaque export with active depth of field
            in a single supported perspective viewport, with no training in progress or paused.
        dof_samples: 1 blurs a single render, like the viewport. 64 averages 60 renders from
            an 8x8 grid over the lens aperture, which also shows what is hidden behind blurred
            edges. It needs the same conditions as dof_supersampling and a script thread, not
            a panel callback. Blur circles below 8 output pixels can keep a faint pattern.
            Editing the scene, playing a timeline or resizing the viewport meanwhile fails the export.
        progress: Optional callable, called as progress(finished, total) after every render.
            An exception from it cancels the export.

    Returns:
        Dict with path, width, height, channels, format, and transparent.
    """

def render_view(rotation: Tensor, translation: Tensor, width: int, height: int, fov: float = 60.0, bg_color: Tensor | None = None, with_depth: bool = False, depth_mode: str = 'median', orthographic: bool | None = None, ortho_scale: float | None = None, reference_height: int = 0) -> object:
    """
    Render scene from arbitrary camera parameters.

    Args:
        rotation: [3, 3] camera-to-world rotation in visualizer coordinates
        translation: [3] camera position in visualizer world coordinates
        width: Render width in pixels
        height: Render height in pixels
        fov: Vertical field of view in degrees (default: 60)
        bg_color: Accepted for compatibility; the Vulkan preview path uses current render settings
        with_depth: If True, also return the per-pixel linear depth from the same render
        depth_mode: "median" (default) = depth at 50% transmittance (sharp, undefined where
            coverage < 50%); "expected" = alpha-weighted depth (dense/hole-free, softer at edges)
        orthographic: Optional projection override. None uses current render settings.
        ortho_scale: Optional orthographic pixels-per-world-unit override.
        reference_height: Optional viewport height in pixels that ortho_scale refers to.

    Returns:
        with_depth=False: CPU Tensor [H, W, 3] RGB image
        with_depth=True: tuple (image [H, W, 3], depth [H, W]) of CPU float tensors
        or None if no active visualizer scene is available
    """

def render_linear_image(width: int, height: int, transparent: bool = True) -> Tensor:
    """
    Render the current Gaussian view before byte quantization.

    Returns CPU Float32 [H,W,4], relative linear BT709 RGB and straight alpha.
    Uses the current raster tone settings before PPISP and environment export
    post-processing. This is display-referred SDR linear color, not scene HDR.
    The returned tensor owns its samples and remains valid after later renders.
    Use io.save_exr_image with explicit matching color and EXR options.
    Raises an error if no active renderable viewer is available.
    """

def render_view_u8(rotation: Tensor, translation: Tensor, width: int, height: int, fov: float = 60.0, bg_color: Tensor | None = None, orthographic: bool | None = None, ortho_scale: float | None = None, reference_height: int = 0) -> Tensor | None:
    """
    Render scene from arbitrary camera parameters as an 8-bit RGB image.

    Args:
        rotation: [3, 3] camera-to-world rotation in visualizer coordinates
        translation: [3] camera position in visualizer world coordinates
        width: Render width in pixels
        height: Render height in pixels
        fov: Vertical field of view in degrees (default: 60)
        bg_color: Accepted for compatibility; the Vulkan preview path uses current render settings
        orthographic: Optional projection override. None uses current render settings.
        ortho_scale: Optional orthographic pixels-per-world-unit override.

    Returns:
        CPU uint8 Tensor [H, W, 3] RGB image, or None if no active visualizer scene is available
    """

def render_lightfield_view_u8(rotation: Tensor, translation: Tensor, width: int, height: int, fov: float = 60.0, shift_x: float = 0.0, near_distance: float = 0.0, far_distance: float = 100000.0) -> Tensor | None:
    """
    Render a parallel off-axis perspective view for light-field quilts.

    rotation is a [3, 3] camera-to-world rotation and translation is a [3] world
    position, using the visualizer camera convention. fov is vertical degrees
    (default: 60).
    shift_x offsets the principal point horizontally in pixels; positive values
    move the principal point right. near_distance and far_distance clip Gaussian
    centers by camera-space forward distance, not the tails of individual splats.

    Selection highlights are hidden. Projection, clipping, splat scale and editor
    visualization overrides are local to this render; the viewport settings and
    model are not changed. Other current render settings, such as background and
    appearance, are retained. Rendering is dispatched to the viewer thread when
    necessary.

    Returns a CPU uint8 Tensor [H, W, 3] RGB image, or None when there is no renderable
    scene, arguments are invalid, or rendering fails. Width and height must be
    1-2048, fov must be 1-120, shift_x must be finite, and clipping distances must
    be finite with 0 <= near_distance < far_distance.
    """

def compute_screen_positions(rotation: Tensor, translation: Tensor, width: int, height: int, fov: float = 60.0) -> Tensor | None:
    """
    Compute screen positions of all Gaussians for a given camera view.

    Args:
        rotation: [3, 3] camera-to-world rotation in visualizer coordinates
        translation: [3] camera position in visualizer world coordinates
        width: Viewport width in pixels
        height: Viewport height in pixels
        fov: Vertical field of view in degrees (default: 60)

    Returns:
        Tensor [N, 2] with (x, y) pixel coordinates for each Gaussian
    """

def get_current_view() -> ViewInfo | None:
    """Get current viewport camera pose (None if not available)."""

class CameraState:
    @property
    def eye(self) -> tuple[float, float, float]: ...

    @property
    def target(self) -> tuple[float, float, float]: ...

    @property
    def up(self) -> tuple[float, float, float]: ...

    @property
    def fov(self) -> float: ...

def get_camera() -> CameraState | None:
    """
    Get current viewport camera state (eye, target, up, fov) or None if unavailable.
    """

def set_camera(eye: tuple[float, float, float], target: tuple[float, float, float], up: tuple[float, float, float] = (0.0, 1.0, 0.0), panel: str = 'main') -> None:
    """
    Move the viewport camera to look from eye toward target.

    Args:
        eye: camera position (x, y, z).
        target: look-at target (x, y, z).
        up: world up vector (default (0, 1, 0)).
        panel: 'main' (default), 'left', or 'right'. Every panel moves the active
            view; use lf.ui.screen.set_view_camera for a specific screen view.
    """

def set_camera_fov(fov: float) -> None:
    """Set viewport field of view in degrees"""

def look_at(eye: tuple[float, float, float], target: tuple[float, float, float], up: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> tuple[Tensor, Tensor]:
    """
    Compute a visualizer camera pose tuple (rotation, translation) for render_view from eye/target.
    """

def render_at(eye: tuple[float, float, float], target: tuple[float, float, float], width: int, height: int, fov: float = 60.0, up: tuple[float, float, float] = (0.0, 1.0, 0.0), bg_color: Tensor | None = None) -> Tensor | None:
    """
    Render scene from eye looking at target. Returns [H,W,3] RGB tensor or None.
    """

def render_asset_preview(path: str, width: int = 512, height: int = 224, focal_length_mm: float = 35.0) -> Tensor | None:
    """
    Render an asset from the framed home camera into an offscreen thumbnail without mutating the live scene.
    """

def render_asset_preview_from_camera(path: str, eye: tuple[float, float, float], target: tuple[float, float, float], width: int = 512, height: int = 224, focal_length_mm: float = 35.0, up: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> Tensor | None:
    """
    Render an asset from a custom camera pose into an offscreen thumbnail without mutating the live scene.
    """

def get_render_scene() -> scene.Scene | None:
    """Get the current render scene (None if not available)"""

class RenderSettings:
    @property
    def __property_group__(self) -> str: ...

    def get(self, name: str) -> object:
        """Get property value by name"""

    def set(self, name: str, value: object) -> None:
        """Set property value by name"""

    def prop_info(self, name: str) -> dict: ...

    def get_all_properties(self) -> dict:
        """Get all property descriptors as Python Property objects"""

    def __getattr__(self, arg: str, /) -> object: ...

    def __setattr__(self, arg0: str, arg1: object, /) -> None: ...

    def __dir__(self) -> list: ...

def get_render_settings() -> RenderSettings | None: ...

def begin_viewport_focus_pick() -> bool:
    """Arm the next viewport click to lock the camera focus point."""

def viewport_depth_of_field_eligible() -> bool:
    """Return whether the current viewport mode supports depth of field."""

def viewport_focus_state() -> tuple[bool, bool, float]:
    """
    Return whether focus is locked, whether a pick is pending, and the axial distance.
    """

def release_viewport_focus_point() -> bool:
    """Release the picked point and return to the manual focus distance."""

def get_lod_stats() -> dict:
    """
    Get LOD statistics: {enabled, selected, budget, levels:[{level, count}, ...]}
    """

def get_tiles_settings() -> dict:
    """
    Get tile streaming settings: {cache_fraction, max_sse, cull, freeze, num_load_workers, lod_base_distance, lod_multiplier}
    """

def set_tiles_settings(cache_fraction: float | None = None, max_sse: float | None = None, cull: bool | None = None, freeze: bool | None = None, num_load_workers: int | None = None, lod_base_distance: float | None = None, lod_multiplier: float | None = None) -> None:
    """
    Update tile streaming settings (3D Tiles, streamed SOG); omitted values keep their current setting. lod_base_distance and lod_multiplier set the distances at which streamed SOG levels switch, like PlayCanvas lodBaseDistance / lodMultiplier
    """

def get_tiles_stats() -> dict | None:
    """
    Get statistics (incl. max_sse in use) of the streamed model (3D Tiles, streamed SOG), or None when none streams
    """

def get_tiles_mode() -> str | None:
    """
    'stream' when a model streams (3D Tiles, streamed SOG), 'flat' when a 3D Tiles tileset loaded fully, or None
    """

def register_class(cls: object) -> None:
    """Register a class (Panel, Operator, or Menu)"""

def unregister_class(cls: object) -> None:
    """Unregister a class (Panel, Operator, or Menu)"""

PLUGIN_API_VERSION: str = '1.0'

class GizmoEventType(enum.Enum):
    PRESS = 0

    RELEASE = 1

    MOVE = 2

    DRAG = 3

class GizmoResult(enum.Enum):
    PASS_THROUGH = 0

    RUNNING_MODAL = 1

    FINISHED = 2

    CANCELLED = 3

class TransformGizmoOperation(enum.Enum):
    TRANSLATE = 0

    ROTATE = 1

    SCALE = 2

class TransformGizmoSpace(enum.Enum):
    LOCAL = 0

    WORLD = 1

class GizmoContext:
    def __init__(self) -> None: ...

    @property
    def has_selection(self) -> bool:
        """Whether any gaussians are selected"""

    @property
    def selection_center(self) -> tuple[float, float, float]:
        """Selection center in visualizer-world space (x, y, z)"""

    @property
    def selection_center_screen(self) -> tuple[float, float]:
        """Selection center in screen space (x, y)"""

    @property
    def camera_position(self) -> tuple[float, float, float]:
        """Camera position in visualizer-world space (x, y, z)"""

    @property
    def camera_forward(self) -> tuple[float, float, float]:
        """Camera forward direction (x, y, z)"""

    def world_to_screen(self, pos: tuple[float, float, float]) -> tuple[float, float] | None:
        """Project visualizer-world position to screen coordinates"""

    def screen_to_world_ray(self, pos: tuple[float, float]) -> tuple[float, float, float] | None:
        """Get visualizer-world ray direction from screen point"""

    def draw_line(self, start: tuple[float, float], end: tuple[float, float], color: tuple[float, float, float, float], thickness: float = 1.0) -> None:
        """Draw a 2D line"""

    def draw_circle(self, center: tuple[float, float], radius: float, color: tuple[float, float, float, float], thickness: float = 1.0) -> None:
        """Draw a 2D circle outline"""

    def draw_rect(self, min: tuple[float, float], max: tuple[float, float], color: tuple[float, float, float, float], thickness: float = 1.0) -> None:
        """Draw a 2D rectangle outline"""

    def draw_filled_rect(self, min: tuple[float, float], max: tuple[float, float], color: tuple[float, float, float, float]) -> None:
        """Draw a filled 2D rectangle"""

    def draw_filled_circle(self, center: tuple[float, float], radius: float, color: tuple[float, float, float, float]) -> None:
        """Draw a filled 2D circle"""

    def draw_line_3d(self, start: tuple[float, float, float], end: tuple[float, float, float], color: tuple[float, float, float, float], thickness: float = 1.0) -> None:
        """Draw a 3D line"""

class TransformGizmo:
    def __init__(self, operation: str = 'translate', matrix: Sequence[float] = [], id: str = '') -> None:
        """Create a reusable native TRS viewport gizmo"""

    @property
    def id(self) -> str:
        """Stable gizmo id"""

    @property
    def operation(self) -> str:
        """Gizmo operation: 'translate', 'rotate', or 'scale'"""

    @operation.setter
    def operation(self, arg: str, /) -> None: ...

    @property
    def space(self) -> str:
        """Axis space: 'local' or 'world'"""

    @space.setter
    def space(self, arg: str, /) -> None: ...

    @property
    def matrix(self) -> list[float]:
        """4x4 transform matrix as 16 column-major floats"""

    @matrix.setter
    def matrix(self, arg: Sequence[float], /) -> None: ...

    @property
    def translation(self) -> list[float]:
        """Translation component as (x, y, z)"""

    @translation.setter
    def translation(self, arg: Sequence[float], /) -> None: ...

    @property
    def attached(self) -> bool:
        """Whether the gizmo is registered for viewport drawing"""

    @property
    def visible(self) -> bool:
        """Whether the gizmo is drawn"""

    @visible.setter
    def visible(self, arg: bool, /) -> None: ...

    @property
    def enabled(self) -> bool:
        """Whether the gizmo updates and handles lifecycle state"""

    @enabled.setter
    def enabled(self, arg: bool, /) -> None: ...

    @property
    def input_enabled(self) -> bool:
        """Whether the gizmo accepts mouse input"""

    @input_enabled.setter
    def input_enabled(self, arg: bool, /) -> None: ...

    @property
    def active(self) -> bool:
        """Whether the gizmo is currently being dragged"""

    @property
    def hovered(self) -> bool:
        """Whether a gizmo handle was hovered last frame"""

    @property
    def changed(self) -> bool:
        """Whether the gizmo changed its matrix last frame"""

    @property
    def snap(self) -> bool:
        """Enable operation snapping"""

    @snap.setter
    def snap(self, arg: bool, /) -> None: ...

    @property
    def translate_snap(self) -> float:
        """Translate snap step in world units"""

    @translate_snap.setter
    def translate_snap(self, arg: float, /) -> None: ...

    @property
    def rotate_snap_degrees(self) -> float:
        """Rotation snap step in degrees"""

    @rotate_snap_degrees.setter
    def rotate_snap_degrees(self, arg: float, /) -> None: ...

    @property
    def scale_snap_ratio(self) -> float:
        """Scale snap step as a ratio"""

    @scale_snap_ratio.setter
    def scale_snap_ratio(self, arg: float, /) -> None: ...

    def attach(self) -> None:
        """Attach the gizmo to the viewport overlay without an automatic target"""

    def attach_to_callbacks(self, getter: object, setter: object) -> None:
        """Attach to arbitrary Python get/set transform callbacks"""

    def attach_to_node(self, node_name: str, visualizer_world: bool = True) -> None:
        """Attach to a scene node transform"""

    def detach(self) -> None:
        """Detach the gizmo from the viewport overlay"""

    def set_on_begin(self, callback: object) -> None:
        """Set a callback called with this gizmo when dragging begins"""

    def set_on_change(self, callback: object) -> None:
        """Set a callback called with this gizmo after its matrix changes"""

    def set_on_end(self, callback: object) -> None:
        """Set a callback called with this gizmo when dragging ends"""

TRSGizmo: TypeAlias = TransformGizmo

def TranslationGizmo(matrix: Sequence[float] = [], id: str = '') -> TransformGizmo:
    """Create a TransformGizmo configured for translation"""

def RotationGizmo(matrix: Sequence[float] = [], id: str = '') -> TransformGizmo:
    """Create a TransformGizmo configured for rotation"""

def ScaleGizmo(matrix: Sequence[float] = [], id: str = '') -> TransformGizmo:
    """Create a TransformGizmo configured for scale"""

def clear_transform_gizmos() -> None:
    """Detach all native transform gizmos"""

def get_transform_gizmo_ids() -> list[str]:
    """Get ids of attached native transform gizmos"""

def has_transform_gizmos() -> bool:
    """Check whether native transform gizmos are attached"""

def register_gizmo(gizmo_class: object) -> None:
    """Register a gizmo class for viewport overlay drawing"""

def unregister_gizmo(id: str) -> None:
    """Unregister a gizmo by ID"""

def unregister_all_gizmos() -> None:
    """Unregister all gizmos"""

def get_gizmo_ids() -> list[str]:
    """Get all registered gizmo IDs"""

def has_gizmos() -> bool:
    """Check if any gizmos are registered"""

class OperatorReturnValue:
    @property
    def status(self) -> str:
        """Result status string"""

    @property
    def finished(self) -> bool:
        """Whether operator completed successfully"""

    @property
    def cancelled(self) -> bool:
        """Whether operator was cancelled"""

    @property
    def running_modal(self) -> bool:
        """Whether operator is running as modal"""

    @property
    def pass_through(self) -> bool:
        """Whether event should pass through"""

    def __getattr__(self, arg: str, /) -> object:
        """Access return data by attribute name"""

    def __bool__(self) -> bool:
        """True if operator finished successfully"""

def register_uilist(list_class: object) -> None:
    """Register a UIList class for custom list rendering"""

def unregister_uilist(id: str) -> None:
    """Unregister a UIList by ID"""

def unregister_all_uilists() -> None:
    """Unregister all UIList classes"""

def get_uilist_ids() -> list[str]:
    """Get all registered UIList IDs"""

class DrawHandlerTiming(enum.Enum):
    PRE_VIEW = 0

    POST_VIEW = 1

    POST_UI = 2

class ViewportDrawContext:
    def world_to_screen(self, pos: tuple[float, float, float]) -> tuple[float, float] | None:
        """Project a (x, y, z) world position to (sx, sy) screen coordinates"""

    def screen_to_world_ray(self, screen_pos: tuple[float, float]) -> tuple[float, float, float]:
        """
        Convert (sx, sy) screen position to a normalized world-space ray direction
        """

    @property
    def camera_position(self) -> tuple[float, float, float]:
        """Camera position as (x, y, z)"""

    @property
    def camera_forward(self) -> tuple[float, float, float]:
        """Camera forward direction as (x, y, z)"""

    @property
    def viewport_size(self) -> tuple[float, float]:
        """Viewport dimensions as (width, height)"""

    def draw_line_2d(self, start: tuple[float, float], end: tuple[float, float], color: object, thickness: float = 1.0) -> None:
        """Draw a 2D line from start to end in screen coordinates"""

    def draw_circle_2d(self, center: tuple[float, float], radius: float, color: object, thickness: float = 1.0) -> None:
        """Draw a 2D circle outline in screen coordinates"""

    def draw_rect_2d(self, min: tuple[float, float], max: tuple[float, float], color: object, thickness: float = 1.0) -> None:
        """Draw a 2D rectangle outline in screen coordinates"""

    def draw_filled_rect_2d(self, min: tuple[float, float], max: tuple[float, float], color: object) -> None:
        """Draw a filled 2D rectangle in screen coordinates"""

    def draw_filled_circle_2d(self, center: tuple[float, float], radius: float, color: object) -> None:
        """Draw a filled 2D circle in screen coordinates"""

    def draw_text_2d(self, pos: tuple[float, float], text: str, color: object, font_size: float = 0.0) -> None:
        """Draw text at a 2D screen position (font_size=0 uses default)"""

    def draw_line_3d(self, start: tuple[float, float, float], end: tuple[float, float, float], color: object, thickness: float = 1.0) -> None:
        """Draw a 3D line between two world-space points"""

    def draw_point_3d(self, pos: tuple[float, float, float], color: object, size: float = 4.0) -> None:
        """Draw a point at a 3D world-space position"""

    def draw_text_3d(self, pos: tuple[float, float, float], text: str, color: object, font_size: float = 0.0) -> None:
        """Draw text at a 3D world-space position (font_size=0 uses default)"""

def draw_handler(timing: str = 'POST_VIEW') -> object:
    """
    Decorator to register a viewport draw handler (PRE_VIEW, POST_VIEW, POST_UI)
    """

def add_draw_handler(id: str, callback: object, timing: object = 'POST_VIEW') -> None:
    """Add a viewport draw handler with explicit id"""

def remove_draw_handler(id: str) -> bool:
    """Remove a viewport draw handler (returns false if not found)"""

def clear_draw_handlers() -> None:
    """Clear all viewport draw handlers"""

def get_draw_handler_ids() -> list[str]:
    """Get list of registered draw handler ids"""

def has_draw_handlers() -> bool:
    """Check if any draw handlers are registered"""

def has_draw_handler(id: str) -> bool:
    """Check if a specific draw handler exists"""

class MaskMode(enum.Enum):
    NONE = 0

    SEGMENT = 1

    IGNORE = 2

    SEGMENT_AND_IGNORE = 3

    ALPHA_CONSISTENT = 4

class EvalSpace(enum.Enum):
    DISTORTED = 0

    UNDISTORTED = 1

class EvalBitDepth(enum.Enum):
    AUTO = 0

    EIGHT = 1

    SIXTEEN = 2

    FLOAT = 3

class DensifyErrorMap(enum.Enum):
    SSIM = 0

    SSIM_CS = 1

class NormalLossSpace(enum.Enum):
    AUTO = 0

    CAMERA_OPENCV = 1

    CAMERA_OPENGL = 2

    WORLD = 3

class BackgroundMode(enum.Enum):
    SOLID_COLOR = 0

    MODULATION = 1

    IMAGE = 2

    RANDOM = 3

    SKYSPHERE = 4

def training_backends() -> list:
    """Available training backends and their viewer mapping"""

class OptimizationParams:
    def __init__(self) -> None: ...

    @property
    def __property_group__(self) -> str:
        """Property group identifier"""

    def get(self, name: str) -> object:
        """Get property value by name"""

    def builtin_default(self, name: str) -> object:
        """Get the built-in default for the active method and step scaling"""

    def set_scaled_iterations(self, target: int, manual_override: bool = False) -> None:
        """Set the iteration limit and rescale its schedule together"""

    def set(self, name: str, value: object) -> None:
        """Set property value by name"""

    def __getattr__(self, name: str) -> object:
        """Get property value by attribute name"""

    def prop_info(self, prop_id: str) -> dict:
        """Get metadata for a property"""

    def reset(self, prop_id: str) -> None:
        """Reset property to default value"""

    def properties(self) -> list:
        """List all properties with their current values"""

    def get_all_properties(self) -> dict:
        """Get all property descriptors as Python Property objects"""

    def has_params(self) -> bool:
        """Check if ParameterManager is available"""

    def validate(self) -> str:
        """Validate parameter consistency, returns empty string if valid"""

    @property
    def backend_conflict(self) -> str:
        """
        Stable identifier for the selected backend incompatibility, or an empty string
        """

    @property
    def backend_conflict_context(self) -> dict:
        """Structured values used to render the selected backend incompatibility"""

    @property
    def backend_conflict_message(self) -> str:
        """
        Native CLI message for the selected backend incompatibility, or an empty string
        """

    @property
    def iterations(self) -> int:
        """Maximum training iterations"""

    @iterations.setter
    def iterations(self, arg: int, /) -> None: ...

    @property
    def means_lr(self) -> float:
        """Learning rate for gaussian positions"""

    @means_lr.setter
    def means_lr(self, arg: float, /) -> None: ...

    @property
    def means_lr_end(self) -> float:
        """Target end learning rate for gaussian positions"""

    @means_lr_end.setter
    def means_lr_end(self, arg: float, /) -> None: ...

    @property
    def shs_lr(self) -> float:
        """Learning rate for spherical harmonics"""

    @shs_lr.setter
    def shs_lr(self, arg: float, /) -> None: ...

    @property
    def opacity_lr(self) -> float:
        """Learning rate for opacity"""

    @opacity_lr.setter
    def opacity_lr(self, arg: float, /) -> None: ...

    @property
    def scaling_lr(self) -> float:
        """Learning rate for gaussian scales"""

    @scaling_lr.setter
    def scaling_lr(self, arg: float, /) -> None: ...

    @property
    def scaling_lr_end(self) -> float:
        """Target end learning rate for gaussian scales"""

    @scaling_lr_end.setter
    def scaling_lr_end(self, arg: float, /) -> None: ...

    @property
    def rotation_lr(self) -> float:
        """Learning rate for rotations"""

    @rotation_lr.setter
    def rotation_lr(self, arg: float, /) -> None: ...

    @property
    def cropbox_lr_scale(self) -> float:
        """
        Scales Adam steps and refinement signals for rejected splats; strategy noise, decay, and resets remain active
        """

    @cropbox_lr_scale.setter
    def cropbox_lr_scale(self, arg: float, /) -> None: ...

    @property
    def cropbox_loss_weight(self) -> float:
        """Scales pixel losses for camera rays outside the active crop box"""

    @cropbox_loss_weight.setter
    def cropbox_loss_weight(self, arg: float, /) -> None: ...

    @property
    def cropbox_growth_inside(self) -> float:
        """Share of new splats placed inside the active crop box"""

    @cropbox_growth_inside.setter
    def cropbox_growth_inside(self, arg: float, /) -> None: ...

    @property
    def lambda_dssim(self) -> float:
        """Weight for structural similarity loss"""

    @lambda_dssim.setter
    def lambda_dssim(self, arg: float, /) -> None: ...

    @property
    def color_variance_weight(self) -> float:
        """
        Reduces noise in stochastic rendering by aligning visible splat colors; 0 disables
        """

    @color_variance_weight.setter
    def color_variance_weight(self, arg: float, /) -> None: ...

    @property
    def color_variance_warmup_iters(self) -> int:
        """Completed training iterations before color variance starts"""

    @color_variance_warmup_iters.setter
    def color_variance_warmup_iters(self, arg: int, /) -> None: ...

    @property
    def sh_degree(self) -> int:
        """Spherical harmonics degree (0-3)"""

    @sh_degree.setter
    def sh_degree(self, arg: int, /) -> None: ...

    @property
    def max_cap(self) -> int:
        """Maximum number of gaussians"""

    @max_cap.setter
    def max_cap(self, arg: int, /) -> None: ...

    @property
    def strategy(self) -> str:
        """Active optimization strategy name"""

    def set_strategy(self, strategy: str) -> None:
        """Set active strategy ('mcmc', 'mrnf', or 'igs+')"""

    @property
    def headless(self) -> bool:
        """Whether running without visualization"""

    @property
    def enable_eval(self) -> bool:
        """Enable evaluation during training"""

    @enable_eval.setter
    def enable_eval(self, arg: bool, /) -> None: ...

    @property
    def eval_all(self) -> bool:
        """Train on every image and evaluate all of them; no image is held out"""

    @eval_all.setter
    def eval_all(self, arg: bool, /) -> None: ...

    @property
    def eval_flip(self) -> bool:
        """
        Also compute FLIP per evaluated image and save its error map next to the evaluation images
        """

    @eval_flip.setter
    def eval_flip(self, arg: bool, /) -> None: ...

    @property
    def eval_green_infill(self) -> bool:
        """
        Also score with opaque green filling the inside of a mesh, so a see-through surface loses score
        """

    @eval_green_infill.setter
    def eval_green_infill(self, arg: bool, /) -> None: ...

    @property
    def eval_mask(self) -> str:
        """
        Scores only part of each evaluated image (a mesh, a box, the crop box, a mask folder, a depth range, points or a splat); training is not affected
        """

    @eval_mask.setter
    def eval_mask(self, arg: str, /) -> None: ...

    @property
    def eval_mask_report(self) -> str:
        """
        Pixel sets scored with the evaluation mask, comma list of mask, unmasked and inverted; the first is the headline set, whose scores go to metrics.csv, the log and the training panel. Empty: the mask
        """

    @eval_mask_report.setter
    def eval_mask_report(self, arg: str, /) -> None: ...

    @property
    def eval_mask_opacity(self) -> float:
        """
        Rendered opacity a pixel needs to count as covered by a splat mask; lower widens the mask past the outline, higher pulls it in
        """

    @eval_mask_opacity.setter
    def eval_mask_opacity(self, arg: float, /) -> None: ...

    @property
    def densify_error_map(self) -> DensifyErrorMap:
        """Densification error map: full SSIM or contrast-structure only"""

    @densify_error_map.setter
    def densify_error_map(self, arg: DensifyErrorMap, /) -> None: ...

    @property
    def max_screen_share(self) -> float:
        """
        Shrink Gaussians that cover more than this share of the view; 0 or 1 disables
        """

    @max_screen_share.setter
    def max_screen_share(self, arg: float, /) -> None: ...

    @property
    def screen_share_penalty(self) -> float:
        """Soft hinge weight on log-scale for Gaussians over the screen-share cap"""

    @screen_share_penalty.setter
    def screen_share_penalty(self, arg: float, /) -> None: ...

    @property
    def steps_scaler(self) -> float:
        """Scale factor for training step counts"""

    @steps_scaler.setter
    def steps_scaler(self, arg: float, /) -> None: ...

    def apply_step_scaling(self, new_scaler: float) -> None:
        """Set steps_scaler and scale all step-related parameters by the ratio"""

    @property
    def temporal_training(self) -> bool:
        """Whether the current trainer uses a temporal capture"""

    @property
    def temporal_auto_manual(self) -> bool:
        """Whether the temporal iteration schedule was set manually"""

    @property
    def auto_schedule_locked(self) -> bool:
        """Whether automatic training schedule reconciliation is locked"""

    @auto_schedule_locked.setter
    def auto_schedule_locked(self, arg: bool, /) -> None: ...

    @property
    def auto_schedule_static_manual_override(self) -> bool:
        """Whether static iterations have a manual override"""

    @property
    def auto_schedule_unresolved_error(self) -> str:
        """Last unresolved automatic schedule validation error"""

    @property
    def auto_schedule_generation(self) -> int:
        """Automatic schedule policy generation"""

    def reconcile_auto_schedule(self) -> bool:
        """Reconcile the training schedule with the active camera mask"""

    def set_auto_schedule_locked(self, locked: bool, resume_manual: bool = False) -> bool:
        """
        Set the automatic schedule lock and optionally resume a temporal manual schedule
        """

    def restore_auto_schedule_locked(self, locked: bool) -> bool:
        """Restore the automatic schedule lock without reconciling parameters"""

    def clear_auto_schedule_manual_override_and_reconcile(self) -> bool:
        """
        Clear the static manual override and reconcile the current camera count
        """

    def auto_scale_steps(self, image_count: int, resume_manual: bool = False) -> None:
        """
        Auto-scale schedules using active capture times for temporal training or image count for static training
        """

    @property
    def raster_backend(self) -> str:
        """Training raster backend: 3dgs or 3dgut; shares storage with legacy gut"""

    @raster_backend.setter
    def raster_backend(self, arg: str, /) -> None: ...

    @property
    def backend_capabilities(self) -> dict:
        """Verified capabilities for the selected training backend"""

    @property
    def gut(self) -> bool:
        """Enable Gaussian Unscented Transform"""

    @gut.setter
    def gut(self, arg: bool, /) -> None: ...

    @property
    def use_exposure_correction(self) -> bool:
        """Enable combined per-photo exposure correction"""

    @use_exposure_correction.setter
    def use_exposure_correction(self, arg: bool, /) -> None: ...

    @property
    def exposure_correction_grid_start_iter(self) -> int:
        """Iteration at which the local residual grid starts training"""

    @exposure_correction_grid_start_iter.setter
    def exposure_correction_grid_start_iter(self, arg: int, /) -> None: ...

    @property
    def use_bilateral_grid(self) -> bool:
        """Enable bilateral grid color correction"""

    @use_bilateral_grid.setter
    def use_bilateral_grid(self, arg: bool, /) -> None: ...

    @property
    def enable_sparsity(self) -> bool:
        """Run POPSpa sparsification after training"""

    @enable_sparsity.setter
    def enable_sparsity(self, arg: bool, /) -> None: ...

    @property
    def popspa_target_count(self) -> int: ...

    @popspa_target_count.setter
    def popspa_target_count(self, arg: int, /) -> None: ...

    @property
    def popspa_first_prune_count(self) -> int: ...

    @popspa_first_prune_count.setter
    def popspa_first_prune_count(self, arg: int, /) -> None: ...

    @property
    def popspa_sparsify_steps(self) -> int: ...

    @popspa_sparsify_steps.setter
    def popspa_sparsify_steps(self, arg: int, /) -> None: ...

    @property
    def popspa_refine_steps(self) -> int: ...

    @popspa_refine_steps.setter
    def popspa_refine_steps(self, arg: int, /) -> None: ...

    @property
    def popspa_projection_interval(self) -> int: ...

    @popspa_projection_interval.setter
    def popspa_projection_interval(self, arg: int, /) -> None: ...

    @property
    def popspa_seed(self) -> int: ...

    @popspa_seed.setter
    def popspa_seed(self, arg: int, /) -> None: ...

    @property
    def popspa_rho(self) -> float: ...

    @popspa_rho.setter
    def popspa_rho(self, arg: float, /) -> None: ...

    @property
    def popspa_erank_weight(self) -> float: ...

    @popspa_erank_weight.setter
    def popspa_erank_weight(self, arg: float, /) -> None: ...

    @property
    def popspa_thin_scale_weight(self) -> float: ...

    @popspa_thin_scale_weight.setter
    def popspa_thin_scale_weight(self, arg: float, /) -> None: ...

    @property
    def popspa_erank_epsilon(self) -> float: ...

    @popspa_erank_epsilon.setter
    def popspa_erank_epsilon(self, arg: float, /) -> None: ...

    @property
    def popspa_means_lr(self) -> float: ...

    @popspa_means_lr.setter
    def popspa_means_lr(self, arg: float, /) -> None: ...

    @property
    def popspa_scales_lr(self) -> float: ...

    @popspa_scales_lr.setter
    def popspa_scales_lr(self, arg: float, /) -> None: ...

    @property
    def popspa_opacities_lr(self) -> float: ...

    @popspa_opacities_lr.setter
    def popspa_opacities_lr(self, arg: float, /) -> None: ...

    @property
    def popspa_quaternions_lr(self) -> float: ...

    @popspa_quaternions_lr.setter
    def popspa_quaternions_lr(self, arg: float, /) -> None: ...

    @property
    def popspa_sh0_lr(self) -> float: ...

    @popspa_sh0_lr.setter
    def popspa_sh0_lr(self, arg: float, /) -> None: ...

    @property
    def popspa_shn_lr(self) -> float: ...

    @popspa_shn_lr.setter
    def popspa_shn_lr(self, arg: float, /) -> None: ...

    @property
    def popspa_ssim_weight(self) -> float: ...

    @popspa_ssim_weight.setter
    def popspa_ssim_weight(self, arg: float, /) -> None: ...

    @property
    def mip_filter(self) -> bool:
        """Enable mip filtering (anti-aliasing)"""

    @mip_filter.setter
    def mip_filter(self, arg: bool, /) -> None: ...

    @property
    def pose_opt(self) -> bool:
        """
        Refine the training camera poses during training; the refined poses replace the cameras' own
        """

    @pose_opt.setter
    def pose_opt(self, arg: bool, /) -> None: ...

    @property
    def calibration_correction(self) -> bool:
        """
        Fits a small, smooth warp to every training photo that absorbs what the calibration missed (rolling shutter, stabilization, focus breathing, a slightly wrong pose), so photos that disagree by a pixel no longer blur the scene. Starts at step 1000, scaled with the step count; evaluation scores each held-out view as rendered and, in addition, after aligning the render to the photo.
        """

    @calibration_correction.setter
    def calibration_correction(self, arg: bool, /) -> None: ...

    @property
    def ppisp(self) -> bool:
        """Enable per-pixel image signal processing"""

    @ppisp.setter
    def ppisp(self, arg: bool, /) -> None: ...

    @property
    def ppisp_exposure_from_exif(self) -> bool:
        """Seed per-frame PPISP exposure from image EXIF"""

    @ppisp_exposure_from_exif.setter
    def ppisp_exposure_from_exif(self, arg: bool, /) -> None: ...

    @property
    def ppisp_use_controller(self) -> bool:
        """Enable PPISP controller for novel view synthesis"""

    @ppisp_use_controller.setter
    def ppisp_use_controller(self, arg: bool, /) -> None: ...

    @property
    def ppisp_freeze_from_sidecar(self) -> bool:
        """Freeze PPISP learning and reuse a PPISP sidecar during training"""

    @ppisp_freeze_from_sidecar.setter
    def ppisp_freeze_from_sidecar(self, arg: bool, /) -> None: ...

    @property
    def ppisp_sidecar_path(self) -> str:
        """Path to a PPISP sidecar used for frozen PPISP training"""

    @ppisp_sidecar_path.setter
    def ppisp_sidecar_path(self, arg: str, /) -> None: ...

    @property
    def ppisp_controller_activation_step(self) -> int:
        """
        Iteration to start controller distillation (negative = default schedule)
        """

    @ppisp_controller_activation_step.setter
    def ppisp_controller_activation_step(self, arg: int, /) -> None: ...

    @property
    def resolved_ppisp_activation_step(self) -> int:
        """Resolved controller activation iteration for the current schedule"""

    @property
    def ppisp_controller_lr(self) -> float:
        """Learning rate for PPISP controller"""

    @ppisp_controller_lr.setter
    def ppisp_controller_lr(self, arg: float, /) -> None: ...

    @property
    def ppisp_freeze_gaussians(self) -> bool:
        """Freeze Gaussians during controller distillation"""

    @ppisp_freeze_gaussians.setter
    def ppisp_freeze_gaussians(self, arg: bool, /) -> None: ...

    @property
    def export_sky_shell(self) -> bool:
        """Export the learned skysphere as a separate Gaussian shell"""

    @export_sky_shell.setter
    def export_sky_shell(self, arg: bool, /) -> None: ...

    @property
    def bg_mode(self) -> BackgroundMode:
        """Background rendering mode"""

    @bg_mode.setter
    def bg_mode(self, arg: BackgroundMode, /) -> None: ...

    @property
    def bg_color(self) -> tuple[float, float, float]:
        """Background color as (r, g, b) tuple"""

    @bg_color.setter
    def bg_color(self, arg: tuple[float, float, float], /) -> None: ...

    @property
    def bg_image_path(self) -> str:
        """Path to background image"""

    @bg_image_path.setter
    def bg_image_path(self, arg: str, /) -> None: ...

    @property
    def random(self) -> bool:
        """Use random initialization instead of SfM"""

    @random.setter
    def random(self, arg: bool, /) -> None: ...

    @property
    def mask_mode(self) -> MaskMode:
        """Attention mask behavior during training"""

    @mask_mode.setter
    def mask_mode(self, arg: MaskMode, /) -> None: ...

    @property
    def invert_masks(self) -> bool:
        """Swap object and background in masks"""

    @invert_masks.setter
    def invert_masks(self, arg: bool, /) -> None: ...

    @property
    def use_alpha_as_mask(self) -> bool:
        """Use alpha channel from RGBA images as mask source"""

    @use_alpha_as_mask.setter
    def use_alpha_as_mask(self, arg: bool, /) -> None: ...

    @property
    def use_depth_loss(self) -> bool:
        """Load depth maps and use depth-map supervision during training"""

    @use_depth_loss.setter
    def use_depth_loss(self, arg: bool, /) -> None: ...

    @property
    def depth_loss_weight(self) -> float:
        """Weight for depth-map supervision"""

    @depth_loss_weight.setter
    def depth_loss_weight(self, arg: float, /) -> None: ...

    @property
    def depth_loss_mode(self) -> str:
        """
        Depth prior convention: 'ssi' (auto-detect), 'ssi-disparity', 'ssi-depth', or 'metric'
        """

    @depth_loss_mode.setter
    def depth_loss_mode(self, arg: str, /) -> None: ...

    @property
    def depth_auto_generate(self) -> bool:
        """
        Generate missing or size-mismatched depth maps with DA3 from the full-resolution images/ folder
        """

    @depth_auto_generate.setter
    def depth_auto_generate(self, arg: bool, /) -> None: ...

    @property
    def surface_consistent_depth(self) -> bool:
        """Evaluate per-fragment surface depth instead of Gaussian center depth"""

    @surface_consistent_depth.setter
    def surface_consistent_depth(self, arg: bool, /) -> None: ...

    @property
    def lidar_depth_weight(self) -> float:
        """
        Calibrated metric Huber depth loss weight for LiDAR priors (0 falls back to legacy Geman-McClure)
        """

    @lidar_depth_weight.setter
    def lidar_depth_weight(self, arg: float, /) -> None: ...

    @property
    def lidar_depth_late_floor(self) -> float:
        """
        Post-45% C1 cosine anchor floor for measured LiDAR depth (0 disables late anchors)
        """

    @lidar_depth_late_floor.setter
    def lidar_depth_late_floor(self, arg: float, /) -> None: ...

    @property
    def training_profile(self) -> str:
        """
        Training profile preset: 'sfm' or 'lidar' (flat surface Gaussians with LiDAR depth + normal supervision)
        """

    @training_profile.setter
    def training_profile(self, arg: str, /) -> None: ...

    def apply_training_profile(self, profile: str) -> None:
        """Apply a named training profile ('sfm' or 'lidar')"""

    @property
    def training_schedule(self) -> str:
        """
        Training schedule preset: 'fast' (16k steps, sublinear above 300 images) or 'linear' (classic 30k steps, 10k per 100 images)
        """

    @training_schedule.setter
    def training_schedule(self, arg: str, /) -> None: ...

    @property
    def supports_training_schedule(self) -> bool:
        """
        Whether these settings can train on the fast schedule: MRNF without GUT, LiDAR, frozen geometry and temporal data
        """

    @property
    def flat_init(self) -> bool:
        """
        Initialize Gaussians as flat surfels aligned to point cloud surface normals
        """

    @flat_init.setter
    def flat_init(self, arg: bool, /) -> None: ...

    @property
    def flat_init_ratio(self) -> float:
        """Initial normal-to-tangent thickness ratio when flat_init is enabled"""

    @flat_init_ratio.setter
    def flat_init_ratio(self, arg: float, /) -> None: ...

    @property
    def flat_init_tangent_scale(self) -> float:
        """
        Tangent disk scale multiplier relative to local kNN spacing when flat_init is enabled
        """

    @flat_init_tangent_scale.setter
    def flat_init_tangent_scale(self, arg: float, /) -> None: ...

    @property
    def max_flatness_ratio(self) -> float:
        """
        Hard cap on s_min/s_mid flatness ratio enforced during training (0 disables)
        """

    @max_flatness_ratio.setter
    def max_flatness_ratio(self, arg: float, /) -> None: ...

    @property
    def max_elongation_ratio(self) -> float:
        """
        Upper cap on s_max/s_mid elongation ratio enforced during training to tame needle-shaped Gaussians (<= 1 disables)
        """

    @max_elongation_ratio.setter
    def max_elongation_ratio(self, arg: float, /) -> None: ...

    @property
    def use_lidar_priors(self) -> bool:
        """
        Project metric depth and surface normal priors on GPU directly from the seed LiDAR point cloud
        """

    @use_lidar_priors.setter
    def use_lidar_priors(self, arg: bool, /) -> None: ...

    @property
    def lidar_solid_field(self) -> bool:
        """
        Enable LiDAR Solid Field (analytic TSDF, foreground/sky labels, planar gap bridging)
        """

    @lidar_solid_field.setter
    def lidar_solid_field(self, arg: bool, /) -> None: ...

    @property
    def lidar_solid_opacity(self) -> float:
        """
        Band-restricted opacity completeness weight on verified LiDAR solid surfaces (0 disables)
        """

    @lidar_solid_opacity.setter
    def lidar_solid_opacity(self, arg: float, /) -> None: ...

    @property
    def use_normal_loss(self) -> bool:
        """Load normal maps and use normal-map supervision during training"""

    @use_normal_loss.setter
    def use_normal_loss(self, arg: bool, /) -> None: ...

    @property
    def normal_auto_generate(self) -> bool:
        """
        Generate missing or size-mismatched maps with DA3 from the full-resolution images/ folder so they work at every training resolution
        """

    @normal_auto_generate.setter
    def normal_auto_generate(self, arg: bool, /) -> None: ...

    @property
    def normal_loss_weight(self) -> float:
        """Weight for prior normal supervision"""

    @normal_loss_weight.setter
    def normal_loss_weight(self, arg: float, /) -> None: ...

    @property
    def normal_prior_depth_weight(self) -> float:
        """
        Weight for depth-derived normal prior loss (-1 auto: 0 when metric Huber LiDAR depth is active, else normal_loss_weight; 0 disables)
        """

    @normal_prior_depth_weight.setter
    def normal_prior_depth_weight(self, arg: float, /) -> None: ...

    @property
    def normal_consistency_weight(self) -> float:
        """Weight for depth-normal consistency supervision"""

    @normal_consistency_weight.setter
    def normal_consistency_weight(self, arg: float, /) -> None: ...

    @property
    def normal_flatten_weight(self) -> float:
        """Min-axis scale flattening weight while normal supervision is active"""

    @normal_flatten_weight.setter
    def normal_flatten_weight(self, arg: float, /) -> None: ...

    @property
    def normal_start_fraction(self) -> float:
        """Fraction of total iterations at which normal supervision starts"""

    @normal_start_fraction.setter
    def normal_start_fraction(self, arg: float, /) -> None: ...

    @property
    def normal_end_fraction(self) -> float:
        """
        Fraction of total iterations at which normal supervision stops; 1.0 keeps it on until the end
        """

    @normal_end_fraction.setter
    def normal_end_fraction(self, arg: float, /) -> None: ...

    @property
    def normal_loss_space(self) -> str:
        """
        Normal prior coordinate space: 'auto', 'camera-opencv', 'camera-opengl', or 'world'
        """

    @normal_loss_space.setter
    def normal_loss_space(self, arg: str, /) -> None: ...

    @property
    def undistort(self) -> bool:
        """
        Remove lens distortion before training: each image and its mask, depth and normal map are resampled once from full resolution into a distortion-free pinhole camera, which training then uses. Alternative to --gut for distorted or non-pinhole cameras
        """

    @undistort.setter
    def undistort(self, arg: bool, /) -> None: ...

    @property
    def eval_space(self) -> EvalSpace:
        """
        Reference images for evaluation with --undistort: distorted = the original images, with the render warped into the original lens; undistorted = the undistorted training images
        """

    @eval_space.setter
    def eval_space(self, arg: EvalSpace, /) -> None: ...

    @property
    def eval_bit_depth(self) -> EvalBitDepth:
        """
        Grid the render is quantized to before evaluation metrics: auto = each reference image's own encoding (8-bit, 16-bit or float)
        """

    @eval_bit_depth.setter
    def eval_bit_depth(self, arg: EvalBitDepth, /) -> None: ...

    @property
    def save_steps(self) -> list[int]:
        """List of iterations at which to save the project (project.licht)"""

    @property
    def keep_all_checkpoints(self) -> bool:
        """
        Keep every training checkpoint; otherwise replace the superseded checkpoint and preserve existing history
        """

    @keep_all_checkpoints.setter
    def keep_all_checkpoints(self, arg: bool, /) -> None: ...

    def add_save_step(self, step: int) -> None:
        """Add a save step (ignored if duplicate)"""

    def remove_save_step(self, step: int) -> None:
        """Remove a save step"""

    def clear_save_steps(self) -> None:
        """Clear all save steps"""

    @property
    def eval_steps(self) -> list[int]:
        """List of iterations at which to run evaluation"""

    def add_eval_step(self, step: int) -> None:
        """Add an eval step (ignored if duplicate)"""

    def remove_eval_step(self, step: int) -> None:
        """Remove an eval step"""

    def clear_eval_steps(self) -> None:
        """Clear all eval steps"""

def optimization_params() -> OptimizationParams:
    """Get the optimization parameters object"""

class DatasetParams:
    def __init__(self) -> None: ...

    @property
    def __property_group__(self) -> str:
        """Property group identifier"""

    def get(self, name: str) -> object:
        """Get property value by name"""

    def set(self, name: str, value: object) -> None:
        """Set property value by name"""

    def prop_info(self, prop_id: str) -> dict:
        """Get metadata for a property"""

    def properties(self) -> list:
        """List all properties with their current values"""

    def get_all_properties(self) -> dict:
        """Get all property descriptors as Python Property objects"""

    def has_params(self) -> bool:
        """Check if TrainerManager is available"""

    def can_edit(self) -> bool:
        """Check if dataset params can be edited (before training starts)"""

    @property
    def data_path(self) -> str:
        """Path to training data directory"""

    @property
    def output_path(self) -> str:
        """Path for output files"""

    @property
    def images(self) -> str:
        """Subfolder name containing images"""

    @property
    def init_path(self) -> str:
        """
        Training initialization file; empty when training starts from the dataset's points
        """

    @property
    def test_every(self) -> int:
        """Use every Nth image for testing"""

    @test_every.setter
    def test_every(self, arg: int, /) -> None: ...

    @property
    def resize_factor(self) -> int:
        """Image resize factor (-1 = auto)"""

    @resize_factor.setter
    def resize_factor(self, arg: int, /) -> None: ...

    @property
    def max_width(self) -> int:
        """Maximum image width in pixels; 0 disables the cap"""

    @max_width.setter
    def max_width(self, arg: int, /) -> None: ...

    @property
    def min_track_length(self) -> int:
        """Minimum COLMAP sparse point track length; 0 disables filtering"""

    @min_track_length.setter
    def min_track_length(self, arg: int, /) -> None: ...

    @property
    def dataloader_seed(self) -> int:
        """Seed controlling training image shuffle order"""

    @dataloader_seed.setter
    def dataloader_seed(self, arg: int, /) -> None: ...

    @property
    def use_cpu_cache(self) -> bool:
        """Cache images in CPU memory"""

    @use_cpu_cache.setter
    def use_cpu_cache(self, arg: bool, /) -> None: ...

    @property
    def use_16bit_color(self) -> bool:
        """Train with 16-bit color images (HDR); caches losslessly as JPEG 2000"""

    @use_16bit_color.setter
    def use_16bit_color(self, arg: bool, /) -> None: ...

    @property
    def sharpen_kernel(self) -> str:
        """Training image sharpening filter: 'usm', 'laplacian4' or 'laplacian8'"""

    @sharpen_kernel.setter
    def sharpen_kernel(self, arg: str, /) -> None: ...

    @property
    def sharpen_amount(self) -> float:
        """Strength of training image sharpening, 0 to 5; 0 turns it off"""

    @sharpen_amount.setter
    def sharpen_amount(self, arg: float, /) -> None: ...

    @property
    def sharpen_radius(self) -> float:
        """Blur sigma of the usm kernel in pixels of the resized image, 0.3 to 10"""

    @sharpen_radius.setter
    def sharpen_radius(self, arg: float, /) -> None: ...

    @property
    def sharpen_threshold(self) -> float:
        """Luma differences below this value (0 to 1) stay unsharpened"""

    @sharpen_threshold.setter
    def sharpen_threshold(self, arg: float, /) -> None: ...

    @property
    def input_lut(self) -> str:
        """
        Color conversion of the dataset images, evaluation included: 'builtin:<profile>' or a .cube path; empty keeps the stored colors
        """

    @input_lut.setter
    def input_lut(self, arg: str, /) -> None: ...

    @property
    def centralize_dataset(self) -> str:
        """
        Dataset centralization mode used for the last load: 'off', 'by_pointcloud', 'by_cameras'
        """

    @property
    def camera_groups(self) -> list:
        """
        Per-camera mask target groups in the loaded dataset (camera folder or COLMAP camera ID)
        """

    @property
    def camera_masks(self) -> list:
        """Active static per-camera masks (--camera-mask=[CAMERA:]FILE)"""

    def set_camera_masks(self, specs: Sequence) -> None:
        """
        Replace and apply static per-camera masks onto the loaded dataset cameras
        """

    def add_camera_mask(self, camera: str, file: str) -> None:
        """Add a static per-camera mask (empty camera targets all cameras)"""

    def remove_camera_mask(self, index: int) -> None:
        """Remove a static per-camera mask by index"""

    def clear_camera_masks(self, camera: str | None = None) -> None:
        """Clear all static per-camera masks, or only those targeting `camera`"""

def dataset_params() -> DatasetParams:
    """Get the dataset parameters object"""

def on_property_change(property_path: str, callback: Callable) -> int:
    """
    Register a callback for property changes. Returns subscription ID.
    Usage: lf.on_property_change('optimization.means_lr', lambda old, new: print(f'{old} -> {new}'))
    """

def unsubscribe_property_change(subscription_id: int) -> None:
    """Unsubscribe from property change notifications"""

def property_callback(property_path: str) -> object:
    """
    Decorator for property change handlers.
    Usage: @lf.property_callback('optimization.means_lr')
           def on_lr_change(old_val, new_val): ...
    """

def sample_training_preview_pose() -> tuple[Tensor, Tensor, Tensor]:
    """
    Sample positions, rotations and opacity logits for the current temporal training hook.
    """

def get_scene() -> scene.Scene | None:
    """Get the current scene (None if not available)"""

def get_scene_generation() -> int:
    """Get current scene generation counter (for validity checking)"""

def get_scene_mutation_flags() -> int:
    """Get accumulated scene mutation flags"""

def consume_scene_mutation_flags() -> int:
    """Get and clear accumulated scene mutation flags"""

def run(path: str) -> None:
    """Execute a Python script file"""

def list_scene() -> None:
    """Print the scene graph tree"""

def on_frame(callback: Callable, duration_s: object | None = None) -> None:
    """
    Register a frame callback with an optional positive lifetime in seconds (defaults to 10 seconds).
    """

def set_frame_callback(callback: Callable, duration_s: object | None = None) -> None:
    """
    Register a frame callback with an optional positive lifetime in seconds (defaults to 10 seconds).
    """

def stop_animation() -> None:
    """Stop any running animation (clears frame callback)"""

def on_scene_time(callback: Callable) -> None:
    """
    Register a callback evaluated with the absolute scene clip time (seconds)
    """

def clear_scene_time() -> None:
    """Clear the scene-time callback"""

def colormap(values: Tensor, name: str = 'jet') -> Tensor:
    """
    Apply colormap to [N] values in [0,1], returns [N,3] RGB tensor on same device
    """

def mat4(rows: Sequence[Sequence[float]]) -> Tensor:
    """Create a 4x4 matrix tensor from nested list [[r0], [r1], [r2], [r3]]"""

def help() -> None:
    """Show help for lichtfeld module"""

class DatasetInfo:
    """Information about a dataset directory"""

    @property
    def base_path(self) -> str:
        """Root directory of the dataset"""

    @property
    def images_path(self) -> str:
        """Path to the images directory"""

    @property
    def sparse_path(self) -> str:
        """Path to the COLMAP sparse reconstruction"""

    @property
    def masks_path(self) -> str:
        """Path to the masks directory"""

    @property
    def depths_path(self) -> str:
        """Path to the depth maps directory"""

    @property
    def has_masks(self) -> bool:
        """Whether the dataset includes masks"""

    @property
    def has_depths(self) -> bool:
        """Whether the dataset includes depth maps"""

    @property
    def image_count(self) -> int:
        """Number of images in the dataset"""

    @property
    def mask_count(self) -> int:
        """Number of masks in the dataset"""

    @property
    def depth_count(self) -> int:
        """Number of depth maps in the dataset"""

    def __repr__(self) -> str: ...

def build_splat_lod_hierarchy(source: object | None = None, ratio: float = 0.5, lod_base: float = 2.0, opacity_prune_threshold: float = 0.10000000149011612, max_levels: int | None = None, min_points: int = 1, progress: object | None = None) -> object:
    """
    Build a script-side multi-level LOD hierarchy from SplatData or a scene node.
    """

def detect_dataset_info(path: str, images_path: str | None = None) -> DatasetInfo:
    """
    Detect dataset information from a directory path; images_path replaces the detected images folder
    """

def is_dataset_path(path: str) -> bool:
    """Check whether a path can be treated as a dataset source"""

class CheckpointHeader:
    """Information from a checkpoint file header"""

    @property
    def iteration(self) -> int: ...

    @property
    def num_gaussians(self) -> int: ...

    @property
    def sh_degree(self) -> int: ...

    def __repr__(self) -> str: ...

def read_checkpoint_header(path: str) -> CheckpointHeader | None:
    """Read checkpoint header information (None if failed)"""

class CheckpointParams:
    """Training parameters from a checkpoint"""

    @property
    def dataset_path(self) -> str: ...

    @property
    def output_path(self) -> str: ...

    def __repr__(self) -> str: ...

def read_checkpoint_params(path: str) -> CheckpointParams | None:
    """Read training parameters from a checkpoint (None if failed)"""

def detect_scene_apriltags(family: str = 'tag36h11', min_views: int = 2, min_parallax_deg: float = 1.5, max_reprojection_error_px: float = 3.0, max_hamming: int = 1, min_decision_margin: float = 25.0, active_cameras_only: bool = False, max_image_width: int = 0) -> dict:
    """
    Detect and triangulate AprilTags from a background editor script; viewer-thread calls are rejected
    """

def scale_scene_by_apriltags(constraints: Sequence[tuple[int, int, float]], family: str = 'tag36h11', inlier_relative_threshold: float = 0.02, inlier_absolute_threshold: float = 0.0, min_inliers: int = 1, min_inlier_ratio: float = 0.5, min_views: int = 2, min_parallax_deg: float = 1.5, max_reprojection_error_px: float = 3.0, max_hamming: int = 1, min_decision_margin: float = 25.0, active_cameras_only: bool = False, max_image_width: int = 0, manifest_path: str = '', apply_to_scene: bool = True, targets: Sequence[str] = []) -> dict:
    """
    Calibrate the complete scene from a background editor script. Explicit targets allow partial scaling; viewer-thread calls are rejected
    """

__all__: tuple = ('context', 'gaussians', 'session', 'get_scene', 'Tensor', 'Hook', 'ScopedHandler', 'SplatSimplifyResult', 'SplatSimplifyMergeTree', 'on_training_start', 'on_iteration_start', 'on_post_step', 'on_pre_optimizer_step', 'on_training_end', 'on_save_start', 'on_save_end', 'mesh_to_splat', 'is_mesh2splat_active', 'get_mesh2splat_progress', 'get_mesh2splat_stage', 'get_mesh2splat_error', 'simplify_splats', 'simplify_splat_data_with_history', 'build_splat_lod_hierarchy', 'cancel_splat_simplify', 'is_splat_simplify_active', 'get_splat_simplify_progress', 'get_splat_simplify_stage', 'get_splat_simplify_error', 'on_frame', 'stop_animation', 'on_scene_time', 'clear_scene_time', 'run', 'list_scene', 'mat4', 'colormap', 'help', 'scene', 'io', 'media', 'packages', 'mcp', 'shaders')
