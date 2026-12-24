"""Native calibrated camera tracking"""

from collections.abc import Callable, Mapping, Sequence
from typing import overload

import lichtfeld
import lichtfeld.capture


DEPTH_PRODUCTION_TOKENS: int = 972

@overload
def inspect_recording(video: str, vendor: str = 'auto') -> object:
    """
    Read embedded vendor calibration and sensor metadata without decoding video.
    """

@overload
def inspect_recording(videos: Sequence[str], vendor: str = 'auto') -> object:
    """
    Read combined calibration and metadata across multiple videos without decoding video.
    """

def discover_video_files(path: str) -> list[str]:
    """
    Discover naturally ordered SLAM video files from a file or folder (including camera/clip subdirectories).
    """

def resolve_capture_path(path: str) -> str:
    """
    Resolve a SLAM capture file or folder (.mp4, .mov, .insv, .osv, .mcap, .bag, Tersus/SHARE folder, multi-video folder, or image sequence) without matching training datasets.
    """

def classify_capture_drop(paths: Sequence[str]) -> dict:
    """
    Classify a mixed drag-and-drop list into SLAM videos, LiDAR containers (.mcap/.bag), image sequences, calibration JSON, and masks.
    """

class Session:
    def __init__(self) -> None: ...

    def start(self, video: object, calibration: str = '', width: int = 1920, fps: float = 30.0, realtime: bool = False, use_orientation: bool = True, depth_detail: bool = True, decoder: str = 'auto', progressive_depth: bool = True, maximum_frames: int = 0, color_matrix: str = 'legacy', feature_overlap: bool = True, camera_vendor: str = 'auto', start_time: float = 0.0, depth_method: str = 'auto', learned_depth_refinement: bool = True, learned_depth_refinement_sources: int = 5, learned_depth_refinement_diverse: bool = True, learned_depth_refinement_pyramid: bool = True, surface_policy: str = 'balanced', final_drain_budget_seconds: float = 30.0, no_dense: bool = False, feature_extract_width: int = 0, sift_octaves: int = 4, sift_filter_max_extrema: int = 4000, sift_pipeline_overlap: bool = True, tracker_cpu_affinity: bool = False, save_camera_images: bool = False, final_sparse_ba_budget_seconds: float = 85.0, rig_display_interval_s: float = 0.5, gravity_leveling: bool = True, depth_calibration: str = 'scale', depth_view_gate: str = 'permissive', depth_tokens: int = 972, surface_consolidation: str = 'on', rig_face_size: int = 512, capture_range: lichtfeld.capture.CaptureRange | None = None, capture_masks: lichtfeld.capture.CaptureMaskSpec | None = None, videos: Sequence[str] = [], bulk_publish_interval: float = 0.2, parallel_submap_workers: int = 0, auto_order_clips: bool = True, auto_dynamic_mask: bool = False, work_directory: str = '', packed_fisheye_layout: str = '', reverse_packed_lenses: bool = False, assume_equirectangular: bool = False, capture_source: lichtfeld.capture.CaptureSource | None = None, operator_mask: bool = True, *, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}, ignore_sky: bool = True) -> None: ...

    def gravity_alignment(self) -> dict: ...

    def pause(self, paused: bool) -> None: ...

    def stop(self) -> None: ...

    def set_followed_submap(self, chunk_index: int = -1) -> None:
        """
        Select which submap worker (-1 = auto) streams live 3D map and preview during parallel tracking.
        """

    @property
    def followed_submap(self) -> int: ...

    def propose_keyframes(self, sharp_only: bool = True, min_sharpness_ratio: float = 0.800000011920929, spatial_select: bool = True, max_overlap_pct: float = 70.0, target_max_frames: int = 0, default_export_fps: float = 2.0, target_export_fps: float = 0.0, use_tracked_trajectory: bool = True) -> dict:
        """
        Propose sharp, spatially distinct frames post-hoc for 3DGS dataset creation using target_export_fps (or default_export_fps) without an artificial frame cap.
        """

    def export_colmap(self, output_dir: str, max_points: int = 4000000, frame_selection: dict | None = None, *, binary: bool = True, undistort: bool = False, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}, progress: Callable | None = None, output_transform: Sequence[float] | None = None, cancel: lichtfeld.capture.OpenCancellation | None = None) -> str:
        """
        Export a COLMAP dataset with optional image and mask undistortion, HDR video tone mapping to SDR, progress(phase, completed, total), and cooperative cancellation via capture.OpenCancellation. Phases: 0 preparation, 1 images, 2 masks, 3 undistortion, 4 sparse model. output_transform optionally places the gravity-aligned dataset using a column-major 4x4 similarity matrix.
        """

    def handoff_to_scene(self, image_cache_dir: str = '', max_points: int = 0, frame_selection: dict | None = None, *, output_transform: Sequence[float] | None = None, cancel: lichtfeld.capture.OpenCancellation | None = None) -> dict:
        """
        Zero-copy in-memory SLAM -> 3DGS scene handoff skipping disk COLMAP round-trip. output_transform optionally places the gravity-aligned dataset using a column-major 4x4 similarity matrix.
        """

    def trajectory(self) -> list:
        """Final/current camera-to-world poses in processing-frame order"""

    def snapshot(self, since: int = 18446744073709551615) -> object: ...

    def release_finished_resources(self) -> None:
        """
        Release heavy point/image/depth buffers retained after session completion
        """

    def covisibility(self) -> list:
        """
        Keyframe covisibility: pair index, timestamp, neighbours (other pair, shared landmarks) sorted descending
        """

    def keyframe_samples(self, since_pair_index: int = 0) -> list:
        """
        Display samples at or after since_pair_index with latest published poses; OpenCV camera-to-world row-major c2w
        """

    def keyframe_sample_changes(self, since_revision: int = 0) -> dict: ...

    def covisibility_changes(self, since_revision: int = 0) -> dict: ...

    @property
    def pose_revision(self) -> int:
        """Increments when published keyframe poses change"""

def point_bounds(points: lichtfeld.Tensor) -> list[list[float]]: ...

class ScenePublisher:
    def __init__(self, record_presentations: bool = False) -> None: ...

    def publish(self, session: Session, publish_dense: bool = True) -> bool: ...

    def sync_proposed_cameras(self, session: Session, selected_ids: Sequence[int] | None = None) -> int: ...

    def tick_visuals(self) -> bool: ...

    def dataset_output_transform(self) -> list[float] | None:
        """
        Capture the SLAM root placement relative to gravity alignment (column-major matrix).
        """

    def viewport_state(self) -> dict: ...

    def presentation_receipts(self) -> list: ...

    def render_cache_stats(self) -> dict: ...

    def set_lidar_color(self, enabled: bool) -> None: ...

    def lidar_color(self) -> bool: ...

    def set_transient(self, enabled: bool) -> None: ...

    def transient(self) -> bool: ...

    def set_color_mode(self, mode: str) -> None: ...

    def color_mode(self) -> str: ...

    def set_cutaway_mode(self, mode: str) -> None: ...

    def cutaway_mode(self) -> str: ...

    def ceiling_cutaway_active(self) -> bool: ...

    def set_camera_color_mode(self, mode: str) -> None: ...

    def camera_color_mode(self) -> str: ...

    def set_timeline_hover_time(self, timestamp: float | None = None) -> None: ...

    def set_hovered_loop_arc(self, arc: tuple[float, float] | None = None) -> None: ...

    def set_hovered_legend_bucket(self, bucket: int | None = None) -> None: ...

    def visual_options(self) -> dict: ...

    def set_visual_options(self, options: dict) -> None: ...

    def release_gpu_resources(self) -> None:
        """Release resident GPU/host caches held by the SLAM scene publisher"""

    @property
    def name(self) -> str: ...

class RecordingPlaybackSnapshot:
    @property
    def revision(self) -> int: ...

    @property
    def running(self) -> bool: ...

    @property
    def loading(self) -> bool: ...

    @property
    def paused(self) -> bool: ...

    @property
    def finished(self) -> bool: ...

    @property
    def lens_count(self) -> int: ...

    @property
    def timestamp(self) -> float: ...

    @property
    def duration(self) -> float: ...

    @property
    def pair_skew_ns(self) -> int: ...

    @property
    def error(self) -> str: ...

    @property
    def preview(self) -> list: ...

    @property
    def source_pts(self) -> list[int]: ...

    @property
    def stream_indices(self) -> list[int]: ...

    @property
    def source_time_base_num(self) -> list[int]: ...

    @property
    def source_time_base_den(self) -> list[int]: ...

class RecordingPlayback:
    def __init__(self) -> None: ...

    def open(self, video: str, vendor: str = 'auto', width: int = 640, allow_proxy: bool = False, assume_equirectangular: bool = False, *, exact_video_times: bool = False, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> None: ...

    def play(self) -> None: ...

    def pause(self) -> None: ...

    def stop(self) -> None: ...

    def seek(self, timestamp: float, approximate: bool = False) -> None: ...

    def close(self) -> None: ...

    def has_pending_seek(self, displayed_revision: int) -> bool: ...

    def snapshot(self) -> RecordingPlaybackSnapshot: ...
