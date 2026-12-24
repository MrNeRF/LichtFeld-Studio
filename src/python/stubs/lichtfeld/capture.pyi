"""Unified capture source, range, and SAM 2 range masking"""

from collections.abc import Mapping, Sequence
import enum
from typing import overload

import lichtfeld


class FrameExtractionControl:
    """
    Progress and cancellation for a frame export. Use a fresh control for each run.
    """

    def __init__(self) -> None: ...

    def reset_progress(self) -> None: ...

    def cancel(self) -> None: ...

    @property
    def cancelled(self) -> bool: ...

    @property
    def progress(self) -> float: ...

class OpenCancellation:
    """Cancellation handle for opening or updating a capture source."""

    def __init__(self) -> None: ...

    def cancel(self) -> bool: ...

class CaptureSpan:
    """Time interval in canonical capture seconds."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, start: float = 0.0, end: float = -1.0) -> None: ...

    @property
    def start(self) -> float: ...

    @start.setter
    def start(self, arg: float, /) -> None: ...

    @property
    def end(self) -> float: ...

    @end.setter
    def end(self, arg: float, /) -> None: ...

    def __repr__(self) -> str: ...

class CaptureDensityMode(enum.Enum):
    ALL = 0

    EVERY_NTH = 1

    BY_DISTANCE = 2

    FPS = 3

    SHARPEST_IN_WINDOW = 4

class CaptureRange:
    """
    Canonical time range, exclusions, and density rule shared by extraction, masking, and SLAM.
    """

    def __init__(self) -> None: ...

    @property
    def in_time(self) -> float: ...

    @in_time.setter
    def in_time(self, arg: float, /) -> None: ...

    @property
    def out_time(self) -> float: ...

    @out_time.setter
    def out_time(self, arg: float, /) -> None: ...

    @property
    def excluded_spans(self) -> list[CaptureSpan]: ...

    @excluded_spans.setter
    def excluded_spans(self, arg: Sequence[CaptureSpan], /) -> None: ...

    @property
    def density(self) -> CaptureDensityMode: ...

    @density.setter
    def density(self, arg: CaptureDensityMode, /) -> None: ...

    @property
    def clip_density(self) -> list[tuple[int, CaptureDensityMode]]: ...

    @clip_density.setter
    def clip_density(self, arg: Sequence[tuple[int, CaptureDensityMode]], /) -> None: ...

    @property
    def clip_density_param(self) -> list[tuple[int, float]]: ...

    @clip_density_param.setter
    def clip_density_param(self, arg: Sequence[tuple[int, float]], /) -> None: ...

    @property
    def every_n(self) -> int: ...

    @every_n.setter
    def every_n(self, arg: int, /) -> None: ...

    @property
    def min_distance_m(self) -> float: ...

    @min_distance_m.setter
    def min_distance_m(self, arg: float, /) -> None: ...

    @property
    def min_angle_deg(self) -> float: ...

    @min_angle_deg.setter
    def min_angle_deg(self, arg: float, /) -> None: ...

    @property
    def target_fps(self) -> float: ...

    @target_fps.setter
    def target_fps(self, arg: float, /) -> None: ...

    def normalize(self, duration: float = -1.0) -> None: ...

    def set_in(self, time_s: float, duration: float = -1.0) -> None: ...

    def set_out(self, time_s: float, duration: float = -1.0) -> None: ...

    def reset(self, duration: float = -1.0) -> None: ...

    def exclude_span(self, start_s: float, end_s: float, duration: float = -1.0) -> None: ...

    def restore_span(self, start_s: float, end_s: float) -> None: ...

    def remove_excluded_span(self, index: int) -> bool: ...

    def split_or_join_at(self, time_s: float, duration: float, cut_half_width_s: float = 0.25) -> None: ...

    def kept_segments(self, duration: float = -1.0) -> list[CaptureSpan]: ...

    def is_time_kept(self, time_s: float, tolerance_s: float = 1e-06) -> bool: ...

    def is_time_excluded(self, time_s: float, tolerance_s: float = 1e-06) -> bool: ...

    def is_default(self, duration: float = -1.0) -> bool: ...

    def select_frame_indices(self, frame_times: Sequence[float], positions: Sequence[Sequence[float]] = [], yaws_rad: Sequence[float] = [], sharpness: Sequence[float] = []) -> list[int]: ...

class CaptureMaskSpec:
    """
    Unified per-lens and per-frame valid-pixel mask stack (255=valid, 0=masked) fed into SLAM & export.
    """

    def __init__(self) -> None: ...

    @property
    def enable_lens_circle(self) -> bool: ...

    @enable_lens_circle.setter
    def enable_lens_circle(self, arg: bool, /) -> None: ...

    @property
    def lens_circle_radius_fraction(self) -> float: ...

    @lens_circle_radius_fraction.setter
    def lens_circle_radius_fraction(self, arg: float, /) -> None: ...

    def set_lens_circle_radius_fraction(self, lens: int, fraction: float) -> None:
        """
        Set an explicit per-lens valid circle radius fraction relative to min(width, height).
        """

    def effective_circle_radius_fraction(self, lens: int, default_fraction: float = 0.0) -> float:
        """Resolve the effective valid circle radius fraction for a lens."""

    @property
    def enable_rim_occluder(self) -> bool: ...

    @enable_rim_occluder.setter
    def enable_rim_occluder(self, arg: bool, /) -> None: ...

    def set_static_lens_mask(self, lens: int, mask: lichtfeld.Tensor) -> None:
        """
        Set static per-lens valid-pixel mask (uint8 2D tensor, nonzero=valid, 0=masked).
        """

    def set_static_lens_unmask(self, lens: int, mask: lichtfeld.Tensor) -> None:
        """
        Set static per-lens erase/unmask mask (uint8 2D tensor, nonzero=erased across all frames).
        """

    def set_static_lens_mask_file(self, lens: int, path: str) -> bool:
        """Load a static per-lens valid-pixel mask image from disk."""

    def add_static_lens_mask_file(self, lens: int, path: str) -> bool:
        """
        Combine another static per-lens valid-pixel mask image additively from disk.
        """

    def load_mask_directory(self, lens: int, dir_path: str) -> int:
        """
        Attach naturally ordered per-frame mask images from a directory for the given lens.
        """

    def clear_static_lens_mask(self, lens: int) -> None: ...

    def set_clip_mask(self, lens: int, first: int, stop: int, mask: lichtfeld.Tensor) -> None: ...

    def set_clip_unmask(self, lens: int, first: int, stop: int, mask: lichtfeld.Tensor) -> None: ...

    def set_frame_mask(self, lens: int, frame_index: int, mask: lichtfeld.Tensor, replaces_static: bool = False, unmask: lichtfeld.Tensor | None = None) -> None:
        """
        Set per-frame valid-pixel mask (uint8 2D tensor, nonzero=valid, 0=masked).
        """

    def set_frame_mask_path(self, lens: int, frame_index: int, path: str) -> None: ...

    def clear_frame_masks(self, lens: int) -> None: ...

    def merge_job(self, job: CaptureMaskRangeJob) -> None:
        """
        Copy all tracked per-frame preview masks and native mask paths from a CaptureMaskRangeJob.
        """

    def merge_operator_job(self, job: CaptureOperatorMaskJob) -> None:
        """Copy automatic operator masks from a completed CaptureOperatorMaskJob."""

    @property
    def has_automatic_masks(self) -> bool: ...

    @property
    def automatic_masks_partial(self) -> bool: ...

    @automatic_masks_partial.setter
    def automatic_masks_partial(self, arg: bool, /) -> None: ...

    @property
    def has_external_masks(self) -> bool: ...

    def frame_mask_count(self, lens: int = 0) -> int: ...

    def is_pixel_valid(self, lens: int, frame_index: int, u_norm: float, v_norm: float, clearance_px: int = 0) -> bool: ...

class CaptureMaskRangeJob:
    """
    Async SAM 2 video-sequence masking job operating on a CaptureSource + CaptureRange.
    """

    def cancel(self) -> None: ...

    def wait(self) -> None: ...

    @property
    def lens(self) -> int: ...

    def status(self) -> dict: ...

    def coverage(self) -> list: ...

    def preview_mask(self, source_frame: int) -> object: ...

    def mask_paths(self) -> dict: ...

    def mask_count(self) -> int: ...

    def populate_mask_spec(self, spec: CaptureMaskSpec) -> None: ...

class CaptureOperatorMaskJob:
    """
    Async automatic camera-operator detection and tracking job for dual-fisheye video CaptureSources.
    """

    def cancel(self) -> None: ...

    def wait(self) -> None: ...

    def status(self) -> dict: ...

    def live_preview(self) -> tuple: ...

    def preview_mask(self, lens: int, source_frame: int, width: int = 364, height: int = 364) -> object: ...

    def masked_fraction(self, lens: int) -> float: ...

    def frame_count(self, lens: int) -> int: ...

    def masked_pair_count(self) -> int: ...

    def masked_frame_indices(self, lens: int) -> list[int]: ...

    def coverage(self, lens: int) -> list[tuple[int, bool]]: ...

    def populate_mask_spec(self, spec: CaptureMaskSpec) -> None: ...

class CaptureSource:
    """
    Unified random-access capture source over MCAP, video, dual-fisheye recordings, and image folders.
    """

    @property
    def kind(self) -> str: ...

    @property
    def path(self) -> str: ...

    @property
    def duration(self) -> float: ...

    @property
    def lens_count(self) -> int: ...

    @property
    def clip_count(self) -> int: ...

    def without_video(self, index: int, cancellation: OpenCancellation | None = None) -> CaptureSource:
        """
        Rebuild a video source without the selected clip, reusing unchanged clip metadata.
        """

    def with_videos(self, paths: Sequence[str], cancellation: OpenCancellation | None = None) -> CaptureSource:
        """
        Rebuild a video source with the given clip paths, reusing cached probes for unchanged clips.
        """

    @property
    def video_paths(self) -> list[str]: ...

    def clips(self) -> list: ...

    def clip_index_for_frame(self, frame_index: int) -> int: ...

    def clip_index_for_time(self, time_s: float) -> int: ...

    @property
    def start_time_ns(self) -> int: ...

    @property
    def has_preview_point_cloud(self) -> bool: ...

    @property
    def preview_point_cloud_path(self) -> str: ...

    def metadata(self) -> object: ...

    def lenses(self) -> list: ...

    def frame_count(self, lens: int = 0) -> int: ...

    def frame_time(self, lens: int, frame_index: int) -> float: ...

    def frame_times(self, lens: int = 0) -> list[float]: ...

    def nearest_frame(self, lens: int, time_s: float) -> int: ...

    def capture_time(self, raw_timestamp_ns: int) -> float: ...

    def image_frame_path(self, lens: int, frame_index: int) -> str:
        """Original path for an image-folder frame, or an empty string."""

    def read_encoded(self, lens: int, frame_index: int) -> bytes: ...

    def set_color_options(self, *, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> None:
        """
        Set the input color conversion used by previews, exports and mask tracking: 'auto', 'original', 'hdr_to_sdr', 'builtin:<id>' (see log_profiles()) or the path of a 3D .cube LUT. clip_color_transforms maps the paths of individual videos to their own conversion.
        """

    def color_options(self) -> dict: ...

    def read_preview(self, lens: int, frame_index: int, max_dim: int = 364, *, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> object: ...

    def odometry(self) -> object: ...

    def load_preview_point_cloud(self, keep_every: int = 1) -> object: ...

    def compute_sharpness(self, lens: int = 0, max_dim: int = 364, stride: int = 1, first: int = 0, stop: int = 18446744073709551615) -> list[float]: ...

    def select_frames(self, range: CaptureRange, lens: int = 0) -> list[int]: ...

    def export_frames(self, range: CaptureRange, output_dir: str, format: str = 'jpg', jpeg_quality: int = 95, control: FrameExtractionControl | None = None, *, require_complete: bool = False, masks: CaptureMaskSpec | None = None, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> dict: ...

    def mask_range(self, range: CaptureRange, lens: int = 0, seed_frame: int = 0, points: Sequence[Sequence[float]] = [], box: Sequence[float] | None = None, seed_mask: lichtfeld.Tensor | None = None, frame_window: tuple[int, int] | None = None, weights: str = '', dilation: int = 12, apply_lens_circle: bool = True, circle_radius_fraction: float | None = None, direction: str = 'both', keep_subject: bool = False, preview_mask_size: int = 364, cache_dir: str = '', reviewed_border_offset: int | None = None, *, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> CaptureMaskRangeJob: ...

    def find_operator_masks(self, range: CaptureRange, fps: float = 30.0, *, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> CaptureOperatorMaskJob: ...

@overload
def open(path: str, camera_vendor: str = 'auto', cancellation: OpenCancellation | None = None, *, index_variable_rate: bool = False) -> CaptureSource:
    """
    Open a capture directory, MCAP/ROS bag recording, video, folder of videos, or image folder as a unified CaptureSource.
    """

@overload
def open(paths: Sequence[str], camera_vendor: str = 'auto', cancellation: OpenCancellation | None = None, *, index_variable_rate: bool = False) -> CaptureSource:
    """
    Open multiple videos together as one unified multi-video CaptureSource.
    """

def mask_range(source: CaptureSource, range: CaptureRange, lens: int = 0, seed_frame: int = 0, points: Sequence[Sequence[float]] = [], box: Sequence[float] | None = None, seed_mask: lichtfeld.Tensor | None = None, frame_window: tuple[int, int] | None = None, weights: str = '', dilation: int = 12, apply_lens_circle: bool = True, circle_radius_fraction: float | None = None, direction: str = 'both', keep_subject: bool = False, preview_mask_size: int = 364, cache_dir: str = '', reviewed_border_offset: int | None = None, *, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> CaptureMaskRangeJob:
    """
    Run bidirectional SAM 2 video-sequence masking directly on a CaptureSource + CaptureRange.
    """

def find_operator_masks(source: CaptureSource, range: CaptureRange, fps: float = 30.0, *, convert_hdr_to_sdr: bool | None = None, color_transform: str = '', clip_color_transforms: Mapping[str, str] = {}) -> CaptureOperatorMaskJob:
    """
    Run automatic camera-operator detection and tracking on a dual-fisheye video CaptureSource.
    """

def load_binary_pcd(path: str, keep_every: int = 1) -> tuple:
    """
    Load a binary PCD point cloud (x y z rgb) into LichtFeld dataset-frame positions and RGB colors.
    """

def build_fisheye_circle_mask(width: int, height: int, cx: float, cy: float, radius_fraction: float = 0.455) -> lichtfeld.Tensor:
    """
    Build a binary CPU uint8 [height, width] circular fisheye valid-pixel mask (255=valid, 0=masked).
    """

def tensor_from_bytes(data: bytes, shape: Sequence[int]) -> lichtfeld.Tensor:
    """Create a CPU uint8 Tensor by copying raw bytes into the given shape."""

def mask_any_nonzero(mask: lichtfeld.Tensor | None) -> bool:
    """Return True if a uint8 mask tensor contains any nonzero byte."""

def point_cloud_bounds(means: lichtfeld.Tensor, lo_pct: float = 2.0, hi_pct: float = 98.0) -> object:
    """
    Compute robust percentile 3D bounds of a finite [N, 3] point cloud tensor.
    """

def desaturate_rgb_u8(rgb: lichtfeld.Tensor, saturation: float = 0.78) -> lichtfeld.Tensor:
    """Return a desaturated copy of a [N, 3] uint8 RGB tensor."""

def build_path_ribbon(positions: Sequence[Sequence[float]], rgb: Sequence[int], max_points: int = 40000) -> object:
    """
    Densify a 3D trajectory polyline into point-cloud position and RGB tensors.
    """

def estimate_rim_occluders(source: CaptureSource, max_dim: int = 364, num_samples: int = 20) -> list:
    """
    Estimate persistent near-black rim occluder masks for up to 2 lenses in a single MCAP pass.
    """

def overlay_to_masked_u8(overlay: lichtfeld.Tensor, out_h: int, out_w: int) -> lichtfeld.Tensor:
    """
    Convert a SAM preview overlay tensor to uint8 [out_h, out_w] (255=masked, 0=clear).
    """

def valid_to_masked_u8(valid_mask: lichtfeld.Tensor, out_h: int, out_w: int) -> lichtfeld.Tensor:
    """
    Invert a valid-pixel mask (255=valid, 0=masked) into a masked-pixel tensor (255=masked).
    """

def stamp_brush_segment(mask: lichtfeld.Tensor, x0: float, y0: float, x1: float, y1: float, radius_px: float, value: bool, clip_valid: lichtfeld.Tensor | None = None) -> None:
    """
    Paint (value=True -> 255) or erase (value=False -> 0) a continuous brush stroke onto a CPU uint8 mask.
    """

def combine_masks_to_valid_u8(h: int, w: int, static_masked: lichtfeld.Tensor | None = None, frame_add: lichtfeld.Tensor | None = None, frame_erase: lichtfeld.Tensor | None = None, sam_masked: lichtfeld.Tensor | None = None) -> lichtfeld.Tensor:
    """
    Combine masked layers (255=masked) into a valid-pixel tensor (255=valid, 0=masked).
    """

def combine_paint_masked_u8(h: int, w: int, static_masked: lichtfeld.Tensor | None = None, frame_add: lichtfeld.Tensor | None = None, frame_erase: lichtfeld.Tensor | None = None) -> object:
    """
    Combine static paint + frame add - frame erase into a single masked-pixel tensor (255=masked).
    """

def offset_masked_boundary_u8(mask: lichtfeld.Tensor, offset: int) -> lichtfeld.Tensor:
    """Expand or contract a CPU uint8 masked-pixel tensor by a signed offset."""

def mask_coverage(h: int, w: int, circle_valid: lichtfeld.Tensor | None = None, occluder_masked: lichtfeld.Tensor | None = None, sam_masked: lichtfeld.Tensor | None = None, paint_masked: lichtfeld.Tensor | None = None) -> dict:
    """Compute per-layer masked fraction inside the valid lens area."""

def load_static_mask_valid_u8(path: str) -> object:
    """
    Load an external binary mask image as a CPU uint8 [H, W] valid-pixel tensor (255=valid, 0=masked), or None on error.
    """

def compose_mask_well(frame_rgb: lichtfeld.Tensor, circle_valid: lichtfeld.Tensor | None = None, occluder_masked: lichtfeld.Tensor | None = None, sam_masked: lichtfeld.Tensor | None = None, paint_masked: lichtfeld.Tensor | None = None, static_masked: lichtfeld.Tensor | None = None, alpha: float = 0.550000011920929, error_rgb: Sequence[float] = [235.0, 82.0, 72.0], warning_rgb: Sequence[float] = [240.0, 178.0, 64.0], show_overlay: bool = True, points: Sequence[tuple[float, float, bool]] = [], box: Sequence[float] | None = None, cursor: tuple[float, float, float, str] | None = None, show_training_view: bool = True) -> lichtfeld.Tensor:
    """
    Compose a uint8 RGB editing preview, optionally followed by the training view.
    """

def render_filmstrip_lane(tiles: Sequence[lichtfeld.Tensor | None], w: int, h: int, is_fisheye: bool, bg_rgb: Sequence[int], dim_cols: Sequence[int] = [], dim_amount: float = 0.6800000071525574) -> lichtfeld.Tensor:
    """
    Render a filmstrip timeline lane RGBA uint8 tensor from preview frame tensors.
    """

def render_slam_loops_lane(w: int, h: int, duration: float, ts: float, kf_times: Sequence[float], loop_arcs: Sequence[tuple[float, float]], loop_marks: Sequence[float], dp_scale: float = 1.0) -> lichtfeld.Tensor:
    """Render the SLAM Loops & Keyframes timeline lane in native C++."""

def render_slam_motion_lane(w: int, h: int, duration: float, ts: float, times_s: Sequence[float], speeds_mps: Sequence[float], at_rest_spans: Sequence[tuple[float, float]], vmax: float, dp_scale: float = 1.0) -> lichtfeld.Tensor:
    """Render the SLAM Speed / Motion timeline lane in native C++."""

def hdr_to_sdr_runtime_available() -> bool:
    """
    Return whether the Vulkan/libplacebo HDR-to-SDR tone-mapping runtime can initialize.
    """

def log_profiles() -> list:
    """
    Built-in camera Log conversions, usable as color_transform='builtin:<id>'. 'approximate' marks an encoding whose vendor publishes no curve.
    """

def render_slam_fit_lane(w: int, h: int, duration: float, ts: float, trace_times: Sequence[float], trace_values: Sequence[float], ymax: float, thresh: float, dp_scale: float = 1.0) -> lichtfeld.Tensor:
    """Render the SLAM LiDAR Fit / Reprojection timeline lane in native C++."""
