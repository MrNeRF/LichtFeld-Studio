"""Selection primitives for operators"""

from collections.abc import Sequence
import enum

import lichtfeld


class SelectionMode(enum.Enum):
    Replace = 0

    Add = 1

    Remove = 2

    Intersect = 3

def begin_stroke() -> None:
    """Begin a new selection stroke (saves undo state)"""

def get_stroke_selection() -> lichtfeld.Tensor | None:
    """Get the current stroke selection tensor [N] uint8"""

def commit_stroke(mode: SelectionMode) -> bool:
    """Commit stroke to selection with given mode (Replace/Add/Remove)"""

def cancel_stroke() -> None:
    """Cancel current stroke (discard changes)"""

def is_stroke_active() -> bool:
    """Check if a stroke is currently active"""

def ring_select(index: int, add: bool = True) -> None:
    """Select/deselect a single gaussian by index (for ring selection mode)."""

def set_preview(add_mode: bool = True) -> None:
    """Set current stroke as preview selection (green = add, red = remove)"""

def clear_preview() -> None:
    """Clear preview selection overlay"""

def draw_brush_circle(x: float, y: float, radius: float, add_mode: bool = True) -> None:
    """Draw brush circle overlay at (x, y)"""

def clear_brush_state() -> None:
    """Clear brush circle overlay"""

def draw_rect_preview(x0: float, y0: float, x1: float, y1: float, add_mode: bool = True) -> None:
    """Draw rectangle selection preview"""

def clear_rect_preview() -> None:
    """Clear rectangle selection preview"""

def draw_polygon_preview(points: Sequence[tuple[float, float]], closed: bool = False, add_mode: bool = True) -> None:
    """Draw polygon selection preview (render-space 2D points)"""

def clear_polygon_preview() -> None:
    """Clear polygon selection preview"""

def draw_lasso_preview(points: Sequence[tuple[float, float]], add_mode: bool = True) -> None:
    """Draw lasso selection preview"""

def clear_lasso_preview() -> None:
    """Clear lasso selection preview"""

def has_screen_positions() -> bool:
    """Check if screen positions are available"""

def get_screen_positions() -> lichtfeld.Tensor | None:
    """Get screen positions tensor [N, 2]"""

def set_depth_filter(enabled: bool, depth_far: float = 100.0, frustum_half_width: float = 50.0, depth_near: float = 0.0) -> None:
    """
    Deprecated. Set selection depth filter in camera space.
    frustum_half_width is converted to a screen-space window scale:
    - 0 or less: the whole viewport
    - pinhole: scale = clamp(half_width / (tan(hfov/2) * far), 0.05, 1.0) when far > 1e-3 and a viewport is available; otherwise scale = 0.35
    - ortho: scale = clamp(half_width / (0.5 * ortho_width), 0.05, 1.0)
    - equirect or no viewport: scale = 0.35 (no single equivalent exists)
    Prefer set_depth_filter_window.
    """

def set_depth_filter_range(enabled: bool, depth_near: float = 0.0, depth_far: float = 100.0, frustum_half_width: float = 50.0) -> None:
    """
    Deprecated. Set selection depth filter range in camera space as (near, far, width).
    An orthographic view accepts a negative near.
    frustum_half_width is converted to a screen-space window scale:
    - 0 or less: the whole viewport
    - pinhole: scale = clamp(half_width / (tan(hfov/2) * far), 0.05, 1.0) when far > 1e-3 and a viewport is available; otherwise scale = 0.35
    - ortho: scale = clamp(half_width / (0.5 * ortho_width), 0.05, 1.0)
    - equirect or no viewport: scale = 0.35 (no single equivalent exists)
    Prefer set_depth_filter_window.
    """

def set_depth_filter_window(enabled: bool, depth_near: float = 0.0, depth_far: float = 100.0, scale: float = 0.3499999940395355, offset_x: float = 0.0, offset_y: float = 0.0, scale_y: float | None = None) -> None:
    """
    Set the screen-space selection depth window.
    scale is the X-axis on-screen fraction of the viewport (clamped to [0.05, 1.0], default 0.35).
    scale_y is the Y-axis fraction; None uses scale for compatibility.
    offset_x/offset_y are fractions of available travel (clamped to [-1, 1], default 0).
    The window belongs to the active 3D view.
    """

def set_depth_filter_panel_range(enabled: bool, depth_near: float = 0.0, depth_far: float = 6.0) -> None:
    """
    Set the selection depth range and keep the window's size and offset.
    An orthographic view accepts a negative near.
    """

def get_depth_filter() -> tuple[bool, float, float]:
    """
    Get depth filter state: (enabled, depth_far, frustum_half_width).
    frustum_half_width is a derived informational read-back of the far-plane-equivalent window half-width (inverse of the set_depth_filter_range conversion).
    """

def get_depth_filter_range() -> tuple[bool, float, float, float]:
    """
    Get selection depth filter state: (enabled, depth_near, depth_far, frustum_half_width).
    frustum_half_width is a derived informational read-back of the far-plane-equivalent window half-width (inverse of the set_depth_filter_range conversion).
    """

def get_depth_filter_window() -> tuple[bool, float, float, float, float, float, float]:
    """
    Get the active view's selection depth window: (enabled, near, far, scale_x, scale_y, offset_x, offset_y).
    """

def set_depth_filter_enabled(enabled: bool) -> None:
    """
    Enable or disable the selection depth filter. The first enable picks a range that fits the scene.
    """

def get_depth_filter_reference_distance() -> float:
    """
    Return the active view's stable scene-scale reference distance for depth filter sliders.
    """

def is_depth_filter_orthographic() -> bool:
    """
    Return whether the selection depth filter's view uses orthographic projection.
    """

def set_crop_filter(enabled: bool) -> None:
    """Enable/disable crop volume filtering for selection"""

def apply_crop_filter() -> None:
    """Apply the crop volume filter to the current stroke selection"""

def get_viewport_bounds() -> tuple[float, float, float, float]:
    """Get viewport bounds (x, y, width, height)"""

def get_render_scale() -> float:
    """Get current render scale factor"""

def screen_to_render(screen_x: float, screen_y: float) -> tuple[float, float]:
    """Convert screen coordinates to render coordinates"""

def get_hovered_gaussian_id() -> int:
    """Get ID of gaussian under cursor (-1 if none)"""

class PickResult:
    @property
    def index(self) -> int:
        """Gaussian index at current cursor position (-1 if unavailable)"""

    @property
    def depth(self) -> float:
        """Camera-space depth"""

    @property
    def world_position(self) -> tuple[float, float, float]:
        """Hit point in world coordinates"""

def pick_at_screen(screen_x: float, screen_y: float) -> PickResult | None:
    """
    Pick at screen coordinates. Returns PickResult with depth and world_position at the given coords. Depth is measured along the view axis; in an orthographic view it can be zero or negative. The index field reflects the gaussian under the current cursor, not the queried coordinates.
    """

def get_active_group() -> int:
    """Get the active selection group ID"""

def set_active_group(group_id: int) -> None:
    """Set the active selection group ID"""

def is_group_locked(group_id: int) -> bool:
    """Check if a selection group is locked"""

def grow(radius: float, iterations: int = 1) -> None:
    """Grow selection by radius (scene units) on the scene's tensor backend."""

def shrink(radius: float, iterations: int = 1) -> None:
    """
    Shrink selection by radius (scene units) on the scene's tensor backend.
    """

def by_opacity(min_opacity: float = 0.0, max_opacity: float = 1.0) -> None:
    """Select gaussians by activated opacity range [min, max]."""

def by_scale(max_scale: float) -> None:
    """Select gaussians with max activated scale <= threshold."""

def by_color(gaussian_index: int, threshold: float = 0.20000000298023224) -> None:
    """
    Select gaussians by color similarity to a reference gaussian.
    Picks the SH DC color of the gaussian at the given index and selects all
    gaussians whose per-channel color difference is within the threshold (0-1).
    """
