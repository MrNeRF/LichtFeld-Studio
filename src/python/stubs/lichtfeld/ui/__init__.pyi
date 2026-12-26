"""User interface API"""

from collections.abc import Callable, Sequence
import enum
from typing import overload

from . import (
    action as action,
    key as key,
    mod as mod,
    mouse as mouse,
    ops as ops,
    rml as rml,
    screen as screen,
    signals as signals,
    store as store
)
import lichtfeld


def model_cache_snapshot() -> dict:
    """
    UI thread: inspect managed model files and the current Preferences operation; no hashing or downloads.
    """

def model_cache_start(model: int, action: str) -> bool:
    """
    UI thread: queue download, verification or removal through the shared model cache.
    """

def model_cache_cancel(job: int) -> None:
    """
    UI thread: cancel only the matching Preferences model operation; on-demand callers keep their own cancellation.
    """

class AppContext:
    def __init__(self) -> None: ...

    @property
    def has_scene(self) -> bool: ...

    @property
    def scene_generation(self) -> int: ...

    @property
    def has_trainer(self) -> bool: ...

    @property
    def is_training(self) -> bool: ...

    @property
    def is_paused(self) -> bool: ...

    @property
    def iteration(self) -> int: ...

    @property
    def max_iterations(self) -> int: ...

    @property
    def loss(self) -> float: ...

    @property
    def has_selection(self) -> bool: ...

    @property
    def num_gaussians(self) -> int: ...

    @property
    def selection_submode(self) -> int: ...

    @property
    def pivot_mode(self) -> int: ...

    @property
    def transform_space(self) -> int: ...

    @property
    def viewport_bounds(self) -> tuple[float, float, float, float]: ...

    @property
    def viewport_valid(self) -> bool: ...

    @property
    def scene(self) -> object: ...

    @property
    def selected_objects(self) -> object: ...

    @property
    def active_object(self) -> object: ...

    @property
    def selected_gaussians(self) -> object:
        """Gaussian selection mask tensor"""

def context() -> AppContext:
    """Get the current application context"""

class ThemePalette:
    @property
    def background(self) -> tuple[float, float, float, float]: ...

    @property
    def surface(self) -> tuple[float, float, float, float]: ...

    @property
    def surface_bright(self) -> tuple[float, float, float, float]: ...

    @property
    def primary(self) -> tuple[float, float, float, float]: ...

    @property
    def primary_dim(self) -> tuple[float, float, float, float]: ...

    @property
    def secondary(self) -> tuple[float, float, float, float]: ...

    @property
    def text(self) -> tuple[float, float, float, float]: ...

    @property
    def text_dim(self) -> tuple[float, float, float, float]: ...

    @property
    def border(self) -> tuple[float, float, float, float]: ...

    @property
    def success(self) -> tuple[float, float, float, float]: ...

    @property
    def warning(self) -> tuple[float, float, float, float]: ...

    @property
    def error(self) -> tuple[float, float, float, float]: ...

    @property
    def info(self) -> tuple[float, float, float, float]: ...

    @property
    def toolbar_background(self) -> tuple[float, float, float, float]: ...

    @property
    def row_even(self) -> tuple[float, float, float, float]: ...

    @property
    def row_odd(self) -> tuple[float, float, float, float]: ...

    @property
    def overlay_border(self) -> tuple[float, float, float, float]: ...

    @property
    def overlay_icon(self) -> tuple[float, float, float, float]: ...

    @property
    def overlay_text(self) -> tuple[float, float, float, float]: ...

    @property
    def overlay_text_dim(self) -> tuple[float, float, float, float]: ...

class ThemeSizes:
    @property
    def window_rounding(self) -> float: ...

    @property
    def frame_rounding(self) -> float: ...

    @property
    def popup_rounding(self) -> float: ...

    @property
    def scrollbar_rounding(self) -> float: ...

    @property
    def tab_rounding(self) -> float: ...

    @property
    def border_size(self) -> float: ...

    @property
    def window_padding(self) -> tuple[float, float]: ...

    @property
    def frame_padding(self) -> tuple[float, float]: ...

    @property
    def item_spacing(self) -> tuple[float, float]: ...

    @property
    def toolbar_button_size(self) -> float: ...

    @property
    def toolbar_padding(self) -> float: ...

    @property
    def toolbar_spacing(self) -> float: ...

class ThemeVignette:
    @property
    def enabled(self) -> bool: ...

    @property
    def intensity(self) -> float: ...

    @property
    def radius(self) -> float: ...

    @property
    def softness(self) -> float: ...

class Theme:
    @property
    def name(self) -> str: ...

    @property
    def palette(self) -> ThemePalette: ...

    @property
    def sizes(self) -> ThemeSizes: ...

    @property
    def vignette(self) -> ThemeVignette: ...

def theme() -> Theme:
    """Get the current theme"""

def set_theme_vignette_enabled(enabled: bool, persist: bool = True) -> None:
    """Set theme vignette enabled"""

def set_theme_vignette_intensity(intensity: float, persist: bool = True) -> None:
    """Set theme vignette intensity"""

def set_theme_vignette_style(intensity: float, radius: float, softness: float, persist: bool = True) -> None:
    """Set vignette intensity, radius, and softness"""

def remember_camera_navigation() -> bool:
    """Return whether camera navigation is persisted between launches"""

def set_remember_camera_navigation(enabled: bool) -> None:
    """Enable or disable camera navigation persistence"""

def remember_camera_view_snap() -> bool:
    """Return whether camera view snap is persisted between launches"""

def set_remember_camera_view_snap(enabled: bool) -> None:
    """Enable or disable camera view snap persistence"""

def take_splat_export_request() -> list[str]: ...

def get_splat_drag_preferences() -> dict: ...

def set_splat_drag_preferences(arg: dict, /) -> None: ...

def scene_graph_selection_markers() -> bool:
    """Return whether Scene Graph selection markers are visible"""

def set_scene_graph_selection_markers(enabled: bool) -> None:
    """Show or hide Scene Graph selection markers"""

def get_progress_bar_style() -> str:
    """Return the status bar progress style (classic, miner, or tessle)"""

def set_progress_bar_style(style: str) -> None:
    """Set the status bar progress style (classic, miner, or tessle)"""

def get_viewport_chrome_style() -> str:
    """Return the viewport controls style (solid, translucent, or frosted)"""

def set_viewport_chrome_style(style: str) -> None:
    """Set the viewport controls style (solid, translucent, or frosted)"""

def get_viewport_toolbar_position() -> str:
    """Return the viewport toolbar position (top, centered, or free)"""

def set_viewport_toolbar_position(position: str) -> None:
    """Set the viewport toolbar position (top, centered, or free)"""

class PanelSpace(enum.Enum):
    SIDE_PANEL = 0

    FLOATING = 1

    VIEWPORT_OVERLAY = 2

    MAIN_PANEL_TAB = 3

    SCENE_HEADER = 4

    BOTTOM_DOCK = 5

    LEFT_DOCK = 6

    STATUS_BAR = 7

class PanelHeightMode(enum.Enum):
    FILL = 0

    CONTENT = 1

class PanelOption(enum.Enum):
    DEFAULT_CLOSED = 1

    HIDE_HEADER = 2

    FILL_VIEWPORT = 16

class PollDependency(enum.Enum):
    NONE = 0

    SELECTION = 1

    TRAINING = 2

    SCENE = 4

    ALL = 7

class Panel:
    """Public base class for all Python UI panels."""

    id: str = ''

    label: str = ''

    space: PanelSpace = PanelSpace.MAIN_PANEL_TAB

    parent: str = ''

    order: int = 100

    options: set = ...

    poll_dependencies: set = ...

    size: None = None

    template: str = ''

    style: str = ''

    height_mode: PanelHeightMode = PanelHeightMode.FILL

    update_interval_ms: int = 100

    update_policy: str = 'dirty'

    @classmethod
    def poll(cls, context) -> bool: ...

    def draw(self, ui): ...

    def on_bind_model(self, ctx): ...

    def on_mount(self, doc): ...

    def on_unmount(self, doc): ...

    def on_visibility_changed(self, visible):
        """
        Release transient resources on hide, even when the document stays mounted.
        """

    def on_update(self, doc): ...

    def on_scene_changed(self, doc): ...

    def capture_chrome(self):
        """Optional per-panel GUIL payload. Return a dict or None."""

    def apply_chrome(self, payload):
        """Restore capture_chrome() output. Missing keys keep defaults."""

class PanelSummary:
    @property
    def id(self) -> str: ...

    @property
    def label(self) -> str: ...

    @property
    def space(self) -> PanelSpace: ...

    @property
    def order(self) -> int: ...

    @property
    def enabled(self) -> bool: ...

class PanelInfo:
    @property
    def id(self) -> str: ...

    @property
    def label(self) -> str: ...

    @property
    def parent(self) -> str: ...

    @property
    def space(self) -> PanelSpace: ...

    @property
    def order(self) -> int: ...

    @property
    def enabled(self) -> bool: ...

    @property
    def options(self) -> set: ...

    @property
    def poll_dependencies(self) -> set: ...

    @property
    def is_native(self) -> bool: ...

    @property
    def size(self) -> object: ...

def unregister_all_panels() -> None:
    """Unregister all Python panels"""

def unregister_panels_for_module(module_prefix: str) -> None:
    """Unregister all panels registered by a given module prefix"""

def get_panel_names(space: PanelSpace = PanelSpace.FLOATING) -> list[str]:
    """Get registered panel ids for a given space"""

def set_panel_enabled(panel_id: str, enabled: bool) -> None:
    """Enable or disable a panel by id"""

def get_panel_always_on_top(panel_id: str) -> bool | None:
    """
    Get the session pin choice, or None if the panel has no desktop window or pinning is unavailable.
    """

def set_panel_always_on_top(panel_id: str, enabled: bool) -> bool:
    """
    Pin a desktop panel above other windows for this session. Return whether the change succeeded.
    """

def clear_startup_sidebar() -> None:
    """
    Clear startup sidebar defaults without changing the current project workspace.
    """

def reset_layout() -> str:
    """
    Reset the saved UI layout and apply the default dock arrangement immediately.
    """

def reset_window_state() -> str:
    """
    Reset persisted window geometry and apply the default geometry immediately.
    """

def is_panel_enabled(panel_id: str) -> bool:
    """Check if a panel is enabled"""

def get_main_panel_tabs() -> list[PanelSummary]:
    """Get all main panel tabs as typed panel summaries"""


def get_bottom_dock_height() -> float:
    """
    Get the height of the bottom editor area in logical pixels, 0 when none is open.
    """

def set_bottom_dock_height(height: float) -> None:
    """Set the height of the bottom editor area in logical pixels."""

def activate_bottom_dock_tab(panel_id: str) -> None:
    """
    Show a panel in its editor area and open the area if it is closed.
    """

def set_main_panel_active_tab(panel_id: str) -> None:
    """Activate a main panel tab by panel id"""

def get_panel(panel_id: str) -> PanelInfo | None:
    """Get typed panel info by id (None if not found)"""

def set_panel_label(panel_id: str, label: str) -> bool:
    """Set the display label for a panel"""

def set_panel_order(panel_id: str, order: int) -> bool:
    """Set the sort order for a panel"""

def set_panel_space(panel_id: str, space: PanelSpace) -> bool:
    """Set the panel space (where it renders)"""

def set_panel_parent(panel_id: str, parent: str) -> bool:
    """Set the parent panel (embeds as collapsible section)"""

def has_main_panel_tabs() -> bool:
    """Check if any main panel tabs are registered"""

class RmlUILayout:
    def label(self, text: str) -> None: ...

    def label_centered(self, text: str) -> None: ...

    def heading(self, text: str) -> None: ...

    def text_colored(self, text: str, color: object) -> None: ...

    def text_colored_centered(self, text: str, color: object) -> None: ...

    def text_selectable(self, text: str, height: float = 0.0) -> None: ...

    def text_wrapped(self, text: str) -> None: ...

    def text_disabled(self, text: str) -> None: ...

    def bullet_text(self, text: str) -> None: ...

    def button(self, label: str, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def button_callback(self, label: str, callback: object | None = None, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def small_button(self, label: str) -> bool: ...

    def checkbox(self, label: str, value: bool) -> tuple[bool, bool]: ...

    def radio_button(self, label: str, current: int, value: int) -> tuple[bool, int]: ...

    def slider_float(self, label: str, value: float, min: float, max: float) -> tuple[bool, float]: ...

    def slider_int(self, label: str, value: int, min: int, max: int) -> tuple[bool, int]: ...

    def slider_float2(self, label: str, value: tuple[float, float], min: float, max: float) -> tuple[bool, tuple[float, float]]: ...

    def slider_float3(self, label: str, value: tuple[float, float, float], min: float, max: float) -> tuple[bool, tuple[float, float, float]]: ...

    def drag_float(self, label: str, value: float, speed: float = 1.0, min: float = 0.0, max: float = 0.0) -> tuple[bool, float]: ...

    def drag_int(self, label: str, value: int, speed: float = 1.0, min: int = 0, max: int = 0) -> tuple[bool, int]: ...

    def input_text(self, label: str, value: str) -> tuple[bool, str]: ...

    def input_text_with_hint(self, label: str, hint: str, value: str) -> tuple[bool, str]: ...

    def input_text_enter(self, label: str, value: str) -> tuple[bool, str]: ...

    def input_float(self, label: str, value: float, step: float = 0.0, step_fast: float = 0.0, format: str = '%.3f') -> tuple[bool, float]: ...

    def input_int(self, label: str, value: int, step: int = 1, step_fast: int = 100) -> tuple[bool, int]: ...

    def input_int_formatted(self, label: str, value: int, step: int = 0, step_fast: int = 0) -> tuple[bool, int]: ...

    def stepper_float(self, label: str, value: float, steps: Sequence[float] = [1.0, 0.10000000149011612, 0.009999999776482582]) -> tuple[bool, float]: ...

    def path_input(self, label: str, value: str, folder_mode: bool = True, dialog_title: str = '') -> tuple[bool, str]:
        """
        Draw an editable path input with a native file or folder browser. folder_mode selects folder versus file; a non-empty dialog_title uses the custom title, while an empty title keeps the native default. Returns (changed, path).
        """

    def color_edit3(self, label: str, color: tuple[float, float, float]) -> tuple[bool, tuple[float, float, float]]: ...

    def color_edit4(self, label: str, color: tuple[float, float, float, float]) -> tuple[bool, tuple[float, float, float, float]]: ...

    def color_picker3(self, label: str, color: tuple[float, float, float]) -> tuple[bool, tuple[float, float, float]]: ...

    def color_button(self, label: str, color: object, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def combo(self, label: str, current_idx: int, items: Sequence[str]) -> tuple[bool, int]: ...

    def listbox(self, label: str, current_idx: int, items: Sequence[str], height_items: int = -1) -> tuple[bool, int]: ...

    def separator(self) -> None: ...

    def spacing(self) -> None: ...

    def same_line(self, offset: float = 0.0, spacing: float = -1.0) -> None: ...

    def new_line(self) -> None: ...

    def indent(self, width: float = 0.0) -> None: ...

    def unindent(self, width: float = 0.0) -> None: ...

    def collapsing_header(self, label: str, default_open: bool = False) -> bool: ...

    def begin_table(self, id: str, columns: int) -> bool: ...

    def table_setup_column(self, label: str, width: float = 0.0) -> None: ...

    def end_table(self) -> None: ...

    def table_next_row(self) -> None:
        """
        Advance to the next row. Use push_id()/pop_id() around each row (a ##hidden key is accepted) for stable identity across reorder/removal. Rows without an explicit key use position identity.
        """

    def table_next_column(self) -> None: ...

    def table_set_column_index(self, column: int) -> bool: ...

    def table_headers_row(self) -> None: ...

    def table_set_bg_color(self, target: int, color: object) -> None: ...

    def button_styled(self, label: str, style: str, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def push_item_width(self, width: float) -> None: ...

    def pop_item_width(self) -> None: ...

    def plot_lines(self, label: str, values: object, scale_min: float = 0.0, scale_max: float = 0.0, size: tuple[float, float] = (0.0, 0.0)) -> None: ...

    def selectable(self, label: str, selected: bool = False, height: float = 0.0) -> bool: ...

    def begin_context_menu(self, id: str = '') -> bool: ...

    def end_context_menu(self) -> None: ...

    def begin_popup(self, id: str) -> bool: ...

    def open_popup(self, id: str) -> None: ...

    def end_popup(self) -> None: ...

    def menu_item(self, label: str, enabled: bool = True, selected: bool = False) -> bool: ...

    def begin_menu(self, label: str) -> bool: ...

    def end_menu(self) -> None: ...

    def get_cursor_screen_pos(self) -> tuple[float, float]: ...

    def get_mouse_pos(self) -> tuple[float, float]: ...

    def get_window_pos(self) -> tuple[float, float]: ...

    def get_window_width(self) -> float: ...

    def get_text_line_height(self) -> float: ...

    def begin_popup_modal(self, title: str) -> bool: ...

    def end_popup_modal(self) -> None: ...

    def close_current_popup(self) -> None: ...

    def get_content_region_avail(self) -> tuple[float, float]: ...

    def calc_text_size(self, text: str) -> tuple[float, float]: ...

    def begin_disabled(self, disabled: bool = True) -> None: ...

    def end_disabled(self) -> None: ...

    def image(self, texture_id: int, size: tuple[float, float], tint: object | None = None) -> None: ...

    def image_uv(self, texture_id: int, size: tuple[float, float], uv0: tuple[float, float], uv1: tuple[float, float], tint: object | None = None) -> None: ...

    def image_button(self, id: str, texture_id: int, size: tuple[float, float], tint: object | None = None) -> bool: ...

    def toolbar_button(self, id: str, texture_id: int, size: tuple[float, float], selected: bool = False, disabled: bool = False, tooltip: str = '') -> bool: ...

    def invisible_button(self, id: str, size: tuple[float, float]) -> bool: ...

    def begin_child(self, id: str, size: tuple[float, float], border: bool = False) -> bool: ...

    def end_child(self) -> None: ...

    def begin_menu_bar(self) -> bool: ...

    def end_menu_bar(self) -> None: ...

    def menu_item_toggle(self, label: str, shortcut: str, selected: bool) -> tuple[bool, bool]: ...

    def menu_item_shortcut(self, label: str, shortcut: str, enabled: bool = True) -> bool: ...

    def push_id(self, id: str) -> None: ...

    def push_id_int(self, id: int) -> None: ...

    def pop_id(self) -> None: ...

    def get_viewport_pos(self) -> tuple[float, float]: ...

    def get_viewport_size(self) -> tuple[float, float]: ...

    def get_dpi_scale(self) -> float: ...

    def set_mouse_cursor_hand(self) -> None: ...

    def prop(self, data: object, prop_id: str, text: str | None = None) -> tuple[bool, object]: ...

    def row(self) -> object: ...

    def column(self) -> object: ...

    def split(self, factor: float = 0.5) -> object:
        """
        Create a two-child split. factor is clamped to [0, 1] and sets the first/second width ratio; excess children are hidden.
        """

    def box(self) -> object: ...

    def grid_flow(self, columns: int = 0, even_columns: bool = True, even_rows: bool = True) -> object:
        """
        Create a wrapping grid. With even_columns=True, columns > 0 uses equal percentage widths and columns=0 uses a 100dp wrapping basis; even_columns=False uses content widths. even_rows controls cell growth and stretching.
        """

    def prop_enum(self, data: object, prop_id: str, value: str, text: str = '') -> bool: ...

    def prop_search(self, data: object, prop_id: str, search_data: object, search_prop: str, text: str = '') -> tuple[bool, int]: ...

    def template_list(self, list_type_id: str, list_id: str, data: object, prop_id: str, active_data: object, active_prop: str, rows: int = 5) -> tuple[int, int]: ...

    def progress_bar(self, fraction: float, overlay: str = '', width: float = 0.0, height: float = 0.0) -> None: ...

    def set_tooltip(self, text: str) -> None: ...

    def is_item_hovered(self) -> bool: ...

    def is_item_clicked(self, button: int = 0) -> bool: ...

    def is_item_active(self) -> bool: ...

    def is_mouse_double_clicked(self, button: int = 0) -> bool: ...

    def is_mouse_dragging(self, button: int = 0) -> bool: ...

    def get_mouse_wheel(self) -> float: ...

    def get_mouse_delta(self) -> tuple[float, float]: ...

class RmlSubLayout:
    def __enter__(self) -> RmlSubLayout: ...

    def __exit__(self, *args) -> bool: ...

    @property
    def enabled(self) -> bool: ...

    @enabled.setter
    def enabled(self, arg: bool, /) -> None: ...

    @property
    def active(self) -> bool: ...

    @active.setter
    def active(self, arg: bool, /) -> None: ...

    @property
    def alert(self) -> bool: ...

    @alert.setter
    def alert(self, arg: bool, /) -> None: ...

    @property
    def scale_x(self) -> float: ...

    @scale_x.setter
    def scale_x(self, arg: float, /) -> None: ...

    @property
    def scale_y(self) -> float: ...

    @scale_y.setter
    def scale_y(self, arg: float, /) -> None: ...

    def row(self) -> RmlSubLayout: ...

    def column(self) -> RmlSubLayout: ...

    def split(self, factor: float = 0.5) -> RmlSubLayout:
        """
        Create a two-child split. factor is clamped to [0, 1] and sets the first/second width ratio; excess children are hidden.
        """

    def box(self) -> RmlSubLayout: ...

    def grid_flow(self, columns: int = 0, even_columns: bool = True, even_rows: bool = True) -> RmlSubLayout:
        """
        Create a wrapping grid. With even_columns=True, columns > 0 uses equal percentage widths and columns=0 uses a 100dp wrapping basis; even_columns=False uses content widths. even_rows controls cell growth and stretching.
        """

    def label(self, text: str) -> None: ...

    def label_centered(self, text: str) -> None: ...

    def heading(self, text: str) -> None: ...

    def text_colored(self, text: str, color: object) -> None: ...

    def text_colored_centered(self, text: str, color: object) -> None: ...

    def text_selectable(self, text: str, height: float = 0.0) -> None: ...

    def text_wrapped(self, text: str) -> None: ...

    def text_disabled(self, text: str) -> None: ...

    def bullet_text(self, text: str) -> None: ...

    def button(self, label: str, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def button_callback(self, label: str, callback: object | None = None, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def small_button(self, label: str) -> bool: ...

    def button_styled(self, label: str, style: str, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def checkbox(self, label: str, value: bool) -> tuple[bool, bool]: ...

    def radio_button(self, label: str, current: int, value: int) -> tuple[bool, int]: ...

    def slider_float(self, label: str, value: float, min: float, max: float) -> tuple[bool, float]: ...

    def slider_int(self, label: str, value: int, min: int, max: int) -> tuple[bool, int]: ...

    def drag_float(self, label: str, value: float, speed: float = 1.0, min: float = 0.0, max: float = 0.0) -> tuple[bool, float]: ...

    def drag_int(self, label: str, value: int, speed: float = 1.0, min: int = 0, max: int = 0) -> tuple[bool, int]: ...

    def input_text(self, label: str, value: str) -> tuple[bool, str]: ...

    def input_text_with_hint(self, label: str, hint: str, value: str) -> tuple[bool, str]: ...

    def input_text_enter(self, label: str, value: str) -> tuple[bool, str]: ...

    def input_float(self, label: str, value: float, step: float = 0.0, step_fast: float = 0.0, format: str = '%.3f') -> tuple[bool, float]: ...

    def input_int(self, label: str, value: int, step: int = 1, step_fast: int = 100) -> tuple[bool, int]: ...

    def input_int_formatted(self, label: str, value: int, step: int = 0, step_fast: int = 0) -> tuple[bool, int]: ...

    def stepper_float(self, label: str, value: float, steps: Sequence[float] = [1.0, 0.10000000149011612, 0.009999999776482582]) -> tuple[bool, float]: ...

    def path_input(self, label: str, value: str, folder_mode: bool = True, dialog_title: str = '') -> tuple[bool, str]:
        """
        Draw an editable path input with a native file or folder browser. folder_mode selects folder versus file; a non-empty dialog_title uses the custom title, while an empty title keeps the native default. Returns (changed, path).
        """

    def color_edit3(self, label: str, color: tuple[float, float, float]) -> tuple[bool, tuple[float, float, float]]: ...

    def combo(self, label: str, current_idx: int, items: Sequence[str]) -> tuple[bool, int]: ...

    def listbox(self, label: str, current_idx: int, items: Sequence[str], height_items: int = -1) -> tuple[bool, int]: ...

    def selectable(self, label: str, selected: bool = False, height: float = 0.0) -> bool: ...

    def separator(self) -> None: ...

    def spacing(self) -> None: ...

    def same_line(self, offset: float = 0.0, spacing: float = -1.0) -> None: ...

    def new_line(self) -> None: ...

    def collapsing_header(self, label: str, default_open: bool = False) -> bool: ...

    def begin_table(self, id: str, columns: int) -> bool: ...

    def table_setup_column(self, label: str, width: float = 0.0) -> None: ...

    def table_next_row(self) -> None:
        """
        Advance to the next row. Use push_id()/pop_id() around each row (a ##hidden key is accepted) for stable identity across reorder/removal. Rows without an explicit key use position identity.
        """

    def table_next_column(self) -> None: ...

    def table_headers_row(self) -> None: ...

    def end_table(self) -> None: ...

    def progress_bar(self, fraction: float, overlay: str = '', width: float = 0.0, height: float = 0.0) -> None: ...

    def push_item_width(self, width: float) -> None: ...

    def pop_item_width(self) -> None: ...

    def set_tooltip(self, text: str) -> None: ...

    def is_item_hovered(self) -> bool: ...

    def is_item_clicked(self, button: int = 0) -> bool: ...

    def begin_disabled(self, disabled: bool = True) -> None: ...

    def end_disabled(self) -> None: ...

    def push_id(self, id: str) -> None: ...

    def pop_id(self) -> None: ...

    def begin_child(self, id: str, size: tuple[float, float], border: bool = False) -> bool: ...

    def end_child(self) -> None: ...

    def image(self, texture_id: int, size: tuple[float, float], tint: object | None = None) -> None: ...

    def image_button(self, id: str, texture_id: int, size: tuple[float, float], tint: object | None = None) -> bool: ...

    def begin_context_menu(self, id: str = '') -> bool: ...

    def end_context_menu(self) -> None: ...

    def menu_item(self, label: str, enabled: bool = True, selected: bool = False) -> bool: ...

    def begin_menu(self, label: str) -> bool: ...

    def end_menu(self) -> None: ...

    def get_content_region_avail(self) -> tuple[float, float]: ...

    def prop(self, data: object, prop_id: str, text: str | None = None) -> tuple[bool, object]: ...

    def prop_enum(self, data: object, prop_id: str, value: str, text: str = '') -> bool: ...

class HookPosition(enum.Enum):
    PREPEND = 0

    APPEND = 1

def add_hook(panel: str, section: str, callback: object, position: str = 'append') -> None:
    """
    Add a UI hook callback to a panel section. Hook layouts that cannot host interactive widgets warn once and return inert controls.
    """

def remove_hook(panel: str, section: str, callback: object) -> None:
    """Remove a specific UI hook callback"""

def clear_hooks(panel: str, section: str = '') -> None:
    """Clear all hooks for a panel or panel/section"""

def clear_hooks_for_module(module_prefix: str) -> None:
    """Clear all hooks registered by a given module prefix"""

def clear_all_hooks() -> None:
    """Clear all registered UI hooks"""

def get_hook_points() -> list[str]:
    """Get all registered hook point identifiers"""

def invoke_hooks(panel: str, section: str, prepend: bool = False) -> None:
    """
    Invoke all hooks for a panel/section (prepend=True for prepend hooks, False for append)
    """

def hook(panel: str, section: str, position: str = 'append') -> object:
    """Decorator to register a UI hook for a panel section"""

def add_tick_callback(callback: object) -> None:
    """Register a callback invoked once per GUI frame on the UI thread."""

def remove_tick_callback(callback: object) -> None:
    """Unregister a per-frame UI tick callback."""

def on_tick(callback: object) -> object:
    """Decorator to register a per-frame UI tick callback."""

def add_key_handler(callback: object) -> None:
    """
    Register a UI key press handler (logical_key, physical_key, mods, repeat) -> bool.
    """

def remove_key_handler(callback: object) -> None:
    """Unregister a UI key press handler."""

class MenuLocation(enum.Enum):
    FILE = 0

    EDIT = 1

    VIEW = 2

    WINDOW = 3

    HELP = 4

    MENU_BAR = 5

def register_menu(cls: object) -> None:
    """Register a menu class"""

def unregister_menu(cls: object) -> None:
    """Unregister a menu class"""

def unregister_all_menus() -> None:
    """Unregister all Python menus"""

def show_context_menu(items: list, screen_x: float, screen_y: float, on_action: object | None = None) -> None: ...

def poll_context_menu() -> str: ...

def get_mouse_screen_pos() -> tuple: ...

def get_display_size() -> tuple:
    """Get display work area size as (width, height)"""

class OperatorProperties:
    def __init__(self, operator_id: str) -> None: ...

    def __setattr__(self, arg0: str, arg1: object, /) -> None:
        """Set an operator property value"""

    def __getattr__(self, arg: str, /) -> object:
        """Get an operator property value"""

    @property
    def properties(self) -> dict:
        """All properties as a dictionary"""

    @property
    def operator_id(self) -> str:
        """Operator identifier string"""

def unregister_operator(id: str) -> None:
    """Unregister an operator"""

def unregister_all_operators() -> None:
    """Unregister all Python operators"""

def execute_operator(id: str) -> bool:
    """Execute an operator by id"""

def poll_operator(id: str) -> bool:
    """Check if an operator can run"""

def get_operator_ids() -> list[str]:
    """Get list of registered operator ids"""

def form_dialog(key: str, title: str, body_rml: str, buttons: list, callback: object, on_change: object | None = None, width: int = 640) -> bool:
    """
    Show a form in the shared modal overlay. Escape user text in body_rml; callbacks receive native form values.
    """

def form_dialog_update(key: str, buttons: list, body_rml: str | None = None) -> bool:
    """
    Update a matching live or queued form. Omit body_rml to preserve input focus and values.
    """

def confirm_dialog(title: str, message: str, buttons: Sequence[str] = ['OK', 'Cancel'], callback: object | None = None, style: str = 'info') -> None:
    """Show a confirmation dialog with custom buttons"""

def input_dialog(title: str, message: str, default_value: str = '', callback: object | None = None) -> None:
    """Show an input dialog"""

def message_dialog(title: str, message: str, style: str = 'info', callback: object | None = None) -> None:
    """Show a message dialog (style: 'info', 'warning', or 'error')"""

def modal_get() -> dict | None:
    """
    Return the currently shown modal dialog as a dict, or None if none is open
    """

def modal_press(label: str) -> bool:
    """
    Press an enabled modal button by label. Returns False if no matching enabled button.
    """

def get_panel_object(panel_id: str) -> object:
    """
    Get the Python object for a retained Python panel, or None if unavailable
    """

def begin_drag_payload(type: str, data: str, label: str = '') -> int:
    """
    Begin one typed cross-context RmlUI drag payload and return its source token
    """

def end_drag_payload(token: int) -> None:
    """Mark a cross-context RmlUI drag payload released for target resolution"""

def cancel_drag_payload(token: int) -> None:
    """Cancel a cross-context RmlUI drag payload"""

def request_redraw(delay: float = 0.0) -> None:
    """
    Request a UI redraw; with delay > 0, schedule it no later than that many seconds from now.
    """

def consume_redraw_request() -> bool:
    """Consume and return pending redraw request flag"""

def schedule_on_ui_thread(callback: Callable) -> None:
    """Schedule a Python callable on the UI thread"""

class Event:
    def __init__(self) -> None:
        """Create a default Event"""

    @property
    def type(self) -> str:
        """Event type ('MOUSEMOVE', 'LEFTMOUSE', 'KEY_A', etc.)"""

    @type.setter
    def type(self, arg: str, /) -> None: ...

    @property
    def value(self) -> str:
        """Event value ('PRESS', 'RELEASE', 'NOTHING')"""

    @value.setter
    def value(self, arg: str, /) -> None: ...

    @property
    def mouse_x(self) -> float:
        """Mouse X position"""

    @mouse_x.setter
    def mouse_x(self, arg: float, /) -> None: ...

    @property
    def mouse_y(self) -> float:
        """Mouse Y position"""

    @mouse_y.setter
    def mouse_y(self, arg: float, /) -> None: ...

    @property
    def mouse_region_x(self) -> float:
        """Mouse X position relative to region"""

    @mouse_region_x.setter
    def mouse_region_x(self, arg: float, /) -> None: ...

    @property
    def mouse_region_y(self) -> float:
        """Mouse Y position relative to region"""

    @mouse_region_y.setter
    def mouse_region_y(self, arg: float, /) -> None: ...

    @property
    def delta_x(self) -> float:
        """Mouse delta X (for drag operations)"""

    @delta_x.setter
    def delta_x(self, arg: float, /) -> None: ...

    @property
    def delta_y(self) -> float:
        """Mouse delta Y (for drag operations)"""

    @delta_y.setter
    def delta_y(self, arg: float, /) -> None: ...

    @property
    def scroll_x(self) -> float:
        """Scroll X offset"""

    @scroll_x.setter
    def scroll_x(self, arg: float, /) -> None: ...

    @property
    def scroll_y(self) -> float:
        """Scroll Y offset"""

    @scroll_y.setter
    def scroll_y(self, arg: float, /) -> None: ...

    @property
    def shift(self) -> bool:
        """Shift modifier is held"""

    @shift.setter
    def shift(self, arg: bool, /) -> None: ...

    @property
    def ctrl(self) -> bool:
        """Ctrl modifier is held"""

    @ctrl.setter
    def ctrl(self, arg: bool, /) -> None: ...

    @property
    def alt(self) -> bool:
        """Alt modifier is held"""

    @alt.setter
    def alt(self, arg: bool, /) -> None: ...

    @property
    def pressure(self) -> float:
        """Tablet pressure (1.0 for mouse)"""

    @pressure.setter
    def pressure(self, arg: float, /) -> None: ...

    @property
    def over_gui(self) -> bool:
        """Mouse is over GUI element"""

    @over_gui.setter
    def over_gui(self, arg: bool, /) -> None: ...

    @property
    def key_code(self) -> int:
        """Raw key code for KEY events"""

    @key_code.setter
    def key_code(self, arg: int, /) -> None: ...

    def __repr__(self) -> str:
        """Return string representation of the event"""

class SubLayout:
    def __enter__(self) -> SubLayout: ...

    def __exit__(self, *args) -> bool: ...

    @property
    def enabled(self) -> bool: ...

    @enabled.setter
    def enabled(self, arg: bool, /) -> None: ...

    @property
    def active(self) -> bool: ...

    @active.setter
    def active(self, arg: bool, /) -> None: ...

    @property
    def alert(self) -> bool: ...

    @alert.setter
    def alert(self, arg: bool, /) -> None: ...

    @property
    def scale_x(self) -> float: ...

    @scale_x.setter
    def scale_x(self, arg: float, /) -> None: ...

    @property
    def scale_y(self) -> float: ...

    @scale_y.setter
    def scale_y(self, arg: float, /) -> None: ...

    def row(self) -> SubLayout: ...

    def column(self) -> SubLayout: ...

    def split(self, factor: float = 0.5) -> SubLayout: ...

    def box(self) -> SubLayout: ...

    def grid_flow(self, columns: int = 0, even_columns: bool = True, even_rows: bool = True) -> SubLayout: ...

    def prop_enum(self, data: object, prop_id: str, value: str, text: str = '') -> bool: ...

    def label(self, text: str) -> None: ...

    def button(self, label: str, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def button_styled(self, label: str, style: str, size: tuple[float, float] = (0.0, 0.0)) -> bool: ...

    def prop(self, data: object, prop_id: str, text: str | None = None) -> tuple[bool, object]: ...

    def checkbox(self, label: str, value: bool) -> tuple[bool, bool]: ...

    def slider_float(self, label: str, value: float, min: float, max: float) -> tuple[bool, float]: ...

    def slider_int(self, label: str, value: int, min: int, max: int) -> tuple[bool, int]: ...

    def drag_float(self, label: str, value: float, speed: float = 1.0, min: float = 0.0, max: float = 0.0) -> tuple[bool, float]: ...

    def drag_int(self, label: str, value: int, speed: float = 1.0, min: int = 0, max: int = 0) -> tuple[bool, int]: ...

    def input_text(self, label: str, value: str) -> tuple[bool, str]: ...

    def combo(self, label: str, current_idx: int, items: Sequence[str]) -> tuple[bool, int]: ...

    def separator(self) -> None: ...

    def spacing(self) -> None: ...

    def heading(self, text: str) -> None: ...

    def collapsing_header(self, label: str, default_open: bool = False) -> bool: ...

    def tree_node(self, label: str) -> bool: ...

    def tree_pop(self) -> None: ...

    def progress_bar(self, fraction: float, overlay: str = '', width: float = 0.0, height: float = 0.0) -> None: ...

    def text_colored(self, text: str, color: object) -> None: ...

    def text_wrapped(self, text: str) -> None: ...

    def begin_table(self, id: str, columns: int) -> bool: ...

    def input_float(self, label: str, value: float, step: float = 0.0, step_fast: float = 0.0, format: str = '%.3f') -> tuple[bool, float]: ...

    def input_int(self, label: str, value: int, step: int = 1, step_fast: int = 100) -> tuple[bool, int]: ...

    def input_int_formatted(self, label: str, value: int, step: int = 0, step_fast: int = 0) -> tuple[bool, int]: ...

    def stepper_float(self, label: str, value: float, steps: Sequence[float] = [1.0, 0.10000000149011612, 0.009999999776482582]) -> tuple[bool, float]:
        """Float input with increment/decrement buttons, returns (changed, value)"""

    def radio_button(self, label: str, current: int, value: int) -> tuple[bool, int]: ...

    def small_button(self, label: str) -> bool: ...

    def selectable(self, label: str, selected: bool = False, height: float = 0.0) -> bool: ...

    def color_edit3(self, label: str, color: tuple[float, float, float]) -> tuple[bool, tuple[float, float, float]]: ...

    def text_disabled(self, text: str) -> None: ...

    def listbox(self, label: str, current_idx: int, items: Sequence[str], height_items: int = -1) -> tuple[bool, int]: ...

    def image(self, texture_id: int, size: tuple[float, float], tint: object | None = None) -> None: ...

    def image_button(self, id: str, texture_id: int, size: tuple[float, float], tint: object | None = None) -> bool: ...

    def input_text_with_hint(self, label: str, hint: str, value: str) -> tuple[bool, str]: ...

    def input_text_enter(self, label: str, value: str) -> tuple[bool, str]: ...

    def table_setup_column(self, label: str, width: float = 0.0) -> None: ...

    def table_next_row(self) -> None: ...

    def table_next_column(self) -> None: ...

    def table_headers_row(self) -> None: ...

    def end_table(self) -> None: ...

    def push_item_width(self, width: float) -> None: ...

    def pop_item_width(self) -> None: ...

    def set_tooltip(self, text: str) -> None: ...

    def is_item_hovered(self) -> bool: ...

    def is_item_clicked(self, button: int = 0) -> bool: ...

    def begin_disabled(self, disabled: bool = True) -> None: ...

    def end_disabled(self) -> None: ...

    def same_line(self, offset: float = 0.0, spacing: float = -1.0) -> None: ...

    def push_id(self, id: str) -> None: ...

    def pop_id(self) -> None: ...

    def begin_child(self, id: str, size: tuple[float, float], border: bool = False) -> bool: ...

    def end_child(self) -> None: ...

    def begin_context_menu(self, id: str = '') -> bool: ...

    def end_context_menu(self) -> None: ...

    def menu_item(self, label: str, enabled: bool = True, selected: bool = False) -> bool: ...

    def begin_menu(self, label: str) -> bool: ...

    def end_menu(self) -> None: ...

    def get_content_region_avail(self) -> tuple[float, float]: ...

    def __getattr__(self, arg: str, /) -> object: ...

class WindowFlags:
    NONE: int = ...
    """No flags set"""

    NoScrollbar: int = ...
    """Disable scrollbar"""

    NoScrollWithMouse: int = ...
    """Disable mouse wheel scrolling"""

    MenuBar: int = ...
    """Enable menu bar"""

    NoResize: int = ...
    """Disable window resizing"""

    NoMove: int = ...
    """Disable window moving"""

    NoCollapse: int = ...
    """Disable window collapsing"""

    AlwaysAutoResize: int = ...
    """Auto-resize window to fit content"""

    NoTitleBar: int = ...
    """Hide window title bar"""

    NoNavFocus: int = ...
    """Disable navigation focus"""

    NoInputs: int = ...
    """Disable all input capture"""

    NoBackground: int = ...
    """Disable window background"""

    NoFocusOnAppearing: int = ...
    """Disable focus when window appears"""

    NoBringToFrontOnFocus: int = ...
    """Disable bringing window to front on focus"""

class UILayout:
    def __init__(self) -> None:
        """Create a UILayout for drawing UI elements"""

    WindowFlags: lichtfeld.ui.WindowFlags = ...
    """Window flags constants"""

    def label(self, text: str) -> None:
        """Draw a text label"""

    def label_centered(self, text: str) -> None:
        """Draw a horizontally centered text label"""

    def heading(self, text: str) -> None:
        """Draw a bold heading text"""

    def text_colored(self, text: str, color: object) -> None:
        """Draw text with RGB or RGBA color tuple"""

    def text_colored_centered(self, text: str, color: object) -> None:
        """Draw centered text with RGB or RGBA color tuple"""

    def text_selectable(self, text: str, height: float = 0.0) -> None:
        """Draw selectable read-only text area"""

    def text_wrapped(self, text: str) -> None:
        """Draw word-wrapped text"""

    def text_disabled(self, text: str) -> None:
        """Draw greyed-out disabled text"""

    def bullet_text(self, text: str) -> None:
        """Draw text with a bullet point prefix"""

    def button(self, label: str, size: tuple[float, float] = (0.0, 0.0)) -> bool:
        """Draw a button, returns True if clicked"""

    def button_callback(self, label: str, callback: object | None = None, size: tuple[float, float] = (0.0, 0.0)) -> bool:
        """Draw a button that invokes callback on click"""

    def small_button(self, label: str) -> bool:
        """Draw a small inline button, returns True if clicked"""

    def checkbox(self, label: str, value: bool) -> tuple[bool, bool]:
        """Draw a checkbox, returns (changed, value)"""

    def radio_button(self, label: str, current: int, value: int) -> tuple[bool, int]:
        """Draw a radio button, returns (clicked, selected_value)"""

    def slider_float(self, label: str, value: float, min: float, max: float) -> tuple[bool, float]:
        """Draw a float slider, returns (changed, value)"""

    def slider_int(self, label: str, value: int, min: int, max: int) -> tuple[bool, int]:
        """Draw an int slider, returns (changed, value)"""

    def slider_float2(self, label: str, value: tuple[float, float], min: float, max: float) -> tuple[bool, tuple[float, float]]:
        """Draw a 2-component float slider, returns (changed, value)"""

    def slider_float3(self, label: str, value: tuple[float, float, float], min: float, max: float) -> tuple[bool, tuple[float, float, float]]:
        """Draw a 3-component float slider, returns (changed, value)"""

    def drag_float(self, label: str, value: float, speed: float = 1.0, min: float = 0.0, max: float = 0.0) -> tuple[bool, float]:
        """Draw a draggable float input, returns (changed, value)"""

    def drag_int(self, label: str, value: int, speed: float = 1.0, min: int = 0, max: int = 0) -> tuple[bool, int]:
        """Draw a draggable int input, returns (changed, value)"""

    def input_text(self, label: str, value: str) -> tuple[bool, str]:
        """Draw a text input field, returns (changed, value)"""

    def input_text_with_hint(self, label: str, hint: str, value: str) -> tuple[bool, str]:
        """Draw a text input with placeholder hint, returns (changed, value)"""

    def input_float(self, label: str, value: float, step: float = 0.0, step_fast: float = 0.0, format: str = '%.3f') -> tuple[bool, float]:
        """Draw a float input field with step buttons, returns (changed, value)"""

    def input_int(self, label: str, value: int, step: int = 1, step_fast: int = 100) -> tuple[bool, int]:
        """Draw an int input field with step buttons, returns (changed, value)"""

    def input_int_formatted(self, label: str, value: int, step: int = 0, step_fast: int = 0) -> tuple[bool, int]:
        """Draw a formatted int input field, returns (changed, value)"""

    def stepper_float(self, label: str, value: float, steps: Sequence[float] = [1.0, 0.10000000149011612, 0.009999999776482582]) -> tuple[bool, float]:
        """
        Draw a float input with increment/decrement buttons, returns (changed, value)
        """

    def path_input(self, label: str, value: str, folder_mode: bool = True, dialog_title: str = '') -> tuple[bool, str]:
        """
        Unsupported on compatibility UILayout. In a draw hook, warns once and returns (False, value); use RmlUILayout.path_input in a panel.
        """

    def color_edit3(self, label: str, color: tuple[float, float, float]) -> tuple[bool, tuple[float, float, float]]:
        """Draw an RGB color editor, returns (changed, color)"""

    def color_edit4(self, label: str, color: tuple[float, float, float, float]) -> tuple[bool, tuple[float, float, float, float]]:
        """Draw an RGBA color editor, returns (changed, color)"""

    def color_picker3(self, label: str, color: tuple[float, float, float]) -> tuple[bool, tuple[float, float, float]]:
        """Draw a full RGB color picker widget, returns (changed, color)"""

    def color_button(self, label: str, color: object, size: tuple[float, float] = (0.0, 0.0)) -> bool:
        """Draw a color swatch button, returns True if clicked"""

    def combo(self, label: str, current_idx: int, items: Sequence[str]) -> tuple[bool, int]:
        """Draw a combo dropdown, returns (changed, index)"""

    def listbox(self, label: str, current_idx: int, items: Sequence[str], height_items: int = -1) -> tuple[bool, int]:
        """Draw a listbox, returns (changed, index)"""

    def separator(self) -> None:
        """Draw a horizontal separator line"""

    def spacing(self) -> None:
        """Add vertical spacing"""

    def same_line(self, offset: float = 0.0, spacing: float = -1.0) -> None:
        """Place next element on the same line"""

    def new_line(self) -> None:
        """Move cursor to a new line"""

    def indent(self, width: float = 0.0) -> None:
        """Increase indentation level"""

    def unindent(self, width: float = 0.0) -> None:
        """Decrease indentation level"""

    def set_next_item_width(self, width: float) -> None:
        """Set width of the next UI element"""

    def begin_group(self) -> None:
        """Begin a layout group"""

    def end_group(self) -> None:
        """End a layout group"""

    def collapsing_header(self, label: str, default_open: bool = False) -> bool:
        """Draw a collapsible header, returns True if open"""

    def tree_node(self, label: str) -> bool:
        """Draw a tree node, returns True if open"""

    def tree_node_ex(self, label: str, flags: str = '') -> bool:
        """Draw a tree node with flags string, returns True if open"""

    def set_next_item_open(self, is_open: bool) -> None:
        """Force the next tree node or collapsing header open/closed"""

    def tree_pop(self) -> None:
        """Pop a tree node level"""

    def begin_table(self, id: str, columns: int) -> bool:
        """Begin a table with given column count, returns True if visible"""

    def table_setup_column(self, label: str, width: float = 0.0) -> None:
        """Set up a table column with optional fixed width"""

    def end_table(self) -> None:
        """End the current table"""

    def table_next_row(self) -> None:
        """Advance to the next table row"""

    def table_next_column(self) -> None:
        """Advance to the next table column"""

    def table_set_column_index(self, column: int) -> bool:
        """Set active column by index, returns True if visible"""

    def table_headers_row(self) -> None:
        """Draw the table header row"""

    def table_set_bg_color(self, target: int, color: object) -> None:
        """Set table background color for target region"""

    def button_styled(self, label: str, style: str, size: tuple[float, float] = (0.0, 0.0)) -> bool:
        """Draw a themed button (primary, success, warning, error, secondary)"""

    def push_item_width(self, width: float) -> None:
        """Push item width onto the stack"""

    def pop_item_width(self) -> None:
        """Pop item width from the stack"""

    def plot_lines(self, label: str, values: Sequence[float], scale_min: float = 3.4028234663852886e+38, scale_max: float = 3.4028234663852886e+38, size: tuple[float, float] = (0.0, 0.0)) -> None:
        """Draw a line plot from float values"""

    def selectable(self, label: str, selected: bool = False, height: float = 0.0) -> bool:
        """Draw a selectable item, returns True if clicked"""

    def begin_context_menu(self, id: str = '') -> bool:
        """Begin a styled right-click context menu"""

    def end_context_menu(self) -> None:
        """End context menu"""

    def begin_popup(self, id: str) -> bool:
        """Begin a popup by id, returns True if open"""

    def open_popup(self, id: str) -> None:
        """Open a popup by id"""

    def end_popup(self) -> None:
        """End the current popup"""

    def menu_item(self, label: str, enabled: bool = True, selected: bool = False) -> bool:
        """Draw a menu item, returns True if clicked"""

    def begin_menu(self, label: str) -> bool:
        """Begin a sub-menu, returns True if open"""

    def end_menu(self) -> None:
        """End the current sub-menu"""

    def input_text_enter(self, label: str, value: str) -> tuple[bool, str]:
        """Draw a text input that confirms on Enter, returns (entered, value)"""

    def set_keyboard_focus_here(self) -> None:
        """Set keyboard focus to the next widget"""

    def is_window_focused(self) -> bool:
        """Check if current window is focused"""

    def is_window_hovered(self) -> bool:
        """Check if current window is hovered"""

    def capture_keyboard_from_app(self, capture: bool = True) -> None:
        """Set keyboard capture flag for the application"""

    def capture_mouse_from_app(self, capture: bool = True) -> None:
        """Set mouse capture flag for the application"""

    def set_scroll_here_y(self, center_y_ratio: float = 0.5) -> None:
        """Scroll to current cursor Y position"""

    def get_cursor_screen_pos(self) -> tuple[float, float]:
        """Get cursor position in screen coordinates as (x, y)"""

    def get_mouse_pos(self) -> tuple[float, float]:
        """Get mouse position in screen coordinates as (x, y)"""

    def get_window_pos(self) -> tuple[float, float]:
        """Get window position in screen coordinates as (x, y)"""

    def get_window_width(self) -> float:
        """Get current window width in pixels"""

    def get_text_line_height(self) -> float:
        """Get height of a single text line in pixels"""

    def begin_popup_modal(self, title: str) -> bool:
        """Begin a modal popup, returns True if visible"""

    def end_popup_modal(self) -> None:
        """End the current modal popup"""

    def close_current_popup(self) -> None:
        """Close the currently open popup"""

    def set_next_window_pos_center(self) -> None:
        """Center the next window on the main viewport"""

    def set_next_window_pos_viewport_center(self, always: bool = False) -> None:
        """Center the next window on the 3D viewport"""

    def set_next_window_focus(self) -> None:
        """Set focus to the next window"""

    def push_modal_style(self) -> None:
        """Push modal dialog style onto the style stack"""

    def pop_modal_style(self) -> None:
        """Pop modal dialog style from the style stack"""

    def get_content_region_avail(self) -> tuple[float, float]:
        """Get available content region as (width, height)"""

    def get_cursor_pos(self) -> tuple[float, float]:
        """Get cursor position within the window as (x, y)"""

    def set_cursor_pos_x(self, x: float) -> None:
        """Set horizontal cursor position within the window"""

    def calc_text_size(self, text: str) -> tuple[float, float]:
        """Calculate text dimensions as (width, height)"""

    def begin_disabled(self, disabled: bool = True) -> None:
        """Begin a disabled UI region"""

    def end_disabled(self) -> None:
        """End a disabled UI region"""

    def image(self, texture_id: int, size: tuple[float, float], tint: object | None = None) -> None:
        """Draw an image from a UI texture ID"""

    def image_uv(self, texture_id: int, size: tuple[float, float], uv0: tuple[float, float], uv1: tuple[float, float], tint: object | None = None) -> None:
        """Draw an image with custom UV coordinates"""

    def image_button(self, id: str, texture_id: int, size: tuple[float, float], tint: object | None = None) -> bool:
        """Draw an image button, returns True if clicked"""

    def toolbar_button(self, id: str, texture_id: int, size: tuple[float, float], selected: bool = False, disabled: bool = False, tooltip: str = '') -> bool:
        """Draw a toolbar-style icon button with selection state"""

    def image_texture(self, texture: DynamicTexture, size: tuple[float, float], tint: object | None = None) -> None:
        """Draw a DynamicTexture with automatic UV scaling"""

    def image_tensor(self, label: str, tensor: lichtfeld.Tensor, size: tuple[float, float], tint: object | None = None) -> None:
        """Draw a tensor as an image, caching the UI texture by label"""

    def begin_drag_drop_source(self) -> bool:
        """Begin a drag-drop source on the last item, returns True if dragging"""

    def set_drag_drop_payload(self, type: str, data: str) -> None:
        """Set the drag-drop payload type and data string"""

    def end_drag_drop_source(self) -> None:
        """End the drag-drop source"""

    def begin_drag_drop_target(self) -> bool:
        """Begin a drag-drop target on the last item, returns True if active"""

    def accept_drag_drop_payload(self, type: str) -> str | None:
        """Accept a drag-drop payload by type, returns data string or None"""

    def end_drag_drop_target(self) -> None:
        """End the drag-drop target"""

    def progress_bar(self, fraction: float, overlay: str = '', width: float = 0.0, height: float = 0.0) -> None:
        """Draw a progress bar with fraction 0.0-1.0"""

    def set_tooltip(self, text: str) -> None:
        """Show tooltip on hover of the previous item"""

    def is_item_hovered(self) -> bool:
        """Check if the previous item is hovered"""

    def is_item_clicked(self, button: int = 0) -> bool:
        """Check if the previous item was clicked"""

    def is_item_active(self) -> bool:
        """Check if the previous item is active"""

    def is_mouse_double_clicked(self, button: int = 0) -> bool:
        """Check if mouse button was double-clicked this frame"""

    def is_mouse_dragging(self, button: int = 0) -> bool:
        """Check if mouse button is being dragged"""

    def get_mouse_wheel(self) -> float:
        """Get mouse wheel delta for this frame"""

    def get_mouse_delta(self) -> tuple[float, float]:
        """Get mouse movement delta as (dx, dy)"""

    def invisible_button(self, id: str, size: tuple[float, float]) -> bool:
        """Draw an invisible button region, returns True if clicked"""

    def set_cursor_pos(self, pos: tuple[float, float]) -> None:
        """Set cursor position within the window as (x, y)"""

    def begin_child(self, id: str, size: tuple[float, float], border: bool = False) -> bool:
        """Begin a child window region, returns True if visible"""

    def end_child(self) -> None:
        """End the child window region"""

    def begin_menu_bar(self) -> bool:
        """Begin the window menu bar, returns True if visible"""

    def end_menu_bar(self) -> None:
        """End the window menu bar"""

    def menu_item_toggle(self, label: str, shortcut: str, selected: bool) -> bool:
        """Draw a toggleable menu item with shortcut text"""

    def menu_item_shortcut(self, label: str, shortcut: str, enabled: bool = True) -> bool:
        """Draw a menu item with shortcut text"""

    def push_id(self, id: str) -> None:
        """Push a string ID onto the ID stack"""

    def push_id_int(self, id: int) -> None:
        """Push an integer ID onto the ID stack"""

    def pop_id(self) -> None:
        """Pop the last ID from the ID stack"""

    def begin_window(self, title: str, flags: int = 0) -> bool:
        """Begin a window, returns True if not collapsed"""

    def begin_window_closable(self, title: str, flags: int = 0) -> tuple[bool, bool]:
        """Begin a closable window, returns (visible, open)"""

    def end_window(self) -> None:
        """End the current window"""

    def push_window_style(self) -> None:
        """Push themed window rounding and padding styles"""

    def pop_window_style(self) -> None:
        """Pop window styles pushed by push_window_style"""

    def set_next_window_pos(self, pos: tuple[float, float], first_use: bool = False) -> None:
        """Set position of the next window as (x, y)"""

    def set_next_window_size(self, size: tuple[float, float], first_use: bool = False) -> None:
        """Set size of the next window as (width, height)"""

    def set_next_window_pos_centered(self, first_use: bool = False) -> None:
        """Center the next window on the main viewport"""

    def set_next_window_bg_alpha(self, alpha: float) -> None:
        """Set background alpha of the next window"""

    def get_viewport_pos(self) -> tuple[float, float]:
        """Get 3D viewport position as (x, y)"""

    def get_viewport_size(self) -> tuple[float, float]:
        """Get 3D viewport size as (width, height)"""

    def get_dpi_scale(self) -> float:
        """Get current DPI scale factor"""

    def set_mouse_cursor_hand(self) -> None:
        """Set mouse cursor to hand pointer"""

    def push_style_var(self, var: str, value: float) -> None:
        """Push a float style variable by name"""

    def push_style_var_vec2(self, var: str, value: tuple[float, float]) -> None:
        """Push a vec2 style variable by name"""

    def pop_style_var(self, count: int = 1) -> None:
        """Pop style variables from the stack"""

    def push_style_color(self, col: str, color: object) -> None:
        """Push a style color override by name"""

    def pop_style_color(self, count: int = 1) -> None:
        """Pop style colors from the stack"""

    def prop(self, data: object, prop_id: str, text: str | None = None) -> tuple[bool, object]:
        """Draw a property widget based on metadata (auto-selects widget type)"""

    def row(self) -> SubLayout:
        """Create a horizontal row sub-layout"""

    def column(self) -> SubLayout:
        """Create a vertical column sub-layout"""

    def split(self, factor: float = 0.5) -> SubLayout:
        """Create a split sub-layout with given factor"""

    def box(self) -> SubLayout:
        """Create a bordered box sub-layout"""

    def grid_flow(self, columns: int = 0, even_columns: bool = True, even_rows: bool = True) -> SubLayout:
        """Create a responsive grid sub-layout"""

    def prop_enum(self, data: object, prop_id: str, value: str, text: str = '') -> bool:
        """Draw an enum toggle button for a property value"""

    def prop_search(self, data: object, prop_id: str, search_data: object, search_prop: str, text: str = '') -> tuple[bool, int]:
        """Searchable dropdown for selecting from a collection"""

    @overload
    def template_list(self, list_type_id: str, list_id: str, data: object, prop_id: str, active_data: object, active_prop: str, rows: int = 5) -> tuple[int, int]:
        """Unsupported on UILayout; use RmlUILayout.template_list."""

    @overload
    def template_list(self, listtype_name: str, list_id: str, data: object, propname: str, active_index: int, rows: int = 5) -> tuple[bool, int]: ...

    def menu(self, menu_id: str, text: str = '', icon: str = '') -> None:
        """Inline menu reference"""

    def popover(self, panel_id: str, text: str = '', icon: str = '') -> None:
        """Panel popover"""

    def draw_circle(self, x: float, y: float, radius: float, color: object, segments: int = 32, thickness: float = 1.0) -> None:
        """
        Enqueue a circle in the active viewport ScreenOverlayRenderer using absolute screen coordinates. Emits nothing outside an overlay frame.
        """

    def draw_circle_filled(self, x: float, y: float, radius: float, color: object, segments: int = 32) -> None:
        """Draw a filled circle at (x, y) with given radius and color"""

    def draw_rect(self, x0: float, y0: float, x1: float, y1: float, color: object, thickness: float = 1.0) -> None:
        """Draw a rectangle outline from (x0,y0) to (x1,y1)"""

    def draw_rect_filled(self, x0: float, y0: float, x1: float, y1: float, color: object, background: bool = False) -> None:
        """Enqueue a filled overlay rectangle; background is compatibility-only."""

    def draw_rect_rounded(self, x0: float, y0: float, x1: float, y1: float, color: object, rounding: float, thickness: float = 1.0, background: bool = False) -> None:
        """
        Enqueue a tessellated rounded outline; background is compatibility-only.
        """

    def draw_rect_rounded_filled(self, x0: float, y0: float, x1: float, y1: float, color: object, rounding: float, background: bool = False) -> None:
        """Enqueue a tessellated rounded fill; background is compatibility-only."""

    def draw_triangle_filled(self, x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, color: object, background: bool = False) -> None:
        """Enqueue a filled overlay triangle; background is compatibility-only."""

    def draw_line(self, x0: float, y0: float, x1: float, y1: float, color: object, thickness: float = 1.0) -> None:
        """Draw a line from (x0,y0) to (x1,y1)"""

    def draw_polyline(self, points: Sequence[tuple[float, float]], color: object, closed: bool = False, thickness: float = 1.0) -> None:
        """Draw a polyline through the given points"""

    def draw_poly_filled(self, points: Sequence[tuple[float, float]], color: object) -> None:
        """Draw a filled convex polygon"""

    def draw_text(self, x: float, y: float, text: str, color: object, background: bool = False) -> None:
        """
        Enqueue overlay text at absolute screen coordinates; background is ignored.
        """

    def draw_window_rect_filled(self, x0: float, y0: float, x1: float, y1: float, color: object) -> None:
        """Enqueue a filled rectangle in the viewport ScreenOverlayRenderer."""

    def draw_window_rect(self, x0: float, y0: float, x1: float, y1: float, color: object, thickness: float = 1.0) -> None:
        """Enqueue a rectangle outline in the viewport ScreenOverlayRenderer."""

    def draw_window_rect_rounded(self, x0: float, y0: float, x1: float, y1: float, color: object, rounding: float, thickness: float = 1.0) -> None:
        """Enqueue a tessellated rounded outline in the viewport overlay."""

    def draw_window_rect_rounded_filled(self, x0: float, y0: float, x1: float, y1: float, color: object, rounding: float) -> None:
        """Enqueue a tessellated rounded fill in the viewport overlay."""

    def draw_window_line(self, x0: float, y0: float, x1: float, y1: float, color: object, thickness: float = 1.0) -> None:
        """Enqueue a line in the viewport ScreenOverlayRenderer."""

    def draw_window_text(self, x: float, y: float, text: str, color: object) -> None:
        """Enqueue text in the viewport ScreenOverlayRenderer."""

    def draw_window_triangle_filled(self, x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, color: object) -> None:
        """
        Enqueue a filled triangle in the viewport ScreenOverlayRenderer. Like every draw_window_* alias, coordinates are absolute screen space.
        """

    def crf_curve_preview(self, label: str, gamma: float, toe: float, shoulder: float, gamma_r: float = 0.0, gamma_g: float = 0.0, gamma_b: float = 0.0) -> None:
        """
        Unsupported in layout APIs; use the retained RmlUi <crf-curve> custom element.
        """

    def chromaticity_diagram(self, label: str, red_x: float, red_y: float, green_x: float, green_y: float, blue_x: float, blue_y: float, neutral_x: float, neutral_y: float, range: float = 0.5) -> tuple[bool, list[float]]:
        """
        Unsupported in layout APIs; use the retained RmlUi <chromaticity-diagram> custom element.
        """

    def template_tree(self, label: str, draw_callback: object, default_open: bool = False) -> bool:
        """Unsupported on UILayout; use RmlUILayout.collapsing_header."""

    def template_id(self, label: str, items: Sequence[str], current_id: str) -> tuple[bool, str]:
        """Unsupported on UILayout; use RmlUILayout.combo."""

def open_image_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select an image file. Returns empty string if cancelled.
    """

def open_environment_map_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select an environment map (.hdr, .exr). Returns empty string if cancelled.
    """

def open_folder_dialog(title: str = 'Select Folder', start_dir: str = '') -> str:
    """Open a folder selection dialog. Returns empty string if cancelled."""

def open_file_dialog(start_dir: str = '') -> str:
    """Open a native file picker. Returns an empty string on cancellation."""

def open_project_file_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select a LichtFeld project (.licht). Returns empty string if cancelled.
    """

def save_project_file_dialog(default_name: str = 'project.licht', start_dir: str = '') -> str:
    """
    Choose a destination for a new LichtFeld project. Returns empty string if cancelled.
    """

def open_image_file_dialog(start_dir: str = '') -> str:
    """Select a still photo; returns empty if cancelled"""

def open_ply_file_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select a splat file (.ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz). Returns empty string if cancelled.
    """

def open_mesh_file_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select a mesh file. Returns empty string if cancelled.
    """

def open_init_file_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select a training initialization file: a splat, point cloud or mesh. Returns empty string if cancelled.
    """

def open_checkpoint_file_dialog() -> str:
    """
    Open a file dialog to select a checkpoint file. Returns empty string if cancelled.
    """

def open_ppisp_file_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select a PPISP sidecar file. Returns empty string if cancelled.
    """

def open_json_file_dialog() -> str:
    """
    Open a file dialog to select a JSON config file. Returns empty string if cancelled.
    """

def open_cube_file_dialog() -> str:
    """
    Open a file dialog to select a .cube 3D LUT file. Returns empty string if cancelled.
    """

def open_csv_file_dialog() -> str:
    """
    Open a file dialog to select a CSV file. Returns empty string if cancelled.
    """

def open_xml_file_dialog() -> str:
    """
    Open a file dialog to select a Metashape XML file. Returns empty string if cancelled.
    """

def open_las_file_dialog() -> str:
    """
    Open a file dialog to select a LAS or LAZ point cloud file. Returns empty string if cancelled.
    """

def save_las_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for LAS files. Returns empty string if cancelled.
    """

def save_laz_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for LAZ compressed files. Returns empty string if cancelled.
    """

def save_text_file_dialog(default_name: str = 'lichtfeld_logs') -> str:
    """Choose a text log export path. Returns empty string if cancelled."""

def save_json_file_dialog(default_name: str = 'config.json') -> str:
    """Choose a JSON path. Returns empty string if cancelled."""

def save_json_file_dialog_with_confirmation(default_name: str = 'config.json') -> tuple[str, bool]:
    """Return (JSON path, overwrite_confirmed); empty path on cancellation."""

def save_obj_file_dialog_with_confirmation(default_name: str = 'collision.obj') -> tuple[str, bool]:
    """Return (OBJ path, overwrite_confirmed); empty path on cancellation."""

def save_png_file_dialog(default_name: str = 'export.png') -> str:
    """
    Open a save file dialog for PNG images. Returns empty string if cancelled.
    """

def save_jpg_file_dialog(default_name: str = 'export.jpg') -> str:
    """
    Open a save file dialog for JPEG images. Returns empty string if cancelled.
    """

def save_ply_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for PLY files. Returns empty string if cancelled.
    """

def save_sog_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for SOG files. Returns empty string if cancelled.
    """

def save_ssog_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for SSOG files. Returns empty string if cancelled.
    """

def save_spz_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for SPZ files. Returns empty string if cancelled.
    """

def save_schematic_file_dialog(default_name: str = 'scene.schem') -> str:
    """Choose a Voxel Schematic path. Returns empty string if cancelled."""

def save_asog_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for an ASOG file. Returns empty string if cancelled.
    """

def save_trigsbin_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for a TRiGS file. Returns empty string if cancelled.
    """

def save_glb_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for GLB (SPZ glTF) files. Returns empty string if cancelled.
    """

def save_usd_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for USD files. Returns empty string if cancelled.
    """

def save_usdz_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for USDZ files. Returns empty string if cancelled.
    """

def save_html_file_dialog(default_name: str = 'viewer') -> str:
    """
    Open a save file dialog for HTML viewer files. Returns empty string if cancelled.
    """

def save_rad_file_dialog(default_name: str = 'export') -> str:
    """
    Open a save file dialog for RAD files. Returns empty string if cancelled.
    """

def open_dataset_folder_dialog(default_path: str = '') -> str:
    """
    Open a folder dialog to select a dataset. Returns empty string if cancelled.
    """

def select_colmap_sparse_folder_dialog(default_path: str = '') -> str:
    """
    Open a folder dialog to select the COLMAP sparse export folder. Returns empty string if cancelled.
    """

def open_video_file_dialog() -> str:
    """
    Open a file dialog to select a video file. Returns empty string if cancelled.
    """

def open_slam_capture_file_dialog() -> str:
    """
    Open a file dialog to select a video or MCAP SLAM capture. Returns empty string if cancelled.
    """

def open_slam_capture_files_dialog() -> list[str]:
    """
    Open a multi-file dialog to select one or more videos or an MCAP SLAM capture. Returns empty list if cancelled.
    """

def open_new_project_file_dialog(start_dir: str = '') -> str:
    """
    Open a file dialog to select a splat file, video (.mp4, .mov, .insv, .osv), or .mcap capture.
    """

def open_url(url: str) -> None:
    """Open a URL in the default browser."""

def set_tool(tool: str) -> None:
    """
    Switch to a toolbar tool (none, selection, translate, rotate, scale, mirror, align, cropbox)
    """

class Key(enum.Enum):
    ESCAPE = 526

    ENTER = 525

    TAB = 512

    BACKSPACE = 523

    DELETE = 522

    SPACE = 524

    LEFT = 513

    RIGHT = 514

    UP = 515

    DOWN = 516

    HOME = 519

    END = 520

    B = 547

    E = 550

    F = 551

    I = 554

    M = 558

    O = 560

    R = 563

    T = 565

    X = 569

    _1 = 537

    MINUS = 598

    EQUAL = 602

    F2 = 573

def is_key_pressed(key: Key, repeat: bool = False) -> bool:
    """
    Return the SDL-backed rising edge for the current UI frame. Must be queried on the UI thread; returns False before frame initialization. The repeat argument is retained only for call compatibility; key repeat is not emitted.
    """

def is_key_down(key: Key) -> bool:
    """Return the current SDL keyboard level for the key."""

def is_ctrl_down() -> bool:
    """Check if Ctrl is currently held"""

def is_shift_down() -> bool:
    """Check if Shift is currently held"""

def is_mouse_button_down(button: int = 0) -> bool:
    """Check if a mouse button is held: 0 left, 1 right, 2 middle"""

def begin_value_drag() -> bool:
    """
    Hide and lock the pointer for a value drag from a UI event handler. Motion keeps accumulating past the window edge; returns False when the pointer cannot be locked.
    """

def take_value_drag_delta() -> float:
    """
    Horizontal pointer motion in window points since the previous call during a value drag.
    """

def value_drag_state() -> str:
    """
    'active' while the value drag holds the pointer, 'cancelled' after Escape, the right button or focus loss ended it, otherwise 'idle'.
    """

def request_viewport_overlay_sync() -> None:
    """
    Run the viewport overlay's document sync on the next frame. It does not wake the frame loop; pair it with request_redraw when no input will arrive.
    """

def end_value_drag() -> None:
    """
    Release the value drag pointer lock and return the pointer to where the drag started.
    """

@overload
def tr(key: str) -> str:
    """Get localized string by key"""

@overload
def tr(key: str) -> str:
    """Translate a string key"""

def loc_set(key: str, value: str) -> None:
    """Override a localization string at runtime"""

def loc_clear(key: str) -> None:
    """Clear a localization override"""

def loc_clear_all() -> None:
    """Clear all localization overrides"""

def register_popup_draw_callback(callback: object) -> None:
    """Register a legacy immediate-mode callback for drawing popup content"""

def unregister_popup_draw_callback(callback: object) -> None:
    """Unregister a legacy popup draw callback"""

def on_show_new_project_dialog(callback: object) -> None:
    """Register callback for ShowNewProjectDialog event"""

def on_show_resume_checkpoint_popup(callback: object) -> None:
    """Register callback for ShowResumeCheckpointPopup event"""

def on_request_exit(callback: object) -> None:
    """
    Register callback for the close-decision prompt (receives training_in_progress: bool)
    """

def on_project_switch_confirmation(callback: object) -> None:
    """Register callback for a dirty project-switch decision"""

def on_show_load_file_confirmation(callback: object) -> None:
    """
    Register callback for a load-file wipe confirmation (receives paths: list[str], is_dataset: bool, replace: bool)
    """

def on_show_load_file_confirmation_with_batch(callback: object) -> None:
    """
    Register a load-file confirmation callback with batch provenance (receives paths: list[str], is_dataset: bool, replace: bool, user_batch: bool). Replaces the callback registered through either load-file confirmation API.
    """

def on_stop_training_confirmation(callback: object) -> None:
    """Register callback for a stop-training project-switch decision"""

def on_open_camera_preview(callback: object) -> None:
    """Register callback for OpenCameraPreview event"""

def set_exit_popup_open(open: bool) -> None:
    """Set exit popup open state (for window close callback)"""

def get_active_tool() -> str:
    """Get the currently active tool id from C++ EditorContext"""

def consume_tool_restore_guard() -> bool:
    """Consume the one-shot native tool restore guard"""

def is_tool_available(id: str) -> bool:
    """Check whether a builtin tool is currently available"""

def set_active_tool(id: str) -> None:
    """Set the active tool via C++ event"""

def activate_crop_tool(role: str) -> bool:
    """
    Activate the pre-training roi or crop tool and select its volume, creating a box when there is none
    """

def set_active_operator(id: str, gizmo_type: str = '') -> None:
    """Set active operator with optional gizmo type"""

def get_active_operator() -> str:
    """Get the currently active operator id"""

def get_gizmo_type() -> str:
    """Get the gizmo type for the current operator"""

def clear_active_operator() -> None:
    """Clear the active operator"""

def has_active_operator() -> bool:
    """Check if an operator is currently active"""

def can_edit_gaussian_selection() -> bool:
    """Return true when Gaussian selection editing is available"""

def is_splat_editing_blocked() -> bool:
    """
    Return true while a visible streamed model blocks splat-level selection and edits
    """

def is_node_streamed(name: str) -> bool:
    """Return true when the named node shows a streamed, read-only model"""

def has_gaussian_selection() -> bool:
    """Return true when any Gaussians are selected"""

def has_gaussian_clipboard() -> bool:
    """Return true when copied Gaussians are available for paste"""

def copy_gaussian_selection() -> None:
    """Copy selected Gaussians to the internal Gaussian clipboard"""

def cut_gaussian_selection() -> None:
    """Cut selected Gaussians to the internal Gaussian clipboard"""

def paste_gaussian_selection() -> None:
    """Paste copied Gaussians from the internal Gaussian clipboard"""

def invert_gaussian_selection() -> None:
    """Invert the current Gaussian selection"""

def select_all_gaussians() -> None:
    """Select all editable Gaussians"""

def deselect_all_gaussians() -> None:
    """Deselect all selected Gaussians"""

def set_gizmo_type(type: str) -> None:
    """Set gizmo type without blocking camera"""

def clear_gizmo() -> None:
    """Clear gizmo type"""

def get_active_submode() -> str:
    """Get active selection submode"""

def set_selection_mode(mode: str, mark_session_dirty: bool = True) -> None:
    """Set selection mode"""

def execute_mirror(axis: str) -> None:
    """Execute mirror on axis (x, y, z)"""

def go_to_camera_view(cam_uid: int, view_index: int = -1) -> None:
    """Go to camera view by UID and optional split view index"""

def open_camera_preview(cam_uid: int, view_index: int = -1) -> None:
    """
    Open the image preview panel for a camera UID and optional split view index
    """

def get_camera_view_label(cam_uid: int, view_index: int = -1) -> str:
    """
    Return the display label for a split camera view (empty if the camera does not split).
    """

def get_camera_view_dimensions(cam_uid: int, view_index: int = -1, undistort: bool = False) -> tuple[int, int]:
    """
    Return the undistorted output (width, height) for a camera view, or (0, 0) if raw.
    """

def get_gt_comparison_views() -> list[tuple[int, str]]:
    """
    Get available split pinhole views (index, label) for the current GT comparison camera.
    """

def get_gt_comparison_view_index() -> int:
    """Get the active split view index for GT comparison."""

def set_gt_comparison_view_index(view_index: int) -> None:
    """Switch the active split pinhole view in GT comparison."""

def toggle_gt_comparison() -> None:
    """Toggle ground-truth comparison split view"""

def is_gt_comparison_active() -> bool:
    """
    Returns true if ground-truth comparison split view is currently enabled.
    """

def get_gt_comparison_mode() -> str:
    """Get ground-truth comparison mode: rgb, normal, depth, or loss."""

def set_gt_comparison_mode(mode: str) -> None:
    """Set ground-truth comparison mode."""

def get_gt_comparison_actual_size() -> bool:
    """Return whether GT comparison 1:1 pixel mode is requested."""

def set_gt_comparison_actual_size(enabled: bool) -> None:
    """Enable or disable GT comparison 1:1 pixel mode."""

def is_gt_comparison_actual_size_available() -> bool:
    """
    Return whether the selected GT camera supports RGB perspective 1:1 pixel mode, including usable saved undistortion calibration when distortion is present. Legacy projects may require dataset reimport and resave.
    """

def is_gt_comparison_actual_size_active() -> bool:
    """
    Return whether the currently published viewport frame uses GT comparison 1:1 pixel mode.
    """

def get_gt_comparison_actual_size_error() -> str:
    """
    Return the current GT 1:1 preparation error, retained during automatic recovery.
    """

def retry_gt_comparison_actual_size() -> None:
    """
    Retry requested GT 1:1 preparation immediately, reusing any valid source or active load.
    """

def cycle_gt_comparison_mode() -> str:
    """
    Cycle ground-truth comparison mode: rgb -> normal -> depth -> loss -> rgb.
    """

def reveal_in_file_manager(path: str) -> bool:
    """
    Reveal a file or directory in the OS file manager. Returns true on success.
    """

def apply_cropbox() -> None:
    """Apply the selected cropbox"""

def set_crop_tool_shape(shape: str) -> None:
    """Set the active crop tool shape: box, ellipsoid, or polygon"""

def get_crop_tool_shape() -> str:
    """Get the active crop tool shape"""

def set_crop_tool_operation(operation: str) -> None:
    """
    Set the active crop or selection-volume gizmo operation: translate, rotate, or scale
    """

def get_crop_tool_operation() -> str:
    """Get the active crop or selection-volume gizmo operation"""

def apply_crop_tool() -> None:
    """
    Apply the active crop tool primitive through the node-backed crop command path
    """

def set_crop_polygon_outline(uuid: str, vertices: Sequence[Sequence[float]]) -> bool:
    """Update a crop polygon outline in one undo step"""

def start_crop_polygon() -> None:
    """
    Edit the selected splat's or point cloud's crop polygon, or start drawing one on a camera-facing plane
    """

class ModelAlignmentDisplayMode(enum.Enum):
    SEPARATE = 0

    OVERLAY_LEFT = 1

    OVERLAY_RIGHT = 2

    WIPE = 3

class ModelAlignmentState:
    @property
    def active(self) -> bool: ...

    @property
    def preview(self) -> bool: ...

    @property
    def can_apply(self) -> bool: ...

    @property
    def linked(self) -> bool: ...

    @property
    def display_mode(self) -> ModelAlignmentDisplayMode: ...

    @property
    def can_swap_roles(self) -> bool: ...

    @property
    def has_pairs(self) -> bool: ...

    @property
    def can_delete_pair(self) -> bool: ...

    @property
    def can_undo(self) -> bool: ...

def get_model_alignment_state() -> ModelAlignmentState:
    """Current model alignment controls with named fields"""

def get_model_alignment_pairs() -> list[tuple[int, bool]]:
    """Get alignment pair numbers and whether both endpoints are placed"""

def select_model_alignment_pair(number: int) -> None:
    """Select a numbered alignment pair"""

def swap_model_alignment_roles() -> None:
    """Swap reference and moving model before picking points"""

def set_model_alignment_display(mode: ModelAlignmentDisplayMode) -> None:
    """
    Choose separate views, an overlay in either panel, or a shared-camera wipe
    """

def set_model_alignment_camera_link(linked: bool) -> None:
    """Link or unlink navigation in the alignment preview"""

def cancel_model_alignment() -> None:
    """Cancel model alignment and restore the previous views"""

def undo_model_alignment() -> None:
    """Undo the last point edit or exit alignment preview"""

def delete_model_alignment_pair() -> None:
    """Delete the selected matching point pair"""

def apply_model_alignment() -> bool:
    """Apply the matching-point alignment and end the session"""

def clear_model_alignment_points() -> None:
    """Clear matching points while keeping them available to Undo"""

def toggle_model_alignment_preview() -> None:
    """Switch between picking matching points and previewing model alignment"""

def can_apply_align() -> bool:
    """True when the align tool has 3 non-degenerate points ready to apply"""

def apply_align() -> bool:
    """Request the running align modal to apply the current triangle"""

def clear_align_points() -> None:
    """Request the running align modal to clear all picked points"""

def get_align_preview() -> bool:
    """Whether the alignment result is being previewed"""

def toggle_align_preview() -> None:
    """Switch between the original scene and the alignment preview"""

def get_align_axis_snap() -> bool:
    """Whether align plane-normal axis snap is enabled"""

def set_align_axis_snap(enabled: bool) -> None:
    """Enable or disable align plane-normal axis snap (session lifetime)"""

def get_align_edge_to_axis() -> bool:
    """Whether align edge-to-+X in-plane yaw is enabled"""

def set_align_edge_to_axis(enabled: bool) -> None:
    """Enable or disable align edge-to-+X in-plane yaw (session lifetime)"""

def can_apply_scale_distance() -> bool:
    """True when 2 valid points are picked for scale distance"""

def get_scale_distance_measured() -> float:
    """Get measured distance between 2 picked points"""

def apply_scale_distance(target_distance: float) -> bool:
    """Request scale distance modal to rescale scene"""

def clear_scale_distance() -> None:
    """Request scale distance modal to clear picked points"""

def get_scale_distance_points() -> list[list[float]]:
    """Get picked points for scale distance tool"""

def fit_crop_tool(use_percentile: bool = False) -> None:
    """
    Fit the active crop tool primitive through the node-backed crop command path
    """

def reset_crop_tool() -> None:
    """
    Reset the active crop tool primitive through the node-backed crop command path
    """

def delete_crop_tool_volume() -> None:
    """Delete the active crop tool primitive and leave the crop tool"""

def toggle_crop_tool_inverse() -> None:
    """
    Invert the selected crop polygon, crop box or ellipsoid, as the pie menu's Invert does
    """

def get_crop_tool_inverse() -> bool | None:
    """
    Whether the crop volume Invert acts on is inverted, or None without one
    """

def fit_cropbox_to_scene(use_percentile: bool = False) -> None:
    """Fit cropbox to scene bounds"""

def reset_cropbox() -> None:
    """Reset the selected cropbox"""

def add_cropbox(node_name: str) -> None:
    """Add a cropbox to the specified node"""

def add_ellipsoid(node_name: str) -> None:
    """Add an ellipsoid to the specified node"""

def apply_ellipsoid() -> None:
    """Apply the selected ellipsoid"""

def reset_ellipsoid() -> None:
    """Reset the selected ellipsoid"""

def fit_ellipsoid_to_scene(use_percentile: bool = False) -> None:
    """Fit ellipsoid to scene bounds"""

def duplicate_node(name: str) -> None:
    """Duplicate a node and its children"""

def merge_group(name: str) -> None:
    """Merge group children into a single model"""

def save_node_to_disk(node_name: str) -> None:
    """
    Save a SPLAT or POINTCLOUD node to disk as a PLY file. Opens a file dialog; does nothing if cancelled.
    """

def load_image_texture(path: str) -> tuple:
    """Load image as UI texture, returns (texture_id, width, height)"""

def load_thumbnail(path: str, max_size: int) -> tuple:
    """
    Load downscaled image as UI texture, returns (texture_id, width, height)
    """

def release_texture(texture_id: int) -> None:
    """Release a UI texture"""

def release_rml_texture(source: str) -> bool:
    """Release a cached RmlUi texture by source URL"""

def on_open_image_preview(callback: object, include_sequence: bool = False) -> None:
    """
    Register the preview callback for extracted images; optionally receive extraction-run metadata as a third argument.
    """

def sam_preview_submit(path: str, revision: str, mtime_ns: int, size_bytes: int, points: Sequence[Sequence[float]], box: Sequence[float] | None = None, refine_request: int = 0, refine_candidate: int = -1, weights: str = '', export_candidate: int = -1, exclude: bool = False, sequence: object | None = None, semantic: object | None = None) -> int:
    """
    UI thread: queue native SAM inference, bounded text/category detection, sequence tracking/inspection, or render a selected original-resolution mask. Semantic descriptions are BERT token ID lists; optional frames [first, last] searches an inclusive zero-based extraction interval without approving or saving proposals. The shared cache downloads the verified native LLMDet Tiny archive. Apply is a separate explicit action.
    """

def sam_preview_sequence_frames(run: str, first: int = 0, count: int = 64) -> list:
    """
    UI thread: read at most 256 current frame summaries from an extraction run.
    """

def sam_preview_approve_frames(run: str, updates: Sequence[tuple[int, int, bool]]) -> bool:
    """
    UI thread: atomically approve/revoke a group of (index, revision, approved) updates. Missing, duplicate or stale frames reject the whole group.
    """

def sam_preview_end_sequence(run: str) -> None:
    """
    UI thread: release an extraction review document; old run IDs cannot close a new document.
    """

def sam_preview_invalidate_frame(run: str, index: int) -> None:
    """
    UI thread: revoke a changed frame's proposal/approval while idle. Reject active work and preserve saved masks.
    """

def sam_preview_poll() -> dict:
    """UI thread: inspect the current disposable SAM proposal."""

def sam_preview_close() -> None:
    """
    UI thread: cancel the SAM session and retire GPU resources asynchronously.
    """

def sam_preview_apply(camera_uuid: str, request: int) -> None:
    """
    UI thread: apply the rendered full-resolution proposal to its unchanged source camera, with shared undo and project persistence.
    """

def preview_texture_status(source: str, document: rml.RmlDocument | None = None) -> str:
    """
    UI thread: return unknown, pending, ready or error for a revisioned preview URL in the given document, or the main context when omitted.
    """

def get_image_info(path: str) -> tuple:
    """
    Get image dimensions without loading pixel data, returns (width, height, channels)
    """

def sample_image_color(path: str, x: int, y: int, radius: int = 10) -> tuple:
    """
    Sample source pixels as (r, g, b) in 0..1. Releases the GIL during image IO.
    Raises RuntimeError on decode failure and ValueError on invalid coordinates or radius.
    Unlike earlier versions, failures raise instead of returning (0, 0, 0); plugins must handle errors.
    """

def preload_image_async(path: str) -> None:
    """Start async preload of image data"""

def is_preload_ready(path: str) -> bool:
    """Check if preloaded image is ready"""

def get_preloaded_texture(path: str) -> tuple:
    """Get preloaded image as UI texture, returns (texture_id, width, height)"""

def cancel_preload(path: str) -> None:
    """Cancel a pending preload"""

def clear_preload_cache() -> None:
    """Clear all pending preloads"""

def is_sequencer_visible() -> bool:
    """Check if sequencer panel is visible"""

def section_header(text: str) -> None:
    """Draw a section header with text and separator"""

def set_sequencer_visible(visible: bool) -> None:
    """Set sequencer panel visibility"""

def show_sequencer_export() -> bool:
    """
    Open the sequencer and its video export dialog; returns false when video export is unavailable
    """

def is_drag_hovering() -> bool:
    """Check if files are being dragged over the window"""

def is_startup_visible() -> bool:
    """Check if startup overlay is visible"""

def is_scene_empty() -> bool:
    """Check if no scene is loaded"""

def get_export_state() -> dict:
    """Get current export progress state"""

def cancel_export() -> None:
    """Cancel an ongoing export operation"""

def get_import_state() -> dict:
    """Get current import progress state"""

def dismiss_import() -> None:
    """Dismiss the import completion overlay"""

def cancel_gallery_import() -> bool:
    """Request gallery import cancellation without waiting for its worker"""

def get_video_export_state() -> dict:
    """Get current video export progress state"""

def cancel_video_export() -> None:
    """Cancel an ongoing video export operation"""

class SequencerUIState:
    @property
    def show_camera_path(self) -> bool:
        """Whether camera path is displayed in viewport"""

    @show_camera_path.setter
    def show_camera_path(self, arg: bool, /) -> None: ...

    @property
    def snap_to_grid(self) -> bool:
        """Whether keyframe snapping is enabled"""

    @snap_to_grid.setter
    def snap_to_grid(self, arg: bool, /) -> None: ...

    @property
    def snap_interval(self) -> float:
        """Snap grid interval in frames"""

    @snap_interval.setter
    def snap_interval(self, arg: float, /) -> None: ...

    @property
    def playback_speed(self) -> float:
        """Playback speed multiplier"""

    @playback_speed.setter
    def playback_speed(self, arg: float, /) -> None: ...

    @property
    def follow_playback(self) -> bool:
        """Whether viewport follows playback position"""

    @follow_playback.setter
    def follow_playback(self, arg: bool, /) -> None: ...

    @property
    def show_pip_preview(self) -> bool:
        """Whether PiP preview window is shown"""

    @show_pip_preview.setter
    def show_pip_preview(self, arg: bool, /) -> None: ...

    @property
    def pip_preview_scale(self) -> float:
        """Picture-in-picture preview scale factor"""

    @pip_preview_scale.setter
    def pip_preview_scale(self, arg: float, /) -> None: ...

    @property
    def show_film_strip(self) -> bool:
        """Whether film strip thumbnails are shown above sequencer"""

    @show_film_strip.setter
    def show_film_strip(self, arg: bool, /) -> None: ...

    @property
    def sequence_fps(self) -> float:
        """Playback FPS for loaded PLY sequences"""

    @sequence_fps.setter
    def sequence_fps(self, arg: float, /) -> None: ...

    @property
    def camera_width(self) -> int:
        """Sequence camera aspect width (1-8192)"""

    @camera_width.setter
    def camera_width(self, arg: int, /) -> None: ...

    @property
    def camera_height(self) -> int:
        """Sequence camera aspect height (1-8192)"""

    @camera_height.setter
    def camera_height(self, arg: int, /) -> None: ...

    @property
    def framerate(self) -> int:
        """Video export FPS numerator"""

    @property
    def framerate_denominator(self) -> int:
        """Video export FPS denominator"""

    @property
    def export_fit(self) -> int:
        """Video fitting: 0 fit, 1 crop, 2 stretch"""

    @property
    def selected_keyframe(self) -> int: ...

def get_sequencer_state() -> SequencerUIState:
    """Get sequencer UI state for modification"""

def get_reveal_clip() -> object:
    """
    Read the live sequencer reveal clip, including shader_id for Custom, or None if absent
    """

def set_reveal_clip(value: dict) -> bool:
    """
    Set the live sequencer reveal clip; Custom (effect 12) requires shader_id; returns false for invalid input
    """

def remove_reveal_clip() -> bool:
    """Remove the live sequencer reveal clip"""

def has_keyframes() -> bool:
    """Check if sequencer has any keyframes"""

def get_camera_path() -> object:
    """
    Get the native camera path with clip duration, loop mode and playback speed
    """

def set_camera_path(value: dict) -> bool:
    """Restore a native camera path including loop mode and playback speed"""

def save_camera_path(path: str) -> bool:
    """Save camera path to JSON file"""

def load_camera_path(path: str) -> bool:
    """Load camera path from JSON file"""

def clear_keyframes() -> None:
    """Clear all keyframes"""

def set_playback_speed(speed: float) -> None:
    """Set sequencer playback speed"""

def get_video_reconstruction_selection() -> dict:
    """
    Return the saved video reconstruction selection used by both export entry points.
    """

def set_video_reconstruction_selection(backend_id: str, preset_id: str, fallback: str = 'abort') -> None:
    """
    Set the persisted video reconstruction selection. Validates metadata only, without loading a backend.
    """

def reset_video_reconstruction_selection() -> None:
    """
    Reset the saved video reconstruction selection to native/native with abort policy.
    """

def export_video(width: int, height: int, framerate: int, crf: int, path: str = '', include_provenance: bool = True, codec: str = 'h264', framerate_denominator: int = 1, camera_width: int = 0, camera_height: int = 0, framing: str = 'fit') -> None:
    """
    Export video with specified settings. Without a path a save dialog opens, which a script cannot answer; pass one to export directly. Uses the saved video reconstruction selection, as does the Sequencer button. codec selects 'h264' (default), 'hevc' or 'av1'; AV1 uses NVENC where available or the built-in libaom CPU fallback, without changing codec. include_provenance (default true) writes a full provenance stamp into the video comment; when false, a minimal build stamp is still embedded. FPS is framerate/framerate_denominator. Camera aspect defaults to the output size (0, 0); framing is 'fit', 'crop' (alias 'fill'), or 'stretch'.
    """

def export_image_sequence(width: int, height: int, framerate: int, path: str, format: str = 'png', filename_pattern: str = 'frame_%06d', first_frame_number: int = 0, overwrite: bool = False, transparent: bool = False, include_provenance: bool = True, metadata_sidecars: bool = False) -> None:
    """
    Export timeline frames through the shared image sinks. PNG/JPEG use the existing SDR video render; EXR/TIFF16/JXL/AVIF use the Gaussian linear float capture before PPISP/environment post-processing. Linear capture rejects mesh/environment compositing and non-native reconstruction. Uses the saved reconstruction selection and existing export progress/cancellation job. Embedded full provenance selection applies to EXR/TIFF16; other formats retain their existing writer metadata. metadata_sidecars writes image-filename+.xmp with render geometry, exact output time and the selected provenance stamp. Completed images survive interruption; automatic resume and a new GUI selector are not provided.
    """

def add_keyframe() -> None:
    """Add a keyframe at current camera position"""

def update_keyframe() -> None:
    """Update selected keyframe to current camera position"""

def play_pause() -> None:
    """Toggle sequencer playback"""

def go_to_keyframe(index: int) -> None:
    """Navigate viewport to keyframe camera pose"""

def select_keyframe(index: int) -> None:
    """Select keyframe in timeline"""

def delete_keyframe(index: int) -> None:
    """
    Delete a real keyframe by index, including the first; synthetic loop points cannot be deleted
    """

def set_keyframe_easing(index: int, easing: int) -> None:
    """
    Set easing type for keyframe (0=Linear, 1=EaseIn, 2=EaseOut, 3=EaseInOut)
    """

def draw_tools_section() -> None:
    """Draw tools section (C++ implementation)"""

def draw_console_button() -> None:
    """Draw system console button (C++ implementation)"""

def toggle_system_console() -> None:
    """Toggle system console visibility"""

def toggle_vram_hud() -> None:
    """Toggle the VRAM diagnostics HUD overlay"""

def is_perf_hud_visible() -> bool:
    """True when the performance HUD is currently shown"""

def is_windows_platform() -> bool:
    """Returns true on Windows"""

def register_file_associations() -> bool:
    """
    Register LichtFeld Studio as a supported handler for .ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz, .licht files (Windows only)
    """

def open_file_association_settings() -> bool:
    """
    Open the Windows Default Apps UI for LichtFeld Studio file associations (Windows only)
    """

def unregister_file_associations() -> bool:
    """
    Remove LichtFeld Studio file associations for .ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz, .licht (Windows only)
    """

def are_file_associations_registered() -> bool:
    """
    Check if LichtFeld Studio is the default handler for .ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz, .licht (Windows only)
    """

def get_pivot_mode() -> int:
    """Get pivot mode (0=Origin, 1=Bounds)"""

def set_pivot_mode(mode: int) -> None:
    """Set pivot mode (0=Origin, 1=Bounds)"""

def get_transform_space() -> int:
    """Get transform space (0=Local, 1=World)"""

def set_transform_space(space: int) -> None:
    """Set transform space (0=Local, 1=World)"""

def get_multi_transform_mode() -> int:
    """Get multi-transform mode (0=Group, 1=Individual)"""

def set_multi_transform_mode(mode: int) -> None:
    """Set multi-transform mode (0=Group, 1=Individual)"""

MULTI_TRANSFORM_MODE_SELECTION: int = 0

MULTI_TRANSFORM_MODE_INDIVIDUAL: int = 1

def request_thumbnail(video_id: str) -> None:
    """Request download of a YouTube thumbnail for the given video ID"""

def process_thumbnails() -> None:
    """Process pending thumbnail downloads (call every frame)"""

def is_thumbnail_ready(video_id: str) -> bool:
    """Check if a thumbnail is ready to be displayed"""

def get_thumbnail_texture(video_id: str) -> int:
    """Get the UI texture ID for a downloaded thumbnail (0 if not ready)"""

def load_icon(name: str) -> int:
    """Load icon by name (e.g., 'selection.png'), returns texture ID"""

def load_scene_icon(name: str) -> int:
    """Load scene icon by name (e.g., 'visible', 'splat'), returns texture ID"""

def load_plugin_icon(icon_name: str, plugin_path: str, plugin_name: str) -> int:
    """Load icon from plugin folder with fallback to assets"""

def free_plugin_icons(plugin_name: str) -> None:
    """Free all icons associated with a plugin"""

def free_plugin_textures(plugin_name: str) -> None:
    """Free all dynamic textures associated with a plugin"""

class DynamicTexture:
    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, tensor: lichtfeld.Tensor, plugin_name: str = '') -> None: ...

    def update(self, tensor: lichtfeld.Tensor) -> None: ...

    def destroy(self) -> None: ...

    def rml_src(self, width: int = 0, height: int = 0) -> str:
        """
        RmlUI image source owned by this texture; release it before destroying the texture
        """

    @property
    def id(self) -> int: ...

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def valid(self) -> bool: ...

    @property
    def rml_source(self) -> str: ...

    @property
    def uv1(self) -> tuple[float, float]: ...

def get_selected_camera_uid() -> int:
    """
    Get the UID of the currently selected camera, or -1 if no camera is selected
    """

def get_invert_masks() -> bool:
    """Get whether masks are inverted"""

def set_theme(name: str) -> None:
    """Set theme by stable theme id"""

def get_theme() -> str:
    """Get current stable theme id"""

def set_theme_family(family_id: str, mode: str) -> bool:
    """Select a theme family using dark, light, or automatic system mode"""

def get_theme_family() -> str:
    """Get the selected theme family id"""

def get_theme_mode() -> str:
    """Get the selected family mode: dark, light, or auto"""

def supports_system_theme() -> bool:
    """
    Return whether automatic OS light/dark detection is available in this session
    """

def themes() -> list:
    """Get available theme presets with stable ids and UI metadata"""

def get_native_floating_windows() -> bool:
    """
    Whether floating panels use native windows on the next application start.
    """

def set_native_floating_windows(enabled: bool) -> None:
    """Save the experimental window mode. Requires an application restart."""

def set_ui_scale(scale: float) -> None:
    """Set UI scale (0.0 = auto from OS, or 1.0-4.0)"""

def get_ui_scale() -> float:
    """Get current UI scale factor"""

def get_ui_scale_preference() -> float:
    """Get saved UI scale preference (0.0 = auto)"""

def set_zoom_speed_preference(speed: float, persist: bool = True) -> None:
    """Set the default camera zoom speed (1-100)"""

def get_zoom_speed_preference() -> float:
    """Get the default camera zoom speed"""

def set_zoom_to_cursor_preference(enabled: bool) -> None:
    """Enable or disable cursor-centered 3D viewport zoom"""

def get_zoom_to_cursor_preference() -> bool:
    """Get whether cursor-centered 3D viewport zoom is enabled"""

def set_navigation_speed_preference(speed: float, persist: bool = True) -> None:
    """Set the default WASD navigation speed (1-100)"""

def get_camera_browse_repeat() -> bool:
    """Get whether held camera shortcuts repeat through dataset images"""

def set_camera_browse_repeat(enabled: bool) -> None:
    """Enable held camera shortcuts through dataset images"""

def get_camera_selection_operation() -> str:
    """Get the Scene Graph camera-selection dialog operation"""

def get_camera_selection_group_id() -> int:
    """Get the Scene Graph camera-selection dialog target group id"""

def get_camera_browse_repeat_rate() -> float:
    """Get camera image repeat rate in images per second"""

def set_camera_browse_repeat_rate(rate: float, persist: bool = True) -> None:
    """Set camera image repeat rate (1-20 images per second)"""

def get_navigation_speed_preference() -> float:
    """Get the default WASD navigation speed"""

def get_gamepad_test_state() -> dict:
    """
    Read connected controllers and the selected diagnostic sample; never consumes input or moves the camera.
    """

def take_gamepad_test_state() -> dict:
    """
    Read and consume diagnostic presses, independently of navigation commands.
    """

def set_gamepad_test_active(active: bool) -> None:
    """
    Acquire controller discovery while the gamepad preferences page is visible; release it on exit.
    """

def set_gamepad_test_device(device_id: int) -> bool:
    """Select a connected controller for input testing, or zero for none."""

def get_gamepad_navigation_state() -> dict:
    """
    Read saved gamepad preferences, current connection and navigation routing status.
    """

def set_gamepad_navigation(enabled: bool, device_id: int, dead_zone: float = 0.15000000596046448, look_speed: float = 1.5, move_speed: float = 1.0) -> bool:
    """
    Persist navigation enablement, tuning and assignments; connection IDs and viewport arming remain session-local.
    """

def get_gamepad_profiles_json() -> str:
    """
    Get the named controller layouts and optional model associations; independent of keymaps.
    """

def set_gamepad_profiles_json(serialized: str, expected: str = '') -> bool:
    """
    Validate and atomically apply named profiles, preserving global enablement and connected-device selection.
    """

def reset_gamepad_profiles() -> bool:
    """
    Reset all controller profiles and model associations and disable navigation. Does not affect keyboard profiles.
    """

def get_gamepad_profile_json() -> str: ...

def get_gamepad_default_profile_json() -> str: ...

def set_gamepad_bindings_json(serialized: str, expected_revision: int) -> bool:
    """Atomically edit bindings without replacing enablement or tuning."""

def set_gamepad_profile_json(serialized: str) -> bool: ...

def get_gamepad_binding_catalog_json() -> str: ...

def get_rendering_defaults_json() -> str:
    """
    Get user defaults for new projects; project VIEW values are independent overrides.
    """

def set_rendering_defaults_json(serialized: str) -> None:
    """
    Validate and persist rendering defaults without changing the current project.
    """

def capture_rendering_defaults() -> None:
    """
    Save current project overlay style and LOD cache limits as defaults for new projects.
    """

def apply_rendering_defaults() -> None:
    """
    Explicitly apply user defaults to the current project; other rendering fields are preserved.
    """

def get_trackpad_preferences() -> dict:
    """Get trackpad navigation preferences"""

def set_trackpad_preferences(device: str, swipe_pans: bool, swipe_speed: float, zoom_speed: float, persist: bool = True) -> None:
    """
    Apply trackpad navigation preferences with optional persistence (device 'mouse', 'trackpad' or 'automatic'; speeds 1-100, 50 is the default)
    """

def get_marketplace_preferences() -> dict:
    """Get Marketplace preferences from the canonical user preferences store"""

def set_marketplace_view(view: str) -> None:
    """Set the Marketplace layout (card or list)"""

def set_marketplace_git_checkout(enabled: bool) -> None:
    """Set whether Marketplace installs use Git checkouts"""

def reset_marketplace_preferences() -> None:
    """Reset Marketplace layout and installation preferences"""

def get_project_manager_preferences() -> dict:
    """
    Get Project Manager preferences from the canonical user preferences store
    """

def set_project_manager_default_view(view: str) -> None:
    """Set the default Project Manager view"""

def set_project_manager_open_at_startup(enabled: bool) -> None:
    """Set whether Project Manager opens at application startup"""

def set_project_manager_remember_state(enabled: bool) -> None:
    """Set whether Project Manager layout state is remembered"""

def get_project_manager_state() -> str:
    """Get remembered Project Manager layout state as JSON"""

def set_project_manager_state(state: str) -> None:
    """Set remembered Project Manager layout state from JSON"""

def reset_project_manager_preferences() -> None:
    """Reset Project Manager preferences and remembered layout state"""

def get_scene_reconstruction_options() -> list:
    """Get registered scene reconstruction backends and their presets"""

def get_scene_reconstruction_preset_preference(backend_id: str) -> str:
    """Get the saved preset for a scene reconstruction backend"""

def set_scene_reconstruction(backend_id: str, preset_id: str) -> bool:
    """Atomically select a scene reconstruction backend and preset"""

def reset_scene_reconstruction_preferences() -> None:
    """Clear all saved scene reconstruction backend and preset preferences"""

def get_graphics_backend() -> str:
    """Get the graphics backend compiled into this application"""

def get_vulkan_hardware() -> list:
    """
    Enumerate Vulkan GPU names and identities without initializing tensor contexts
    """

def get_cuda_hardware() -> list:
    """Discover CUDA adapters without selecting a tensor backend"""

def get_gpu_runtime_status() -> dict:
    """
    Get running GPU identities and whether saved GPU changes require a restart
    """

def get_tensor_backend_preferences() -> dict:
    """Get saved tensor backend preferences; changes apply after restart"""

def set_tensor_backend_preferences(backend: str = 'auto', vulkan_device: str = '', vulkan_validation: int = 0, force_fp32_half: bool = False, force_no_atomic_float: bool = False, rendering_vulkan_device: str = '', cuda_device: str = '') -> None:
    """
    Save tensor and rendering GPU preferences for the next application start
    """

def get_mcp_preferences() -> dict:
    """Get effective MCP HTTP server preferences"""

def get_mcp_access_token() -> str:
    """Get the local MCP network access token"""

def set_mcp_preferences(enabled: bool, expose_network: bool, port: int, request_logging: bool = False) -> bool:
    """Persist and immediately apply MCP HTTP server preferences"""

def is_temporal_splat_export_blocked(format: int, names: Sequence[str], output_fps: float | None = None, opacity_tolerance: float | None = None) -> bool:
    """Check the native export policy for the selected splat nodes"""

def temporal_splat_export_error(format: int, names: Sequence[str], output_fps: float | None = None, opacity_tolerance: float | None = None) -> str:
    """
    Return the native export rejection reason, or an empty string when allowed.
    """

def get_vr_state() -> dict:
    """
    Get whether VR can be entered, whether it is active, and the runtime status
    """

def get_vr_preferences() -> dict:
    """Get the VR preferences"""

def set_vr_preferences(enabled: bool, resolution_scale: float, scene_units_per_meter: float, move_speed: float, show_hands: bool = True, persist: bool = True) -> None:
    """Set the VR preferences; VR support takes effect after restart"""

def get_vr_runtimes() -> dict:
    """
    Get the OpenXR runtimes installed on this computer, the name of the system's active one, and the manifest of the one chosen for VR (empty: the active one)
    """

def set_vr_runtime(manifest: str) -> None:
    """
    Choose the OpenXR runtime VR uses by its manifest path; empty follows the system's active runtime. Takes effect after restart
    """

def get_mcp_port_override() -> int | None:
    """Get the MCP port set on the command line for this session, or None"""

def get_project_location() -> str:
    """Get the effective project location."""

def get_project_location_preference() -> str:
    """Get the raw project location preference."""

def get_default_project_location() -> str:
    """Get the default project location."""

def set_project_location(path: str) -> str:
    """
    Set the project location. Returns an empty string on success, or a user-facing error.
    """

def clear_project_location() -> None:
    """Clear the project location preference so the default is used."""

def get_embed_dataset_by_default() -> bool:
    """Get whether new projects copy datasets into the project by default."""

def mark_project_session_chapter_committed(chapter: str) -> None:
    """Mark a committed project session setting change for autosave."""

def set_embed_dataset_by_default(enabled: bool) -> bool:
    """Set whether new projects copy datasets into the project by default."""

def get_mcp_status() -> dict:
    """Get current MCP HTTP server runtime status"""

def get_mcp_log_directory() -> str:
    """Return the MCP per-session log directory"""

def open_preferences(section: str = '') -> None:
    """Open Preferences at the requested section"""

def take_preferences_section_request() -> str:
    """Consume a requested Preferences section name"""

def set_clipboard_text(text: str) -> None:
    """Copy text to the system clipboard"""

def has_clipboard_image() -> bool:
    """Return True if the system clipboard holds an image"""

def get_clipboard_image_texture() -> tuple:
    """
    Read an image from the clipboard as a UI texture, returns (texture_id, width, height)
    """

def save_clipboard_image(path: str) -> bool:
    """Decode the clipboard image and write it to path; returns success"""

def set_mouse_cursor_hand() -> None:
    """Set mouse cursor to hand pointer for this frame"""

def set_language(lang_code: str) -> None:
    """Set language by code (e.g., 'en', 'de')"""

def resource_directory() -> str:
    """Directory containing the bundled UI resources"""

def get_current_language() -> str:
    """Get current language code"""

def get_languages() -> list[tuple[str, str]]:
    """Get available languages as list of (code, name) tuples"""

def show_python_console() -> None:
    """Show Python console"""

def get_time() -> float:
    """Get time in seconds since application start"""

def set_cancel_operator_callback(callback: Callable) -> None:
    """Set callback for operator cancellation (called on ESC)"""

def get_selection_submode() -> int:
    """
    Get current selection sub-mode (0=Centers, 1=Rectangle, 2=Polygon, 3=Lasso, 4=Rings, 5=Color, 6=Box, 7=Sphere)
    """

def request_keyboard_capture(owner_id: str) -> None:
    """Request exclusive keyboard capture for a named owner"""

def release_keyboard_capture(owner_id: str) -> None:
    """Release keyboard capture for a named owner"""

def has_keyboard_capture_request() -> bool:
    """Check if any keyboard capture is currently active"""

class ModalEventType(enum.Enum):
    MouseButton = 0

    MouseMove = 1

    Scroll = 2

    Key = 3

class ModalEvent:
    @property
    def type(self) -> ModalEventType:
        """Event type (MouseButton, MouseMove, Scroll, Key)"""

    @property
    def x(self) -> float:
        """Mouse X position"""

    @property
    def y(self) -> float:
        """Mouse Y position"""

    @property
    def delta_x(self) -> float:
        """Mouse delta X"""

    @property
    def delta_y(self) -> float:
        """Mouse delta Y"""

    @property
    def button(self) -> int:
        """Mouse button index"""

    @property
    def action(self) -> int:
        """Action code (press, release, repeat)"""

    @property
    def key(self) -> int:
        """Key code for keyboard events"""

    @property
    def mods(self) -> int:
        """Modifier key bitmask (shift, ctrl, alt)"""

    @property
    def scroll_x(self) -> float:
        """Horizontal scroll offset"""

    @property
    def scroll_y(self) -> float:
        """Vertical scroll offset"""

    @property
    def over_gui(self) -> bool:
        """Whether mouse is over a GUI element"""

def set_modal_event_callback(callback: Callable) -> None:
    """Set callback for modal events (input dispatch to active operator)"""

def is_point_cloud_forced() -> bool:
    """Check if point cloud mode is forced (pre-training mode)"""

def get_fps() -> float:
    """
    Get viewport renders in the trailing second (cached and deferred results excluded)
    """

def get_ui_fps() -> float:
    """
    Get successful GUI presents in the trailing second (idle-clear frame excluded)
    """

def get_content_type() -> str:
    """Get content type (empty, splat_files, dataset)"""

def get_git_commit() -> str:
    """Get git commit hash"""

def get_split_view_info() -> dict:
    """Get split view info"""

def get_current_camera_id() -> int:
    """Get current camera ID for GT comparison"""

def get_active_view_id() -> int: ...

def get_split_view_mode() -> str:
    """Get split view mode (none, gt_comparison, ply_comparison)"""

def get_speed_overlay() -> tuple[float, float, float, float]:
    """
    Get speed overlay state (wasd_speed, wasd_alpha, zoom_speed, zoom_alpha)
    """

def register_property_group(group_id: str, group_name: str, property_group_class: object) -> None:
    """Register a Python PropertyGroup class with the property registry"""

def unregister_property_group(group_id: str) -> None:
    """Unregister a Python PropertyGroup from the property registry"""

def property_group_info(group_id: str) -> dict:
    """Get registered property metadata for a property group"""
