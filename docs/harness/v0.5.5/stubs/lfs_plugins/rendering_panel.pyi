from typing import Any
import math
import os
import lichtfeld as lf
from . import rml_widgets as w
from .default_reset import LabelDefaultReset, values_match
from .rendering_defaults import confirm_apply_defaults
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .collision_panel import CollisionPanel
from .selection_groups import GROUPS_LIST_ID, SelectionGroupsSection
from .types import Panel
from .selected_splat import active_splat_node
from .ui import RuntimeState, PanelStateBinding

def tr(key):
    ...

def _tr_fallback(key: str, fallback: str) -> str:
    ...

def _vulkan_capabilities():
    ...

def _mesh_wireframe_supported():
    ...

def _mesh_wide_lines_supported():
    ...
SENSOR_HALF_HEIGHT_MM = 12.0
LOD_BUDGET_MIN = 1
LOD_BUDGET_FALLBACK_MAX = 5000000
LOD_BUDGET_HARD_MAX = 500000000
BOOL_PROPS = ['depth_of_field', 'show_focus_point', 'haze_enabled', 'chromatic_aberration_enabled', 'chromatic_reverse', 'selection_outline_holes', 'show_coord_axes', 'show_pivot', 'show_grid', 'show_camera_frustums', 'hide_disabled_camera_frustums', 'point_cloud_mode', 'selection_outline', 'desaturate_unselected', 'desaturate_cropping', 'hide_outside_depth_box', 'equirectangular', 'mip_filter', 'mesh_wireframe', 'mesh_backface_culling', 'mesh_shadow_enabled', 'apply_appearance_correction', 'ppisp_vignette_enabled', 'lod_enabled', 'lod_debug_mode']
SLIDER_PROPS = ['aperture_fstop', 'focus_distance', 'lens_scene_units_per_meter', 'stochastic_max_frames', 'chromatic_shift', 'chromatic_edge_bias', 'haze_strength', 'haze_visibility', 'haze_start', 'haze_variation', 'haze_scale', 'haze_turbulence', 'haze_speed', 'haze_direction', 'selection_outline_opacity', 'selection_outline_width', 'selection_outline_threshold', 'axes_size', 'grid_opacity', 'collision_preview_opacity', 'camera_frustum_scale', 'voxel_size', 'focal_length_mm', 'render_scale', 'color_exposure', 'environment_exposure', 'environment_rotation_degrees', 'mesh_wireframe_width', 'mesh_light_intensity', 'mesh_ambient', 'ppisp_exposure', 'ppisp_vignette_strength', 'ppisp_gamma_multiplier', 'ppisp_gamma_red', 'ppisp_gamma_green', 'ppisp_gamma_blue', 'ppisp_crf_toe', 'ppisp_crf_shoulder', 'lod_render_scale', 'lod_cone_foveation', 'lod_cone_inner_degrees', 'lod_cone_outer_degrees', 'lod_page_pool_splats', 'lod_pool_vram_fraction', 'lod_fade_frames']
SCRUB_FIELD_DEFS: Any
SELECT_PROPS = ['haze_mode', 'grid_plane', 'sh_degree', 'raster_backend', 'camera_metrics_mode', 'mesh_shadow_resolution', 'color_tonemapping', 'transparency_mode']
RASTER_BACKENDS = {'3dgs', '3dgut'}
ENVIRONMENT_PRESET_PATHS = ('environments/kloofendal_48d_partly_cloudy_puresky_1k.hdr', 'environments/alps_field_1k.hdr')
CUSTOM_ENVIRONMENT_PRESET_VALUE = '__custom__'
DEFAULT_ENVIRONMENT_PRESET_INDEX = 0
CHROM_FLOAT_PROPS = ['ppisp_color_red_x', 'ppisp_color_red_y', 'ppisp_color_green_x', 'ppisp_color_green_y', 'ppisp_color_blue_x', 'ppisp_color_blue_y', 'ppisp_wb_temperature', 'ppisp_wb_tint']
BACKGROUND_COLOR_PROP = 'background_color'
ENVIRONMENT_COLORS: Any
COLOR_PROPS: Any
SECTION_NAMES = ('depth_of_field', 'viewport', 'quality', 'quality_advanced', 'environment', 'camera', 'chromatic_aberration', 'lod', 'lod_advanced', 'selection', 'mesh', 'collision', 'post_process', 'ppisp_crf')
LOCALE_KEY = {'depth_of_field': 'main_panel.depth_of_field', 'show_focus_point': 'main_panel.show_focus_point', 'aperture_fstop': 'main_panel.aperture_fstop', 'focus_distance': 'main_panel.focus_distance', 'lens_scene_units_per_meter': 'main_panel.lens_scene_units_per_meter', 'selection_outline_opacity': 'main_panel.selection_outline_opacity', 'selection_outline_width': 'main_panel.selection_outline_width', 'selection_outline_threshold': 'main_panel.selection_outline_threshold', 'selection_outline_holes': 'main_panel.selection_outline_holes', 'selection_outline_color': 'main_panel.selection_outline_color', 'show_coord_axes': 'main_panel.show_coord_axes', 'show_pivot': 'main_panel.show_pivot', 'show_grid': 'main_panel.show_grid', 'show_camera_frustums': 'main_panel.camera_frustums', 'hide_disabled_camera_frustums': 'main_panel.hide_disabled_camera_frustums', 'point_cloud_mode': 'main_panel.point_cloud_mode', 'selection_outline': 'main_panel.selection_outline', 'desaturate_unselected': 'main_panel.desaturate_unselected', 'desaturate_cropping': 'main_panel.desaturate_cropping', 'hide_outside_depth_box': 'main_panel.hide_outside_depth_box', 'equirectangular': 'main_panel.equirectangular', 'raster_backend': 'main_panel.raster_backend', 'transparency_mode': 'main_panel.transparency_mode', 'stochastic_max_frames': 'main_panel.stochastic_max_frames', 'haze_enabled': 'main_panel.haze_enabled', 'haze_mode': 'main_panel.haze_mode', 'haze_strength': 'main_panel.haze_strength', 'haze_visibility': 'main_panel.haze_visibility', 'haze_start': 'main_panel.haze_start', 'haze_variation': 'main_panel.haze_variation', 'haze_scale': 'main_panel.haze_scale', 'haze_turbulence': 'main_panel.haze_turbulence', 'haze_direction': 'main_panel.haze_direction', 'haze_speed': 'main_panel.haze_speed', 'haze_color': 'main_panel.haze_color', 'chromatic_aberration_enabled': 'main_panel.chromatic_aberration', 'chromatic_shift': 'main_panel.chromatic_shift', 'chromatic_edge_bias': 'main_panel.chromatic_edge_bias', 'chromatic_reverse': 'main_panel.chromatic_reverse', 'mip_filter': 'main_panel.mip_filter', 'axes_size': 'main_panel.axes_size', 'grid_opacity': 'main_panel.grid_opacity', 'focal_length_mm': 'main_panel.focal_length', 'render_scale': 'main_panel.render_scale', 'environment_mode': 'main_panel.environment', 'environment_map_path': 'main_panel.environment_map_path', 'color_exposure': 'main_panel.color_exposure', 'color_tonemapping': 'main_panel.color_tonemapping', 'environment_exposure': 'main_panel.environment_exposure', 'environment_rotation_degrees': 'main_panel.environment_rotation', 'camera_metrics_mode': 'main_panel.camera_metrics', 'sh_degree': 'main_panel.sh_degree', 'grid_plane': 'main_panel.plane', 'background_color': 'main_panel.color', 'selection_color_preview': 'main_panel.preview', 'selection_color_center_marker': 'main_panel.center_marker', 'mesh_wireframe': 'main_panel.mesh_wireframe', 'mesh_wireframe_color': 'main_panel.mesh_wireframe_color', 'mesh_wireframe_width': 'main_panel.mesh_wireframe_width', 'mesh_light_intensity': 'main_panel.mesh_light_intensity', 'mesh_ambient': 'main_panel.mesh_ambient', 'mesh_backface_culling': 'main_panel.mesh_backface_culling', 'mesh_shadow_enabled': 'main_panel.mesh_shadow_enabled', 'mesh_shadow_resolution': 'main_panel.mesh_shadow_resolution', 'camera_frustum_scale': 'main_panel.camera_frustum_scale', 'voxel_size': 'main_panel.point_size', 'apply_appearance_correction': 'main_panel.appearance_correction', 'ppisp_mode': 'main_panel.ppisp_mode', 'ppisp_exposure': 'main_panel.ppisp_exposure', 'ppisp_vignette_enabled': 'main_panel.ppisp_vignette', 'ppisp_vignette_strength': 'main_panel.ppisp_vignette', 'ppisp_gamma_multiplier': 'main_panel.ppisp_gamma', 'ppisp_gamma_red': 'main_panel.ppisp_gamma_red', 'ppisp_gamma_green': 'main_panel.ppisp_gamma_green', 'ppisp_gamma_blue': 'main_panel.ppisp_gamma_blue', 'ppisp_crf_toe': 'main_panel.ppisp_crf_toe', 'ppisp_crf_shoulder': 'main_panel.ppisp_crf_shoulder', 'lod_enabled': 'rendering_panel.lod_enabled', 'lod_debug_mode': 'rendering_panel.lod_debug_mode', 'lod_max_splats': 'rendering_panel.lod_max_splats', 'lod_page_pool_splats': 'rendering_panel.lod_page_pool_splats', 'lod_pool_vram_fraction': 'rendering_panel.lod_pool_vram_fraction', 'lod_fade_frames': 'rendering_panel.lod_fade_frames', 'lod_render_scale': 'rendering_panel.lod_render_scale', 'lod_cone_foveation': 'rendering_panel.lod_cone_foveation', 'lod_cone_inner_degrees': 'rendering_panel.lod_cone_inner_degrees', 'lod_cone_outer_degrees': 'rendering_panel.lod_cone_outer_degrees'}

def _prop_label(prop_id):
    ...

def _entry_label(text: str) -> str:
    ...

def _normalize_raster_backend(value):
    ...
COLOR_CHANNELS = (('r', 0), ('g', 1), ('b', 2))

def _color_channel_field(prop_id, suffix):
    ...
RENDERING_INITIALLY_COLLAPSED = {'viewport', 'environment', 'quality_advanced', 'lod_advanced', 'lod', 'selection', 'mesh', 'post_process', 'ppisp_crf'}

def color_picker_popup_top(mouse_y, panel_height, popup_height, gap=2):
    ...

class RenderingPanel(Panel):
    id = 'lfs.rendering'
    label = 'window.rendering'
    space = ...
    order = 10
    template = 'rmlui/rendering.rml'
    height_mode = ...
    update_policy = 'dirty'

    def __init__(self):
        ...

    def capture_chrome(self):
        ...

    def apply_chrome(self, payload):
        ...

    def on_mount(self, doc):
        ...

    def _subscribe_reactive_state(self):
        ...

    def _unsubscribe_reactive_state(self):
        ...

    def _request_reactive_update(self):
        ...

    def on_bind_model(self, ctx):
        ...

    def _navigation_up_index(self):
        ...

    def _set_navigation_up_index(self, value):
        ...

    def _align_navigation_grid(self, *_):
        ...

    def _commit_render_setting(self, prop, value):
        ...

    @staticmethod
    def _mark_view_setting_commit():
        ...

    def _set_render_property(self, prop, value):
        ...

    def _set_render_slider(self, prop, value):
        ...

    def on_update(self, doc):
        ...

    def _environment_state_snapshot(self):
        ...

    def _dirty_environment_bindings(self):
        ...

    def _sync_environment_state(self):
        ...

    def _projection_state_snapshot(self):
        ...

    def _dirty_projection_bindings(self):
        ...

    def _show_fov_controls(self):
        ...

    def _sync_projection_state(self):
        ...

    def _set_environment_mode(self, value):
        ...

    def _set_raster_backend(self, value):
        ...

    def _set_equirectangular(self, value):
        ...

    def _environment_map_is_custom(self):
        ...

    def _environment_map_display_name(self):
        ...

    def _environment_map_has_custom_option(self):
        ...

    def _environment_map_last_custom_display_name(self):
        ...

    def _remember_custom_environment_map(self, path):
        ...

    def _environment_map_dialog_start_dir(self):
        ...

    def _open_environment_map_dialog(self, start_dir):
        ...

    def _browse_environment_map(self):
        ...

    def _get_environment_map_preset(self):
        ...

    def _set_environment_map_preset(self, value):
        ...

    def _on_browse_environment_map(self, handle, event, args):
        ...

    def on_scene_changed(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def _reset_default(self, prop):
        ...

    def _apply_reset(self, prop, value):
        ...

    def _get_scrub_value(self, prop):
        ...

    def _set_scrub_value(self, prop, value):
        ...

    def _set_lod_budget(self, value):
        ...

    def _color_text_value(self, field, canonical):
        ...

    def _set_color_text_buf(self, field, value):
        ...

    def _color_prop_from_hex_field(self, field):
        ...

    def _canonical_color_text_value(self, field):
        ...

    def _sync_color_text_bufs(self, prop_id):
        ...

    def _commit_color_text_field(self, field):
        ...

    def _set_color_hex(self, prop_id, hex_val):
        ...

    def _set_color_channel(self, prop_id, channel_index, val_str):
        ...

    def _capture_color_snapshot(self, prop_id):
        ...

    def _restore_color_snapshot(self, prop_id, snapshot):
        ...

    def _compute_fov(self):
        ...

    def _get_section_elements(self, name):
        ...

    def _sync_section_states(self):
        ...

    def _on_toggle_section(self, handle, event, args):
        ...

    def _selection_section_expanded(self):
        ...

    def reveal_selection_groups(self):
        ...

    def _picker_color(self):
        ...

    def _open_picker(self, event):
        ...

    def _on_color_click(self, handle, event, args):
        ...

    def _show_group_color_picker(self, gid, event):
        ...

    def _on_picker_change(self, handle, event, args):
        ...

    def _on_body_mouseup(self, _event):
        ...

    def _on_color_text_change(self, event):
        ...

    def _on_color_text_blur(self, event):
        ...

    def _on_popup_click(self, event):
        ...

    def _on_body_click(self, event):
        ...

    def _hide_picker(self):
        ...

    def _set_ppisp_mode(self, v):
        ...

    def _dirty_model(self, *fields):
        ...

    def _dirty_color_bindings(self, prop_id, handle=None):
        ...

    def _split_color_channel_field(self, field):
        ...

    def _current_lod_budget(self) -> int:
        ...

    def _lod_budget_slider_max(self) -> int:
        ...

    @staticmethod
    def _lod_budget_step(max_budget: int) -> float:
        ...

    def _sync_lod_budget_scrub_spec(self, max_budget: int) -> bool:
        ...

    def _active_splat_node(self):
        ...

    def _sync_lod_budget(self) -> bool:
        ...

    def _on_chrom_change(self, handle, event, args):
        ...

    def _confirm_apply_defaults(self, *_):
        ...
