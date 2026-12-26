from typing import Any
import json
import math
import lichtfeld as lf
from . import rml_widgets as w
from .default_reset import LabelDefaultReset
DEFAULTS = {'show_coord_axes': False, 'show_pivot': False, 'show_grid': True, 'show_camera_frustums': False, 'hide_disabled_camera_frustums': False, 'desaturate_unselected': False, 'selection_outline': False, 'selection_outline_color': [0.0, 0.604, 0.733], 'selection_outline_opacity': 1.0, 'selection_outline_width': 2.0, 'selection_outline_threshold': 0.5, 'selection_outline_holes': True, 'desaturate_cropping': False, 'hide_outside_depth_box': False, 'axes_size': 2.0, 'grid_opacity': 0.5, 'camera_frustum_scale': 0.25, 'selection_color_preview': [0.0, 0.871, 0.298], 'selection_color_center_marker': [0.0, 0.604, 0.733], 'lod_page_pool_splats': 0, 'lod_pool_vram_fraction': 0.15}
COLOR_PROPS: Any
PICKER_CHANNELS = ('default_picker_r', 'default_picker_g', 'default_picker_b')

def swatch_binding(prop):
    ...
RANGES = {'selection_outline_opacity': (0, 1), 'selection_outline_width': (1, 12), 'selection_outline_threshold': (0.05, 0.95), 'axes_size': (0.5, 10), 'grid_opacity': (0, 1), 'camera_frustum_scale': (0.01, 10), 'lod_page_pool_splats': (0, 100000000), 'lod_pool_vram_fraction': (0.05, 0.9)}

def read_defaults():
    ...

def confirm_apply_defaults(on_applied=None):
    ...

def vignette_value(prop):
    ...

def set_vignette_value(prop, value, *, persist=True):
    ...

class RenderingDefaultsSection:

    def __init__(self):
        ...

    @property
    def _error(self):
        ...

    def bind(self, model):
        ...

    def mount(self, doc):
        ...

    @staticmethod
    def _text_props():
        ...

    def _color(self, prop):
        ...

    def _swatch_css(self, prop):
        ...

    def _toggle_color_picker(self, _handle, _event, args):
        ...

    def _dirty_picker(self):
        ...

    def _preview_picked_color(self, _handle, event, _args):
        ...

    def _dirty_value(self, prop):
        ...

    def _discard(self, prop):
        ...

    def _commit(self, prop):
        ...

    def _commit_text(self, prop):
        ...

    def _apply_reset(self, prop, value):
        ...

    def unmount(self):
        ...

    def _set(self, prop, value):
        ...

    def sync(self):
        ...

    def _confirm_apply(self, *_):
        ...

    def reset(self):
        ...
