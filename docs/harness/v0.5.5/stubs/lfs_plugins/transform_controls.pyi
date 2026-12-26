from dataclasses import dataclass
import math
import time
from typing import List
import lichtfeld as lf
from . import rml_widgets as w
from .ui import RuntimeState
from .ui import native_value as _native_store_value
TRANSLATE_STEP = 0.01
TRANSLATE_STEP_FAST = 0.1
ROTATE_STEP = 1.0
ROTATE_STEP_FAST = 15.0
SCALE_STEP = 0.01
SCALE_STEP_FAST = 0.1
MIN_SCALE = 0.001
QUAT_EQUIV_EPSILON = 0.0001
STEP_REPEAT_DELAY = 0.4
STEP_REPEAT_INTERVAL = 0.05
VALUE_DRAG_THRESHOLD_PX = 3.0
VALUE_DRAG_PIXELS_PER_STEP = 2.0

@dataclass
class _ValueDrag:
    prop: str
    input_id: str
    last_x: float
    value: float = ...
    active: bool = ...
    pointer_locked: bool = ...

def _accelerated() -> bool:
    ...

def _event_mouse_x(event) -> float:
    ...

def _ui_label(key: str, fallback: str) -> str:
    ...

def _quat_dot(a: List[float], b: List[float]) -> float:
    ...

def _same_rotation(a: List[float], b: List[float]) -> bool:
    ...

def _rotation_matrix_xyz(euler_deg: List[float]):
    ...

def _rotate_basis_to_euler(transform, current_euler_deg, target_euler_deg):
    ...

def _scale_basis_columns(transform, factors):
    ...

def _flip_yz_rows(transform):
    ...

def _is_identity_transform(transform) -> bool:
    ...

class TransformPanelState:

    def __init__(self):
        ...

    def reset_single_edit(self):
        ...

    def reset_multi_edit(self):
        ...

class TransformControlsController:

    def __init__(self):
        ...

    def bind_model(self, model):
        ...

    def mount(self, doc):
        ...

    def update(self, doc):
        ...

    def scene_changed(self):
        ...

    def unmount(self):
        ...

    def _can_edit_selection(self):
        ...

    def _current_transform_space(self) -> int:
        ...

    def _current_pivot_mode(self) -> int:
        ...

    def _single_uses_world_space(self) -> bool:
        ...

    def _single_display_transform(self, node_name: str):
        ...

    def _set_single_display_transform(self, node_name: str, transform):
        ...

    def _update_single_node(self):
        ...

    def _update_multi_selection(self):
        ...

    def _display_state_key(self):
        ...

    def _dirty_if_display_state_changed(self, dirty=False):
        ...

    def _dirty_all(self):
        ...

    def _numeric_display_value(self, value_property, formatted_value):
        ...

    def _begin_edit(self):
        ...

    def _set_value(self, group, idx, value_str):
        ...

    def _set_uniform_scale(self, value_str):
        ...

    def _apply_single_transform(self):
        ...

    def _apply_multi_transform(self, tool: str):
        ...

    def _can_reset_transform(self) -> bool:
        ...

    def _can_bake_transform(self) -> bool:
        ...

    def _transform_action_opacity_cache(self):
        ...

    def _on_num_step(self, handle, event, args):
        ...

    def _schedule_step_repeat(self):
        ...

    def _on_step_mouseup(self, event):
        ...

    def _process_step_repeat(self):
        ...

    def _apply_step(self, prop, direction):
        ...

    def _on_action(self, handle, event, args):
        ...

    def _on_value_drag_press(self, prop, input_id, event):
        ...

    def _on_value_drag_move(self, event):
        ...

    def _on_value_drag_release(self, event):
        ...

    def _settle_value_drag(self, drag):
        ...

    def _value_drag_start_value(self, prop):
        ...

    def _apply_value_drag_motion(self, drag, delta):
        ...

    def _release_value_drag(self):
        ...

    def _finish_value_drag(self):
        ...

    def _cancel_value_drag(self):
        ...

    def _on_input_focus(self, event, value_property=None):
        ...

    def _on_input_change(self, event):
        ...

    def _on_input_blur(self, event, value_property=None):
        ...

    def _cancel_active_edit(self):
        ...

    def _commit_active_edit(self):
        ...

    def _commit_single_edit(self):
        ...

    def _commit_multi_edit(self):
        ...

    def _reset_single_transform(self):
        ...

    def _reset_multi_transforms(self):
        ...
