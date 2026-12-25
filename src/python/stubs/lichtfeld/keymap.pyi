"""Keymap configuration"""

from collections.abc import Sequence
import enum


class Action(enum.Enum):
    EDITOR_TOGGLE_KIND = 117

    EDITOR_RUN = 118

    EDITOR_STOP = 119

    IMAGE_PREVIEW_DELETE = 120

    IMAGE_PREVIEW_GENERATE = 121

    IMAGE_PREVIEW_REMOVE_POINT = 122

    TOGGLE_LEFT_DOCK = 123

    TOGGLE_RIGHT_DOCK = 124

    TOGGLE_BOTTOM_DOCK = 125

    CAPTURE_TOGGLE_TIMELINE = 126

    CAPTURE_TOGGLE_MASK_OVERLAY = 127

    CAPTURE_MASK_BRUSH = 128

    CAPTURE_MASK_ERASE = 129

    CAPTURE_EXCLUDE_SPAN = 130

    NONE = 0

    CAMERA_ORBIT = 1

    CAMERA_PAN = 2

    CAMERA_ZOOM = 3

    CAMERA_ROLL = 4

    CAMERA_MOVE_FORWARD = 5

    CAMERA_MOVE_BACKWARD = 6

    CAMERA_MOVE_LEFT = 7

    CAMERA_MOVE_RIGHT = 8

    CAMERA_MOVE_UP = 9

    CAMERA_MOVE_DOWN = 10

    CAMERA_RESET_HOME = 70

    CAMERA_SET_HOME = 11

    CAMERA_RESTORE_HOME = 104

    CAMERA_FOCUS_SELECTION = 12

    CAMERA_SET_PIVOT = 13

    CAMERA_NEXT_VIEW = 14

    CAMERA_PREV_VIEW = 15

    CAMERA_SPEED_UP = 16

    CAMERA_SPEED_DOWN = 17

    ZOOM_SPEED_UP = 18

    ZOOM_SPEED_DOWN = 19

    TOGGLE_SPLIT_VIEW = 20

    TOGGLE_SPLIT_VIEWPORT = 21

    TOGGLE_GT_COMPARISON = 22

    TOGGLE_DEPTH_MODE = 23

    CYCLE_PLY = 24

    DELETE_SELECTED = 25

    DELETE_NODE = 26

    UNDO = 27

    REDO = 28

    INVERT_SELECTION = 29

    DESELECT_ALL = 30

    SELECT_ALL = 31

    COPY_SELECTION = 32

    CUT_SELECTION = 76

    TOGGLE_PERFORMANCE_HUD = 77

    PASTE_SELECTION = 33

    DEPTH_ADJUST_FAR = 34

    DEPTH_ADJUST_SIDE = 35

    TOGGLE_SELECTION_DEPTH_FILTER = 36

    TOGGLE_SELECTION_CROP_FILTER = 37

    BRUSH_RESIZE = 38

    CONFIRM_POLYGON = 40

    CANCEL_POLYGON = 41

    UNDO_POLYGON_VERTEX = 42

    CYCLE_SELECTION_VIS = 43

    SELECTION_REPLACE = 44

    SELECTION_ADD = 45

    SELECTION_REMOVE = 46

    SELECTION_INTERSECT = 73

    SELECT_MODE_CENTERS = 47

    SELECT_MODE_RECTANGLE = 48

    SELECT_MODE_POLYGON = 49

    SELECT_MODE_LASSO = 50

    SELECT_MODE_RINGS = 51

    SELECT_MODE_COLOR = 52

    SELECT_MODE_BOX = 74

    SELECT_MODE_SPHERE = 75

    APPLY_CROP_BOX = 53

    NODE_PICK = 54

    NODE_RECT_SELECT = 55

    TOGGLE_UI = 56

    TOGGLE_FULLSCREEN = 57

    SEQUENCER_ADD_KEYFRAME = 58

    SEQUENCER_UPDATE_KEYFRAME = 59

    SEQUENCER_PLAY_PAUSE = 60

    TOOL_SELECT = 61

    TOOL_TRANSLATE = 62

    TOOL_ROTATE = 63

    TOOL_SCALE = 64

    TOOL_MIRROR = 65

    TOOL_ALIGN = 67

    TOOL_SCALE_DISTANCE = 112

    PIE_MENU = 68

    DEPTH_ADJUST_NEAR = 69

    HISTOGRAM_ZOOM_MARKED = 71

    TOGGLE_CAMERA_FRUSTUMS = 72

    OPEN_PREFERENCES = 78

    TOGGLE_MCP_SERVER = 79

    TOGGLE_MCP_BINDING = 80

    TOGGLE_GRID = 81

    SELECT_ALL_SCENE_NODES = 82

    TOGGLE_SCENE_SELECTION_VISIBILITY = 83

    TOGGLE_SCENE_SELECTION_TRAINING = 84

    DEPTH_ADJUST_SIZE = 85

    GROUP_SELECTED_SCENE_NODES = 87

    UNGROUP_SELECTED_SCENE_NODE = 88

    ASSET_GALLERY_PRIMARY = 89

    ASSET_GALLERY_COPY_LINK = 90

    ASSET_REFRESH = 91

    VIEW_AXIS_TOP = 92

    VIEW_AXIS_BOTTOM = 93

    VIEW_AXIS_FRONT = 94

    VIEW_AXIS_BACK = 95

    VIEW_AXIS_RIGHT = 96

    VIEW_AXIS_LEFT = 97

    VIEW_TOGGLE_PERSPECTIVE = 98

    VIEW_FRAME_ALL = 99

    TOGGLE_QUAD_VIEW = 100

    TOGGLE_MAXIMIZE_AREA = 101

    TOGGLE_NODE_EDITOR = 102

    DEPTH_WINDOW_DRAG = 86

    TOGGLE_PYTHON_CONSOLE = 103

    NEXT_SIDEBAR_CATEGORY = 105

    PREVIOUS_SIDEBAR_CATEGORY = 106

    REMOVE_LAST_POINT = 107

    APPLY_ALIGNMENT = 108

    ALIGN_PREVIOUS_PAIR = 131

    ALIGN_NEXT_PAIR = 132

    INSERT_CROP_POLYGON_VERTEX = 109

    REMOVE_CROP_POLYGON_VERTEX = 110

    EXIT_WALK = 111

    VR_SNAP_TURN_LEFT = 113

    VR_SNAP_TURN_RIGHT = 114

    VR_RECENTER = 115

    EXIT_VR = 116

class ToolMode(enum.Enum):
    EDITOR = 10

    IMAGE_PREVIEW = 11

    CAPTURE = 12

    GLOBAL = 0

    SELECTION = 1

    TRANSLATE = 3

    ROTATE = 4

    SCALE = 5

    ALIGN = 6

    CROP_BOX = 7

    WALK = 8

    VR = 9

class Modifier(enum.Enum):
    NONE = 0

    SHIFT = 1

    CTRL = 2

    ALT = 4

    SUPER = 8

class MouseButton(enum.Enum):
    LEFT = 0

    RIGHT = 1

    MIDDLE = 2

class KeyTrigger:
    def __init__(self, key: int, modifiers: int = Modifier.NONE, on_repeat: bool = False) -> None: ...

    @property
    def key(self) -> int:
        """Key code"""

    @key.setter
    def key(self, arg: int, /) -> None: ...

    @property
    def modifiers(self) -> int:
        """Modifier key bitmask"""

    @modifiers.setter
    def modifiers(self, arg: int, /) -> None: ...

    @property
    def on_repeat(self) -> bool:
        """Whether to trigger on key repeat"""

    @on_repeat.setter
    def on_repeat(self, arg: bool, /) -> None: ...

class MouseButtonTrigger:
    def __init__(self, button: MouseButton, modifiers: int = Modifier.NONE, double_click: bool = False) -> None: ...

    @property
    def button(self) -> MouseButton:
        """Mouse button"""

    @button.setter
    def button(self, arg: MouseButton, /) -> None: ...

    @property
    def modifiers(self) -> int:
        """Modifier key bitmask"""

    @modifiers.setter
    def modifiers(self, arg: int, /) -> None: ...

    @property
    def double_click(self) -> bool:
        """Whether to require double-click"""

    @double_click.setter
    def double_click(self, arg: bool, /) -> None: ...

def get_action_for_key(mode: ToolMode, key: int, modifiers: int = 0) -> Action:
    """Get action bound to a key in given mode"""

def get_action_for_mouse_button(mode: ToolMode, button: MouseButton, modifiers: int = 0, is_double_click: bool = False) -> Action:
    """Get action bound to a mouse button in given mode"""

def get_action_for_scroll(mode: ToolMode, modifiers: int = 0, held_keys: Sequence[int] = []) -> Action:
    """Get action bound to a mouse scroll trigger in given mode"""

def get_key_for_action(action: Action, mode: ToolMode = ToolMode.GLOBAL) -> int:
    """Get key code bound to an action"""

def get_trigger_description(action: Action, mode: ToolMode = ToolMode.GLOBAL) -> str:
    """Get human-readable description of action's trigger"""

def is_bound(action: Action, mode: ToolMode = ToolMode.GLOBAL) -> bool:
    """Check whether an action has an effective binding"""

def get_trigger(action: Action, mode: ToolMode = ToolMode.GLOBAL) -> object:
    """Get action's trigger as a serializable dict"""

def set_binding(mode: ToolMode, action: Action, key: int, modifiers: int = 0) -> None:
    """Bind a key to an action in given mode"""

def set_trigger_binding(mode: ToolMode, action: Action, trigger: dict) -> bool:
    """Bind a key, mouse button, scroll, or drag trigger dict to an action"""

def clear_binding(mode: ToolMode, action: Action) -> None:
    """Remove binding for an action in given mode"""

def find_conflict_for_action(mode: ToolMode, action: Action) -> object:
    """
    Return {other_action, other_mode} if another action shares this action's trigger, else None
    """

def get_action_name(action: Action) -> str:
    """Get display name for an action"""

def get_key_name(key: int) -> str:
    """Get display name for a key code"""

def get_modifier_string(modifiers: int) -> str:
    """Get display string for modifier bitmask"""

def get_allowed_trigger_kinds(action: Action) -> list:
    """Get allowed trigger kinds for an action"""

def get_available_profiles() -> list[str]:
    """Get list of available keymap profile names"""

def get_current_profile() -> str:
    """Get name of active keymap profile"""

def bindings_revision() -> int:
    """Get a monotonic revision for key binding changes"""

def load_profile(name: str) -> None:
    """Load a keymap profile by name"""

def save_profile(name: str) -> None:
    """Save current bindings as a named profile"""

def export_profile(path: str) -> bool:
    """Export current profile to file"""

def import_profile(path: str) -> bool:
    """Import profile from file"""

def start_capture(mode: ToolMode, action: Action) -> None:
    """Start capturing input for rebinding"""

def cancel_capture() -> None:
    """Cancel active capture"""

def capture_scroll(modifiers: int = 0, chord_key: int | None = None) -> None:
    """Forward a scroll-wheel event into the active capture"""

def is_capturing() -> bool:
    """Check if capture mode is active"""

def is_waiting_for_double_click() -> bool:
    """Check if waiting for potential double-click"""

def take_altgr_capture_rejection() -> bool:
    """Return and clear an unsupported AltGr capture notice"""

def get_captured_trigger() -> object:
    """Get captured trigger (clears it), returns None if nothing captured"""

def get_bindings_for_mode(mode: ToolMode) -> list:
    """Get all bindings for a tool mode"""

def reset_to_default() -> None:
    """Reset to default bindings"""

def get_tool_mode_name(mode: ToolMode) -> str:
    """Get human-readable name for tool mode"""
