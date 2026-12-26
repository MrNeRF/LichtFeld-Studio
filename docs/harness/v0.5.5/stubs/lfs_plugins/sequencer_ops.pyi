import lichtfeld as lf
from .layouts.menus import keymap_shortcut
from .types import Operator

class AddKeyframeOperator(Operator):
    label = 'sequencer.add_keyframe_here'
    shortcut = ''

    def execute(self, context):
        ...

class UpdateKeyframeOperator(Operator):
    label = 'sequencer.update_to_current_view'
    shortcut = ''

    def execute(self, context):
        ...

class PlayPauseOperator(Operator):
    label = 'Play/Pause'
    shortcut = ''

    def execute(self, context):
        ...

def register():
    ...

def unregister():
    ...
