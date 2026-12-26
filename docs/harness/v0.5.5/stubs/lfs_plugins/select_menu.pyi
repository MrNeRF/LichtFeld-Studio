import lichtfeld as lf
from .layouts.menus import keymap_shortcut, register_menu, menu_action, menu_separator, menu_toggle

def _can_edit_selection():
    ...

def _has_gaussian_selection():
    ...

def _has_gaussian_clipboard():
    ...

def _is_selection_tool_active():
    ...

def _open_selection_groups():
    ...

@register_menu
class SelectMenu:
    label = 'menu.select'
    location = 'MENU_BAR'
    order = 22

    def menu_items(self):
        ...

def register():
    ...

def unregister():
    ...
