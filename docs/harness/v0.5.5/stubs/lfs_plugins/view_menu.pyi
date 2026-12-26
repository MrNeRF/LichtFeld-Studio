import lichtfeld as lf
from .layouts.menus import keymap_shortcut, menu_action, menu_separator, register_menu, menu_submenu, menu_toggle

@register_menu
class ViewMenu:
    label = 'menu.view'
    location = 'MENU_BAR'
    order = 30
    _SCALE_OPTIONS = ...

    def menu_items(self):
        ...

def register():
    ...

def unregister():
    ...
