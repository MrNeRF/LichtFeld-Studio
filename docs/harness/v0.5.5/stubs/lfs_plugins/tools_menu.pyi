import lichtfeld as lf
import sys
from .layouts.menus import keymap_shortcut, register_menu, menu_action, menu_operator, menu_separator, menu_submenu

def _open_gallery_scope() -> None:
    ...

def _open_projects_scope() -> None:
    ...

@register_menu
class ToolsMenu:
    label = 'menu.tools'
    location = 'MENU_BAR'
    order = 40

    def menu_items(self):
        ...

def register():
    ...

def unregister():
    ...
