import lichtfeld as lf
from .select_menu import _can_edit_selection, _has_gaussian_selection, _has_gaussian_clipboard
from .layouts.menus import keymap_shortcut, register_menu, menu_action, menu_separator

@register_menu
class EditMenu:
    label = 'menu.edit'
    location = 'MENU_BAR'
    order = 20

    def menu_items(self):
        ...

def register():
    ...

def unregister():
    ...
