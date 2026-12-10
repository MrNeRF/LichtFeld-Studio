# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Select menu implementation."""

import lichtfeld as lf
from .layouts.menus import keymap_shortcut, register_menu, menu_action, menu_separator, menu_toggle

__lfs_menu_classes__ = ["SelectMenu"]


def _can_edit_selection():
    try:
        return bool(lf.ui.can_edit_gaussian_selection())
    except (AttributeError, RuntimeError, TypeError):
        context = lf.ui.context()
        return bool(getattr(context, "num_gaussians", 0)) and not bool(getattr(context, "is_training", False))


def _has_gaussian_selection():
    try:
        return bool(lf.ui.has_gaussian_selection())
    except (AttributeError, RuntimeError, TypeError):
        selected = lf.ui.context().selected_gaussians
        return selected is not None


def _has_gaussian_clipboard():
    try:
        return bool(lf.ui.has_gaussian_clipboard())
    except (AttributeError, RuntimeError, TypeError):
        return False


def _is_selection_tool_active():
    try:
        return lf.ui.get_active_tool() == "builtin.select"
    except (AttributeError, RuntimeError, TypeError):
        return False


def _open_selection_groups():
    """Show the group list in Rendering > Selection & Overlays."""
    try:
        lf.ui.set_main_panel_active_tab("lfs.rendering")
        rendering_panel = lf.ui.get_panel_object("lfs.rendering")
    except (AttributeError, RuntimeError, TypeError):
        return False
    return bool(rendering_panel and rendering_panel.reveal_selection_groups())


@register_menu
class SelectMenu:
    """Select menu for Gaussian selection actions."""

    label = "menu.select"
    location = "MENU_BAR"
    order = 22

    def menu_items(self):
        tr = lf.ui.tr
        can_edit = _can_edit_selection()
        has_selection = _has_gaussian_selection()
        selection_tool_active = _is_selection_tool_active()
        settings = lf.get_render_settings()
        isolated = bool(getattr(settings, "isolate_selected_gaussians", False))
        set_preview = getattr(settings, "_set_without_session_dirty", None)

        def toggle_isolation():
            current = lf.get_render_settings()
            setter = getattr(current, "_set_without_session_dirty", None)
            if callable(setter):
                setter("isolate_selected_gaussians", not current.isolate_selected_gaussians)

        action = lf.keymap.Action

        return [
            menu_action(
                tr("menu.select.select_all"),
                lf.ui.select_all_gaussians,
                shortcut=keymap_shortcut(action.SELECT_ALL),
                enabled=can_edit and selection_tool_active,
            ),
            menu_action(
                tr("menu.select.deselect_all"),
                lf.ui.deselect_all_gaussians,
                shortcut=keymap_shortcut(action.DESELECT_ALL),
                enabled=can_edit and has_selection,
            ),
            menu_action(
                tr("menu.select.invert_selection"),
                lf.ui.invert_gaussian_selection,
                shortcut=keymap_shortcut(action.INVERT_SELECTION),
                enabled=can_edit,
            ),
            menu_toggle(
                tr("menu.select.isolate_gaussians"),
                toggle_isolation,
                selected=isolated,
                enabled=callable(set_preview) and (isolated or (can_edit and has_selection)),
            ),
            menu_separator(),
            menu_action(
                tr("menu.select.selection_groups"),
                _open_selection_groups,
                enabled=can_edit,
            ),
        ]


def register():
    pass


def unregister():
    pass
