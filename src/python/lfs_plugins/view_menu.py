# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""View menu implementation."""

import lichtfeld as lf
from .layouts.menus import keymap_shortcut, menu_action, menu_separator, register_menu, menu_submenu, menu_toggle

__lfs_menu_classes__ = ["ViewMenu"]

_STREAMING_PANEL = "lfs.tiles3d"


def _tr_fallback(key: str, fallback: str) -> str:
    result = lf.ui.tr(key)
    if result and result != key:
        return result
    return fallback


def _toggle_streaming_settings():
    lf.ui.set_panel_enabled(_STREAMING_PANEL, not lf.ui.is_panel_enabled(_STREAMING_PANEL))


@register_menu
class ViewMenu:
    """View menu for the menu bar."""

    label = "menu.view"
    location = "MENU_BAR"
    order = 30

    _SCALE_OPTIONS = (
        (0.0, "menu.view.ui_scale.auto"),
        (1.0, "100%"),
        (1.25, "125%"),
        (1.5, "150%"),
        (1.75, "175%"),
        (2.0, "200%"),
    )

    def menu_items(self):
        tr = lf.ui.tr
        theme_catalog = sorted(
            lf.ui.themes(),
            key=lambda theme: (theme.get("order", 0), theme.get("name", theme.get("id", ""))),
        )
        families = {}
        for theme in theme_catalog:
            family_id = theme.get("family_id") or theme["id"]
            family = families.setdefault(
                family_id,
                {
                    "id": family_id,
                    "name": theme.get("family_name") or theme.get("name") or family_id,
                    "order": theme.get("order", 0),
                    "variants": [],
                },
            )
            family["order"] = min(family["order"], theme.get("order", 0))
            family["variants"].append(theme)

        current_family = lf.ui.get_theme_family()
        current_mode = lf.ui.get_theme_mode()
        theme_items = []
        active_theme_label = current_family
        for family in sorted(
            families.values(), key=lambda item: (item["order"], item["name"])
        ):
            variants = sorted(
                family["variants"],
                key=lambda variant: (variant.get("order", 0), variant.get("mode", "")),
            )
            available_modes = {variant["mode"] for variant in variants}
            family_label = family["name"]
            if current_family == family["id"]:
                if current_mode == "auto":
                    active_variant_label = tr("menu.view.theme.auto")
                else:
                    active_variant = next(
                        (variant for variant in variants if variant["mode"] == current_mode),
                        None,
                    )
                    if active_variant:
                        active_variant_label = (
                            active_variant.get("variant_name")
                            or active_variant.get("name")
                            or current_mode.title()
                        )
                    else:
                        active_variant_label = current_mode.title()
                active_theme_label = f"{family['name']} · {active_variant_label}"
                family_label = active_theme_label

            if len(variants) == 1:
                mode = variants[0]["mode"]
                theme_items.append(
                    menu_toggle(
                        family["name"],
                        lambda family_id=family["id"], variant_mode=mode: lf.ui.set_theme_family(
                            family_id, variant_mode
                        ),
                        current_family == family["id"],
                    )
                )
                continue

            variant_items = []
            for variant in variants:
                mode = variant["mode"]
                label = variant.get("variant_name") or variant.get("name") or mode.title()
                variant_items.append(
                    menu_toggle(
                        label,
                        lambda family_id=family["id"], variant_mode=mode: lf.ui.set_theme_family(
                            family_id, variant_mode
                        ),
                        current_family == family["id"] and current_mode == mode,
                    )
                )

            if (
                {"dark", "light"}.issubset(available_modes)
                and lf.ui.supports_system_theme()
            ):
                variant_items.append(
                    menu_toggle(
                        tr("menu.view.theme.auto"),
                        lambda family_id=family["id"]: lf.ui.set_theme_family(
                            family_id, "auto"
                        ),
                        current_family == family["id"] and current_mode == "auto",
                    )
                )

            theme_items.append(menu_submenu(family_label, variant_items))

        pref = lf.ui.get_ui_scale_preference()
        scale_items = []
        for scale_val, label_key in self._SCALE_OPTIONS:
            label = tr(label_key) if scale_val == 0.0 else label_key
            scale_items.append(
                menu_toggle(
                    label,
                    lambda scale=scale_val: lf.ui.set_ui_scale(scale),
                    abs(pref - scale_val) < 0.01,
                )
            )

        pinned_windows = []
        for panel_id in lf.ui.get_panel_names():
            pinned = lf.ui.get_panel_always_on_top(panel_id)
            if pinned is None:
                continue
            panel = lf.ui.get_panel(panel_id)
            if panel is not None:
                pinned_windows.append(menu_toggle(
                    panel.label,
                    lambda panel_id=panel_id, pinned=pinned: lf.ui.set_panel_always_on_top(panel_id, not pinned),
                    pinned,
                ))

        vr = lf.ui.get_vr_state()
        vr_enterable = vr["active"] or vr["available"]
        # Offered while VR support is on and no headset was found: one may have
        # been connected since startup. Finding it makes Enter VR available.
        detect_vr = [] if vr_enterable or vr.get("temporal_blocked") or not lf.ui.get_vr_preferences()["enabled"] else [
            menu_action(tr("menu.view.detect_vr"), lf.detect_vr),
        ]
        return [
            menu_submenu(f"{tr('menu.view.theme')} · {active_theme_label}", theme_items),
            menu_submenu(tr("menu.view.ui_scale"), scale_items),
            menu_separator(),
            menu_toggle(
                tr("menu.view.performance_hud"),
                lf.ui.toggle_vram_hud,
                bool(getattr(lf.ui, "is_perf_hud_visible", lambda: False)()),
                shortcut=keymap_shortcut(lf.keymap.Action.TOGGLE_PERFORMANCE_HUD),
            ),
            # Opened on demand only: it covers part of the 3D view, and only a streamed
            # model (3D Tiles, streamed SOG) has settings to show.
            menu_toggle(
                tr("menu.view.streaming_settings"),
                _toggle_streaming_settings,
                lf.ui.is_panel_enabled(_STREAMING_PANEL),
                enabled=lf.get_tiles_mode() == "stream",
            ),
            menu_action(tr("menu.view.home_view"), lf.go_home,
                        shortcut=keymap_shortcut(lf.keymap.Action.CAMERA_RESET_HOME)),
            menu_action(tr("input_settings.action.camera_set_home"), lf.set_home,
                        shortcut=keymap_shortcut(lf.keymap.Action.CAMERA_SET_HOME)),
            menu_action(tr("toolbar.reset_home"), lf.reset_home,
                        shortcut=keymap_shortcut(lf.keymap.Action.CAMERA_RESTORE_HOME)),
            menu_separator(),
            menu_action(tr("input_settings.action.toggle_left_dock"), lambda: lf.toggle_side_dock("left"),
                        shortcut=keymap_shortcut(lf.keymap.Action.TOGGLE_LEFT_DOCK)),
            menu_action(tr("input_settings.action.toggle_right_dock"), lambda: lf.toggle_side_dock("right"),
                        shortcut=keymap_shortcut(lf.keymap.Action.TOGGLE_RIGHT_DOCK)),
            # Disabled with the runtime status as tooltip where VR cannot run (no OpenXR runtime or headset,
            # or a viewer without Vulkan VR support).
            menu_action(
                tr("input_settings.action.exit_vr") if vr["active"] else tr("menu.view.enter_vr"),
                lambda active=vr["active"]: lf.set_vr_active(not active),
                shortcut=keymap_shortcut(lf.keymap.Action.EXIT_VR, lf.keymap.ToolMode.VR) if vr["active"] else "",
                enabled=vr_enterable,
                tooltip="" if vr_enterable else vr["status"],
            ),
            *detect_vr,
            menu_action(tr("input_settings.action.vr_recenter"), lf.recenter_vr,
                        shortcut=keymap_shortcut(lf.keymap.Action.VR_RECENTER, lf.keymap.ToolMode.VR),
                        enabled=vr["active"]),
            menu_separator(),
            menu_action(_tr_fallback("main_panel.console", "Console"), lf.ui.toggle_system_console),
            menu_toggle(
                tr("scene.logging"),
                lambda: lf.ui.set_panel_enabled("lfs.logging", not lf.ui.is_panel_enabled("lfs.logging")),
                lf.ui.is_panel_enabled("lfs.logging"),
            ),
            *([menu_submenu(tr("ui.always_on_top"), pinned_windows)] if pinned_windows else []),
        ]



def register():
    pass


def unregister():
    pass
