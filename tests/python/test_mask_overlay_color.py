# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Mask overlay color preference and how the image preview applies it."""

import json
from pathlib import Path
import re

import pytest

from test_rmlui_image_sources import panel_modules, _DocumentStub, _ElementStub

THEME_RCSS = (Path(__file__).resolve().parents[2]
              / "src/visualizer/gui/rmlui/resources/image_preview.theme.rcss")


class _AreaStub(_ElementStub):
    def __init__(self):
        super().__init__()
        self.classes = set()

    def set_class(self, name, enabled):
        if enabled:
            self.classes.add(name)
        else:
            self.classes.discard(name)


@pytest.fixture
def prefs(panel_modules, monkeypatch, tmp_path):
    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path))
    from lfs_plugins import mask_overlay_preferences
    return mask_overlay_preferences


def test_theme_accent_is_the_default(prefs):
    assert prefs.get_color() == "theme"
    assert prefs.css_class("theme") == ""


def test_choice_is_saved_and_read_back(prefs, tmp_path):
    prefs.set_color("red")

    saved = json.loads((tmp_path / "image_preview.json").read_text(encoding="utf-8"))
    assert saved == {"mask_overlay_color": "red"}
    prefs._cached = None
    assert prefs.get_color() == "red"


def test_unknown_saved_color_falls_back_to_theme(prefs, tmp_path):
    (tmp_path / "image_preview.json").write_text('{"mask_overlay_color": "plaid"}', encoding="utf-8")
    prefs._cached = None

    assert prefs.get_color() == "theme"
    with pytest.raises(ValueError):
        prefs.set_color("plaid")


def test_every_color_has_a_rule_with_a_0_to_255_alpha(prefs):
    rcss = THEME_RCSS.read_text(encoding="utf-8")
    for color in prefs.COLORS:
        if color == prefs.DEFAULT:
            continue
        selector = "#main-area." + prefs.css_class(color)
        for target in ("#mask-overlay", "#sam-overlay", ".thumb-mask"):
            assert f"{selector} {target}" in rcss
        block = rcss[rcss.index(selector):]
        alpha = re.search(r"image-color:\s*rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*([^)\s]+)\s*\)", block)
        assert alpha, color
        # RmlUi reads the alpha as 0-255; a 0..1 float would be truncated to 0.
        assert alpha.group(1).isdigit() and 0 < int(alpha.group(1)) <= 255, (color, alpha.group(1))


def test_preview_sets_one_color_class_and_clears_it_for_the_theme(panel_modules, prefs):
    module, _ = panel_modules
    panel = module.ImagePreviewPanel()
    area = _AreaStub()
    doc = _DocumentStub({"main-area": area})

    prefs.set_color("yellow")
    panel._sync_mask_overlay_color(doc)
    assert area.classes == {"mask-color-yellow"}

    prefs.set_color("cyan")
    panel._sync_mask_overlay_color(doc)
    assert area.classes == {"mask-color-cyan"}

    prefs.set_color("theme")
    panel._sync_mask_overlay_color(doc)
    assert area.classes == set()


def test_preview_applies_the_color_once_a_document_exists(panel_modules, prefs):
    module, _ = panel_modules
    panel = module.ImagePreviewPanel()
    prefs.set_color("red")

    panel._sync_mask_overlay_color(None)
    area = _AreaStub()
    panel._sync_mask_overlay_color(_DocumentStub({"main-area": area}))

    assert area.classes == {"mask-color-red"}


def test_set_color_notifies_listeners_until_they_unsubscribe(prefs):
    calls = []
    unsubscribe = prefs.subscribe(lambda: calls.append(prefs.get_color()))
    try:
        prefs.set_color("green")
        prefs.set_color("theme")
    finally:
        unsubscribe()
    prefs.set_color("blue")

    assert calls == ["green", "theme"]


def test_open_preview_is_marked_dirty_when_the_color_changes(panel_modules, prefs):
    module, _ = panel_modules
    panel = module.ImagePreviewPanel()
    panel._subscribe_reactive_state()
    try:
        panel._dirty = False
        prefs.set_color("magenta")
        assert panel._dirty

        # Resetting Appearance in Preferences goes through set_color() too.
        panel._dirty = False
        prefs.set_color(prefs.DEFAULT)
        assert panel._dirty
    finally:
        panel._unsubscribe_reactive_state()

    panel._dirty = False
    prefs.set_color("red")
    assert not panel._dirty
