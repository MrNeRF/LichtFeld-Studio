# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Mask overlay color preference and how the image preview applies it."""

import json

import pytest

from test_preview_workflow import browsing_panel
from test_rmlui_image_sources import panel_modules, _DocumentStub, _ElementStub


@pytest.fixture
def prefs(panel_modules, monkeypatch, tmp_path):
    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path))
    from lfs_plugins import mask_overlay_preferences
    return mask_overlay_preferences


def test_theme_accent_is_the_default(prefs):
    assert prefs.get_color() == "theme"
    assert prefs.image_color() == ""


def test_choice_is_saved_and_read_back(prefs, tmp_path):
    prefs.set_color("red")

    saved = json.loads((tmp_path / "image_preview.json").read_text(encoding="utf-8"))
    assert saved == {"mask_overlay_color": "red"}
    prefs._cached = None
    assert prefs.get_color() == "red"
    assert prefs.image_color().startswith("rgba(255,")


def test_unknown_saved_color_falls_back_to_theme(prefs, tmp_path):
    (tmp_path / "image_preview.json").write_text('{"mask_overlay_color": "plaid"}', encoding="utf-8")
    prefs._cached = None

    assert prefs.get_color() == "theme"
    with pytest.raises(ValueError):
        prefs.set_color("plaid")


def test_preview_overrides_and_restores_the_theme_color(panel_modules, prefs):
    module, _ = panel_modules
    panel = module.ImagePreviewPanel()
    mask, sam = _ElementStub(), _ElementStub()
    doc = _DocumentStub({"mask-overlay": mask, "sam-overlay": sam})

    prefs.set_color("yellow")
    panel._sync_mask_overlay_color(doc)
    yellow = prefs.image_color()
    assert mask.properties["image-color"] == sam.properties["image-color"] == yellow

    prefs.set_color("theme")
    panel._sync_mask_overlay_color(doc)
    assert "image-color" not in mask.properties
    assert "image-color" not in sam.properties


def test_filmstrip_thumbnails_follow_the_color(panel_modules, prefs):
    module, _ = panel_modules
    panel, _film, doc, records = browsing_panel(module, count=3)

    prefs.set_color("cyan")
    panel._sync_mask_overlay_color(doc)
    panel._update_filmstrip(doc, True)
    assert {row["mask_color"] for row in records[-1]} == {prefs.image_color()}

    prefs.set_color("theme")
    panel._sync_mask_overlay_color(doc)
    panel._update_filmstrip(doc, True)
    assert {row["mask_color"] for row in records[-1]} == {""}
