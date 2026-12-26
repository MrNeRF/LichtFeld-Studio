"""Entry point for the hello-panel LichtFeld Studio v0.5.5 plugin."""

from __future__ import annotations

import lichtfeld as lf
from .panels.hello_panel import HelloPanel

_CLASSES = [HelloPanel]


def on_load() -> None:
    """Register plugin panels when LichtFeld Studio loads the plugin."""
    for cls in _CLASSES:
        lf.register_class(cls)
    lf.log.info("hello-panel loaded")


def on_unload() -> None:
    """Unregister plugin panels cleanly on reload or unload."""
    for cls in reversed(_CLASSES):
        lf.unregister_class(cls)
    lf.log.info("hello-panel unloaded")
