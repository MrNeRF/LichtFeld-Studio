"""Entry point for the selection-operator LichtFeld Studio v0.5.5 plugin."""

from __future__ import annotations

from typing import Any

import lichtfeld as lf
from lfs_plugins.capabilities import CapabilityRegistry, CapabilitySchema
from lfs_plugins.context import PluginContext
from .operators.prune_low_opacity import PruneLowOpacityOperator, prune_scene_gaussians

PLUGIN_NAME = "selection-operator"
CAPABILITY_NAME = "selection_operator.prune_low_opacity"
_CLASSES = [PruneLowOpacityOperator]


def _prune_capability(args: dict[str, Any], ctx: PluginContext) -> dict[str, Any]:
    if ctx.scene is None:
        return {"success": False, "removed": 0, "error": "No active scene"}
    min_opacity = float(args.get("min_opacity", 0.05))
    apply_permanently = bool(args.get("apply_permanently", False))
    removed = prune_scene_gaussians(
        ctx.scene.scene,
        min_opacity=min_opacity,
        apply_permanently=apply_permanently,
    )
    return {"success": True, "removed": removed}


def on_load() -> None:
    """Register the operator class and expose a reusable plugin capability."""
    for cls in _CLASSES:
        lf.register_class(cls)
    CapabilityRegistry.instance().register(
        name=CAPABILITY_NAME,
        handler=_prune_capability,
        description="Soft-delete or permanently prune Gaussians below an opacity threshold",
        schema=CapabilitySchema(
            properties={
                "min_opacity": {"type": "number", "default": 0.05},
                "apply_permanently": {"type": "boolean", "default": False},
            },
            required=[],
        ),
        plugin_name=PLUGIN_NAME,
        requires_gui=True,
    )
    lf.log.info("selection-operator loaded")


def on_unload() -> None:
    """Cleanly unregister capabilities and operator classes."""
    CapabilityRegistry.instance().unregister_all_for_plugin(PLUGIN_NAME)
    for cls in reversed(_CLASSES):
        lf.unregister_class(cls)
    lf.log.info("selection-operator unloaded")
