"""Operator that soft-deletes or prunes low-opacity Gaussians across visible splat nodes."""

from __future__ import annotations

from typing import Any

import lichtfeld as lf
from lfs_plugins.props import BoolProperty, FloatProperty
from lfs_plugins.types import Operator


def prune_splat_data(
    splat_data: lf.scene.SplatData,
    *,
    min_opacity: float = 0.05,
    apply_permanently: bool = False,
) -> int:
    """Mark Gaussians below min_opacity as deleted (and optionally compact them)."""
    opacities = splat_data.get_opacity()
    low_mask = opacities < min_opacity
    matched = int(low_mask.sum().item())
    if matched == 0:
        return 0
    splat_data.soft_delete(low_mask)
    if apply_permanently:
        return int(splat_data.apply_deleted())
    return matched


def prune_scene_gaussians(
    scene: lf.scene.Scene,
    *,
    min_opacity: float = 0.05,
    apply_permanently: bool = False,
) -> int:
    """Prune low-opacity Gaussians on every splat node in a live scene."""
    total_affected = 0
    for node in scene.get_nodes():
        sd = node.splat_data()
        if sd is None:
            continue
        total_affected += prune_splat_data(
            sd,
            min_opacity=min_opacity,
            apply_permanently=apply_permanently,
        )
    if total_affected > 0:
        scene.notify_changed()
    return total_affected


class PruneLowOpacityOperator(Operator):
    """Prune low-opacity Gaussians from all splat nodes in the active scene."""

    label = "Prune Low Opacity"
    description = "Hide or remove Gaussians with activated opacity below the threshold"
    options = set()

    min_opacity = FloatProperty(
        default=0.05,
        min=0.0,
        max=1.0,
        step=0.01,
        name="Minimum Opacity",
        description="Gaussians below this activated opacity are pruned",
        subtype="FACTOR",
    )
    apply_permanently = BoolProperty(
        default=False,
        name="Apply Permanently",
        description="Compact deleted Gaussians immediately instead of soft-deleting",
    )

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(getattr(context, "has_scene", False))

    def execute(self, context: Any) -> set[str]:
        del context
        scene = lf.get_scene()
        if scene is None:
            lf.log.warn("selection-operator: no active scene")
            return {"CANCELLED"}

        affected = prune_scene_gaussians(
            scene,
            min_opacity=float(self.min_opacity),
            apply_permanently=bool(self.apply_permanently),
        )
        action = "Removed" if self.apply_permanently else "Soft-deleted"
        lf.log.info(
            f"selection-operator: {action} {affected:,} Gaussians below opacity {self.min_opacity:.2f}"
        )
        return {"FINISHED"}
