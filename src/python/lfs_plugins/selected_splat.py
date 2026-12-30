# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared source discovery for LOD budgets and splat processing tools."""

def active_splat_node(*, allow_sequence_frame=False):
    import lichtfeld as lf
    scene = getattr(lf, "get_scene", lambda: None)()
    if scene is None:
        return None, "", 0

    selected_name = str(getattr(lf, "get_selected_node_name", lambda: "")() or "")
    if not selected_name:
        return None, "", 0

    node = scene.get_node(selected_name)
    if node is None:
        return None, "", 0

    node_type_enum = getattr(getattr(lf, "scene", None), "NodeType", None)
    if (allow_sequence_frame and node_type_enum is not None
            and node.type == getattr(node_type_enum, "PLY_SEQUENCE", None)):
        if not scene.is_node_effectively_visible(node.id):
            return None, "", 0
        # The player keeps only the displayed frame visible. Keep the scene
        # scan native instead of resolving every sequence child through Python.
        sequence_id = node.id
        node = next((frame for frame in scene.get_visible_nodes()
                     if frame.parent_id == sequence_id and frame.type == node_type_enum.SPLAT), None)
        if node is None:
            return None, "", 0
        selected_name = str(node.name)
    if node_type_enum is not None and getattr(node, "type", None) != node_type_enum.SPLAT:
        return None, "", 0

    if allow_sequence_frame and node_type_enum is not None:
        parent = scene.get_node_by_id(node.parent_id)
        if (parent is not None and parent.type == node_type_enum.PLY_SEQUENCE
                and not scene.is_node_effectively_visible(node.id)):
            return None, "", 0

    try:
        splat = node.splat_data()
    except Exception:
        splat = None
    if splat is None:
        return None, "", 0

    # While refining, use the published training count instead of reading live tensors.
    if selected_name == getattr(scene, "training_model_node_name", "") and lf.is_training_active():
        return node, selected_name, int(lf.get_num_gaussians())

    try:
        count = int(splat.visible_count())
    except Exception:
        count = int(getattr(node, "gaussian_count", 0))
    return node, selected_name, count
