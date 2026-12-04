# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime tests for tensor PBR MeshData scene insertion, render_settings_set mesh schema, and MCP instructions."""

import json
import time

import pytest

from test_api_camera_project_runtime import camera_runtime, _editor
from test_render_capture_camera import _capture
from test_render_on_demand_idle import _call, _tool

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


def test_scene_add_mesh_pbr_overloads_and_mcp_settings(camera_runtime, tmp_path):
    ep = camera_runtime

    # 1. MCP initialize returns non-empty runtime instructions referencing lf.Tensor & PBR API
    init = _call(ep, "initialize", {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "1.0"},
    })
    assert "instructions" in init
    assert "lf.Tensor" in init["instructions"]
    assert "add_texture" in init["instructions"]

    # 2. render_settings_set schema exposes mesh_* fields and rejects wrong JSON types cleanly
    tools = _call(ep, "tools/list", {})["tools"]
    rs_tool = next(t for t in tools if t["name"] == "render_settings_set")
    props = rs_tool["inputSchema"]["properties"]
    for key in (
        "mesh_backface_culling",
        "mesh_shadow_enabled",
        "mesh_shadow_resolution",
        "mesh_light_intensity",
        "mesh_ambient",
        "mesh_light_dir",
        "mesh_wireframe",
    ):
        assert key in props, f"Missing {key} in render_settings_set schema"

    bad = _call(ep, "tools/call", {
        "name": "render_settings_set",
        "arguments": {"mesh_backface_culling": "False"},
    })
    assert bad["isError"] is True
    assert "boolean" in json.dumps(bad).lower()

    updated = _tool(ep, "render_settings_set", {
        "mesh_backface_culling": False,
        "mesh_shadow_enabled": True,
        "mesh_shadow_resolution": 1024,
        "mesh_light_intensity": 2.0,
        "mesh_ambient": 0.5,
        "mesh_light_dir": [0.3, 1.0, 0.5],
        "background_color": [0.05, 0.08, 0.14],
        "show_grid": False,
    })
    assert updated["settings"]["mesh_backface_culling"] is False
    assert updated["settings"]["mesh_shadow_enabled"] is True
    assert updated["settings"]["mesh_shadow_resolution"] == 1024
    assert updated["settings"]["mesh_light_intensity"] == pytest.approx(2.0)

    # 3. Direct lf.Tensor PBR MeshData & single-material add_mesh overloads
    out = tmp_path / "pbr_scene.json"
    _editor(ep, f'''
import json, lichtfeld as lf
sc = lf.get_scene()
sc.clear()

verts = lf.Tensor.zeros([4, 3], device="cpu", dtype="float32")
verts[0, 0] = -1.5; verts[0, 1] = -1.0; verts[0, 2] = 0.0
verts[1, 0] =  1.5; verts[1, 1] = -1.0; verts[1, 2] = 0.0
verts[2, 0] =  1.5; verts[2, 1] =  1.0; verts[2, 2] = 0.0
verts[3, 0] = -1.5; verts[3, 1] =  1.0; verts[3, 2] = 0.0

idx = lf.Tensor.zeros([2, 3], device="cpu", dtype="int32")
idx[0, 0] = 0; idx[0, 1] = 1; idx[0, 2] = 2
idx[1, 0] = 0; idx[1, 1] = 2; idx[1, 2] = 3

uvs = lf.Tensor.zeros([4, 2], device="cpu", dtype="float32")
uvs[1, 0] = 1.0
uvs[2, 0] = 1.0; uvs[2, 1] = 1.0
uvs[3, 1] = 1.0

albedo = lf.Tensor.zeros([16, 16, 3], device="cpu", dtype="float32")
albedo[:, :, 0] = 0.9
albedo[:, :, 1] = 0.25
albedo[:, :, 2] = 0.1

normal_map = lf.Tensor.zeros([16, 16, 3], device="cpu", dtype="float32")
normal_map[:, :, 0] = 0.5
normal_map[:, :, 1] = 0.5
normal_map[:, :, 2] = 1.0

orm = lf.Tensor.zeros([16, 16, 3], device="cpu", dtype="float32")
orm[:, :, 0] = 1.0
orm[:, :, 1] = 0.2
orm[:, :, 2] = 0.85

md = lf.mesh.MeshData(verts, idx)
md.set_texcoords(uvs)
t_alb = md.add_texture(albedo)
t_nrm = md.add_texture(normal_map)
t_orm = md.add_texture(orm)
m0 = md.add_material(lf.mesh.Material(
    name="metal_panel",
    metallic=1.0,
    roughness=1.0,
    albedo_tex=t_alb,
    normal_tex=t_nrm,
    metallic_roughness_tex=t_orm,
))
m1 = md.add_material(lf.mesh.Material(
    name="emissive_panel",
    base_color=(0.05, 0.85, 0.05, 1.0),
    emissive=(0.0, 2.0, 0.0),
    metallic=0.0,
    roughness=0.85,
))
md.add_submesh(0, 3, m0)
md.add_submesh(3, 3, m1)

sc.add_mesh("pbr_meshdata", md)
sc.add_mesh(
    "pbr_direct",
    verts,
    idx,
    texcoords=uvs,
    material=lf.mesh.Material(name="direct_mat", metallic=0.8, roughness=0.2),
    albedo_tex=albedo,
    normal_tex=normal_map,
)
lf.set_node_visualizer_world_transform(
    "pbr_meshdata",
    [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.],
    record_history=False,
)
lf.set_node_visualizer_world_transform(
    "pbr_direct",
    [1., 0., 0., 3.5, 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.],
    record_history=False,
)
sc.notify_changed()

info_md = sc.get_node("pbr_meshdata").mesh()
info_dir = sc.get_node("pbr_direct").mesh()
summary = {{
    "md": {{
        "normals": info_md.has_normals,
        "tangents": info_md.has_tangents,
        "texcoords": info_md.has_texcoords,
        "materials": info_md.material_count,
        "submeshes": info_md.submesh_count,
        "textures": info_md.texture_count,
        "data_tex_shape": list(info_md.mesh_data().get_texture(1).shape),
    }},
    "direct": {{
        "normals": info_dir.has_normals,
        "tangents": info_dir.has_tangents,
        "materials": info_dir.material_count,
        "textures": info_dir.texture_count,
    }},
}}
open({str(out)!r}, "w").write(json.dumps(summary))
''')
    summary = json.loads(out.read_text())
    assert summary["md"] == {
        "normals": True,
        "tangents": True,
        "texcoords": True,
        "materials": 2,
        "submeshes": 2,
        "textures": 3,
        "data_tex_shape": [16, 16, 3],
    }
    assert summary["direct"] == {
        "normals": True,
        "tangents": True,
        "materials": 1,
        "textures": 2,
    }

    # 4. Verify live render_capture shows both red metallic and green emissive submeshes
    _tool(ep, "camera_set_view", {"eye": [0.0, 0.0, 5.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]})
    time.sleep(0.3)
    res, image = _capture(ep, {"width": 320, "height": 240})
    assert image is not None, res
    # Check both distinct submesh materials rendered into the viewport:
    # submesh 0 (metallic red textured) and submesh 1 (emissive green).
    pixels = list(image.getdata())
    red_pixels = sum(1 for r, g, b in pixels if r > 120 and r > g + 40 and r > b + 40)
    green_pixels = sum(1 for r, g, b in pixels if g > 140 and g > r + 40 and g > b + 40)
    assert red_pixels > 500, f"Expected metallic red submesh pixels, got {red_pixels}"
    assert green_pixels > 500, f"Expected emissive green submesh pixels, got {green_pixels}"
