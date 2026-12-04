# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for tensor-backed PBR MeshData, Material, Submesh, and Texture bindings."""

import math
import numpy as np
import pytest


def _make_quad(lf):
    vertices = lf.Tensor.from_numpy(
        np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        )
    )
    indices = lf.Tensor.from_numpy(np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32))
    uvs = lf.Tensor.from_numpy(
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    )
    md = lf.mesh.MeshData(vertices, indices)
    md.set_texcoords(uvs)
    return md


def test_material_defaults_and_properties(lf):
    mat = lf.mesh.Material()
    assert mat.name == ""
    assert mat.base_color == (1.0, 1.0, 1.0, 1.0)
    assert mat.emissive == (0.0, 0.0, 0.0)
    assert mat.metallic == pytest.approx(0.0)
    assert mat.roughness == pytest.approx(1.0)
    assert mat.ao == pytest.approx(1.0)
    assert mat.albedo_tex == 0
    assert mat.normal_tex == 0
    assert mat.metallic_roughness_tex == 0
    assert not mat.double_sided
    assert mat.alpha_mode == lf.mesh.AlphaMode.Opaque
    assert mat.alpha_cutoff == pytest.approx(0.5)
    assert not mat.has_albedo_texture
    assert not mat.has_normal_texture
    assert not mat.has_metallic_roughness_texture

    custom = lf.mesh.Material(
        name="brushed_aluminum",
        base_color=(0.85, 0.88, 0.92, 1.0),
        emissive=(0.1, 0.2, 2.5),
        metallic=0.92,
        roughness=0.18,
        ao=0.95,
        albedo_tex=1,
        normal_tex=2,
        metallic_roughness_tex=3,
        double_sided=True,
        alpha_mode=lf.mesh.AlphaMode.Mask,
        alpha_cutoff=0.35,
    )
    assert custom.name == "brushed_aluminum"
    assert custom.base_color == pytest.approx((0.85, 0.88, 0.92, 1.0))
    assert custom.emissive == pytest.approx((0.1, 0.2, 2.5))
    assert custom.metallic == pytest.approx(0.92)
    assert custom.roughness == pytest.approx(0.18)
    assert custom.ao == pytest.approx(0.95)
    assert custom.has_albedo_texture
    assert custom.has_normal_texture
    assert custom.has_metallic_roughness_texture
    assert custom.double_sided
    assert custom.alpha_mode == lf.mesh.AlphaMode.Mask
    assert custom.alpha_cutoff == pytest.approx(0.35)

    # 3-element RGB base_color defaults alpha to 1.0 and accepts int/list values
    rgb_mat = lf.mesh.Material(base_color=(0.2, 0.4, 0.6), emissive=[1, 0, 0])
    assert rgb_mat.base_color == pytest.approx((0.2, 0.4, 0.6, 1.0))
    assert rgb_mat.emissive == pytest.approx((1.0, 0.0, 0.0))
    rgb_mat.base_color = [1, 0, 0]
    assert rgb_mat.base_color == pytest.approx((1.0, 0.0, 0.0, 1.0))


def test_material_rejects_invalid_values(lf):
    with pytest.raises(ValueError, match="3 \\(RGB\\) or 4 \\(RGBA\\)"):
        lf.mesh.Material(base_color=(1.0, 1.0))
    with pytest.raises(ValueError, match="3 elements"):
        lf.mesh.Material(emissive=(1.0, 1.0))
    with pytest.raises(ValueError, match="metallic"):
        lf.mesh.Material(metallic=1.5)
    with pytest.raises(ValueError, match="roughness"):
        lf.mesh.Material(roughness=-0.1)
    with pytest.raises(ValueError, match="emissive"):
        lf.mesh.Material(emissive=(-1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="base_color"):
        lf.mesh.Material(base_color=(math.nan, 1.0, 1.0, 1.0))

    mat = lf.mesh.Material()
    with pytest.raises(ValueError, match="alpha_cutoff"):
        mat.alpha_cutoff = 2.0


def test_mesh_data_textures_uint8_and_float32_roundtrip(lf):
    md = _make_quad(lf)
    assert md.texture_count == 0

    rgb_u8 = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [128, 64, 32]]],
        dtype=np.uint8,
    )
    tid1 = md.add_texture(lf.Tensor.from_numpy(rgb_u8))
    assert tid1 == 1
    assert md.texture_count == 1
    assert np.array_equal(md.get_texture(tid1).numpy(), rgb_u8)

    # Float32 [H, W] grayscale clamps to [0, 1], converts NaN -> 0, expands to [H, W, 1]
    gray_f32 = np.array([[0.0, 0.5], [1.0, 2.0], [-0.5, np.nan]], dtype=np.float32)
    tid2 = md.add_texture(lf.Tensor.from_numpy(gray_f32))
    assert tid2 == 2
    expected_gray = np.array([[[0], [128]], [[255], [255]], [[0], [0]]], dtype=np.uint8)
    assert np.array_equal(md.get_texture(tid2).numpy(), expected_gray)

    # RGBA float32 on GPU (if available) or CPU
    rgba_f32 = lf.Tensor.ones([4, 4, 4], dtype="float32", device="cpu")
    tid3 = md.add_texture(rgba_f32)
    assert tid3 == 3
    out3 = md.get_texture(tid3).numpy()
    assert out3.shape == (4, 4, 4)
    assert np.all(out3 == 255)

    with pytest.raises(IndexError):
        md.get_texture(0)
    with pytest.raises(IndexError):
        md.get_texture(99)

    md.clear_textures()
    assert md.texture_count == 0


def test_mesh_data_texture_rejects_invalid_shapes_and_dtypes(lf):
    md = _make_quad(lf)
    with pytest.raises(ValueError):
        md.add_texture(lf.Tensor.zeros([4, 4, 5], dtype="uint8", device="cpu"))
    with pytest.raises(ValueError):
        md.add_texture(lf.Tensor.zeros([4], dtype="uint8", device="cpu"))
    with pytest.raises(ValueError):
        md.add_texture(lf.Tensor.zeros([4, 4, 3], dtype="int32", device="cpu"))
    with pytest.raises(ValueError):
        md.add_texture(lf.Tensor())


def test_mesh_data_materials_submeshes_and_tangents(lf):
    md = _make_quad(lf)
    assert not md.has_tangents
    md.compute_tangents()
    assert md.has_normals
    assert md.has_tangents
    tangents = md.tangents.numpy()
    assert tangents.shape == (4, 4)
    assert np.allclose(tangents[:, :3], [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(tangents[:, 3], 1.0)

    # Invalid tangent shape rejected, empty clears
    with pytest.raises(ValueError, match="tangents"):
        md.set_tangents(lf.Tensor.zeros([4, 3], dtype="float32", device="cpu"))
    md.set_tangents(lf.Tensor())
    assert not md.has_tangents

    m0 = md.add_material(lf.mesh.Material(name="m0", metallic=0.2, roughness=0.5))
    m1 = md.add_material(lf.mesh.Material(name="m1", metallic=0.9, roughness=0.1))
    assert (m0, m1) == (0, 1)
    assert md.material_count == 2
    assert [m.name for m in md.materials] == ["m0", "m1"]

    md.add_submesh(0, 3, m0)
    md.add_submesh(3, 3, m1)
    assert md.submesh_count == 2
    assert [(s.start_index, s.index_count, s.material_index) for s in md.submeshes] == [
        (0, 3, 0),
        (3, 3, 1),
    ]

    with pytest.raises(ValueError, match="multiple of 3"):
        md.add_submesh(0, 2, 0)
    with pytest.raises(ValueError, match="exceeds total index count"):
        md.add_submesh(3, 6, 0)
    with pytest.raises(ValueError, match="material_index"):
        md.add_submesh(0, 3, 5)

    md.clear_submeshes()
    md.clear_materials()
    assert md.submesh_count == 0
    assert md.material_count == 0
