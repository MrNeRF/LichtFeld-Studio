# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract checks for orthographic projection and depth selection across layers."""

from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read(rel_path: str) -> str:
    return (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")


def test_legacy_depth_filter_width_has_one_default_everywhere():
    binding = _read("src/python/lfs/py_selection.cpp")
    stub = _read("src/python/stubs/lichtfeld/selection.pyi")
    docs = _read("docs/plugins/api-reference.md")

    assert binding.count('nb::arg("frustum_half_width") = 50.0f') == 2
    signatures = re.findall(r"def set_depth_filter(?:_range)?\(.*\)", stub)
    assert len(signatures) == 2
    for signature in signatures:
        assert "frustum_half_width: float = 50.0" in signature
    assert "frustum_half_width=50)" in docs


def test_default_depth_filter_box_is_the_same_in_session_view_context_and_render_settings():
    # The selection tool reads exactly this box as "no range was ever set".
    chapters = _read("src/io/project/session_chapters.cpp")
    view_context = _read("src/visualizer/ipc/view_context.hpp")
    types = _read("src/visualizer/rendering/rendering_types.hpp")

    def numbers(pattern: str, source: str) -> list[float]:
        found = re.search(pattern, source)
        assert found, pattern
        return [float(value.strip().rstrip("f")) for value in found[1].split(",")]

    for bound in ("min", "max"):
        expected = numbers(rf"glm::vec3 depth_filter_{bound} =\s*glm::vec3\(([^)]*)\)", types)
        assert numbers(rf'"depth_filter_{bound}",\s*vec3\(([^)]*)\)', chapters) == expected
        assert numbers(rf"depth_filter_{bound}{{([^}}]*)}}", view_context) == expected


def test_ring_pick_only_sees_splats_inside_the_depth_filter():
    shader = _read("src/rendering/rasterizer/vulkan/shader/src/slang/selection_mask.slang")
    uniforms = _read("src/rendering/rasterizer/vulkan/src/gs_renderer.h")
    pipeline = _read("src/rendering/rasterizer/vulkan/src/gs_pipeline.cpp")
    renderer = _read("src/visualizer/rendering/vksplat_viewport_renderer.cpp")
    service = _read("src/visualizer/selection/selection_service.cpp")

    # Both the shape mask and the nearest-ring reduction reject splats outside the volume.
    assert shader.count("inside_view_volume(") == 3
    assert "uint view_volume_enabled;" in shader
    assert "layout(binding=4) StructuredBuffer<float4> model_transforms;" in shader
    assert "uint volume_base = uniforms.num_model_transforms * 4u;" in shader
    for offset, field in ((0, "row0"), (1, "row1"), (2, "row2"), (3, "volume_min"), (4, "volume_max")):
        assert f"float4 {field} = model_transforms[volume_base + {offset}u];" in shader
    assert "uint32_t view_volume_enabled;" in uniforms
    assert "static_assert(sizeof(VulkanGSSelectionMaskUniforms) == 176);" in uniforms
    assert "static_assert(sizeof(VulkanGSSelectionMaskUniforms) <= sizeof(VulkanGSRendererUniforms));" in uniforms
    assert "validateVksplatPushConstantLimit(" in pipeline
    assert "view_volume" in renderer
    # The depth window of a view is part of the eligibility mask. Passive hover, the stroke and
    # the command pick all build that mask from the filters of their caller.
    assert "return !filters.depth_filter || applyDepthFilter(selection, projection_context);" in service
    assert "if (!applyFilters(eligibility, filters, node_mask, projection_context))" in service
    assert len(re.findall(r"\bringEligibilityMask\(", service)) >= 5
    assert "HOOK (depth-range eligibility)" not in shader


def test_python_projection_switch_keeps_the_framing():
    module = _read("src/python/lfs/module.cpp")
    gallery = _read("src/python/lfs_plugins/gallery_view.py")

    assert re.search(r"->setOrthographic\(ortho, viewer->getViewport\(\)", module)
    # Leaving orthographic projection moves the camera, so a restored view applies the
    # projection before the pose.
    restore = gallery[gallery.index("def restore_view") :]
    assert restore.index("set_orthographic(") < restore.index("set_camera(")


def test_raster_sized_orthographic_projections_rescale_the_stored_zoom():
    # The stored zoom is on-screen pixels per world unit. Every projection sized to a
    # render target converts it in one place.
    viewport = _read("src/visualizer/internal/viewport.hpp")
    assert "float rasterOrthoScale(" in viewport
    assert viewport.count("orthoScaleForRasterHeight(") == 1
    for rel_path in (
        "src/visualizer/tools/point_pick_overlay.cpp",
        "src/visualizer/operator/ops/crop_polygon_ops.cpp",
    ):
        assert "renderOrthoScale(settings.ortho_scale)" in _read(rel_path), rel_path
    # Surface picking consumes the exact frame metadata resolved with the sampled
    # artifact, so it must not reconstruct the raster scale from live settings.
    assert "renderOrthoScale(settings.ortho_scale)" not in _read("src/python/lfs/py_selection.cpp")
    for rel_path in (
        "src/visualizer/gui/gui_manager.cpp",
        "src/visualizer/gui/sequencer_ui_manager.cpp",
        "src/visualizer/selection/selection_service.cpp",
        "src/visualizer/input/input_controller.cpp",
        "src/visualizer/rendering/render_pass.hpp",
    ):
        source = _read(rel_path)
        assert "rasterOrthoScale(" in source, rel_path
        assert "effectiveOrthoScale(settings.ortho_scale),\n" not in source, rel_path


def test_point_cloud_orthographic_radius_uses_pixels_per_world_unit():
    raster = _read("src/rendering/rasterizer/cuda/point_cloud_raster.cu")
    vertex = _read("src/visualizer/rendering/resources/viewport/point_cloud.vert")

    assert "params.camera_height) / fmaxf(params.ortho_scale" not in raster
    assert "radius_f = voxel * pixels_per_world * 0.5f;" in raster
    assert "voxel * pixels_per_world * 0.5" in vertex


def test_home_view_persists_its_orthographic_extent():
    header = _read("src/visualizer/project/session_state.hpp")
    source = _read("src/visualizer/project/session_state.cpp")

    assert "std::optional<float> home_ortho_extent_world;" in header
    assert '"home_ortho_extent_world"' in source
    assert "kHomeOrthoExtentKey" not in source


def test_overlays_and_depth_shaders_do_not_use_zero_sentinels_or_negative_ndc_clamp():
    shape_frag = _read("src/visualizer/rendering/resources/viewport/shape_overlay.frag")
    tex_frag = _read("src/visualizer/rendering/resources/viewport/textured_overlay.frag")
    depth_blit = _read("src/visualizer/rendering/resources/viewport/depth_blit.frag")
    compose = _read("src/visualizer/rendering/resources/viewport/vksplat_compose.comp")
    grid_frag = _read("src/visualizer/rendering/resources/viewport/grid.frag")
    gui_manager = _read("src/visualizer/gui/gui_manager.cpp")
    depth_controls = _read("src/python/lfs_plugins/depth_view_controls.py")

    assert "ViewDepth != 0.0" not in shape_frag
    assert "ViewDepth.y > 0.5" in shape_frag
    assert "ViewDepth != 0.0" not in tex_frag
    assert "ViewDepth.y > 0.5" in tex_frag
    assert "clamp(ndc, 0.0, 1.0)" not in depth_blit
    assert "normalizedDepth(float depth, float lo, float hi, bool orthographic)" in compose
    assert "if (!orthographic && n < 0.0)" in grid_frag
    assert "showsDepthFilterCamera(" not in gui_manager
    assert "def _depth_near_floor():" in depth_controls


def test_rgbd_export_and_custom_far_clip_contracts():
    py_rendering = _read("src/python/lfs/py_rendering.cpp")
    rm_viewport = _read("src/visualizer/rendering/rendering_manager_viewport.cpp")

    assert "renderPreviewImageAndDepth(" in py_rendering
    assert "orthographic_override" in py_rendering
    assert "ortho_scale_override" in py_rendering
    assert "reference_height" in py_rendering

    assert "isValidRasterOrthoScale(*ortho_scale_override)" in rm_viewport
    assert "request.require_exact_depth = true;" in rm_viewport
    assert "panelHasExactCachedDepth(panel)" in rm_viewport


def test_exact_transform_indices_clip_interval_and_export_scale_contracts():
    rm_viewport = _read("src/visualizer/rendering/rendering_manager_viewport.cpp")
    sel_service = _read("src/visualizer/selection/selection_service.cpp")
    sel_ops = _read("src/rendering/selection_mask_ops.cpp")
    vksplat = _read("src/visualizer/rendering/vksplat_viewport_renderer.cpp")
    overlay_params = _read("src/visualizer/rendering/scene_overlay_params.cpp")
    slang = "src/rendering/rasterizer/vulkan/shader/src/slang/"

    # A sparse slot mask is sized from the combined splat slots, and a transform index per
    # splat is required wherever nodes differ.
    assert "const auto combined_slots = scene.getCombinedSplatNodeSlots();" in rm_viewport
    assert "scene_state.transform_indices->numel() == model->size()" in rm_viewport
    assert "validateSelectionTransformMapping(scene_state)" in sel_service
    assert "hasExactTransformIndices(request.scene.transform_indices, num_splats)" in vksplat
    assert re.search(r"transform_indices(?:->|\.)numel\(\) [!=]= ", sel_ops)
    # The signed near and far clip interval reaches projection, culling and selection.
    assert "effectiveNearPlane(" in overlay_params
    assert "effectiveFarPlane(" in overlay_params
    assert "splat_depth_in_clip_range(" in _read(slang + "vertex_shader.slang")
    assert "overlay_params[OVERLAY_PARAM_VISIBILITY_FLAGS]" in _read(slang + "cull_splats.slang")
    selection = _read(slang + "selection_mask.slang")
    assert "selection_depth_in_clip_range(" in selection
    assert "(uniforms.view_volume_enabled & 2u) != 0u" in selection
    assert "(*model_transforms_cpu)[volume_base + 15u] = clip_near + eye_setback;" in vksplat
    assert "(*model_transforms_cpu)[volume_base + 19u] = clip_far + eye_setback;" in vksplat
    # Point-cloud export keeps an orthographic scale below the interactive minimum.
    assert "pc_request.frame_view.ortho_scale = *exported_ortho_scale;" in rm_viewport
    assert "preview_settings.ortho_scale = *ortho_scale;" not in rm_viewport
