# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract checks for orthographic projection and depth selection across layers."""

from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read(rel_path: str) -> str:
    return (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")


def test_depth_filter_api_defaults_to_the_whole_viewport():
    binding = _read("src/python/lfs/py_selection.cpp")
    stub = _read("src/python/stubs/lichtfeld/selection.pyi")
    docs = _read("docs/plugins/api-reference.md")

    assert binding.count('nb::arg("frustum_half_width") = 0.0f') == 2
    for signature in re.findall(r"def set_depth_filter(?:_range)?\(.*\)", stub):
        assert "frustum_half_width: float = 0.0" in signature
    assert len(re.findall(r"def set_depth_filter(?:_range)?\(", stub)) == 2
    assert "frustum_half_width=0)" in docs
    assert "frustum_half_width=50" not in docs


def test_python_depth_filter_fallback_builds_a_negative_z_box():
    binding = _read("src/python/lfs/py_selection.cpp")
    types = _read("src/visualizer/rendering/rendering_types.hpp")

    # Python, SelectionTool, and session restore all derive the -Z filter volume from one helper.
    assert "vis::makeDepthFilterVolume(" in binding
    assert "vis::depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max)" in binding
    assert ".box_min = glm::vec3(-half_extents, -range.depth_far)" in types
    assert ".box_max = glm::vec3(half_extents, -range.depth_near)" in types
    assert "glm::vec2(kDepthFilterUnboundedExtent)" in types
    assert "clampDepthFilterRange(depth_near, depth_far, orthographic)" in types


def test_session_default_depth_filter_matches_the_render_settings_default():
    chapters = _read("src/io/project/session_chapters.cpp")
    types = _read("src/visualizer/rendering/rendering_types.hpp")

    compact = re.sub(r"\s+", "", chapters)
    assert '{"depth_filter_min",vec3(-1.0e9,-1.0e9,-6.0)}' in compact
    assert '{"depth_filter_max",vec3(1.0e9,1.0e9,0.0)}' in compact
    assert "kDepthFilterUnboundedExtent = 1.0e9f" in types
    assert "kDefaultDepthFilterFar = 6.0f" in types
    assert "glm::vec3(kDepthFilterUnboundedExtent, kDepthFilterUnboundedExtent, 0.0f)" in types


def test_no_finite_frustum_default_is_left_anywhere():
    for path in (PROJECT_ROOT / "src").rglob("*"):
        if path.suffix not in {".cpp", ".hpp", ".h", ".cu", ".cuh", ".py", ".pyi", ".slang"}:
            continue
        assert "DEFAULT_FRUSTUM_HALF_WIDTH" not in path.read_text(encoding="utf-8", errors="ignore"), path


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
    assert "request.view_volume" in renderer
    # Passive hover, the stroke and the command pick all pass the filter of their caller.
    assert service.count("depthFilterVolume(filters, settings)") >= 2
    assert "HOOK (depth-range eligibility)" not in shader


def test_python_projection_switch_keeps_the_framing():
    module = _read("src/python/lfs/module.cpp")
    gallery = _read("src/python/lfs_plugins/gallery_view.py")

    assert "rm->setOrthographic(ortho, viewer->getViewport());" in module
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
    python_selection = _read("src/python/lfs/py_selection.cpp")
    assert "panel->sampling_frame->unprojectRasterPixel(" in python_selection
    assert "renderOrthoScale(settings.ortho_scale)" not in python_selection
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
    raster = _read("src/rendering/point_cloud_raster.cu")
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
    assert "resolveDepthFilterGuideOwnerIndex(" in gui_manager
    assert "def _depth_near_floor():" in depth_controls


def test_rgbd_export_panel_layout_and_custom_far_clip_contracts():
    py_rendering = _read("src/python/lfs/py_rendering.cpp")
    py_selection = _read("src/python/lfs/py_selection.cpp")
    rm_viewport = _read("src/visualizer/rendering/rendering_manager_viewport.cpp")
    rm_vulkan = _read("src/visualizer/rendering/rendering_manager_vulkan.cpp")

    assert "renderPreviewImageAndDepth(" in py_rendering
    assert "orthographic_override" in py_rendering
    assert "ortho_scale_override" in py_rendering
    assert "reference_height" in py_rendering

    assert "resolveDepthFilterBoxLayout(" in py_selection
    assert "get_view_info_for_panel(filter_panel)" in py_selection

    assert "isValidRasterOrthoScale(*ortho_scale_override)" in rm_viewport
    assert "request.require_exact_depth = true;" in rm_viewport
    assert "panelHasExactCachedDepth(panel)" in rm_viewport

    assert "target.far_plane = lfs::rendering::effectiveFarPlane(far_plane);" in rm_vulkan
    assert re.search(
        r"makeSplitMetadata\(\s*lfs::rendering::FrameMetadata\{\},\s*compare_panel\.metadata",
        rm_vulkan,
    )


def test_round3_sparse_slots_independent_ray_scope_far_clip_and_pc_export_contracts():
    rm_vulkan = _read("src/visualizer/rendering/rendering_manager_vulkan.cpp")
    rm_viewport = _read("src/visualizer/rendering/rendering_manager_viewport.cpp")
    sel_service = _read("src/visualizer/selection/selection_service.cpp")
    sel_ops = _read("src/rendering/selection_ops.cu")
    vksplat = _read("src/visualizer/rendering/vksplat_viewport_renderer.cpp")
    vert_slang = _read("src/rendering/rasterizer/vulkan/shader/src/slang/vertex_shader.slang")
    cull_slang = _read("src/rendering/rasterizer/vulkan/shader/src/slang/cull_splats.slang")
    sel_slang = _read("src/rendering/rasterizer/vulkan/shader/src/slang/selection_mask.slang")

    # P0-1a: sparse slot mask sized from combined splat slots.
    assert "const auto combined_slots = scene.getCombinedSplatNodeSlots();" in rm_vulkan
    # P0-1b: independent panel ray-pick scope + projection fallback carries context.panel.
    assert "RenderingManager::resolvePanelRayPickScope(" in rm_vulkan
    assert "buildSelectionRenderState(*scene_manager_, false, context.panel)" in sel_service
    # P1-3: exact transform-index equality across host validation, service, VkSplat, and CUDA kernel.
    assert "scene_state.transform_indices->numel() == model->size()" in rm_vulkan
    assert "hasExactTransformIndices(request.scene.transform_indices, num_splats)" in vksplat
    assert "transform_indices->numel() == selection.numel()" in sel_service
    assert "transform_indices.numel() != static_cast<std::size_t>(n)" in sel_ops
    # P1-4: Gaussian signed near/far clip interval propagated into projection, cull, and selection shaders.
    assert "splat_depth_in_clip_range(" in vert_slang
    assert "overlay_params[OVERLAY_PARAM_VISIBILITY_FLAGS]" in cull_slang
    assert "selection_depth_in_clip_range(" in sel_slang
    assert "(uniforms.view_volume_enabled & 2u) != 0u" in sel_slang
    assert "(*model_transforms_cpu)[volume_base + 15u] = clip_near + eye_setback;" in vksplat
    assert "(*model_transforms_cpu)[volume_base + 19u] = clip_far + eye_setback;" in vksplat
    # P1-6: point-cloud export preserves sub-minimum raster ortho scale without routing via preview_settings.
    assert "pc_request.frame_view.ortho_scale = *exported_ortho_scale;" in rm_viewport
    assert "preview_settings.ortho_scale = *ortho_scale;" not in rm_viewport
