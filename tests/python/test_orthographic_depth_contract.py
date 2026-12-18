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

    # The filter frame looks down -Z like the camera: a depth range runs from -far to -near.
    assert "settings.depth_filter_min = glm::vec3(-half_extents, -range.depth_far);" in binding
    assert "settings.depth_filter_max = glm::vec3(half_extents, -range.depth_near);" in binding
    assert "glm::vec2(vis::kDepthFilterUnboundedExtent)" in binding
    assert "vis::clampDepthFilterRange(depth_near, depth_far, settings.orthographic)" in binding
    assert "vis::depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max)" in binding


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
    for field in ("view_volume_row0", "view_volume_row1", "view_volume_row2", "view_volume_min", "view_volume_max"):
        assert f"float4 {field};" in shader
    assert "uint32_t view_volume_enabled;" in uniforms
    assert "static_assert(sizeof(VulkanGSSelectionMaskUniforms) == 256);" in uniforms
    assert "sizeof(VulkanGSSelectionMaskUniforms)" in pipeline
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
        "src/python/lfs/py_selection.cpp",
    ):
        assert "renderOrthoScale(settings.ortho_scale)" in _read(rel_path), rel_path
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
