# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Fetch libvterm for terminal emulation
include(${CMAKE_SOURCE_DIR}/cmake/FetchLibvterm.cmake)
include(${CMAKE_SOURCE_DIR}/cmake/CompileShaders.cmake)

# SHARED on Windows and macOS to avoid singleton duplication across module
# boundaries, or when checking the Windows DLL export boundary on Linux.
if(WIN32 OR APPLE OR LFS_HIDDEN_SYMBOLS)
    set(LFS_VIS_LIB_TYPE SHARED)
else()
    set(LFS_VIS_LIB_TYPE STATIC)
endif()

# OpenXR VR viewing draws its eyes with vksplat. macOS has no OpenXR runtime, and
# the loader's -fno-rtti typeinfo copies would break std::exception catches here.
if(LFS_VKSPLAT_VIEWPORT_BUILD AND NOT APPLE)
    set(LFS_OPENXR_BUILD ON)
else()
    set(LFS_OPENXR_BUILD OFF)
endif()

add_library(lfs_visualizer ${LFS_VIS_LIB_TYPE}
        # Core
        visualizer.cpp
        visualizer_impl.cpp
        app_store.cpp
        core/main_loop.cpp
        core/frame_state_machine.cpp
        core/data_loading_service.cpp
        core/editor_context.cpp
        core/job_registry.cpp
        core/parameter_manager.cpp
        core/services.cpp
        $<$<BOOL:${LFS_OPENXR_BUILD}>:vr/openxr_service.cpp>
        vr/openxr_runtimes.cpp
        $<$<BOOL:${LFS_OPENXR_BUILD}>:vr/vr_hand_renderer.cpp>
        $<$<BOOL:${LFS_OPENXR_BUILD}>:vr/vr_tracked_hands.cpp>
        $<$<NOT:$<BOOL:${LFS_OPENXR_BUILD}>>:vr/openxr_service_unavailable.cpp>

        # Geometry node modifiers
        nodes/modifier_manager.cpp
        nodes/node_templates.cpp
        nodes/node_animation.cpp
        nodes/modifier_manager_animation.cpp
        nodes/camera_nodes.cpp
        nodes/viewport_coordinates.cpp
        nodes/modifier_manager_evaluation.cpp
        nodes/modifier_evaluation_worker.cpp

        # Project session chapters
        project/session_state.cpp
        project/project_lifecycle.cpp

        # Window management
        window/window_manager.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:window/vulkan_graphics_context.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/viewport_reference_renderer.cpp>
        $<$<NOT:$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>>:rendering/viewport_tensor_renderer.cpp>
        $<$<BOOL:${LFS_TENSOR_METAL}>:rendering/viewport_tensor_meshes.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:window/vulkan_context.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:window/vulkan_image_barrier_tracker.cpp>
        window/gpu_object_census.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:window/vulkan_loader_probe.cpp>

        # Rendering
        rendering/camera_interaction_service.cpp
        rendering/gt_comparison_source.cpp
        rendering/mesh_export.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/output_image_pool.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/mesh_offscreen_renderer.cpp>
        $<$<NOT:$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>>:rendering/mesh_offscreen_renderer_tensor.cpp>
        rendering/viewer_splat_tensor_allocator.cpp
        $<$<NOT:$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>>:rendering/graphics_external_tensor_unavailable.cpp>
        rendering/rendering_manager.cpp
        rendering/rendering_manager_events.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/rendering_manager_vulkan.cpp>
        $<$<NOT:$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>>:rendering/rendering_manager_tensor.cpp>
        rendering/rendering_manager_split_view.cpp
        rendering/rendering_manager_lod.cpp
        rendering/display_tensors.cpp
        rendering/rendering_manager_viewport.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/scene_upscaler_plugin.cpp>
        $<$<NOT:$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>>:rendering/scene_upscaler_plugin_unavailable.cpp>
        rendering/scene_upscaler_registry.cpp
        rendering/scene_temporal_coordinator.cpp
        rendering/scene_temporal_frame_setup.cpp
        rendering/scene_temporal_plan.cpp
        rendering/scene_temporal_resolve.cpp
        rendering/temporal_frame_tracker.cpp
        $<$<BOOL:${LFS_TENSOR_METAL}>:rendering/tensor_scene_temporal_pipeline.cpp>
        rendering/lod_page_cache.cpp
        rendering/lod_upload_engine.cpp
        rendering/spark_lod_controller.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/split_capture_compositor.cpp>
        rendering/split_view_service.cpp
        rendering/viewport_artifact_service.cpp
        rendering/viewport_frame_lifecycle_service.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/viewport_interop_service.cpp>
        rendering/viewport_appearance_correction.cpp
        rendering/appearance_tensor_model.cpp
        rendering/viewport_request_builder.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_image_uploader.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/shared_viewport_gpu_assets.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_viewport_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_camera_effects_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_mesh_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_motion_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_plugin_depth_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_plugin_pipeline_contract.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_plugin_pipeline.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_depth_history_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_temporal_resolve_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_temporal_pipeline_contract.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_scene_temporal_pipeline.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_environment_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_depth_blit_pass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/passes/vulkan_split_view_pass.cpp>
        rendering/framerate_controller.cpp

        # Screen: areas, layout and editors
        screen/screen_layout.cpp
        screen/editor_type.cpp
        screen/screen.cpp
        screen/view3d_space.cpp
        screen/area_gestures.cpp
        screen/screen_service.cpp

        # User shader effects; they compile and draw only where the vksplat
        # viewport rasterizer is built.
        shaders/shader_api.cpp
        shaders/shader_service.cpp
        $<$<BOOL:${LFS_VKSPLAT_VIEWPORT_BUILD}>:shaders/slang_compiler.cpp>
        $<$<NOT:$<BOOL:${LFS_VKSPLAT_VIEWPORT_BUILD}>>:shaders/slang_compiler_unavailable.cpp>

        # Preferences and theme system
        preferences.cpp
        theme/theme.cpp

        # GUI system
        gui/gui_manager.cpp
        $<$<BOOL:${LFS_TENSOR_METAL}>:gui/rmlui/tensor_frosted_glass.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:gui/vulkan_ui_texture.cpp>
        $<$<NOT:$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>>:gui/tensor_ui_texture.cpp>
        gui/global_context_menu.cpp
        gui/gizmo_manager.cpp
        gui/pie_menu.cpp
        gui/panel_registry.cpp
        gui/native_panels.cpp
        gui/layout_state.cpp
        gui/screen_host.cpp
        gui/area_editors.cpp
        gui/node_canvas_interaction.cpp
        gui/node_canvas_layout.cpp
        gui/node_canvas_routing.cpp
        gui/async_task_manager.cpp
        # SAM2.1 assisted masking runs on CUDA streams; other builds report it as unsupported.
        $<$<BOOL:${LFS_HAS_CUDA}>:gui/assisted_masking.cpp>
        $<$<NOT:$<BOOL:${LFS_HAS_CUDA}>>:gui/assisted_masking_unsupported.cpp>
        gui/gallery_scene_publication.cpp
        gui/bounds_gizmo.cpp
        gui/rotation_gizmo.cpp
        gui/scale_gizmo.cpp
        gui/translation_gizmo.cpp
        gui/video_export_utils.cpp
        gui/startup_overlay.cpp
        gui/rml_menu_bar.cpp

        gui/rml_shell_frame.cpp
        gui/rml_viewport_overlay.cpp
        gui/vram_hud_overlay.cpp
        gui/perf_sampler.cpp
        gui/rml_status_bar.cpp
        gui/status_bar_mining.cpp
        gui/status_bar_tessle.cpp
        gui/status_bar_progress.cpp
        gui/gpu_memory_query.cpp
        gui/line_renderer.cpp
        gui/film_strip_renderer.cpp
        gui/sequencer_ui_manager.cpp
        gui/rml_modal_overlay.cpp
        gui/rml_template_browser.cpp
        gui/rml_progress_overlay.cpp
        gui/rml_toast_overlay.cpp
        gui/gui_error_consumer.cpp
        gui/error_event_bridge.cpp
        gui/rml_sequencer_overlay.cpp
        gui/keyframe_scene_sync.cpp
        gui/gizmo_transform.cpp
        gui/selection_cursor.cpp
        gui/html_viewer_export.cpp
        gui/scene_panel_native.cpp
        gui/ui_widgets.cpp
        gui_capabilities.cpp
        gui/panels/windows_console_utils.cpp
        gui/panels/tools_panel.cpp
        gui/panels/python_console_panel.cpp
        gui/panels/python_scripts_panel.cpp
        gui/editor/python_lsp_client.cpp
        gui/editor/python_editor.cpp
        gui/editor/zep_rml_display.cpp
        gui/editor/stdio_process.cpp

        # Terminal emulator
        gui/terminal/pty_process.cpp
        gui/terminal/terminal_widget.cpp
        gui/windows/video_extractor_dialog.cpp
        gui/video_widget_factory.cpp

        # Scene management
        scene/apriltag_calibration.cpp
        scene/scene_manager.cpp
        scene/point_cloud_updates.cpp
        scene/point_cloud_merge.cpp
        scene/selection_state.cpp
        scene/splat_tile_streamer.cpp
        # Live SLAM runs on CUDA; other builds report it as unavailable.
        $<$<BOOL:${LFS_HAS_CUDA}>:scene/slam_live_visuals_cuda.cu>
        scene/slam_scene_publisher.cpp
        $<$<NOT:$<BOOL:${LFS_HAS_CUDA}>>:scene/slam_live_visuals_unsupported.cpp>
        scene/slam_viewport_overlay.cpp
        scene/viewer_splat_quantize.cpp
        scene/ply_sequence_player.cpp

        # Input handling
        input/input_controller.cpp
        input/gamepad_service.cpp
        input/input_router.cpp
        input/input_bindings.cpp
        input/injected_pointer.cpp
        input/sdl_key_mapping.cpp

        # Training integration
        core/training_state.cpp
        project/training_session_state.cpp
        training/auto_schedule_policy.cpp
        $<$<BOOL:${LFS_BUILD_TRAINER}>:training/training_manager.cpp>
        $<$<NOT:$<BOOL:${LFS_BUILD_TRAINER}>>:project/training_session_presenter.cpp>

        # Tools
        tools/selection_tool.cpp
        tools/point_pick_overlay.cpp
        tools/align_tool.cpp
        tools/scale_distance_tool.cpp
        tools/unified_tool_registry.cpp
        tools/builtin_tools.cpp

        # Icon cache
        gui/icon_cache.cpp

        # Selection system
        selection/selection_service.cpp

        # Sequencer (camera animation)
        sequencer/sequencer_controller.cpp
        sequencer/rml_sequencer_panel.cpp
        sequencer/rml_sequencer_panel_timeline.cpp
        sequencer/rml_sequencer_panel_timeline_input.cpp

        # Operator system (Blender-style)
        operator/operator_context.cpp
        operator/operator_id.cpp
        operator/operator_registry.cpp
        operator/ops/point_pick_operator.cpp
        operator/ops/align_ops.cpp
        operator/ops/depth_window_ops.cpp
        operator/ops/model_alignment_ops.cpp
        operator/ops/scale_distance_ops.cpp
        operator/ops/crop_polygon_ops.cpp
        operator/ops/edit_ops.cpp
        operator/ops/scene_ops.cpp
        operator/ops/selection_ops.cpp
        operator/ops/transform_ops.cpp

        # Compositional operations system
        operation/undo_entry.cpp
        operation/depth_window_undo_entry.cpp
        operation/undo_history.cpp
        operation/pipeline.cpp
        operation/ops/select_ops.cpp
        operation/ops/edit_ops.cpp
        operation/ops/transform_ops.cpp

        # Python hook invoker (DLL boundary singleton)
        ${CMAKE_SOURCE_DIR}/src/python/ui_hooks.cpp

        # View/render bridge for plugin capabilities
        ipc/view_context.cpp

        gui/panels/menu_bar.cpp
        gui/panels/menu_bar.hpp
        gui/utils/native_file_dialog.cpp
        gui/utils/native_file_drag.cpp
        gui/utils/native_file_drag_wayland.cpp
        gui/utils/splat_transfer.cpp
        gui/utils/splat_export_request.cpp
        gui/utils/drag_drop_native.cpp
        gui/utils/file_association.cpp

        # RmlUI integration
        gui/rmlui/rmlui_system_interface.cpp
        gui/rmlui/rml_text_input_handler.cpp
        gui/rmlui/rmlui_manager.cpp
        gui/rmlui/rml_document_utils.cpp
        gui/rmlui/rml_panel_host.cpp
        gui/rmlui/rml_theme.cpp
        gui/rmlui/rml_tooltip.cpp
        gui/rmlui/elements/panorama_preview_element.cpp
        gui/rmlui/elements/chromaticity_element.cpp
        gui/rmlui/elements/color_picker_element.cpp
        gui/rmlui/elements/colour_offset_element.cpp
        gui/rmlui/elements/node_curve_element.cpp
        gui/rmlui/elements/crf_curve_element.cpp
        gui/rmlui/elements/loss_graph_element.cpp
        gui/rmlui/elements/node_canvas_element.cpp
        gui/rmlui/elements/node_canvas_widgets.cpp
        gui/rmlui/elements/node_canvas_fields.cpp
        gui/rmlui/elements/node_canvas_dom.cpp
        gui/rmlui/elements/node_canvas_status.cpp
        gui/rmlui/elements/node_canvas_menu.cpp
        gui/rmlui/elements/node_canvas_help.cpp
        gui/rmlui/elements/vram_timeline_element.cpp
        gui/rmlui/elements/python_editor_element.cpp
        gui/rmlui/elements/scene_graph_element.cpp
        gui/rmlui/elements/terminal_element.cpp
)

# Trainer seam only: the rest of the visualizer cannot include private tensor headers.
set_property(SOURCE training/training_manager.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS LFS_TENSOR_PRIVATE_ACCESS)

# Set include directories
target_include_directories(lfs_visualizer
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/external
        ${CMAKE_SOURCE_DIR}/external/httplib
)

if(LFS_OPENXR_BUILD)
    find_package(OpenXR CONFIG REQUIRED)
endif()

target_link_libraries(lfs_visualizer
        PUBLIC
        lfs_preprocessing
        PRIVATE
        lfs_core
        lfs_diagnostics
        lfs_video
        lfs_geometry
        lfs_io
        lfs_slam_core
        $<$<BOOL:${LFS_HAS_CUDA}>:lfs_slam_gpu>
        lfs_rendering_tensor
        $<$<BOOL:${LFS_BUILD_TRAINER}>:lfs_training>
        lfs_python_runtime
        lfs_python_utils
        lfs_sequencer
        SDL3::SDL3
        Zep::Zep
        glm::glm
        TBB::tbb
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        OpenSSL::SSL
        OpenSSL::Crypto
        $<$<BOOL:${LFS_HAS_CUDA}>:CUDA::cudart>
        Freetype::Freetype
        nfd::nfd
        vterm
        fmt::fmt
        $<$<BOOL:${LFS_OPENXR_BUILD}>:OpenXR::openxr_loader>
)

# Linux folder pickers bypass NFD and call GTK directly so they can return
# the currently-open folder rather than the highlighted child. Set up by
# cmake/SetupNativeFileDialog.cmake.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET PkgConfig::LFS_GTK3)
    target_link_libraries(lfs_visualizer PRIVATE PkgConfig::LFS_GTK3)
    pkg_check_modules(LFS_DRAG_WAYLAND REQUIRED IMPORTED_TARGET wayland-client)
    target_link_libraries(lfs_visualizer PRIVATE PkgConfig::LFS_DRAG_WAYLAND)
    target_compile_definitions(lfs_visualizer PRIVATE LFS_HAS_WAYLAND_DRAG=1)
endif()

target_sources(lfs_visualizer
        PRIVATE
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:gui/rmlui/rmlui_vk_backend.cpp>
        $<$<NOT:$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>>:gui/rmlui/rmlui_tensor_backend.cpp>
        gui/rmlui/rml_image_file.cpp
        gui/rmlui/rml_preview_texture.cpp
        rendering/scene_renderer.cpp
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/vksplat_input_packer.cpp>
        $<$<BOOL:${LFS_GRAPHICS_VULKAN_BUILD}>:rendering/vulkan_external_tensor.cpp>
        rendering/scene_overlay_params.cpp)
if(NOT LFS_TENSOR_METAL)
    target_sources(lfs_visualizer PRIVATE
        rendering/vksplat_viewport_renderer.cpp rendering/stochastic_viewport.cpp rendering/point_cloud_vulkan_renderer.cpp
        rendering/vulkan_scene_renderer.cpp)
endif()

if(LFS_GRAPHICS_VULKAN_BUILD)
    set(glslang_DIR "${CMAKE_BINARY_DIR}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}/share/glslang"
        CACHE PATH "Path to vcpkg-installed glslang config" FORCE)
    find_package(glslang CONFIG REQUIRED)

    add_executable(lfs_shader_compiler EXCLUDE_FROM_ALL tools/shader_compiler.cpp)
    target_compile_features(lfs_shader_compiler PRIVATE cxx_std_23)
    target_include_directories(lfs_shader_compiler PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/src/core/include)
    target_link_libraries(lfs_shader_compiler PRIVATE glslang::glslang glslang::SPIRV
        glslang::glslang-default-resource-limits)
endif()

set(LFS_VIEWPORT_SHADER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rendering/resources/viewport")
set(LFS_VIEWPORT_SHADER_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders/viewport")
set(LFS_EQUIRECT_PROJECTION_SHADER "${CMAKE_SOURCE_DIR}/src/rendering/rasterizer/vulkan/shader/src/slang/equirect_projection.inc")
target_include_directories(lfs_visualizer PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders")
if(LFS_GRAPHICS_VULKAN_BUILD)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/screen_quad.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/screen_quad.vert.spv.h" kScreenQuadVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/scene.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/scene.frag.spv.h" kSceneFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/scene_spatial.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/scene_spatial.frag.spv.h" kSceneSpatialFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/camera_dof.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/camera_dof.frag.spv.h" kCameraDofFragSpv
    "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/camera_optics.glsl")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/camera_dof.comp" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/camera_dof.comp.spv.h" kCameraDofCompSpv
    "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/camera_optics.glsl")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/camera_dof_resolve.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/camera_dof_resolve.frag.spv.h" kCameraDofResolveFragSpv
    "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/camera_optics.glsl")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/grid.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/grid.vert.spv.h" kGridVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/grid.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/grid.frag.spv.h" kGridFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/overlay.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/overlay.vert.spv.h" kOverlayVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/overlay.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/overlay.frag.spv.h" kOverlayFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/shape_overlay.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/shape_overlay.vert.spv.h" kShapeOverlayVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/shape_overlay.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/shape_overlay.frag.spv.h" kShapeOverlayFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/textured_overlay.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/textured_overlay.vert.spv.h" kTexturedOverlayVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/textured_overlay.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/textured_overlay.frag.spv.h" kTexturedOverlayFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/pivot.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/pivot.vert.spv.h" kPivotVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/pivot.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/pivot.frag.spv.h" kPivotFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/frustum.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/frustum.vert.spv.h" kFrustumVertSpv "${LFS_EQUIRECT_PROJECTION_SHADER}")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/mesh.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/mesh.vert.spv.h" kMeshVertSpv "${LFS_EQUIRECT_PROJECTION_SHADER}")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/mesh.geom" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/mesh.geom.spv.h" kMeshGeomSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/mesh.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/mesh.frag.spv.h" kMeshFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/collision_overlay.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/collision_overlay.vert.spv.h" kCollisionOverlayVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/collision_overlay.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/collision_overlay.frag.spv.h" kCollisionOverlayFragSpv "${LFS_EQUIRECT_PROJECTION_SHADER}")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/mesh_shadow.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/mesh_shadow.vert.spv.h" kMeshShadowVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/mesh_shadow.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/mesh_shadow.frag.spv.h" kMeshShadowFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/mesh_wireframe.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/mesh_wireframe.vert.spv.h" kMeshWireframeVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/mesh_wireframe.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/mesh_wireframe.frag.spv.h" kMeshWireframeFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/environment.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/environment.frag.spv.h" kEnvironmentFragSpv "${LFS_EQUIRECT_PROJECTION_SHADER}")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/depth_blit.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/depth_blit.frag.spv.h" kDepthBlitFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/split_view.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/split_view.frag.spv.h" kSplitViewFragSpv
    "${CMAKE_SOURCE_DIR}/src/rendering/rasterizer/vulkan/shader/src/slang/gt_loss_heatmap.inc")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/vksplat_compose.comp" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/vksplat_compose.comp.spv.h" kVkSplatComposeCompSpv
    "${CMAKE_SOURCE_DIR}/src/rendering/rasterizer/slang/display_color.inc")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/scene_motion_reproject.comp" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/scene_motion_reproject.comp.spv.h" kSceneMotionReprojectCompSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/scene_plugin_depth.comp" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/scene_plugin_depth.comp.spv.h" kScenePluginDepthCompSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/scene_temporal_resolve.comp" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/scene_temporal_resolve.comp.spv.h" kSceneTemporalResolveCompSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/scene_depth_history.comp" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/scene_depth_history.comp.spv.h" kSceneDepthHistoryCompSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/point_cloud.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/point_cloud.vert.spv.h" kPointCloudVertSpv "${LFS_EQUIRECT_PROJECTION_SHADER}")
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/point_cloud.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/point_cloud.frag.spv.h" kPointCloudFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/point_cloud_fast.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/point_cloud_fast.frag.spv.h" kPointCloudFastFragSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/point_cloud_cull.comp" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/point_cloud_cull.comp.spv.h" kPointCloudCullCompSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/vr_hand.vert" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/vr_hand.vert.spv.h" kVrHandVertSpv)
compile_shader(lfs_visualizer "${LFS_VIEWPORT_SHADER_SOURCE_DIR}/vr_hand.frag" "${LFS_VIEWPORT_SHADER_BINARY_DIR}/vr_hand.frag.spv.h" kVrHandFragSpv)
endif()

if(LFS_GRAPHICS_VULKAN_BUILD)
    target_link_libraries(lfs_visualizer PRIVATE
        Vulkan::Vulkan
        GPUOpen::VulkanMemoryAllocator
        volk::volk_headers
        ${CMAKE_DL_LIBS})
    if(NOT LFS_TENSOR_METAL)
        target_link_libraries(lfs_visualizer PRIVATE lfs_vulkan_rasterizer)
    else()
        target_link_libraries(lfs_visualizer PRIVATE lfs_vulkan_runtime)
    endif()
endif()
if(LFS_TENSOR_METAL)
    enable_language(OBJCXX)
    set(_lfs_metal_arc_sources
        rendering/metal_viewport_renderer.mm
        rendering/metal_rad_pager.mm)
    if(NOT LFS_GRAPHICS_VULKAN_BUILD)
        list(APPEND _lfs_metal_arc_sources rendering/metal_scene_upscaler.mm)
        target_link_libraries(lfs_visualizer PRIVATE "-framework MetalFX")
    endif()
    if(NOT LFS_GRAPHICS_VULKAN_BUILD)
        list(APPEND _lfs_metal_arc_sources window/metal_graphics_context.mm)
    endif()
    target_sources(lfs_visualizer PRIVATE ${_lfs_metal_arc_sources})
    set_source_files_properties(${_lfs_metal_arc_sources}
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    unset(_lfs_metal_arc_sources)
    set_target_properties(lfs_visualizer PROPERTIES OBJCXX_STANDARD 23 OBJCXX_STANDARD_REQUIRED YES)
    target_link_libraries(lfs_visualizer PRIVATE lfs_tensor_rasterizer "-framework Metal" "-framework Foundation")
    target_link_libraries(lfs_visualizer PRIVATE "-framework QuartzCore")
endif()

if(NOT LFS_GRAPHICS_VULKAN_BUILD)
    lfs_add_gpu_program(lfs_visualizer rmlui_draw_program
        SOURCE gui/rmlui/rmlui_draw.slang
        VERTEX uiVertex
        FRAGMENT uiFragment maskFragment)
    lfs_add_gpu_program(lfs_visualizer rmlui_composite_program
        SOURCE gui/rmlui/rmlui_composite.slang COMPUTE composite)
    lfs_add_gpu_program(lfs_visualizer rmlui_mask_program
        SOURCE gui/rmlui/rmlui_mask.slang COMPUTE intersectMask clearRegion)
    lfs_add_gpu_program(lfs_visualizer viewport_compose_program
        SOURCE rendering/viewport_compose.slang COMPUTE composeViewport)
    lfs_add_gpu_program(lfs_visualizer split_view_tensor_program
        SOURCE rendering/split_view_tensor.slang COMPUTE composeSplitView)
    lfs_add_gpu_program(lfs_visualizer viewport_vignette_program
        SOURCE rendering/viewport_vignette.slang COMPUTE applyVignette)
    lfs_add_gpu_program(lfs_visualizer viewport_overlay_program
        SOURCE rendering/viewport_overlay.slang
        VERTEX overlayVertex shapeVertex frustumVertex texturedVertex pivotVertex environmentVertex
        FRAGMENT overlayFragment shapeFragment texturedFragment pivotFragment environmentFragment)
    lfs_add_gpu_program(lfs_visualizer viewport_grid_program
        SOURCE rendering/viewport_grid.slang
        VERTEX gridVertex FRAGMENT gridFragment)
endif()
if(LFS_TENSOR_METAL)
    lfs_add_gpu_program(lfs_visualizer rmlui_frosted_glass_program
        SOURCE gui/rmlui/rmlui_frosted_glass.slang COMPUTE resampleRgba8)
    lfs_add_gpu_program(lfs_visualizer viewport_mesh_program
        SOURCE rendering/viewport_mesh.slang
        VERTEX meshVertex wireVertex shadowVertex
        FRAGMENT meshFragment wireFragment shadowFragment)
    lfs_add_gpu_program(lfs_visualizer viewport_depth_program
        SOURCE rendering/viewport_depth.slang COMPUTE seedDepth)
endif()
if(WIN32)
    target_compile_definitions(lfs_visualizer PRIVATE VK_USE_PLATFORM_WIN32_KHR)
endif()

# RmlUI: on Linux, lfs_visualizer is STATIC and gets linked into both the
# exe and the Python .so, which would duplicate librmlui.a globals and cause
# crashes.  Wrap the static libraries in a small shared library so there is
# exactly one copy of RmlUI in the process.
find_package(RmlUi CONFIG REQUIRED)

if(NOT WIN32)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/lfs_rmlui_stub.cpp" "")
    add_library(lfs_rmlui SHARED "${CMAKE_CURRENT_BINARY_DIR}/lfs_rmlui_stub.cpp")

    find_package(lunasvg CONFIG REQUIRED)
    if(APPLE)
        target_link_libraries(lfs_rmlui PRIVATE
            "$<LINK_LIBRARY:WHOLE_ARCHIVE,RmlUi::Core,RmlUi::Debugger>"
            Freetype::Freetype
            lunasvg::lunasvg)
    else()
        target_link_libraries(lfs_rmlui PRIVATE
            -Wl,--whole-archive
            $<TARGET_FILE:RmlUi::Core>
            $<TARGET_FILE:RmlUi::Debugger>
            -Wl,--no-whole-archive
            Freetype::Freetype
            lunasvg::lunasvg)
    endif()

    get_target_property(_rmlui_includes RmlUi::Core INTERFACE_INCLUDE_DIRECTORIES)
    if(_rmlui_includes)
        target_include_directories(lfs_rmlui PUBLIC ${_rmlui_includes})
    endif()
    target_compile_definitions(lfs_rmlui PUBLIC RMLUI_STATIC_LIB)

    if(TARGET Freetype::Freetype)
        get_target_property(_ft_includes Freetype::Freetype INTERFACE_INCLUDE_DIRECTORIES)
        if(_ft_includes)
            target_include_directories(lfs_rmlui PUBLIC ${_ft_includes})
        endif()
    endif()

    set_target_properties(lfs_rmlui PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    )

    target_link_libraries(lfs_visualizer PUBLIC lfs_rmlui)
else()
    target_link_libraries(lfs_visualizer PUBLIC RmlUi::RmlUi)
endif()

# Set C++ standard
target_compile_features(lfs_visualizer PUBLIC cxx_std_23)

set_target_properties(lfs_visualizer PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
if(APPLE)
    target_link_options(lfs_visualizer PRIVATE "LINKER:-undefined,dynamic_lookup")
    # GPU utilization and allocation for the status bar come from IOKit.
    target_link_libraries(lfs_visualizer PRIVATE "-framework IOKit" "-framework CoreFoundation")
endif()
if(WIN32)
    set_target_properties(lfs_visualizer PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
endif()
get_property(_IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(WIN32 AND _IS_MULTI_CONFIG)
    set_target_properties(lfs_visualizer PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY              ${CMAKE_BINARY_DIR}/$<CONFIG>
        RUNTIME_OUTPUT_DIRECTORY              ${CMAKE_BINARY_DIR}/$<CONFIG>
        RUNTIME_OUTPUT_DIRECTORY_DEBUG        ${CMAKE_BINARY_DIR}/Debug
        RUNTIME_OUTPUT_DIRECTORY_RELEASE      ${CMAKE_BINARY_DIR}/Release
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO ${CMAKE_BINARY_DIR}/RelWithDebInfo
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL   ${CMAKE_BINARY_DIR}/MinSizeRel
    )
endif()

# Compiler options
target_compile_options(lfs_visualizer PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_FRONTEND_VARIANT:GNU>>:-Wall -Wextra -Wpedantic>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>>:/W4>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>,$<CXX_COMPILER_ID:GNU,Clang>>:-O0 -g>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3>
)

# Handle resources (shaders and assets)
set(VISUALIZER_BUILD_RESOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/resources")
set(VISUALIZER_SOURCE_RESOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/resources")
set(RENDERING_SOURCE_RESOURCE_DIR "${PROJECT_SOURCE_DIR}/src/rendering/resources")

# Synchronize runtime resources at build time. The helper scans directories
# without registering them as CMake configure dependencies, copies only changed
# files, and removes stale files only inside the explicitly allowed build tree.
add_custom_target(copy_visualizer_resources ALL
    COMMAND ${CMAKE_COMMAND}
        "-DLFS_VISUALIZER_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DLFS_RENDERING_SOURCE_DIR=${PROJECT_SOURCE_DIR}/src/rendering"
        "-DLFS_DESTINATION_DIR=${VISUALIZER_BUILD_RESOURCE_DIR}"
        "-DLFS_ALLOWED_DESTINATION_ROOT=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${PROJECT_SOURCE_DIR}/cmake/SyncVisualizerResources.cmake"
    COMMENT "Syncing visualizer runtime resources"
    VERBATIM
)
add_dependencies(lfs_visualizer copy_visualizer_resources)

set(LFS_VISUALIZER_DEV_RESOURCE_DEFINITIONS)
if(LFS_DEV_IMPORT_SOURCE_RESOURCES AND NOT BUILD_PORTABLE)
    list(APPEND LFS_VISUALIZER_DEV_RESOURCE_DEFINITIONS
            LFS_DEV_RMLUI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/gui/rmlui/resources"
            LFS_DEV_LOCALE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/gui/resources/locales"
            LFS_DEV_NODE_TEMPLATE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/gui/resources/node_templates"
    )
    message(STATUS "Resource dev mode: RmlUI imports from ${CMAKE_CURRENT_SOURCE_DIR}/gui/rmlui/resources")
    message(STATUS "Resource dev mode: locales import from ${CMAKE_CURRENT_SOURCE_DIR}/gui/resources/locales")
endif()

if(LFS_ENABLE_VULKAN_VALIDATION)
    if(WIN32)
        set(_lfs_vulkan_validation_layer_dir
                "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/bin")
    else()
        set(_lfs_vulkan_validation_layer_dir
                "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/share/vulkan/explicit_layer.d")
    endif()
    if(NOT EXISTS "${_lfs_vulkan_validation_layer_dir}/VkLayer_khronos_validation.json")
        message(FATAL_ERROR
                "Vulkan validation is enabled, but the pinned validation layer is missing from ${_lfs_vulkan_validation_layer_dir}")
    endif()
    set_property(SOURCE window/window_manager.cpp window/vulkan_context.cpp APPEND PROPERTY COMPILE_DEFINITIONS
            LFS_VULKAN_VALIDATION_LAYER_DIR="${_lfs_vulkan_validation_layer_dir}")
    unset(_lfs_vulkan_validation_layer_dir)
endif()

# Compile definitions
target_compile_definitions(lfs_visualizer PRIVATE
        LFS_VIS_EXPORTS
        PROJECT_ROOT_PATH="${PROJECT_SOURCE_DIR}"
        VISUALIZER_ASSET_PATH="${VISUALIZER_BUILD_RESOURCE_DIR}/assets"
        VISUALIZER_LOCALE_PATH="${VISUALIZER_BUILD_RESOURCE_DIR}/locales"
        VISUALIZER_SOURCE_ASSET_PATH="${VISUALIZER_SOURCE_RESOURCE_DIR}/assets"
        ${LFS_VISUALIZER_DEV_RESOURCE_DEFINITIONS}
)
if(LFS_GRAPHICS_VULKAN_BUILD)
    target_compile_definitions(lfs_visualizer PRIVATE
            LFS_VULKAN_VALIDATION_DEFAULT=$<BOOL:${LFS_ENABLE_VULKAN_VALIDATION}>)
endif()

# Platform-specific settings
if (WIN32)
    target_compile_definitions(lfs_visualizer PRIVATE
            NOMINMAX
            _USE_MATH_DEFINES
    )
    target_link_libraries(lfs_visualizer PRIVATE
            Advapi32    # Read the Windows application light/dark preference
            Uuid
            Ole32       # OLE drag-drop (IDropTarget)
            Shell32     # SHChangeNotify (file association)
            dxgi        # DXGI per-process VRAM query
    )
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(lfs_visualizer PRIVATE
            X11
            util  # PTY support (forkpty)
    )
endif ()

if(NOT BUILD_PORTABLE)
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/visualizer/visualizer.hpp
            DESTINATION include/visualizer)
endif()

# The macOS portable app installs these same resources under Contents/share
# in the top-level CMakeLists.txt. Keep the legacy destinations elsewhere.
if(NOT LFS_MACOS_PORTABLE_APP)
    install(FILES ${RENDERING_SOURCE_RESOURCE_DIR}/assets/JetBrainsMono-Regular.ttf
            DESTINATION share/LichtFeld-Studio/visualizer/resources/assets/fonts)

    install(DIRECTORY ${VISUALIZER_SOURCE_RESOURCE_DIR}/
            DESTINATION share/LichtFeld-Studio/visualizer/resources
            FILES_MATCHING
            PATTERN "*.ttf"
    )

    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/gui/resources/locales/
            DESTINATION share/LichtFeld-Studio/locales
            FILES_MATCHING
            PATTERN "*.json"
    )
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/gui/resources/node_templates/
            DESTINATION share/LichtFeld-Studio/node_templates)
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/gui/resources/locale_index.json
            DESTINATION share/LichtFeld-Studio
    )
endif()

# Add custom target for resource files (makes them show up in IDEs)
file(GLOB_RECURSE VISUALIZER_RESOURCE_FILES
        "${VISUALIZER_SOURCE_RESOURCE_DIR}/assets/*.ttf"
)
if (VISUALIZER_RESOURCE_FILES)
    add_custom_target(visualizer_resources SOURCES ${VISUALIZER_RESOURCE_FILES})
endif ()

# Runtime effect compiler; Slang headers stay private to the implementation.
if(LFS_VKSPLAT_VIEWPORT_BUILD)
    target_compile_definitions(lfs_visualizer PRIVATE LFS_VKSPLAT_VIEWPORT=1)
    target_link_libraries(lfs_visualizer PRIVATE slang::slang)
    target_include_directories(lfs_visualizer PRIVATE "${CMAKE_BINARY_DIR}/generated/user_shaders")
    add_dependencies(lfs_visualizer lfs_user_shader_ir)
endif()
