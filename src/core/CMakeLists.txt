# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# ============================================================================
# core module - LibTorch-free core + tensor library (SHARED)
# ============================================================================

include("${CMAKE_SOURCE_DIR}/cmake/GpuBackendRegistry.cmake")
lfs_generate_backend_registry()
# Core leaf libraries also compile public backend descriptors, before lfs_core
# exists. Propagate generated inventories without introducing a dependency cycle.
link_libraries(lfs_backend_configuration)

# Tensor CUDA kernels (STATIC, linked privately)
if(LFS_HAS_CUDA)
    add_subdirectory(tensor)
endif()

# The application-level default is established before project()/vcpkg. Keep
# this declaration for standalone core configurations without overriding it.
option(LFS_TENSOR_VULKAN "Build the Vulkan tensor backend" ON)
if(LFS_TENSOR_VULKAN)
    include(tensor/backend/vulkan/CMakeLists.txt)
endif()

# Neural inference kernels (STATIC, linked privately)
if(LFS_HAS_CUDA)
    add_subdirectory(nn)
endif()

# Core CUDA library (STATIC, linked privately)
if(LFS_HAS_CUDA)
    add_subdirectory(cuda)
    include(cuda/shared_image_kernels.cmake)
endif()

# Event bridge shared library
add_subdirectory(event_bridge)

# Logger shared library (leaf dep, breaks lfs_core ↔ lfs_event_bridge cycle)
add_subdirectory(logger)
add_subdirectory(error)
add_subdirectory(file_io)
add_subdirectory(image_codecs)

# Tensor C++ sources (merged from src/core/tensor/)
set(TENSOR_SOURCES
        "${CMAKE_BINARY_DIR}/generated_backend_registration.cpp"
        tensor/backend/cuda/runtime/cuda_event_pool.cpp
        tensor/backend/cuda/runtime/cuda_stream_context.cpp
        tensor/backend/cuda/runtime/stream_lifetime.cpp
        tensor/backend/cuda/runtime/gpu_slab_allocator.cpp
        tensor/backend/cuda/runtime/size_bucketed_pool.cpp
        tensor/lazy_config.cpp
        tensor/backend/cuda/runtime/lazy_device_storage.cpp
        tensor/lazy_ir.cpp
        tensor/lazy_executor.cpp
        tensor/expression_program.cpp
        tensor/expression_codegen.cpp
        tensor/expression_cache.cpp
        tensor/tensor_fused.cpp
        tensor/tensor_protocol_export.cpp
        tensor/backend/cuda/cuda_tensor_export.cpp
        tensor/tensor_backend.cpp
        tensor/tensor_gpu_elapsed.cpp
        tensor/tensor_execution.cpp
        tensor/tensor_backend_selftest.cpp
        tensor/backend/backend_registry.cpp
        tensor/backend/splat_block.cpp
        tensor/backend/device_splat_block.cpp
        tensor/backend/portable_nn_ops.cpp
        tensor/backend/dedicated_nn_ops.cpp
        tensor/backend/facade_trace.cpp
        tensor/backend/cuda/cuda_ops_pointwise.cpp
        tensor/backend/cuda/cuda_ops_expression.cpp
        tensor/backend/cuda/cuda_program.cpp
        tensor/backend/cuda/cuda_ops_reduce.cpp
        tensor/backend/cuda/cuda_ops_scan_sort.cpp
        tensor/backend/cuda/cuda_ops_matrix_nn.cpp
        tensor/backend/cuda/cuda_ops_random.cpp
        tensor/backend/cuda/cuda_ops_spatial.cpp
        tensor/backend/cuda/cuda_ops_histogram.cpp
        tensor/backend/cuda/cuda_ops_ppisp.cpp
        tensor/backend/cuda/cuda_ops_environment.cpp
        tensor/backend/cuda/cuda_ops_image.cpp
        tensor/backend/cuda/cuda_ops_splat.cpp
        tensor/backend/cuda/cuda_ops_sh.cpp
        tensor/backend/cuda/cuda_ops_labels.cpp
        tensor/backend/cuda/cuda_ops_filters.cpp
        tensor/backend/cuda/cuda_ops_export.cpp
        tensor/backend/cuda/cuda_ops_index_mask.cpp
        tensor/backend/cuda/cuda_ops_movement.cpp
        tensor/backend/cuda/cuda_services.cpp
        tensor/backend/cuda/cuda_driver.cpp
        tensor/backend/cuda/cuda_runtime_services.cpp
        tensor/tensor.cpp
        tensor/tensor_label.cpp
        tensor/tensor_trace.cpp
        tensor/tensor_method_bodies.cpp
        tensor/tensor_serialization.cpp
        tensor/tensor_factory.cpp
        tensor/tensor_utils.cpp
        tensor/tensor_matrix_ops.cpp
        tensor/tensor_unified_ops.cpp
        tensor/tensor_movement_ops.cpp
        tensor/tensor_random_ops.cpp
        tensor/tensor_broadcast.cpp
        tensor/tensor_shape_ops.cpp
        tensor/tensor_masking_ops.cpp
        tensor/tensor_advanced_ops.cpp
        tensor/tensor_spatial.cpp
        tensor/tensor_simplify.cpp
        tensor/tensor_proximity.cpp
        tensor/tensor_procedural.cpp
        tensor/tensor_projection.cpp
        tensor/tensor_point_region.cpp
        tensor/tensor_histogram.cpp
        tensor/tensor_ppisp.cpp
        tensor/tensor_environment.cpp
        tensor/tensor_image.cpp
        tensor/tensor_splat.cpp
        tensor/tensor_sh.cpp
        tensor/tensor_labels.cpp
        tensor/tensor_filters.cpp
        tensor/tensor_export.cpp
        tensor/tensor_readback.cpp
        tensor/backend/tensor_upload.cpp
        tensor/backend/gpu_kernel_module.cpp
        tensor/tensor_rad.cpp
        tensor/backend/cuda/cuda_ops_rad.cpp
        tensor/backend/cuda/kernels/rad_page.cu
        tensor/tensor_row_proxy.cpp
        tensor/tensor_nn_ops.cpp
        tensor/backend/cuda/runtime/pinned_memory_allocator.cpp
        tensor/backend/cuda/kernels/where_scalar.cu
        nn/ops.cpp
        nn/weight_file.cpp
        nn/weight_file_open.cpp
        nn/activation_arena.cpp
        nn/model_ops.cpp
        nn/models/bert_text.cpp
        nn/models/swin_tiny.cpp
        nn/models/llmdet_encoder.cpp
        nn/models/llmdet_decoder.cpp
        nn/models/llmdet.cpp
        nn/models/semantic_mask.cpp
        nn/models/da3.cpp
        nn/models/anycalib.cpp
        nn/models/sam2.cpp
        nn/models/sam2_video.cpp
        nn/models/lpips.cpp
        nn/models/romav1.cpp
)

if(LFS_HAS_CUDA)
    list(APPEND TENSOR_SOURCES tensor/backend/cuda/cuda_splat_block.cpp)
endif()

if(NOT LFS_HAS_CUDA)
    list(FILTER TENSOR_SOURCES EXCLUDE REGEX "tensor/backend/cuda/")
    list(APPEND TENSOR_SOURCES tensor/backend/cuda/runtime/pinned_memory_allocator.cpp)
    list(REMOVE_ITEM TENSOR_SOURCES nn/models/romav1.cpp)
endif()

if(LFS_HAS_CUDA)
    list(APPEND TENSOR_SOURCES tensor/backend/cuda/cuda_work_queue.cpp)
endif()
if(NOT LFS_TENSOR_VULKAN)
    list(APPEND TENSOR_SOURCES tensor/backend/queue_host_timeline_unavailable.cpp)
    if(LFS_HAS_CUDA)
        list(APPEND TENSOR_SOURCES tensor/backend/cuda/cuda_queue_timeline_unavailable.cpp)
    endif()
else()
    list(APPEND TENSOR_SOURCES tensor/backend/vulkan/queue_host_timeline.cpp tensor/backend/vulkan/vk_work_queue.cpp)
    if(LFS_HAS_CUDA)
        list(APPEND TENSOR_SOURCES tensor/backend/cuda/cuda_queue_timeline_vulkan.cpp)
        list(APPEND TENSOR_SOURCES tensor/backend/cuda/cuda_driver_interop.cpp tensor/backend/vulkan/vulkan_tensor_export_cuda.cpp)
    endif()
endif()

if(LFS_TENSOR_VULKAN)
    list(APPEND TENSOR_SOURCES
        tensor/backend/vulkan/vma_implementation.cpp
        tensor/backend/vulkan/vk_program.cpp
        tensor/backend/vulkan/vk_context.cpp
        tensor/backend/vulkan/vk_memory.cpp
        tensor/backend/vulkan/vk_recorder.cpp
        tensor/backend/vulkan/vk_pipelines.cpp
        tensor/backend/vulkan/vk_ops_pointwise.cpp
        tensor/backend/vulkan/vk_ops_expression.cpp
        tensor/backend/vulkan/vk_ops_movement.cpp
        tensor/backend/vulkan/vk_ops_reduce.cpp
        tensor/backend/vulkan/vk_ops_index.cpp
        tensor/backend/vulkan/vk_ops_mask.cpp
        tensor/backend/vulkan/vk_ops_sort.cpp
        tensor/backend/vulkan/vk_ops_matrix.cpp
        tensor/backend/vulkan/vk_ops_nn.cpp
        tensor/backend/vulkan/vk_ops_random.cpp
        tensor/backend/vulkan/vk_ops_spatial.cpp
        tensor/backend/vulkan/vk_ops_histogram.cpp
        tensor/backend/vulkan/vk_ops_ppisp.cpp
        tensor/backend/vulkan/vk_ops_environment.cpp
        tensor/backend/vulkan/vk_ops_image.cpp
        tensor/backend/vulkan/vk_ops_splat.cpp
        tensor/backend/vulkan/vk_ops_sh.cpp
        tensor/backend/vulkan/vk_ops_rad.cpp
        tensor/backend/vulkan/vk_ops_labels.cpp
        tensor/backend/vulkan/vk_ops_filters.cpp
        tensor/backend/vulkan/vk_ops_export.cpp
        tensor/backend/vulkan/vk_services.cpp
        tensor/backend/vulkan/vulkan_driver.cpp
        tensor/backend/vulkan/vk_runtime_services.cpp
    )
    if(LFS_HAS_CUDA)
        list(APPEND TENSOR_SOURCES tensor/backend/vulkan/vk_cuda_bridge.cpp)
    endif()
endif()

# The GPU export driver, shared by the Vulkan and Metal backends. Its host edge
# refinement uses the same independent double rounding as decimation.
if(LFS_TENSOR_VULKAN OR LFS_TENSOR_METAL OR LFS_TENSOR_HIP)
    list(APPEND TENSOR_SOURCES tensor/backend/export_pipeline.cpp)
    set_source_files_properties(tensor/backend/export_pipeline.cpp PROPERTIES
        COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>")
endif()

if(LFS_TENSOR_HIP)
    list(APPEND TENSOR_SOURCES
        tensor/backend/hip/hip_backend_ops.cpp
        tensor/backend/hip/hip_driver.cpp
        tensor/backend/hip/hip_image_ops.cpp
        tensor/backend/hip/hip_shared_image_ops.cpp
        tensor/backend/hip/hip_movement_ops.cpp
        tensor/backend/hip/hip_work_queue.cpp
        tensor/backend/hip/runtime_context.cpp
        tensor/backend/hip/runtime_module.cpp)
endif()

# Metal tensor backend: the kernel sources are embedded and compiled at
# runtime, so the build needs no Metal toolchain.
if(LFS_TENSOR_METAL)
    set(_lfs_metal_kernels_cpp ${CMAKE_CURRENT_BINARY_DIR}/lfs_metal_kernels.cpp)
    set(_lfs_metal_sources tensor/backend/metal/kernels.metal tensor/backend/metal/export.metal
                           tensor/backend/metal/nn.metal tensor/backend/metal/raster.metal
                           tensor/backend/metal/image.metal tensor/backend/metal/collision.metal)
    list(TRANSFORM _lfs_metal_sources PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/ OUTPUT_VARIABLE _lfs_metal_inputs)
    string(REPLACE ";" "$<SEMICOLON>" _lfs_metal_inputs "${_lfs_metal_inputs}")
    add_custom_command(
        OUTPUT ${_lfs_metal_kernels_cpp}
        COMMAND ${CMAKE_COMMAND}
            "-DINPUTS=${_lfs_metal_inputs}"
            -DOUTPUT=${_lfs_metal_kernels_cpp}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tensor/backend/metal/embed_kernels.cmake
        DEPENDS ${_lfs_metal_sources} tensor/backend/metal/embed_kernels.cmake
        COMMENT "Embedding Metal tensor kernels"
        VERBATIM)
    list(APPEND TENSOR_SOURCES
        tensor/backend/metal/expression_msl.cpp
        tensor/backend/metal/metal_context.mm
        tensor/backend/metal/metal_ops.mm
        tensor/backend/metal/metal_driver.mm
        tensor/backend/metal/metal_runtime_services.mm
        tensor/backend/metal/metal_shared_image.mm
        tensor/backend/metal/metal_module.mm
        tensor/backend/metal/metal_program.mm
        tensor/backend/metal/metal_tensor_reader.mm
        tensor/backend/metal/metal_work_queue.mm
        tensor/backend/metal/metal_backend_work_queue.cpp
        ${_lfs_metal_kernels_cpp}
    )
    if(LFS_TENSOR_VULKAN)
        list(APPEND TENSOR_SOURCES tensor/backend/metal/metal_vulkan_interop.mm tensor/backend/metal/metal_queue_consumer_vulkan.cpp)
    else()
        list(APPEND TENSOR_SOURCES tensor/backend/metal/metal_queue_consumer_native.cpp)
    endif()
else()
    list(APPEND TENSOR_SOURCES tensor/backend/metal/metal_unavailable.cpp)
endif()

# Core module sources
set(CORE_SOURCES
        abi.cpp
        alloc_counter.cpp
        crash_handler.cpp
        cuda_diagnostic_modes.cpp
        cuda_error.cpp
        cuda_error_typed.cpp
        gpu_device_info.cpp
        device_fault.cpp
        exif.cpp
        host_metrics.cpp
        cuda/memory_arena_owner.cpp
        cuda/vmm_device_buffer.cpp
        memory_pressure.cpp
        raster_arena.cpp
        operator_callbacks.cpp
        animatable_property.cpp
        camera.cpp
        undistort_params.cpp
        collision.cpp
        camera_views.cpp
        collision_volume.cpp
        collision_walk.cpp
        colored_voxels.cpp
        $<$<BOOL:${LFS_HAS_CUDA}>:collision_voxelization.cpp>
        $<$<BOOL:${LFS_TENSOR_METAL}>:collision_voxelization_metal.mm>
        checkpoint_format.cpp
        crop_polygon.cpp
        image_loader.cpp
        cuda_version.cpp
        image_io.cpp
        mapped_file.cpp
        optimization_properties.cpp
        parameters.cpp
        property_registry.cpp
        provenance.cpp
        reactive_store.cpp
        scene.cpp
        selection_ops.cpp
        schedule_policy.cpp
        skybox_shell.cpp
        session_breadcrumb.cpp
        uuid.cpp
        splat_simplify.cpp
        bhatt_lod.cpp
        octree_lod.cpp
        splat_data.cpp
        splat_data_mirror.cpp
        splat_data_mirror_centroid.cu
        splat_data_transform.cpp
        splat_exportable_storage.cpp
        sh_value_quant.cpp
        shareable_allocation_limit.cpp
        tensor_debug.cpp
        mesh_data.cpp
        nodes/types.cpp
        nodes/registry.cpp
        nodes/tree.cpp
        nodes/evaluator.cpp
        nodes/device.cpp
        nodes/builtin.cpp
        nodes/builtin_text.cpp
        nodes/builtin_common.cpp
        nodes/builtin_input.cpp
        nodes/builtin_utilities.cpp
        nodes/builtin_selection.cpp
        nodes/builtin_geometry.cpp
        nodes/builtin_splat.cpp
        nodes/builtin_cleanup.cpp
        nodes/builtin_conversion.cpp
        nodes/builtin_colour.cpp
        nodes/builtin_texture.cpp
        nodes/builtin_instances.cpp
        system_info.cpp
        user_paths.cpp
        persisted_settings.cpp
        legacy_settings_migration.cpp
)

if(NOT LFS_HAS_CUDA)
    list(REMOVE_ITEM CORE_SOURCES
        splat_data_mirror_centroid.cu
        cuda_error.cpp
        cuda_error_typed.cpp
        device_fault.cpp
        cuda/memory_arena_owner.cpp
        cuda/vmm_device_buffer.cpp)
    list(APPEND CORE_SOURCES
        cuda_error_no_cuda.cpp)
    list(APPEND TENSOR_SOURCES
        tensor/backend/cuda/cuda_unavailable.cpp)
endif()

if(LFS_TENSOR_VULKAN)
    list(APPEND TENSOR_SOURCES tensor/backend/vulkan/tensor_backend_vulkan.cpp)
else()
    list(APPEND TENSOR_SOURCES tensor/backend/tensor_backend_vulkan_unavailable.cpp)
endif()
if(LFS_TENSOR_VULKAN AND LFS_HAS_CUDA)
    list(APPEND TENSOR_SOURCES tensor/backend/vulkan/vulkan_cuda_tensor_view.cpp)
else()
    list(APPEND TENSOR_SOURCES tensor/backend/vulkan_cuda_tensor_view_unavailable.cpp)
endif()
if(LFS_HAS_CUDA)
    list(APPEND TENSOR_SOURCES tensor/backend/cuda/cuda_pinned_stats.cpp tensor/backend/cuda/cuda_memory_pressure.cpp tensor/backend/cuda/cuda_random_state.cpp tensor/backend/cuda/cuda_target_lifetime.cpp tensor/backend/cuda/cuda_reduction_tuning.cpp)
endif()
add_library(lfs_core SHARED ${CORE_SOURCES} ${TENSOR_SOURCES})
include(${CMAKE_SOURCE_DIR}/cmake/GpuPrograms.cmake)
target_sources(lfs_core PRIVATE tensor/tensor_vignette.cpp tensor/tensor_color.cpp)
lfs_add_gpu_program(lfs_core rgb_to_yuv_program SOURCE tensor/programs/rgb_to_yuv.slang COMPUTE rgbToYuv420p DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor/programs/rgb_to_yuv_math.h")
lfs_add_gpu_program(lfs_core linear_video_program SOURCE tensor/programs/linear_video.slang COMPUTE linearVideo
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor/programs/video_sampling.slangh" "${CMAKE_CURRENT_SOURCE_DIR}/include/core/video_color_math.h" "${CMAKE_CURRENT_SOURCE_DIR}/include/core/color_transfer.h")
lfs_add_gpu_program(lfs_core nn_sampling_program SOURCE nn/image_sampling.slang COMPUTE sampleAttention resampleAxis)
lfs_add_gpu_program(lfs_core vignette_program SOURCE tensor/programs/vignette.slang COMPUTE vignette)
lfs_add_gpu_program(lfs_core mirror_centroid_program SOURCE tensor/programs/mirror_centroid.slang COMPUTE mirrorCentroid
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/core/rounded_math.slangh" "${CMAKE_CURRENT_SOURCE_DIR}/include/core/gpu_address.slangh")
if(LFS_TENSOR_METAL)
    lfs_add_gpu_program(lfs_core image_warp_program
        SOURCE tensor/backend/vulkan/shaders/image_warp.slang COMPUTE imageWarp
        DEFINES LFS_WARP_GPU_PROGRAM=1
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor/backend/vulkan/shaders/distortion_model.slangh")
endif()
if(LFS_HAS_CUDA)
    target_sources(lfs_core PRIVATE cuda/shared_image_cuda.cpp cuda_diagnostics_backend.cpp)
endif()

if(LFS_TENSOR_VULKAN)
    add_dependencies(lfs_core lfs_tensor_vulkan_shaders)
    target_sources(lfs_core PRIVATE ${LFS_TENSOR_SHADER_TABLE} tensor/backend/vulkan/vk_shared_image_ops.cpp)
    target_compile_definitions(lfs_core PUBLIC LFS_TENSOR_VULKAN=1)
endif()
if(LFS_TENSOR_METAL)
    target_compile_definitions(lfs_core PUBLIC LFS_TENSOR_METAL=1)
    target_compile_options(lfs_core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(lfs_core PRIVATE "-framework Metal" "-framework Foundation")
endif()

if(LFS_TENSOR_HIP)
    add_subdirectory(tensor/backend/hip)
    add_dependencies(lfs_core lfs_hip_runtime_build)
    target_compile_definitions(lfs_core PUBLIC LFS_TENSOR_HIP=1)
    target_compile_definitions(lfs_core PRIVATE "LFS_HIP_RUNTIME_DEFAULT_MODULE=\"${LFS_HIP_RUNTIME_LIBRARY}\"")
endif()

add_dependencies(lfs_core lfs_core_abi_stamp)
target_include_directories(lfs_core BEFORE PRIVATE "${LFS_CORE_ABI_INCLUDE_DIR}")

target_compile_definitions(lfs_core PRIVATE LFS_CORE_EXPORTS LFS_TENSOR_PRIVATE_ACCESS)
if(LFS_HAS_CUDA)
    target_compile_definitions(lfs_core PRIVATE
        LFS_MIN_SM=${LFS_RUNTIME_MIN_SM}
        $<$<BOOL:${BUILD_CUDA_PTX_ONLY}>:LFS_BUILD_CUDA_PTX_ONLY=1>)
endif()

# Keep headless descriptors and the English UI catalogue identical, including
# before the localisation manager is initialised.
set(_node_locale "${CMAKE_SOURCE_DIR}/src/visualizer/gui/resources/locales/en.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_node_locale}")
file(READ "${_node_locale}" _node_locale_json)
string(JSON _node_text GET "${_node_locale_json}" nodes)
# MSVC caps a string literal at 64 KiB, in pieces of 16 KiB, so the text is embedded as bytes.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/builtin_text.json" "${_node_text}")
file(READ "${CMAKE_CURRENT_BINARY_DIR}/builtin_text.json" _node_text_hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," LFS_NODE_TEXT_BYTES "${_node_text_hex}")
configure_file(nodes/builtin_text.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/builtin_text.hpp" @ONLY)
target_include_directories(lfs_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

target_include_directories(lfs_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_BINARY_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tensor  # For internal/ headers
        ${CMAKE_CURRENT_SOURCE_DIR}/nn
)
target_include_directories(lfs_core SYSTEM PUBLIC
    ${CMAKE_SOURCE_DIR}/external
)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_expression_catalog "${CMAKE_CURRENT_BINARY_DIR}/expression_catalog.cpp")
if(LFS_HAS_CUDA)
add_library(lfs_expression_catalog OBJECT tensor/backend/cuda/expression_catalog.cu)
set_target_properties(lfs_expression_catalog PROPERTIES
    CUDA_PTX_COMPILATION ON
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
target_include_directories(lfs_expression_catalog PRIVATE
    "$<TARGET_PROPERTY:lfs_tensor_kernels,INCLUDE_DIRECTORIES>")
target_compile_options(lfs_expression_catalog PRIVATE --keep-device-functions
    "$<TARGET_PROPERTY:lfs_tensor_kernels,COMPILE_OPTIONS>")
target_compile_definitions(lfs_expression_catalog PRIVATE
    "$<TARGET_PROPERTY:lfs_tensor_kernels,COMPILE_DEFINITIONS>")
add_custom_command(OUTPUT "${_expression_catalog}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/embed_expression_ptx.py"
        --ptx $<TARGET_OBJECTS:lfs_expression_catalog>
        --tensor "${CMAKE_CURRENT_SOURCE_DIR}/tensor"
        --output "${_expression_catalog}"
        --depfile "${_expression_catalog}.d"
    DEPFILE "${_expression_catalog}.d"
    DEPENDS lfs_expression_catalog $<TARGET_OBJECTS:lfs_expression_catalog>
            "${CMAKE_SOURCE_DIR}/tools/embed_expression_ptx.py"
    COMMAND_EXPAND_LISTS VERBATIM)
target_sources(lfs_core PRIVATE "${_expression_catalog}" tensor/backend/cuda/expression_ptx.cpp)
else()
    add_custom_command(OUTPUT "${_expression_catalog}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/embed_expression_ptx.py"
            --tensor "${CMAKE_CURRENT_SOURCE_DIR}/tensor"
            --output "${_expression_catalog}"
            --depfile "${_expression_catalog}.d"
        DEPFILE "${_expression_catalog}.d"
        DEPENDS "${CMAKE_SOURCE_DIR}/tools/embed_expression_ptx.py"
        VERBATIM)
    target_sources(lfs_core PRIVATE "${_expression_catalog}")
endif()
if(LFS_TENSOR_VULKAN)
    target_sources(lfs_core PRIVATE tensor/backend/vulkan/expression_spirv.cpp)
    target_link_libraries(lfs_core PRIVATE lfs_tensor_spirv)
endif()

target_link_libraries(lfs_core
    PUBLIC
        lfs_logger
        lfs_error
        lfs_file_io
        lfs_image_codecs
        lfs_diagnostics
        lfs_event_bridge
        lfs_geometry
        TBB::tbb
        nlohmann_json::nlohmann_json
        glm::glm
        Threads::Threads
        $<$<BOOL:${LFS_HAS_CUDA}>:CUDA::cudart>
        $<$<BOOL:${LFS_HAS_CUDA}>:CUDA::curand>
        spdlog::spdlog
        $<$<BOOL:${LFS_TENSOR_VULKAN}>:Vulkan::Vulkan>
        $<$<BOOL:${LFS_TENSOR_VULKAN}>:GPUOpen::VulkanMemoryAllocator>
    PRIVATE
        $<$<BOOL:${LFS_HAS_CUDA}>:lfs_core_cuda>
        $<$<BOOL:${LFS_HAS_CUDA}>:lfs_shared_image_cuda>
        $<$<BOOL:${LFS_HAS_CUDA}>:lfs_tensor_kernels>
        $<$<BOOL:${LFS_HAS_CUDA}>:lfs_nn_kernels>
        JPEG::JPEG
        PNG::PNG
        TIFF::TIFF
        WebP::webp
        OpenEXR::OpenEXRCore
        OpenMeshCore
)
# OpenMP for tensor multi-threaded operations
find_package(OpenMP)
if(MSVC AND LFS_HAS_CUDA)
    # A complete CUDA+Vulkan build must start on machines without NVIDIA's
    # driver DLL. Propagate delay loading to consumers using driver APIs too.
    target_link_options(lfs_core PUBLIC "/DELAYLOAD:nvcuda.dll")
    target_link_libraries(lfs_core PUBLIC delayimp)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(lfs_core PRIVATE OpenMP::OpenMP_CXX)
    message(STATUS "[ok] OpenMP support enabled for lfs_core")
endif()

# Platform-specific settings
if(UNIX)
    target_link_libraries(lfs_core PUBLIC ${CMAKE_DL_LIBS})
endif()

if(WIN32)
    target_link_libraries(lfs_core PRIVATE bcrypt)
    # Public tensor headers use min/max names, so consumers must suppress the
    # Windows macros before any transitive windows.h include is processed.
    target_compile_definitions(lfs_core PUBLIC NOMINMAX)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
    target_link_libraries(lfs_core PRIVATE stdc++exp)
endif()

# Compiler options
if(MSVC)
    target_compile_options(lfs_core PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /DNDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS -Xcompiler=/bigobj --diag-suppress=27>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS -Xcompiler=/bigobj --diag-suppress=27>
    )
    target_compile_definitions(lfs_core PRIVATE _USE_MATH_DEFINES
        $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
    target_link_options(lfs_core PRIVATE /ignore:4217)
else()
    # Release binaries and compiler-cache entries must not depend on the build
    # host's CPU. Keep the explicit AVX2/FMA baseline below instead of enabling
    # every instruction detected by -march=native on a hosted runner.
    target_compile_options(lfs_core PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0 -g -fno-omit-frame-pointer -DDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr>
    )
endif()

# AVX2 support
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)

    if(COMPILER_SUPPORTS_AVX2)
        target_compile_options(lfs_core PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma>
        )
        target_compile_definitions(lfs_core PRIVATE HAS_AVX2_SUPPORT)
    endif()

    # The splat simplifier is sensitive to tiny FP contraction differences.
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/splat_simplify.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-tree-vectorize;-fno-unsafe-math-optimizations;-frounding-math;-ffloat-store;-fexcess-precision=standard$<$<BOOL:${COMPILER_SUPPORTS_AVX2}>:;-mno-fma;-mno-avx2>")
endif()

# Visibility: hide by default, export only LFS_CORE_API symbols
set_target_properties(lfs_core PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
    EXPORT_COMPILE_COMMANDS ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    DEBUG_POSTFIX d
)
get_property(_IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(WIN32 AND _IS_MULTI_CONFIG)
    set_target_properties(lfs_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY              ${CMAKE_BINARY_DIR}/$<CONFIG>
        RUNTIME_OUTPUT_DIRECTORY              ${CMAKE_BINARY_DIR}/$<CONFIG>
        RUNTIME_OUTPUT_DIRECTORY_DEBUG        ${CMAKE_BINARY_DIR}/Debug
        RUNTIME_OUTPUT_DIRECTORY_RELEASE      ${CMAKE_BINARY_DIR}/Release
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO ${CMAKE_BINARY_DIR}/RelWithDebInfo
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL   ${CMAKE_BINARY_DIR}/MinSizeRel
    )
endif()

# Allocation profiling
target_compile_definitions(lfs_core PUBLIC
    LFS_ALLOCATION_PROFILING_ENABLED=$<BOOL:${LFS_ENABLE_ALLOCATION_PROFILING}>)

message(STATUS "+------------------------------------------------------------------+")
message(STATUS "|  lfs_core - Core + Tensor Library (SHARED)                       |")
message(STATUS "+------------------------------------------------------------------+")
message(STATUS "  - Namespace: lfs::core")
message(STATUS "  - Includes: tensor, core utilities, parameters, splat data")

set_source_files_properties(tensor/backend/cuda/kernels/rad_page.cu PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")

if(TARGET Vulkan::Vulkan)
    target_sources(lfs_core PRIVATE vulkan_queue_sync.cpp)
    target_link_libraries(lfs_core PRIVATE Vulkan::Vulkan)
endif()
