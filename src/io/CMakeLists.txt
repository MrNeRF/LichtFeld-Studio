# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# SPZ library (Niantic compressed format) - MIT licensed
add_library(spz_lib STATIC
        ${CMAKE_SOURCE_DIR}/external/spz/load-spz.cc
        ${CMAKE_SOURCE_DIR}/external/spz/splat-types.cc
        ${CMAKE_SOURCE_DIR}/external/spz/splat-c-types.cc
        ${CMAKE_SOURCE_DIR}/external/spz/splat-extensions.cc
        ${CMAKE_SOURCE_DIR}/external/spz/coordinate-system-adobe.cc
        ${CMAKE_SOURCE_DIR}/external/spz/safe-orbit-camera-adobe.cc
        ${CMAKE_SOURCE_DIR}/external/spz/provenance-lichtfeld.cc
)
target_include_directories(spz_lib PUBLIC ${CMAKE_SOURCE_DIR}/external/spz)
if(TARGET zstd::libzstd)
    set(_spz_zstd_target zstd::libzstd)
else()
    set(_spz_zstd_target zstd::libzstd_static)
endif()
target_link_libraries(spz_lib PRIVATE ZLIB::ZLIB ${_spz_zstd_target} TBB::tbb)
target_compile_definitions(spz_lib PUBLIC SPZ_BUILD_EXTENSIONS)
target_compile_features(spz_lib PUBLIC cxx_std_17)
set_target_properties(spz_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Video host adapters use the single FFmpeg provider in lfs_media, which also compiles
# the host side of video/ (metadata, Log detection and LUT, color settings).
find_package(PkgConfig REQUIRED)
if(LFS_USE_VULKAN)
    pkg_check_modules(LIBPLACEBO REQUIRED IMPORTED_TARGET libplacebo)
endif()

add_library(lfs_video STATIC
        include/io/video/cube_lut.cuh
        include/io/video/cube_lut.hpp
        include/io/video/log_luts.hpp
        include/io/video/video_color.hpp
        include/io/video/video_encoder_interface.hpp
        include/io/video/video_export_options.hpp
        include/io/video/video_frame_rate.hpp
        include/io/video/video_frame_geometry.hpp
        include/io/video/video_extensions.hpp
        include/io/video/video_reconstruction.hpp
        video/video_encoder.hpp
        video/video_encoder.cpp
        video/video_reconstruction.cpp
        media_studio_backends.cpp
        hdr_tonemap_tensor.hpp
        hdr_tonemap_tensor.cpp
        linear_video_tensor.cpp
        image_output.cpp
        image_sequence.cpp
)
if(LFS_USE_VULKAN)
    target_sources(lfs_video PRIVATE hdr_libplacebo.cpp)
else()
    target_sources(lfs_video PRIVATE hdr_libplacebo_unavailable.cpp)
endif()
target_sources(lfs_video PRIVATE sharpness_tensor.cpp)
lfs_add_gpu_program(lfs_video sharpness_program SOURCE sharpness.slang COMPUTE countEdges)
lfs_add_gpu_program(lfs_video hdr_tonemap_program SOURCE hdr_tonemap.slang COMPUTE chroma_vertical decode measure resample gamut render
    DEPENDS "${CMAKE_SOURCE_DIR}/src/core/tensor/programs/video_sampling.slangh" "${CMAKE_SOURCE_DIR}/src/core/include/core/video_color_math.h" "${CMAKE_SOURCE_DIR}/src/core/include/core/color_transfer.h")
if(LFS_HAS_CUDA)
    target_sources(lfs_video PRIVATE
        video/color_convert.cuh
        video/color_convert.cu
        video/cuda_frame_handoff.hpp
        video/cuda_frame_handoff.cpp
        cuda/sharpness_score.cpp
        media_cuda_backend.cpp)
endif()

target_include_directories(lfs_video
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src/core/include
        ${CMAKE_SOURCE_DIR}/src
)
target_include_directories(lfs_video SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/external
)

target_link_libraries(lfs_video
        PUBLIC
        lfs_core
        lfs_media
        PRIVATE
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        $<$<BOOL:${LFS_HAS_CUDA}>:CUDA::cudart>
        $<$<BOOL:${LFS_HAS_CUDA}>:lfs_cuda_driver>
        TBB::tbb
)

# libplacebo's static pkg-config dependency chain includes shaderc and
# SPIR-V Tools. GNU ld resolves static archives left-to-right, so rescan the
# complete chain on ELF platforms.
if(LFS_USE_VULKAN AND UNIX AND NOT APPLE)
    target_link_libraries(lfs_video PRIVATE
            "-Wl,--start-group"
            PkgConfig::LIBPLACEBO
            "-Wl,--end-group"
    )
elseif(LFS_USE_VULKAN)
    target_link_libraries(lfs_video PRIVATE PkgConfig::LIBPLACEBO)
endif()

target_compile_features(lfs_video PUBLIC cxx_std_23)

set_target_properties(lfs_video PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
)

target_compile_options(lfs_video PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda -Xcompiler=/utf-8>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda -Xcompiler=/utf-8>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g --extended-lambda>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda>
)

# Main IO library
add_library(lfs_tinyusdz STATIC
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/ascii-parser-basetype.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/ascii-parser-timesamples-array.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/ascii-parser-timesamples.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/ascii-parser.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/asset-resolution.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/crate-format.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/crate-reader.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/io-util.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/linear-algebra.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/lz4-compression.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/lz4/lz4.c
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/path-util.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/pprinter.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/prim-reconstruct.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/prim-types.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/stage.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/str-util.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/tiny-format.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/usda-reader.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/value-pprint.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/value-types.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/xform.cc
        ${CMAKE_SOURCE_DIR}/external/tinyusdz/src/integerCoding.cpp
)
target_include_directories(lfs_tinyusdz SYSTEM PUBLIC ${CMAKE_SOURCE_DIR}/external/tinyusdz/src)
target_compile_definitions(lfs_tinyusdz PRIVATE
        TINYUSDZ_NO_BUILTIN_IMAGE_LOADER
        nsel_CONFIG_SELECT_EXPECTED=1
)
set_target_properties(lfs_tinyusdz PROPERTIES
        CXX_STANDARD 14
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
)
if(MSVC)
    target_compile_options(lfs_tinyusdz PRIVATE /bigobj)
else()
    target_compile_options(lfs_tinyusdz PRIVATE -fno-exceptions)
endif()

add_library(lfs_io STATIC
        argument_parser.cpp
    collision_export.cpp
    schematic.cpp
        # Implementation file only (header is in include/io/)
        loader.cpp
        ppisp_file.cpp
        dataset_scene_import.cpp

        # Internal implementation files
        # Core interfaces and types
        loader_interface.hpp
        loader_registry.hpp
        loader_service.hpp
        loader_service.cpp
        include/io/sidecar_discovery.hpp
        sidecar_discovery.cpp
        include/io/camera_mask_resolver.hpp
        camera_mask_discovery.cpp

        # Format implementations (load + save)
        capture_range.cpp
        formats/mcap_reader.cpp
        formats/rosbag_reader.cpp
        formats/pcd.cpp
        formats/tersus_capture_io.cpp
        formats/ply.hpp
        formats/ply.cpp
        include/io/colmap_writer.hpp
        formats/colmap.hpp
        formats/colmap.cpp
        formats/transforms.hpp
        formats/transforms.cpp
        formats/opf.hpp
        formats/opf.cpp
        formats/sogs.hpp
        formats/sogs.cpp
        formats/ssog.hpp
        formats/ssog.cpp
        formats/lcc2.hpp
        formats/lcc2.cpp
        formats/html.hpp
        formats/html.cpp
        formats/rad.hpp
        formats/rad.cpp
        ply_to_rad_lod.cpp
        formats/spz.hpp
        formats/spz.cpp
        formats/tiles3d.cpp
        splat_tile_source.cpp
        formats/usd.hpp
        formats/usd.cpp
        formats/usd_flat/crate.hpp
        formats/usd_flat/crate.cpp
        formats/usd_flat/flat_stage.hpp
        formats/usd_flat/half.hpp
        formats/usd_flat/usda_read.hpp
        formats/usd_flat/usda_read.cpp
        formats/usd_flat/usda_write.hpp
        formats/usd_flat/usda_write.cpp
        formats/usd_flat/usdz.hpp
        formats/usd_flat/usdz.cpp
        formats/nurec_usdz.hpp
        formats/nurec_usdz.cpp

        # Concrete loader implementations
        loaders/loader_utils.hpp
        loaders/missing_dataset_images.hpp
        loaders/ply_loader.hpp
        loaders/ply_loader.cpp
        loaders/animated_splat_loader.cpp
        formats/trigsbin.cpp
        formats/asog_stream.cpp
        formats/asog.cpp
        formats/asog_export.cpp
        formats/temporal_export.cpp
        loaders/colmap_loader.hpp
        loaders/colmap_loader.cpp
        loaders/blender_loader.hpp
        loaders/blender_loader.cpp
        loaders/opf_loader.hpp
        loaders/opf_loader.cpp
        loaders/sogs_loader.hpp
        loaders/sogs_loader.cpp
        loaders/ssog_loader.hpp
        loaders/ssog_loader.cpp
        loaders/lcc2_loader.hpp
        loaders/lcc2_loader.cpp
        loaders/spz_loader.hpp
        loaders/spz_loader.cpp
        loaders/tiles3d_loader.hpp
        loaders/tiles3d_loader.cpp
        loaders/tile_source_load.hpp
        loaders/tile_source_load.cpp
        loaders/usd_loader.hpp
        loaders/usd_loader.cpp
        loaders/rad_loader.hpp
        loaders/rad_loader.cpp
        loaders/checkpoint_loader.hpp
        loaders/checkpoint_loader.cpp
        loaders/mesh_loader.hpp
        loaders/mesh_loader.cpp
        loaders/skinned_mesh_loader.cpp
        mesh/texture_loader.hpp
        mesh/texture_loader.cpp
        cache_image_loader.cpp
        stb_image_impl.cpp
        tinyply.cpp

        # Retained-DOM JSON chapter foundation
        json_chapter_dom.cpp

        # .licht project container
        project/crc32c.hpp
        project/crc32c.cpp
        project/project_container_internal.hpp
        project/span_streambuf.hpp
        project/project_file.cpp
        project/project_container.cpp
        project/project_writer.cpp
        project/project_chapters.cpp
        project/session_chapters.cpp
        project/project_document.cpp
        project/sfm_observation_chapter.cpp
        project/project_preview.cpp
        project/project_recovery.cpp
        project/project_inspector.cpp
        project/project_operations.cpp
        project/splat_chapter.cpp
        project/temporal_splat_payload.cpp
        project/scene_chapter_adapter.cpp
        project/geometry_payload.cpp
        project/selection_chapter.cpp
        project/embedded_dataset.cpp

)
target_sources(lfs_io PRIVATE splat_decimate.cpp)
target_sources(lfs_io PRIVATE
    masked_image_fill.hpp
    masked_image_fill_host.cpp
    pipelined_image_loader.cpp
    pipelined_image_loader_portable.cpp
    pipelined_image_loader_prior.cpp
    video/cube_lut_tensor.hpp
    video/cube_lut_tensor.cpp)
lfs_add_gpu_program(lfs_io cube_lut_program SOURCE video/cube_lut.slang COMPUTE applyLut)
if(LFS_HAS_CUDA)
    target_sources(lfs_io PRIVATE
        video/cube_lut.cu
        nvcodec_image_loader.hpp
        nvcodec_image_loader.cpp
        cuda/sog_pack.hpp
        cuda/sog_pack.cu
        cuda/masked_image_fill.cu
        cuda/image_sharpen.cu
        pipelined_image_loader_cuda.cpp)
else()
    target_sources(lfs_io PRIVATE pipelined_image_loader_host.cpp)
endif()

# Set include directories
target_include_directories(lfs_io
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src/rendering/include
        ${CMAKE_SOURCE_DIR}/external/spz
        # Project-container sources include core CUDA runtime declarations.
        # Keep the toolkit include explicit for MSVC compile-database entries;
        # relying on lfs_core's transitive include is not sufficient there.
        ${CUDAToolkit_INCLUDE_DIRS}
)
target_include_directories(lfs_io SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/external
    ${CMAKE_SOURCE_DIR}/external/nvImageCodec/include
)

# Find the actual WebP library targets
if(TARGET WebP::webpdecoder)
    set(WEBP_DECODE_LIB WebP::webpdecoder)
elseif(TARGET WebP::webp)
    set(WEBP_DECODE_LIB WebP::webp)
elseif(TARGET webpdecoder)
    set(WEBP_DECODE_LIB webpdecoder)
else()
    find_library(WEBP_DECODE_LIBRARY NAMES webpdecoder webp libwebpdecoder libwebp REQUIRED)
    set(WEBP_DECODE_LIB ${WEBP_DECODE_LIBRARY})
endif()

# WebP encoder for SOG/HTML export
if(TARGET WebP::webp)
    set(WEBP_ENCODE_LIB WebP::webp)
elseif(TARGET webp)
    set(WEBP_ENCODE_LIB webp)
else()
    find_library(WEBP_ENCODE_LIBRARY NAMES webp libwebp REQUIRED)
    set(WEBP_ENCODE_LIB ${WEBP_ENCODE_LIBRARY})
endif()

# Find the actual LibArchive library target
if(TARGET LibArchive::LibArchive)
    set(ARCHIVE_LIB LibArchive::LibArchive)
elseif(TARGET archive)
    set(ARCHIVE_LIB archive)
elseif(TARGET archive_static)
    set(ARCHIVE_LIB archive_static)
else()
    find_library(ARCHIVE_LIBRARY NAMES archive libarchive REQUIRED)
    set(ARCHIVE_LIB ${ARCHIVE_LIBRARY})
endif()

find_package(BZip2 REQUIRED)

# Link dependencies
target_link_libraries(lfs_io
        PUBLIC
        lfs_core            # Link to modular core library for SplatData, Camera, etc.
        PRIVATE
        lfs_geometry
        taywee::args
        TBB::tbb
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        ${WEBP_DECODE_LIB}     # WebP for SOG decompression
        ${WEBP_ENCODE_LIB}     # WebP for SOG/HTML export
        ${ARCHIVE_LIB}         # LibArchive for SOG bundle support
        BZip2::BZip2           # bzip2 chunk decompression for ROS1 .bag
        ZLIB::ZLIB             # gzip/msgpack payloads inside NuRec USDZ, deflated SSOG members
        $<IF:$<TARGET_EXISTS:libdeflate::libdeflate_shared>,libdeflate::libdeflate_shared,libdeflate::libdeflate_static> # fast DEFLATE for RAD
        zstd::libzstd          # .licht project container chunk compression
        OpenSSL::Crypto
        xxHash::xxhash         # REFS fingerprints and embedded-payload provenance
        $<$<BOOL:${LFS_HAS_CUDA}>:CUDA::cudart> # CUDA runtime for nvImageCodec
        $<$<BOOL:${LFS_HAS_CUDA}>:lfs_core_cuda> # Core CUDA utilities (lanczos_resize for nvcodec)
        assimp::assimp         # Multi-format mesh import
        lfs_tinyusdz           # USDA parser for flat Gaussian ParticleField interchange
        OpenMeshCore
        spz_lib                # Niantic SPZ compressed format
)
target_compile_definitions(lfs_io PRIVATE nsel_CONFIG_SELECT_EXPECTED=1)

# Link nvImageCodec if available
if(LFS_HAS_CUDA AND TARGET nvimgcodec)
    target_link_libraries(lfs_io PRIVATE nvimgcodec)
    add_dependencies(lfs_io nvimgcodec)
    message(STATUS "Linking nvImageCodec to lfs_io")
elseif(LFS_HAS_CUDA)
    message(WARNING "nvImageCodec target not found - JPEG hardware decode will not work")
endif()

# lfs_core does not export the image kernels from its Windows DLL.
if(WIN32 AND TARGET lfs_shared_image_cuda)
    target_link_libraries(lfs_io PRIVATE lfs_shared_image_cuda)
endif()

# media_cuda_backend.cpp uses NvCodecImageLoader and the LUT kernels from lfs_io.
# Keeping the edge strictly lfs_video -> lfs_io avoids static link cycles.
target_link_libraries(lfs_video PRIVATE lfs_io)

if(TARGET nvimgcodec_imgproc_static)
    target_compile_options(nvimgcodec_imgproc_static PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=860,3004>
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>>:-Xcompiler=/wd4834>"
    )
endif()

if(TARGET nvimgcodec)
    target_compile_options(nvimgcodec PRIVATE
        $<$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>:/wd4267>
    )
endif()

# Set C++ standard
target_compile_features(lfs_io PUBLIC cxx_std_23)

if(LFS_ENABLE_APPLE_REFRAME)
    include(${CMAKE_CURRENT_SOURCE_DIR}/apple_reframe/BuildHelper.cmake)
    target_sources(lfs_io PRIVATE apple_reframe.mm)
    set_source_files_properties(apple_reframe.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(lfs_io PUBLIC LFS_HAS_APPLE_REFRAME=1)
    target_link_libraries(lfs_io PRIVATE "-framework Foundation")
    add_dependencies(lfs_io lfs_reframe_helper)
else()
    target_sources(lfs_io PRIVATE apple_reframe_unavailable.cpp)
endif()

# Enable position-independent code for shared library linking (Python module)
set_target_properties(lfs_io PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Compiler options
target_compile_options(lfs_io PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_FRONTEND_VARIANT:GNU>>:-Wall -Wextra -Wpedantic>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>>:/W4>
)

# AVX2 support for ply.cpp
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)

    if (COMPILER_SUPPORTS_AVX2)
        target_compile_options(lfs_io PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma>
        )
        target_compile_definitions(lfs_io PRIVATE HAS_AVX2_SUPPORT)
    endif ()
endif ()

if(LFS_DEV_IMPORT_SOURCE_RESOURCES AND NOT BUILD_PORTABLE)
    target_compile_definitions(lfs_io PRIVATE
        LFS_DEV_VIEWER_SOURCE_DIR="${PROJECT_SOURCE_DIR}/src/visualizer/gui/resources/viewer")
endif()

if(NOT BUILD_PORTABLE)
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/io
            DESTINATION include)
endif()

message(STATUS "I/O module configured with SOG support")
message(STATUS "  WebP decoder library: ${WEBP_DECODE_LIB}")
message(STATUS "  Archive library: ${ARCHIVE_LIB}")

# Host decimation matches the double oracle without contracted FMAs.
set_source_files_properties(splat_decimate.cpp PROPERTIES
    COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>")
