# PopSift 0.10.0 is vendored so sfm-extract has no runtime or package-manager
# dependency on a feature extractor. The source files remain MPL-2.0; see
# COPYING.md and PROVENANCE.md in this directory.

find_package(Threads REQUIRED)

add_library(lfs_popsift STATIC
    popsift/popsift.cu
    popsift/features.cu
    popsift/sift_constants.cu
    popsift/sift_conf.cu
    popsift/gauss_filter.cu
    popsift/s_image.cu
    popsift/sift_pyramid.cu
    popsift/sift_octave.cu
    popsift/s_pyramid_build.cu
    popsift/s_pyramid_build_aa.cu
    popsift/s_pyramid_build_ai.cu
    popsift/s_pyramid_build_ra.cu
    popsift/s_pyramid_fixed.cu
    popsift/sift_extremum.cu
    popsift/s_extrema.cu
    popsift/s_orientation.cu
    popsift/s_filtergrid.cu
    popsift/sift_desc.cu
    popsift/s_desc_loop.cu
    popsift/s_desc_iloop.cu
    popsift/s_desc_grid.cu
    popsift/s_desc_igrid.cu
    popsift/s_desc_notile.cu
    popsift/s_desc_vlfeat.cu
    popsift/common/assist.cu
    popsift/common/plane_2d.cu
    popsift/common/write_plane_2d.cu
    popsift/common/debug_macros.cu
    popsift/common/device_prop.cu
)

add_library(lfs::popsift ALIAS lfs_popsift)

target_include_directories(lfs_popsift PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfs_popsift PUBLIC CUDA::cudart Threads::Threads)

set_target_properties(lfs_popsift PROPERTIES
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(lfs_popsift PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g ${LFS_CUDA_DEVICE_DEBUG_FLAGS} -lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 --prec-div=true --prec-sqrt=true>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>>:-Xcompiler=/utf-8>
)

if(MSVC)
    target_compile_definitions(lfs_popsift PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
endif()
