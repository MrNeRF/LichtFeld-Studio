# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Metadata, calibration, the mapping engine, LiDAR odometry and export build everywhere.
add_library(lfs_slam_core STATIC
    calibration.cpp
    image_sequence.cpp
    recording_metadata.cpp
    recording_calibration.cpp
    recording_playback.cpp
    rig_video.cpp
    rig_camera.cpp
    rig_frontend.cpp
    rig_self_calibration.cpp
    insv_metadata.cpp
    gpmf_metadata.cpp
    osmo_metadata.cpp
    srt_metadata.cpp
    tersus_mvp_s1.cpp
    vi_mcap.cpp
    vi_metric_align.cpp
    lidar/voxel_surfel_map.cpp
    lidar/ieskf.cpp
    lidar/loop_closure.cpp
    lidar/gnss_rtk.cpp
    lidar/colorized_cloud.cpp
    lidar/visual_lidar_refinement.cpp
    lidar_inertial_slam.cpp
    rig_depth.cpp
    engine/imu.cpp
    engine/geometry.cpp
    engine/place_db.cpp
    engine/map.cpp
    engine/optimizer.cpp
    engine/initializer.cpp
    engine/lens_selection.cpp
    engine/loop_reanchor.cpp
    engine/slam_engine.cpp
    capture_mask.cpp
    capture_motion.cpp
    capture_ops.cpp
    capture_source.cpp
    colmap_export.cpp
    session_control.cpp
    preview.cpp
    depth_sparse_check.cpp
    tracking_config.cpp)

target_include_directories(lfs_slam_core
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_include_directories(lfs_slam_core SYSTEM PRIVATE ${FFMPEG_INCLUDE_DIRS})
target_compile_features(lfs_slam_core PUBLIC cxx_std_23)
set_target_properties(lfs_slam_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(lfs_slam_core
    PUBLIC lfs_core lfs_io lfs_media lfs_preprocessing glm::glm Eigen3::Eigen
    PRIVATE
        lfs_video
        ${FFMPEG_LIBRARIES}
        nlohmann_json::nlohmann_json
        spdlog::spdlog
        TBB::tbb)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(lfs_slam_core INTERFACE
        "LINKER:--exclude-libs,libavcodec.a:libavformat.a:libavutil.a:libswscale.a:libswresample.a")
endif()

# lfs_slam names the complete library in either build.
if(NOT LFS_HAS_CUDA)
    target_sources(lfs_slam_core PRIVATE slam_gpu_unsupported.cpp)
    add_library(lfs_slam ALIAS lfs_slam_core)
    return()
endif()

# Video decoding, SIFT, dense depth and operator masks have CUDA implementations only.
add_library(lfs_slam_gpu STATIC
    video.cpp
    gpu_service.cpp
    tensor_sift.cpp
    sift_matcher.cpp
    depth.cpp
    session.cpp
    operator_mask.cpp
    rig_session.cpp
    tracker.cpp
    submap_merge.cpp)
target_include_directories(lfs_slam_gpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/training/include)
target_include_directories(lfs_slam_gpu SYSTEM PRIVATE ${FFMPEG_INCLUDE_DIRS})
set_target_properties(lfs_slam_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(lfs_slam_depth_kernels STATIC
    cuda/depth_fusion.cu
    cuda/learned_depth_refine.cu)
set_target_properties(lfs_slam_depth_kernels PROPERTIES
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    CUDA_STANDARD 20
    POSITION_INDEPENDENT_CODE ON)
target_link_libraries(lfs_slam_depth_kernels
    PUBLIC lfs_core glm::glm CUDA::cudart
    PRIVATE Eigen3::Eigen)

add_subdirectory(${PROJECT_SOURCE_DIR}/external/popsift ${PROJECT_BINARY_DIR}/external/popsift)
add_library(lfs_slam_sift_kernels STATIC
    cuda/klt_se2.cu
    cuda/sift_preprocess.cu
    cuda/sift_match.cu
    cuda/video_preprocess.cu)
set_target_properties(lfs_slam_sift_kernels PROPERTIES
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    CUDA_STANDARD 20
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(lfs_slam_sift_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lfs_slam_sift_kernels PUBLIC lfs_core CUDA::cudart PRIVATE fmt::fmt)
target_compile_definitions(lfs_slam_sift_kernels PRIVATE
    $<$<PLATFORM_ID:Windows>:FMT_UNICODE=0>)
target_compile_options(lfs_slam_sift_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr>)

if(TARGET zstd::libzstd)
    set(_slam_zstd_target zstd::libzstd)
else()
    set(_slam_zstd_target zstd::libzstd_static)
endif()

# Depth calibration shares the trainer's robust anchor fit, also in a build without the trainer.
if(TARGET lfs_depth_anchor)
    target_link_libraries(lfs_slam_gpu PRIVATE lfs_depth_anchor)
else()
    target_sources(lfs_slam_gpu PRIVATE ${PROJECT_SOURCE_DIR}/src/training/depth_anchor/depth_anchor_fit.cpp)
endif()
target_link_libraries(lfs_slam_gpu
    PUBLIC lfs_slam_core
    PRIVATE
        lfs_video
        lfs_slam_depth_kernels
        lfs_slam_sift_kernels
        lfs::popsift
        ${FFMPEG_LIBRARIES}
        nlohmann_json::nlohmann_json
        spdlog::spdlog
        TBB::tbb
        ${_slam_zstd_target}
        CUDA::cudart)

# The two archives need each other: lfs_slam_core calls the matcher and the video reader.
target_link_libraries(lfs_slam_core PRIVATE lfs_slam_gpu lfs_slam_sift_kernels CUDA::cudart)
add_library(lfs_slam ALIAS lfs_slam_gpu)
