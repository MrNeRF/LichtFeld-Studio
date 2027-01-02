# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

find_package(PkgConfig REQUIRED)
pkg_check_modules(SLAM_FFMPEG REQUIRED IMPORTED_TARGET libavcodec libavformat libswscale libavutil)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(lfs_slam STATIC
    calibration.cpp
    image_sequence.cpp
    recording_metadata.cpp
    recording_calibration.cpp
    recording_playback.cpp
    video.cpp
    rig_video.cpp
    rig_camera.cpp
    rig_frontend.cpp
    rig_self_calibration.cpp
    insv_metadata.cpp
    gpmf_metadata.cpp
    companion_telemetry.cpp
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
    rig_session.cpp
    rig_depth.cpp
    sift_matcher.cpp
    engine/imu.cpp
    engine/geometry.cpp
    engine/place_db.cpp
    engine/map.cpp
    engine/optimizer.cpp
    engine/initializer.cpp
    engine/lens_selection.cpp
    engine/loop_reanchor.cpp
    engine/slam_engine.cpp
    tracker.cpp
    capture_mask.cpp
    capture_motion.cpp
    capture_ops.cpp
    capture_clip_export.cpp
    capture_source.cpp
    operator_mask.cpp
    colmap_export.cpp
    session.cpp
    preview.cpp
    depth.cpp
    depth_sparse_check.cpp
    gpu_service.cpp
    sky_mask_tracker.cpp
    submap_merge.cpp
    tensor_sift.cpp)

target_include_directories(lfs_slam
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_compile_features(lfs_slam PUBLIC cxx_std_23)
set_target_properties(lfs_slam PROPERTIES POSITION_INDEPENDENT_CODE ON)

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
    cuda/ba_pcg_cuda.cu
    cuda/klt_se2.cu
    cuda/rig_visibility_cuda.cu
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

target_link_libraries(lfs_slam
    PUBLIC lfs_core lfs_io glm::glm Eigen3::Eigen
    PRIVATE
        lfs_video
        lfs_preprocessing
        lfs_training_kernels
        lfs_slam_depth_kernels
        lfs_slam_sift_kernels
        lfs::popsift
        PkgConfig::SLAM_FFMPEG
        nlohmann_json::nlohmann_json
        spdlog::spdlog
        TBB::tbb
        ${_slam_zstd_target})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(lfs_slam INTERFACE
        "LINKER:--exclude-libs,libavcodec.a:libavformat.a:libavutil.a:libswscale.a:libswresample.a")
endif()
