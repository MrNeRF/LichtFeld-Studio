# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Add fastlfs backend
add_subdirectory(rasterization/fastgs)

# Add LibTorch-free gsplat backend
add_subdirectory(rasterization/gsplat)

# LibTorch-free CUDA kernels
set(LFS_TRAINING_KERNEL_SOURCES
    components/temporal_motion_cuda.cu
    strategies/telemetry.cu
    kernels/loss_tensor_contract.cpp
    kernels/camera_loss_heatmap.cu
    kernels/coarse_downsample.cu
    kernels/thin_structure.cu
    kernels/blob_seeding.cu
    kernels/gradient_residual.cu
    kernels/ssim.cu
    kernels/l1_loss.cu
    kernels/ssim_reduction.cu
    kernels/regularization.cu
    kernels/effective_rank_regularization.cu
    kernels/popspa.cu
    kernels/bilateral_grid_forward.cu
    kernels/bilateral_grid_backward.cu
    kernels/bilateral_grid_tv.cu
    kernels/ppisp.cu
    kernels/pruning_kernels.cu
    kernels/mcmc_kernels.cu
    kernels/mrnf_kernels.cu
    kernels/mrnf_growth_kernels.cu
    kernels/mrnf_retire_kernels.cu
    kernels/densification_kernels.cu
    kernels/morton_reorder_kernels.cu
    kernels/grad_alpha.cu
    kernels/depth_loss.cu
    kernels/normal_loss.cu
    kernels/normal_consistency_loss.cu
    kernels/roi_weight_map.cu
    kernels/corner_wedges.cu
    kernels/image_kernels.cu
    kernels/mask_preprocess.cu
    kernels/calibration_correction.cu
    kernels/multiview.cu
    kernels/background_sh.cu
    kernels/background_equirect.cu
    kernels/camera_ray_cache.cu
    kernels/camera_pose.cu
)

# Create CUDA kernels library
add_library(lfs_training_kernels STATIC ${LFS_TRAINING_KERNEL_SOURCES})

# The sky kernels share the FastGS shutter projection and its vector helpers.
set_property(SOURCE kernels/background_sh.cu APPEND PROPERTY INCLUDE_DIRECTORIES
    "${CMAKE_CURRENT_SOURCE_DIR}/rasterization/fastgs/utils")

target_include_directories(lfs_training_kernels
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(lfs_training_kernels
    PUBLIC
        lfs_core         # For lfs::core::Tensor (tensor merged into lfs_core)
        CUDA::cudart
        lfs_core_cuda    # q16 encode/decode kernels
)

set_target_properties(lfs_training_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
)

# CUDA compiler options for lfs_training_kernels
target_compile_options(lfs_training_kernels PRIVATE
    # CUDA device code + MSVC host compiler flags (Windows only)
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8 -Xcompiler=/D_CRT_SECURE_NO_WARNINGS --diag-suppress=27>

    # CUDA device code for non-Windows
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr>
)

if(MSVC)
    target_compile_definitions(lfs_training_kernels PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
endif()

# Shared depth-anchor fit + sidecar cache (reused by the preprocess CLI)
add_subdirectory(depth_anchor)

# Optimizer sources
set(TRAINING_NEW_SOURCES
    optimizer/adam_optimizer.cpp
    sh_value_codec.cpp
    sh_value_storage.cpp
    morton_reorder.cpp
    live_model_mutation_guard.cpp
    optimizer/scheduler.cpp
    losses/regularization.cpp
    losses/effective_rank_regularization.cpp
    losses/photometric_loss.cpp
    losses/mask_loss.cpp
    strategies/strategy_utils.cpp
    strategies/postprocess_compaction.cpp
    strategies/mcmc.cpp
    strategies/mrnf.cpp
    strategies/mrnf_growth.cpp
    strategies/mrnf_retire.cpp
    strategies/camera_clearance.cpp
    strategies/support_envelope.cpp
    strategies/blob_seeding.cpp
    strategies/strategy_factory.cpp
    strategies/improved_gs_plus.cpp
    rasterization/fast_rasterizer.cpp
    rasterization/gsplat_rasterizer.cpp
    rasterization/pop_scores.cpp
    components/config_serialization.cpp
    components/bilateral_grid.cpp
    components/ppisp.cpp
    components/calibration_correction.cpp
    components/corner_wedges.cpp
    components/background_sh.cpp
    components/equirect_yaw.cpp
    components/camera_pose_refinement.cpp
    components/capture_sessions.cpp
    components/ppisp_controller.cu
    components/ppisp_controller_pool.cu
    components/ppisp_file.cpp
    components/popspa_controller.cpp
    control/command_api.cpp
    metrics/compare_images.cpp
    metrics/eval_image_labels.cpp
    metrics/eval_mask.cpp
    metrics/eval_mask_kernels.cu
    metrics/flip.cu
    metrics/mesh_mask_kernels.cu
    metrics/metrics.cpp
        checkpoint.cpp
        project_snapshot_chapters.cpp
        training_snapshot_service.cpp
        progress.cpp
        training_cropbox_mask.cpp
        camera_outlier_detector.cpp
        trainer.cpp
        trainer_popspa.cpp
        lidar/lidar_prior_projection.cu
        lidar/lidar_solid_field.cu
        lidar/lidar_support_shell.cu
        lidar/lidar_freespace_carving.cu
        lidar/lidar_mono_fusion.cu
        noise_infill.cpp
        normal_auto_generate.cpp
        vram_ledger.cpp
        perf_bench.cpp
        telemetry_sink.cpp
        trainer_telemetry.cpp
    session_colors.cpp
    training_setup.cpp
)

# lfs_training - Training module with optimizer
add_library(lfs_training STATIC ${TRAINING_NEW_SOURCES})

target_include_directories(lfs_training
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src                   # For old training components (TODO: port)
        ${CMAKE_SOURCE_DIR}/src/training          # For old training components (TODO: port)
        ${CMAKE_SOURCE_DIR}/src/training/fastgs  # For adam_api.h (old)
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/fastgs/rasterization/include  # For rasterization_api.h
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/fastgs/optimizer/include
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/fastgs/utils
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization  # For gsplat headers
)
# indicators.hpp is an implementation detail of progress.cpp.
target_include_directories(lfs_training SYSTEM PRIVATE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/external>
)

# Link dependencies
target_link_libraries(lfs_training
    PUBLIC
        lfs_core                # Depends on new core module (SplatData, Tensor)
        lfs_diagnostics         # Live VRAM diagnostic accounting
        lfs_io                  # For CacheLoader, exporter, pipelined loader
        lfs_event_bridge        # Shared event bridge for cross-module singletons
        lfs_training_kernels    # LibTorch-free SSIM kernels
        fastlfs_backend         # LibTorch-free FastGS rasterization and optimizer kernels
        gsplat_backend_lfs      # LibTorch-free gsplat rasterization backend
    PRIVATE
        OpenSSL::Crypto
        lfs_video               # Input LUT of the dataset images
        lfs_depth_anchor        # Shared depth-anchor fit + sidecar cache
        lfs_preprocessing       # DA3 depth and normal auto-generate
        lfs_python_utils
        lfs_rendering           # Mesh2Splat for mesh initialization
)

# Set C++ standard
set_target_properties(lfs_training PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

message(STATUS "+------------------------------------------------------------------+")
message(STATUS "|  lfs_training - Training Module with Optimizer & Losses          |")
message(STATUS "+------------------------------------------------------------------+")
message(STATUS "  - Contains: AdamOptimizer, LR Schedulers, Losses (LibTorch-free API)")
message(STATUS "  - Namespace: lfs::training")
message(STATUS "  - Uses: CUDA kernels from gs_training_kernels, fastgs_backend")
