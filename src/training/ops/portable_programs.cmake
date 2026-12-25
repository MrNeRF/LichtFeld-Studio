# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# GPU programs of the portable ops, added to lfs_training with lfs_add_gpu_program. Included after that target exists.

set(_gpu_address "${CMAKE_SOURCE_DIR}/src/core/include/core/gpu_address.slangh")
lfs_add_gpu_program(lfs_training coarse_downsample_program SOURCE ops/coarse_downsample.slang
    COMPUTE average_float average_depth average_bytes average_normals minimum_float minimum_bytes minimum_bool DEPENDS "${_gpu_address}")
lfs_add_gpu_program(lfs_training camera_loss_program SOURCE ops/camera_loss.slang COMPUTE update reset_trends
    DEPENDS "${_gpu_address}")
lfs_add_gpu_program(lfs_training mrnf_step_program SOURCE ops/mrnf_step.slang
    COMPUTE fold_step_stats update_opportunities peak_salience_rank accumulate_edge_scores max_error DEPENDS "${_gpu_address}")
lfs_add_gpu_program(lfs_training mrnf_burial_program SOURCE ops/mrnf_burial.slang
    COMPUTE need_partials need_scale fold_need retire_candidates DEPENDS "${_gpu_address}")
lfs_add_gpu_program(lfs_training mrnf_cells_program SOURCE ops/mrnf_cells.slang
    COMPUTE insert_cells accumulate_cells locate_candidates spend_cells DEPENDS "${_gpu_address}")
lfs_add_gpu_program(lfs_training radix_select_program SOURCE ops/radix_select.slang COMPUTE count_bins pick_bin
    DEPENDS "${_gpu_address}")
lfs_add_gpu_program(lfs_training structure_terms_program SOURCE ops/structure_terms.slang
    COMPUTE measured_weight residual_forward reduce residual_backward haar_from_image haar_from_level haar_forward haar_backward
            contrast_deficit DEPENDS "${_gpu_address}")
target_sources(lfs_training PRIVATE
    ops/mrnf_steps_portable.cpp
    ops/program_portable.cpp
    ops/radix_select_portable.cpp
    ops/structure_terms_portable.cpp
    ops/training_image_portable.cpp)
