# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# CUDA LiDAR kernels, appended to LFS_TRAINING_KERNEL_SOURCES. Included only in CUDA builds. Paths are relative to
# src/training.
list(APPEND LFS_TRAINING_KERNEL_SOURCES
        kernels/lidar/lidar_freespace_carving.cu
        kernels/lidar/lidar_mono_fusion.cu
        kernels/lidar/lidar_prior_projection.cu
        kernels/lidar/lidar_solid_field.cu
        kernels/lidar/lidar_support_shell.cu
)
