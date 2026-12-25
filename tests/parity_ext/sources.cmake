# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

# Backend parity tests, appended to TEST_FILES. Paths are relative to tests.
if(LFS_TENSOR_VULKAN)
    list(APPEND TEST_FILES
        parity_ext/test_fast_fused.cpp
        parity_ext/test_gut.cpp
        parity_ext/test_lazy_adam.cpp
        parity_ext/test_training_image.cpp
        parity_ext/test_pose_draws.cpp
        parity_ext/test_row_ops.cpp
        parity_ext/test_splat_shape.cpp)
    # They read the state the Vulkan rasterizers keep between their calls.
    set_property(SOURCE parity_ext/test_fast_fused.cpp parity_ext/test_gut.cpp APPEND PROPERTY
        COMPILE_DEFINITIONS LFS_TENSOR_PRIVATE_ACCESS)
endif()
