/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/tensor_image.hpp"
namespace lfs::core::internal::warp_math {
    inline bool is_identity_resample(const UndistortParams& params) {
        if (params.view || params.model_type != CameraModelType::PINHOLE ||
            params.src_width != params.dst_width ||
            params.src_height != params.dst_height ||
            params.src_fx != params.dst_fx || params.src_fy != params.dst_fy ||
            params.src_cx != params.dst_cx || params.src_cy != params.dst_cy) {
            return false;
        }
        for (int i = 0; i < params.num_distortion; ++i) {
            if (params.distortion[i] != 0.0f)
                return false;
        }
        return true;
    }

} // namespace lfs::core::internal::warp_math
