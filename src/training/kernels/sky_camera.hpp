/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "background_sh.hpp"
#include "lfs/training/ops/background.hpp"

#include <algorithm>

namespace lfs::training {

    // The kernels' view of `camera`, whose matrix must outlive it.
    [[nodiscard]] inline kernels::BackgroundShCamera native_sky_camera(const gpu_ops::SkyCamera& camera) {
        kernels::BackgroundShCamera view{
            .world_to_camera = camera.view.is_valid() ? camera.view.ptr<float>() : nullptr,
            .fx = camera.intrinsics.fx,
            .fy = camera.intrinsics.fy,
            .cx = camera.intrinsics.cx,
            .cy = camera.intrinsics.cy,
            .width = camera.image.w,
            .height = camera.image.h,
            .model = static_cast<int>(camera.model),
            .num_distortion = camera.num_distortion,
            .radial_limit = camera.radial_limit,
            .gut_max_angle = static_cast<float>(camera.gut_max_angle),
            .gut_max_angle_d = camera.gut_max_angle,
            .calibrated = camera.calibrated,
            .native_lens_domain = camera.native_lens_domain};
        std::ranges::copy(camera.distortion, view.distortion);
        return view;
    }

} // namespace lfs::training
