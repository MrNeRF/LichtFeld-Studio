/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/native_lens.hpp"
#include "core/tensor.hpp"
#include "lfs/training/ops/geometry_types.hpp"

#include <algorithm>
#include <cstddef>

namespace lfs::training {

    // The camera's lens as the GPU projection models it; pinhole once undistortion is prepared.
    // Header-only so preprocessing has it in builds without the trainer.
    [[nodiscard]] inline kernels::DepthCameraProjection photograph_projection(const lfs::core::Camera& cam) {
        kernels::DepthCameraProjection p;
        p.model = static_cast<int>(cam.camera_model_type());
        auto copy = [](const lfs::core::Tensor& tensor, float* out, size_t count) {
            if (!tensor.is_valid() || !tensor.numel())
                return;
            const auto host = tensor.cpu().contiguous();
            std::copy_n(host.ptr<float>(), std::min(count, host.numel()), out);
        };
        copy(cam.radial_distortion(), p.radial, 6);
        if (cam.camera_model_type() == lfs::core::CameraModelType::THIN_PRISM_FISHEYE)
            copy(cam.tangential_distortion(), p.thin_prism, 4);
        else
            copy(cam.tangential_distortion(), p.tangential, 2);
        return p;
    }

    [[nodiscard]] inline kernels::DepthCameraProjection depth_camera_projection(const lfs::core::Camera& cam,
                                                                                const bool native = true) {
        if (cam.is_undistort_prepared())
            return {.pinhole_ray_distance = lfs::core::keeps_ray_distance(cam.undistort_params())};
        auto projection = photograph_projection(cam);
        // Standalone preprocessing also handles photographs outside the FastGS lens set.
        if (native)
            projection.native = core::resolve_native_lens(cam).value_or(core::NativeLens{});
        return projection;
    }

} // namespace lfs::training
