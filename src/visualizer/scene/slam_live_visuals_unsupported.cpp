/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/slam_live_visuals.hpp"

#include <stdexcept>

namespace lfs::vis {

    namespace {
        [[noreturn]] void throwUnsupported() {
            throw std::runtime_error("Live SLAM visuals need a build with CUDA");
        }
    } // namespace

    bool slamLiveVisualsSupported(const core::Tensor&) noexcept {
        return false;
    }

    void launchSlamLiveSurfaceDisplay(const float*, const float*, const float*, const float*, float*, float*,
                                      const SlamSurfaceDisplayParams&, core::TensorExecutionTarget) {
        throwUnsupported();
    }

    void launchSlamInitBirthTimes(const float*, float*, const SlamWavefrontInitParams&,
                                  core::TensorExecutionTarget) {
        throwUnsupported();
    }

} // namespace lfs::vis
