/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "geometry/model_registration.hpp"
#include <shared_mutex>
#include <vector>

namespace lfs::training {
    class Trainer;
}

namespace lfs::vis::op {

    // Copies an even share of the splats to the CPU, in the frame of the model.
    [[nodiscard]] std::vector<geometry::RegistrationSplat> snapshotSplats(const core::SplatData& model);

    // Centers of an even share of the splats that are not deleted and more opaque than the limit, in the
    // frame of the model. Copies nothing else.
    [[nodiscard]] std::vector<glm::vec3> snapshotCenters(const core::SplatData& model, float min_opacity);

    // Keeps a trainer from writing its model for as long as this lives. The render lock holds the topology,
    // the access lock the values, and the read bracket orders GPU copies after the last optimizer step.
    class ModelReadGuard {
    public:
        explicit ModelReadGuard(training::Trainer* trainer);
        ~ModelReadGuard();
        ModelReadGuard(const ModelReadGuard&) = delete;
        ModelReadGuard& operator=(const ModelReadGuard&) = delete;

    private:
        training::Trainer* trainer_;
        cudaStream_t stream_ = core::getCurrentCUDAStream();
        core::Scene::LiveModelSharedLock render_lock_;
        std::shared_lock<std::shared_mutex> access_lock_;
    };

} // namespace lfs::vis::op
