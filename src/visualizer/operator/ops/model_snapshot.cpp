/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "model_snapshot.hpp"
#include "core/logger.hpp"
#include "core/splat_data_transform.hpp"
#include "training/trainer.hpp"
#include <cmath>

namespace lfs::vis::op {

    std::vector<geometry::RegistrationSplat> snapshotSplats(const core::SplatData& model) {
        constexpr size_t MAX_SPLATS = 1'500'000;
        const bool has_tree = model.lod_tree && model.lod_tree->has_tree();
        const auto leaves = has_tree ? core::make_lod_leaf_view(model) : nullptr;
        const auto& source = leaves ? *leaves : model;
        const size_t total = source.size();
        const size_t stride = (total + MAX_SPLATS - 1) / MAX_SPLATS;
        const size_t count = total == 0 ? 0 : (total + stride - 1) / stride;
        if (count == 0)
            return {};
        std::vector<int> rows(count);
        for (size_t i = 0; i < count; ++i)
            rows[i] = static_cast<int>(i * stride);
        const auto fetch = [&](const core::Tensor& tensor) {
            const auto index = core::Tensor::from_vector(rows, {count}, tensor.device());
            return tensor.index_select(0, index).cpu().contiguous();
        };
        const auto fetch_floats = [&](const core::Tensor& tensor) {
            const auto selected = fetch(tensor);
            return selected.dtype() == core::DataType::Float32 ? selected : selected.to(core::DataType::Float32).contiguous();
        };
        const auto means = fetch_floats(source.means_raw());
        const auto rotations = fetch_floats(source.rotation_raw());
        const auto scales = fetch_floats(source.scaling_raw());
        const auto opacities = fetch_floats(source.opacity_raw());
        const auto colors = fetch_floats(source.sh0_raw());
        const auto deleted = source.has_deleted_mask() && source.deleted_mask_matches_size()
                                 ? fetch(source.deleted()).to(core::DataType::Float32).contiguous()
                                 : core::Tensor{};
        const auto* const p = means.ptr<float>();
        const auto* const r = rotations.ptr<float>();
        const auto* const s = scales.ptr<float>();
        const auto* const o = opacities.ptr<float>();
        const auto* const c = colors.ptr<float>();
        const auto* const d = deleted.is_valid() ? deleted.ptr<float>() : nullptr;
        constexpr float SH_C0 = 0.28209479177387814f;

        std::vector<geometry::RegistrationSplat> out;
        out.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (d && d[i] != 0.0f)
                continue;
            out.push_back({
                .position = glm::vec3(p[3 * i], p[3 * i + 1], p[3 * i + 2]),
                .rotation = glm::quat(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]),
                .scale = glm::exp(glm::vec3(s[3 * i], s[3 * i + 1], s[3 * i + 2])),
                .color = glm::clamp(SH_C0 * glm::vec3(c[3 * i], c[3 * i + 1], c[3 * i + 2]) + 0.5f, 0.0f, 1.0f),
                .opacity = 1.0f / (1.0f + std::exp(-o[i])),
            });
        }
        return out;
    }

    ModelReadGuard::ModelReadGuard(training::Trainer* const trainer) : trainer_(trainer) {
        if (!trainer_)
            return;
        render_lock_ = std::shared_lock(trainer_->getRenderMutex());
        access_lock_ = std::shared_lock(trainer_->getModelAccessMutex());
        (void)trainer_->beginModelRead(stream_);
    }

    ModelReadGuard::~ModelReadGuard() {
        if (!trainer_)
            return;
        try {
            trainer_->endModelRead(stream_);
        } catch (const std::exception& e) {
            // The copies ended on the CPU, so nothing on the GPU is still reading.
            LOG_ERROR("A model read could not be closed: {}", e.what());
        }
    }

} // namespace lfs::vis::op
