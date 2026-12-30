/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "model_snapshot.hpp"
#include "core/logger.hpp"
#include "core/splat_data_transform.hpp"
#include "training/trainer.hpp"
#include <cmath>
#include <memory>

namespace lfs::vis::op {

    namespace {
        // An even share of the rows of a model, copied to the CPU one tensor at a time.
        class SnapshotRows {
        public:
            explicit SnapshotRows(const core::SplatData& model)
                : leaves_(model.lod_tree && model.lod_tree->has_tree() ? core::make_lod_leaf_view(model) : nullptr),
                  source_(leaves_ ? *leaves_ : model) {
                constexpr size_t MAX_SPLATS = 1'500'000;
                const size_t total = source_.size();
                const size_t stride = (total + MAX_SPLATS - 1) / MAX_SPLATS;
                rows_.resize(total == 0 ? 0 : (total + stride - 1) / stride);
                for (size_t i = 0; i < rows_.size(); ++i)
                    rows_[i] = static_cast<int>(i * stride);
            }
            [[nodiscard]] const core::SplatData& source() const { return source_; }
            [[nodiscard]] size_t count() const { return rows_.size(); }
            [[nodiscard]] core::Tensor floats(const core::Tensor& tensor) const {
                const auto index = core::Tensor::from_vector(rows_, {rows_.size()}, tensor.device());
                const auto selected = tensor.index_select(0, index).cpu().contiguous();
                return selected.dtype() == core::DataType::Float32 ? selected : selected.to(core::DataType::Float32).contiguous();
            }
            // Not valid when nothing is deleted.
            [[nodiscard]] core::Tensor deleted() const {
                return source_.has_deleted_mask() && source_.deleted().ndim() == 1 && static_cast<size_t>(source_.deleted().shape()[0]) == source_.size()
                           ? floats(source_.deleted())
                           : core::Tensor{};
            }

        private:
            std::shared_ptr<const core::SplatData> leaves_;
            const core::SplatData& source_;
            std::vector<int> rows_;
        };

        float opacityFromLogit(const float logit) { return 1.0f / (1.0f + std::exp(-logit)); }
    } // namespace

    std::vector<glm::vec3> snapshotCenters(const core::SplatData& model, const float min_opacity) {
        const SnapshotRows rows(model);
        if (rows.count() == 0)
            return {};
        const auto means = rows.floats(rows.source().means_raw());
        const auto opacities = rows.floats(rows.source().opacity_raw());
        const auto deleted = rows.deleted();
        const auto* const p = means.ptr<float>();
        const auto* const o = opacities.ptr<float>();
        const auto* const d = deleted.is_valid() ? deleted.ptr<float>() : nullptr;
        std::vector<glm::vec3> centers;
        centers.reserve(rows.count());
        for (size_t i = 0; i < rows.count(); ++i)
            if ((!d || d[i] == 0.0f) && opacityFromLogit(o[i]) > min_opacity)
                centers.emplace_back(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
        return centers;
    }

    std::vector<geometry::RegistrationSplat> snapshotSplats(const core::SplatData& model) {
        const SnapshotRows rows(model);
        const auto count = rows.count();
        if (count == 0)
            return {};
        const auto& source = rows.source();
        const auto means = rows.floats(source.means_raw());
        const auto rotations = rows.floats(source.rotation_raw());
        const auto scales = rows.floats(source.scaling_raw());
        const auto opacities = rows.floats(source.opacity_raw());
        const auto colors = rows.floats(source.sh0_raw());
        const auto deleted = rows.deleted();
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
                .opacity = opacityFromLogit(o[i]),
            });
        }
        return out;
    }

    ModelReadGuard::ModelReadGuard(training::Trainer* const trainer) : trainer_(trainer) {
        if (!trainer_)
            return;
        render_lock_ = core::Scene::LiveModelSharedLock(&trainer_->getRenderMutex());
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
