// SPDX-License-Identifier: GPL-3.0-or-later
#include "calibration_correction.hpp"
#include "core/logger.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace lfs::training {
    using namespace core;

    CalibrationCorrection::CalibrationCorrection(int slots)
        : CalibrationCorrection(slots, training_step) {}

    CalibrationCorrection::CalibrationCorrection(int lens_slots, std::vector<int> slot_map, int batch_size)
        : step_(shared_training_step),
          slot_map_(std::move(slot_map)),
          shared_batch_size_(std::max(1, batch_size)),
          shared_accum_count_(static_cast<size_t>(std::max(0, lens_slots)), 0),
          field_(Tensor::zeros({static_cast<size_t>(lens_slots), size_t(grid), size_t(grid), 2}, Device::CUDA)) {}

    CalibrationCorrection::CalibrationCorrection(int slots, float step)
        : step_(step),
          field_(Tensor::zeros({static_cast<size_t>(slots), size_t(grid), size_t(grid), 2}, Device::CUDA)) {}

    int CalibrationCorrection::slot_for(const int photo_slot) const noexcept {
        if (slot_map_.empty())
            return photo_slot;
        if (photo_slot < 0 || static_cast<size_t>(photo_slot) >= slot_map_.size())
            return -1;
        return slot_map_[static_cast<size_t>(photo_slot)];
    }

    void CalibrationCorrection::set_loaded_field_cpu(Tensor field_cpu) {
        if (!field_cpu.is_valid() || field_cpu.numel() == 0) {
            loaded_field_cpu_ = {};
            return;
        }
        if (field_cpu.device() != Device::CPU)
            field_cpu = field_cpu.cpu();
        if (field_cpu.dtype() != DataType::Float32)
            field_cpu = field_cpu.to(DataType::Float32);
        loaded_field_cpu_ = field_cpu.contiguous();
    }

    float CalibrationCorrection::loaded_max_displacement_px_for_photo(const int photo_slot,
                                                                      const float fx_render,
                                                                      const float fy_render) const noexcept {
        if (!std::isfinite(fx_render) || !std::isfinite(fy_render))
            return std::numeric_limits<float>::infinity();
        if (!loaded_field_cpu_.is_valid() || loaded_field_cpu_.numel() == 0)
            return 0.0f;
        if (loaded_field_cpu_.device() != Device::CPU ||
            loaded_field_cpu_.dtype() != DataType::Float32 ||
            !loaded_field_cpu_.is_contiguous() ||
            loaded_field_cpu_.ndim() < 1) {
            return std::numeric_limits<float>::infinity();
        }
        const int slot = slot_for(photo_slot);
        const size_t num_slots = loaded_field_cpu_.shape()[0];
        if (slot < 0 || static_cast<size_t>(slot) >= num_slots || num_slots == 0)
            return std::numeric_limits<float>::infinity();
        const size_t floats_per_slot = loaded_field_cpu_.numel() / num_slots;
        const float sx = std::abs(fx_render) * 0.001f;
        const float sy = std::abs(fy_render) * 0.001f;
        const float* slot_ptr = loaded_field_cpu_.ptr<float>() + static_cast<size_t>(slot) * floats_per_slot;
        float max_px = 0.0f;
        for (size_t i = 0; i + 1 < floats_per_slot; i += 2) {
            const float dx = slot_ptr[i];
            const float dy = slot_ptr[i + 1];
            if (!std::isfinite(dx) || !std::isfinite(dy))
                return std::numeric_limits<float>::infinity();
            max_px = std::max(max_px, std::hypot(dx * sx, dy * sy));
        }
        return max_px;
    }

    void CalibrationCorrection::reset_shared_accumulators() {
        std::fill(shared_accum_count_.begin(), shared_accum_count_.end(), 0);
    }

    CalibrationCorrection::Lens CalibrationCorrection::lens(CameraModelType model, float fx, float fy, int width, int height) {
        // An equirectangular camera carries only a placeholder focal length.
        if (model == CameraModelType::EQUIRECTANGULAR)
            return {static_cast<float>(width / (2 * std::numbers::pi)), static_cast<float>(height / std::numbers::pi), true};
        return {fx, fy, false};
    }

    float CalibrationCorrection::update_scale(const int iteration, const int iterations) {
        if (iterations <= 0)
            return 0.f;
        // Smoothstep from full updates at halfway to fixed targets for the last quarter.
        const double t = std::clamp(3.0 - 4.0 * iteration / iterations, 0.0, 1.0);
        return static_cast<float>(t * t * (3.0 - 2.0 * t));
    }

    float CalibrationCorrection::shared_update_scale(const int iteration, const int iterations) {
        if (iterations <= 0)
            return 0.f;
        // Full updates through 40%, smoothstep taper to zero at 60%, frozen for the last 40%.
        const double t = std::clamp(3.0 - 5.0 * iteration / iterations, 0.0, 1.0);
        return static_cast<float>(t * t * (3.0 - 2.0 * t));
    }

    bool CalibrationCorrection::report_due(int iteration, int total_iterations, int start_iteration) {
        return iteration >= start_iteration &&
               (iteration == total_iterations || iteration % std::max(1, total_iterations / 15) == 0);
    }

    Tensor CalibrationCorrection::align_for_scoring(const Tensor& render, const Tensor& photo, const Tensor& mask,
                                                    Tensor& displacement, Tensor* raw) {
        struct Level {
            Tensor render, photo, mask;
        };
        // A brightness difference must not be explained by a shift along a weak gradient,
        // so the fit registers against the photograph lifted to the render's mean level.
        Tensor offset = render - photo;
        if (mask.is_valid()) {
            const Tensor included = mask.gt(0.f).to(DataType::Float32);
            const float share = included.mean().item();
            offset = share > 0.f ? (offset * included.unsqueeze(0)).mean({1, 2}, true) / share : Tensor{};
        } else {
            offset = offset.mean({1, 2}, true);
        }
        std::vector<Level> levels{{render.contiguous(), (offset.is_valid() ? photo + offset : photo).contiguous(),
                                   mask.is_valid() ? mask.contiguous() : Tensor{}}};
        const auto half = [](const Tensor& image) {
            return nn::avg_pool2d(image.unsqueeze(0), 2, 2, 2, 2, 0, 0).squeeze(0);
        };
        while (levels.size() < 4) {
            const auto& level = levels.back();
            if (std::min(level.render.shape()[1], level.render.shape()[2]) / 2 < 48)
                break;
            // Only fully included boxes can contribute a coarse registration residual.
            Tensor included;
            if (level.mask.is_valid())
                included = half(level.mask.gt(0.f).to(DataType::Float32).unsqueeze(0)).squeeze(0).ge(1.f);
            levels.push_back({half(level.render), half(level.photo), std::move(included)});
        }

        CalibrationCorrection fit(1, scoring_step);
        Tensor unused_mask, structure, edge, no_gradient;
        auto sample = [&](const Tensor& source, float scale) {
            return fit.sample_image(0, scale, scale, 0, 0, source, source, unused_mask, structure, edge, true);
        };
        for (int level = static_cast<int>(levels.size()) - 1; level >= 0; --level) {
            const auto& images = levels[level];
            images.photo.sync_to_stream(getCurrentCUDAStream());
            if (images.mask.is_valid())
                images.mask.sync_to_stream(getCurrentCUDAStream());
            // The field stays in full-resolution pixels across all pyramid levels.
            for (int iteration = 0; iteration < 10; ++iteration) {
                sample(images.render, std::ldexp(1.f, -level));
                fit.accumulate(images.photo, no_gradient, images.mask, 0.f);
                fit.update();
            }
        }
        displacement = fit.field_;
        if (raw && raw->is_valid()) {
            sample(raw->contiguous(), 1.f);
            *raw = std::move(fit.image_);
        }
        return sample(levels.front().render, 1.f);
    }

    void CalibrationCorrection::report(int iteration) const {
        const auto field = field_.to_vector();
        std::vector<float> lengths;
        size_t moved = 0;
        constexpr int stride = 2 * grid * grid;
        for (size_t row = 0; row < field.size(); row += stride) {
            if (std::all_of(field.begin() + row, field.begin() + row + stride, [](float v) { return v == 0; }))
                continue;
            ++moved;
            for (size_t i = row; i < row + stride; i += 2)
                lengths.push_back(std::hypot(field[i], field[i + 1]));
        }
        if (lengths.empty())
            lengths.push_back(0);
        std::sort(lengths.begin(), lengths.end());
        if (is_shared()) {
            LOG_INFO("Calibration correction (shared per-lens) at {}: {} of {} lens rows moved (batch={}), |u| median {:.4f}, p95 {:.4f}, max {:.4f} mrad",
                     iteration, moved, field_.shape()[0], shared_batch_size_,
                     lengths[(lengths.size() - 1) / 2], lengths[(lengths.size() - 1) * 95 / 100], lengths.back());
        } else {
            LOG_INFO("Calibration correction at {}: {} rows moved, |u| median {:.4f}, p95 {:.4f}, max {:.4f} mrad",
                     iteration, moved, lengths[(lengths.size() - 1) / 2], lengths[(lengths.size() - 1) * 95 / 100], lengths.back());
        }
    }
} // namespace lfs::training
