/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/temporal_cuda.hpp"

#include "core/tensor.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "training/kernels/temporal_motion.hpp"

#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace lfs::training {
    namespace {
        using core::Tensor;

        constexpr size_t kWords = sizeof(TemporalMotion) / sizeof(std::int32_t);

        // The rows as TemporalMotion. An Int32 tensor need not be aligned for its doubles, so that is checked.
        TemporalMotion* motion_rows(const Tensor& tensor, const size_t count) {
            if (count == 0)
                return nullptr;
            auto* rows = Tensor(tensor).ptr<std::int32_t>();
            if (tensor.device() != core::Device::GPU || tensor.dtype() != core::DataType::Int32 || !tensor.is_contiguous() ||
                tensor.numel() != count * kWords || reinterpret_cast<std::uintptr_t>(rows) % alignof(TemporalMotion) != 0)
                throw std::invalid_argument("Temporal motion must be aligned contiguous Int32 rows on the GPU");
            return reinterpret_cast<TemporalMotion*>(rows);
        }

        void require_rows(const Tensor& means, const Tensor& rotations, const Tensor& logits, const size_t count) {
            const auto fits = [](const Tensor& tensor, const size_t floats) {
                return tensor.is_valid() && tensor.device() == core::Device::GPU && tensor.dtype() == core::DataType::Float32 &&
                       tensor.is_contiguous() && tensor.numel() == floats;
            };
            if (!fits(means, count * 3) || !fits(rotations, count * 4) || !fits(logits, count))
                throw std::invalid_argument("Temporal rows must be contiguous Float32 tensors on the GPU");
        }

        TemporalRasterRows<const float> in_rows(const gpu_ops::TemporalRowsIn& rows, const size_t count) {
            require_rows(rows.means, rows.rotations, rows.logits, count);
            return {rows.means.ptr<float>(), rows.rotations.ptr<float>(), rows.logits.ptr<float>()};
        }

        TemporalRasterRows<float> out_rows(const gpu_ops::TemporalRowsOut& rows, const size_t count) {
            require_rows(rows.means, rows.rotations, rows.logits, count);
            return {rows.means.ptr<float>(), rows.rotations.ptr<float>(), rows.logits.ptr<float>()};
        }

        cudaStream_t begin(const std::initializer_list<const Tensor*> inputs, const std::initializer_list<const Tensor*> outputs) {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            for (const auto& tensors : {inputs, outputs})
                for (const auto* tensor : tensors)
                    tensor->sync_to_stream(stream);
            return stream;
        }

        void end(const std::initializer_list<Tensor*> outputs, const cudaStream_t stream) {
            for (auto* tensor : outputs)
                tensor->set_stream(stream);
        }

        void deform(const gpu_ops::TemporalRowsIn& canonical, const Tensor& motion, const double seconds,
                    const gpu_ops::TemporalRowsOut& deformed, const double clip_opacity, const double opacity_cutoff) {
            const size_t count = canonical.means.size(0);
            if (count == 0)
                return;
            const auto source = in_rows(canonical, count);
            const auto target = out_rows(deformed, count);
            const auto* rows = motion_rows(motion, count);
            const auto stream = begin({&canonical.means, &canonical.rotations, &canonical.logits, &motion},
                                      {&deformed.means, &deformed.rotations, &deformed.logits});
            deform_temporal_rows(source, rows, count, seconds, target, stream, clip_opacity, opacity_cutoff);
            end({&deformed.means, &deformed.rotations, &deformed.logits}, stream);
        }

        void backward(const gpu_ops::TemporalRowsIn& canonical, const Tensor& motion, const double seconds,
                      const gpu_ops::TemporalRowsIn& deformed_gradient, const gpu_ops::TemporalRowsOut& canonical_gradient,
                      Tensor& motion_gradient) {
            const size_t count = canonical.means.size(0);
            if (count == 0)
                return;
            const auto source = in_rows(canonical, count), posed = in_rows(deformed_gradient, count);
            const auto target = out_rows(canonical_gradient, count);
            const auto* rows = motion_rows(motion, count);
            auto* row_gradients = motion_rows(motion_gradient, count);
            const auto stream = begin({&canonical.means, &canonical.rotations, &canonical.logits, &motion,
                                       &deformed_gradient.means, &deformed_gradient.rotations, &deformed_gradient.logits},
                                      {&canonical_gradient.means, &canonical_gradient.rotations, &canonical_gradient.logits, &motion_gradient});
            backward_temporal_rows(source, rows, count, seconds, posed, target, row_gradients, stream);
            end({&canonical_gradient.means, &canonical_gradient.rotations, &canonical_gradient.logits, &motion_gradient}, stream);
        }

        void step(Tensor& motion, Tensor& gradient, Tensor& first_moment, Tensor& second_moment,
                  const gpu_ops::TemporalAdamStep& options) {
            const size_t count = motion.size(0);
            if (count == 0)
                return;
            auto *rows = motion_rows(motion, count), *gradients = motion_rows(gradient, count);
            auto *first = motion_rows(first_moment, count), *second = motion_rows(second_moment, count);
            const auto stream = begin({}, {&motion, &gradient, &first_moment, &second_moment});
            step_temporal_motion(rows, gradients, first, second, count, options, stream);
            end({&motion, &gradient, &first_moment, &second_moment}, stream);
        }
    } // namespace

    const gpu_ops::TemporalOps& cuda_temporal_ops() {
        static const gpu_ops::TemporalOps ops{.deform = deform, .backward = backward, .step = step};
        return ops;
    }

} // namespace lfs::training
