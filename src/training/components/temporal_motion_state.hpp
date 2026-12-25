/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/checkpoint_format.hpp"
#include "core/splat_data.hpp"
#include "core/temporal_splat_row.hpp"
#include "core/tensor.hpp"
#include "core/tensor_serialization.hpp"
#include "lfs/training/ops/registry.hpp"
#include "temporal_motion.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lfs::training {
    using gpu_ops::TemporalAdamRates;
    using gpu_ops::TemporalAdamStep;

    [[nodiscard]] inline const gpu_ops::TemporalOps& temporal_ops() {
        const auto backend = core::default_gpu_backend();
        const auto* ops = training_ops(backend).temporal;
        if (!ops)
            throw std::runtime_error(unavailable_training_family(backend, Family::Temporal)
                                         .value_or("Temporal training ops are unavailable"));
        return *ops;
    }

    inline core::TemporalSplatRow encode_temporal_motion_row(const std::int32_t* source, const size_t i) {
        TemporalMotion row;
        std::memcpy(static_cast<void*>(&row), source + i * (sizeof(row) / sizeof(std::int32_t)), sizeof(row));
        core::TemporalSplatRow values;
        auto out = values.begin();
        *out++ = row.center_seconds;
        *out++ = row.log_duration;
        *out++ = row.axial_quartic ? core::axial_quartic_motion_tag : (row.is_static ? 1.0 : 0.0);
        const auto write_vector = [&out](const glm::dvec3& v) {
            *out++ = v.x;
            *out++ = v.y;
            *out++ = v.z;
        };
        write_vector(row.anchor);
        write_vector(row.base.angular);
        write_vector(row.base.linear);
        for (const auto& residual : row.residuals) {
            write_vector(residual.angular);
            write_vector(residual.linear);
        }
        return values;
    }

    inline constexpr size_t temporal_motion_words = sizeof(TemporalMotion) / sizeof(std::int32_t);
    static_assert(sizeof(TemporalMotion) % sizeof(std::int32_t) == 0);

    inline void pack_temporal_motion_rows(const core::SplatData& source, std::int32_t* destination) {
        const bool temporal = source.has_temporal_motion();
        for (size_t i = 0; i < source.size(); ++i) {
            TemporalMotion motion;
            motion.is_static = true;
            if (temporal)
                motion = decode_temporal_motion_row((*source.temporal_rows)[i]);
            std::memcpy(destination + i * temporal_motion_words, &motion, sizeof(motion));
        }
    }

    struct TemporalRasterTensors {
        lfs::core::Tensor means, rotations, logits;
    };

    struct GsplatTemporalSample {
        // Contiguous GPU Int32 buffers with one aligned TemporalMotion per Gaussian.
        lfs::core::Tensor motion;
        lfs::core::Tensor gradient;
        double seconds = 0.0;
        // Optional forward storage owned by the synchronized training batch.
        TemporalRasterTensors* batch_pose = nullptr;
    };

    struct TemporalRasterRange {
        std::size_t count;
        double seconds;
        double clip_opacity = 1.0;
        double opacity_cutoff = 0.0;
    };

    inline void append_playback_ranges(std::vector<TemporalRasterRange>& ranges, size_t count,
                                       const core::TemporalPlaybackTimeline* timeline, double seconds) {
        const auto append = [&](size_t rows, double opacity, double cutoff) {
            if (!ranges.empty() && ranges.back().seconds == seconds &&
                ranges.back().clip_opacity == opacity && ranges.back().opacity_cutoff == cutoff)
                ranges.back().count += rows;
            else
                ranges.push_back({rows, seconds, opacity, cutoff});
        };
        if (!timeline) {
            append(count, 1.0, 0.0);
            return;
        }
        for (const auto& group : timeline->groups) {
            if (group.rows > count)
                throw std::invalid_argument("Invalid playback group size");
            append(group.rows, group.clip < 0 ? 1.0 : timeline->clips.at(group.clip).opacity(seconds * timeline->fps),
                   timeline->opacity_cutoff);
            count -= group.rows;
        }
        if (count)
            throw std::invalid_argument("Playback groups do not cover the model");
    }

    inline TemporalRasterTensors deform_temporal_tensors(
        const lfs::core::Tensor& means, const lfs::core::Tensor& rotations,
        const lfs::core::Tensor& logits, const GsplatTemporalSample& sample,
        const lfs::core::SplatTensorAllocator& allocate = {},
        std::span<const TemporalRasterRange> ranges = {}) {
        using namespace lfs::core;
        const auto count = means.size(0);
        const auto valid_buffer = [count](const Tensor& buffer) {
            return buffer.is_valid() && buffer.is_contiguous() &&
                   buffer.device() == Device::GPU && buffer.dtype() == DataType::Int32 &&
                   buffer.numel() == count * temporal_motion_words;
        };
        if (!std::isfinite(sample.seconds) || !valid_buffer(sample.motion) ||
            (sample.gradient.is_valid() && !valid_buffer(sample.gradient)))
            throw std::invalid_argument("Invalid temporal rasterizer sample");

        size_t covered = 0;
        for (const auto& range : ranges) {
            if (range.count > count - covered || !std::isfinite(range.seconds))
                throw std::invalid_argument("Invalid temporal rasterizer range");
            covered += range.count;
        }
        if (!ranges.empty() && covered != count)
            throw std::invalid_argument("Temporal rasterizer ranges do not cover all rows");

        const auto output = [&](const Tensor& source, const std::string_view name) {
            return allocate ? allocate(source.shape(), count, DataType::Float32, name)
                            : Tensor::empty(source.shape(), Device::GPU);
        };
        TemporalRasterTensors result{output(means, "splat.positions"),
                                     output(rotations, "splat.rotation"),
                                     output(logits, "splat.opacity")};
        const auto& ops = temporal_ops();
        const auto deform = [&](const size_t first, const size_t size, const double seconds, double opacity, double cutoff) {
            const auto rows = [&](const Tensor& tensor) { return tensor.slice(0, first, first + size); };
            auto out_means = rows(result.means), out_rotations = rows(result.rotations), out_logits = rows(result.logits);
            ops.deform({rows(means), rows(rotations), rows(logits)}, rows(sample.motion), seconds,
                       {out_means, out_rotations, out_logits}, opacity, cutoff);
        };
        if (ranges.empty()) {
            if (count > 0)
                deform(0, count, sample.seconds, 1.0, 0.0);
        } else {
            size_t first = 0;
            for (const auto& range : ranges) {
                if (range.count > 0)
                    deform(first, range.count, range.seconds, range.clip_opacity, range.opacity_cutoff);
                first += range.count;
            }
        }
        return result;
    }

    inline TemporalRasterTensors temporal_forward_pose(
        const lfs::core::Tensor& means, const lfs::core::Tensor& rotations,
        const lfs::core::Tensor& logits, const GsplatTemporalSample& sample) {
        if (!sample.batch_pose)
            return deform_temporal_tensors(means, rotations, logits, sample);
        auto& pose = *sample.batch_pose;
        if (!pose.means.is_valid())
            pose = deform_temporal_tensors(means, rotations, logits, sample);
        return pose;
    }

    // Chains the gradient of the posed rows back to the canonical rows and the motion, adding to both.
    inline void accumulate_temporal_gradients(
        const TemporalRasterTensors& canonical, const GsplatTemporalSample& sample,
        const TemporalRasterTensors& posed_grad, lfs::core::Tensor& means_grad,
        lfs::core::Tensor& rotation_grad, lfs::core::Tensor& opacity_grad) {
        auto motion_grad = sample.gradient;
        temporal_ops().backward({canonical.means, canonical.rotations, canonical.logits}, sample.motion, sample.seconds,
                                {posed_grad.means, posed_grad.rotations, posed_grad.logits},
                                {means_grad, rotation_grad, opacity_grad}, motion_grad);
    }

    class TemporalMotionState {
    public:
        explicit TemporalMotionState(std::span<const TemporalMotion> initial) {
            static_assert(std::is_trivially_copyable_v<TemporalMotion>);
            using namespace lfs::core;
            for (const auto& row : initial) {
                if (row.axial_quartic)
                    throw std::invalid_argument("Temporal training does not support axial quartic motion");
            }
            auto host = Tensor::empty({initial.size(), row_words}, Device::CPU, DataType::Int32);
            if (!initial.empty())
                std::memcpy(host.ptr<std::int32_t>(), initial.data(), initial.size_bytes());
            motion_ = host.gpu();
            gradient_ = Tensor::zeros_like(motion_);
            first_ = Tensor::zeros_like(motion_);
            second_ = Tensor::zeros_like(motion_);
        }

        static constexpr size_t bytes_per_gaussian = 4 * sizeof(TemporalMotion);

        void serialize(std::ostream& stream) const {
            static_assert(std::endian::native == std::endian::little && sizeof(double) == 8 &&
                          std::numeric_limits<double>::is_iec559);
            for (const auto* tensor : {&motion_, &first_, &second_}) {
                const auto host = tensor->cpu();
                const auto* source = host.ptr<std::int32_t>();
                for (size_t start = 0; start < host.size(0); start += block_rows) {
                    std::array<core::TemporalSplatRow, block_rows> block;
                    const size_t n = std::min(block_rows, host.size(0) - start);
                    for (size_t i = 0; i < n; ++i) {
                        block[i] = encode_temporal_motion_row(source, start + i);
                        if (!core::valid_temporal_splat_row(block[i]))
                            throw std::runtime_error("Invalid temporal checkpoint row " + std::to_string(start + i));
                    }
                    stream.write(reinterpret_cast<const char*>(block.data()), n * sizeof(block.front()));
                    if (!stream)
                        throw std::runtime_error("Failed to write temporal checkpoint rows");
                }
            }
        }

        [[nodiscard]] static std::unique_ptr<TemporalMotionState> deserialize(std::istream& stream,
                                                                              size_t count, uint32_t version) {
            using namespace lfs::core;
            auto state = std::unique_ptr<TemporalMotionState>(new TemporalMotionState());
            if (version >= CHECKPOINT_VERSION_PORTABLE_TEMPORAL_ROWS)
                TensorArchiveReader(stream).require_remaining_bytes(uint64_t{3} * count * sizeof(TemporalSplatRow), "temporal checkpoint rows");
            for (auto* tensor : {&state->motion_, &state->first_, &state->second_}) {
                auto host = Tensor::empty({count, row_words}, Device::CPU, DataType::Int32);
                read_temporal_checkpoint_block(stream, count, version, [&](size_t start, std::span<const TemporalSplatRow> rows) {
                    for (size_t i = 0; i < rows.size(); ++i) {
                        const auto value = decode_temporal_motion_row(rows[i]);
                        std::memcpy(host.ptr<int32_t>() + (start + i) * row_words, &value, sizeof(value));
                    }
                });
                *tensor = host.gpu();
            }
            state->gradient_ = Tensor::zeros_like(state->motion_);
            return state;
        }

        [[nodiscard]] GsplatTemporalSample sample(double seconds) const {
            return {motion_, gradient_, seconds};
        }

        [[nodiscard]] TemporalRasterTensors preview_pose(const core::SplatData& model, double seconds,
                                                         const core::SplatTensorAllocator& allocate = {}) const {
            return deform_temporal_tensors(model.means_raw(), model.rotation_raw(), model.opacity_raw(),
                                           {.motion = motion_, .gradient = {}, .seconds = seconds, .batch_pose = nullptr},
                                           allocate);
        }

        void step(const TemporalAdamStep& options) {
            temporal_ops().step(motion_, gradient_, first_, second_, options);
        }

        // Reuse the canonical model's relocation map. Source gradients and
        // moments belong to its previous opacity/scale and are reset as well.
        void relocate(const lfs::core::Tensor& source, const lfs::core::Tensor& destination,
                      const lfs::core::Tensor& inherited, const lfs::core::Tensor& zeros) {
            replace_rows(destination, inherited, zeros);
            reset_rows(source, zeros);
        }

        void replace_rows(const lfs::core::Tensor& destination, const lfs::core::Tensor& inherited,
                          const lfs::core::Tensor& zeros) {
            motion_.index_put_(destination, inherited);
            reset_rows(destination, zeros);
        }

        [[nodiscard]] static lfs::core::Tensor zero_rows(std::size_t count) {
            using namespace lfs::core;
            return Tensor::zeros({count, row_words}, Device::GPU, DataType::Int32);
        }

        void reserve_for_append(std::size_t count) {
            const auto required = motion_.size(0) + count;
            if (required <= motion_.capacity() && required <= gradient_.capacity() &&
                required <= first_.capacity() && required <= second_.capacity())
                return;
            // MRNF budgets the four motion tensors for the admitted row count.
            const auto capacity = required;
            for_each_row_tensor([capacity](lfs::core::Tensor& tensor) {
                if (tensor.capacity() >= capacity)
                    return;
                // Direct storage may append within capacity, but only its owner can replace it.
                auto grown = lfs::core::Tensor::zeros_direct(tensor.shape(), capacity, tensor.device(), tensor.dtype());
                grown.copy_from(tensor);
                tensor = std::move(grown);
            });
        }

        // Newly appended rows inherit motion while starting with fresh Adam state.
        void append_copies(const lfs::core::Tensor& inherited) {
            const auto first = motion_.size(0);
            const auto count = inherited.size(0);
            for_each_row_tensor([count](lfs::core::Tensor& tensor) { tensor.append_zeros(count); });
            motion_.slice(0, first, first + count).copy_from(inherited);
        }

        [[nodiscard]] lfs::core::Tensor gather_motion(const lfs::core::Tensor& source) const {
            return motion_.index_select(0, source);
        }

        void reset_rows(const lfs::core::Tensor& indices) {
            reset_rows(indices, zero_rows(indices.numel()));
        }

        void reset_rows(const lfs::core::Tensor& indices, const lfs::core::Tensor& zeros) {
            gradient_.index_put_(indices, zeros);
            first_.index_put_(indices, zeros);
            second_.index_put_(indices, zeros);
        }

        [[nodiscard]] TemporalMotionState select_rows(const lfs::core::Tensor& indices) const {
            auto selected = *this;
            selected.for_each_row_tensor([&](lfs::core::Tensor& rows) {
                rows = rows.index_select(0, indices);
            });
            return selected;
        }

        void for_each_row_tensor(const std::function<void(lfs::core::Tensor&)>& visit) {
            for (auto* tensor : {&motion_, &gradient_, &first_, &second_})
                visit(*tensor);
        }

    private:
        TemporalMotionState() = default;
        static constexpr size_t block_rows = 128;

        static_assert(sizeof(TemporalMotion) % sizeof(std::int32_t) == 0);
        static constexpr auto row_words = sizeof(TemporalMotion) / sizeof(std::int32_t);

        lfs::core::Tensor motion_, gradient_, first_, second_;
    };
} // namespace lfs::training
