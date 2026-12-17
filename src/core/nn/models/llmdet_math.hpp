/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/cuda_error.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include <cmath>
#include <numbers>

namespace lfs::core::nn::models::llmdet_detail {
    struct ScopedArenaUnbind {
        ActivationArena* prev = nullptr;
        explicit ScopedArenaUnbind(ActivationArena* arena) : prev(arena) {
            if (prev)
                ActivationArena::bind(nullptr);
        }
        ~ScopedArenaUnbind() {
            if (prev)
                ActivationArena::bind(prev);
        }
        ScopedArenaUnbind(const ScopedArenaUnbind&) = delete;
        ScopedArenaUnbind& operator=(const ScopedArenaUnbind&) = delete;
    };

    inline Tensor recapture_outside_arena(Tensor& slot, const Tensor& src, ActivationArena* arena) {
        const Tensor contig = src.is_contiguous() ? src : src.contiguous();
        const ScopedArenaUnbind unbind(arena);
        const cudaStream_t stream = getCurrentCUDAStream();
        if (!slot.is_valid() || slot.dtype() != contig.dtype() ||
            slot.device() != contig.device() || slot.shape() != contig.shape()) {
            slot = contig.clone();
        } else {
            slot.set_stream(stream);
            if (slot.data_ptr() != contig.data_ptr() && contig.bytes() > 0) {
                LFS_CUDA_CHECK(cudaMemcpyAsync(slot.data_ptr(), contig.data_ptr(),
                                               contig.bytes(), cudaMemcpyDeviceToDevice, stream));
            }
        }
        return slot;
    }

    inline Tensor make_sine_divisors(int features, float temperature, Device device) {
        std::vector<float> divisors(features / 2);
        for (int i = 0; i < features / 2; ++i)
            divisors[i] = std::pow(temperature, float(2 * i) / features);
        return Tensor::from_vector(divisors, {divisors.size()}, device);
    }

    inline Tensor sine_positions(const Tensor& positions, const Tensor& divisor) {
        const Tensor angles = positions * (2.f * std::numbers::pi_v<float>) / divisor;
        return Tensor::stack({angles.sin(), angles.cos()}, -1).flatten(-2, -1);
    }

    inline Tensor sine_positions(const Tensor& positions, int features, float temperature) {
        return sine_positions(positions, make_sine_divisors(features, temperature, positions.device()));
    }

    inline Tensor heads(const Tensor& x, int count) {
        return x.reshape({1, int(x.size(1)), count, int(x.size(2)) / count})
            .permute({0, 2, 1, 3})
            .contiguous();
    }
} // namespace lfs::core::nn::models::llmdet_detail
