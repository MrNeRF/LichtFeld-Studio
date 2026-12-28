/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "telemetry.cuh"
#include <math_constants.h>

namespace lfs::training {
    namespace {
        __global__ void accumulate(LossInputs inputs, float* output, float weight, bool reset) {
            const int i = threadIdx.x;
            if (i == int(LossTerm::RegionWeight)) {
                output[i] = inputs.ptr[i] ? *inputs.ptr[i] : 1.f;
                return;
            }
            const float x = inputs.ptr[i] ? *inputs.ptr[i] : 0.f;
            output[i] = (reset ? 0.f : output[i]) + x * weight;
        }

        __global__ void gather(const float* logits, const float* scales, const bool* deleted,
                               size_t count, float4* samples, int n) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const size_t j = i * count / n;
            samples[i] = make_float4(deleted && deleted[j] ? CUDART_NAN_F : logits[j],
                                     scales[3 * j], scales[3 * j + 1], scales[3 * j + 2]);
        }
    } // namespace

    void pack_losses(LossInputs inputs, float* output, float weight, bool reset, cudaStream_t stream) {
        accumulate<<<1, loss_count, 0, stream>>>(inputs, output, weight, reset);
    }

    void sample_splats(const float* logits, const float* scales, const bool* deleted, size_t count,
                       float* samples, int n, cudaStream_t stream) {
        gather<<<(n + 255) / 256, 256, 0, stream>>>(logits, scales, deleted, count,
                                                   reinterpret_cast<float4*>(samples), n);
    }
} // namespace lfs::training
