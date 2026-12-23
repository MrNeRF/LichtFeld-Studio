/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/assert.hpp"
#include "core/tensor.hpp"
#include <cstddef>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

namespace lfs::training::kernels {

    // Non-owning contiguous image view supporting Float32 and Float16 storage without
    // duplicating kernel templates or exposing CUDA FP16 headers to pure C++ callers.
    struct FloatImageView {
        const void* data = nullptr;
        bool fp16 = false;

        FloatImageView() = default;
        FloatImageView(const float* p) noexcept : data(p), fp16(false) {}
        FloatImageView(const void* p, const bool is_fp16) noexcept : data(p), fp16(is_fp16) {}
        explicit FloatImageView(const lfs::core::Tensor& t) {
            if (!t.is_valid())
                return;
            LFS_ASSERT_MSG(t.device() == lfs::core::Device::CUDA,
                           "FloatImageView requires a CUDA tensor");
            LFS_ASSERT_MSG(t.dtype() == lfs::core::DataType::Float32 ||
                               t.dtype() == lfs::core::DataType::Float16,
                           "FloatImageView requires Float32 or Float16 storage");
            data = t.data_ptr();
            LFS_ASSERT_MSG(t.is_contiguous(), "FloatImageView requires contiguous storage");
            fp16 = (t.dtype() == lfs::core::DataType::Float16);
        }

        [[nodiscard]] explicit operator bool() const noexcept { return data != nullptr; }

#ifdef __CUDACC__
        __device__ __forceinline__ float load(const size_t idx) const {
            return fp16 ? __half2float(static_cast<const __half*>(data)[idx])
                        : static_cast<const float*>(data)[idx];
        }
#endif
    };

    struct MutableFloatImageView {
        void* data = nullptr;
        bool fp16 = false;

        MutableFloatImageView() = default;
        MutableFloatImageView(float* p) noexcept : data(p), fp16(false) {}
        MutableFloatImageView(void* p, const bool is_fp16) noexcept : data(p), fp16(is_fp16) {}
        explicit MutableFloatImageView(lfs::core::Tensor& t) {
            if (!t.is_valid())
                return;
            LFS_ASSERT_MSG(t.device() == lfs::core::Device::CUDA,
                           "MutableFloatImageView requires a CUDA tensor");
            LFS_ASSERT_MSG(t.dtype() == lfs::core::DataType::Float32 ||
                               t.dtype() == lfs::core::DataType::Float16,
                           "MutableFloatImageView requires Float32 or Float16 storage");
            data = t.data_ptr();
            LFS_ASSERT_MSG(t.is_contiguous(), "MutableFloatImageView requires contiguous storage");
            fp16 = (t.dtype() == lfs::core::DataType::Float16);
        }

        [[nodiscard]] explicit operator bool() const noexcept { return data != nullptr; }

#ifdef __CUDACC__
        __device__ __forceinline__ float load(const size_t idx) const {
            return fp16 ? __half2float(static_cast<const __half*>(data)[idx])
                        : static_cast<const float*>(data)[idx];
        }

        __device__ __forceinline__ void store(const size_t idx, const float value) const {
            if (fp16) {
                const float safe = isfinite(value) ? fminf(65504.0f, fmaxf(-65504.0f, value)) : value;
                static_cast<__half*>(data)[idx] = __float2half_rn(safe);
            } else {
                static_cast<float*>(data)[idx] = value;
            }
        }
#endif
    };

} // namespace lfs::training::kernels
