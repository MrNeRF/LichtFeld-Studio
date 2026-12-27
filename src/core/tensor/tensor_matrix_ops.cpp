/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/logger.hpp"
#include "core/tensor_trace.hpp"
#include "internal/cuda_stream_context.hpp"
#include "internal/tensor_impl.hpp"
#include "internal/tensor_ops.hpp"

namespace lfs::core {

    namespace {

        // CPU matrix multiply: C = A @ B
        // A: [m, k], B: [k, n], C: [m, n]
        void cpu_matmul(const float* a, const float* b, float* c,
                        size_t m, size_t k, size_t n) {
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    float sum = 0.0f;
                    for (size_t l = 0; l < k; ++l) {
                        sum += a[i * k + l] * b[l * n + j];
                    }
                    c[i * n + j] = sum;
                }
            }
        }

    } // namespace

    Tensor Tensor::mm(const Tensor& other) const {
        tensor_contract::require_valid(
            *this, "mm", "left", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_valid(
            other, "mm", "right", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_dtype(
            *this, DataType::Float32, "mm", "left", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_dtype(
            other, DataType::Float32, "mm", "right", LFS_SOURCE_SITE_CURRENT());
        LFS_ASSERT_MSG(shape_.rank() == 2 && other.shape_.rank() == 2,
                       "mm requires rank-2 tensors");
        LFS_ASSERT_MSG(shape_[1] == other.shape_[0],
                       std::format("mm dimension mismatch: {}x{} @ {}x{}",
                                   shape_[0], shape_[1], other.shape_[0], other.shape_[1]));
        tensor_contract::require_same_device(
            *this, other, "mm", "left", "right", LFS_SOURCE_SITE_CURRENT());

        const size_t m = shape_[0];
        const size_t k = shape_[1];
        const size_t n = other.shape_[1];

        const Tensor& a = is_contiguous() ? *this : contiguous();
        const Tensor& b = other.is_contiguous() ? other : other.contiguous();

        // GPU: use tiled CUDA sgemm kernel
        if (device_ == Device::CUDA) {
            pin_operands({&a, &b});
            auto result = empty({m, n}, Device::CUDA, dtype_);
            prepare_inputs_for_stream({&a, &b}, result.stream());
            tensor_ops::launch_sgemm(a.ptr<float>(), b.ptr<float>(), result.ptr<float>(),
                                     m, n, k, result.stream());
            return result;
        }

        pin_operands({&a, &b});
        auto result = empty({m, n}, Device::CPU, dtype_);
        cpu_matmul(a.ptr<float>(), b.ptr<float>(), result.ptr<float>(), m, k, n);
        return result;
    }

    Tensor Tensor::bmm(const Tensor& other) const {
        tensor_contract::require_valid(
            *this, "bmm", "left", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_valid(
            other, "bmm", "right", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_dtype(
            *this, DataType::Float32, "bmm", "left", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_dtype(
            other, DataType::Float32, "bmm", "right", LFS_SOURCE_SITE_CURRENT());
        LFS_ASSERT_MSG(shape_.rank() == 3 && other.shape_.rank() == 3,
                       "bmm requires rank-3 tensors");
        LFS_ASSERT_MSG(shape_[0] == other.shape_[0],
                       "bmm batch dimensions must match");
        LFS_ASSERT_MSG(shape_[2] == other.shape_[1],
                       std::format("bmm dimension mismatch: {}x{} @ {}x{}",
                                   shape_[1], shape_[2], other.shape_[1], other.shape_[2]));
        tensor_contract::require_same_device(
            *this, other, "bmm", "left", "right", LFS_SOURCE_SITE_CURRENT());

        const size_t batch_size = shape_[0];
        const size_t m = shape_[1];
        const size_t k = shape_[2];
        const size_t n = other.shape_[2];

        // Empty outputs need no kernel launch. In particular, CUDA rejects a
        // batched grid with a zero-sized batch dimension.
        if (batch_size == 0 || m == 0 || n == 0) {
            return empty({batch_size, m, n}, device_, dtype_);
        }

        const Tensor& a = is_contiguous() ? *this : contiguous();
        const Tensor& b = other.is_contiguous() ? other : other.contiguous();

        // GPU: use tiled CUDA batched sgemm kernel
        if (device_ == Device::CUDA) {
            pin_operands({&a, &b});
            auto result = empty({batch_size, m, n}, Device::CUDA, dtype_);
            prepare_inputs_for_stream({&a, &b}, result.stream());
            tensor_ops::launch_sgemm_batched(a.ptr<float>(), b.ptr<float>(), result.ptr<float>(),
                                             batch_size, m, n, k, result.stream());
            return result;
        }

        pin_operands({&a, &b});
        auto result = empty({batch_size, m, n}, Device::CPU, dtype_);

        const float* a_data = a.ptr<float>();
        const float* b_data = b.ptr<float>();
        float* c_data = result.ptr<float>();

        const size_t a_stride = m * k;
        const size_t b_stride = k * n;
        const size_t c_stride = m * n;

        for (size_t batch = 0; batch < batch_size; ++batch) {
            cpu_matmul(a_data + batch * a_stride,
                       b_data + batch * b_stride,
                       c_data + batch * c_stride,
                       m, k, n);
        }

        return result;
    }

    Tensor Tensor::matmul(const Tensor& other) const {
        debug::OpTraceGuard trace(
            "matmul", *this, other, LFS_SOURCE_SITE_CURRENT());

        LFS_ASSERT_MSG(is_valid() && other.is_valid(),
                       "matmul requires valid tensors");
        LFS_ASSERT_MSG(dtype_ == DataType::Float32 && other.dtype_ == DataType::Float32,
                       "matmul currently supports only Float32 tensors");
        LFS_ASSERT_MSG(device_ == other.device_,
                       "matmul requires tensors on the same device");

        const Tensor& a = is_contiguous() ? *this : contiguous();
        const Tensor& b = other.is_contiguous() ? other : other.contiguous();

        // Vector dot product
        if (a.shape_.rank() == 1 && b.shape_.rank() == 1) {
            LFS_ASSERT_MSG(a.shape_[0] == b.shape_[0],
                           "matmul vector dimensions must match");
            return a.dot(b);
        }

        // Vector-matrix: [k] @ [k, n] -> [n]
        if (a.shape_.rank() == 1 && b.shape_.rank() == 2) {
            LFS_ASSERT_MSG(a.shape_[0] == b.shape_[0],
                           "matmul vector-matrix dimensions must match");
            return a.unsqueeze(0).mm(b).squeeze(0);
        }

        // Matrix-vector: [m, k] @ [k] -> [m]
        if (a.shape_.rank() == 2 && b.shape_.rank() == 1) {
            LFS_ASSERT_MSG(a.shape_[1] == b.shape_[0],
                           "matmul matrix-vector dimensions must match");
            return a.mm(b.unsqueeze(1)).squeeze(1);
        }

        // Matrix-matrix: [m, k] @ [k, n] -> [m, n]
        if (a.shape_.rank() == 2 && b.shape_.rank() == 2) {
            return a.mm(b);
        }

        // Batch matrix multiply: [B, m, k] @ [B, k, n] -> [B, m, n]
        if (a.shape_.rank() == 3 && b.shape_.rank() == 3) {
            LFS_ASSERT_MSG(a.shape_[2] == b.shape_[1],
                           "matmul batched matrix dimensions must match");
            const size_t a_batch = a.shape_[0];
            const size_t b_batch = b.shape_[0];
            LFS_ASSERT_MSG(a_batch == b_batch || a_batch == 1 || b_batch == 1,
                           std::format("matmul batch dimensions are not broadcastable: {} and {}",
                                       a_batch, b_batch));
            if (a_batch == b_batch) {
                return a.bmm(b);
            }

            const size_t batch = a_batch == 1 ? b_batch : a_batch;
            const size_t m = a.shape_[1];
            const size_t k = a.shape_[2];
            const size_t n = b.shape_[2];
            if (batch == 0 || m == 0 || n == 0) {
                return empty({batch, m, n}, device_, dtype_);
            }
            const long long stride_a = (a_batch == 1) ? 0LL : static_cast<long long>(m * k);
            const long long stride_b = (b_batch == 1) ? 0LL : static_cast<long long>(k * n);
            const long long stride_c = static_cast<long long>(m * n);
            if (device_ == Device::CUDA) {
                pin_operands({&a, &b});
                auto result = empty({batch, m, n}, Device::CUDA, dtype_);
                const cudaStream_t execution_stream =
                    prepare_inputs_for_stream({&a, &b}, result.stream());
                tensor_ops::launch_sgemm_batched_strided(
                    a.ptr<float>(), b.ptr<float>(), result.ptr<float>(),
                    batch, m, n, k, stride_a, stride_b, stride_c, execution_stream);
                return result;
            }
            pin_operands({&a, &b});
            auto result = empty({batch, m, n}, Device::CPU, dtype_);
            const float* a_data = a.ptr<float>();
            const float* b_data = b.ptr<float>();
            float* c_data = result.ptr<float>();
            for (size_t bi = 0; bi < batch; ++bi) {
                cpu_matmul(a_data + bi * static_cast<size_t>(stride_a),
                           b_data + bi * static_cast<size_t>(stride_b),
                           c_data + bi * static_cast<size_t>(stride_c),
                           m, k, n);
            }
            return result;
        }

        // 2D @ 3D: broadcast [m, k] @ [B, k, n] -> [B, m, n] without expanding A
        if (a.shape_.rank() == 2 && b.shape_.rank() == 3) {
            LFS_ASSERT_MSG(a.shape_[1] == b.shape_[1],
                           "matmul 2D @ 3D dimensions must match");
            const size_t batch = b.shape_[0];
            const size_t m = a.shape_[0];
            const size_t k = a.shape_[1];
            const size_t n = b.shape_[2];
            if (batch == 0 || m == 0 || n == 0) {
                return empty({batch, m, n}, device_, dtype_);
            }
            if (device_ == Device::CUDA) {
                pin_operands({&a, &b});
                auto result = empty({batch, m, n}, Device::CUDA, dtype_);
                const cudaStream_t execution_stream =
                    prepare_inputs_for_stream({&a, &b}, result.stream());
                tensor_ops::launch_sgemm_batched_strided(
                    a.ptr<float>(), b.ptr<float>(), result.ptr<float>(),
                    batch, m, n, k, 0LL,
                    static_cast<long long>(k * n),
                    static_cast<long long>(m * n),
                    execution_stream);
                return result;
            }
            pin_operands({&a, &b});
            auto result = empty({batch, m, n}, Device::CPU, dtype_);
            const float* a_data = a.ptr<float>();
            const float* b_data = b.ptr<float>();
            float* c_data = result.ptr<float>();
            for (size_t bi = 0; bi < batch; ++bi) {
                cpu_matmul(a_data, b_data + bi * k * n, c_data + bi * m * n, m, k, n);
            }
            return result;
        }

        // 3D @ 2D: broadcast [B, m, k] @ [k, n] -> [B, m, n] without expanding B
        if (a.shape_.rank() == 3 && b.shape_.rank() == 2) {
            LFS_ASSERT_MSG(a.shape_[2] == b.shape_[0],
                           "matmul 3D @ 2D dimensions must match");
            const size_t batch = a.shape_[0];
            const size_t m = a.shape_[1];
            const size_t k = b.shape_[0];
            const size_t n = b.shape_[1];
            if (batch == 0 || m == 0 || n == 0) {
                return empty({batch, m, n}, device_, dtype_);
            }
            if (device_ == Device::CUDA) {
                pin_operands({&a, &b});
                auto result = empty({batch, m, n}, Device::CUDA, dtype_);
                const cudaStream_t execution_stream =
                    prepare_inputs_for_stream({&a, &b}, result.stream());
                tensor_ops::launch_sgemm_batched_strided(
                    a.ptr<float>(), b.ptr<float>(), result.ptr<float>(),
                    batch, m, n, k,
                    static_cast<long long>(m * k),
                    0LL,
                    static_cast<long long>(m * n),
                    execution_stream);
                return result;
            }
            pin_operands({&a, &b});
            auto result = empty({batch, m, n}, Device::CPU, dtype_);
            const float* a_data = a.ptr<float>();
            const float* b_data = b.ptr<float>();
            float* c_data = result.ptr<float>();
            for (size_t bi = 0; bi < batch; ++bi) {
                cpu_matmul(a_data + bi * m * k, b_data, c_data + bi * m * n, m, k, n);
            }
            return result;
        }

        LFS_ASSERT_MSG(false,
                       std::format("matmul is unsupported for rank {} @ rank {}",
                                   a.shape_.rank(), b.shape_.rank()));
    }

    Tensor Tensor::dot(const Tensor& other) const {
        LFS_ASSERT_MSG(is_valid() && other.is_valid(),
                       "dot requires valid tensors");
        LFS_ASSERT_MSG(dtype_ == DataType::Float32 && other.dtype_ == DataType::Float32,
                       "dot currently supports only Float32 tensors");
        LFS_ASSERT_MSG(shape_.rank() == 1 && other.shape_.rank() == 1,
                       "dot requires rank-1 tensors");
        LFS_ASSERT_MSG(shape_[0] == other.shape_[0],
                       "dot vector dimensions must match");
        LFS_ASSERT_MSG(device_ == other.device_,
                       "dot requires tensors on the same device");

        const Tensor& a = is_contiguous() ? *this : contiguous();
        const Tensor& b = other.is_contiguous() ? other : other.contiguous();
        const size_t n = a.shape_[0];

        // GPU: Use optimized CUDA kernel
        if (device_ == Device::CUDA) {
            pin_operands({&a, &b});
            auto result = empty({}, Device::CUDA, dtype_);
            prepare_inputs_for_stream({&a, &b}, result.stream());
            tensor_ops::launch_dot_product(
                a.ptr<float>(),
                b.ptr<float>(),
                result.ptr<float>(),
                n,
                result.stream());
            return result;
        }

        // CPU: Simple loop
        pin_operands({&a, &b});
        float sum = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            sum += a.ptr<float>()[i] * b.ptr<float>()[i];
        }

        auto result = empty({1}, Device::CPU, dtype_);
        *result.ptr<float>() = sum;

        // Return as scalar (rank-0 view)
        Tensor scalar(result.data_ptr(), TensorShape(std::vector<size_t>{}), Device::CPU, dtype_);
        scalar.data_owner_ = result.data_owner_;
        scalar.storage_meta_ = result.storage_meta_;
        scalar.is_view_ = true;
        return scalar;
    }

} // namespace lfs::core
