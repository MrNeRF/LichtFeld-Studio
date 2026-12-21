#include "core/cuda/mask_normalization.cuh"
#include <type_traits>
/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-FileCopyrightText: 2025 Youyu Chen (original Lanczos implementation)
 * SPDX-License-Identifier: GPL-3.0-or-later
 * SPDX-License-Identifier: MIT (original Lanczos implementation)
 */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_memory_guard.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "lanczos_resize.hpp"

#include <climits>
#include <cmath>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <limits>
#include <optional>

#define BLOCK_X      16
#define BLOCK_Y      16
#define NUM_CHANNELS 3

namespace {
    constexpr int THREE_CLASS_RESIZE_QUADRATURE_CAP = 64;

    int three_class_resize_quadrature_count(const int input_extent, const int output_extent) {
        const double span = static_cast<double>(input_extent) / static_cast<double>(output_extent);
        if (!std::isfinite(span) || span <= 0.0)
            return 0;
        if (span >= static_cast<double>(THREE_CLASS_RESIZE_QUADRATURE_CAP))
            return THREE_CLASS_RESIZE_QUADRATURE_CAP;
        const double rounded_up = std::ceil(span);
        if (!std::isfinite(rounded_up) || rounded_up < 1.0 ||
            rounded_up > static_cast<double>(INT_MAX))
            return 0;
        return static_cast<int>(rounded_up);
    }
} // namespace

namespace cg = cooperative_groups;

namespace {
    template <int Channels>
    __device__ bool prior_valid(const float* src, size_t i, size_t plane) {
        if constexpr (Channels == 1) {
            return isfinite(src[i]) && src[i] > 0.0f;
        } else {
            const float x = src[i], y = src[plane + i], z = src[2 * plane + i];
            // Matches kNormalLossMinPriorNorm, including quantized neutral PNGs.
            return isfinite(x) && isfinite(y) && isfinite(z) && x * x + y * y + z * z >= 0.25f;
        }
    }

    template <int Channels>
    __global__ void resize_prior_kernel(const float* src, float* dst, int sw, int sh, int dw, int dh) {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= dw || y >= dh)
            return;
        const size_t sp = static_cast<size_t>(sw) * sh, dp = static_cast<size_t>(dw) * dh;
        const size_t out = static_cast<size_t>(y) * dw + x;
        const float sx = fmaxf(0.0f, fminf(sw - 1.0f, (x + 0.5f) * sw / dw - 0.5f));
        const float sy = fmaxf(0.0f, fminf(sh - 1.0f, (y + 0.5f) * sh / dh - 0.5f));
        const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
        const size_t nearest = static_cast<size_t>(static_cast<int>(sy + 0.5f)) * sw + static_cast<int>(sx + 0.5f);
        float value[Channels] = {}, weight = 0.0f;
        if (prior_valid<Channels>(src, nearest, sp)) {
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < 2; ++i) {
                    const size_t index = static_cast<size_t>(min(y0 + j, sh - 1)) * sw + min(x0 + i, sw - 1);
                    if (!prior_valid<Channels>(src, index, sp))
                        continue;
                    const float w = (i ? sx - x0 : 1.0f - (sx - x0)) * (j ? sy - y0 : 1.0f - (sy - y0));
                    weight += w;
                    for (int c = 0; c < Channels; ++c)
                        value[c] += w * src[c * sp + index];
                }
            }
        }
        if constexpr (Channels == 3) {
            const float norm = sqrtf(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
            weight = norm > 1e-8f ? norm : 0.0f;
        }
        for (int c = 0; c < Channels; ++c)
            dst[c * dp + out] = weight > 1e-8f ? value[c] / weight : 0.0f;
    }

    struct CoefficientLayout {
        uint32_t stride;
        size_t count;
    };

    std::optional<CoefficientLayout> coefficient_layout(
        const int input_size,
        const int output_size,
        const int kernel_size) {
        if (input_size <= 0 || output_size <= 0 || kernel_size <= 0) {
            return std::nullopt;
        }

        const long double support =
            2.0L * static_cast<long double>(kernel_size) * input_size / output_size;
        const long double stride_value = std::ceil(support) + 1.0L;
        if (!std::isfinite(stride_value) || stride_value > std::numeric_limits<uint32_t>::max()) {
            return std::nullopt;
        }

        const auto stride = static_cast<uint32_t>(stride_value);
        const auto output_count = static_cast<size_t>(output_size);
        if (stride > std::numeric_limits<uint32_t>::max() / output_count) {
            return std::nullopt;
        }
        const size_t count = output_count * stride;
        if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
            return std::nullopt;
        }
        return CoefficientLayout{.stride = stride, .count = count};
    }

    lfs::core::CudaDeviceMemory<float> allocate_coefficients(
        const size_t count,
        const std::string_view axis) {
        float* pointer = nullptr;
        const cudaError_t status = cudaMalloc(&pointer, count * sizeof(float));
        if (status != cudaSuccess) {
            LFS_ENSURE_CUDA_SUCCESS_MSG(
                status,
                "cudaMalloc(Lanczos coefficients)",
                lfs::core::detail::format_cuda_safe(
                    "axis={}, element_count={}, requested_bytes={}",
                    axis, count, count * sizeof(float)));
        }

        lfs::core::CudaDeviceMemory<float> allocation;
        allocation.reset(pointer, count);
        return allocation;
    }

    template <typename T>
    struct PixelTraits;

    template <>
    struct PixelTraits<uint8_t> {
        __device__ __forceinline__ static float load_and_normalize(const uint8_t* ptr, int idx) {
            return static_cast<float>(ptr[idx]) / 255.0f;
        }
    };

    template <>
    struct PixelTraits<float> {
        __device__ __forceinline__ static float load_and_normalize(const float* ptr, int idx) {
            return ptr[idx];
        }
    };

} // namespace

namespace lfs::core {
    namespace detail {

        __device__ float sinc(const float x) {
            if (fabsf(x) < 1e-12f)
                return 1.0f;
            return sinf(M_PI * x) / (M_PI * x);
        }

        __device__ float lanczos_kernel(const float x, const float a) {
            if (x <= -a || x >= a)
                return 0.0f;
            return sinc(x) * sinc(x / a);
        }

        // The coefficient table and every resample kernel must agree on each sample's support, or a kernel reads
        // a weight the table never wrote. Explicit rounding stops the compiler from contracting the copies differently.
        __device__ __forceinline__ int2 lanczos_support(const int output_idx, const int input_size,
                                                        const int output_size, const int kernel_size) {
            const float scale = __fdiv_rn(static_cast<float>(input_size), static_cast<float>(output_size));
            const float center = __fmul_rn(__fadd_rn(static_cast<float>(output_idx), 0.5f), scale);
            const float reach = __fmul_rn(static_cast<float>(kernel_size), scale);
            return {max(static_cast<int>(__fadd_rn(__fsub_rn(center, reach), 0.5f)), 0),
                    min(static_cast<int>(__fadd_rn(__fadd_rn(center, reach), 0.5f)), input_size)};
        }

        __global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)
            PreComputeCoef(
                const int input_size,
                const int output_size,
                const int kernel_size,
                const uint32_t coefficient_stride,
                float* __restrict__ kernel_values) {
            const auto block = cg::this_thread_block();
            const uint32_t thread_idx = block.thread_index().x;
            const uint32_t output_idx = block.group_index().x * BLOCK_X * BLOCK_Y + thread_idx;
            const float output_ax = (float)output_idx;
            const float scale = 1.0f * input_size / output_size;
            const bool inside = output_idx < output_size;

            if (!inside)
                return;

            const float center = (output_ax + 0.5f) * scale;
            const int2 box = lanczos_support(output_idx, input_size, output_size, kernel_size);
            LFS_DEBUG_ASSERT_MSG(box.y > box.x && static_cast<uint32_t>(box.y - box.x) <= coefficient_stride,
                                 "Lanczos support must be non-empty and fit the coefficient stride");

            const uint32_t offset = output_idx * coefficient_stride;
            float norm = 0.0f;
            for (int i = box.x; i < box.y; i++) {
                float value = lanczos_kernel((i + 0.5f - center) / scale, kernel_size);
                kernel_values[offset + i - box.x] = value;
                norm += value;
            }
            for (int i = box.x; i < box.y; i++) {
                kernel_values[offset + i - box.x] /= norm;
            }
            for (uint32_t i = static_cast<uint32_t>(box.y - box.x); i < coefficient_stride; i++) {
                kernel_values[offset + i] = __int_as_float(0x7fffffff);
            }
        }

        template <uint32_t CHANNELS, typename T, bool ExactAlpha = false>
        __global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)
            LanczosResampleCUDA(
                const int input_h, const int input_w,
                const int output_h, const int output_w,
                const int kernel_size,
                const uint32_t coefficient_stride_x,
                const uint32_t coefficient_stride_y,
                const float* __restrict__ pre_coef_x,
                const float* __restrict__ pre_coef_y,
                const T* __restrict__ input, // [H, W, C] T
                float* __restrict__ output   // [C, H, W] float32
            ) {
            const auto block = cg::this_thread_block();
            const uint32_t thread_idx_x = block.thread_index().x;
            const uint32_t thread_idx_y = block.thread_index().y;
            const uint2 pix = {
                block.group_index().x * BLOCK_X + thread_idx_x,
                block.group_index().y * BLOCK_Y + thread_idx_y};
            const bool inside = (pix.x < output_w && pix.y < output_h);

            if (!inside)
                return;

            const int2 support_x = lanczos_support(pix.x, input_w, output_w, kernel_size);
            const int2 support_y = lanczos_support(pix.y, input_h, output_h, kernel_size);
            const int2 LU = {support_x.x, support_y.x};
            const int2 RD = {support_x.y, support_y.y};
            LFS_DEBUG_ASSERT_MSG(RD.x > LU.x && RD.y > LU.y &&
                                     static_cast<uint32_t>(RD.x - LU.x) <= coefficient_stride_x &&
                                     static_cast<uint32_t>(RD.y - LU.y) <= coefficient_stride_y,
                                 "Lanczos support must be non-empty and fit the coefficient stride");

            float accumulator[CHANNELS] = {0.0f};

            for (int y = LU.y; y < RD.y; y++) {
                const float kernel_value_y = pre_coef_y[pix.y * coefficient_stride_y + y - LU.y];
                for (int x = LU.x; x < RD.x; x++) {
                    const uint32_t input_pix_id = input_w * y + x;
                    const float kernel_value_x = pre_coef_x[pix.x * coefficient_stride_x + x - LU.x];
                    LFS_DEBUG_ASSERT_MSG(isfinite(kernel_value_x) && isfinite(kernel_value_y),
                                         "Lanczos read a coefficient the table did not write");
                    const float kernel_value = kernel_value_y * kernel_value_x;

                    for (int ch = 0; ch < CHANNELS; ch++) {
                        if constexpr (ExactAlpha && CHANNELS == 4 && std::is_same_v<T, uint8_t>) {
                            const float value = ch == 3 ? cuda::normalize_mask_byte(input[input_pix_id * CHANNELS + ch])
                                                        : PixelTraits<T>::load_and_normalize(input, input_pix_id * CHANNELS + ch);
                            accumulator[ch] += value * kernel_value;
                        } else {
                            accumulator[ch] += PixelTraits<T>::load_and_normalize(input, input_pix_id * CHANNELS + ch) * kernel_value;
                        }
                    }
                }
            }

            const int H_out = output_h;
            const int W_out = output_w;
            for (int ch = 0; ch < CHANNELS; ch++) {
                output[ch * (H_out * W_out) + pix.y * W_out + pix.x] = accumulator[ch];
            }
        }

        template <typename TIn, bool ExactMask = false>
        __global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)
            LanczosResampleGrayscaleCUDA(
                const int input_h, const int input_w,
                const int output_h, const int output_w,
                const int kernel_size,
                const uint32_t coefficient_stride_x,
                const uint32_t coefficient_stride_y,
                const float* __restrict__ pre_coef_x,
                const float* __restrict__ pre_coef_y,
                const TIn* __restrict__ input, // [H, W]
                const float input_scale,       // 1/255 for uint8, 1 for float32
                float* __restrict__ output     // [H, W] float32
            ) {
            const auto block = cg::this_thread_block();
            const uint32_t thread_idx_x = block.thread_index().x;
            const uint32_t thread_idx_y = block.thread_index().y;
            const uint2 pix = {
                block.group_index().x * BLOCK_X + thread_idx_x,
                block.group_index().y * BLOCK_Y + thread_idx_y};
            const bool inside = (pix.x < output_w && pix.y < output_h);

            if (!inside)
                return;

            const int2 support_x = lanczos_support(pix.x, input_w, output_w, kernel_size);
            const int2 support_y = lanczos_support(pix.y, input_h, output_h, kernel_size);
            const int2 LU = {support_x.x, support_y.x};
            const int2 RD = {support_x.y, support_y.y};
            LFS_DEBUG_ASSERT_MSG(RD.x > LU.x && RD.y > LU.y &&
                                     static_cast<uint32_t>(RD.x - LU.x) <= coefficient_stride_x &&
                                     static_cast<uint32_t>(RD.y - LU.y) <= coefficient_stride_y,
                                 "Lanczos support must be non-empty and fit the coefficient stride");

            float accumulator = 0.0f;

            for (int y = LU.y; y < RD.y; y++) {
                const float kernel_value_y = pre_coef_y[pix.y * coefficient_stride_y + y - LU.y];
                for (int x = LU.x; x < RD.x; x++) {
                    const uint32_t input_pix_id = input_w * y + x;
                    const float kernel_value_x = pre_coef_x[pix.x * coefficient_stride_x + x - LU.x];
                    LFS_DEBUG_ASSERT_MSG(isfinite(kernel_value_x) && isfinite(kernel_value_y),
                                         "Lanczos read a coefficient the table did not write");
                    const float kernel_value = kernel_value_y * kernel_value_x;
                    float pixel_value;
                    if constexpr (ExactMask && std::is_same_v<TIn, uint8_t>)
                        pixel_value = cuda::normalize_mask_byte(input[input_pix_id]);
                    else
                        pixel_value = (float)input[input_pix_id] * input_scale;
                    accumulator += pixel_value * kernel_value;
                }
            }

            output[pix.y * output_w + pix.x] = accumulator;
        }

        template <typename TIn>
        __global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)
            ThreeClassAreaResizeCUDA(
                const int input_h, const int input_w,
                const int output_h, const int output_w,
                const int quadrature_x, const int quadrature_y,
                const TIn* __restrict__ input,
                float* __restrict__ output) {
            const int output_x = blockIdx.x * blockDim.x + threadIdx.x;
            const int output_y = blockIdx.y * blockDim.y + threadIdx.y;
            if (output_x >= output_w || output_y >= output_h)
                return;

            const double scale_x = static_cast<double>(input_w) / static_cast<double>(output_w);
            const double scale_y = static_cast<double>(input_h) / static_cast<double>(output_h);
            const double quadrature_weight =
                1.0 / (static_cast<double>(quadrature_x) * static_cast<double>(quadrature_y));
            double class_mass[3] = {0.0, 0.0, 0.0};

            for (int qy = 0; qy < quadrature_y; ++qy) {
                const double source_y =
                    (static_cast<double>(output_y) +
                     (static_cast<double>(qy) + 0.5) / static_cast<double>(quadrature_y)) *
                        scale_y -
                    0.5;
                const double y_rounded_down = floor(source_y);
                if (!isfinite(source_y) || y_rounded_down < static_cast<double>(INT_MIN + 1) ||
                    y_rounded_down > static_cast<double>(INT_MAX - 1))
                    continue;
                const int source_y0 = static_cast<int>(y_rounded_down);
                const double fraction_y = source_y - y_rounded_down;
                for (int qx = 0; qx < quadrature_x; ++qx) {
                    const double source_x =
                        (static_cast<double>(output_x) +
                         (static_cast<double>(qx) + 0.5) / static_cast<double>(quadrature_x)) *
                            scale_x -
                        0.5;
                    const double x_rounded_down = floor(source_x);
                    if (!isfinite(source_x) || x_rounded_down < static_cast<double>(INT_MIN + 1) ||
                        x_rounded_down > static_cast<double>(INT_MAX - 1))
                        continue;
                    const int source_x0 = static_cast<int>(x_rounded_down);
                    const double fraction_x = source_x - x_rounded_down;
                    double sample_mass[3] = {0.0, 0.0, 0.0};
                    for (int dy = 0; dy < 2; ++dy) {
                        const int source_tap_y = source_y0 + dy;
                        if (source_tap_y < 0 || source_tap_y >= input_h)
                            continue;
                        const double weight_y = dy == 0 ? 1.0 - fraction_y : fraction_y;
                        for (int dx = 0; dx < 2; ++dx) {
                            const int source_tap_x = source_x0 + dx;
                            if (source_tap_x < 0 || source_tap_x >= input_w)
                                continue;
                            const int sample_class = classify_three_class(
                                input[static_cast<size_t>(source_tap_y) * input_w + source_tap_x]);
                            if (sample_class < 0)
                                continue;
                            const double weight_x = dx == 0 ? 1.0 - fraction_x : fraction_x;
                            sample_mass[sample_class] += weight_x * weight_y;
                        }
                    }
                    const double sample_total = sample_mass[0] + sample_mass[1] + sample_mass[2];
                    if (sample_total > 1.0e-8 && isfinite(sample_total)) {
                        const double sample_scale = quadrature_weight / sample_total;
                        for (int sample_class = 0; sample_class < 3; ++sample_class)
                            class_mass[sample_class] += sample_mass[sample_class] * sample_scale;
                    }
                }
            }

            output[static_cast<size_t>(output_y) * output_w + output_x] =
                dominant_three_class(class_mass[0], class_mass[1], class_mass[2]);
        }

        template <uint32_t CHANNELS>
        __global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)
            LanczosResamplePlanarCUDA(
                const int input_h, const int input_w,
                const int output_h, const int output_w,
                const int kernel_size,
                const uint32_t coefficient_stride_x,
                const uint32_t coefficient_stride_y,
                const float* __restrict__ pre_coef_x,
                const float* __restrict__ pre_coef_y,
                const float* __restrict__ input, // [C, H, W] float32
                float* __restrict__ output       // [C, H, W] float32
            ) {
            const auto block = cg::this_thread_block();
            const uint32_t thread_idx_x = block.thread_index().x;
            const uint32_t thread_idx_y = block.thread_index().y;
            const uint2 pix = {
                block.group_index().x * BLOCK_X + thread_idx_x,
                block.group_index().y * BLOCK_Y + thread_idx_y};
            const bool inside = (pix.x < output_w && pix.y < output_h);

            if (!inside)
                return;

            const int2 support_x = lanczos_support(pix.x, input_w, output_w, kernel_size);
            const int2 support_y = lanczos_support(pix.y, input_h, output_h, kernel_size);
            const int2 LU = {support_x.x, support_y.x};
            const int2 RD = {support_x.y, support_y.y};
            LFS_DEBUG_ASSERT_MSG(RD.x > LU.x && RD.y > LU.y &&
                                     static_cast<uint32_t>(RD.x - LU.x) <= coefficient_stride_x &&
                                     static_cast<uint32_t>(RD.y - LU.y) <= coefficient_stride_y,
                                 "Lanczos support must be non-empty and fit the coefficient stride");

            const int input_plane = input_h * input_w;
            const int output_plane = output_h * output_w;

            float accumulator[CHANNELS] = {0.0f};

            for (int y = LU.y; y < RD.y; y++) {
                const float kernel_value_y = pre_coef_y[pix.y * coefficient_stride_y + y - LU.y];
                for (int x = LU.x; x < RD.x; x++) {
                    const uint32_t input_pix_id = input_w * y + x;
                    const float kernel_value_x = pre_coef_x[pix.x * coefficient_stride_x + x - LU.x];
                    LFS_DEBUG_ASSERT_MSG(isfinite(kernel_value_x) && isfinite(kernel_value_y),
                                         "Lanczos read a coefficient the table did not write");
                    const float kernel_value = kernel_value_y * kernel_value_x;

                    for (int ch = 0; ch < CHANNELS; ch++) {
                        accumulator[ch] += input[ch * input_plane + input_pix_id] * kernel_value;
                    }
                }
            }

            for (int ch = 0; ch < CHANNELS; ch++) {
                output[ch * output_plane + pix.y * output_w + pix.x] = accumulator[ch];
            }
        }

        template <typename T, bool ExactAlpha = false>
        static Tensor lanczos_resize_impl(
            const Tensor& input,
            int output_h,
            int output_w,
            int kernel_size,
            cudaStream_t cuda_stream) {
            const int input_h = static_cast<int>(input.size(0));
            const int input_w = static_cast<int>(input.size(1));
            const int channels = static_cast<int>(input.size(2));

            if (channels < 1 || channels > 4) {
                LOG_ERROR("lanczos_resize: Expected 1 to 4 channels, got %d", channels);
                return Tensor();
            }

            auto output = Tensor::empty(
                TensorShape({static_cast<size_t>(channels),
                             static_cast<size_t>(output_h),
                             static_cast<size_t>(output_w)}),
                Device::CUDA, DataType::Float32);
            if (output.stream() != cuda_stream) {
                output.set_stream(cuda_stream);
            }

            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(output.data_ptr(), 0, output.bytes(), cuda_stream),
                "Lanczos RGB output bytes={}", output.bytes());

            const auto layout_x = coefficient_layout(input_w, output_w, kernel_size);
            const auto layout_y = coefficient_layout(input_h, output_h, kernel_size);
            if (!layout_x || !layout_y) {
                LOG_ERROR("lanczos_resize: coefficient layout overflow");
                return {};
            }

            auto coef_x = allocate_coefficients(layout_x->count, "x");
            auto coef_y = allocate_coefficients(layout_y->count, "y");

            const int threads = BLOCK_X * BLOCK_Y;
            detail::PreComputeCoef<<<(output_w + threads - 1) / threads, threads, 0, cuda_stream>>>(
                input_w, output_w, kernel_size, layout_x->stride, coef_x.get());
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos x coefficient kernel launch");
            detail::PreComputeCoef<<<(output_h + threads - 1) / threads, threads, 0, cuda_stream>>>(
                input_h, output_h, kernel_size, layout_y->stride, coef_y.get());
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos y coefficient kernel launch");

            const dim3 tile_grid((output_w + BLOCK_X - 1) / BLOCK_X,
                                 (output_h + BLOCK_Y - 1) / BLOCK_Y);
            const dim3 block(BLOCK_X, BLOCK_Y, 1);

            const auto launch = [&]<uint32_t CHANNELS>() {
                detail::LanczosResampleCUDA<CHANNELS, T, ExactAlpha>
                    <<<tile_grid, block, 0, cuda_stream>>>(
                        input_h, input_w, output_h, output_w, kernel_size,
                        layout_x->stride, layout_y->stride,
                        coef_x.get(), coef_y.get(),
                        input.ptr<T>(), output.ptr<float>());
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos interleaved resample kernel launch");
            };
            switch (channels) {
            case 1: launch.template operator()<1>(); break;
            case 2: launch.template operator()<2>(); break;
            case 3: launch.template operator()<3>(); break;
            default: launch.template operator()<4>(); break;
            }
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(cuda_stream), "Lanczos interleaved resample completion");
            return output;
        }

    } // namespace detail

    Tensor lanczos_resize(
        const Tensor& input,
        int output_h,
        int output_w,
        int kernel_size,
        cudaStream_t cuda_stream, bool normalize_mask_alpha) {

        if (!input.is_valid() || input.device() != Device::CUDA) {
            LOG_ERROR("lanczos_resize: Input must be a valid CUDA tensor");
            return Tensor();
        }
        if (input.ndim() != 3) {
            LOG_ERROR("lanczos_resize: Input must be 3D tensor [H, W, C]");
            return Tensor();
        }
        if (output_h <= 0 || output_w <= 0 || kernel_size <= 0) {
            LOG_ERROR("lanczos_resize: Output dimensions and kernel size must be positive");
            return {};
        }
        if (input.size(0) == 0 || input.size(1) == 0 ||
            input.size(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            input.size(1) > static_cast<size_t>(std::numeric_limits<int>::max())) {
            LOG_ERROR("lanczos_resize: Input dimensions must be non-zero and fit in int");
            return {};
        }

        if (input.dtype() == DataType::UInt8 && normalize_mask_alpha) {
            return detail::lanczos_resize_impl<uint8_t, true>(input, output_h, output_w, kernel_size, cuda_stream);
        } else if (input.dtype() == DataType::UInt8) {
            return detail::lanczos_resize_impl<uint8_t>(
                input, output_h, output_w, kernel_size, cuda_stream);
        } else if (input.dtype() == DataType::Float32) {
            return detail::lanczos_resize_impl<float>(
                input, output_h, output_w, kernel_size, cuda_stream);
        } else {
            LOG_ERROR("lanczos_resize: Unsupported dtype: %s",
                      dtype_name(input.dtype()));
            return Tensor();
        }
    }

    Tensor lanczos_resize_grayscale(
        const Tensor& input,
        int output_h,
        int output_w,
        int kernel_size,
        cudaStream_t cuda_stream, bool normalize_mask,
        const MaskSampling sampling) {

        if (!input.is_valid() || input.device() != Device::CUDA) {
            LOG_ERROR("lanczos_resize_grayscale: Input must be a valid CUDA tensor");
            return Tensor();
        }

        if (input.dtype() != DataType::UInt8 && input.dtype() != DataType::Float32) {
            LOG_ERROR("lanczos_resize_grayscale: Input must be UInt8 or Float32 dtype");
            return Tensor();
        }

        if (input.ndim() != 2) {
            LOG_ERROR("lanczos_resize_grayscale: Input must be 2D tensor [H, W]");
            return Tensor();
        }
        // contiguous() first materializes a deferred expression, which may resolve to a strided view.
        const Tensor source = input.contiguous();
        prepare_inputs_for_stream({&source}, cuda_stream);
        if (output_h <= 0 || output_w <= 0 || kernel_size <= 0) {
            LOG_ERROR("lanczos_resize_grayscale: Output dimensions and kernel size must be positive");
            return {};
        }
        if (source.size(0) == 0 || source.size(1) == 0 ||
            source.size(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            source.size(1) > static_cast<size_t>(std::numeric_limits<int>::max())) {
            LOG_ERROR("lanczos_resize_grayscale: Input dimensions must be non-zero and fit in int");
            return {};
        }

        const int input_h = static_cast<int>(source.size(0));
        const int input_w = static_cast<int>(source.size(1));

        auto output = Tensor::empty(
            TensorShape({static_cast<size_t>(output_h), static_cast<size_t>(output_w)}),
            Device::CUDA,
            DataType::Float32);
        if (output.stream() != cuda_stream) {
            output.set_stream(cuda_stream);
        }

        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(output.data_ptr(), 0, output.bytes(), cuda_stream),
            "Lanczos grayscale output bytes={}", output.bytes());

        if (sampling == MaskSampling::ThreeClass) {
            constexpr int kMaxGridYExtent = 65535 * BLOCK_Y;
            if (output_w > INT_MAX - BLOCK_X || output_h > kMaxGridYExtent) {
                LOG_ERROR("lanczos_resize_grayscale: output dimensions %dx%d exceed CUDA launch limits",
                          output_w, output_h);
                return {};
            }
            const int quadrature_x = three_class_resize_quadrature_count(input_w, output_w);
            const int quadrature_y = three_class_resize_quadrature_count(input_h, output_h);
            if (quadrature_x <= 0 || quadrature_y <= 0) {
                LOG_ERROR("lanczos_resize_grayscale: invalid three-class sampling span");
                return {};
            }
            const dim3 tile_grid((output_w + BLOCK_X - 1) / BLOCK_X,
                                 (output_h + BLOCK_Y - 1) / BLOCK_Y);
            const dim3 block(BLOCK_X, BLOCK_Y, 1);
            if (source.dtype() == DataType::UInt8) {
                detail::ThreeClassAreaResizeCUDA<uint8_t><<<tile_grid, block, 0, cuda_stream>>>(
                    input_h, input_w, output_h, output_w,
                    quadrature_x, quadrature_y, source.ptr<uint8_t>(), output.ptr<float>());
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Three-class mask resize kernel launch");
            } else {
                detail::ThreeClassAreaResizeCUDA<float><<<tile_grid, block, 0, cuda_stream>>>(
                    input_h, input_w, output_h, output_w,
                    quadrature_x, quadrature_y, source.ptr<float>(), output.ptr<float>());
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Three-class mask resize kernel launch");
            }
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(cuda_stream), "Three-class mask resize completion");
            return output;
        }

        const auto layout_x = coefficient_layout(input_w, output_w, kernel_size);
        const auto layout_y = coefficient_layout(input_h, output_h, kernel_size);
        if (!layout_x || !layout_y) {
            LOG_ERROR("lanczos_resize_grayscale: coefficient layout overflow");
            return {};
        }

        auto coef_x = allocate_coefficients(layout_x->count, "x");
        auto coef_y = allocate_coefficients(layout_y->count, "y");

        detail::PreComputeCoef<<<(output_w + BLOCK_X * BLOCK_Y - 1) / (BLOCK_X * BLOCK_Y), BLOCK_X * BLOCK_Y, 0, cuda_stream>>>(
            input_w, output_w, kernel_size, layout_x->stride, coef_x.get());
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos grayscale x coefficient kernel launch");

        detail::PreComputeCoef<<<(output_h + BLOCK_X * BLOCK_Y - 1) / (BLOCK_X * BLOCK_Y), BLOCK_X * BLOCK_Y, 0, cuda_stream>>>(
            input_h, output_h, kernel_size, layout_y->stride, coef_y.get());
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos grayscale y coefficient kernel launch");

        const dim3 tile_grid((output_w + BLOCK_X - 1) / BLOCK_X, (output_h + BLOCK_Y - 1) / BLOCK_Y);
        const dim3 block(BLOCK_X, BLOCK_Y, 1);

        if (source.dtype() == DataType::UInt8) {
            if (normalize_mask) {
                detail::LanczosResampleGrayscaleCUDA<uint8_t, true><<<tile_grid, block, 0, cuda_stream>>>(
                    input_h, input_w, output_h, output_w, kernel_size,
                    layout_x->stride, layout_y->stride,
                    coef_x.get(), coef_y.get(),
                    source.ptr<uint8_t>(), 1.0f / 255.0f, output.ptr<float>());
                LFS_CUDA_LAUNCH_CHECK(cuda_stream, "core.lanczos.grayscale_resample");
            } else {
                detail::LanczosResampleGrayscaleCUDA<uint8_t><<<tile_grid, block, 0, cuda_stream>>>(
                    input_h, input_w, output_h, output_w, kernel_size,
                    layout_x->stride, layout_y->stride,
                    coef_x.get(), coef_y.get(),
                    source.ptr<uint8_t>(), 1.0f / 255.0f, output.ptr<float>());
                LFS_CUDA_LAUNCH_CHECK(cuda_stream, "core.lanczos.grayscale_resample");
            }
        } else {
            detail::LanczosResampleGrayscaleCUDA<float><<<tile_grid, block, 0, cuda_stream>>>(
                input_h, input_w, output_h, output_w, kernel_size,
                layout_x->stride, layout_y->stride,
                coef_x.get(), coef_y.get(),
                source.ptr<float>(), 1.0f, output.ptr<float>());
        }
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos grayscale resample kernel launch");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(cuda_stream), "Lanczos grayscale resample completion");

        return output;
    }

    Tensor lanczos_resize_float_chw(
        const Tensor& input,
        int output_h,
        int output_w,
        int kernel_size,
        cudaStream_t cuda_stream) {

        if (!input.is_valid() || input.device() != Device::CUDA) {
            LOG_ERROR("lanczos_resize_float_chw: Input must be a valid CUDA tensor");
            return Tensor();
        }
        if (input.dtype() != DataType::Float32) {
            LOG_ERROR("lanczos_resize_float_chw: Input must be Float32 dtype");
            return Tensor();
        }
        if (input.ndim() != 3) {
            LOG_ERROR("lanczos_resize_float_chw: Input must be 3D tensor [C, H, W]");
            return Tensor();
        }
        if (output_h <= 0 || output_w <= 0 || kernel_size <= 0) {
            LOG_ERROR("lanczos_resize_float_chw: Output dimensions and kernel size must be positive");
            return {};
        }
        if (input.size(1) == 0 || input.size(2) == 0 ||
            input.size(1) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            input.size(2) > static_cast<size_t>(std::numeric_limits<int>::max())) {
            LOG_ERROR("lanczos_resize_float_chw: Input dimensions must be non-zero and fit in int");
            return {};
        }

        const int channels = static_cast<int>(input.size(0));
        const int input_h = static_cast<int>(input.size(1));
        const int input_w = static_cast<int>(input.size(2));
        if (channels != NUM_CHANNELS) {
            LOG_ERROR("lanczos_resize_float_chw: Only 3-channel images supported, got %d", channels);
            return Tensor();
        }

        auto output = Tensor::empty(
            TensorShape({static_cast<size_t>(channels),
                         static_cast<size_t>(output_h),
                         static_cast<size_t>(output_w)}),
            Device::CUDA, DataType::Float32);
        if (output.stream() != cuda_stream) {
            output.set_stream(cuda_stream);
        }

        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(output.data_ptr(), 0, output.bytes(), cuda_stream),
            "Lanczos CHW output bytes={}", output.bytes());

        const auto layout_x = coefficient_layout(input_w, output_w, kernel_size);
        const auto layout_y = coefficient_layout(input_h, output_h, kernel_size);
        if (!layout_x || !layout_y) {
            LOG_ERROR("lanczos_resize_float_chw: coefficient layout overflow");
            return {};
        }

        auto coef_x = allocate_coefficients(layout_x->count, "x");
        auto coef_y = allocate_coefficients(layout_y->count, "y");

        const int threads = BLOCK_X * BLOCK_Y;
        detail::PreComputeCoef<<<(output_w + threads - 1) / threads, threads, 0, cuda_stream>>>(
            input_w, output_w, kernel_size, layout_x->stride, coef_x.get());
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos CHW x coefficient kernel launch");
        detail::PreComputeCoef<<<(output_h + threads - 1) / threads, threads, 0, cuda_stream>>>(
            input_h, output_h, kernel_size, layout_y->stride, coef_y.get());
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos CHW y coefficient kernel launch");

        const dim3 tile_grid((output_w + BLOCK_X - 1) / BLOCK_X, (output_h + BLOCK_Y - 1) / BLOCK_Y);
        const dim3 block(BLOCK_X, BLOCK_Y, 1);

        detail::LanczosResamplePlanarCUDA<NUM_CHANNELS><<<tile_grid, block, 0, cuda_stream>>>(
            input_h, input_w, output_h, output_w, kernel_size,
            layout_x->stride, layout_y->stride,
            coef_x.get(), coef_y.get(),
            input.ptr<float>(), output.ptr<float>());
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Lanczos CHW resample kernel launch");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(cuda_stream), "Lanczos CHW resample completion");

        return output;
    }

    template <int Channels>
    Tensor resize_prior(const Tensor& input, int output_h, int output_w, cudaStream_t stream,
                        const bool synchronize) {
        if (!input.is_valid() || input.device() != Device::CUDA || input.dtype() != DataType::Float32 ||
            !input.is_contiguous() || output_h <= 0 || output_w <= 0 ||
            input.ndim() != (Channels == 1 ? 2 : 3) || (Channels == 3 && input.size(0) != 3)) {
            throw std::invalid_argument("Prior resize requires contiguous CUDA float depth [H,W] or normals [3,H,W]");
        }
        // Orders the input's stream before the kernel and records the input's use on `stream`, so the
        // caller may drop the input as soon as this returns.
        prepare_inputs_for_stream({&input}, stream);
        const int h = static_cast<int>(input.size(input.ndim() - 2));
        const int w = static_cast<int>(input.size(input.ndim() - 1));
        const auto shape = Channels == 1
                               ? TensorShape({static_cast<size_t>(output_h), static_cast<size_t>(output_w)})
                               : TensorShape({3, static_cast<size_t>(output_h), static_cast<size_t>(output_w)});
        auto output = Tensor::empty(shape, Device::CUDA, DataType::Float32);
        output.set_stream(stream);
        const dim3 block(16, 16);
        const dim3 grid((output_w + 15) / 16, (output_h + 15) / 16);
        resize_prior_kernel<Channels><<<grid, block, 0, stream>>>(input.ptr<float>(), output.ptr<float>(), w, h, output_w, output_h);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Prior resample kernel launch");
        // Match the existing resize helpers' lifetime/stream completion contract.
        if (synchronize)
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "Prior resample completion");
        return output;
    }

    Tensor resize_depth_prior(const Tensor& input, int output_h, int output_w, cudaStream_t stream) {
        return resize_prior<1>(input, output_h, output_w, stream, true);
    }

    Tensor resize_normal_prior(const Tensor& input, int output_h, int output_w, cudaStream_t stream) {
        return resize_prior<3>(input, output_h, output_w, stream, true);
    }

    template <int Channels>
    Tensor fit_prior(const Tensor& input, int request_h, int request_w, const int render_h, const int render_w,
                     cudaStream_t stream) {
        if (request_h <= 0 || request_w <= 0) {
            request_h = render_h;
            request_w = render_w;
        }
        Tensor fitted = resize_prior<Channels>(input, request_h, request_w, stream, false);
        if (request_h != render_h || request_w != render_w) {
            fitted = Channels == 1 ? lanczos_resize_grayscale(fitted, render_h, render_w, 2, stream)
                                   : lanczos_resize_float_chw(fitted, render_h, render_w, 2, stream);
        }
        return fitted;
    }

    Tensor fit_depth_prior(const Tensor& input, const int request_h, const int request_w, const int render_h,
                           const int render_w, cudaStream_t stream) {
        return fit_prior<1>(input, request_h, request_w, render_h, render_w, stream);
    }

    Tensor fit_normal_prior(const Tensor& input, const int request_h, const int request_w, const int render_h,
                            const int render_w, cudaStream_t stream) {
        return fit_prior<3>(input, request_h, request_w, render_h, render_w, stream);
    }

} // namespace lfs::core
