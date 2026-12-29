/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "thin_structure.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <nvtx3/nvToolsExt.h>
#include <type_traits>
#include <utility>

namespace lfs::training::kernels {
    namespace {
        constexpr int BLOCK_SIZE = 256;
        constexpr int MAX_FILTER_RADIUS = 10;
        constexpr int VERTICAL_TILE_WIDTH = 32;
        constexpr int VERTICAL_TILE_HEIGHT = 8;
        constexpr std::array<double, 4> RIDGE_SIGMAS{0.8, 1.2, 1.8, 2.5};
        constexpr int filter_radius(const double sigma) { return static_cast<int>(4.0 * sigma + 0.5); }
        // One luminance plane plus the three horizontal derivative responses.
        constexpr size_t BAND_PLANES = 4;
        constexpr int MAX_REDUCTION_BLOCKS = 1024;
        constexpr float STRUCTURE_RESPONSE_CAP = 4.0f;
        constexpr uint32_t INVALID_RESPONSE_BITS = 0x7fc00001u;

        __global__ void densification_weight_kernel(float* __restrict__ error, const float* __restrict__ structure,
                                                    const size_t n, const float gain, const bool aligned) {
            const size_t first = (blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x) * kLanes;
            if (first >= n)
                return;
            const int count = static_cast<int>(min(n - first, static_cast<size_t>(kLanes)));
            float values[kLanes];
            load_lanes(error + first, count, aligned, values);
            if (all_lanes_zero(values))
                return;
            float response[kLanes];
            load_lanes(structure + first, count, aligned, response);
#pragma unroll
            for (int k = 0; k < kLanes; ++k)
                values[k] *= 1.0f + gain * fminf(fmaxf(response[k], 0.0f), STRUCTURE_RESPONSE_CAP);
            store_lanes(error + first, count, aligned, values);
        }

        struct DerivativeFilter {
            float g[2 * MAX_FILTER_RADIUS + 1];
            float d1[2 * MAX_FILTER_RADIUS + 1];
            float d2[2 * MAX_FILTER_RADIUS + 1];
            float sigma_sq;
        };

        struct RidgeFilters4 {
            DerivativeFilter f[4];
        };

        __device__ int reflect_index(int index, const int length) {
            const int period = 2 * length;
            index %= period;
            if (index < 0)
                index += period;
            return index < length ? index : period - 1 - index;
        }

        template <typename T>
        __device__ float luminance_at(const T* image, const int n, const int i) {
            const float scale = std::is_same_v<T, uint8_t> ? 1.0f / 255.0f : 1.0f;
            return scale * (0.2126f * image[i] + 0.7152f * image[n + i] + 0.0722f * image[2 * n + i]);
        }

        template <typename T>
        __device__ bool photo_keeps(const T value, const MaskPhotoMode mode) {
            if (mode == MaskPhotoMode::BinaryGt0)
                return value > 0;
            if constexpr (std::is_same_v<T, uint8_t>)
                return value > 250;
            else
                return value > kMaskKeepMin;
        }

        __device__ float invalid_response() { return __uint_as_float(INVALID_RESPONSE_BITS); }
        __device__ bool is_invalid_response(const float value) {
            return __float_as_uint(value) == INVALID_RESPONSE_BITS;
        }

        // Single-pass 2D smem-tiled fused Hessian across all 4 scales (R = 3, 5, 7, 10).
        // Eliminates the 16 MiB `workspace.horizontal` intermediate and collapses ~36 banded launches
        // (480 MB DRAM @ 4K) into 1 launch (~33 MB DRAM) with exact bit-deterministic outputs.
        template <typename T, typename MaskT>
        __global__ __launch_bounds__(VERTICAL_TILE_WIDTH* VERTICAL_TILE_HEIGHT, 4) void fused_ridge_all_scales_kernel(
            const T* __restrict__ image, const MaskT* __restrict__ mask,
            float* __restrict__ output, const int height, const int width,
            const MaskPhotoMode mode, const RidgeFilters4 filters) {
            constexpr bool Masked = !std::is_void_v<MaskT>;
            constexpr int TW = VERTICAL_TILE_WIDTH;  // 32
            constexpr int TH = VERTICAL_TILE_HEIGHT; // 8
            constexpr int R_MAX = MAX_FILTER_RADIUS; // 10
            constexpr int LUMA_W = TW + 2 * R_MAX;   // 52
            constexpr int LUMA_H = TH + 2 * R_MAX;   // 28

            __shared__ float s_luma[LUMA_H][LUMA_W];
            __shared__ float s_horiz[3][LUMA_H][TW];

            const int tx = static_cast<int>(threadIdx.x);
            const int ty = static_cast<int>(threadIdx.y);
            const int tid = ty * TW + tx;
            const int tile_x = static_cast<int>(blockIdx.x) * TW;
            const int tile_y = static_cast<int>(blockIdx.y) * TH;
            const int x = tile_x + tx;
            const int y = tile_y + ty;
            const bool inside = x < width && y < height;
            const int n = height * width;

            bool any_valid = false;
            for (int k = tid; k < LUMA_H * LUMA_W; k += TW * TH) {
                const int ly = k / LUMA_W;
                const int lx = k - ly * LUMA_W;
                const int sy = tile_y + ly - R_MAX;
                const int sx = tile_x + lx - R_MAX;
                const int ry = (sy >= 0 && sy < height) ? sy : reflect_index(sy, height);
                const int rx = (sx >= 0 && sx < width) ? sx : reflect_index(sx, width);
                const int src = ry * width + rx;
                float val;
                if constexpr (Masked) {
                    if (photo_keeps(mask[src], mode)) {
                        val = luminance_at(image, n, src);
                        any_valid = true;
                    } else {
                        val = invalid_response();
                    }
                } else {
                    val = luminance_at(image, n, src);
                }
                s_luma[ly][lx] = val;
            }
            if constexpr (Masked) {
                if (!__syncthreads_or(any_valid)) {
                    if (inside)
                        output[y * width + x] = 0.0f;
                    return;
                }
            } else {
                __syncthreads();
            }

            float best_response = 0.0f;
            auto run_scale = [&]<int Scale>() {
                constexpr int R = filter_radius(RIDGE_SIGMAS[Scale]);
                constexpr int row_begin = R_MAX - R;
                constexpr int row_count = TH + 2 * R;
                const DerivativeFilter& f = filters.f[Scale];

                // Horizontal pass over the (8 + 2*R) x 32 active rows into s_horiz.
                for (int r = ty; r < row_count; r += TH) {
                    const int ly = row_begin + r;
                    const int x_base = tx + (R_MAX - R);
                    float g = 0.0f, d1 = 0.0f, d2 = 0.0f;
                    if constexpr (Masked) {
                        bool valid = true;
#pragma unroll
                        for (int j = 0; j <= 2 * R; ++j) {
                            const float v = s_luma[ly][x_base + j];
                            valid &= !is_invalid_response(v);
                            g += v * f.g[j];
                            d1 += v * f.d1[j];
                            d2 += v * f.d2[j];
                        }
                        if (!valid) {
                            s_horiz[0][ly][tx] = invalid_response();
                        } else {
                            s_horiz[0][ly][tx] = g;
                            s_horiz[1][ly][tx] = d1;
                            s_horiz[2][ly][tx] = d2;
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j <= 2 * R; ++j) {
                            const float v = s_luma[ly][x_base + j];
                            g += v * f.g[j];
                            d1 += v * f.d1[j];
                            d2 += v * f.d2[j];
                        }
                        s_horiz[0][ly][tx] = g;
                        s_horiz[1][ly][tx] = d1;
                        s_horiz[2][ly][tx] = d2;
                    }
                }
                __syncthreads();

                // Vertical pass for this thread's output pixel (x, y).
                if (inside) {
                    const int y_base = ty + (R_MAX - R);
                    bool valid = true;
                    float hxx = 0.0f, hxy = 0.0f, hyy = 0.0f;
#pragma unroll
                    for (int j = 0; j <= 2 * R; ++j) {
                        const float sm = s_horiz[0][y_base + j][tx];
                        if constexpr (Masked)
                            valid &= !is_invalid_response(sm);
                        hxx += s_horiz[2][y_base + j][tx] * f.g[j];
                        hxy += s_horiz[1][y_base + j][tx] * f.d1[j];
                        hyy += sm * f.d2[j];
                    }
                    if (valid) {
                        hxx *= f.sigma_sq;
                        hxy *= f.sigma_sq;
                        hyy *= f.sigma_sq;
                        const float diff = hxx - hyy;
                        const float disc = sqrtf(fmaxf(diff * diff + 4.0f * hxy * hxy, 0.0f));
                        const float a = fabsf(0.5f * (hxx + hyy + disc));
                        const float b = fabsf(0.5f * (hxx + hyy - disc));
                        const float hi = fmaxf(a, b), lo = fminf(a, b);
                        const float response = hi * (hi - lo) / (hi + lo + 1e-6f);
                        best_response = fmaxf(best_response, response);
                    }
                }
                if constexpr (Scale + 1 < 4)
                    __syncthreads();
            };

            run_scale.template operator()<0>();
            run_scale.template operator()<1>();
            run_scale.template operator()<2>();
            run_scale.template operator()<3>();

            if (inside)
                output[y * width + x] = best_response;
        }

        template <typename T, typename MaskT>
        __global__ void structure_sum(const float* __restrict__ data, const T* __restrict__ image,
                                      const MaskT* __restrict__ mask, float* __restrict__ partial, const int n,
                                      const MaskPhotoMode mode) {
            float sum = 0.0f, minimum = std::numeric_limits<float>::infinity(), maximum = -std::numeric_limits<float>::infinity();
            float valid_count = 0.0f;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                if constexpr (!std::is_void_v<MaskT>) {
                    if (!photo_keeps(mask[i], mode))
                        continue;
                    valid_count += 1.0f;
                }
                sum += data[i];
                // The range only answers whether the image is flat, so two distinct samples settle it.
                if (!(maximum > minimum)) {
                    const float luminance = luminance_at(image, n, i);
                    minimum = fminf(minimum, luminance);
                    maximum = fmaxf(maximum, luminance);
                }
            }
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if constexpr (!std::is_void_v<MaskT>)
                valid_count = lfs::core::warp_ops::block_reduce_sum(valid_count);
            minimum = lfs::core::warp_ops::block_reduce_min(minimum);
            maximum = lfs::core::warp_ops::block_reduce_max(maximum);
            if (threadIdx.x == 0) {
                partial[blockIdx.x] = sum;
                partial[MAX_REDUCTION_BLOCKS + blockIdx.x] = minimum;
                partial[2 * MAX_REDUCTION_BLOCKS + blockIdx.x] = maximum;
                if constexpr (!std::is_void_v<MaskT>)
                    partial[3 * MAX_REDUCTION_BLOCKS + blockIdx.x] = valid_count;
            }
        }

        // Single block: folds the per-block partials into the inverse mean and leaves it in partial[0].
        template <bool Masked>
        __global__ void finalize_structure_scale(float* partial, const int blocks, const int n) {
            float sum = 0.0f, minimum = std::numeric_limits<float>::infinity(), maximum = -std::numeric_limits<float>::infinity();
            float valid_count = 0.0f;
            for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
                sum += partial[i];
                if constexpr (Masked)
                    valid_count += partial[3 * MAX_REDUCTION_BLOCKS + i];
                minimum = fminf(minimum, partial[MAX_REDUCTION_BLOCKS + i]);
                maximum = fmaxf(maximum, partial[2 * MAX_REDUCTION_BLOCKS + i]);
            }
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if constexpr (Masked)
                valid_count = lfs::core::warp_ops::block_reduce_sum(valid_count);
            minimum = lfs::core::warp_ops::block_reduce_min(minimum);
            maximum = lfs::core::warp_ops::block_reduce_max(maximum);
            if (threadIdx.x == 0)
                partial[0] = sum > 0.0f && maximum > minimum
                                 ? (Masked ? valid_count : static_cast<float>(n)) / sum
                                 : 0.0f;
        }

        __global__ void normalize_structure(float* __restrict__ data, const float* __restrict__ inv_mean,
                                            const int n, const bool aligned) {
            const int first = (blockIdx.x * blockDim.x + threadIdx.x) * kLanes;
            if (first >= n)
                return;
            const int count = min(n - first, kLanes);
            const float scale = *inv_mean;
            float values[kLanes];
            load_lanes(data + first, count, aligned, values);
#pragma unroll
            for (int k = 0; k < kLanes; ++k)
                values[k] *= scale;
            store_lanes(data + first, count, aligned, values);
        }

        template <typename T>
        __global__ void weight_kernel(const float* __restrict__ structure, const T* __restrict__ base,
                                      float* __restrict__ output, const int height, const int width,
                                      const float gain, const bool valid_padding,
                                      const float* __restrict__ measure, const bool aligned) {
            const int n = height * width;
            const int first = (blockIdx.x * blockDim.x + threadIdx.x) * kLanes;
            if (first >= n)
                return;
            const int count = min(n - first, kLanes);
            float weights[kLanes] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (base != nullptr) {
                T samples[kLanes];
                load_lanes(base + first, count, aligned, samples);
#pragma unroll
                for (int k = 0; k < kLanes; ++k) {
                    if constexpr (std::is_same_v<T, uint8_t>)
                        weights[k] = samples[k] != 0 ? 1.0f : 0.0f;
                    else
                        weights[k] = samples[k];
                }
            }
            // The Hessian was computed from physical samples, including
            // overlap context. Ownership applies only to its loss center.
            if (measure != nullptr) {
                float centers[kLanes];
                load_lanes(measure + first, count, aligned, centers);
#pragma unroll
                for (int k = 0; k < kLanes; ++k)
                    weights[k] *= centers[k];
            }
            if (valid_padding && height > 10 && width > 10) {
                int x = first % width, y = first / width;
#pragma unroll
                for (int k = 0; k < kLanes; ++k) {
                    if (x < 5 || x >= width - 5 || y < 5 || y >= height - 5)
                        weights[k] = 0.0f;
                    if (++x == width) {
                        x = 0;
                        ++y;
                    }
                }
            }
            if (!all_lanes_zero(weights)) {
                float response[kLanes];
                load_lanes(structure + first, count, aligned, response);
#pragma unroll
                for (int k = 0; k < kLanes; ++k)
                    weights[k] = weights[k] * (1.0f + gain * fminf(response[k], STRUCTURE_RESPONSE_CAP));
            }
            store_lanes(output + first, count, aligned, weights);
        }
    } // namespace

    float structure_base_denominator(const lfs::core::Tensor& base_weight, const int height, const int width,
                                     const bool valid_padding) {
        using namespace lfs::core;
        LFS_ASSERT(height > 0 && width > 0);
        float pixels;
        if (base_weight.is_valid()) {
            LFS_ASSERT(base_weight.ndim() == 2);
            LFS_ASSERT(base_weight.shape()[0] == static_cast<size_t>(height) &&
                       base_weight.shape()[1] == static_cast<size_t>(width));
            // Byte masks weight a pixel by mask != 0, as in the photometric weight.
            if (base_weight.dtype() == DataType::UInt8 || base_weight.dtype() == DataType::Bool)
                pixels = static_cast<float>(base_weight.count_nonzero());
            else {
                LFS_ASSERT(base_weight.dtype() == DataType::Float32);
                pixels = base_weight.sum().item<float>();
            }
        } else {
            pixels = static_cast<float>(valid_padding && height > 10 && width > 10
                                            ? (height - 10) * (width - 10)
                                            : height * width);
        }
        return 3.0f * pixels + 1e-8f;
    }

    namespace {
        template <typename T>
        __global__ void base_denom_stage1_kernel(const T* __restrict__ ptr, const size_t n,
                                                 double* __restrict__ partials) {
            constexpr int B = 256;
            __shared__ double sh[B];
            double local = 0.0;
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
                if constexpr (std::is_same_v<T, float>)
                    local += static_cast<double>(ptr[i]);
                else
                    local += (ptr[i] != 0) ? 1.0 : 0.0;
            }
            sh[threadIdx.x] = local;
            __syncthreads();
            for (int d = B / 2; d > 0; d >>= 1) {
                if (threadIdx.x < d)
                    sh[threadIdx.x] += sh[threadIdx.x + d];
                __syncthreads();
            }
            if (threadIdx.x == 0)
                partials[blockIdx.x] = sh[0];
        }

        __global__ void base_denom_stage2_kernel(const double* __restrict__ partials, const int n_blocks,
                                                 float* __restrict__ out, int32_t* __restrict__ empty_flag_dev) {
            constexpr int B = 256;
            __shared__ double sh[B];
            double local = 0.0;
            for (int i = static_cast<int>(threadIdx.x); i < n_blocks; i += B)
                local += partials[i];
            sh[threadIdx.x] = local;
            __syncthreads();
            for (int d = B / 2; d > 0; d >>= 1) {
                if (threadIdx.x < d)
                    sh[threadIdx.x] += sh[threadIdx.x + d];
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                const float val = static_cast<float>(3.0 * sh[0] + 1e-8);
                out[0] = val;
                if (empty_flag_dev != nullptr && val <= 1e-8f)
                    atomicExch(empty_flag_dev, 1);
            }
        }

        __global__ void base_denom_const_kernel(const float value, float* __restrict__ out,
                                                int32_t* __restrict__ empty_flag_dev) {
            if (threadIdx.x == 0) {
                out[0] = value;
                if (empty_flag_dev != nullptr && value <= 1e-8f)
                    atomicExch(empty_flag_dev, 1);
            }
        }
    } // namespace

    const float* structure_base_denominator_device(
        const lfs::core::Tensor& base_weight, const int height, const int width, const bool valid_padding,
        lfs::core::Tensor& reduce_temp, lfs::core::Tensor& out_scalar,
        int32_t* const empty_flag_dev) {
        using namespace lfs::core;
        LFS_ASSERT(height > 0 && width > 0);
        const cudaStream_t stream = getCurrentCUDAStream();
        constexpr int kBlocks = 256;
        constexpr size_t kMinReduceFloats = 1024u;
        // 256 doubles == 512 floats, comfortably inside MaskPreprocessWorkspace::reduce_temp [1024].
        // Keep at least 1024 floats so subsequent hinge/opacity reductions never overflow the shared buffer.
        if (!reduce_temp.is_valid() || reduce_temp.device() != Device::CUDA ||
            reduce_temp.dtype() != DataType::Float32 || reduce_temp.numel() < kMinReduceFloats) {
            reduce_temp = Tensor::empty({kMinReduceFloats}, Device::CUDA, DataType::Float32);
        }
        if (!out_scalar.is_valid() || out_scalar.device() != Device::CUDA ||
            out_scalar.dtype() != DataType::Float32 || out_scalar.numel() < 1u) {
            out_scalar = Tensor::empty({1}, Device::CUDA, DataType::Float32);
        }
        reduce_temp.sync_to_stream(stream);
        if (reduce_temp.stream() != stream)
            reduce_temp.set_stream(stream);
        out_scalar.sync_to_stream(stream);
        if (out_scalar.stream() != stream)
            out_scalar.set_stream(stream);

        if (base_weight.is_valid()) {
            LFS_ASSERT(base_weight.ndim() == 2 && base_weight.device() == Device::CUDA);
            LFS_ASSERT(base_weight.shape()[0] == static_cast<size_t>(height) &&
                       base_weight.shape()[1] == static_cast<size_t>(width));
            const auto contig = base_weight.contiguous();
            contig.sync_to_stream(stream);
            const size_t n = static_cast<size_t>(height) * static_cast<size_t>(width);
            auto* partials = reinterpret_cast<double*>(reduce_temp.ptr<float>());
            if (contig.dtype() == DataType::UInt8 || contig.dtype() == DataType::Bool) {
                base_denom_stage1_kernel<uint8_t><<<kBlocks, 256, 0, stream>>>(
                    contig.ptr<uint8_t>(), n, partials);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.base_denominator.u8");
            } else {
                LFS_ASSERT(contig.dtype() == DataType::Float32);
                base_denom_stage1_kernel<float><<<kBlocks, 256, 0, stream>>>(
                    contig.ptr<float>(), n, partials);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.base_denominator.float");
            }
            base_denom_stage2_kernel<<<1, 256, 0, stream>>>(
                partials, kBlocks, out_scalar.ptr<float>(), empty_flag_dev);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.base_denominator.reduce");
        } else {
            const float pixels = static_cast<float>(valid_padding && height > 10 && width > 10
                                                        ? (height - 10) * (width - 10)
                                                        : height * width);
            base_denom_const_kernel<<<1, 32, 0, stream>>>(
                3.0f * pixels + 1e-8f, out_scalar.ptr<float>(), empty_flag_dev);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.base_denominator.constant");
        }
        return out_scalar.ptr<float>();
    }

    namespace {
        size_t band_rows_for_budget(const size_t height, const size_t width, const size_t budget_bytes) {
            LFS_ASSERT(height > 0 && width > 0);
            const size_t budget_rows = budget_bytes / (BAND_PLANES * width * sizeof(float));
            const size_t rows = budget_rows > 2 * MAX_FILTER_RADIUS ? budget_rows - 2 * MAX_FILTER_RADIUS : 0;
            const size_t aligned = std::max<size_t>(VERTICAL_TILE_HEIGHT, rows / VERTICAL_TILE_HEIGHT * VERTICAL_TILE_HEIGHT);
            const size_t padded_height = (height + VERTICAL_TILE_HEIGHT - 1) / VERTICAL_TILE_HEIGHT * VERTICAL_TILE_HEIGHT;
            return std::min(aligned, padded_height);
        }

        void ensure_reduction_buffer(lfs::core::Tensor& reduction, const bool masked) {
            const size_t min_elems = (masked ? 4u : 3u) * MAX_REDUCTION_BLOCKS;
            if (!reduction.is_valid() || reduction.numel() < min_elems) {
                reduction = lfs::core::Tensor::empty({min_elems}, lfs::core::Device::CUDA);
            }
        }

        RidgeFilters4 make_ridge_filters() {
            RidgeFilters4 filters{};
            for (size_t scale = 0; scale < RIDGE_SIGMAS.size(); ++scale) {
                const double sigma = RIDGE_SIGMAS[scale];
                const int radius = filter_radius(sigma);
                DerivativeFilter& filter = filters.f[scale];
                filter.sigma_sq = static_cast<float>(sigma * sigma);
                double sum = 0.0;
                for (int k = -radius; k <= radius; ++k)
                    sum += std::exp(-0.5 * k * k / (sigma * sigma));
                for (int k = -radius; k <= radius; ++k) {
                    const double g = std::exp(-0.5 * k * k / (sigma * sigma)) / sum;
                    const int j = k + radius;
                    filter.g[j] = static_cast<float>(g);
                    filter.d1[j] = static_cast<float>(k * g / (sigma * sigma));
                    filter.d2[j] = static_cast<float>((k * k / (sigma * sigma) - 1.0) * g / (sigma * sigma));
                }
            }
            return filters;
        }

        struct RidgePlan {
            float* output;
            float* reduction;
            int height;
            int width;
            cudaStream_t stream;
        };

        template <typename T, typename MaskT>
        void launch_ridge_map(const T* const image, const MaskT* const mask, const MaskPhotoMode mode, const RidgePlan& plan) {
            static const RidgeFilters4 filters = make_ridge_filters();
            constexpr bool masked = !std::is_void_v<MaskT>;
            const auto stream = plan.stream;
            const int n = plan.height * plan.width;

            const dim3 block(VERTICAL_TILE_WIDTH, VERTICAL_TILE_HEIGHT);
            const dim3 grid((plan.width + VERTICAL_TILE_WIDTH - 1) / VERTICAL_TILE_WIDTH,
                            (plan.height + VERTICAL_TILE_HEIGHT - 1) / VERTICAL_TILE_HEIGHT);
            fused_ridge_all_scales_kernel<T, MaskT><<<grid, block, 0, stream>>>(
                image, mask, plan.output, plan.height, plan.width, mode, filters);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.fused_ridge");

            const int reduction_blocks = std::min((n + BLOCK_SIZE - 1) / BLOCK_SIZE, MAX_REDUCTION_BLOCKS);
            structure_sum<T, MaskT><<<reduction_blocks, BLOCK_SIZE, 0, stream>>>(
                plan.output, image, mask, plan.reduction, n, mode);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.sum");
            finalize_structure_scale<masked><<<1, BLOCK_SIZE, 0, stream>>>(plan.reduction, reduction_blocks, n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.finalize_scale");
            normalize_structure<<<lane_blocks(n, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
                plan.output, plan.reduction, n, lanes_aligned(plan.output));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.ridge");
        }

        template <typename T>
        void launch_ridge_map(const T* const image, const lfs::core::Tensor& mask, const MaskPhotoMode mode, const RidgePlan& plan) {
            if (!mask.is_valid() || mask.numel() == 0)
                launch_ridge_map<T, void>(image, nullptr, mode, plan);
            else if (mask.dtype() == lfs::core::DataType::Float32)
                launch_ridge_map<T, float>(image, mask.ptr<float>(), mode, plan);
            else
                launch_ridge_map<T, uint8_t>(image, mask.ptr<uint8_t>(), mode, plan);
        }
    } // namespace

    size_t RidgeWorkspace::band_rows(const size_t height, const size_t width) const {
        return band_rows_for_budget(height, width, band_bytes);
    }

    void RidgeWorkspace::ensure_size(const size_t band_rows, const size_t width, const bool masked) {
        const lfs::core::TensorShape shape{BAND_PLANES, band_rows + 2 * MAX_FILTER_RADIUS, width};
        if (!horizontal.is_valid() || horizontal.shape() != shape)
            horizontal = lfs::core::Tensor::empty(shape, lfs::core::Device::CUDA);
        ensure_reduction_buffer(reduction, masked);
    }

    void ridge_structure_map(const lfs::core::Tensor& image, lfs::core::Tensor& output,
                             RidgeWorkspace& workspace, const lfs::core::Tensor& photometric_mask,
                             const MaskPhotoMode mask_mode) {
        using namespace lfs::core;
        LFS_ASSERT(image.device() == Device::CUDA && image.ndim() == 3 && image.shape()[0] == 3);
        LFS_ASSERT(image.is_contiguous() && image.shape()[1] > 0 && image.shape()[2] > 0);
        LFS_ASSERT(image.dtype() == DataType::Float32 || image.dtype() == DataType::UInt8);
        const int height = static_cast<int>(image.shape()[1]);
        const int width = static_cast<int>(image.shape()[2]);
        const Tensor mask = photometric_mask.is_valid() && photometric_mask.ndim() == 3
                                ? photometric_mask.squeeze(0)
                                : photometric_mask;
        const bool masked = mask.is_valid() && mask.numel() > 0;
        if (masked) {
            LFS_ASSERT(mask.device() == Device::CUDA && mask.ndim() == 2 &&
                       mask.shape()[0] == static_cast<size_t>(height) &&
                       mask.shape()[1] == static_cast<size_t>(width));
            LFS_ASSERT(mask.dtype() == DataType::Float32 || mask.dtype() == DataType::UInt8 || mask.dtype() == DataType::Bool);
        }
        // Fused 2D smem-tiled kernel requires no global `workspace.horizontal` band buffer (-16 MiB VRAM).
        workspace.horizontal = {};
        ensure_reduction_buffer(workspace.reduction, masked);
        LFS_ASSERT((output.shape() == TensorShape{static_cast<size_t>(height), static_cast<size_t>(width)}));
        LFS_ASSERT(output.dtype() == DataType::Float32 && output.device() == Device::CUDA);
        const auto stream = image.stream();
        if (masked)
            mask.sync_to_stream(stream);
        workspace.reduction.set_stream(stream);
        output.set_stream(stream);
        nvtxRangePushA("structure_map");
        const RidgePlan plan{
            .output = output.ptr<float>(),
            .reduction = workspace.reduction.ptr<float>(),
            .height = height,
            .width = width,
            .stream = stream};
        if (image.dtype() == DataType::UInt8)
            launch_ridge_map(image.ptr<uint8_t>(), mask, mask_mode, plan);
        else
            launch_ridge_map(image.ptr<float>(), mask, mask_mode, plan);
        nvtxRangePop();
    }

    void ridge_structure_map(const lfs::core::Tensor& image, lfs::core::Tensor& output,
                             RidgeWorkspace& workspace) {
        ridge_structure_map(image, output, workspace, {}, MaskPhotoMode::BinaryGt0);
    }

    void structure_photometric_weight(const lfs::core::Tensor& structure, const lfs::core::Tensor& base_weight,
                                      lfs::core::Tensor& output, const float gain,
                                      const bool valid_padding, const lfs::core::Tensor& measure) {
        using namespace lfs::core;
        LFS_ASSERT(structure.device() == Device::CUDA && structure.ndim() == 2 && structure.dtype() == DataType::Float32);
        LFS_ASSERT(std::isfinite(gain) && gain >= 0.0f && gain <= 4.0f);
        LFS_ASSERT(!base_weight.is_valid() || (base_weight.device() == Device::CUDA && base_weight.shape() == structure.shape()));
        if (!output.is_valid() || output.shape() != structure.shape())
            output = Tensor::empty(structure.shape(), Device::CUDA);
        const int height = static_cast<int>(structure.shape()[0]);
        const int width = static_cast<int>(structure.shape()[1]);
        const int blocks = lane_blocks(structure.numel(), BLOCK_SIZE);
        const auto stream = structure.stream();
        if (measure.is_valid()) {
            LFS_ASSERT(measure.shape() == structure.shape() && measure.dtype() == DataType::Float32 && measure.is_contiguous());
            measure.sync_to_stream(stream);
        }
        const float* center = measure.is_valid() ? measure.ptr<float>() : nullptr;
        output.set_stream(stream);
        if (base_weight.is_valid() && (base_weight.dtype() == DataType::UInt8 || base_weight.dtype() == DataType::Bool)) {
            const auto* const base = base_weight.ptr<uint8_t>();
            weight_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
                structure.ptr<float>(), base, output.ptr<float>(), height, width, gain, valid_padding, center,
                lanes_aligned(structure.ptr<float>(), base, output.ptr<float>(), center));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.weight_u8");
        } else {
            LFS_ASSERT(!base_weight.is_valid() || base_weight.dtype() == DataType::Float32);
            const float* const base = base_weight.is_valid() ? base_weight.ptr<float>() : nullptr;
            weight_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
                structure.ptr<float>(), base, output.ptr<float>(), height, width, gain, valid_padding, center,
                lanes_aligned(structure.ptr<float>(), base, output.ptr<float>(), center));
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.weight");
    }
    void structure_densification_weight(lfs::core::Tensor& error, const lfs::core::Tensor& structure, const float gain) {
        using namespace lfs::core;
        LFS_ASSERT(std::isfinite(gain) && gain >= 0.0f);
        if (gain == 0.0f)
            return;
        LFS_ASSERT(error.device() == Device::CUDA && error.ndim() == 2 && error.dtype() == DataType::Float32 && error.is_contiguous());
        LFS_ASSERT(structure.device() == Device::CUDA && structure.shape() == error.shape() && structure.dtype() == DataType::Float32 && structure.is_contiguous());
        const auto stream = error.stream();
        structure.sync_to_stream(stream);
        densification_weight_kernel<<<lane_blocks(error.numel(), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
            error.ptr<float>(), structure.ptr<float>(), error.numel(), gain,
            lanes_aligned(error.ptr<float>(), structure.ptr<float>()));
        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.densification");
    }

} // namespace lfs::training::kernels
