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
        constexpr int HORIZONTAL_TILE_WIDTH = 128;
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

        // Row r of the band is image row first_row + r, reflected at the image border.
        // Excluded pixels carry the invalid marker, so the filter passes need neither image nor mask.
        template <typename T, typename MaskT>
        __global__ void band_luminance(const T* __restrict__ image, const MaskT* __restrict__ mask,
                                       float* __restrict__ luminance, const int height, const int width,
                                       const int first_row, const int band_pixels, const MaskPhotoMode mode) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= band_pixels)
                return;
            const int n = height * width;
            int source = first_row * width + i;
            if (source < 0 || source >= n)
                source = reflect_index(first_row + i / width, height) * width + i % width;
            if constexpr (!std::is_void_v<MaskT>) {
                if (!photo_keeps(mask[source], mode)) {
                    luminance[i] = invalid_response();
                    return;
                }
            }
            luminance[i] = luminance_at(image, n, source);
        }

        // `luminance` starts at the first band row this radius needs.
        template <int Radius, bool Masked>
        __global__ void hessian_horizontal(const float* __restrict__ luminance, float* __restrict__ horizontal,
                                           const int width, const size_t band_stride, const DerivativeFilter filter) {
            static_assert(2 * Radius <= HORIZONTAL_TILE_WIDTH);
            __shared__ float tile[HORIZONTAL_TILE_WIDTH + 2 * Radius];
            const int tiles_per_row = (width + HORIZONTAL_TILE_WIDTH - 1) / HORIZONTAL_TILE_WIDTH;
            const size_t row = static_cast<size_t>(blockIdx.x / tiles_per_row) * width;
            const int tile_x = (blockIdx.x % tiles_per_row) * HORIZONTAL_TILE_WIDTH;
            bool any_valid = false;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int j = pass * HORIZONTAL_TILE_WIDTH + threadIdx.x;
                if (j < HORIZONTAL_TILE_WIDTH + 2 * Radius) {
                    const int source_x = tile_x + j - Radius;
                    const int reflected_x = source_x >= 0 && source_x < width ? source_x : reflect_index(source_x, width);
                    const float value = luminance[row + reflected_x];
                    tile[j] = value;
                    any_valid |= !is_invalid_response(value);
                }
            }
            const int x = tile_x + threadIdx.x;
            if constexpr (Masked) {
                if (!__syncthreads_or(any_valid)) {
                    if (x < width)
                        horizontal[row + x] = invalid_response();
                    return;
                }
            } else {
                __syncthreads();
            }
            if (x >= width)
                return;
            bool valid = true;
            float g = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
            for (int j = 0; j <= 2 * Radius; ++j) {
                const float value = tile[threadIdx.x + j];
                if constexpr (Masked)
                    valid &= !is_invalid_response(value);
                g += value * filter.g[j];
                d1 += value * filter.d1[j];
                d2 += value * filter.d2[j];
            }
            const size_t i = row + x;
            // The vertical pass tests only the first plane and discards the others where it is invalid.
            if (!valid) {
                horizontal[i] = invalid_response();
                return;
            }
            horizontal[i] = g;
            horizontal[band_stride + i] = d1;
            horizontal[2 * band_stride + i] = d2;
        }

        // The band holds the horizontal responses of image rows first_row - Radius onwards.
        template <int Radius, bool Masked>
        __global__ void hessian_vertical(const float* __restrict__ horizontal, float* __restrict__ output,
                                         const int height, const int width, const int first_row,
                                         const size_t band_stride, const DerivativeFilter filter,
                                         const bool first_scale) {
            constexpr int TILE_ROWS = VERTICAL_TILE_HEIGHT + 2 * Radius;
            constexpr int LOAD_PASSES = (TILE_ROWS + VERTICAL_TILE_HEIGHT - 1) / VERTICAL_TILE_HEIGHT;
            __shared__ float tile[3][TILE_ROWS * VERTICAL_TILE_WIDTH];
            const int tiles_per_row = (width + VERTICAL_TILE_WIDTH - 1) / VERTICAL_TILE_WIDTH;
            const int band_tile_y = (blockIdx.x / tiles_per_row) * VERTICAL_TILE_HEIGHT;
            const int x = (blockIdx.x % tiles_per_row) * VERTICAL_TILE_WIDTH + threadIdx.x;
            const int y = first_row + band_tile_y + threadIdx.y;
            const bool inside = x < width && y < height;
            const int i = y * width + x;

            bool any_valid = false;
#pragma unroll
            for (int pass = 0; pass < LOAD_PASSES; ++pass) {
                const int row = pass * VERTICAL_TILE_HEIGHT + threadIdx.y;
                if (row < TILE_ROWS && x < width) {
                    const float value = horizontal[static_cast<size_t>(band_tile_y + row) * width + x];
                    tile[0][row * VERTICAL_TILE_WIDTH + threadIdx.x] = value;
                    any_valid |= !is_invalid_response(value);
                }
            }
            if constexpr (Masked) {
                if (!__syncthreads_or(any_valid)) {
                    if (first_scale && inside)
                        output[i] = 0.0f;
                    return;
                }
            }
#pragma unroll
            for (int pass = 0; pass < LOAD_PASSES; ++pass) {
                const int row = pass * VERTICAL_TILE_HEIGHT + threadIdx.y;
                if (row < TILE_ROWS && x < width) {
                    const size_t source = static_cast<size_t>(band_tile_y + row) * width + x;
                    const int j = row * VERTICAL_TILE_WIDTH + threadIdx.x;
                    tile[1][j] = horizontal[band_stride + source];
                    tile[2][j] = horizontal[2 * band_stride + source];
                }
            }
            __syncthreads();
            if (!inside)
                return;

            bool valid = true;
            float hxx = 0.0f, hxy = 0.0f, hyy = 0.0f;
#pragma unroll
            for (int j = 0; j <= 2 * Radius; ++j) {
                const int source = (threadIdx.y + j) * VERTICAL_TILE_WIDTH + threadIdx.x;
                const float smoothed = tile[0][source];
                if constexpr (Masked)
                    valid &= !is_invalid_response(smoothed);
                hxx += tile[2][source] * filter.g[j];
                hxy += tile[1][source] * filter.d1[j];
                hyy += smoothed * filter.d2[j];
            }
            if (!valid) {
                if (first_scale)
                    output[i] = 0.0f;
                return;
            }
            hxx *= filter.sigma_sq;
            hxy *= filter.sigma_sq;
            hyy *= filter.sigma_sq;
            const float disc = sqrtf(fmaxf((hxx - hyy) * (hxx - hyy) + 4.0f * hxy * hxy, 0.0f));
            const float a = fabsf(0.5f * (hxx + hyy + disc));
            const float b = fabsf(0.5f * (hxx + hyy - disc));
            const float hi = fmaxf(a, b), lo = fminf(a, b);
            const float response = hi * (hi - lo) / (hi + lo + 1e-6f);
            output[i] = first_scale ? response : fmaxf(output[i], response);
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

        std::array<DerivativeFilter, RIDGE_SIGMAS.size()> make_ridge_filters() {
            std::array<DerivativeFilter, RIDGE_SIGMAS.size()> filters{};
            for (size_t scale = 0; scale < RIDGE_SIGMAS.size(); ++scale) {
                const double sigma = RIDGE_SIGMAS[scale];
                const int radius = filter_radius(sigma);
                DerivativeFilter& filter = filters[scale];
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
            float* luminance;
            float* horizontal;
            float* output;
            float* reduction;
            size_t band_stride;
            int band_rows;
            int height;
            int width;
            cudaStream_t stream;
        };

        template <size_t Scale, bool Masked>
        void launch_ridge_scale(const RidgePlan& plan, const DerivativeFilter& filter, const int first_row, const int rows) {
            constexpr int radius = filter_radius(RIDGE_SIGMAS[Scale]);
            static_assert(radius <= MAX_FILTER_RADIUS);
            const int horizontal_tiles = (plan.width + HORIZONTAL_TILE_WIDTH - 1) / HORIZONTAL_TILE_WIDTH;
            const int vertical_tiles = (plan.width + VERTICAL_TILE_WIDTH - 1) / VERTICAL_TILE_WIDTH;
            const int horizontal_blocks = horizontal_tiles * (rows + 2 * radius);
            const int vertical_blocks = vertical_tiles * (rows / VERTICAL_TILE_HEIGHT);
            const dim3 vertical_threads(VERTICAL_TILE_WIDTH, VERTICAL_TILE_HEIGHT);
            const float* const luminance = plan.luminance + static_cast<size_t>(MAX_FILTER_RADIUS - radius) * plan.width;
            hessian_horizontal<radius, Masked><<<horizontal_blocks, HORIZONTAL_TILE_WIDTH, 0, plan.stream>>>(
                luminance, plan.horizontal, plan.width, plan.band_stride, filter);
            LFS_CUDA_LAUNCH_CHECK(plan.stream, "training.structure.hessian_horizontal");
            hessian_vertical<radius, Masked><<<vertical_blocks, vertical_threads, 0, plan.stream>>>(
                plan.horizontal, plan.output, plan.height, plan.width, first_row, plan.band_stride, filter, Scale == 0);
            LFS_CUDA_LAUNCH_CHECK(plan.stream, "training.structure.hessian_vertical");
        }

        template <bool Masked, size_t... Scales>
        void launch_ridge_scales(const RidgePlan& plan, const int first_row, const int rows, std::index_sequence<Scales...>) {
            static const auto filters = make_ridge_filters();
            (launch_ridge_scale<Scales, Masked>(plan, filters[Scales], first_row, rows), ...);
        }

        template <typename T, typename MaskT>
        void launch_ridge_map(const T* const image, const MaskT* const mask, const MaskPhotoMode mode, const RidgePlan& plan) {
            constexpr bool masked = !std::is_void_v<MaskT>;
            const auto stream = plan.stream;
            const int n = plan.height * plan.width;
            for (int first_row = 0; first_row < plan.height; first_row += plan.band_rows) {
                const int rows = std::min(plan.band_rows, (plan.height - first_row + VERTICAL_TILE_HEIGHT - 1) /
                                                              VERTICAL_TILE_HEIGHT * VERTICAL_TILE_HEIGHT);
                const int band_pixels = (rows + 2 * MAX_FILTER_RADIUS) * plan.width;
                band_luminance<T, MaskT><<<(band_pixels + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
                    image, mask, plan.luminance, plan.height, plan.width, first_row - MAX_FILTER_RADIUS, band_pixels, mode);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.luminance");
                launch_ridge_scales<masked>(plan, first_row, rows, std::make_index_sequence<RIDGE_SIGMAS.size()>{});
            }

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
        const size_t min_band_bytes =
            BAND_PLANES * (static_cast<size_t>(VERTICAL_TILE_HEIGHT) + 2 * MAX_FILTER_RADIUS) *
            static_cast<size_t>(width) * sizeof(float);
        int band_rows = 0;
        size_t band_stride = 0;
        float* band_ptr = nullptr;
        if (workspace.step_scratch && workspace.step_scratch_bytes >= min_band_bytes) {
            const size_t effective_budget = std::min(workspace.borrowed_band_bytes, workspace.step_scratch_bytes);
            const size_t rows = band_rows_for_budget(
                static_cast<size_t>(height), static_cast<size_t>(width), effective_budget);
            const size_t stride = (rows + 2 * MAX_FILTER_RADIUS) * static_cast<size_t>(width);
            const size_t needed_bytes = BAND_PLANES * stride * sizeof(float);
            if (needed_bytes <= workspace.step_scratch_bytes) {
                if (char* const borrowed = workspace.step_scratch(needed_bytes)) {
                    band_ptr = reinterpret_cast<float*>(borrowed);
                    band_rows = static_cast<int>(rows);
                    band_stride = stride;
                    // Drop any owned pool backing now that the arena covers this step.
                    workspace.horizontal = {};
                    ensure_reduction_buffer(workspace.reduction, masked);
                }
            }
        }
        if (band_ptr == nullptr) {
            band_rows = static_cast<int>(workspace.band_rows(static_cast<size_t>(height), static_cast<size_t>(width)));
            workspace.ensure_size(static_cast<size_t>(band_rows), static_cast<size_t>(width), masked);
            band_stride = workspace.horizontal.numel() / BAND_PLANES;
            band_ptr = workspace.horizontal.ptr<float>();
        }
        LFS_ASSERT((output.shape() == TensorShape{static_cast<size_t>(height), static_cast<size_t>(width)}));
        LFS_ASSERT(output.dtype() == DataType::Float32 && output.device() == Device::CUDA);
        const auto stream = image.stream();
        if (masked)
            mask.sync_to_stream(stream);
        if (workspace.horizontal.is_valid())
            workspace.horizontal.set_stream(stream);
        workspace.reduction.set_stream(stream);
        output.set_stream(stream);
        nvtxRangePushA("structure_map");
        const RidgePlan plan{
            .luminance = band_ptr,
            .horizontal = band_ptr + band_stride,
            .output = output.ptr<float>(),
            .reduction = workspace.reduction.ptr<float>(),
            .band_stride = band_stride,
            .band_rows = band_rows,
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
