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

namespace lfs::training::kernels {
    namespace {
        constexpr int BLOCK_SIZE = 256;
        constexpr int MAX_FILTER_RADIUS = 10;
        constexpr int HORIZONTAL_TILE_WIDTH = 128;
        constexpr int VERTICAL_TILE_WIDTH = 32;
        constexpr int VERTICAL_TILE_HEIGHT = 8;
        constexpr std::array<double, 4> RIDGE_SIGMAS{0.8, 1.2, 1.8, 2.5};
        constexpr float STRUCTURE_RESPONSE_CAP = 4.0f;
        constexpr uint32_t INVALID_RESPONSE_BITS = 0x7fc00001u;

        __global__ void densification_weight_kernel(float* error, const float* structure, size_t n, float gain) {
            const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
            if (i < n)
                error[i] *= 1.0f + gain * fminf(fmaxf(structure[i], 0.0f), STRUCTURE_RESPONSE_CAP);
        }
        struct DerivativeFilter {
            float g[2 * MAX_FILTER_RADIUS + 1];
            float d1[2 * MAX_FILTER_RADIUS + 1];
            float d2[2 * MAX_FILTER_RADIUS + 1];
            int radius;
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

        // Rows of the band are image rows first_row + r, reflected at the image border.
        template <typename T, typename MaskT>
        __global__ void hessian_horizontal(const T* input, const MaskT* mask, float* horizontal, const int height, const int width,
                                           const int first_row, const size_t band_stride,
                                           const DerivativeFilter filter, const MaskPhotoMode mode) {
            __shared__ float tile[HORIZONTAL_TILE_WIDTH + 2 * MAX_FILTER_RADIUS];
            const int tiles_per_row = (width + HORIZONTAL_TILE_WIDTH - 1) / HORIZONTAL_TILE_WIDTH;
            const int band_row = blockIdx.x / tiles_per_row;
            const int image_row = first_row + band_row;
            const int row = image_row >= 0 && image_row < height ? image_row : reflect_index(image_row, height);
            const int tile_x = (blockIdx.x % tiles_per_row) * HORIZONTAL_TILE_WIDTH;
            const int n = height * width;
            for (int j = threadIdx.x; j < HORIZONTAL_TILE_WIDTH + 2 * filter.radius; j += blockDim.x) {
                const int source_x = tile_x + j - filter.radius;
                const int reflected_x = source_x >= 0 && source_x < width ? source_x : reflect_index(source_x, width);
                const int source = row * width + reflected_x;
                if constexpr (std::is_void_v<MaskT>)
                    tile[j] = luminance_at(input, n, source);
                else
                    tile[j] = photo_keeps(mask[source], mode) ? luminance_at(input, n, source) : invalid_response();
            }
            __syncthreads();
            const int x = tile_x + threadIdx.x;
            if (x >= width)
                return;
            if constexpr (!std::is_void_v<MaskT>) {
                for (int k = -filter.radius; k <= filter.radius; ++k) {
                    if (is_invalid_response(tile[threadIdx.x + k + filter.radius])) {
                        const size_t i = static_cast<size_t>(band_row) * width + x;
                        horizontal[i] = invalid_response();
                        horizontal[band_stride + i] = invalid_response();
                        horizontal[2 * band_stride + i] = invalid_response();
                        return;
                    }
                }
            }
            float g = 0.0f, d1 = 0.0f, d2 = 0.0f;
            for (int k = -filter.radius; k <= filter.radius; ++k) {
                const float value = tile[threadIdx.x + k + filter.radius];
                const int j = k + filter.radius;
                g += value * filter.g[j];
                d1 += value * filter.d1[j];
                d2 += value * filter.d2[j];
            }
            const size_t i = static_cast<size_t>(band_row) * width + x;
            horizontal[i] = g;
            horizontal[band_stride + i] = d1;
            horizontal[2 * band_stride + i] = d2;
        }

        // The band holds the horizontal responses of image rows first_row - radius onwards.
        template <bool Masked>
        __global__ void hessian_vertical(const float* horizontal, float* output,
                                         const int height, const int width, const int first_row,
                                         const size_t band_stride, const DerivativeFilter filter,
                                         const bool first_scale) {
            __shared__ float tile[3][VERTICAL_TILE_WIDTH * (VERTICAL_TILE_HEIGHT + 2 * MAX_FILTER_RADIUS)];
            const int tiles_per_row = (width + VERTICAL_TILE_WIDTH - 1) / VERTICAL_TILE_WIDTH;
            const int tile_x = (blockIdx.x % tiles_per_row) * VERTICAL_TILE_WIDTH;
            const int band_tile_y = (blockIdx.x / tiles_per_row) * VERTICAL_TILE_HEIGHT;
            const int tile_y = first_row + band_tile_y;
            const int thread = threadIdx.y * blockDim.x + threadIdx.x;
            const int tile_elements = VERTICAL_TILE_WIDTH * (VERTICAL_TILE_HEIGHT + 2 * filter.radius);
            for (int j = thread; j < tile_elements; j += blockDim.x * blockDim.y) {
                const int x = tile_x + j % VERTICAL_TILE_WIDTH;
                const size_t source = static_cast<size_t>(band_tile_y + j / VERTICAL_TILE_WIDTH) * width + x;
                tile[0][j] = x < width ? horizontal[source] : 0.0f;
                tile[1][j] = x < width ? horizontal[band_stride + source] : 0.0f;
                tile[2][j] = x < width ? horizontal[2 * band_stride + source] : 0.0f;
            }
            __syncthreads();
            const int x = tile_x + threadIdx.x, y = tile_y + threadIdx.y;
            if (x >= width || y >= height)
                return;
            if constexpr (Masked) {
                for (int k = -filter.radius; k <= filter.radius; ++k) {
                    const int source = (threadIdx.y + k + filter.radius) * VERTICAL_TILE_WIDTH + threadIdx.x;
                    if (is_invalid_response(tile[0][source])) {
                        if (first_scale)
                            output[y * width + x] = 0.0f;
                        return;
                    }
                }
            }
            float hxx = 0.0f, hxy = 0.0f, hyy = 0.0f;
            for (int k = -filter.radius; k <= filter.radius; ++k) {
                const int source = (threadIdx.y + k + filter.radius) * VERTICAL_TILE_WIDTH + threadIdx.x;
                const int j = k + filter.radius;
                hxx += tile[2][source] * filter.g[j];
                hxy += tile[1][source] * filter.d1[j];
                hyy += tile[0][source] * filter.d2[j];
            }
            hxx *= filter.sigma_sq;
            hxy *= filter.sigma_sq;
            hyy *= filter.sigma_sq;
            const float disc = sqrtf(fmaxf((hxx - hyy) * (hxx - hyy) + 4.0f * hxy * hxy, 0.0f));
            const float a = fabsf(0.5f * (hxx + hyy + disc));
            const float b = fabsf(0.5f * (hxx + hyy - disc));
            const float hi = fmaxf(a, b), lo = fminf(a, b);
            const float response = hi * (hi - lo) / (hi + lo + 1e-6f);
            const int i = y * width + x;
            output[i] = first_scale ? response : fmaxf(output[i], response);
        }

        template <typename T, typename MaskT>
        __global__ void structure_sum(const float* data, const T* image, const MaskT* mask,
                                      float* partial, const int n, const MaskPhotoMode mode) {
            float sum = 0.0f, minimum = std::numeric_limits<float>::infinity(), maximum = -std::numeric_limits<float>::infinity();
            float valid_count = 0.0f;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
                if constexpr (!std::is_void_v<MaskT>) {
                    if (!photo_keeps(mask[i], mode))
                        continue;
                }
                sum += data[i];
                if constexpr (!std::is_void_v<MaskT>)
                    valid_count += 1.0f;
                const float luminance = luminance_at(image, n, i);
                minimum = fminf(minimum, luminance);
                maximum = fmaxf(maximum, luminance);
            }
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if constexpr (!std::is_void_v<MaskT>)
                valid_count = lfs::core::warp_ops::block_reduce_sum(valid_count);
            minimum = lfs::core::warp_ops::block_reduce_min(minimum);
            maximum = lfs::core::warp_ops::block_reduce_max(maximum);
            if (threadIdx.x == 0) {
                partial[blockIdx.x] = sum;
                partial[1024 + blockIdx.x] = minimum;
                partial[2048 + blockIdx.x] = maximum;
                if constexpr (!std::is_void_v<MaskT>)
                    partial[3072 + blockIdx.x] = valid_count;
            }
        }

        template <bool Masked>
        __global__ void normalize_structure(float* data, const float* partial, const int blocks, const int n) {
            __shared__ float inv_mean;
            float sum = 0.0f, minimum = std::numeric_limits<float>::infinity(), maximum = -std::numeric_limits<float>::infinity();
            float valid_count = 0.0f;
            for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
                sum += partial[i];
                if constexpr (Masked)
                    valid_count += partial[3072 + i];
                minimum = fminf(minimum, partial[1024 + i]);
                maximum = fmaxf(maximum, partial[2048 + i]);
            }
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if constexpr (Masked)
                valid_count = lfs::core::warp_ops::block_reduce_sum(valid_count);
            minimum = lfs::core::warp_ops::block_reduce_min(minimum);
            maximum = lfs::core::warp_ops::block_reduce_max(maximum);
            if (threadIdx.x == 0)
                inv_mean = sum > 0.0f && maximum > minimum
                               ? (Masked ? valid_count : static_cast<float>(n)) / sum
                               : 0.0f;
            __syncthreads();
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                data[i] *= inv_mean;
        }

        template <typename T>
        __global__ void weight_kernel(const float* structure, const T* base, float* output,
                                      const int height, const int width, const float gain,
                                      const bool valid_padding, const float* measure) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= height * width)
                return;
            const int x = i % width, y = i / width;
            const bool inside = !valid_padding || height <= 10 || width <= 10 ||
                                (x >= 5 && x < width - 5 && y >= 5 && y < height - 5);
            float base_value = 1.0f;
            if (base != nullptr) {
                if constexpr (std::is_same_v<T, uint8_t>)
                    base_value = base[i] != 0 ? 1.0f : 0.0f;
                else
                    base_value = base[i];
            }
            // The Hessian was computed from physical samples, including
            // overlap context. Ownership applies only to its loss center.
            if (measure)
                base_value *= measure[i];
            output[i] = inside ? base_value * (1.0f + gain * fminf(structure[i], STRUCTURE_RESPONSE_CAP)) : 0.0f;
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
            const size_t budget_rows = budget_bytes / (3 * width * sizeof(float));
            const size_t rows = budget_rows > 2 * MAX_FILTER_RADIUS ? budget_rows - 2 * MAX_FILTER_RADIUS : 0;
            const size_t aligned = std::max<size_t>(VERTICAL_TILE_HEIGHT, rows / VERTICAL_TILE_HEIGHT * VERTICAL_TILE_HEIGHT);
            const size_t padded_height = (height + VERTICAL_TILE_HEIGHT - 1) / VERTICAL_TILE_HEIGHT * VERTICAL_TILE_HEIGHT;
            return std::min(aligned, padded_height);
        }

        void ensure_reduction_buffer(lfs::core::Tensor& reduction, const bool masked) {
            const size_t min_elems = masked ? 4096u : 3072u;
            if (!reduction.is_valid() || reduction.numel() < min_elems) {
                reduction = lfs::core::Tensor::empty({min_elems}, lfs::core::Device::CUDA);
            }
        }
    } // namespace

    size_t RidgeWorkspace::band_rows(const size_t height, const size_t width) const {
        return band_rows_for_budget(height, width, band_bytes);
    }

    void RidgeWorkspace::ensure_size(const size_t band_rows, const size_t width, const bool masked) {
        const lfs::core::TensorShape shape{3, band_rows + 2 * MAX_FILTER_RADIUS, width};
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
        const int n = height * width;
        const size_t min_band_bytes =
            3 * (static_cast<size_t>(VERTICAL_TILE_HEIGHT) + 2 * MAX_FILTER_RADIUS) *
            static_cast<size_t>(width) * sizeof(float);
        int band_rows = 0;
        size_t band_stride = 0;
        float* horizontal_ptr = nullptr;
        if (workspace.step_scratch && workspace.step_scratch_bytes >= min_band_bytes) {
            const size_t effective_budget = std::min(workspace.band_bytes, workspace.step_scratch_bytes);
            const size_t rows = band_rows_for_budget(
                static_cast<size_t>(height), static_cast<size_t>(width), effective_budget);
            const size_t stride = (rows + 2 * MAX_FILTER_RADIUS) * static_cast<size_t>(width);
            const size_t needed_bytes = 3 * stride * sizeof(float);
            if (needed_bytes <= workspace.step_scratch_bytes) {
                if (char* const borrowed = workspace.step_scratch(needed_bytes)) {
                    horizontal_ptr = reinterpret_cast<float*>(borrowed);
                    band_rows = static_cast<int>(rows);
                    band_stride = stride;
                    // Drop any owned pool backing now that the arena covers this step.
                    workspace.horizontal = {};
                    ensure_reduction_buffer(workspace.reduction, masked);
                }
            }
        }
        if (horizontal_ptr == nullptr) {
            band_rows = static_cast<int>(workspace.band_rows(static_cast<size_t>(height), static_cast<size_t>(width)));
            workspace.ensure_size(static_cast<size_t>(band_rows), static_cast<size_t>(width), masked);
            band_stride = workspace.horizontal.numel() / 3;
            horizontal_ptr = workspace.horizontal.ptr<float>();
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
        const int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const int horizontal_tiles = (width + HORIZONTAL_TILE_WIDTH - 1) / HORIZONTAL_TILE_WIDTH;
        const int vertical_tiles = (width + VERTICAL_TILE_WIDTH - 1) / VERTICAL_TILE_WIDTH;
        const dim3 vertical_threads(VERTICAL_TILE_WIDTH, VERTICAL_TILE_HEIGHT);
        bool first_scale = true;
        for (const double sigma : RIDGE_SIGMAS) {
            DerivativeFilter filter{};
            filter.radius = static_cast<int>(4.0 * sigma + 0.5);
            LFS_ASSERT(filter.radius <= MAX_FILTER_RADIUS);
            filter.sigma_sq = static_cast<float>(sigma * sigma);
            double sum = 0.0;
            for (int k = -filter.radius; k <= filter.radius; ++k)
                sum += std::exp(-0.5 * k * k / (sigma * sigma));
            for (int k = -filter.radius; k <= filter.radius; ++k) {
                const double g = std::exp(-0.5 * k * k / (sigma * sigma)) / sum;
                const int j = k + filter.radius;
                filter.g[j] = static_cast<float>(g);
                filter.d1[j] = static_cast<float>(k * g / (sigma * sigma));
                filter.d2[j] = static_cast<float>((k * k / (sigma * sigma) - 1.0) * g / (sigma * sigma));
            }
            for (int first_row = 0; first_row < height; first_row += band_rows) {
                const int rows = std::min(band_rows, (height - first_row + VERTICAL_TILE_HEIGHT - 1) / VERTICAL_TILE_HEIGHT * VERTICAL_TILE_HEIGHT);
                const int horizontal_blocks = horizontal_tiles * (rows + 2 * filter.radius);
                if (image.dtype() == DataType::UInt8) {
                    if (!masked) {
                        hessian_horizontal<uint8_t, void><<<horizontal_blocks, HORIZONTAL_TILE_WIDTH, 0, stream>>>(
                            image.ptr<uint8_t>(), nullptr, horizontal_ptr, height, width,
                            first_row - filter.radius, band_stride, filter, mask_mode);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_horizontal_u8");
                    } else if (mask.dtype() == DataType::Float32) {
                        hessian_horizontal<uint8_t, float><<<horizontal_blocks, HORIZONTAL_TILE_WIDTH, 0, stream>>>(
                            image.ptr<uint8_t>(), mask.ptr<float>(), horizontal_ptr, height, width,
                            first_row - filter.radius, band_stride, filter, mask_mode);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_horizontal_u8");
                    } else {
                        hessian_horizontal<uint8_t, uint8_t><<<horizontal_blocks, HORIZONTAL_TILE_WIDTH, 0, stream>>>(
                            image.ptr<uint8_t>(), mask.ptr<uint8_t>(), horizontal_ptr, height, width,
                            first_row - filter.radius, band_stride, filter, mask_mode);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_horizontal_u8");
                    }
                } else {
                    if (!masked) {
                        hessian_horizontal<float, void><<<horizontal_blocks, HORIZONTAL_TILE_WIDTH, 0, stream>>>(
                            image.ptr<float>(), nullptr, horizontal_ptr, height, width,
                            first_row - filter.radius, band_stride, filter, mask_mode);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_horizontal_f32");
                    } else if (mask.dtype() == DataType::Float32) {
                        hessian_horizontal<float, float><<<horizontal_blocks, HORIZONTAL_TILE_WIDTH, 0, stream>>>(
                            image.ptr<float>(), mask.ptr<float>(), horizontal_ptr, height, width,
                            first_row - filter.radius, band_stride, filter, mask_mode);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_horizontal_f32");
                    } else {
                        hessian_horizontal<float, uint8_t><<<horizontal_blocks, HORIZONTAL_TILE_WIDTH, 0, stream>>>(
                            image.ptr<float>(), mask.ptr<uint8_t>(), horizontal_ptr, height, width,
                            first_row - filter.radius, band_stride, filter, mask_mode);
                        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_horizontal_f32");
                    }
                }
                if (masked) {
                    hessian_vertical<true><<<vertical_tiles*(rows / VERTICAL_TILE_HEIGHT), vertical_threads, 0, stream>>>(
                        horizontal_ptr, output.ptr<float>(), height, width, first_row, band_stride, filter, first_scale);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_vertical");
                } else {
                    hessian_vertical<false><<<vertical_tiles*(rows / VERTICAL_TILE_HEIGHT), vertical_threads, 0, stream>>>(
                        horizontal_ptr, output.ptr<float>(), height, width, first_row, band_stride, filter, first_scale);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.hessian_vertical");
                }
            }
            first_scale = false;
        }
        const int reduction_blocks = std::min(blocks, 1024);
        if (image.dtype() == DataType::UInt8) {
            if (!masked) {
                structure_sum<uint8_t, void><<<reduction_blocks, BLOCK_SIZE, 0, stream>>>(
                    output.ptr<float>(), image.ptr<uint8_t>(), nullptr, workspace.reduction.ptr<float>(), n, mask_mode);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.sum_u8");
            } else if (mask.dtype() == DataType::Float32) {
                structure_sum<uint8_t, float><<<reduction_blocks, BLOCK_SIZE, 0, stream>>>(
                    output.ptr<float>(), image.ptr<uint8_t>(), mask.ptr<float>(), workspace.reduction.ptr<float>(), n, mask_mode);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.sum_u8");
            } else {
                structure_sum<uint8_t, uint8_t><<<reduction_blocks, BLOCK_SIZE, 0, stream>>>(
                    output.ptr<float>(), image.ptr<uint8_t>(), mask.ptr<uint8_t>(), workspace.reduction.ptr<float>(), n, mask_mode);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.sum_u8");
            }
        } else {
            if (!masked) {
                structure_sum<float, void><<<reduction_blocks, BLOCK_SIZE, 0, stream>>>(
                    output.ptr<float>(), image.ptr<float>(), nullptr, workspace.reduction.ptr<float>(), n, mask_mode);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.sum_f32");
            } else if (mask.dtype() == DataType::Float32) {
                structure_sum<float, float><<<reduction_blocks, BLOCK_SIZE, 0, stream>>>(
                    output.ptr<float>(), image.ptr<float>(), mask.ptr<float>(), workspace.reduction.ptr<float>(), n, mask_mode);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.sum_f32");
            } else {
                structure_sum<float, uint8_t><<<reduction_blocks, BLOCK_SIZE, 0, stream>>>(
                    output.ptr<float>(), image.ptr<float>(), mask.ptr<uint8_t>(), workspace.reduction.ptr<float>(), n, mask_mode);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.sum_f32");
            }
        }
        if (masked) {
            normalize_structure<true><<<blocks, BLOCK_SIZE, 0, stream>>>(
                output.ptr<float>(), workspace.reduction.ptr<float>(), reduction_blocks, n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.ridge");
        } else {
            normalize_structure<false><<<blocks, BLOCK_SIZE, 0, stream>>>(
                output.ptr<float>(), workspace.reduction.ptr<float>(), reduction_blocks, n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.ridge");
        }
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
        const int blocks = (height * width + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const auto stream = structure.stream();
        if (measure.is_valid()) {
            LFS_ASSERT(measure.shape() == structure.shape() && measure.dtype() == DataType::Float32 && measure.is_contiguous());
            measure.sync_to_stream(stream);
        }
        const float* center = measure.is_valid() ? measure.ptr<float>() : nullptr;
        output.set_stream(stream);
        if (base_weight.is_valid() && (base_weight.dtype() == DataType::UInt8 || base_weight.dtype() == DataType::Bool)) {
            weight_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(structure.ptr<float>(), base_weight.ptr<uint8_t>(), output.ptr<float>(),
                                                             height, width, gain, valid_padding, center);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.weight_u8");
        } else {
            LFS_ASSERT(!base_weight.is_valid() || base_weight.dtype() == DataType::Float32);
            weight_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(structure.ptr<float>(), base_weight.is_valid() ? base_weight.ptr<float>() : nullptr,
                                                             output.ptr<float>(), height, width, gain, valid_padding, center);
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
        constexpr int threads = 256;
        const auto blocks = static_cast<unsigned>((error.numel() + threads - 1) / threads);
        densification_weight_kernel<<<blocks, threads, 0, stream>>>(error.ptr<float>(), structure.ptr<float>(), error.numel(), gain);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.structure.densification");
    }

} // namespace lfs::training::kernels
