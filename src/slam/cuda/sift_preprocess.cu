/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "sift_preprocess.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace lfs::sfm::cuda {
    namespace {
        constexpr int kBlock = 16;
        constexpr int kCoefficientBlock = 256;
        constexpr int kLanczosRadius = 3;
        constexpr float kPi = 3.14159265358979323846f;

        void check_launch(const cudaError_t error, const char* context) {
            if (error != cudaSuccess) {
                throw std::runtime_error(std::format("{}: {}", context, cudaGetErrorString(error)));
            }
        }

        struct MatrixDimensions {
            int height;
            int width;
        };

        struct ChwDimensions {
            int channels;
            int height;
            int width;
        };

        [[nodiscard]] ChwDimensions validate_cuda_chw_image(
            const lfs::core::Tensor& image) {
            using lfs::core::DataType;
            using lfs::core::Device;

            if (!image.is_valid() || image.device() != Device::CUDA || image.ndim() != 3) {
                throw std::invalid_argument("SIFT decode must be a valid CUDA CHW tensor");
            }
            if (image.dtype() != DataType::UInt8 && image.dtype() != DataType::Float32) {
                throw std::invalid_argument("SIFT decode must be uint8 or float32");
            }
            if (!image.is_contiguous()) {
                throw std::invalid_argument("SIFT decode must be contiguous CHW storage");
            }
            const std::size_t channels = image.shape()[0];
            const std::size_t height = image.shape()[1];
            const std::size_t width = image.shape()[2];
            if ((channels != 1 && channels != 3) || height == 0 || width == 0 ||
                height > std::numeric_limits<int>::max() ||
                width > std::numeric_limits<int>::max()) {
                throw std::invalid_argument(
                    "SIFT decode must have signed-int shape [1|3,H,W]");
            }
            if (height > std::numeric_limits<std::size_t>::max() / width) {
                throw std::overflow_error("SIFT decode pixel-count overflow");
            }
            const std::size_t pixels = height * width;
            if (pixels > std::numeric_limits<std::size_t>::max() / channels) {
                throw std::overflow_error("SIFT decode element-count overflow");
            }
            const std::size_t elements = pixels * channels;
            const std::size_t element_bytes =
                image.dtype() == DataType::UInt8 ? sizeof(std::uint8_t) : sizeof(float);
            if (elements > std::numeric_limits<std::size_t>::max() / element_bytes) {
                throw std::overflow_error("SIFT decode byte-count overflow");
            }
            if (image.numel() != elements || image.bytes() != elements * element_bytes ||
                image.data_ptr() == nullptr) {
                throw std::invalid_argument(
                    "SIFT decode storage does not match its declared shape");
            }
            return {
                static_cast<int>(channels),
                static_cast<int>(height),
                static_cast<int>(width),
            };
        }

        [[nodiscard]] MatrixDimensions validate_cuda_float_matrix(
            const lfs::core::Tensor& tensor,
            const std::string_view label) {
            if (!tensor.is_valid() || tensor.device() != lfs::core::Device::CUDA ||
                tensor.dtype() != lfs::core::DataType::Float32 || tensor.ndim() != 2 ||
                !tensor.is_contiguous()) {
                throw std::invalid_argument(std::format(
                    "{} must be a contiguous CUDA float32 matrix", label));
            }
            const std::size_t height = tensor.shape()[0];
            const std::size_t width = tensor.shape()[1];
            if (height == 0 || width == 0 || height > std::numeric_limits<int>::max() ||
                width > std::numeric_limits<int>::max()) {
                throw std::invalid_argument(std::format(
                    "{} dimensions must be positive signed-int values", label));
            }
            if (height > std::numeric_limits<std::size_t>::max() / width) {
                throw std::overflow_error(std::format("{} element-count overflow", label));
            }
            const std::size_t elements = height * width;
            if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
                throw std::overflow_error(std::format("{} byte-count overflow", label));
            }
            if (tensor.numel() != elements || tensor.bytes() != elements * sizeof(float) ||
                tensor.data_ptr() == nullptr) {
                throw std::invalid_argument(std::format(
                    "{} storage does not match its declared shape", label));
            }
            return {
                static_cast<int>(height),
                static_cast<int>(width),
            };
        }

        [[nodiscard]] MatrixDimensions validate_cuda_uint8_matrix(
            const lfs::core::Tensor& tensor,
            const std::string_view label) {
            if (!tensor.is_valid() || tensor.device() != lfs::core::Device::CUDA ||
                tensor.dtype() != lfs::core::DataType::UInt8 || tensor.ndim() != 2 ||
                !tensor.is_contiguous()) {
                throw std::invalid_argument(std::format(
                    "{} must be a contiguous CUDA uint8 matrix", label));
            }
            const std::size_t height = tensor.shape()[0];
            const std::size_t width = tensor.shape()[1];
            if (height == 0 || width == 0 || height > std::numeric_limits<int>::max() ||
                width > std::numeric_limits<int>::max()) {
                throw std::invalid_argument(std::format(
                    "{} dimensions must be positive signed-int values", label));
            }
            if (height > std::numeric_limits<std::size_t>::max() / width) {
                throw std::overflow_error(std::format("{} element-count overflow", label));
            }
            const std::size_t elements = height * width;
            if (tensor.numel() != elements || tensor.bytes() != elements ||
                tensor.data_ptr() == nullptr) {
                throw std::invalid_argument(std::format(
                    "{} storage does not match its declared shape", label));
            }
            return {
                static_cast<int>(height),
                static_cast<int>(width),
            };
        }

        template <typename T>
        __device__ float load_channel(const T* data, const std::size_t index);

        template <>
        __device__ float load_channel<std::uint8_t>(const std::uint8_t* data, const std::size_t index) {
            return static_cast<float>(data[index]);
        }

        template <>
        __device__ float load_channel<float>(const float* data, const std::size_t index) {
            return 255.0f * data[index];
        }

        template <typename T>
        __global__ void grayscale_chw_kernel(
            const T* input,
            float* output,
            const int width,
            const int height,
            const int channels) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= width || y >= height)
                return;

            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            const std::size_t plane = static_cast<std::size_t>(width) * height;
            float gray;
            if (channels == 1) {
                gray = load_channel(input, pixel);
            } else {
                const float red = load_channel(input, pixel);
                const float green = load_channel(input, plane + pixel);
                const float blue = load_channel(input, 2 * plane + pixel);
                // Match COLMAP Bitmap::CloneAsGrey, including its uint8 rounding.
                gray = floorf(0.2126f * red + 0.7152f * green + 0.0722f * blue + 0.5f);
            }
            output[pixel] = fminf(255.0f, fmaxf(0.0f, gray)) * (1.0f / 255.0f);
        }

        __global__ void grayscale_hwc_u8_kernel(
            const std::uint8_t* input,
            float* output,
            const int width,
            const int height) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= width || y >= height)
                return;

            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            const std::size_t base = pixel * 3;
            const float red = static_cast<float>(input[base]);
            const float green = static_cast<float>(input[base + 1]);
            const float blue = static_cast<float>(input[base + 2]);
            const float gray = floorf(0.2126f * red + 0.7152f * green + 0.0722f * blue + 0.5f);
            output[pixel] = fminf(255.0f, fmaxf(0.0f, gray)) * (1.0f / 255.0f);
        }

        __global__ void grayscale_hwc_u8_to_u8_kernel(
            const std::uint8_t* input,
            std::uint8_t* output,
            const int width,
            const int height) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= width || y >= height)
                return;

            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            const std::size_t base = pixel * 3;
            const float red = static_cast<float>(input[base]);
            const float green = static_cast<float>(input[base + 1]);
            const float blue = static_cast<float>(input[base + 2]);
            const float gray = floorf(0.2126f * red + 0.7152f * green + 0.0722f * blue + 0.5f);
            output[pixel] = static_cast<std::uint8_t>(fminf(255.0f, fmaxf(0.0f, gray)));
        }

        __global__ void grayscale_chw_uint8_kernel(
            const std::uint8_t* input,
            std::uint8_t* output,
            const int width,
            const int height,
            const int channels) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= width || y >= height)
                return;

            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            const std::size_t plane = static_cast<std::size_t>(width) * height;
            float gray;
            if (channels == 1) {
                gray = load_channel(input, pixel);
            } else {
                const float red = load_channel(input, pixel);
                const float green = load_channel(input, plane + pixel);
                const float blue = load_channel(input, 2 * plane + pixel);
                gray = floorf(0.2126f * red + 0.7152f * green + 0.0722f * blue + 0.5f);
            }
            output[pixel] = static_cast<std::uint8_t>(
                fminf(255.0f, fmaxf(0.0f, gray)));
        }

        __device__ float lanczos3(const float value) {
            // Match OpenImageIO's FilterLanczos3_1D implementation used by
            // Bitmap::Thumbnail, including its near-zero branch and one-sine
            // identity. This is more than a nominal filter-name match: the
            // coefficient values and support boundary agree with COLMAP.
            const float x = fabsf(value);
            if (x > kLanczosRadius)
                return 0.0f;
            if (x < 0.0001f)
                return 1.0f;
            const float sine_one = sinf(x * (1.0f / kLanczosRadius) * kPi);
            const float sine_three = (-4.0f * sine_one * sine_one + 3.0f) * sine_one;
            return kLanczosRadius / (x * x * (kPi * kPi)) * sine_one * sine_three;
        }

        __global__ void precompute_lanczos_coefficients_kernel(
            const int input_size,
            const int output_size,
            const int stride,
            float* coefficients) {
            const int output_index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (output_index >= output_size)
                return;

            const float ratio = static_cast<float>(output_size) / input_size;
            const float center =
                (output_index + 0.5f) * (1.0f / output_size) * input_size;
            const int center_pixel = static_cast<int>(floorf(center));
            const float fraction = center - center_pixel;
            const int radius = (stride - 1) / 2;
            float normalization = 0.0f;
            for (int tap = 0; tap < stride; ++tap) {
                const float weight = lanczos3(ratio * (tap - radius - (fraction - 0.5f)));
                coefficients[static_cast<std::size_t>(output_index) * stride + tap] = weight;
                normalization += weight;
            }
            if (!(normalization > 0.0f) || !isfinite(normalization))
                return;
            for (int tap = 0; tap < stride; ++tap) {
                coefficients[static_cast<std::size_t>(output_index) * stride + tap] /= normalization;
            }
        }

        __global__ void lanczos_horizontal_kernel(
            const float* input,
            const int input_height,
            const int input_width,
            float* intermediate,
            const int output_width,
            const int coefficient_stride,
            const float* coefficients) {
            const int output_x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (output_x >= output_width || y >= input_height)
                return;

            const float center =
                (output_x + 0.5f) * (1.0f / output_width) * input_width;
            const int center_pixel = static_cast<int>(floorf(center));
            const int radius = (coefficient_stride - 1) / 2;
            float value = 0.0f;
            for (int tap = 0; tap < coefficient_stride; ++tap) {
                const int input_x = min(input_width - 1, max(0, center_pixel + tap - radius));
                const float weight = coefficients[static_cast<std::size_t>(output_x) * coefficient_stride + tap];
                // COLMAP/OIIO filters uint8 grayscale values. Work in that
                // same numeric range through both passes, then normalize once
                // at the end for PopSift's float-image contract.
                value += input[static_cast<std::size_t>(y) * input_width + input_x] * (255.0f * weight);
            }
            intermediate[static_cast<std::size_t>(y) * output_width + output_x] = value;
        }

        __global__ void lanczos_horizontal_uint8_kernel(
            const std::uint8_t* input,
            const int input_height,
            const int input_width,
            float* intermediate,
            const int output_width,
            const int coefficient_stride,
            const float* coefficients) {
            const int output_x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (output_x >= output_width || y >= input_height)
                return;

            const float center =
                (output_x + 0.5f) * (1.0f / output_width) * input_width;
            const int center_pixel = static_cast<int>(floorf(center));
            const int radius = (coefficient_stride - 1) / 2;
            float value = 0.0f;
            for (int tap = 0; tap < coefficient_stride; ++tap) {
                const int input_x = min(input_width - 1, max(0, center_pixel + tap - radius));
                const float weight = coefficients[static_cast<std::size_t>(output_x) * coefficient_stride + tap];
                // Reconstruct the exact normalized value produced by the
                // float grayscale kernel before applying the same horizontal
                // filter arithmetic. Keeping the stored source quantized cuts
                // its allocation and read traffic by four without switching to
                // nvJPEG's materially different luminance coefficients.
                const float normalized =
                    static_cast<float>(input[static_cast<std::size_t>(y) * input_width + input_x]) *
                    (1.0f / 255.0f);
                value += normalized * (255.0f * weight);
            }
            intermediate[static_cast<std::size_t>(y) * output_width + output_x] = value;
        }

        __global__ void lanczos_vertical_kernel(
            const float* intermediate,
            const int input_height,
            float* output,
            const int output_height,
            const int output_width,
            const int coefficient_stride,
            const float* coefficients) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int output_y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= output_width || output_y >= output_height)
                return;

            const float center =
                (output_y + 0.5f) * (1.0f / output_height) * input_height;
            const int center_pixel = static_cast<int>(floorf(center));
            const int radius = (coefficient_stride - 1) / 2;
            float value = 0.0f;
            for (int tap = 0; tap < coefficient_stride; ++tap) {
                const int input_y = min(input_height - 1, max(0, center_pixel + tap - radius));
                const float weight = coefficients[static_cast<std::size_t>(output_y) * coefficient_stride + tap];
                value += intermediate[static_cast<std::size_t>(input_y) * output_width + x] * weight;
            }
            output[static_cast<std::size_t>(output_y) * output_width + x] = value * (1.0f / 255.0f);
        }

        __global__ void pack_tile_kernel(
            const float* source,
            const int source_width,
            const int source_height,
            float* atlas,
            const int atlas_width,
            const int tile_x,
            const int tile_y,
            const int tile_width,
            const int tile_height,
            const int guard) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= tile_width || y >= tile_height)
                return;

            const int source_x = min(source_width - 1, max(0, x - guard));
            const int source_y = min(source_height - 1, max(0, y - guard));
            float value = source[static_cast<std::size_t>(source_y) * source_width + source_x];
            // COLMAP resizes into an 8-bit Bitmap. Re-quantizing here keeps the
            // GPU Lanczos path at the same detector input precision.
            value = floorf(fminf(1.0f, fmaxf(0.0f, value)) * 255.0f + 0.5f) * (1.0f / 255.0f);
            atlas[static_cast<std::size_t>(tile_y + y) * atlas_width + tile_x + x] = value;
        }

        [[nodiscard]] lfs::core::Tensor grayscale_uint8_from_chw(
            const lfs::core::Tensor& image,
            cudaStream_t stream) {
            using lfs::core::DataType;
            using lfs::core::Device;
            using lfs::core::Tensor;
            using lfs::core::TensorShape;

            const ChwDimensions dimensions = validate_cuda_chw_image(image);
            if (image.dtype() != DataType::UInt8) {
                throw std::invalid_argument(
                    "SIFT uint8 grayscale input must be a uint8 decode tensor");
            }
            image.sync_to_stream(stream);

            Tensor grayscale = Tensor::empty(
                TensorShape(
                    {static_cast<std::size_t>(dimensions.height),
                     static_cast<std::size_t>(dimensions.width)}),
                Device::CUDA,
                DataType::UInt8);
            grayscale.set_stream(stream);
            const dim3 block(kBlock, kBlock);
            const dim3 grid(
                (dimensions.width + kBlock - 1) / kBlock,
                (dimensions.height + kBlock - 1) / kBlock);
            grayscale_chw_uint8_kernel<<<grid, block, 0, stream>>>(
                image.ptr<std::uint8_t>(),
                grayscale.ptr<std::uint8_t>(),
                dimensions.width,
                dimensions.height,
                dimensions.channels);
            check_launch(cudaGetLastError(), "SIFT uint8 grayscale kernel");
            return grayscale;
        }

        [[nodiscard]] lfs::core::Tensor lanczos3_resize_grayscale_impl(
            const lfs::core::Tensor& grayscale,
            const MatrixDimensions input_dimensions,
            const bool uint8_input,
            const int output_height,
            const int output_width,
            cudaStream_t stream) {
            using lfs::core::DataType;
            using lfs::core::Device;
            using lfs::core::Tensor;
            using lfs::core::TensorShape;

            const int input_height = input_dimensions.height;
            const int input_width = input_dimensions.width;
            if (input_width <= 0 || input_height <= 0 || output_width <= 0 ||
                output_height <= 0 || output_width > input_width ||
                output_height > input_height) {
                throw std::invalid_argument(
                    "SIFT Lanczos3 resize only supports positive downscale dimensions");
            }
            if (output_width == input_width && output_height == input_height) {
                if (uint8_input) {
                    throw std::logic_error(
                        "SIFT uint8 Lanczos path requires an actual downscale");
                }
                return grayscale;
            }

            const auto coefficient_stride = [](const int input_size, const int output_size) {
                const float ratio = static_cast<float>(output_size) / input_size;
                const float raw = std::ceil(kLanczosRadius / ratio);
                if (!std::isfinite(raw) || raw > std::numeric_limits<int>::max()) {
                    throw std::overflow_error("SIFT Lanczos coefficient stride overflow");
                }
                const int radius = static_cast<int>(raw);
                if (radius > (std::numeric_limits<int>::max() - 1) / 2) {
                    throw std::overflow_error("SIFT Lanczos coefficient count overflow");
                }
                return 2 * radius + 1;
            };
            const int stride_x = coefficient_stride(input_width, output_width);
            const int stride_y = coefficient_stride(input_height, output_height);

            grayscale.sync_to_stream(stream);
            Tensor coefficients_x = Tensor::empty(
                TensorShape(
                    {static_cast<std::size_t>(output_width),
                     static_cast<std::size_t>(stride_x)}),
                Device::CUDA,
                DataType::Float32);
            Tensor coefficients_y = Tensor::empty(
                TensorShape(
                    {static_cast<std::size_t>(output_height),
                     static_cast<std::size_t>(stride_y)}),
                Device::CUDA,
                DataType::Float32);
            Tensor intermediate = Tensor::empty(
                TensorShape(
                    {static_cast<std::size_t>(input_height),
                     static_cast<std::size_t>(output_width)}),
                Device::CUDA,
                DataType::Float32);
            Tensor output = Tensor::empty(
                TensorShape(
                    {static_cast<std::size_t>(output_height),
                     static_cast<std::size_t>(output_width)}),
                Device::CUDA,
                DataType::Float32);
            coefficients_x.set_stream(stream);
            coefficients_y.set_stream(stream);
            intermediate.set_stream(stream);
            output.set_stream(stream);

            precompute_lanczos_coefficients_kernel<<<
                (output_width + kCoefficientBlock - 1) / kCoefficientBlock,
                kCoefficientBlock,
                0,
                stream>>>(input_width, output_width, stride_x, coefficients_x.ptr<float>());
            check_launch(cudaGetLastError(), "SIFT horizontal Lanczos coefficient kernel");
            precompute_lanczos_coefficients_kernel<<<
                (output_height + kCoefficientBlock - 1) / kCoefficientBlock,
                kCoefficientBlock,
                0,
                stream>>>(input_height, output_height, stride_y, coefficients_y.ptr<float>());
            check_launch(cudaGetLastError(), "SIFT vertical Lanczos coefficient kernel");

            const dim3 block(kBlock, kBlock);
            const dim3 horizontal_grid(
                (output_width + kBlock - 1) / kBlock,
                (input_height + kBlock - 1) / kBlock);
            if (uint8_input) {
                lanczos_horizontal_uint8_kernel<<<horizontal_grid, block, 0, stream>>>(
                    grayscale.ptr<std::uint8_t>(),
                    input_height,
                    input_width,
                    intermediate.ptr<float>(),
                    output_width,
                    stride_x,
                    coefficients_x.ptr<float>());
                check_launch(cudaGetLastError(), "SIFT horizontal Lanczos3 uint8 kernel");
            } else {
                lanczos_horizontal_kernel<<<horizontal_grid, block, 0, stream>>>(
                    grayscale.ptr<float>(),
                    input_height,
                    input_width,
                    intermediate.ptr<float>(),
                    output_width,
                    stride_x,
                    coefficients_x.ptr<float>());
                check_launch(cudaGetLastError(), "SIFT horizontal Lanczos3 kernel");
            }

            const dim3 vertical_grid(
                (output_width + kBlock - 1) / kBlock,
                (output_height + kBlock - 1) / kBlock);
            lanczos_vertical_kernel<<<vertical_grid, block, 0, stream>>>(
                intermediate.ptr<float>(),
                input_height,
                output.ptr<float>(),
                output_height,
                output_width,
                stride_y,
                coefficients_y.ptr<float>());
            check_launch(cudaGetLastError(), "SIFT vertical Lanczos3 kernel");
            return output;
        }
    } // namespace

    lfs::core::Tensor grayscale_from_chw(const lfs::core::Tensor& image, cudaStream_t stream) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        using lfs::core::TensorShape;

        const ChwDimensions dimensions = validate_cuda_chw_image(image);

        // The pipelined loader may produce this tensor on its private decode
        // stream. Bridge that work before directly consuming its device pointer
        // in a custom kernel, and record the cross-stream read for safe reuse.
        image.sync_to_stream(stream);

        Tensor gray = Tensor::empty(
            TensorShape(
                {static_cast<std::size_t>(dimensions.height),
                 static_cast<std::size_t>(dimensions.width)}),
            Device::CUDA,
            DataType::Float32);
        gray.set_stream(stream);
        const dim3 block(kBlock, kBlock);
        const dim3 grid(
            (dimensions.width + kBlock - 1) / kBlock,
            (dimensions.height + kBlock - 1) / kBlock);
        if (image.dtype() == DataType::UInt8) {
            grayscale_chw_kernel<<<grid, block, 0, stream>>>(
                image.ptr<std::uint8_t>(),
                gray.ptr<float>(),
                dimensions.width,
                dimensions.height,
                dimensions.channels);
            check_launch(cudaGetLastError(), "SIFT grayscale uint8 kernel");
        } else {
            grayscale_chw_kernel<<<grid, block, 0, stream>>>(
                image.ptr<float>(),
                gray.ptr<float>(),
                dimensions.width,
                dimensions.height,
                dimensions.channels);
            check_launch(cudaGetLastError(), "SIFT grayscale float kernel");
        }
        return gray;
    }

    lfs::core::Tensor grayscale_from_hwc(const lfs::core::Tensor& image, cudaStream_t stream) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        using lfs::core::TensorShape;

        if (!image.is_valid() || image.device() != Device::CUDA || image.ndim() != 3 ||
            image.dtype() != DataType::UInt8 || !image.is_contiguous() || image.shape()[2] != 3) {
            throw std::invalid_argument("SIFT HWC grayscale requires a contiguous CUDA uint8 [H,W,3] tensor");
        }
        const int height = static_cast<int>(image.shape()[0]);
        const int width = static_cast<int>(image.shape()[1]);
        if (height <= 0 || width <= 0)
            throw std::invalid_argument("SIFT HWC image dimensions must be positive");

        image.sync_to_stream(stream);
        Tensor gray = Tensor::empty(
            TensorShape({static_cast<std::size_t>(height), static_cast<std::size_t>(width)}),
            Device::CUDA,
            DataType::Float32);
        gray.set_stream(stream);
        const dim3 block(kBlock, kBlock);
        const dim3 grid((width + kBlock - 1) / kBlock, (height + kBlock - 1) / kBlock);
        grayscale_hwc_u8_kernel<<<grid, block, 0, stream>>>(
            image.ptr<std::uint8_t>(), gray.ptr<float>(), width, height);
        check_launch(cudaGetLastError(), "SIFT grayscale HWC uint8 kernel");
        return gray;
    }

    lfs::core::Tensor lanczos3_resize_hwc_grayscale(
        const lfs::core::Tensor& image,
        const int output_height,
        const int output_width,
        cudaStream_t stream) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        using lfs::core::TensorShape;

        if (!image.is_valid() || image.device() != Device::CUDA || image.ndim() != 3 ||
            image.dtype() != DataType::UInt8 || !image.is_contiguous() || image.shape()[2] != 3) {
            throw std::invalid_argument("SIFT HWC grayscale resize requires a contiguous CUDA uint8 [H,W,3] tensor");
        }
        const int height = static_cast<int>(image.shape()[0]);
        const int width = static_cast<int>(image.shape()[1]);
        if (output_width == width && output_height == height)
            return grayscale_from_hwc(image, stream);
        if (output_width <= 0 || output_height <= 0 || output_width > width || output_height > height) {
            throw std::invalid_argument("SIFT Lanczos3 resize only supports positive downscale dimensions");
        }

        image.sync_to_stream(stream);
        Tensor gray_u8 = Tensor::empty(
            TensorShape({static_cast<std::size_t>(height), static_cast<std::size_t>(width)}),
            Device::CUDA,
            DataType::UInt8);
        gray_u8.set_stream(stream);
        const dim3 block(kBlock, kBlock);
        const dim3 grid((width + kBlock - 1) / kBlock, (height + kBlock - 1) / kBlock);
        grayscale_hwc_u8_to_u8_kernel<<<grid, block, 0, stream>>>(
            image.ptr<std::uint8_t>(), gray_u8.ptr<std::uint8_t>(), width, height);
        check_launch(cudaGetLastError(), "SIFT grayscale HWC uint8->uint8 kernel");
        const MatrixDimensions grayscale_dimensions =
            validate_cuda_uint8_matrix(gray_u8, "SIFT uint8 HWC resize input");
        return lanczos3_resize_grayscale_impl(
            gray_u8, grayscale_dimensions, true, output_height, output_width, stream);
    }

    lfs::core::Tensor lanczos3_resize_grayscale(
        const lfs::core::Tensor& grayscale,
        const int output_height,
        const int output_width,
        cudaStream_t stream) {
        const MatrixDimensions input_dimensions =
            validate_cuda_float_matrix(grayscale, "SIFT resize input");
        return lanczos3_resize_grayscale_impl(
            grayscale,
            input_dimensions,
            false,
            output_height,
            output_width,
            stream);
    }

    lfs::core::Tensor lanczos3_resize_chw_grayscale(
        const lfs::core::Tensor& image,
        const int output_height,
        const int output_width,
        cudaStream_t stream) {
        const ChwDimensions dimensions = validate_cuda_chw_image(image);
        if (image.dtype() != lfs::core::DataType::UInt8) {
            throw std::invalid_argument(
                "Combined SIFT grayscale resize requires a uint8 decode tensor");
        }
        if (output_width == dimensions.width && output_height == dimensions.height) {
            return grayscale_from_chw(image, stream);
        }
        if (output_width <= 0 || output_height <= 0 ||
            output_width > dimensions.width || output_height > dimensions.height) {
            throw std::invalid_argument(
                "SIFT Lanczos3 resize only supports positive downscale dimensions");
        }

        lfs::core::Tensor grayscale = grayscale_uint8_from_chw(image, stream);
        const MatrixDimensions grayscale_dimensions =
            validate_cuda_uint8_matrix(grayscale, "SIFT uint8 resize input");
        return lanczos3_resize_grayscale_impl(
            grayscale,
            grayscale_dimensions,
            true,
            output_height,
            output_width,
            stream);
    }

    void clear_atlas(lfs::core::Tensor& atlas, cudaStream_t stream) {
        (void)validate_cuda_float_matrix(atlas, "SIFT atlas");
        atlas.set_stream(stream);
        if (const cudaError_t error = cudaMemsetAsync(atlas.data_ptr(), 0, atlas.bytes(), stream);
            error != cudaSuccess) {
            throw std::runtime_error(std::format("Clear SIFT atlas: {}", cudaGetErrorString(error)));
        }
    }

    void pack_grayscale_tile(
        const lfs::core::Tensor& grayscale,
        lfs::core::Tensor& atlas,
        const int tile_x,
        const int tile_y,
        const int tile_width,
        const int tile_height,
        const int guard,
        cudaStream_t stream) {
        const MatrixDimensions source_dimensions =
            validate_cuda_float_matrix(grayscale, "SIFT grayscale tile");
        const MatrixDimensions atlas_dimensions =
            validate_cuda_float_matrix(atlas, "SIFT atlas");
        const int source_height = source_dimensions.height;
        const int source_width = source_dimensions.width;
        const int atlas_height = atlas_dimensions.height;
        const int atlas_width = atlas_dimensions.width;
        if (source_width <= 0 || source_height <= 0 || guard < 0 ||
            static_cast<std::int64_t>(tile_width) < source_width + 2LL * guard ||
            static_cast<std::int64_t>(tile_height) < source_height + 2LL * guard ||
            tile_x < 0 || tile_y < 0 ||
            static_cast<std::int64_t>(tile_x) + tile_width > atlas_width ||
            static_cast<std::int64_t>(tile_y) + tile_height > atlas_height) {
            throw std::invalid_argument("Invalid guarded SIFT atlas tile bounds");
        }

        grayscale.sync_to_stream(stream);
        atlas.sync_to_stream(stream);

        const dim3 block(kBlock, kBlock);
        const dim3 grid((tile_width + kBlock - 1) / kBlock, (tile_height + kBlock - 1) / kBlock);
        pack_tile_kernel<<<grid, block, 0, stream>>>(
            grayscale.ptr<float>(), source_width, source_height,
            atlas.ptr<float>(), atlas_width,
            tile_x, tile_y, tile_width, tile_height, guard);
        check_launch(cudaGetLastError(), "SIFT atlas pack kernel");
    }

} // namespace lfs::sfm::cuda
