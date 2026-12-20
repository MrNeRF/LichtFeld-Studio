/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "video_preprocess.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace lfs::slam::cuda {
    namespace {
        __device__ float clamp_coordinate(const float v, const float limit) {
            return fminf(fmaxf(v, 0.0f), limit);
        }

        __device__ float bilinear(const float a, const float b, const float c,
                                  const float d, const float fx, const float fy) {
            return (a + (b - a) * fx) + ((c + (d - c) * fx) -
                                         (a + (b - a) * fx)) *
                                            fy;
        }

        __device__ float read_y(const std::uint8_t* plane, const std::size_t pitch,
                                const int x, const int y, const bool p010) {
            if (p010)
                return static_cast<float>(reinterpret_cast<const std::uint16_t*>(
                                              plane + static_cast<std::size_t>(y) * pitch)[x] >>
                                          6);
            return static_cast<float>(plane[static_cast<std::size_t>(y) * pitch + x]);
        }

        __device__ float read_uv(const std::uint8_t* plane, const std::size_t pitch,
                                 const int x, const int y, const int component,
                                 const bool p010) {
            if (p010) {
                const auto* row = reinterpret_cast<const std::uint16_t*>(
                    plane + static_cast<std::size_t>(y) * pitch);
                return static_cast<float>(row[2 * x + component] >> 6);
            }
            return static_cast<float>(plane[static_cast<std::size_t>(y) * pitch + 2 * x + component]);
        }

        __device__ float sample_y(const std::uint8_t* plane, const std::size_t pitch,
                                  const int width, const int height, const float x,
                                  const float y, const bool p010) {
            const float sx = clamp_coordinate(x, static_cast<float>(width - 1));
            const float sy = clamp_coordinate(y, static_cast<float>(height - 1));
            const int x0 = min(width - 1, max(0, static_cast<int>(floorf(sx))));
            const int y0 = min(height - 1, max(0, static_cast<int>(floorf(sy))));
            const int x1 = min(width - 1, x0 + 1);
            const int y1 = min(height - 1, y0 + 1);
            return bilinear(read_y(plane, pitch, x0, y0, p010),
                            read_y(plane, pitch, x1, y0, p010),
                            read_y(plane, pitch, x0, y1, p010),
                            read_y(plane, pitch, x1, y1, p010),
                            sx - x0, sy - y0);
        }

        __device__ float sample_uv(const std::uint8_t* plane, const std::size_t pitch,
                                   const int width, const int height, const float x,
                                   const float y, const int component, const bool p010) {
            const float sx = clamp_coordinate(x, static_cast<float>(width - 1));
            const float sy = clamp_coordinate(y, static_cast<float>(height - 1));
            const int x0 = min(width - 1, max(0, static_cast<int>(floorf(sx))));
            const int y0 = min(height - 1, max(0, static_cast<int>(floorf(sy))));
            const int x1 = min(width - 1, x0 + 1);
            const int y1 = min(height - 1, y0 + 1);
            return bilinear(read_uv(plane, pitch, x0, y0, component, p010),
                            read_uv(plane, pitch, x1, y0, component, p010),
                            read_uv(plane, pitch, x0, y1, component, p010),
                            read_uv(plane, pitch, x1, y1, component, p010),
                            sx - x0, sy - y0);
        }

        __device__ void convert_yuv(const float y_code, const float u_code,
                                    const float v_code, const bool p010,
                                    const bool full_range, const bool bt709,
                                    std::uint8_t* out) {
            // Keep the arithmetic in normalized code units.  Use the native
            // 10-bit nominal endpoints (64/940 and 512) rather than first
            // rounding P010 to 8-bit; this preserves the source precision.
            const float max_code = p010 ? 1023.0f : 255.0f;
            const float chroma_mid = p010 ? 512.0f : 128.0f;
            const float y_offset = p010 ? 64.0f : 16.0f;
            const float y_span = p010 ? 876.0f : 219.0f;
            const float chroma_span = p010 ? 896.0f : 224.0f;
            const float y = full_range ? y_code / max_code
                                       : (y_code - y_offset) / y_span;
            const float u = full_range ? (u_code - chroma_mid) / max_code
                                       : (u_code - chroma_mid) / chroma_span;
            const float v = full_range ? (v_code - chroma_mid) / max_code
                                       : (v_code - chroma_mid) / chroma_span;
            const float r = y + (bt709 ? 1.5748f : 1.4020f) * v;
            const float g = y - (bt709 ? 0.1873f : 0.3441f) * u -
                            (bt709 ? 0.4681f : 0.7141f) * v;
            const float b = y + (bt709 ? 1.8556f : 1.7720f) * u;
            out[0] = static_cast<std::uint8_t>(fminf(255.0f, fmaxf(0.0f, r * 255.0f + 0.5f)));
            out[1] = static_cast<std::uint8_t>(fminf(255.0f, fmaxf(0.0f, g * 255.0f + 0.5f)));
            out[2] = static_cast<std::uint8_t>(fminf(255.0f, fmaxf(0.0f, b * 255.0f + 0.5f)));
        }

        __global__ void yuv_to_rgb_kernel(const std::uint8_t* y_plane,
                                          const std::uint8_t* uv_plane,
                                          const std::size_t y_pitch,
                                          const std::size_t uv_pitch,
                                          const int src_width, const int src_height,
                                          const int dst_width, const int dst_height,
                                          const bool p010, const bool full_range,
                                          const bool bt709,
                                          const float chroma_ox, const float chroma_oy,
                                          std::uint8_t* output) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= dst_width || y >= dst_height)
                return;
            const float src_x = (x + 0.5f) * src_width / dst_width - 0.5f;
            const float src_y = (y + 0.5f) * src_height / dst_height - 0.5f;
            float chroma_x = 0.0f;
            float chroma_y = 0.0f;
            chroma_sample_coordinates(src_x, src_y, chroma_ox, chroma_oy, chroma_x, chroma_y);
            const int chroma_width = (src_width + 1) / 2;
            const int chroma_height = (src_height + 1) / 2;
            const float yc = sample_y(y_plane, y_pitch, src_width, src_height,
                                      src_x, src_y, p010);
            const float uc = sample_uv(uv_plane, uv_pitch, chroma_width, chroma_height,
                                       chroma_x, chroma_y, 0, p010);
            const float vc = sample_uv(uv_plane, uv_pitch, chroma_width, chroma_height,
                                       chroma_x, chroma_y, 1, p010);
            convert_yuv(yc, uc, vc, p010, full_range, bt709,
                        output + (static_cast<std::size_t>(y) * dst_width + x) * 3);
        }

        __global__ void resize_rgb_kernel(const std::uint8_t* input,
                                          const int src_width, const int src_height,
                                          const int dst_width, const int dst_height,
                                          std::uint8_t* output) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= dst_width || y >= dst_height)
                return;
            // Match slam::cameraThumbnail/renderPreview: source sampling is
            // integer floor from the canonical 1920-wide RGB image.  This is
            // intentionally separate from the bilinear YUV resize above.
            const int sx = min(src_width - 1, x * src_width / dst_width);
            const int sy = min(src_height - 1, y * src_height / dst_height);
            std::uint8_t* dst = output + (static_cast<std::size_t>(y) * dst_width + x) * 3;
            const std::uint8_t* src = input + (static_cast<std::size_t>(sy) * src_width + sx) * 3;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }

        __global__ void extract_luma_kernel(const std::uint8_t* y_plane,
                                            const std::size_t y_pitch,
                                            const int src_width, const int src_height,
                                            const int dst_width, const int dst_height,
                                            const bool p010, const bool full_range,
                                            std::uint8_t* output) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= dst_width || y >= dst_height)
                return;
            const float src_x = (x + 0.5f) * src_width / dst_width - 0.5f;
            const float src_y = (y + 0.5f) * src_height / dst_height - 0.5f;
            const float yc = sample_y(y_plane, y_pitch, src_width, src_height, src_x, src_y, p010);
            const float max_code = p010 ? 1023.0f : 255.0f;
            const float y_offset = p010 ? 64.0f : 16.0f;
            const float y_span = p010 ? 876.0f : 219.0f;
            const float yn = full_range ? (yc / max_code) : ((yc - y_offset) / y_span);
            output[static_cast<std::size_t>(y) * dst_width + x] =
                static_cast<std::uint8_t>(fminf(255.0f, fmaxf(0.0f, yn * 255.0f + 0.5f)));
        }

        __global__ void optical_sharpness_kernel(const std::uint8_t* rgb,
                                                 const int width, const int height,
                                                 const int step,
                                                 const int nx, const int ny,
                                                 unsigned long long* out_sum_sq) {
            __shared__ unsigned long long sdata[256];
            const std::size_t row_stride = static_cast<std::size_t>(width) * 3;
            const std::ptrdiff_t y_step_bytes = static_cast<std::ptrdiff_t>(row_stride) * step;
            const std::ptrdiff_t x_step_bytes = static_cast<std::ptrdiff_t>(step) * 3;
            const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
            const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

            unsigned long long local_sum = 0;
            for (std::size_t idx = tid; idx < total; idx += stride) {
                const int iy = static_cast<int>(idx / static_cast<std::size_t>(nx));
                const int ix = static_cast<int>(idx % static_cast<std::size_t>(nx));
                const int y = step + iy * step;
                const int x = step + ix * step;
                const std::uint8_t* p = rgb + static_cast<std::size_t>(y) * row_stride +
                                        static_cast<std::size_t>(x) * 3 + 1;
                const int lap = 4 * static_cast<int>(p[0]) -
                                static_cast<int>(p[-y_step_bytes]) -
                                static_cast<int>(p[y_step_bytes]) -
                                static_cast<int>(p[-x_step_bytes]) -
                                static_cast<int>(p[x_step_bytes]);
                local_sum += static_cast<unsigned long long>(lap * lap);
            }

            sdata[threadIdx.x] = local_sum;
            __syncthreads();
            for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (threadIdx.x < s)
                    sdata[threadIdx.x] += sdata[threadIdx.x + s];
                __syncthreads();
            }
            if (threadIdx.x == 0 && sdata[0] != 0)
                atomicAdd(out_sum_sq, sdata[0]);
        }

        void validate_rgb(const lfs::core::Tensor& tensor, const char* label) {
            if (!tensor.is_valid() || tensor.device() != lfs::core::Device::CUDA ||
                tensor.dtype() != lfs::core::DataType::UInt8 || tensor.ndim() != 3 ||
                !tensor.is_contiguous() || tensor.shape()[2] != 3 || tensor.data_ptr() == nullptr)
                throw std::invalid_argument(std::string(label) + " must be contiguous CUDA HWC uint8");
        }

        void check_launch(const cudaError_t error, const char* label) {
            if (error != cudaSuccess)
                throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(error));
        }
    } // namespace

    void yuv_to_rgb_resize(const VideoSurface& surface, lfs::core::Tensor& output,
                           const int matrix, const cudaStream_t stream) {
        validate_rgb(output, "video output");
        if (!surface.y || !surface.uv || surface.y_pitch == 0 || surface.uv_pitch == 0 || surface.width <= 0 ||
            surface.height <= 0 || (matrix != 1 && matrix != 2) ||
            surface.y_pitch < static_cast<std::size_t>(surface.width) * (surface.p010 ? 2 : 1) ||
            surface.uv_pitch < static_cast<std::size_t>((surface.width + 1) / 2) *
                                   (surface.p010 ? 4 : 2))
            throw std::invalid_argument("video CUDA surface has invalid dimensions or format");
        float chroma_ox = 0.0f;
        float chroma_oy = 0.0f;
        if (!chroma_location_luma_offsets(surface.chroma_location, chroma_ox, chroma_oy))
            throw std::invalid_argument(
                "video CUDA surface has unsupported chroma location; "
                "Unspecified must be resolved by the caller");
        const int dst_width = static_cast<int>(output.shape()[1]);
        const int dst_height = static_cast<int>(output.shape()[0]);
        const dim3 block(16, 16);
        const dim3 grid((dst_width + block.x - 1) / block.x,
                        (dst_height + block.y - 1) / block.y);
        yuv_to_rgb_kernel<<<grid, block, 0, stream>>>(
            static_cast<const std::uint8_t*>(surface.y),
            static_cast<const std::uint8_t*>(surface.uv), surface.y_pitch, surface.uv_pitch,
            surface.width, surface.height, dst_width, dst_height, surface.p010,
            surface.full_range,
            matrix == 2, chroma_ox, chroma_oy, output.ptr<std::uint8_t>());
        check_launch(cudaGetLastError(), "video CUDA YUV conversion");
    }

    void resize_rgb_u8(const lfs::core::Tensor& input, lfs::core::Tensor& output,
                       const cudaStream_t stream) {
        validate_rgb(input, "video resize input");
        validate_rgb(output, "video resize output");
        const int src_width = static_cast<int>(input.shape()[1]);
        const int src_height = static_cast<int>(input.shape()[0]);
        const int dst_width = static_cast<int>(output.shape()[1]);
        const int dst_height = static_cast<int>(output.shape()[0]);
        const dim3 block(16, 16);
        const dim3 grid((dst_width + block.x - 1) / block.x,
                        (dst_height + block.y - 1) / block.y);
        resize_rgb_kernel<<<grid, block, 0, stream>>>(
            input.ptr<std::uint8_t>(), src_width, src_height, dst_width, dst_height,
            output.ptr<std::uint8_t>());
        check_launch(cudaGetLastError(), "video CUDA RGB resize");
    }

    void extract_luma_u8_resize(const VideoSurface& surface, lfs::core::Tensor& output,
                                const cudaStream_t stream) {
        if (!output.is_valid() || output.device() != lfs::core::Device::CUDA ||
            output.dtype() != lfs::core::DataType::UInt8 || output.ndim() != 2 ||
            !output.is_contiguous() || output.data_ptr() == nullptr)
            throw std::invalid_argument("luma output must be contiguous CUDA HW uint8");
        const std::size_t out_h = output.shape()[0];
        const std::size_t out_w = output.shape()[1];
        if (out_h == 0 || out_w == 0 ||
            out_h > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            out_w > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("luma output has invalid dimensions");
        if (!surface.y || surface.y_pitch == 0 || surface.width <= 0 || surface.height <= 0 ||
            surface.y_pitch < static_cast<std::size_t>(surface.width) * (surface.p010 ? 2 : 1))
            throw std::invalid_argument("video CUDA luma surface has invalid dimensions or format");
        if (surface.p010 &&
            ((reinterpret_cast<std::uintptr_t>(surface.y) & 1u) != 0 || (surface.y_pitch & 1u) != 0))
            throw std::invalid_argument("video CUDA P010 luma surface must be 2-byte aligned");
        const int dst_width = static_cast<int>(out_w);
        const int dst_height = static_cast<int>(out_h);
        const dim3 block(16, 16);
        const dim3 grid((dst_width + block.x - 1) / block.x,
                        (dst_height + block.y - 1) / block.y);
        extract_luma_kernel<<<grid, block, 0, stream>>>(
            static_cast<const std::uint8_t*>(surface.y), surface.y_pitch,
            surface.width, surface.height, dst_width, dst_height,
            surface.p010, surface.full_range, output.ptr<std::uint8_t>());
        check_launch(cudaGetLastError(), "video CUDA luma extraction");
    }

    float optical_sharpness_rgb_u8(const lfs::core::Tensor& input, const cudaStream_t stream) {
        validate_rgb(input, "optical sharpness input");
        const int height = static_cast<int>(input.shape()[0]);
        const int width = static_cast<int>(input.shape()[1]);
        if (width < 3 || height < 3)
            return 0.0f;
        const int step = std::max(width, height) >= 960 ? 2 : 1;
        if (width <= 2 * step || height <= 2 * step)
            return 0.0f;
        const int nx = (width - step - 1) / step;
        const int ny = (height - step - 1) / step;
        const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
        if (total == 0)
            return 0.0f;

        auto accum = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA, lfs::core::DataType::Int64);
        constexpr unsigned int kThreads = 256;
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<std::size_t>((total + kThreads - 1) / kThreads, 256));
        optical_sharpness_kernel<<<blocks, kThreads, 0, stream>>>(
            input.ptr<std::uint8_t>(), width, height, step, nx, ny,
            reinterpret_cast<unsigned long long*>(accum.data_ptr()));
        check_launch(cudaGetLastError(), "video CUDA optical sharpness");

        unsigned long long host_sum_sq = 0;
        check_launch(cudaMemcpyAsync(&host_sum_sq, accum.data_ptr(), sizeof(host_sum_sq),
                                     cudaMemcpyDeviceToHost, stream),
                     "video CUDA optical sharpness copy");
        check_launch(cudaStreamSynchronize(stream), "video CUDA optical sharpness sync");
        return static_cast<float>(std::sqrt(static_cast<double>(host_sum_sq) / static_cast<double>(total)));
    }
} // namespace lfs::slam::cuda
