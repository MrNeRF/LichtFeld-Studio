/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/video/cube_lut.cuh"

#include "core/cuda_error.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lfs::io::video {

    namespace {
        constexpr int kBlockSize = 16;
        constexpr unsigned kChwBlockSize = 256;
        constexpr std::ptrdiff_t kMaxCachedLuts = 8; // per device

        struct DeviceLut {
            int device = -1;
            std::uint64_t hash = 0;
            std::shared_ptr<CubeLutSample> lattice;
        };

        std::shared_ptr<CubeLutSample> uploadLattice(const CubeLut& lut) {
            const std::size_t bytes = lut.lattice().size() * sizeof(CubeLutSample);
            void* memory = nullptr;
            LFS_CUDA_CHECK(cudaMalloc(&memory, bytes));
            // The last reference is dropped after its kernel was enqueued, on whatever stream.
            std::shared_ptr<CubeLutSample> lattice(
                static_cast<CubeLutSample*>(memory), [](CubeLutSample* const pointer) {
                    (void)cudaDeviceSynchronize();
                    (void)cudaFree(pointer);
                });
            LFS_CUDA_CHECK(cudaMemcpy(memory, lut.lattice().data(), bytes, cudaMemcpyHostToDevice));
            // A pageable copy may return before its transfer is done, and non-blocking streams do not
            // wait for the default stream.
            LFS_CUDA_CHECK(cudaStreamSynchronize(nullptr));
            return lattice;
        }

        // Every cached lattice is complete on the device. The returned reference keeps an evicted one
        // alive until its kernel is enqueued.
        std::shared_ptr<CubeLutSample> deviceLattice(const CubeLut& lut) {
            // Intentionally leaked: the CUDA runtime may already be gone at static destruction.
            static auto& mutex = *new std::mutex;
            static auto& cache = *new std::vector<DeviceLut>;
            int device = 0;
            LFS_CUDA_CHECK(cudaGetDevice(&device));
            const auto cached = [&]() -> std::shared_ptr<CubeLutSample> {
                for (const DeviceLut& entry : cache) {
                    if (entry.device == device && entry.hash == lut.contentHash())
                        return entry.lattice;
                }
                return nullptr;
            };
            {
                const std::lock_guard lock(mutex);
                if (auto lattice = cached())
                    return lattice;
            }
            auto lattice = uploadLattice(lut);
            std::shared_ptr<CubeLutSample> evicted; // freed once the lock is released
            const std::lock_guard lock(mutex);
            if (auto other = cached()) // another thread was faster
                return other;
            const auto on_device = [device](const DeviceLut& entry) { return entry.device == device; };
            if (std::count_if(cache.begin(), cache.end(), on_device) >= kMaxCachedLuts) {
                const auto oldest = std::find_if(cache.begin(), cache.end(), on_device);
                evicted = std::move(oldest->lattice);
                cache.erase(oldest);
            }
            cache.push_back({device, lut.contentHash(), lattice});
            return lattice;
        }

        template <bool Luma>
        __global__ void yuvLutKernel(const YuvSurface surface, const CubeLutView lut,
                                     const int width, const int height, std::uint8_t* const output) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= width || y >= height)
                return;
            const RgbF rgb = convertYuvPixel(surface, lut, x, y, width, height);
            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            if constexpr (Luma) {
                output[pixel] = roundToRgb8(0.2126f * lutClamp(rgb.r, 0.0f, 1.0f) +
                                            0.7152f * lutClamp(rgb.g, 0.0f, 1.0f) +
                                            0.0722f * lutClamp(rgb.b, 0.0f, 1.0f));
            } else {
                output[pixel * 3 + 0] = roundToRgb8(rgb.r);
                output[pixel * 3 + 1] = roundToRgb8(rgb.g);
                output[pixel * 3 + 2] = roundToRgb8(rgb.b);
            }
        }

        template <bool Luma>
        void launchYuvLut(const YuvSurface& surface, const CubeLut* const lut, std::uint8_t* const output,
                          const int width, const int height, const cudaStream_t stream) {
            if (!surface.y.data || !surface.u.data || !surface.v.data || !output || width <= 0 || height <= 0)
                throw std::invalid_argument("Video color conversion received an invalid surface");
            const auto lattice = lut ? deviceLattice(*lut) : nullptr;
            const CubeLutView view = lut ? cubeLutView(*lut, lattice.get()) : CubeLutView{};
            const dim3 block(kBlockSize, kBlockSize);
            const dim3 grid((width + kBlockSize - 1) / kBlockSize, (height + kBlockSize - 1) / kBlockSize);
            yuvLutKernel<Luma><<<grid, block, 0, stream>>>(surface, view, width, height, output);
            LFS_CUDA_LAUNCH_CHECK(stream, "io.video.yuv_lut");
        }

        __global__ void chwLutKernel(const float* const input, float* const output, const CubeLutView lut,
                                     const std::size_t pixels) {
            const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (pixel >= pixels)
                return;
            const RgbF rgb = sampleCubeLut(lut, {input[pixel], input[pixels + pixel], input[2 * pixels + pixel]});
            output[pixel] = lutClamp(rgb.r, 0.0f, 1.0f);
            output[pixels + pixel] = lutClamp(rgb.g, 0.0f, 1.0f);
            output[2 * pixels + pixel] = lutClamp(rgb.b, 0.0f, 1.0f);
        }
    } // namespace

    void yuvToRgbLutCuda(const YuvSurface& surface, const CubeLut* const lut, std::uint8_t* const rgb,
                         const int width, const int height, const cudaStream_t stream) {
        launchYuvLut<false>(surface, lut, rgb, width, height, stream);
    }

    void yuvToLumaLutCuda(const YuvSurface& surface, const CubeLut* const lut, std::uint8_t* const luma,
                          const int width, const int height, const cudaStream_t stream) {
        launchYuvLut<true>(surface, lut, luma, width, height, stream);
    }

    void applyCubeLutChwCuda(const float* const input, float* const output, const std::size_t width,
                             const std::size_t height, const CubeLut& lut, const cudaStream_t stream) {
        if (!input || !output || width == 0 || height == 0)
            throw std::invalid_argument("LUT conversion received an invalid image");
        const std::size_t pixels = width * height;
        const auto lattice = deviceLattice(lut);
        const dim3 grid(static_cast<unsigned>((pixels + kChwBlockSize - 1) / kChwBlockSize));
        chwLutKernel<<<grid, dim3(kChwBlockSize), 0, stream>>>(input, output, cubeLutView(lut, lattice.get()), pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "io.video.chw_lut");
    }

} // namespace lfs::io::video
