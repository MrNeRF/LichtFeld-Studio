/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "cube_lut_tensor.hpp"

#include "core/crash_handler.hpp"
#include "core/error.hpp"
#include "core/gpu_kernel_module.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "cube_lut_program.hpp"
#include "io/video/cube_lut.cuh"

#if LFS_HAS_CUDA
#include "core/tensor_cuda_interop.hpp"
#endif

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lfs::io::video {

    namespace {
        using namespace lfs::core;

        void applyOnHost(float* const image, const std::size_t pixels, const CubeLut& lut) {
            const CubeLutView view = cubeLutView(lut);
            tbb::parallel_for(tbb::blocked_range<std::size_t>(0, pixels, 4096), [&](const auto& range) {
                for (std::size_t i = range.begin(); i != range.end(); ++i) {
                    const RgbF rgb = sampleCubeLut(view, {image[i], image[pixels + i], image[2 * pixels + i]});
                    image[i] = lutClamp(rgb.r, 0.0f, 1.0f);
                    image[pixels + i] = lutClamp(rgb.g, 0.0f, 1.0f);
                    image[2 * pixels + i] = lutClamp(rgb.b, 0.0f, 1.0f);
                }
            });
        }

        // The program and the uploaded LUTs of one backend. Dispatches change the program's
        // bindings, so loader threads take turns.
        struct GpuLuts {
            static constexpr std::size_t kMaxLattices = 8;
            struct Lattice {
                std::uint64_t hash = 0;
                Tensor samples;
            };
            std::unique_ptr<GpuKernelModule> program;
            std::vector<Lattice> lattices;

            const Tensor& lattice(const CubeLut& lut) {
                const auto cached = std::ranges::find(lattices, lut.contentHash(), &Lattice::hash);
                if (cached != lattices.end())
                    return cached->samples;
                static_assert(sizeof(CubeLutSample) == 4 * sizeof(float));
                std::vector<float> samples;
                samples.reserve(lut.lattice().size() * 4);
                for (const CubeLutSample& sample : lut.lattice())
                    samples.insert(samples.end(), {sample.r, sample.g, sample.b, 0.0f});
                if (lattices.size() >= kMaxLattices)
                    lattices.erase(lattices.begin());
                return lattices.emplace_back(lut.contentHash(),
                                             Tensor::from_vector(samples, {samples.size()}, Device::GPU))
                    .samples;
            }
        };

        struct Registry {
            std::mutex mutex;
            std::map<GpuBackend, GpuLuts> backends;
        };

        Registry& registry() {
            static Registry instance;
            return instance;
        }

        [[maybe_unused]] const bool shutdown_registered = [] {
            register_gpu_pre_shutdown_hook([]() noexcept {
                auto& luts = registry();
                const std::lock_guard lock(luts.mutex);
                luts.backends.clear();
            });
            return true;
        }();

        void applyOnGpu(const Tensor& image, const std::size_t pixels, const CubeLut& lut, const GpuBackend backend) {
            if (gpu_process_teardown_started())
                throw std::runtime_error("The color LUT cannot run after GPU teardown");
            const TensorExecutionTarget::Scope target(image.execution_target());
            auto& luts = registry();
            const std::lock_guard lock(luts.mutex);
            GpuLuts& gpu = luts.backends[backend];
            if (!gpu.program) {
                auto loaded = GpuKernelModule::load(cube_lut_program_entries(), backend);
                if (!loaded)
                    throw Exception(std::move(loaded).error());
                gpu.program = std::move(*loaded);
            }
            const Tensor& lattice = gpu.lattice(lut);
            const CubeLutView view = cubeLutView(lut);
            struct Parameters {
                std::uint64_t image = 0, lattice = 0;
                std::uint32_t pixels = 0, groups = 0;
                std::int32_t size = 0;
                float domain_min[3] = {};
                float domain_scale[3] = {};
                std::uint32_t padding = 0;
            } parameters;
            static_assert(sizeof(Parameters) == 56);
            parameters.pixels = static_cast<std::uint32_t>(pixels);
            parameters.groups = static_cast<std::uint32_t>(std::min<std::size_t>(16384, (pixels + 255) / 256));
            parameters.size = view.size;
            std::ranges::copy(view.domain_min, parameters.domain_min);
            std::ranges::copy(view.domain_scale, parameters.domain_scale);
            const std::array bindings{
                GpuKernelModule::Binding{0, &image, GpuKernelModule::Access::ReadWrite},
                GpuKernelModule::Binding{8, &lattice}};
            auto result = gpu.program->dispatch(
                {.function = "applyLut",
                 .arguments = {std::as_bytes(std::span(&parameters, 1)), bindings},
                 .groups = {parameters.groups, 1, 1},
                 .group = {256, 1, 1}});
            if (!result)
                throw Exception(std::move(result).error());
        }
    } // namespace

    void applyCubeLut(Tensor& image, const CubeLut& lut) {
        if (!image.is_valid() || image.dtype() != DataType::Float32 || image.ndim() != 3 || image.shape()[0] != 3 ||
            image.numel() == 0 || image.numel() / 3 > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("LUT conversion received an invalid image");
        image = image.contiguous();
        const std::size_t pixels = image.shape()[1] * image.shape()[2];
        const auto backend = gpu_backend_of(image);
        if (!backend) {
            applyOnHost(image.ptr<float>(), pixels, lut);
            return;
        }
#if LFS_HAS_CUDA
        // Shares the uploaded LUT with the video conversions.
        if (*backend == GpuBackend::CUDA) {
            const cudaStream_t stream = getCurrentCUDAStream();
            image.sync_to_stream(stream);
            image.set_stream(stream);
            applyCubeLutChwCuda(image.ptr<float>(), image.ptr<float>(), image.shape()[2], image.shape()[1], lut, stream);
            return;
        }
#endif
        applyOnGpu(image, pixels, lut, *backend);
    }

} // namespace lfs::io::video
