/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Gsplat uses the tensor recorder and the shared stable pair sorter. The forward sorts the visible splats by depth and
// their (tile, splat) pairs by tile, so the pairs need 16-bit keys only.

#include "lfs/training/ops/gsplat_vulkan.hpp"
#include "core/memory_pressure.hpp"
#include "core/tensor/backend/vulkan/vk_recorder.hpp"
#include "core/tensor_readback.hpp"
#include "lfs/training/ops/pair_sort_vulkan.hpp"
#include "vulkan/dispatch.hpp"
#include "vulkan/gsplat_state.hpp"

#include "core/logger.hpp"
#include "core/sh_layout.hpp"
#include "core/sh_value_quant.hpp"
#include "lfs/training/ops/popspa_portable.hpp"
#include "lfs/training/vram_ledger.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>
#include <format>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace lfs::training {
    namespace {
        namespace ops = lfs::gpu_ops;
        namespace mk = vulkan;
        std::vector<mk::StorageRef> storages(std::initializer_list<const core::Tensor*> tensors) {
            std::vector<mk::StorageRef> refs;
            for (auto t : tensors)
                if (t->is_valid() && t->numel())
                    refs.push_back(mk::ref(*t));
            return refs;
        }
        // Stages of gsplat_forward.slang. The projection has the camera model in the bits above, so that every camera
        // compiles only the bounds of its own lens.
        constexpr uint32_t kCameraShift = 4, kDistortedPinhole = 5;
        enum Stage : uint32_t { kSetup = 0,
                                kProject = 1,
                                kCount = 2,
                                kOffsets = 3,
                                kScan = 4,
                                kScanCarry = 5,
                                kControl = 7,
                                kRays = 8,
                                kCompact = 9,
                                kPairCounts = 10,
                                kEmit = 11 };
        std::string_view forward_module(const uint32_t stage) {
            switch (stage & 15u) {
            case kSetup: return "gsplat_setup";
            case kProject: return "gsplat_project";
            case kRays: return "gsplat_rays";
            case kScan:
            case kScanCarry: return "gsplat_scan";
            default: return "gsplat_bin";
            }
        }
        // With `control`, its dispatch words from `word` on replace `groups`.
        template <class P>
        void launch(Stage stage, const P& p, std::initializer_list<const core::Tensor*> tensors, uint32_t groups, const core::Tensor* control = nullptr, size_t word = 0) {
            auto refs = storages(tensors);
            if (control)
                refs.push_back(mk::ref(*control));
            const uint32_t specialization =
                (stage == kSetup || stage == kRays) ? UINT32_MAX : static_cast<uint32_t>(stage);
            mk::dispatch(forward_module(stage), p, refs, refs, groups, specialization,
                         control ? mk::ref(*control) : mk::StorageRef{}, word * 4);
        }
        template <class P>
        void launch_items(Stage stage, const P& p, std::initializer_list<const core::Tensor*> tensors, size_t count) {
            if (count)
                launch(stage, p, tensors, mk::groups(count));
        }
        using core::DataType;
        using core::Device;
        using ops::Tensor;

        constexpr uint32_t kTile = 16;
        constexpr uint32_t kRowColumns = 16, kGeometryRowColumns = 20; // kGsplatRowColumns, kGsplatGeometryRowColumns
        constexpr size_t kCameraFloats = 64;
        // UInt32 words of the control buffer: those of the pairs, then those of the visible splats.
        constexpr size_t kControlWords = 32;

        struct SetupParams {
            uint64_t view, radial, tangential, prism, camera;
            float fx, fy, cx, cy;
            uint32_t width, height, model, radial_count, tangential_count, prism_count;
        };

        struct ProjectParams {
            uint64_t camera, means, scales, quats, opacities, sh0, sh_rest, sh_codes, sh_bounds;
            uint64_t radii, means2d, colors, depth_keys, tile_counts;
            uint32_t count, width, height, tiles_x, tiles_y, degree, layout_rest, sh_format;
            uint64_t mip, tile_rows;
        };

        struct BinParams {
            uint64_t counts, blocks, pair_blocks, radii, means2d, depths, visible, depth_keys, by_depth, tile_keys, pairs, offsets, control;
            uint32_t count, tiles_x, tiles_y, key_bytes, pair_capacity, visible_capacity, max_groups;
            uint64_t tile_rows;
        };
        struct RayParams {
            uint64_t camera, cached, rays;
            uint32_t width, height, fill;
        };
        struct ScanParams {
            uint64_t values, totals;
            uint32_t count;
        };
        struct RasterParams {
            uint64_t camera, camera_rays, means, scales, quats, opacities, colors, mip, means2d, radii, depths, visible, pairs;
            uint64_t offsets, control, background, background_image, image, alpha, last, depth, normal;
            uint32_t width, height, tiles_x, tiles_y, expected_depth;
        };
        static_assert(sizeof(SetupParams) == 80 && offsetof(SetupParams, fx) == 40);
        static_assert(sizeof(ProjectParams) == 160 && offsetof(ProjectParams, count) == 112);
        static_assert(sizeof(BinParams) == 144 && offsetof(BinParams, count) == 104 && offsetof(BinParams, tile_rows) == 136);
        static_assert(sizeof(RayParams) == 40 && offsetof(RayParams, width) == 24);
        static_assert(sizeof(ScanParams) == 24 && offsetof(ScanParams, count) == 16);
        static_assert(sizeof(RasterParams) == 200 && offsetof(RasterParams, width) == 176);
        struct BackParams {
            uint64_t camera, camera_rays, means, scales, quats, opacities, colors, mip, means2d, radii, depths, visible, pairs;
            uint64_t offsets, background, background_image, alpha, last, rendered_depth, v_image, v_alpha, v_depth, v_normal;
            uint64_t rows, densification, error_map, edge_map, edge_scores, pop_scores;
            uint32_t count, width, height, tiles_x, tiles_y, expected_depth, columns;
        };
        static_assert(sizeof(BackParams) == 264 && offsetof(BackParams, count) == 232);
        struct AccumulateParams {
            uint64_t camera, means, scales, quats, opacities, mip, visible, rows, radii, means2d;
            uint64_t means_grad, scaling_grad, rotation_grad, opacity_grad, sh0_grad, sh_rest_grad, colour_grad, grad_norms, shares;
            uint32_t count, shown, columns, degree, layout_rest, width, height;
            float flatten_weight;
        };
        static_assert(sizeof(AccumulateParams) == 184 && offsetof(AccumulateParams, count) == 152);
        // Variants of gsplat_backward.slang: a stage, and a flag for a depth or normal gradient.
        constexpr uint32_t kRasterStage = 0, kAccumulateStage = 1, kPopStage = 2, kFlattenStage = 3, kGeometryVariant = 16;
        template <class P>
        void launch_backward(uint32_t variant, const P& p, std::initializer_list<const Tensor*> tensors, size_t groups) {
            const auto refs = storages(tensors);
            const auto& caps = core::internal::acquire_vulkan_context()->caps();
            const uint32_t stage = variant & 15u;
            const std::string_view module = (stage == kAccumulateStage || stage == kFlattenStage)
                                                ? "gsplat_accumulate"
                                            : caps.shader_atomic_float ? "gsplat_backward_atomic"
                                                                       : "gsplat_backward";
            mk::dispatch(module, p, refs, refs,
                         uint32_t(std::min<size_t>(groups, caps.max_workgroup_count[0])), variant);
        }

        using Frame = vulkan::GsplatFrame;
        using vulkan::VulkanGsplatState;

        VulkanGsplatState& state_of(ops::GsplatSaved& saved) {
            if (!saved.backend)
                throw std::logic_error("gsplat raster op called without a created state");
            return static_cast<VulkanGsplatState&>(*saved.backend);
        }

        // A contiguous Float32 GPU operand with `numel` elements.
        Tensor float_input(const Tensor& tensor, const size_t numel, const std::string_view name) {
            if (!tensor.is_valid() || tensor.device() != Device::GPU || tensor.dtype() != DataType::Float32 ||
                tensor.numel() != numel)
                throw std::invalid_argument(std::format(
                    "gsplat {} must be a Float32 GPU tensor of {} elements, got {} {} {} of {} elements", name, numel,
                    tensor.is_valid() ? core::device_name(tensor.device()) : "invalid",
                    tensor.is_valid() ? core::dtype_name(tensor.dtype()) : "", tensor.is_valid() ? tensor.shape().str() : "",
                    tensor.is_valid() ? tensor.numel() : 0));
            return tensor.is_contiguous() ? tensor : tensor.contiguous();
        }

        // Gradient accumulators are updated in place, so they must already be contiguous.
        Tensor& gradient_output(Tensor& tensor, const size_t numel, const std::string_view name) {
            if (!tensor.is_valid() || tensor.device() != Device::GPU || tensor.dtype() != DataType::Float32 ||
                !tensor.is_contiguous() || tensor.numel() < numel)
                throw std::invalid_argument(std::format(
                    "gsplat {} gradient must be a contiguous Float32 GPU tensor of at least {} elements, got {} of {}",
                    name, numel, tensor.is_valid() ? tensor.shape().str() : "invalid",
                    tensor.is_valid() ? tensor.numel() : 0));
            return tensor;
        }

        // The first `count` coefficients of a distortion tensor on the device.
        Tensor distortion(const Tensor& source, const size_t count, Tensor& cache) {
            if (source.dtype() != DataType::Float32)
                throw std::invalid_argument(std::format("gsplat distortion coefficients must be Float32, got {}",
                                                        core::dtype_name(source.dtype())));
            const auto flat = source.contiguous().reshape({static_cast<int>(source.numel())}).slice(0, 0, count);
            if (flat.device() == Device::GPU)
                return flat.contiguous();
            cache = flat.contiguous().to(Device::GPU);
            return cache;
        }

        Tensor reuse(Tensor& cache, const core::TensorShape& shape, const DataType dtype) {
            if (!cache.is_valid() || cache.shape() != shape || cache.dtype() != dtype)
                cache = Tensor::empty(shape, Device::GPU, dtype);
            return cache;
        }

        // Drops a buffer that is too small before it allocates the next one.
        Tensor reuse_capacity(Tensor& cache, size_t count, DataType dtype) {
            if (!cache.is_valid() || cache.numel() < count || cache.dtype() != dtype) {
                cache = {};
                cache = Tensor::empty({count}, Device::GPU, dtype);
            }
            return cache;
        }

        // Replaces Int64 values by their inclusive sums.
        void running_sums(const Tensor& values) {
            const size_t count = values.numel();
            auto totals = Tensor::empty({(count + 255) / 256}, Device::GPU, DataType::Int64);
            const ScanParams p{mk::address(values), mk::address(totals), uint32_t(count)};
            launch_items(kScan, p, {&values, &totals}, count);
            if (totals.numel() > 1) {
                running_sums(totals);
                launch_items(kScanCarry, p, {&values, &totals}, count);
            }
        }

        struct RayBudget {
            size_t bytes, entries;
        };
        RayBudget ray_budget() {
            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(core::internal::acquire_vulkan_context()->physical_device(), &memory);
            size_t device_bytes = 0;
            for (uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap)
                if (memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                    device_bytes = std::max<size_t>(device_bytes, memory.memoryHeaps[heap].size);
            if (device_bytes >= size_t{15} << 30)
                return {size_t{384} << 20, 8};
            if (device_bytes >= size_t{9} << 30)
                return {size_t{256} << 20, 6};
            return {size_t{128} << 20, 4};
        }

        // The octahedral camera rays of a calibration, computed when it is new. Every pose of the camera shares them.
        // Invalid when they exceed the budget or the memory: the rasters then compute the rays they need.
        Tensor cached_camera_rays(VulkanGsplatState& state, const vulkan::GsplatRayKey& key, const Tensor& camera) {
            auto& cache = state.ray_cache;
            if (const auto hit = std::ranges::find(cache, key, &vulkan::GsplatRayEntry::key); hit != cache.end()) {
                std::rotate(hit, hit + 1, cache.end());
                return cache.back().rays;
            }
            const size_t pixels = size_t(key.width) * key.height, bytes = pixels * 2 * sizeof(float);
            const auto budget = ray_budget();
            if (bytes > budget.bytes)
                return {};
            const auto held = [&] {
                size_t sum = 0;
                for (const auto& entry : cache)
                    sum += entry.rays.bytes();
                return sum;
            };
            while (!cache.empty() && (held() + bytes > budget.bytes || cache.size() >= budget.entries))
                cache.erase(cache.begin());
            Tensor rays;
            try {
                rays = Tensor::empty({size_t(key.height), size_t(key.width), size_t(2)}, Device::GPU, DataType::Float32);
            } catch (const core::MemoryAllocationError& error) {
                LOG_WARN("No memory for {} bytes of camera rays; every pass computes its own: {}", bytes, error.what());
                cache.clear();
                return {};
            }
            launch_items(kRays, RayParams{mk::address(camera), mk::address(rays), 0, key.width, key.height, 1}, {&camera, &rays}, pixels);
            cache.push_back({key, rays});
            return rays;
        }

        uint32_t expected_depth(const ops::GsplatRenderMode mode) {
            return mode == ops::GsplatRenderMode::ED || mode == ops::GsplatRenderMode::RGB_ED ? 1u : 0u;
        }

        // What the backward raster reads of a frame.
        BackParams back_params(const Frame& f) {
            return {
                .camera = mk::address(f.camera),
                .camera_rays = mk::address(f.camera_rays_oct),
                .means = mk::address(f.means),
                .scales = mk::address(f.scales),
                .quats = mk::address(f.quats),
                .opacities = mk::address(f.opacities),
                .colors = mk::address(f.colors),
                .mip = mk::address(f.mip),
                .means2d = mk::address(f.means2d),
                .radii = mk::address(f.radii),
                .depths = mk::address(f.depths),
                .visible = mk::address(f.visible),
                .pairs = mk::address(f.gaussian_ids),
                .offsets = mk::address(f.tile_offsets),
                .background = mk::address(f.bg_color),
                .background_image = mk::address(f.bg_image),
                .alpha = mk::address(f.alpha),
                .last = mk::address(f.last_ids),
                .count = f.count,
                .width = f.width,
                .height = f.height,
                .tiles_x = (f.width + kTile - 1) / kTile,
                .tiles_y = (f.height + kTile - 1) / kTile,
                .expected_depth = expected_depth(f.mode),
                .columns = kRowColumns,
            };
        }

        ops::State create() { return std::make_unique<VulkanGsplatState>(); }

        void release(ops::GsplatSaved& saved) noexcept {
            if (!saved.backend)
                return;
            auto& state = static_cast<VulkanGsplatState&>(*saved.backend);
            state.live = false;
            state.frame = {};
            if (state.intersection_readback.pending())
                state.intersection_readback = {};
        }

        ops::RasterResult forward(ops::GsplatSaved& saved, const ops::SplatInputs& splats, const Tensor& view,
                                  const Tensor& radial, const Tensor& tangential, const Tensor& bg_color,
                                  const Tensor& bg_image, const ops::GsplatParams& params,
                                  const ops::RenderOutputs& output) {
            auto& state = state_of(saved);
            release(saved);
            const auto model = params.camera_model;
            if (model == core::CameraModelType::ORTHO)
                throw std::invalid_argument("gsplat has no orthographic camera model");
            LFS_ASSERT_MSG(!params.surface_depth, "Vulkan gsplat has no surface depth");
            const uint32_t bases = params.sh.active_bases;
            const uint32_t layout_bases = params.sh.layout_bases;
            const auto degree = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(bases)))) - 1u;
            if ((degree + 1) * (degree + 1) != bases || bases > 16 || layout_bases < bases || layout_bases > 16)
                throw std::invalid_argument(std::format(
                    "gsplat needs square SH basis counts with active <= layout <= 16, got active {} layout {}", bases,
                    layout_bases));

            Frame f;
            f.mode = params.render_mode;
            const auto count = splats.means.is_valid() && splats.means.ndim() > 0 ? splats.means.shape()[0] : 0;
            LFS_ASSERT_MSG(count <= INT_MAX, "Gsplat primitive count exceeds signed indexing");
            f.count = static_cast<uint32_t>(count);
            f.means = float_input(splats.means, count * 3, "means");
            f.scales = float_input(splats.raw_scales, count * 3, "scales");
            f.quats = float_input(splats.raw_rotations, count * 4, "rotations");
            f.opacities = float_input(splats.raw_opacities, count, "opacities");
            const Tensor sh0 = float_input(splats.sh0, count * 3, "sh0");
            f.degree = degree;
            f.layout_rest = layout_bases - 1;

            Tensor sh_rest, sh_codes, sh_bounds;
            if (degree > 0 && splats.shN.is_valid() && splats.shN.numel() > 0) {
                if (params.sh.storage == ops::ShStorage::Q16 && splats.sh_value_bounds.is_valid()) {
                    const auto cells = core::sh_value_quant::sh_value_u16_count(count, f.layout_rest);
                    if (splats.shN.numel() < cells || dtype_size(splats.shN.dtype()) != 2)
                        throw std::invalid_argument(std::format(
                            "gsplat Q16 SH-rest needs {} 16-bit cells, got {} {}", cells, splats.shN.numel(),
                            core::dtype_name(splats.shN.dtype())));
                    sh_codes = splats.shN.contiguous();
                    sh_bounds = float_input(splats.sh_value_bounds, 2 * core::sh_value_quant::n_bounds_for_prims(count),
                                            "SH value bounds");
                } else {
                    const auto floats = core::sh_swizzled_float_count(count, f.layout_rest);
                    if ((splats.shN.dtype() != DataType::Float32 && splats.shN.dtype() != DataType::Float16) || splats.shN.numel() < floats)
                        throw std::invalid_argument(std::format(
                            "gsplat SH-rest must be Float32 or Q16 codes with bounds and hold {} floats, got {} of {}",
                            floats, core::dtype_name(splats.shN.dtype()), splats.shN.numel()));
                    sh_rest = splats.shN.contiguous();
                }
            }

            const auto full_w = static_cast<uint32_t>(params.full_image.w);
            const auto full_h = static_cast<uint32_t>(params.full_image.h);
            f.width = params.tile_w > 0 ? static_cast<uint32_t>(params.tile_w) : full_w;
            f.height = params.tile_h > 0 ? static_cast<uint32_t>(params.tile_h) : full_h;
            if (f.width == 0 || f.height == 0)
                throw std::invalid_argument(std::format("gsplat needs a nonempty image, got {}x{}", f.width, f.height));
            const uint32_t tiles_x = (f.width + kTile - 1) / kTile;
            const uint32_t tiles_y = (f.height + kTile - 1) / kTile;
            const uint32_t tiles = tiles_x * tiles_y;

            // Equirectangular K carries the full image size and the tile offset.
            const bool equirect = model == core::CameraModelType::EQUIRECTANGULAR;
            const auto [fx, fy, cx, cy] = params.intrinsics;
            SetupParams setup{
                .fx = equirect ? static_cast<float>(full_w) : fx,
                .fy = equirect ? static_cast<float>(full_h) : fy,
                .cx = equirect ? static_cast<float>(params.tile_x) : cx - static_cast<float>(params.tile_x),
                .cy = equirect ? static_cast<float>(params.tile_y) : cy - static_cast<float>(params.tile_y),
                .width = f.width,
                .height = f.height,
                .model = static_cast<uint32_t>(model),
            };
            const Tensor view_matrix = float_input(view, 16, "view");
            f.view = view_matrix.reshape({4, 4});
            Tensor radial_d, tangential_d, prism_d;
            vulkan::GsplatRayKey ray_key{.model = setup.model, .width = f.width, .height = f.height, .intrinsics = std::bit_cast<std::array<uint32_t, 4>>(std::array{setup.fx, setup.fy, setup.cx, setup.cy})};
            // Reading coefficients back from the GPU would stall every frame, so those cameras are not cached.
            bool cache_rays = true;
            const auto coefficients = [&](const Tensor& source, const size_t n, Tensor& cache, const size_t kind) {
                constexpr std::array<size_t, 3> first{0, 6, 8};
                ray_key.coefficient_counts[kind] = uint32_t(n);
                if (source.device() == Device::CPU && source.dtype() == DataType::Float32)
                    std::memcpy(&ray_key.coefficients[first[kind]], source.contiguous().ptr<float>(), n * sizeof(float));
                else
                    cache_rays = false;
                return distortion(source, n, cache);
            };
            const auto has = [](const Tensor& t, const size_t n) { return t.is_valid() && t.numel() >= n; };
            switch (model) {
            case core::CameraModelType::PINHOLE:
                if (has(radial, 1))
                    radial_d = coefficients(radial, std::min<size_t>(radial.numel(), 6), state.radial, 0);
                if (has(tangential, 2))
                    tangential_d = coefficients(tangential, 2, state.tangential, 1);
                break;
            case core::CameraModelType::FISHEYE:
                if (has(radial, 4))
                    radial_d = coefficients(radial, 4, state.radial, 0);
                break;
            case core::CameraModelType::THIN_PRISM_FISHEYE:
                if (radial.is_valid() && radial.numel() == 4)
                    radial_d = coefficients(radial, 4, state.radial, 0);
                if (tangential.is_valid() && tangential.numel() == 4)
                    prism_d = coefficients(tangential, 4, state.prism, 2);
                break;
            default: break;
            }
            setup.radial_count = static_cast<uint32_t>(radial_d.is_valid() ? radial_d.numel() : 0);
            setup.tangential_count = static_cast<uint32_t>(tangential_d.is_valid() ? tangential_d.numel() : 0);
            setup.prism_count = static_cast<uint32_t>(prism_d.is_valid() ? prism_d.numel() : 0);
            f.camera = reuse(state.camera, {kCameraFloats}, DataType::Float32);
            setup.view = mk::address(view_matrix);
            setup.radial = mk::address(radial_d);
            setup.tangential = mk::address(tangential_d);
            setup.prism = mk::address(prism_d);
            setup.camera = mk::address(f.camera);
            launch(kSetup, setup, {&view_matrix, &radial_d, &tangential_d, &prism_d, &f.camera}, 1);
            // A pinhole camera without distortion needs one normalization per ray, which costs less than a read.
            if (cache_rays && (model != core::CameraModelType::PINHOLE || setup.radial_count + setup.tangential_count != 0))
                f.camera_rays_oct = cached_camera_rays(state, ray_key, f.camera);

            if (params.antialiased)
                f.mip = Tensor::zeros({count, 2}, Device::GPU);
            f.radii = reuse(state.radii, {count, 2}, DataType::Int32);
            f.means2d = reuse(state.means2d, {count, 2}, DataType::Float32);
            f.colors = reuse(state.colors, {count, 3}, DataType::Float32);
            Tensor depth_keys = reuse(state.depth_keys, {count}, DataType::Int32);
            const Tensor tile_counts = reuse(state.tile_counts, {count}, DataType::UInt32);
            f.depths = depth_keys;
            // Which tiles a splat touches, until the pairs are listed. The buffer is idle: the backward keeps its gradients there.
            const Tensor tile_rows = count > 0 ? reuse_capacity(state.rows, count * 3, DataType::Float32) : Tensor{};
            if (count > 0) {
                const ProjectParams project{
                    mk::address(f.camera), mk::address(f.means), mk::address(f.scales), mk::address(f.quats),
                    mk::address(f.opacities), mk::address(sh0), mk::address(sh_codes.is_valid() ? sh_codes : sh_rest), mk::address(sh_codes),
                    mk::address(sh_bounds), mk::address(f.radii), mk::address(f.means2d), mk::address(f.colors),
                    mk::address(depth_keys), mk::address(tile_counts), f.count, f.width, f.height, tiles_x, tiles_y,
                    degree, f.layout_rest, params.sh.storage == ops::ShStorage::Q16 ? 3u : params.sh.storage == ops::ShStorage::IeeeFloat16 ? 2u
                                                                                                                                            : 1u,
                    mk::address(f.mip), mk::address(tile_rows)};
                const bool distorted = model == core::CameraModelType::PINHOLE && setup.radial_count + setup.tangential_count != 0;
                const auto camera_kind = distorted ? kDistortedPinhole : static_cast<uint32_t>(model);
                launch_items(static_cast<Stage>(kProject | camera_kind << kCameraShift), project,
                             {&f.mip, &f.camera, &f.means, &f.scales, &f.quats, &f.opacities, &sh0, &sh_rest, &sh_codes,
                              &sh_bounds, &f.radii, &f.means2d, &f.colors, &depth_keys, &tile_counts, &tile_rows},
                             count);
            }

            const uint64_t tiles_wide = uint64_t(tiles_x) * tiles_y;
            LFS_ASSERT_MSG(tiles_wide < INT_MAX && uint64_t(f.width) * f.height <= INT_MAX, "Gsplat image exceeds signed indexing");
            const auto plane = [&](const size_t channels) {
                return core::TensorShape({channels, static_cast<size_t>(f.height), static_cast<size_t>(f.width)});
            };
            const bool rgb = params.render_mode == ops::GsplatRenderMode::RGB || params.render_mode == ops::GsplatRenderMode::RGB_D || params.render_mode == ops::GsplatRenderMode::RGB_ED || params.render_mode == ops::GsplatRenderMode::RGB_D_N;
            const Tensor image = rgb ? reuse(state.image, plane(3), DataType::Float32) : Tensor{};
            const bool geometry = params.render_mode == ops::GsplatRenderMode::RGB_D_N;
            const Tensor normal = geometry ? reuse(state.normal, plane(3), DataType::Float32) : Tensor{};
            const bool rays_out = geometry || params.camera_rays;
            saved.camera_rays = rays_out ? reuse(state.camera_rays, {size_t(f.height), size_t(f.width), size_t(3)}, DataType::Float32) : Tensor{};
            if (rays_out) {
                const RayParams rays{mk::address(f.camera), mk::address(f.camera_rays_oct), mk::address(saved.camera_rays), f.width, f.height, 0};
                launch_items(kRays, rays, {&f.camera, &f.camera_rays_oct, &saved.camera_rays}, size_t(f.width) * f.height);
            }
            const Tensor depth = params.render_mode != ops::GsplatRenderMode::RGB ? reuse(state.depth, plane(1), DataType::Float32) : Tensor{};
            f.alpha = reuse(state.alpha, plane(1), DataType::Float32);
            f.last_ids = reuse(state.last_ids, plane(1), DataType::Int32);
            if (bg_image.is_valid() && !bg_image.is_empty())
                f.bg_image = float_input(bg_image, 3 * size_t{f.width} * f.height, "background image");
            else if (bg_color.is_valid() && bg_color.numel() > 0)
                f.bg_color = float_input(bg_color, 3, "background colour");
            f.tile_offsets = reuse(state.tile_offsets, {size_t(tiles) + 1}, DataType::Int32);
            const auto max_groups = core::internal::acquire_vulkan_context()->caps().max_workgroup_count[0];
            const size_t blocks = (count + 255) / 256;
            Tensor& control = state.control;
            if (!control.is_valid())
                control = Tensor::empty({2 * kControlWords}, Device::GPU, DataType::UInt32);
            const Tensor pair_control = control.slice(0, 0, kControlWords), visible_control = control.slice(0, kControlWords, 2 * kControlWords);
            BinParams bin{
                .counts = mk::address(tile_counts),
                .radii = mk::address(f.radii),
                .means2d = mk::address(f.means2d),
                .depths = mk::address(depth_keys),
                .offsets = mk::address(f.tile_offsets),
                .control = mk::address(control),
                .count = f.count,
                .tiles_x = tiles_x,
                .tiles_y = tiles_y,
                .key_bytes = tiles <= 65536 ? 2u : 4u,
                .max_groups = max_groups,
                .tile_rows = mk::address(tile_rows),
            };
            Tensor block_counts, pair_counts;
            if (count) {
                block_counts = reuse(state.block_counts, {2 * blocks}, DataType::Int64);
                pair_counts = reuse(state.pair_counts, {blocks}, DataType::Int64);
                bin.blocks = mk::address(block_counts);
                bin.pair_blocks = mk::address(pair_counts);
                launch(kCount, bin, {&tile_counts, &block_counts}, mk::groups(count));
                running_sums(block_counts);
            }
            // Pairs the buffers can hold, and UInt32 words of a key buffer. A visible splat takes one word for its depth.
            size_t pair_capacity = std::max<size_t>(256, state.ids_a.is_valid() ? state.ids_a.numel() : std::min(size_t{1} << 20, count * 8));
            size_t key_words = std::max<size_t>(256, state.keys_a.is_valid() ? state.keys_a.numel() : std::min(size_t{1} << 20, count));
            const auto grow = [&](const size_t pairs, const size_t visible, const bool headroom) {
                // One eighth headroom avoids repeated growth without reserving another full pair buffer at late training sizes.
                const auto rounded = [&](const size_t n) { return std::min(size_t(INT_MAX), (n + (headroom ? n / 8 : 0) + 255) & ~size_t{255}); };
                if (pairs > pair_capacity)
                    pair_capacity = rounded(pairs);
                if (visible > key_words)
                    key_words = rounded(visible);
            };
            if (count && !state.indirect) {
                const int64_t visible = block_counts.slice(0, blocks - 1, blocks).item<int64_t>();
                const int64_t pairs = block_counts.slice(0, 2 * blocks - 1, 2 * blocks).item<int64_t>() - visible;
                if (pairs >= 0 && pairs <= INT_MAX)
                    grow(size_t(pairs), size_t(visible), false);
            }
            const auto record_forward = [&] {
                key_words = std::max(key_words, (pair_capacity * bin.key_bytes + 3) / 4);
                const size_t visible_capacity = std::min({key_words, pair_capacity, std::max<size_t>(count, 256)});
                auto keys_a = reuse_capacity(state.keys_a, key_words, DataType::UInt32);
                auto keys_b = reuse_capacity(state.keys_b, key_words, DataType::UInt32);
                auto ids_a = reuse_capacity(state.ids_a, pair_capacity, DataType::UInt32);
                auto ids_b = reuse_capacity(state.ids_b, pair_capacity, DataType::UInt32);
                auto visible = reuse_capacity(state.visible, visible_capacity, DataType::UInt32);
                bin.pair_capacity = uint32_t(pair_capacity);
                bin.visible_capacity = uint32_t(visible_capacity);
                bin.visible = mk::address(visible);
                bin.depth_keys = mk::address(keys_a);
                bin.by_depth = mk::address(ids_a);
                // The pairs go where the depth order is not.
                bin.tile_keys = mk::address(keys_b);
                bin.pairs = mk::address(ids_b);
                launch(kControl, bin, {&block_counts, &control}, 1);
                state.intersection_readback.enqueue_range(control, sizeof(uint32_t), 3 * sizeof(uint32_t));
                f.tile_offsets.zero_();
                f.visible = visible;
                f.gaussian_ids = ids_b;
                if (count) {
                    launch(kCompact, bin, {&tile_counts, &block_counts, &depth_keys, &visible, &keys_a, &ids_a}, 1, &visible_control, 4);
                    const bool depth_in_a = vulkan_pair_sort({&keys_a, &keys_b, &ids_a, &ids_b}, uint32_t(visible_capacity), 0, 32,
                                                             PairSortKeys::Bits32, nullptr, &visible_control);
                    LFS_ASSERT_MSG(depth_in_a, "Four passes end in the buffers they started from");
                    launch(kPairCounts, bin, {&tile_counts, &visible, &ids_a, &control, &pair_counts}, mk::groups(count));
                    running_sums(pair_counts);
                    launch(kEmit, bin, {&tile_counts, &visible, &ids_a, &control, &pair_counts, &f.radii, &f.means2d, &tile_rows, &keys_b, &ids_b}, 1, &pair_control, 4);
                    const auto tile_bits = uint32_t(std::bit_width(tiles - 1));
                    const bool in_b = tile_bits == 0 || vulkan_pair_sort({&keys_b, &keys_a, &ids_b, &ids_a}, uint32_t(pair_capacity), 0, tile_bits,
                                                                         bin.key_bytes == 2 ? PairSortKeys::Bits16 : PairSortKeys::Bits32, nullptr, &pair_control);
                    f.gaussian_ids = in_b ? ids_b : ids_a;
                    const auto& keys = in_b ? keys_b : keys_a;
                    bin.tile_keys = mk::address(keys);
                    launch(kOffsets, bin, {&keys, &control, &f.tile_offsets}, 1, &pair_control, 12);
                }
                const RasterParams raster{
                    .camera = mk::address(f.camera),
                    .camera_rays = mk::address(f.camera_rays_oct),
                    .means = mk::address(f.means),
                    .scales = mk::address(f.scales),
                    .quats = mk::address(f.quats),
                    .opacities = mk::address(f.opacities),
                    .colors = mk::address(f.colors),
                    .mip = mk::address(f.mip),
                    .means2d = mk::address(f.means2d),
                    .radii = mk::address(f.radii),
                    .depths = mk::address(f.depths),
                    .visible = mk::address(f.visible),
                    .pairs = mk::address(f.gaussian_ids),
                    .offsets = mk::address(f.tile_offsets),
                    .control = mk::address(control),
                    .background = mk::address(f.bg_color),
                    .background_image = mk::address(f.bg_image),
                    .image = mk::address(image),
                    .alpha = mk::address(f.alpha),
                    .last = mk::address(f.last_ids),
                    .depth = mk::address(depth),
                    .normal = mk::address(normal),
                    .width = f.width,
                    .height = f.height,
                    .tiles_x = tiles_x,
                    .tiles_y = tiles_y,
                    .expected_depth = expected_depth(params.render_mode),
                };
                const auto refs = storages({&f.camera, &f.camera_rays_oct, &f.means, &f.scales, &f.quats, &f.opacities, &f.colors, &f.mip, &f.means2d,
                                            &f.radii, &f.depths, &f.visible, &f.gaussian_ids, &f.tile_offsets, &control, &f.bg_color, &f.bg_image,
                                            &image, &f.alpha, &f.last_ids, &depth, &normal});
                mk::dispatch("gsplat_raster", raster, refs, refs, 1, depth.is_valid() || normal.is_valid() ? 1 : 0, mk::ref(pair_control), 20 * sizeof(uint32_t));
            };
            for (;;) {
                record_forward();
                // Submit the dependent work before checking capacity. Overflow
                // dispatches are empty, so retry cannot expose partial output.
                core::internal::acquire_vulkan_context()->recorders().flush_current();
                std::array<uint32_t, 3> status{};
                state.intersection_readback.wait(std::as_writable_bytes(std::span(status)));
                if (status[0] == 0) {
                    f.intersections = status[1];
                    f.visible_count = status[2];
                    break;
                }
                if (status[0] == 2)
                    return {ops::RasterResult::Code::InstanceOverflow, false, "Gsplat tile intersections exceed signed indexing"};
                grow(status[1], status[2], true);
            }
            output.image = image;
            output.alpha = f.alpha;
            output.depth = depth;
            output.normal = normal;
            state.frame = std::move(f);
            state.live = true;
            return {ops::RasterResult::Code::Success, true, {}};
        }

        void pop_scores(const ops::GsplatSaved& saved, const Tensor& bg_color, const Tensor& bg_image,
                        Tensor& scores) {
            LFS_ASSERT_MSG(saved.backend != nullptr, "gsplat POP scores require a created state");
            const auto& state = static_cast<const VulkanGsplatState&>(*saved.backend);
            LFS_ASSERT_MSG(state.live, "gsplat POP scores require a live forward frame");
            const auto& f = state.frame;
            LFS_ASSERT_MSG(f.mode == ops::GsplatRenderMode::RGB,
                           std::format("gsplat POP scores require RGB mode, got {}", static_cast<int>(f.mode)));
            if (f.intersections == 0)
                return;
            const Tensor image = bg_image.is_valid()
                                     ? float_input(bg_image, 3 * size_t(f.width) * f.height, "POP background image")
                                     : Tensor();
            const Tensor color = !image.is_valid() && bg_color.is_valid()
                                     ? float_input(bg_color, 3, "POP background color")
                                     : Tensor();
            Tensor scratch = Tensor::zeros({f.count}, Device::GPU);
            BackParams p = back_params(f);
            p.background = mk::address(color);
            p.background_image = mk::address(image);
            p.pop_scores = mk::address(scratch);
            launch_backward(kPopStage, p,
                            {&f.camera, &f.camera_rays_oct, &f.means, &f.scales, &f.quats, &f.opacities, &f.colors, &f.mip, &f.means2d, &f.radii,
                             &f.visible, &f.gaussian_ids, &f.tile_offsets, &color, &image, &f.alpha, &f.last_ids, &scratch},
                            size_t(p.tiles_x) * p.tiles_y);
            accumulate_pop_view_scores(scores, scratch);
        }

        void backward(ops::GsplatSaved& saved, const Tensor& grad_image, const Tensor& grad_alpha,
                      const ops::GsplatGradients& gradients, Tensor& densification, const Tensor& error_map,
                      const Tensor& edge_map, Tensor& edge_scores, Tensor& max_screen_share) {
            auto& state = state_of(saved);
            if (!state.live)
                throw std::logic_error("gsplat backward called without a live forward frame");
            // The frame ends with this backward, as on CUDA.
            struct EndFrame {
                ops::GsplatSaved& saved;
                ~EndFrame() { release(saved); }
            } const end_frame{saved};
            LFS_ASSERT_MSG(!gradients.value_only_geometry_grad, "Vulkan gsplat has no value-only geometry gradients");
            const Frame& f = state.frame;
            const size_t count = f.count;
            const size_t pixels = size_t{f.width} * f.height;
            const auto plane = [&](const size_t channels) {
                return core::TensorShape({channels, static_cast<size_t>(f.height), static_cast<size_t>(f.width)});
            };
            const Tensor v_normal = gradients.normal.is_valid() ? float_input(gradients.normal, pixels * 3, "normal gradient") : Tensor{};
            Tensor v_image, v_depth;
            if (grad_image.is_valid() && grad_image.numel()) {
                if (grad_image.numel() == 3 * pixels)
                    v_image = float_input(grad_image, 3 * pixels, "image gradient");
                else if (grad_image.numel() == 4 * pixels) {
                    auto channels = float_input(grad_image, 4 * pixels, "image gradient").reshape({4, int(f.height), int(f.width)});
                    v_image = channels.slice(0, 0, 3);
                    v_depth = channels.slice(0, 3, 4);
                } else {
                    LFS_ASSERT_MSG(f.mode == ops::GsplatRenderMode::D || f.mode == ops::GsplatRenderMode::ED, "Gsplat image gradient has the wrong channel count");
                    v_depth = float_input(grad_image, pixels, "depth gradient");
                }
            }
            if (!v_image.is_valid())
                v_image = Tensor::zeros(plane(3), Device::GPU, DataType::Float32);
            if (gradients.depth.is_valid())
                v_depth = float_input(gradients.depth, pixels, "depth gradient");
            const Tensor v_alpha = grad_alpha.is_valid() && grad_alpha.numel() > 0
                                       ? float_input(grad_alpha, pixels, "alpha gradient")
                                       : Tensor::zeros(plane(1), Device::GPU, DataType::Float32);

            const bool update_densification =
                densification.is_valid() && densification.ndim() == 2 && densification.shape()[1] >= count;
            if (update_densification)
                gradient_output(densification, 2 * count, "densification");
            Tensor errors;
            if (update_densification && error_map.is_valid() && error_map.numel() > 0) {
                const bool plane_shape = (error_map.ndim() == 2 || (error_map.ndim() == 3 && error_map.shape()[0] == 1)) &&
                                         error_map.shape()[error_map.ndim() - 2] == f.height &&
                                         error_map.shape()[error_map.ndim() - 1] == f.width;
                if (!plane_shape)
                    throw std::invalid_argument(std::format("gsplat pixel error map must be [{}, {}] or [1, {}, {}], got {}",
                                                            f.height, f.width, f.height, f.width, error_map.shape().str()));
                errors = float_input(error_map.device() == Device::GPU ? error_map : error_map.to(Device::GPU), pixels,
                                     "pixel error map");
            }
            const bool edge_scoring =
                edge_map.is_valid() && edge_scores.is_valid() && edge_map.device() == Device::GPU &&
                edge_scores.device() == Device::GPU && edge_map.dtype() == DataType::Float32 &&
                edge_scores.dtype() == DataType::Float32 && edge_map.ndim() == 2 && edge_scores.ndim() == 1 &&
                edge_map.shape()[0] == f.height && edge_map.shape()[1] == f.width && edge_scores.numel() == count &&
                edge_scores.is_contiguous();
            const Tensor edges = edge_scoring ? edge_map.contiguous() : Tensor();
            const bool geometry = v_depth.is_valid() || v_normal.is_valid();
            const uint32_t columns = geometry ? kGeometryRowColumns : kRowColumns;
            const bool visible = f.intersections > 0 && f.visible_count > 0;
            Tensor rows;
            if (visible) {
                const size_t cells = size_t(f.visible_count) * columns;
                // The visible splats vary from view to view. Some headroom avoids a new buffer for most of them.
                if (!state.rows.is_valid() || state.rows.numel() < cells)
                    reuse_capacity(state.rows, std::min(cells + cells / 8, count * columns), DataType::Float32);
                rows = state.rows.slice(0, 0, cells);
                rows.zero_();
                BackParams raster = back_params(f);
                raster.columns = columns;
                raster.rendered_depth = mk::address(state.depth);
                raster.v_image = mk::address(v_image);
                raster.v_alpha = mk::address(v_alpha);
                raster.v_depth = mk::address(v_depth);
                raster.v_normal = mk::address(v_normal);
                raster.rows = mk::address(rows);
                raster.densification = update_densification && errors.is_valid() ? mk::address(densification) : 0;
                raster.error_map = mk::address(errors);
                raster.edge_map = mk::address(edges);
                raster.edge_scores = edge_scoring ? mk::address(edge_scores) : 0;
                launch_backward(kRasterStage | (geometry ? kGeometryVariant : 0), raster,
                                {&f.camera, &f.camera_rays_oct, &f.means, &f.scales, &f.quats, &f.opacities, &f.colors, &f.mip, &f.means2d, &f.radii,
                                 &f.depths, &f.visible, &f.gaussian_ids, &f.tile_offsets, &f.bg_color, &f.bg_image, &f.alpha, &f.last_ids, &state.depth,
                                 &v_image, &v_alpha, &v_depth, &v_normal, &rows, &densification, &errors, &edges, &edge_scores},
                                size_t(raster.tiles_x) * raster.tiles_y);
            }

            auto slot = [&](const ops::AdamSlot which) -> Tensor& { return gradients.get(gradients.owner, which); };
            Tensor& means_grad = gradient_output(slot(ops::AdamSlot::Means), count * 3, "means");
            Tensor& rotation_grad = gradient_output(slot(ops::AdamSlot::Rotation), count * 4, "rotation");
            Tensor& scaling_grad = gradient_output(slot(ops::AdamSlot::Scaling), count * 3, "scaling");
            Tensor& opacity_grad = gradient_output(slot(ops::AdamSlot::Opacity), count, "opacity");
            Tensor& sh0_grad = gradient_output(slot(ops::AdamSlot::Sh0), count * 3, "sh0");
            // SH-rest gradient storage is resolved only once a rest band is active, and not at all when the step rebuilds the
            // gradient from that of the colours or no step follows.
            Tensor sh_rest_grad;
            if (f.degree > 0 && !gradients.sh_color_gradient && !gradients.discard_sh_rest) {
                Tensor& rest = slot(ops::AdamSlot::ShN);
                if (rest.is_valid() && rest.numel() > 0)
                    sh_rest_grad = gradient_output(rest, core::sh_swizzled_float_count(count, f.layout_rest), "SH-rest");
            }
            const bool shares = max_screen_share.is_valid() && max_screen_share.numel() == count && count > 0;
            if (shares)
                gradient_output(max_screen_share, count, "max screen share");
            Tensor colour_grad;
            if (gradients.sh_color_gradient && count > 0) {
                colour_grad = reuse(state.colour_gradient, {count, 3}, DataType::Float32);
                state.colour_gradient.zero_();
                *gradients.sh_color_gradient = {.color_gradient = colour_grad, .means = f.means, .view = f.view};
            }
            if (count == 0)
                return;
            const AccumulateParams accumulate{
                .camera = mk::address(f.camera),
                .means = mk::address(f.means),
                .scales = mk::address(f.scales),
                .quats = mk::address(f.quats),
                .opacities = mk::address(f.opacities),
                .mip = mk::address(f.mip),
                .visible = mk::address(f.visible),
                .rows = mk::address(rows),
                .radii = mk::address(f.radii),
                .means2d = mk::address(f.means2d),
                .means_grad = mk::address(means_grad),
                .scaling_grad = mk::address(scaling_grad),
                .rotation_grad = mk::address(rotation_grad),
                .opacity_grad = mk::address(opacity_grad),
                .sh0_grad = mk::address(sh0_grad),
                .sh_rest_grad = mk::address(sh_rest_grad),
                .colour_grad = mk::address(colour_grad),
                .grad_norms = update_densification && !errors.is_valid() ? mk::address(densification) : 0,
                .shares = shares ? mk::address(max_screen_share) : 0,
                .count = f.count,
                .shown = f.visible_count,
                .columns = columns,
                .degree = f.degree,
                .layout_rest = f.layout_rest,
                .width = f.width,
                .height = f.height,
                .flatten_weight = gradients.flatten_weight,
            };
            if (visible)
                launch_backward(kAccumulateStage, accumulate,
                                {&f.camera, &f.means, &f.scales, &f.quats, &f.opacities, &f.mip, &f.visible, &rows, &f.radii, &f.means2d, &means_grad,
                                 &scaling_grad, &rotation_grad, &opacity_grad, &sh0_grad, &sh_rest_grad, &colour_grad, &densification, &max_screen_share},
                                (size_t(f.visible_count) + 127) / 128);
            // The flatten regularizer acts on every splat, seen or not.
            if (gradients.flatten_weight != 0.f)
                launch_backward(kFlattenStage, accumulate, {&f.camera, &f.scales, &scaling_grad}, (count + 127) / 128);
        }

        // Buffers nothing reads between the forward and the next one. The smallest that fits is lent first.
        std::vector<Tensor> idle_buffers(const VulkanGsplatState& state) {
            std::vector<Tensor> idle;
            if (!state.live)
                return idle;
            const auto& used = state.frame.gaussian_ids;
            const bool a_used = used.is_valid() && state.ids_a.is_valid() && mk::address(used) == mk::address(state.ids_a);
            for (const auto* t : {&state.keys_a, &state.keys_b, a_used ? &state.ids_b : &state.ids_a, &state.tile_counts})
                if (t->is_valid() && t->numel() != 0)
                    idle.push_back(*t);
            std::ranges::sort(idle, {}, [](const Tensor& t) { return t.bytes(); });
            return idle;
        }
        ops::StepScratchAllocator begin_loss_phase(ops::GsplatSaved& saved) {
            return [buffers = idle_buffers(state_of(saved))](const size_t bytes) mutable {
                for (auto& buffer : buffers)
                    if (buffer.is_valid() && buffer.bytes() >= bytes)
                        return ops::StepScratch{.storage = std::exchange(buffer, Tensor{})};
                return ops::StepScratch{.storage = Tensor::empty({bytes}, Device::GPU, DataType::UInt8)};
            };
        }
        size_t loss_phase_available_bytes(const ops::GsplatSaved& saved) {
            if (!saved.backend)
                return 0;
            const auto idle = idle_buffers(static_cast<const VulkanGsplatState&>(*saved.backend));
            return idle.empty() ? 0 : idle.back().bytes();
        }

        void record_vram(const ops::GsplatSaved& saved, const Tensor& image, const Tensor& alpha,
                         const Tensor& gt_tile, const Tensor& bg_tile, const Tensor& error_map) {
            if (!saved.backend)
                return;
            const auto& state = static_cast<const VulkanGsplatState&>(*saved.backend);
            constexpr std::string_view scope = "rasterizer.gsplat";
            record_vram_tensor(scope, "forward.gaussian_ids", state.frame.gaussian_ids);
            record_vram_tensor(scope, "forward.tile_offsets", state.frame.tile_offsets);
            record_vram_tensor(scope, "forward.radii", state.frame.radii);
            record_vram_tensor(scope, "forward.means2d", state.frame.means2d);
            record_vram_tensor(scope, "forward.colors", state.frame.colors);
            record_vram_tensor(scope, "forward.last_ids", state.last_ids);
            record_vram_tensor(scope, "output.image", image);
            record_vram_tensor(scope, "output.alpha", alpha);
            record_vram_tensor(scope, "output.depth", state.depth);
            record_vram_tensor(scope, "cache.radii", state.radii);
            record_vram_tensor(scope, "cache.means2d", state.means2d);
            record_vram_tensor(scope, "cache.colors", state.colors);
            record_vram_tensor(scope, "cache.depth_keys", state.depth_keys);
            record_vram_tensor(scope, "cache.tile_counts", state.tile_counts);
            record_vram_tensor(scope, "cache.tile_offsets", state.tile_offsets);
            record_vram_tensor(scope, "cache.block_counts", state.block_counts);
            record_vram_tensor(scope, "cache.pair_counts", state.pair_counts);
            record_vram_tensor(scope, "cache.visible", state.visible);
            record_vram_tensor(scope, "cache.keys_a", state.keys_a);
            record_vram_tensor(scope, "cache.keys_b", state.keys_b);
            record_vram_tensor(scope, "cache.ids_a", state.ids_a);
            record_vram_tensor(scope, "cache.ids_b", state.ids_b);
            record_vram_tensor(scope, "cache.gradient_rows", state.rows);
            record_vram_tensor(scope, "cache.colour_gradient", state.colour_gradient);
            size_t rays = 0;
            for (const auto& entry : state.ray_cache)
                rays += entry.rays.bytes();
            record_vram_current(scope, "cache.camera_rays", rays, true);
            record_vram_tensor(scope, "cache.control", state.control);
            record_vram_tensor(scope, "camera.block", state.camera);
            record_vram_tensor(scope, "camera.radial", state.radial);
            record_vram_tensor(scope, "camera.tangential", state.tangential);
            record_vram_tensor(scope, "camera.thin_prism", state.prism);
            record_vram_tensor("train.inputs", "gt_tile", gt_tile);
            record_vram_tensor("train.inputs", "background_tile", bg_tile);
            record_vram_tensor("train.losses", "densification_error_map.live", error_map);
        }

        bool release_caches(ops::GsplatSaved& saved) noexcept {
            if (!saved.backend)
                return true;
            auto& state = static_cast<VulkanGsplatState&>(*saved.backend);
            state.camera = {};
            state.radial = {};
            state.tangential = {};
            state.prism = {};
            state.image = {};
            state.alpha = {};
            state.last_ids = {};
            state.depth = {};
            state.normal = {};
            state.camera_rays = {};
            saved.camera_rays = {};
            state.radii = {};
            state.means2d = {};
            state.colors = {};
            state.depth_keys = {};
            state.tile_counts = {};
            state.tile_offsets = {};
            state.block_counts = {};
            state.pair_counts = {};
            state.visible = {};
            state.keys_a = {};
            state.keys_b = {};
            state.ids_a = {};
            state.ids_b = {};
            state.rows = {};
            state.colour_gradient = {};
            state.ray_cache.clear();
            state.control = {};
            return true;
        }
    } // namespace

    namespace vulkan {
        gpu_ops::State gsplat_create() { return create(); }
        gpu_ops::RasterResult gsplat_forward(gpu_ops::GsplatSaved& saved, const gpu_ops::SplatInputs& splats,
                                             gpu_ops::In view, gpu_ops::In radial, gpu_ops::In tangential, gpu_ops::In bg, gpu_ops::In bg_image,
                                             const gpu_ops::GsplatParams& params, const gpu_ops::RenderOutputs& output) {
            try {
                return forward(saved, splats, view, radial, tangential, bg, bg_image, params, output);
            } catch (const core::MemoryAllocationError& error) {
                auto& state = state_of(saved);
                state.message = error.what();
                release(saved);
                return {gpu_ops::RasterResult::Code::ResourceExhausted, false, state.message};
            } catch (const std::bad_alloc& error) {
                auto& state = state_of(saved);
                state.message = error.what();
                release(saved);
                return {gpu_ops::RasterResult::Code::ResourceExhausted, false, state.message};
            }
        }
        void gsplat_release(gpu_ops::GsplatSaved& saved) noexcept { release(saved); }
    } // namespace vulkan
    const gpu_ops::GsplatRasterOps& vulkan_gsplat_ops() {
        static const gpu_ops::GsplatRasterOps ops{
            .create = create,
            .forward = vulkan::gsplat_forward,
            .backward = backward,
            .release = release,
            .record_vram = record_vram,
            .release_caches = release_caches,
            .pop_scores = pop_scores,
            .sh_color_gradient = true,
            .begin_loss_phase = begin_loss_phase,
            .loss_phase_available_bytes = loss_phase_available_bytes};
        return ops;
    }
} // namespace lfs::training
