/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/checked_arithmetic.hpp"
#include "core/collision.hpp"
#include "core/logger.hpp"
#include "core/morton.hpp"
#include "core/tensor_backend.hpp"
#include "tensor/backend/metal/metal_context.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <numbers>
#include <vector>

namespace lfs::core {
    namespace {

        using internal::StorageRef;
        using internal::storage_ref;
        namespace metal = internal::metal;

        constexpr size_t kMaxCollisionRecords = 64'000'000;
        constexpr uint32_t kMaxRegions = 1'048'576;
        constexpr uint64_t kBrickKeyMask = (uint64_t(1) << 57) - 1;

        struct CollisionBrickMetal {
            uint64_t morton = 0;
            uint64_t mask = 0;
        };
        static_assert(sizeof(CollisionBrickMetal) == 16);

        struct CollisionGaussianMetal {
            float center[3]{};
            float opacity = 0.0f;
            float inverse[9]{};
            float extent[3]{};
            int32_t min[3]{};
            int32_t max[3]{};
        };
        static_assert(sizeof(CollisionGaussianMetal) == 88);

        struct CollisionBvhNodeMetal {
            float min[3]{};
            float max[3]{};
            uint32_t left = 0;
            uint32_t right = 0;
            uint32_t begin = 0;
            uint32_t count = 0;
        };
        static_assert(sizeof(CollisionBvhNodeMetal) == 40);

        struct CollisionRegionMetal {
            int32_t x = 0;
            int32_t y = 0;
            int32_t z = 0;
        };
        static_assert(sizeof(CollisionRegionMetal) == 12);

        struct CollisionGridMetal {
            float origin[3]{};
            float size = 0.0f;
            int32_t dims[3]{};
            float cutoff_ge = 0.0f;
            float cutoff_hi = 0.0f;
            float cutoff_lo = 0.0f;
        };
        static_assert(sizeof(CollisionGridMetal) == 40);

        struct CollisionPrepareParams {
            uint64_t means;
            uint64_t scales;
            uint64_t rotations;
            uint64_t opacity;
            uint64_t deleted;
            uint64_t output;
            uint64_t metrics;
            uint64_t errors;
            float transform[16];
            uint32_t count;
            uint32_t has_deleted;
        };
        static_assert(sizeof(CollisionPrepareParams) == 136);

        struct CollisionFilterParams {
            uint64_t gs;
            uint64_t metrics;
            uint64_t bounds;
            uint32_t n;
            float area_limit;
            float thickness;
            float volume;
            float thin_guard;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionFilterParams) == 48);

        struct CollisionKeysParams {
            uint64_t gs;
            uint64_t morton;
            uint64_t order;
            float low[3];
            float mul[3];
            uint32_t n;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionKeysParams) == 56);

        struct CollisionGatherParams {
            uint64_t source;
            uint64_t dest;
            uint64_t order;
            uint32_t n;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionGatherParams) == 32);

        struct CollisionLeafBoundsParams {
            uint64_t gs;
            uint64_t nodes;
            uint32_t n;
            uint32_t leaves;
            float cell;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionLeafBoundsParams) == 32);

        struct CollisionParentBoundsParams {
            uint64_t nodes;
            uint32_t first;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionParentBoundsParams) == 16);

        struct CollisionEligibleParams {
            uint64_t gs;
            uint64_t nodes;
            uint64_t keep;
            uint32_t n;
            float cutoff_ge;
            float cutoff_hi;
            float cutoff_lo;
            float cell;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionEligibleParams) == 48);

        struct CollisionGridIndicesParams {
            uint64_t gs;
            uint64_t bounds;
            uint64_t keep;
            CollisionGridMetal grid;
            uint32_t n;
            uint32_t has_keep;
        };
        static_assert(sizeof(CollisionGridIndicesParams) == 72);

        struct CollisionSplitRegionsParams {
            uint64_t input;
            uint64_t gs;
            uint64_t nodes;
            uint64_t output;
            uint64_t solids;
            uint64_t counts;
            CollisionGridMetal grid;
            uint32_t offset;
            uint32_t count;
            int32_t size;
            uint32_t gs_count;
        };
        static_assert(sizeof(CollisionSplitRegionsParams) == 104);

        struct CollisionEvaluateBricksParams {
            uint64_t regions;
            uint64_t gs;
            uint64_t nodes;
            uint64_t output;
            uint64_t counts;
            CollisionGridMetal grid;
            uint32_t offset;
            uint32_t gs_count;
        };
        static_assert(sizeof(CollisionEvaluateBricksParams) == 88);

        struct CollisionBrickKeysParams {
            uint64_t bricks;
            uint64_t keys;
            uint64_t order;
            uint32_t n;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionBrickKeysParams) == 32);

        struct CollisionGatherBricksParams {
            uint64_t source;
            uint64_t dest;
            uint64_t order;
            uint32_t n;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CollisionGatherBricksParams) == 32);

        struct ExportRadixParams {
            uint64_t keys_in;
            uint64_t keys_out;
            uint64_t index_in;
            uint64_t index_out;
            uint64_t counts;
            uint64_t scratch;
            uint32_t n;
            uint32_t blocks;
            uint32_t shift;
            uint32_t padding = 0;
        };
        static_assert(sizeof(ExportRadixParams) == 64);

        struct CutoffMetal {
            float ge;
            float hi;
            float lo;
        };

        CutoffMetal split_cutoff(double cutoff) {
            const float hi = static_cast<float>(cutoff);
            const float lo = static_cast<float>(cutoff - static_cast<double>(hi));
            float ge = hi;
            if (static_cast<double>(ge) < cutoff)
                ge = std::nextafter(ge, std::numeric_limits<float>::infinity());
            return {ge, hi, lo};
        }

        size_t collision_output_bytes(size_t count, size_t additional) {
            if (count > kMaxCollisionRecords || additional > kMaxCollisionRecords - count) {
                throw collisionError(
                    "collision.output_limit",
                    std::format("Collision output record limit exceeded: {} + {} records, limit {}. "
                                "Choose a larger cell size or Automatic resolution; no output was coarsened or cropped",
                                count, additional, kMaxCollisionRecords),
                    ErrorCode::ResourceExhausted,
                    std::format("{} + {} > {}", count, additional, kMaxCollisionRecords));
            }
            return (count + additional) * sizeof(CollisionBrickMetal);
        }

        API_AVAILABLE_BEGIN(macos(26.0))

        template <class T>
        struct MetalBuffer {
            metal::Context* ctx = nullptr;
            StorageRef storage{};
            size_t cap = 0;

            MetalBuffer() = default;
            MetalBuffer(metal::Context& owner, size_t n, bool host_writable = false) : ctx(&owner) {
                reserve(n, host_writable);
            }
            ~MetalBuffer() { reset(); }
            MetalBuffer(const MetalBuffer&) = delete;
            MetalBuffer& operator=(const MetalBuffer&) = delete;
            MetalBuffer(MetalBuffer&& other) noexcept
                : ctx(other.ctx), storage(other.storage), cap(other.cap) {
                other.ctx = nullptr;
                other.storage = {};
                other.cap = 0;
            }
            MetalBuffer& operator=(MetalBuffer&& other) noexcept {
                if (this != &other) {
                    reset();
                    ctx = other.ctx;
                    storage = other.storage;
                    cap = other.cap;
                    other.ctx = nullptr;
                    other.storage = {};
                    other.cap = 0;
                }
                return *this;
            }

            void reset() noexcept {
                if (ctx && storage.data)
                    ctx->release(storage);
                storage = {};
                cap = 0;
            }

            void reserve(size_t n, bool host_writable = false) {
                const size_t need = std::max<size_t>(n, 1);
                if (need <= cap && storage.data)
                    return;
                const size_t bytes = checked_product(need, sizeof(T), "Collision Metal allocation");
                StorageRef next = ctx->allocate(bytes, host_writable);
                if (storage.data)
                    ctx->release(storage);
                storage = next;
                cap = need;
            }

            size_t capacity() const { return cap; }

            uint64_t address() const {
                const auto loc = ctx->locate(storage);
                return loc.address + loc.offset;
            }

            T* host() const {
                return reinterpret_cast<T*>(ctx->host(storage));
            }
        };

        uint64_t tensor_address(metal::Context& ctx, const Tensor& tensor) {
            const auto loc = ctx.locate(storage_ref(tensor));
            return loc.address + loc.offset;
        }

        // Stable LSD radix sort over uint64 keys + int32 indices using export_radix from export.metal.
        // Returns true if the final sorted result resides in keys_a / idx_a, false if in keys_b / idx_b.
        bool radix_sort_pairs_metal(metal::Context& ctx,
                                    MetalBuffer<uint64_t>& keys_a, MetalBuffer<uint64_t>& keys_b,
                                    MetalBuffer<int32_t>& idx_a, MetalBuffer<int32_t>& idx_b,
                                    uint32_t n, uint32_t bits) {
            if (n <= 1)
                return true;
            const uint32_t blocks = (n + 2047u) / 2048u;
            MetalBuffer<uint32_t> counts(ctx, size_t(blocks) * 16u);
            const auto pipe_count = ctx.pipeline("export_radix", {{0, 0}});
            const auto pipe_scan = ctx.pipeline("export_radix", {{0, 2}});
            const auto pipe_scatter = ctx.pipeline("export_radix", {{0, 1}});

            MetalBuffer<uint64_t>* src_k = &keys_a;
            MetalBuffer<uint64_t>* dst_k = &keys_b;
            MetalBuffer<int32_t>* src_i = &idx_a;
            MetalBuffer<int32_t>* dst_i = &idx_b;
            const uint64_t counts_addr = counts.address();

            bool in_a = true;
            for (uint32_t shift = 0; shift < bits; shift += 4) {
                const ExportRadixParams params{
                    .keys_in = src_k->address(),
                    .keys_out = dst_k->address(),
                    .index_in = src_i->address(),
                    .index_out = dst_i->address(),
                    .counts = counts_addr,
                    .scratch = 0,
                    .n = n,
                    .blocks = blocks,
                    .shift = shift,
                };
                const std::array u0{src_k->storage, counts.storage};
                ctx.dispatch(u0, {.pipeline = pipe_count,
                                  .buffers = {},
                                  .params = metal::param_bytes(params),
                                  .grid = MTLSizeMake(blocks, 1, 1),
                                  .group_size = MTLSizeMake(256, 1, 1)});
                const std::array u2{counts.storage};
                ctx.dispatch(u2, {.pipeline = pipe_scan,
                                  .buffers = {},
                                  .params = metal::param_bytes(params),
                                  .grid = MTLSizeMake(1, 1, 1),
                                  .group_size = MTLSizeMake(256, 1, 1)});
                const std::array u1{src_k->storage, src_i->storage, counts.storage, dst_k->storage, dst_i->storage};
                ctx.dispatch(u1, {.pipeline = pipe_scatter,
                                  .buffers = {},
                                  .params = metal::param_bytes(params),
                                  .grid = MTLSizeMake(blocks, 1, 1),
                                  .group_size = MTLSizeMake(256, 1, 1)});
                std::swap(src_k, dst_k);
                std::swap(src_i, dst_i);
                in_a = !in_a;
            }
            return in_a;
        }

        CollisionVolume generate_collision_metal_impl(const CollisionSource& s,
                                                      CollisionSettings settings,
                                                      std::stop_token stop,
                                                      ProgressCallback progress,
                                                      std::function<void(float)> resolution,
                                                      std::function<void(uint64_t)> mixed_blocks) {
            settings.validate();
            if (default_gpu_backend() != GpuBackend::Metal) {
                throw collisionError("collision.cuda_required",
                                     "Collision generation requires the Metal or CUDA tensor backend",
                                     ErrorCode::Unsupported);
            }
            reportProgress(stop, progress, 0.0f, collisionStage("gallery.transfer.phase.preparing", "Preparing collision geometry"));
            if (!s.means.is_valid() || s.means.ndim() != 2 || s.means.shape()[1] != 3) {
                throw collisionError("collision.geometry_invalid", "Collision means must have shape [N,3]", ErrorCode::InvalidArgument);
            }
            const size_t total = s.means.shape()[0];
            if (!total || total > size_t(INT_MAX)) {
                throw collisionError("collision.geometry_invalid",
                                     "Collision source count exceeds the signed tensor index range or is empty",
                                     ErrorCode::InvalidArgument);
            }
            (void)collisionInverse(s.transform);

            const auto ctx_ptr = metal::acquire_context();
            metal::Context& ctx = *ctx_ptr;

            const auto pipe_prepare = ctx.pipeline("collision_prepare");
            const auto pipe_filter = ctx.pipeline("collision_filter");
            const auto pipe_keys = ctx.pipeline("collision_keys");
            const auto pipe_gather = ctx.pipeline("collision_gather");
            const auto pipe_leaf_bounds = ctx.pipeline("collision_leaf_bounds");
            const auto pipe_parent_bounds = ctx.pipeline("collision_parent_bounds");
            const auto pipe_eligible = ctx.pipeline("collision_eligible");
            const auto pipe_grid_indices = ctx.pipeline("collision_grid_indices");
            const auto pipe_split_regions = ctx.pipeline("collision_split_regions");
            const auto pipe_evaluate_bricks = ctx.pipeline("collision_evaluate_bricks");
            const auto pipe_brick_keys = ctx.pipeline("collision_brick_keys");
            const auto pipe_gather_bricks = ctx.pipeline("collision_gather_bricks");

            MetalBuffer<CollisionGaussianMetal> gs(ctx, total);
            auto metrics = Tensor::empty({total, 3}, Device::GPU, DataType::Float32);
            auto bounds = Tensor::empty({6, total}, Device::GPU, DataType::Float32);
            MetalBuffer<uint32_t> errors(ctx, 1, /*host_writable=*/true);
            errors.host()[0] = 0;

            {
                auto input_gpu = [&](const Tensor& tensor, size_t width, DataType type = DataType::Float32) -> Tensor {
                    if (!tensor.is_valid() || tensor.numel() != total * width || tensor.dtype() != type) {
                        throw collisionError("collision.geometry_invalid", "Invalid collision geometry tensor", ErrorCode::InvalidArgument);
                    }
                    return tensor.to(Device::GPU).contiguous();
                };
                auto means = input_gpu(s.means, 3);
                auto scales = input_gpu(s.scales, 3);
                auto rotations = input_gpu(s.rotations, 4);
                auto opacity = input_gpu(s.opacity, 1);
                auto deleted = s.deleted.is_valid() ? input_gpu(s.deleted, 1, DataType::Bool) : Tensor{};

                CollisionPrepareParams params{
                    .means = tensor_address(ctx, means),
                    .scales = tensor_address(ctx, scales),
                    .rotations = tensor_address(ctx, rotations),
                    .opacity = tensor_address(ctx, opacity),
                    .deleted = deleted.is_valid() ? tensor_address(ctx, deleted) : 0,
                    .output = gs.address(),
                    .metrics = tensor_address(ctx, metrics),
                    .errors = errors.address(),
                    .count = static_cast<uint32_t>(total),
                    .has_deleted = deleted.is_valid() ? 1u : 0u,
                };
                for (int col = 0; col < 4; ++col) {
                    for (int row = 0; row < 4; ++row) {
                        params.transform[col * 4 + row] = s.transform[col][row];
                    }
                }
                std::vector<StorageRef> uses{
                    storage_ref(means), storage_ref(scales), storage_ref(rotations), storage_ref(opacity),
                    gs.storage, storage_ref(metrics), errors.storage};
                if (deleted.is_valid())
                    uses.push_back(storage_ref(deleted));
                ctx.dispatch(uses, {.pipeline = pipe_prepare,
                                    .buffers = {},
                                    .params = metal::param_bytes(params),
                                    .grid = MTLSizeMake(total, 1, 1)});
                ctx.wait(ctx.flush());
            }

            if (errors.host()[0] != 0) {
                throw collisionError(
                    "collision.geometry_nonfinite",
                    "Non-finite Gaussian geometry: source or transformed positions, scales, rotations or opacity are not representable",
                    ErrorCode::InvalidArgument);
            }
            errors.reset();

            reportProgress(stop, progress, 0.04f, collisionStage("collision.cleanup", "Filtering collision sources"));
            std::array<float, 3> fences{
                std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity()};
            float thin = -std::numeric_limits<float>::infinity();
            for (int a = 0; a < 3; ++a) {
                auto column = metrics.slice(1, a, a + 1).contiguous().reshape({static_cast<int>(total)});
                auto samples = column.masked_select(column.isfinite());
                if (!settings.cleanup || samples.numel() < size_t(a ? 128 : 16))
                    continue;
                const auto sorted = samples.sort(0).first;
                const auto q1 = sorted.slice(0, samples.numel() / 4, samples.numel() / 4 + 1).item<float>();
                const auto q3 = sorted.slice(0, 3 * samples.numel() / 4, 3 * samples.numel() / 4 + 1).item<float>();
                fences[a] = q3 + std::max(3.0f * (q3 - q1), std::log(a ? 8.0f : 64.0f));
                if (a == 1)
                    thin = q1 - std::log(4.0f);
            }
            if (settings.max_gaussian_area > 0.0f) {
                fences[0] = std::log(settings.max_gaussian_area / static_cast<float>(9.0 * std::numbers::pi));
            }

            {
                const CollisionFilterParams params{
                    .gs = gs.address(),
                    .metrics = tensor_address(ctx, metrics),
                    .bounds = tensor_address(ctx, bounds),
                    .n = static_cast<uint32_t>(total),
                    .area_limit = fences[0],
                    .thickness = fences[1],
                    .volume = fences[2],
                    .thin_guard = thin,
                };
                const std::array uses{gs.storage, storage_ref(metrics), storage_ref(bounds)};
                ctx.dispatch(uses, {.pipeline = pipe_filter,
                                    .buffers = {},
                                    .params = metal::param_bytes(params),
                                    .grid = MTLSizeMake(total, 1, 1)});
            }

            auto area = metrics.slice(1, 0, 1).contiguous().reshape({static_cast<int>(total)});
            auto retained = area.masked_select(area.isfinite());
            if (!retained.numel()) {
                throw collisionError("collision.cleanup_empty",
                                     "Source cleanup excluded all splats; disable cleanup or increase maximum area");
            }
            if (retained.numel() * 10 < total) {
                LOG_WARN("Collision source filtering retained {} of {} Gaussians; reduce filtering if coverage is incomplete",
                         retained.numel(), total);
            }
            if (settings.auto_resolution) {
                const auto sorted = retained.sort(0).first;
                const auto median = sorted.slice(0, retained.numel() / 2, retained.numel() / 2 + 1).item<float>();
                settings.voxel_size = std::exp(median * 0.5f) *
                                      std::max(0.1f, static_cast<float>(std::sqrt(
                                                         static_cast<double>(retained.numel()) * 4.0 * std::numbers::pi / 8'000'000.0)));
                settings.validate();
            }
            if (resolution)
                resolution(settings.voxel_size);

            auto bound = [&](bool high) -> glm::vec3 {
                auto column = bounds.slice(0, high ? 3 : 0, high ? 6 : 3);
                auto reduced = (high ? column.max(1) : column.min(1)).to(Device::CPU).contiguous();
                return glm::vec3(reduced.ptr<float>()[0], reduced.ptr<float>()[1], reduced.ptr<float>()[2]);
            };
            auto low = bound(false);
            auto high = bound(true);

            // Morton sort Gaussians on Metal GPU via export_radix.
            {
                MetalBuffer<uint64_t> key_a(ctx, total), key_b(ctx, total);
                MetalBuffer<int32_t> ord_a(ctx, total), ord_b(ctx, total);
                const CollisionKeysParams kparams{
                    .gs = gs.address(),
                    .morton = key_a.address(),
                    .order = ord_a.address(),
                    .low = {low.x, low.y, low.z},
                    .mul = {morton_multiplier(high.x - low.x),
                            morton_multiplier(high.y - low.y),
                            morton_multiplier(high.z - low.z)},
                    .n = static_cast<uint32_t>(total),
                };
                const std::array kuses{gs.storage, key_a.storage, ord_a.storage};
                ctx.dispatch(kuses, {.pipeline = pipe_keys,
                                     .buffers = {},
                                     .params = metal::param_bytes(kparams),
                                     .grid = MTLSizeMake(total, 1, 1)});

                const bool sorted_in_a = radix_sort_pairs_metal(
                    ctx, key_a, key_b, ord_a, ord_b, static_cast<uint32_t>(total), 64);
                auto& sorted_ord = sorted_in_a ? ord_a : ord_b;

                MetalBuffer<CollisionGaussianMetal> sorted_gs(ctx, total);
                const CollisionGatherParams gparams{
                    .source = gs.address(),
                    .dest = sorted_gs.address(),
                    .order = sorted_ord.address(),
                    .n = static_cast<uint32_t>(total),
                };
                const std::array guses{gs.storage, sorted_gs.storage, sorted_ord.storage};
                ctx.dispatch(guses, {.pipeline = pipe_gather,
                                     .buffers = {},
                                     .params = metal::param_bytes(gparams),
                                     .grid = MTLSizeMake(total, 1, 1)});
                gs = std::move(sorted_gs);
            }

            metrics = {};
            area = {};
            retained = {};

            const uint32_t leaves = std::bit_ceil(std::max<uint32_t>(1, static_cast<uint32_t>((total + 7) / 8)));
            MetalBuffer<CollisionBvhNodeMetal> bvh(ctx, static_cast<size_t>(2) * leaves - 1);
            auto build_bvh = [&] {
                const CollisionLeafBoundsParams lparams{
                    .gs = gs.address(),
                    .nodes = bvh.address(),
                    .n = static_cast<uint32_t>(total),
                    .leaves = leaves,
                    .cell = settings.voxel_size,
                };
                const std::array luses{gs.storage, bvh.storage};
                ctx.dispatch(luses, {.pipeline = pipe_leaf_bounds,
                                     .buffers = {},
                                     .params = metal::param_bytes(lparams),
                                     .grid = MTLSizeMake(leaves, 1, 1)});
                for (uint32_t first = leaves / 2; first; first /= 2) {
                    const CollisionParentBoundsParams pparams{
                        .nodes = bvh.address(),
                        .first = first,
                    };
                    const std::array puses{bvh.storage};
                    ctx.dispatch(puses, {.pipeline = pipe_parent_bounds,
                                         .buffers = {},
                                         .params = metal::param_bytes(pparams),
                                         .grid = MTLSizeMake(first, 1, 1)});
                }
            };
            build_bvh();

            const double cutoff_d = -std::log1p(-static_cast<double>(settings.opacity));
            const CutoffMetal cut = split_cutoff(cutoff_d);

            auto keep = Tensor::empty({total}, Device::GPU, DataType::Bool);
            {
                const CollisionEligibleParams eparams{
                    .gs = gs.address(),
                    .nodes = bvh.address(),
                    .keep = tensor_address(ctx, keep),
                    .n = static_cast<uint32_t>(total),
                    .cutoff_ge = cut.ge,
                    .cutoff_hi = cut.hi,
                    .cutoff_lo = cut.lo,
                    .cell = settings.voxel_size,
                };
                const std::array euses{gs.storage, bvh.storage, storage_ref(keep)};
                ctx.dispatch(euses, {.pipeline = pipe_eligible,
                                     .buffers = {},
                                     .params = metal::param_bytes(eparams),
                                     .grid = MTLSizeMake(total, 1, 1)});
            }

            CollisionGridMetal grid{
                .origin = {0.0f, 0.0f, 0.0f},
                .size = settings.voxel_size,
                .dims = {1, 1, 1},
                .cutoff_ge = cut.ge,
                .cutoff_hi = cut.hi,
                .cutoff_lo = cut.lo,
            };
            {
                const CollisionGridIndicesParams iparams{
                    .gs = gs.address(),
                    .bounds = tensor_address(ctx, bounds),
                    .keep = tensor_address(ctx, keep),
                    .grid = grid,
                    .n = static_cast<uint32_t>(total),
                    .has_keep = 1u,
                };
                const std::array iuses{gs.storage, storage_ref(bounds), storage_ref(keep)};
                ctx.dispatch(iuses, {.pipeline = pipe_grid_indices,
                                     .buffers = {},
                                     .params = metal::param_bytes(iparams),
                                     .grid = MTLSizeMake(total, 1, 1)});
            }

            low = bound(false);
            high = bound(true);
            if (!std::isfinite(low.x + low.y + low.z + high.x + high.y + high.z)) {
                throw collisionError("collision.empty", "No occupied support; lower opacity or check the source");
            }

            CollisionVolume v{.settings = settings};
            v.origin = glm::floor((low - settings.voxel_size * 0.5f) / settings.voxel_size) * settings.voxel_size -
                       2.0f * settings.voxel_size;
            const glm::dvec3 dimensions_d =
                glm::ceil((glm::dvec3(high) + settings.voxel_size * 0.5 - glm::dvec3(v.origin)) /
                          static_cast<double>(settings.voxel_size)) +
                3.0;
            if (glm::any(glm::lessThan(dimensions_d, glm::dvec3(1.0))) ||
                glm::any(glm::greaterThan(dimensions_d, glm::dvec3(double(1 << 21)))) ||
                !std::isfinite(dimensions_d.x + dimensions_d.y + dimensions_d.z)) {
                throw collisionError("collision.output_limit",
                                     "Collision bounds exceed coordinate limits; increase cell size or remove remote outliers",
                                     ErrorCode::BoundsViolation,
                                     std::format("{} × {} × {}", dimensions_d.x, dimensions_d.y, dimensions_d.z));
            }
            v.dimensions = glm::ivec3(dimensions_d);
            LOG_INFO("Collision Metal grid {} x {} x {} at {} scene units; output limit {} sparse records",
                     v.dimensions.x, v.dimensions.y, v.dimensions.z, settings.voxel_size, kMaxCollisionRecords);
            v.edge = static_cast<int>(std::max(4u, std::bit_ceil(static_cast<unsigned>(
                                                       std::max({v.dimensions.x, v.dimensions.y, v.dimensions.z})))));

            grid = CollisionGridMetal{
                .origin = {v.origin.x, v.origin.y, v.origin.z},
                .size = settings.voxel_size,
                .dims = {v.dimensions.x, v.dimensions.y, v.dimensions.z},
                .cutoff_ge = cut.ge,
                .cutoff_hi = cut.hi,
                .cutoff_lo = cut.lo,
            };
            {
                const CollisionGridIndicesParams iparams{
                    .gs = gs.address(),
                    .bounds = tensor_address(ctx, bounds),
                    .keep = 0,
                    .grid = grid,
                    .n = static_cast<uint32_t>(total),
                    .has_keep = 0u,
                };
                const std::array iuses{gs.storage, storage_ref(bounds)};
                ctx.dispatch(iuses, {.pipeline = pipe_grid_indices,
                                     .buffers = {},
                                     .params = metal::param_bytes(iparams),
                                     .grid = MTLSizeMake(total, 1, 1)});
            }

            build_bvh();
            bounds = {};
            keep = {};

            const size_t max_depth = static_cast<size_t>(std::countr_zero(static_cast<unsigned>(v.edge))) - 1;
            std::vector<MetalBuffer<CollisionRegionMetal>> regions;
            regions.reserve(max_depth);
            for (size_t d = 0; d < max_depth; ++d)
                regions.emplace_back(ctx, d == 0 ? 1 : 0, /*host_writable=*/d == 0);
            regions[0].host()[0] = CollisionRegionMetal{0, 0, 0};

            MetalBuffer<uint32_t> counts_buf(ctx, 2, /*host_writable=*/true);
            MetalBuffer<CollisionBrickMetal> output(ctx, 1);
            std::vector<CollisionBrickMetal> chunks_host;
            size_t result_size = 0;
            uint64_t mixed_total = 0;

            auto append = [&](uint32_t n) {
                if (n > output.capacity()) {
                    throw collisionError("selection.operation_failed_generic",
                                         "Collision dispatch exceeded its output buffer",
                                         ErrorCode::Internal);
                }
                const size_t bytes = collision_output_bytes(result_size, n);
                if (!n)
                    return;
                const CollisionBrickMetal* src = output.host();
                chunks_host.insert(chunks_host.end(), src, src + n);
                result_size = bytes / sizeof(CollisionBrickMetal);
            };

            const double volume_cells = static_cast<double>(v.edge) * v.edge * v.edge;
            double completed = 0.0;

            auto visit = [&](auto&& self, int depth, int edge, uint32_t region_count) -> void {
                const bool split = edge > 4;
                for (uint32_t offset = 0; offset < region_count;) {
                    reportProgress(stop, progress,
                                   0.20f + 0.72f * static_cast<float>(std::clamp(completed / volume_cells, 0.0, 1.0)),
                                   collisionStage("new_project.create", "Voxelizing collision"));

                    const uint32_t batch = std::min(region_count - offset, split ? kMaxRegions / 8u : 65536u);
                    output.reserve(split ? size_t(batch) * 8u : size_t(batch));
                    ctx.wait(ctx.last_use(counts_buf.storage));
                    counts_buf.host()[0] = 0;
                    counts_buf.host()[1] = 0;

                    if (split) {
                        regions[static_cast<size_t>(depth + 1)].reserve(size_t(batch) * 8u);
                        const CollisionSplitRegionsParams sparams{
                            .input = regions[static_cast<size_t>(depth)].address(),
                            .gs = gs.address(),
                            .nodes = bvh.address(),
                            .output = regions[static_cast<size_t>(depth + 1)].address(),
                            .solids = output.address(),
                            .counts = counts_buf.address(),
                            .grid = grid,
                            .offset = offset,
                            .count = batch,
                            .size = edge,
                            .gs_count = static_cast<uint32_t>(total),
                        };
                        const std::array uses{
                            regions[static_cast<size_t>(depth)].storage,
                            gs.storage,
                            bvh.storage,
                            regions[static_cast<size_t>(depth + 1)].storage,
                            output.storage,
                            counts_buf.storage};
                        ctx.dispatch(uses, {.pipeline = pipe_split_regions,
                                            .buffers = {},
                                            .params = metal::param_bytes(sparams),
                                            .grid = MTLSizeMake(size_t(batch) * 8u, 1, 1)});
                    } else {
                        const CollisionEvaluateBricksParams eparams{
                            .regions = regions[static_cast<size_t>(depth)].address(),
                            .gs = gs.address(),
                            .nodes = bvh.address(),
                            .output = output.address(),
                            .counts = counts_buf.address(),
                            .grid = grid,
                            .offset = offset,
                            .gs_count = static_cast<uint32_t>(total),
                        };
                        const std::array uses{
                            regions[static_cast<size_t>(depth)].storage,
                            gs.storage,
                            bvh.storage,
                            output.storage,
                            counts_buf.storage};
                        ctx.dispatch(uses, {.pipeline = pipe_evaluate_bricks,
                                            .buffers = {},
                                            .params = metal::param_bytes(eparams),
                                            .grid = MTLSizeMake(batch, 1, 1),
                                            .group_size = MTLSizeMake(64, 1, 1)});
                    }

                    ctx.wait(ctx.flush());
                    const uint32_t c0 = counts_buf.host()[0];
                    const uint32_t c1 = counts_buf.host()[1];
                    offset += batch;

                    if (split) {
                        const double half = edge / 2;
                        completed += static_cast<double>(uint64_t(batch) * 8u - c0) * half * half * half;
                    } else {
                        mixed_total += c1;
                        if (mixed_blocks)
                            mixed_blocks(mixed_total);
                        completed += static_cast<double>(batch) * edge * edge * edge;
                    }
                    append(split ? c1 : c0);
                    if (split && c0 > 0)
                        self(self, depth + 1, edge / 2, c0);
                }
            };

            visit(visit, 0, v.edge, 1);

            reportProgress(stop, progress, 0.93f, collisionStage("gallery.transfer.phase.processing", "Sorting collision records"));
            regions.clear();
            gs.reset();
            bvh.reset();
            output.reset();
            counts_buf.reset();

            LOG_INFO("Collision Metal generated {} sparse records", result_size);
            MetalBuffer<CollisionBrickMetal> sorted_bricks_buf;
            const CollisionBrickMetal* bricks_ptr = chunks_host.data();
            if (result_size > 1) {
                MetalBuffer<CollisionBrickMetal> src_bricks(ctx, result_size, /*host_writable=*/true);
                std::memcpy(src_bricks.host(), chunks_host.data(), result_size * sizeof(CollisionBrickMetal));
                chunks_host.clear();
                chunks_host.shrink_to_fit();

                MetalBuffer<uint64_t> bkey_a(ctx, result_size), bkey_b(ctx, result_size);
                MetalBuffer<int32_t> bord_a(ctx, result_size), bord_b(ctx, result_size);
                const CollisionBrickKeysParams bkparams{
                    .bricks = src_bricks.address(),
                    .keys = bkey_a.address(),
                    .order = bord_a.address(),
                    .n = static_cast<uint32_t>(result_size),
                };
                const std::array bkuses{src_bricks.storage, bkey_a.storage, bord_a.storage};
                ctx.dispatch(bkuses, {.pipeline = pipe_brick_keys,
                                      .buffers = {},
                                      .params = metal::param_bytes(bkparams),
                                      .grid = MTLSizeMake(result_size, 1, 1)});

                const bool sorted_in_a = radix_sort_pairs_metal(
                    ctx, bkey_a, bkey_b, bord_a, bord_b, static_cast<uint32_t>(result_size), 60);
                auto& sorted_ord = sorted_in_a ? bord_a : bord_b;

                sorted_bricks_buf = MetalBuffer<CollisionBrickMetal>(ctx, result_size);
                const CollisionGatherBricksParams bgparams{
                    .source = src_bricks.address(),
                    .dest = sorted_bricks_buf.address(),
                    .order = sorted_ord.address(),
                    .n = static_cast<uint32_t>(result_size),
                };
                const std::array bguses{src_bricks.storage, sorted_bricks_buf.storage, sorted_ord.storage};
                ctx.dispatch(bguses, {.pipeline = pipe_gather_bricks,
                                      .buffers = {},
                                      .params = metal::param_bytes(bgparams),
                                      .grid = MTLSizeMake(result_size, 1, 1)});

                ctx.wait(ctx.flush());
                bricks_ptr = sorted_bricks_buf.host();
            }

            v.words.assign(1, 0);
            auto build = [&](auto&& self, uint32_t i, int size, size_t begin, size_t end) -> void {
                if (begin == end)
                    return;
                reportProgress(stop, {}, 0.0f, "");
                if (((bricks_ptr[begin].morton >> 57) && (uint64_t(4) << (bricks_ptr[begin].morton >> 57)) == uint64_t(size)) ||
                    (size == 4 && bricks_ptr[begin].mask == ~uint64_t(0))) {
                    v.words[i] = 1;
                    v.occupied_count += uint64_t(size) * uint64_t(size) * uint64_t(size);
                } else if (size == 4) {
                    const uint64_t mask = bricks_ptr[begin].mask;
                    v.occupied_count += static_cast<uint64_t>(std::popcount(mask));
                    if (v.words.size() > CollisionVolume::max_words - 2) {
                        throw collisionError("collision.output_limit",
                                             "Collision brick pointer exceeds the packed address range",
                                             ErrorCode::ResourceExhausted);
                    }
                    v.words[i] = CollisionVolume::brick_tag | static_cast<uint32_t>(v.words.size());
                    v.words.insert(v.words.end(), {static_cast<uint32_t>(mask), static_cast<uint32_t>(mask >> 32)});
                } else {
                    if (v.words.size() > CollisionVolume::max_words - 8) {
                        throw collisionError("collision.output_limit",
                                             "Collision branch pointer exceeds the packed address range",
                                             ErrorCode::ResourceExhausted);
                    }
                    const auto base = static_cast<uint32_t>(v.words.size());
                    v.words.resize(base + 8, 0);
                    v.words[i] = base + 2;
                    const int shift = 3 * (std::countr_zero(static_cast<unsigned>(size)) - 3);
                    for (int c = 0; c < 8; ++c) {
                        const auto it = std::partition_point(
                            bricks_ptr + static_cast<std::ptrdiff_t>(begin),
                            bricks_ptr + static_cast<std::ptrdiff_t>(end),
                            [&](const CollisionBrickMetal& brick) {
                                return ((brick.morton >> shift) & 7u) == static_cast<uint64_t>(c);
                            });
                        const auto next = static_cast<size_t>(it - bricks_ptr);
                        self(self, base + static_cast<uint32_t>(c), size / 2, begin, next);
                        begin = next;
                    }
                    if (std::all_of(v.words.begin() + base, v.words.begin() + base + 8,
                                    [](uint32_t n) { return n == 1; })) {
                        v.words[i] = 1;
                        v.words.resize(base);
                    }
                }
            };
            build(build, 0, v.edge, 0, result_size);
            if (!v.occupied_count) {
                throw collisionError("collision.empty", "No occupied cells; lower opacity or check the source");
            }
            v.validate();
            reportProgress(stop, progress, 1.0f, collisionStage("status.ready", "Collision ready"));
            return v;
        }

        API_AVAILABLE_END

    } // namespace

    CollisionVolume generateCollisionMetal(const CollisionSource& s,
                                           CollisionSettings settings,
                                           std::stop_token stop,
                                           ProgressCallback progress,
                                           std::function<void(float)> resolution,
                                           std::function<void(uint64_t)> mixed_blocks) {
        if (!internal::metal_backend_available()) {
            settings.validate();
            throw collisionError("collision.cuda_required",
                                 "Collision generation requires a CUDA or Metal 4 GPU backend",
                                 ErrorCode::Unsupported);
        }
        if (@available(macOS 26.0, *)) {
            return generate_collision_metal_impl(s, settings, std::move(stop), std::move(progress),
                                                 std::move(resolution), std::move(mixed_blocks));
        }
        settings.validate();
        throw collisionError("collision.cuda_required",
                             "Collision generation requires macOS 26 with Metal 4 support",
                             ErrorCode::Unsupported);
    }

} // namespace lfs::core
