/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lfs/training/ops/photometric_vulkan.hpp"
#include "blur_ssim_portable.hpp"
#include "vulkan/dispatch.hpp"
#include <climits>
#include <cmath>

namespace lfs::training {
    namespace {
        using namespace gpu_ops;
        using core::DataType;
        using core::Device;
        using vulkan::address;
        using vulkan::ref;
        struct Params {
            uint64_t corrected, raw, target, mask, error, partials;
            uint64_t ssim, cs, grad, grad_raw, sums, normalizer;
            uint32_t count, channels, height, width, batch, stage, path, target_byte;
            uint32_t mask_byte, valid_padding, partial_stride, flags;
            float weight, denominator;
        };
        static_assert(sizeof(Params) == 152);
        static_assert(offsetof(Params, count) == 96);
        static_assert(offsetof(Params, weight) == 144);
        // Params::flags in photometric.slang and photometric_fused.slang.
        constexpr uint32_t kErrorContrast = 1, kErrorSquare = 2, kGpuDenominator = 4;
        // Groupshared bytes of the one-pass loss (photometric_fused.slang, PHOTO_PASS 2).
        constexpr uint32_t kSinglePassSharedBytes = 28684;
        size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t{255}; }
        bool decoupled(PhotoPath p) { return p == PhotoPath::Decoupled || p == PhotoPath::MaskedDecoupled; }
        bool masked(PhotoPath p) { return p == PhotoPath::MaskedFused || p == PhotoPath::MaskedDecoupled; }
        // The unmasked loss keeps no partials where the device has the shared memory for one pass.
        bool single_pass(PhotoPath p) {
            static const bool fits = core::internal::acquire_vulkan_context()->caps().shared_memory_size >= kSinglePassSharedBytes;
            return p == PhotoPath::Fused && fits;
        }
        size_t partial_planes(PhotoPath p) { return single_pass(p) ? 0 : decoupled(p) ? 4
                                                                                      : 3; }
        bool wants_ssim(PhotoMaps maps) { return maps == PhotoMaps::Ssim || maps == PhotoMaps::Both; }
        bool wants_contrast(PhotoMaps maps) { return maps == PhotoMaps::ContrastStructure || maps == PhotoMaps::Both; }
        void ensure_buffer(Tensor& buffer, core::TensorShape shape) {
            if (!buffer.is_valid() || buffer.shape() != shape) {
                buffer = Tensor{};
                buffer = Tensor::empty(shape, Device::GPU);
            }
        }
        struct PhotoState : BackendState {
            Tensor arena, map, cs, gradient, raw_gradient;
            Tensor sums, normalizer, l1_gradient;
            Tensor step_partials;
            StepScratchAllocator step_scratch;
            BlurSsimPrograms blur_programs;
            bool borrowed_layout = false;
            PhotoPath kind = PhotoPath::L1;
            size_t required = 0, capacity = 0, partial_offset = 0, partial_stride = 0;
            core::TensorShape shape;
            void ensure(PhotoPath path, core::TensorShape dims) {
                const size_t e = dims.elements(), pixels = dims[0] * dims[2] * dims[3];
                const size_t planes = partial_planes(path);
                std::vector<size_t> sizes{4 * (path == PhotoPath::SSIM ? e : pixels)};
                if (!step_scratch)
                    sizes.insert(sizes.end(), planes, 2 * e);
                if (path == PhotoPath::SSIM)
                    sizes.push_back(4 * e);
                sizes.push_back(4 * e);
                sizes.push_back(masked(path) ? 8192 : 4096);
                sizes.push_back(4);
                if (masked(path))
                    sizes.push_back(4);
                required = 0;
                for (size_t bytes : sizes)
                    required = aligned(required) + bytes;
                required = aligned(required);
                if (!arena.is_valid() || kind != path || borrowed_layout != bool(step_scratch) || required > capacity) {
                    arena = Tensor::empty_exact({required / 4});
                    capacity = required;
                }
                borrowed_layout = bool(step_scratch);
                kind = path;
                shape = dims;
                size_t offset = 0;
                auto field = [&](size_t bytes, core::TensorShape field_shape) {
                    offset = aligned(offset);
                    auto result = arena.slice(0, offset / 4, (offset + bytes) / 4).reshape(field_shape);
                    offset += bytes;
                    return result;
                };
                map = field(sizes[0], {dims[0], path == PhotoPath::SSIM ? dims[1] : 1, dims[2], dims[3]});
                partial_offset = aligned(offset);
                partial_stride = aligned(2 * e) / 2;
                step_partials = {};
                if (planes && step_scratch) {
                    step_partials = step_scratch(planes * aligned(2 * e)).storage;
                } else if (planes) {
                    offset = partial_offset;
                    for (size_t j = 0; j < planes; ++j)
                        offset = aligned(offset) + 2 * e;
                }
                if (path == PhotoPath::SSIM)
                    offset = aligned(offset) + 4 * e;
                gradient = field(4 * e, dims);
                // The arena mirrors the CUDA loss arena, which leaves the raw-render gradient to the appearance
                // backward; these kernels still write it, so it lives beside the arena.
                if (decoupled(path))
                    ensure_buffer(raw_gradient, dims);
                else
                    raw_gradient = {};
            }
        };
        PhotoState& state(PhotoSaved& saved) {
            LFS_ASSERT_MSG(saved.backend != nullptr, "Vulkan photometric requires a created state");
            return static_cast<PhotoState&>(*saved.backend);
        }
        Tensor image(In input, bool target) {
            LFS_ASSERT_MSG(input.is_valid() && input.device() == Device::GPU && (input.ndim() == 3 || input.ndim() == 4),
                           "Photometric input must be GPU CHW or NCHW");
            LFS_ASSERT_MSG(input.dtype() == DataType::Float32 || (target && input.dtype() == DataType::UInt8),
                           "Photometric input has an unsupported dtype");
            size_t count = 1;
            for (size_t dim : input.shape().dims()) {
                LFS_ASSERT_MSG(dim > 0 && dim <= INT_MAX && count <= INT_MAX / dim, "Photometric input exceeds signed indexing");
                count *= dim;
            }
            (void)ref(input);
            auto result = input.contiguous();
            return result.ndim() == 3 ? result.unsqueeze(0) : result;
        }
        Tensor loss_mask(In mask, const core::TensorShape& dims) {
            LFS_ASSERT_MSG(mask.is_valid() && mask.device() == Device::GPU &&
                               (mask.ndim() == 2 || (mask.ndim() == 3 && mask.shape()[0] == 1)) &&
                               (mask.dtype() == DataType::Float32 || mask.dtype() == DataType::UInt8 || mask.dtype() == DataType::Bool),
                           "Photometric mask must be GPU float, byte or bool HW or 1HW");
            auto m = mask.contiguous();
            if (m.ndim() == 3)
                m = m.squeeze(0);
            LFS_ASSERT_MSG(m.shape()[0] == dims[2] && m.shape()[1] == dims[3], "Photometric mask shape must match");
            return m;
        }
        // Checks of the optional outputs and inputs that the plain and the blur-tolerant loss share.
        void check_options(const PhotoParams& options, const core::TensorShape& dims) {
            LFS_ASSERT_MSG(!options.window_validity.is_valid(), "Vulkan photometric has no separate window validity");
            if (options.error_map.is_valid())
                LFS_ASSERT_MSG(options.error_map.dtype() == DataType::Float32 && options.error_map.is_contiguous() && dims[0] == 1 &&
                                   options.error_map.shape() == core::TensorShape({dims[2], dims[3]}),
                               "Photometric error map must be contiguous float [H,W] of one image");
            if (options.gpu_denominator.is_valid())
                LFS_ASSERT_MSG(masked(options.path) && options.denominator == 0.f && options.gpu_denominator.dtype() == DataType::Float32 &&
                                   options.gpu_denominator.numel() == 1,
                               "Photometric GPU denominator must be one float of a masked loss without a host denominator");
        }
        uint32_t error_flags(const PhotoParams& options) {
            return (options.error_map_contrast ? kErrorContrast : 0) | (options.error_map_square ? kErrorSquare : 0);
        }
        void bind(Out dst, In src) { dst = Tensor(src); }
        // The loss and, with derivatives, its gradients. The maps go to s.map and s.cs where these are valid.
        void run(PhotoState& s, In corrected, In raw, In target, In mask, const PhotoParams& options,
                 Out loss, Out grad, Out raw_grad, bool derivatives = true) {
            LFS_ASSERT_MSG(std::isfinite(options.ssim_weight) && options.ssim_weight >= 0 && options.ssim_weight <= 1,
                           "SSIM weight must be finite and in [0,1]");
            const auto a = image(corrected, false), t = image(target, true);
            LFS_ASSERT_MSG(a.shape() == t.shape(), "Photometric image shapes must match");
            const auto dims = a.shape();
            check_options(options, dims);
            Tensor r, m;
            if (decoupled(options.path)) {
                r = image(raw, false);
                LFS_ASSERT_MSG(r.shape() == dims, "Photometric raw image shape must match");
            }
            if (masked(options.path))
                m = loss_mask(mask, dims);
            Params p{};
            p.corrected = address(a);
            p.raw = address(r);
            p.target = address(t);
            p.mask = address(m);
            p.count = static_cast<uint32_t>(a.numel());
            p.channels = dims[1];
            p.height = dims[2];
            p.width = dims[3];
            p.batch = dims[0];
            p.path = static_cast<uint32_t>(options.path);
            p.target_byte = t.dtype() == DataType::UInt8;
            p.mask_byte = m.is_valid() && m.dtype() != DataType::Float32;
            p.valid_padding = options.valid_padding;
            p.flags = error_flags(options);
            p.weight = options.path == PhotoPath::SSIM ? 1.f : options.ssim_weight;
            const uint32_t path = p.path << 3;
            std::vector<core::internal::StorageRef> inputs{ref(a), ref(t)};
            if (r.is_valid())
                inputs.push_back(ref(r));
            if (m.is_valid())
                inputs.push_back(ref(m));
            const auto run_stage = [&](std::string_view module, uint32_t stage, std::vector<core::internal::StorageRef> writes, uint32_t groups) {
                p.stage = stage;
                auto reads = inputs;
                reads.insert(reads.end(), writes.begin(), writes.end());
                vulkan::dispatch(module, p, reads, writes, groups, stage | path);
            };
            // One partial sum per group, or per tile (strip of tiles) and its mask sum behind them.
            size_t sums = 0;
            const auto partial_sums = [&](size_t count) {
                sums = count;
                if (!s.sums.is_valid() || s.sums.numel() < 2 * count)
                    s.sums = Tensor::empty({2 * count}, Device::GPU);
                p.sums = address(s.sums);
            };
            const size_t columns = (size_t(p.width) + 15) / 16, rows = (size_t(p.height) + 15) / 16;
            const size_t tiles = columns * rows * p.batch;
            const uint32_t tile_groups = vulkan::groups(tiles * 256);
            if (options.path == PhotoPath::L1) {
                LFS_ASSERT_MSG(!options.error_map.is_valid(), "The L1 loss has no error map");
                ensure_buffer(s.l1_gradient, dims);
                p.grad = address(s.l1_gradient);
                const uint32_t groups = vulkan::groups(a.numel());
                partial_sums(groups);
                run_stage("photometric", 4, {ref(s.sums), ref(s.l1_gradient)}, groups);
                bind(grad, s.l1_gradient);
            } else {
                if (derivatives)
                    s.ensure(options.path, dims);
                p.ssim = address(s.map);
                p.cs = address(s.cs);
                p.error = address(options.error_map);
                std::vector<core::internal::StorageRef> maps;
                for (const Tensor* output : std::initializer_list<const Tensor*>{&s.map, &s.cs, &options.error_map})
                    if (output->is_valid())
                        maps.push_back(ref(*output));
                if (derivatives && single_pass(options.path)) {
                    const size_t strips = (rows + 3) / 4 * columns * p.batch;
                    partial_sums(strips);
                    p.grad = address(s.gradient);
                    maps.push_back(ref(s.sums));
                    maps.push_back(ref(s.gradient));
                    run_stage("photometric_single", 1, maps, vulkan::groups(strips * 256));
                } else {
                    partial_sums(tiles);
                    maps.push_back(ref(s.sums));
                    const Tensor& partials = s.step_partials.is_valid() ? s.step_partials : s.arena;
                    if (derivatives) {
                        p.partials = address(partials) + (s.step_partials.is_valid() ? 0 : s.partial_offset);
                        p.partial_stride = s.partial_stride;
                        maps.push_back(ref(partials));
                    }
                    run_stage("photometric_fused", 1, maps, tile_groups);
                }
                bind(grad, derivatives ? s.gradient : Tensor{});
            }
            // The reduction forms the masked normalizer, which the gradient pass reads.
            if (masked(options.path)) {
                if (options.gpu_denominator.is_valid()) {
                    s.normalizer = options.gpu_denominator;
                    p.flags |= kGpuDenominator;
                } else {
                    s.normalizer = Tensor::empty({size_t{1}}, Device::GPU);
                    p.denominator = options.denominator;
                }
                p.normalizer = address(s.normalizer);
                inputs.push_back(ref(s.normalizer));
            } else {
                const bool crop = options.path != PhotoPath::L1 && options.valid_padding;
                const size_t height = crop && p.height > 10 ? p.height - 10 : p.height;
                const size_t width = crop && p.width > 10 ? p.width - 10 : p.width;
                p.denominator = static_cast<float>(p.batch * size_t(p.channels) * height * width);
            }
            loss = Tensor::empty({size_t{1}}, Device::GPU);
            {
                Params reduce = p;
                reduce.stage = 2;
                reduce.count = static_cast<uint32_t>(sums);
                reduce.grad = address(loss);
                std::vector<core::internal::StorageRef> reads{ref(s.sums)}, writes{ref(loss)};
                if (s.normalizer.is_valid() && masked(options.path)) {
                    reads.push_back(ref(s.normalizer));
                    if (!options.gpu_denominator.is_valid())
                        writes.push_back(ref(s.normalizer));
                }
                vulkan::dispatch("photometric", reduce, reads, writes, 1, reduce.stage | path);
            }
            if (derivatives && options.path != PhotoPath::L1 && !single_pass(options.path)) {
                p.grad = address(s.gradient);
                p.grad_raw = address(s.raw_gradient);
                std::vector<core::internal::StorageRef> writes{ref(s.arena)};
                if (s.step_partials.is_valid())
                    writes.push_back(ref(s.step_partials));
                if (s.raw_gradient.is_valid())
                    writes.push_back(ref(s.raw_gradient));
                run_stage("photometric_fused_gradient", 3, writes, tile_groups);
            }
            raw_grad = decoupled(options.path) && derivatives ? Tensor(s.raw_gradient) : Tensor{};
            if (derivatives && corrected.ndim() == 3) {
                grad = grad.squeeze(0);
                if (raw_grad.is_valid())
                    raw_grad = raw_grad.squeeze(0);
            }
        }
        // The blur-tolerant SSIM through the portable program in ops/blur_ssim.slang. Its partials are scoped to this
        // evaluation: the command recorder keeps storage live through its last queued access and the allocator can
        // then reuse it.
        void evaluate_blur(PhotoSaved& saved, In corrected, In raw, In target, In mask,
                           const PhotoParams& options, Out loss, Out grad, Out raw_grad) {
            const auto a = corrected.contiguous(), y = target.contiguous();
            const auto r = decoupled(options.path) ? raw.contiguous() : a;
            const auto m = masked(options.path) ? mask.contiguous() : Tensor{};
            const auto shape = a.shape();
            const bool batched = a.ndim() == 4;
            const auto dims = batched ? shape : a.unsqueeze(0).shape();
            LFS_ASSERT_MSG(options.blur_sigma > 0 && options.blur_sigma <= 1.5f && dims.rank() == 4, "Invalid blur loss parameters");
            check_options(options, dims);
            const size_t batches = dims[0], h = dims[2], w = dims[3];
            const size_t count = a.numel();
            auto& state = *static_cast<PhotoState*>(saved.backend.get());
            ensure_buffer(state.gradient, shape);
            grad = state.gradient;
            if (decoupled(options.path)) {
                ensure_buffer(state.raw_gradient, shape);
                raw_grad = state.raw_gradient;
            } else
                raw_grad = {};
            const core::TensorShape maps{batches, 1, h, w};
            if (wants_ssim(options.maps))
                ensure_buffer(state.map, maps);
            else
                state.map = {};
            if (wants_contrast(options.maps))
                ensure_buffer(state.cs, maps);
            else
                state.cs = {};
            saved.ssim_map = state.map;
            saved.cs_map = state.cs;
            // Sharp and blurred partials (fp16 x 4), v and u (fp16 x 2), the forward's partial sums.
            const size_t sizes[] = {count * 8, count * 8, count * 4, 2048 * sizeof(float)};
            size_t offsets[4], bytes = 0;
            for (size_t i = 0; i < 4; ++i) {
                offsets[i] = bytes;
                bytes = aligned(bytes + sizes[i]);
            }
            const auto storage = state.step_scratch ? state.step_scratch(bytes).storage
                                                    : Tensor::empty({bytes}, Device::GPU, DataType::UInt8);
            const auto view = [&](const size_t i) {
                return Tensor::view_sharing_storage(storage, offsets[i], core::TensorShape({sizes[i]}), 0, DataType::UInt8,
                                                    "training.photometric.blur");
            };
            const Tensor result = Tensor::empty({size_t{2}}, Device::GPU);
            const Tensor loss_value = result.slice(0, 0, 1), mask_sum = result.slice(0, 1, 2);
            blur_tolerant_ssim(state.blur_programs,
                               {.corrected = batched ? a : a.unsqueeze(0),
                                .raw = batched ? r : r.unsqueeze(0),
                                .photo = batched ? y : y.unsqueeze(0),
                                .mask = m,
                                .gpu_denominator = options.gpu_denominator},
                               {.ssim_map = state.map,
                                .cs_map = state.cs,
                                .sharp = view(0),
                                .blurred = view(1),
                                .vu = view(2),
                                .partials = view(3),
                                .loss = loss_value,
                                .mask_sum = m.is_valid() ? mask_sum : Tensor{},
                                .grad = grad,
                                .grad_raw = raw_grad,
                                .error_map = options.error_map},
                               options.blur_sigma, options.ssim_weight, options.denominator,
                               {.contrast = options.error_map_contrast, .square = options.error_map_square});
            if (options.gpu_denominator.is_valid()) {
                saved.empty_mask = false;
                saved.mask_denominator = 0.f;
            } else if (m.is_valid()) {
                // A passed denominator is the one the reduction used; otherwise this reads the one it formed.
                saved.mask_denominator = options.denominator > 0 ? options.denominator : mask_sum.item();
                saved.empty_mask = saved.mask_denominator <= 1e-8f;
            } else {
                saved.empty_mask = false;
            }
            loss = loss_value;
        }
        State create() { return std::make_unique<PhotoState>(); }
        void evaluate(PhotoSaved& saved, In corrected, In raw, In target, In mask, const PhotoParams& options,
                      Out loss, Out grad, Out raw_grad) {
            auto& s = state(saved);
            if (options.blur_sigma > 0) {
                evaluate_blur(saved, corrected, raw, target, mask, options, loss, grad, raw_grad);
                return;
            }
            const auto dims = corrected.ndim() == 4 ? corrected.shape() : corrected.unsqueeze(0).shape();
            if (options.path == PhotoPath::L1 || !wants_contrast(options.maps))
                s.cs = {};
            else
                ensure_buffer(s.cs, {dims[0], options.path == PhotoPath::SSIM ? dims[1] : 1, dims[2], dims[3]});
            run(s, corrected, raw, target, mask, options, loss, grad, raw_grad);
            // The normalization is read back only where the caller already waits for the GPU.
            if (options.calibration_fit && masked(options.path))
                saved.mask_denominator = options.denominator > 0              ? options.denominator
                                         : options.gpu_denominator.is_valid() ? 0.f
                                                                              : s.normalizer.item();
            if (options.path != PhotoPath::L1) {
                bind(saved.ssim_map, wants_ssim(options.maps) ? s.map : Tensor{});
                bind(saved.cs_map, s.cs);
            }
        }
        Tensor metric(PhotoSaved& saved, In predicted, In target, bool maps, bool valid_padding) {
            PhotoState temporary;
            if (maps) {
                const auto shape = image(predicted, false).shape();
                temporary.map = Tensor::empty(shape, Device::GPU);
                temporary.cs = Tensor::empty(shape, Device::GPU);
            }
            Tensor loss, grad, raw_grad;
            run(temporary, predicted, {}, target, {}, {PhotoPath::SSIM, 1.f, valid_padding}, loss, grad, raw_grad, false);
            if (maps) {
                bind(saved.ssim_map, temporary.map);
                bind(saved.cs_map, temporary.cs);
            }
            return loss * -1.f + 1.f;
        }
        void masked_value(PhotoSaved&, In corrected, In raw, In target, In mask, const PhotoParams& params, Out loss) {
            const bool with_raw = raw.is_valid() && raw.numel() > 0;
            PhotoParams options = params;
            options.path = with_raw ? PhotoPath::MaskedDecoupled : PhotoPath::MaskedFused;
            options.maps = PhotoMaps::None;
            options.calibration_fit = false;
            Tensor grad, raw_grad;
            if (options.blur_sigma > 0) {
                PhotoSaved temporary{.backend = create()};
                evaluate_blur(temporary, corrected, raw, target, mask, options, loss, grad, raw_grad);
                return;
            }
            PhotoState temporary;
            run(temporary, corrected, raw, target, mask, options, loss, grad, raw_grad, false);
        }
        Tensor masked_metric_map(In predicted, In target, In mask) {
            const auto a = image(predicted, false), t = image(target, true);
            LFS_ASSERT_MSG(a.shape() == t.shape(), "Photometric image shapes must match");
            const auto m = loss_mask(mask, a.shape());
            auto map = Tensor::empty(a.shape(), Device::GPU);
            Params p{};
            p.corrected = address(a);
            p.target = address(t);
            p.mask = address(m);
            p.ssim = address(map);
            p.count = static_cast<uint32_t>(a.numel());
            p.channels = a.shape()[1];
            p.height = a.shape()[2];
            p.width = a.shape()[3];
            p.batch = a.shape()[0];
            p.stage = 7;
            p.path = static_cast<uint32_t>(PhotoPath::MaskedFused);
            p.target_byte = t.dtype() == DataType::UInt8;
            p.mask_byte = m.dtype() != DataType::Float32;
            p.weight = 1.0f;
            const size_t tiles = ((size_t(p.width) + 15) / 16) * ((size_t(p.height) + 15) / 16) * p.batch;
            const std::array reads{ref(a), ref(t), ref(m)};
            const std::array writes{ref(map)};
            vulkan::dispatch("photometric_fused", p, reads, writes, vulkan::groups(tiles * 256), 1u | (p.path << 3));
            return map;
        }
        void map_to_error(In map, Out error) {
            LFS_ASSERT_MSG(map.is_valid() && map.dtype() == DataType::Float32 && map.is_contiguous() &&
                               map.ndim() == 4 && map.shape()[0] == 1 && map.shape()[1] > 0 && map.shape()[2] > 0 && map.shape()[3] > 0,
                           "SSIM map must be contiguous float [1,C,H,W]");
            LFS_ASSERT_MSG(error.is_valid() && error.dtype() == DataType::Float32 && error.is_contiguous() &&
                               error.ndim() == 2 && error.shape()[0] == map.shape()[2] && error.shape()[1] == map.shape()[3],
                           "SSIM error must be contiguous float [H,W]");
            Params p{};
            p.ssim = address(map);
            p.error = address(error);
            p.stage = 6;
            p.count = map.numel();
            p.channels = map.shape()[1];
            p.height = map.shape()[2];
            p.width = map.shape()[3];
            const std::array reads{ref(map)}, writes{ref(error)};
            vulkan::dispatch("photometric", p, reads, writes, vulkan::groups(error.numel()), p.stage | (p.path << 3));
        }
        void error_map(PhotoSaved& saved, In predicted, In target, Out error, bool cs_only) {
            (void)state(saved);
            const auto shape = image(predicted, false).shape();
            LFS_ASSERT_MSG(shape[0] == 1, "SSIM error map requires batch one");
            const core::TensorShape dims{shape[2], shape[3]};
            if (!error.is_valid() || error.shape() != dims || error.dtype() != DataType::Float32 ||
                error.device() != Device::GPU || !error.is_contiguous())
                error = Tensor::empty(dims, Device::GPU);
            // The SSIM pass writes the error itself, so no per-channel map is kept.
            PhotoState temporary;
            Tensor loss, grad, raw_grad;
            run(temporary, predicted, {}, target, {},
                {.path = PhotoPath::SSIM, .ssim_weight = 1.f, .valid_padding = false, .error_map = error, .error_map_contrast = cs_only},
                loss, grad, raw_grad, false);
        }
        PhotoWorkspaceBytes workspace_bytes(const PhotoSaved& saved) {
            if (!saved.backend)
                return {};
            const auto& s = static_cast<const PhotoState&>(*saved.backend);
            return {.required = s.required, .allocated = s.capacity};
        }
        void shrink(PhotoSaved& saved) {
            if (!saved.backend)
                return;
            auto& s = state(saved);
            if (s.required && s.capacity != s.required) {
                s.arena = {};
                s.ensure(s.kind, s.shape);
            }
        }
        void reset(PhotoSaved& saved) {
            if (!saved.backend)
                return;
            auto& s = state(saved);
            s.arena = {};
            s.step_scratch = {};
            s.step_partials = {};
            s.map = {};
            s.cs = {};
            s.gradient = {};
            s.raw_gradient = {};
            s.required = s.capacity = 0;
            s.kind = PhotoPath::L1;
        }
        const PhotometricOps ops{create, evaluate, metric, masked_metric_map, error_map, map_to_error, workspace_bytes, shrink, reset, nullptr,
                                 [](PhotoSaved& saved, const StepScratchAllocator& allocate) {
                                     auto& s = state(saved);
                                     s.step_partials = {};
                                     s.step_scratch = allocate;
                                 },
                                 /*fused_error_map=*/true, /*gpu_denominator=*/true, /*window_validity=*/false, masked_value};
    } // namespace
    const gpu_ops::PhotometricOps& vulkan_photometric_ops() { return ops; }
} // namespace lfs::training
