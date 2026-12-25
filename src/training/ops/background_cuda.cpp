/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/background_cuda.hpp"
#include "core/assert.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/float_image_view.hpp"
#include "training/kernels/sky_camera.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>

namespace lfs::training {
    namespace {
        using namespace lfs::gpu_ops;
        using core::DataType;
        using core::Device;

        struct SkyState final : BackendState {
            // Sky and clear flags of sfm_ray_labels and sfm_sky_masks, UInt8 [H, W].
            Tensor raw, clear;
            // The support field of sfm_ray_labels.
            Tensor patches, words, flags, plane_depth, dome, gain;

            ~SkyState() override { kernels::clear_camera_ray_cache(); }
        };

        SkyState& native(BackendState& state) { return static_cast<SkyState&>(state); }

        State create() { return std::make_unique<SkyState>(); }

        [[nodiscard]] Tensor contiguous_on(In tensor, const cudaStream_t stream) {
            Tensor result = tensor.contiguous();
            result.sync_to_stream(stream);
            return result;
        }

        void make_home(Out tensor, const cudaStream_t stream) {
            if (!tensor.is_valid())
                return;
            tensor.sync_to_stream(stream);
            if (tensor.stream() != stream)
                tensor.set_stream(stream);
        }

        void reserve(Out tensor, const size_t count, const DataType dtype, const cudaStream_t stream) {
            if (!tensor.is_valid() || tensor.numel() < count)
                tensor = Tensor::empty({count}, Device::GPU, dtype);
            make_home(tensor, stream);
        }

        // Camera, rays and mask of one render. Keeps the tensors its pointers come from.
        struct SkyRender {
            kernels::BackgroundShCamera view;
            kernels::CameraRays rays;
            Tensor mask, backward_mask;
            kernels::BackgroundShMask kernel_mask;

            SkyRender(const SkyCamera& camera, const cudaStream_t stream)
                : view(native_sky_camera(camera)),
                  rays(kernels::cache_camera_rays(view, stream)) {
                camera.view.sync_to_stream(stream);
            }

            SkyRender(const SkyCamera& camera, const SkyMask& sky_mask, const cudaStream_t stream)
                : SkyRender(camera, stream) {
                kernel_mask.segment_and_ignore = sky_mask.segment_and_ignore;
                if (sky_mask.mask.is_valid()) {
                    mask = contiguous_on(sky_mask.mask, stream);
                    if (mask.dtype() == DataType::Float32)
                        kernel_mask.mask_f32 = mask.ptr<float>();
                    else
                        kernel_mask.mask_u8 = mask.ptr<uint8_t>();
                }
                if (sky_mask.backward_mask.is_valid()) {
                    backward_mask = contiguous_on(sky_mask.backward_mask, stream);
                    kernel_mask.sky_fg_bwd_mask = backward_mask.ptr<uint8_t>();
                }
                if (sky_mask.kept_color) {
                    kernel_mask.has_kept_solid = true;
                    std::ranges::copy(*sky_mask.kept_color, kernel_mask.kept_solid);
                }
            }
        };

        void copy_frame(const SkyFrame& frame, auto& grid) {
            std::ranges::copy(frame.e1, grid.e1);
            std::ranges::copy(frame.e2, grid.e2);
            std::ranges::copy(frame.up, grid.u);
        }

        [[nodiscard]] kernels::SkyResidualGrid native(const SkyResidual& residual, const cudaStream_t stream) {
            residual.color.sync_to_stream(stream);
            kernels::SkyResidualGrid grid{
                .res_rgb = residual.color.ptr<float>(),
                .width = static_cast<int>(residual.color.shape()[1]),
                .height = static_cast<int>(residual.color.shape()[0]),
                .el_min = residual.min_elevation,
                .strength = residual.strength};
            if (residual.probability.is_valid()) {
                residual.probability.sync_to_stream(stream);
                grid.prior_p = residual.probability.ptr<float>();
                grid.prior_el_bins = static_cast<int>(residual.probability.shape()[0]);
                grid.prior_az_bins = static_cast<int>(residual.probability.shape()[1]);
            }
            copy_frame(residual.frame, grid);
            return grid;
        }

        // Points at a residual grid for one launch, or at nothing.
        class ResidualView {
        public:
            ResidualView(const SkyResidual* residual, const cudaStream_t stream) {
                if (residual)
                    grid_ = native(*residual, stream);
            }
            [[nodiscard]] const kernels::SkyResidualGrid* get() const { return grid_ ? &*grid_ : nullptr; }

        private:
            std::optional<kernels::SkyResidualGrid> grid_;
        };

        [[nodiscard]] kernels::SfmSkyPriorGrid native(const SkyPrior& prior, const cudaStream_t stream) {
            prior.probability.sync_to_stream(stream);
            prior.color.sync_to_stream(stream);
            kernels::SfmSkyPriorGrid grid{
                .p_sky = prior.probability.ptr<float>(),
                .rgb_sky = prior.color.ptr<float>(),
                .az_bins = static_cast<int>(prior.probability.shape()[1]),
                .el_bins = static_cast<int>(prior.probability.shape()[0])};
            copy_frame(prior.frame, grid);
            return grid;
        }

        [[nodiscard]] kernels::PhotoCHW photo_view(In photo) {
            return {photo.data_ptr(), photo.dtype() == DataType::UInt8};
        }

        [[nodiscard]] float* optional(Out tensor) { return tensor.is_valid() ? tensor.ptr<float>() : nullptr; }
        [[nodiscard]] const float* optional(In tensor) { return tensor.is_valid() ? tensor.ptr<float>() : nullptr; }

        [[nodiscard]] uint32_t* words(Out counts) { return reinterpret_cast<uint32_t*>(counts.ptr<int32_t>()); }
        [[nodiscard]] const uint32_t* words(In counts) { return reinterpret_cast<const uint32_t*>(counts.ptr<int32_t>()); }

        void render(BackendState&, In coefficients, const int degree, const SkyCamera& camera, const SkyMask& mask,
                    In kept_background, const SkyResidual* residual, Out image) {
            const auto stream = core::getCurrentCUDAStream();
            const SkyRender sky(camera, mask, stream);
            make_home(image, stream);
            coefficients.sync_to_stream(stream);
            const Tensor kept = kept_background.is_valid() ? contiguous_on(kept_background, stream) : Tensor{};
            const ResidualView grid(residual, stream);
            kernels::launch_background_sh_forward(coefficients.ptr<float>(), degree, sky.view, sky.kernel_mask,
                                                  optional(kept), image.ptr<float>(), stream, grid.get());
        }

        void backward(BackendState&, In coefficients, const int degree, const SkyCamera& camera, const SkyMask& mask,
                      In grad_image, In alpha, const SkyResidual* residual, Out grad_coefficients, Out grad_residual,
                      Out residual_hits, const bool allow_negative_recovery) {
            const auto stream = core::getCurrentCUDAStream();
            const SkyRender sky(camera, mask, stream);
            coefficients.sync_to_stream(stream);
            const Tensor gradient = contiguous_on(grad_image, stream);
            const Tensor coverage = contiguous_on(alpha, stream);
            make_home(grad_coefficients, stream);
            make_home(grad_residual, stream);
            make_home(residual_hits, stream);
            const ResidualView grid(residual, stream);
            kernels::launch_background_sh_backward(
                coefficients.ptr<float>(), degree, sky.view, sky.kernel_mask, gradient.ptr<float>(),
                coverage.ptr<float>(), grad_coefficients.ptr<float>(), allow_negative_recovery, stream, grid.get(),
                residual ? grad_residual.ptr<float>() : nullptr, residual ? residual_hits.ptr<float>() : nullptr);
        }

        void step(Out state, Out gradient, In initial, In sphere_basis, const SkyAdam& adam) {
            const auto stream = core::getCurrentCUDAStream();
            make_home(state, stream);
            make_home(gradient, stream);
            if (initial.is_valid())
                initial.sync_to_stream(stream);
            if (sphere_basis.is_valid())
                sphere_basis.sync_to_stream(stream);
            kernels::launch_background_sh_adam(
                state.ptr<float>(), gradient.ptr<float>(), optional(initial), optional(sphere_basis),
                static_cast<int>(gradient.shape()[0]),
                {.lr_dc = adam.lr_dc,
                 .lr_rest = adam.lr_rest,
                 .beta1 = adam.beta1,
                 .beta2 = adam.beta2,
                 .eps = adam.eps,
                 .bias_correction1_rcp = adam.bc1_rcp,
                 .bias_correction2_sqrt_rcp = adam.bc2_sqrt_rcp,
                 .lambda_anc = adam.anchor_weight,
                 .lambda_lap = adam.laplacian_weight,
                 .lambda_floor = adam.floor_weight,
                 .floor_min = adam.floor_minimum,
                 .lambda_lower_soft = adam.lower_weight,
                 .lower_target = adam.lower_target},
                stream);
        }

        void step_residual(Out state, Out gradient, Out hits, const SkyResidualAdam& adam) {
            const auto stream = core::getCurrentCUDAStream();
            auto confidence = adam.confidence;
            make_home(state, stream);
            make_home(gradient, stream);
            make_home(hits, stream);
            make_home(confidence, stream);
            if (adam.consensus.is_valid())
                adam.consensus.sync_to_stream(stream);
            kernels::launch_background_sh_res_adam(
                state.ptr<float>(), gradient.ptr<float>(), hits.ptr<float>(), static_cast<int>(gradient.shape()[1]),
                static_cast<int>(gradient.shape()[0]),
                {.lr = adam.lr,
                 .beta1 = adam.beta1,
                 .beta2 = adam.beta2,
                 .eps = adam.eps,
                 .bias_correction1_rcp = adam.bc1_rcp,
                 .bias_correction2_sqrt_rcp = adam.bc2_sqrt_rcp,
                 .lambda_tv = adam.tv_weight,
                 .tv_eps = adam.tv_eps,
                 .lambda_l2 = adam.l2_weight,
                 .min_hits = adam.min_hits,
                 .unhit_decay = adam.unhit_decay,
                 .confidence = optional(confidence),
                 .consensus = optional(adam.consensus),
                 .repeat = adam.repeat,
                 .view_count = adam.view_count,
                 .el_min = adam.min_elevation},
                stream);
        }

        void bake_residual(const SkyResidual& residual, Out baked) {
            const auto stream = core::getCurrentCUDAStream();
            make_home(baked, stream);
            kernels::launch_bake_sky_residual(native(residual, stream), baked.ptr<float>(), stream);
        }

        void complete_sphere(const SkyResidual& residual, In coefficients, const int degree, In confidence,
                             Out scratch, Out output, const bool bake) {
            const auto stream = core::getCurrentCUDAStream();
            make_home(output, stream);
            make_home(scratch, stream);
            coefficients.sync_to_stream(stream);
            confidence.sync_to_stream(stream);
            kernels::launch_complete_sphere(native(residual, stream), coefficients.ptr<float>(), degree,
                                            confidence.ptr<float>(), scratch.ptr<float>(), output.ptr<float>(), bake,
                                            stream);
        }

        void bind_label_outputs(SkyState& state, const SkyCamera& camera, Out seal, Out backward_mask, Out labels,
                                const cudaStream_t stream) {
            const size_t pixels = static_cast<size_t>(camera.image.h) * static_cast<size_t>(camera.image.w);
            reserve(state.raw, pixels, DataType::UInt8, stream);
            reserve(state.clear, pixels, DataType::UInt8, stream);
            make_home(seal, stream);
            make_home(backward_mask, stream);
            make_home(labels, stream);
        }

        void sfm_ray_labels(BackendState& backend, const SkyCamera& camera, const SfmSkyScene& scene, In photo,
                            In valid, Out seal, Out backward_mask, Out labels) {
            const auto stream = core::getCurrentCUDAStream();
            auto& state = native(backend);
            const SkyRender sky(camera, stream);
            const Tensor pixels = contiguous_on(photo, stream);
            const Tensor covered = valid.is_valid() ? contiguous_on(valid, stream) : Tensor{};
            bind_label_outputs(state, camera, seal, backward_mask, labels, stream);

            constexpr size_t side = kernels::kSupportPatch;
            const auto width = static_cast<size_t>(camera.image.w), height = static_cast<size_t>(camera.image.h);
            const size_t cols = (width + side - 1) / side;
            const size_t rows = (height + side - 1) / side;
            const size_t patches = cols * rows;
            reserve(state.patches, patches * 12, DataType::Float32, stream);

            // Resolution-scaled 2x-extent support grid keeps landmark density per support cell
            // invariant between 1600w and 4K (16px at <=1066p, 32px at 2160p).
            const int min_dim = static_cast<int>(std::min(width, height));
            const int sup_scale = std::max(1, static_cast<int>(std::lround(static_cast<float>(min_dim) / 1066.0f)));
            const int scols = (static_cast<int>(cols) + sup_scale - 1) / sup_scale;
            const int srows = (static_cast<int>(rows) + sup_scale - 1) / sup_scale;
            const int off_x = scols / 2;
            const int off_y = srows / 2;
            const size_t ex_cells = static_cast<size_t>(scols + 2 * off_x) * static_cast<size_t>(srows + 2 * off_y);
            const size_t scells = static_cast<size_t>(scols) * static_cast<size_t>(srows);
            const size_t link_words = (patches + 1u) / 2u;
            const size_t gain_histogram = 2u * ex_cells + static_cast<size_t>(2 * scols);
            reserve(state.words, gain_histogram + 128u + link_words, DataType::UInt32, stream);
            reserve(state.flags, scells + 2u * patches, DataType::UInt8, stream);
            reserve(state.plane_depth, scells, DataType::Float32, stream);
            reserve(state.dome, patches * 4u, DataType::Float32, stream);
            reserve(state.gain, 2u, DataType::Float32, stream);

            kernels::SfmMultiViewThumbs thumbnails{};
            if (scene.thumbnail_cameras.is_valid() && scene.thumbnails.is_valid()) {
                scene.thumbnail_cameras.sync_to_stream(stream);
                scene.thumbnails.sync_to_stream(stream);
                LFS_ASSERT_MSG(scene.thumbnail_cameras.numel() % (sizeof(kernels::SfmThumbCamera) / sizeof(int32_t)) == 0,
                               "sky thumbnails need 80-byte cameras");
                thumbnails = {
                    .cams = reinterpret_cast<const kernels::SfmThumbCamera*>(scene.thumbnail_cameras.ptr<int32_t>()),
                    .rgb = scene.thumbnails.ptr<uint8_t>(),
                    .count = static_cast<int>(scene.thumbnail_cameras.numel() * sizeof(int32_t) /
                                              sizeof(kernels::SfmThumbCamera))};
            }
            auto* const u32 = state.words.ptr<uint32_t>();
            auto* const u8 = state.flags.ptr<uint8_t>();
            const kernels::SfmSupportGeometry geometry{
                .sup_scale = sup_scale,
                .scols = scols,
                .srows = srows,
                .off_x = off_x,
                .off_y = off_y,
                .max_finite_depth = scene.max_finite_depth,
                .sup_count = u32,
                .sup_zmin_bits = u32 + ex_cells,
                .edge_hits = u32 + 2u * ex_cells,
                .cell_flags = u8,
                .cell_plane_z = state.plane_depth.ptr<float>(),
                .patch_dome = reinterpret_cast<float4*>(state.dome.ptr<float>()),
                .gain_hist = u32 + gain_histogram,
                .photo_gain = state.gain.ptr<float>(),
                .flood_links = reinterpret_cast<uint16_t*>(u32 + gain_histogram + 128u),
                .flood_a = u8 + scells,
                .flood_b = u8 + scells + patches,
                .mv_thumbs = thumbnails};

            scene.points.sync_to_stream(stream);
            if (scene.coefficients.is_valid())
                scene.coefficients.sync_to_stream(stream);
            kernels::SfmSkyPriorGrid prior{};
            if (scene.prior)
                prior = native(*scene.prior, stream);
            kernels::launch_sfm_ray_labels(
                sky.view, make_float3(scene.up[0], scene.up[1], scene.up[2]), scene.points.ptr<float>(),
                static_cast<int>(scene.points.shape()[0]), scene.enclosed, state.patches.ptr<float>(),
                photo_view(pixels), state.raw.ptr<uint8_t>(), state.clear.ptr<uint8_t>(), seal.ptr<uint8_t>(),
                backward_mask.ptr<uint8_t>(), labels.ptr<float>(), stream, scene.refine, optional(scene.coefficients),
                scene.degree, scene.prior ? &prior : nullptr, &geometry,
                covered.is_valid() ? covered.ptr<uint8_t>() : nullptr);
        }

        void sfm_sky_masks(BackendState& backend, const SkyCamera& camera, In coefficients, const int degree,
                           const SkyPrior& prior, const SkyResidual* residual, In photo, In valid, Out seal,
                           Out backward_mask, Out labels) {
            const auto stream = core::getCurrentCUDAStream();
            auto& state = native(backend);
            const SkyRender sky(camera, stream);
            const Tensor pixels = contiguous_on(photo, stream);
            const Tensor covered = valid.is_valid() ? contiguous_on(valid, stream) : Tensor{};
            bind_label_outputs(state, camera, seal, backward_mask, labels, stream);
            coefficients.sync_to_stream(stream);
            const ResidualView grid(residual, stream);
            kernels::launch_build_sfm_sky_masks(
                coefficients.ptr<float>(), degree, sky.view, native(prior, stream), photo_view(pixels),
                state.raw.ptr<uint8_t>(), state.clear.ptr<uint8_t>(), seal.ptr<uint8_t>(),
                backward_mask.ptr<uint8_t>(), labels.ptr<float>(), stream, grid.get(),
                covered.is_valid() ? covered.ptr<uint8_t>() : nullptr);
        }

        void sfm_ray_gradients(In labels, In alpha, Out grad_image, Out grad_alpha, Out error, const float repeat,
                               In support, const float carve_weight) {
            const auto stream = core::getCurrentCUDAStream();
            const Tensor targets = contiguous_on(labels, stream);
            const Tensor coverage = contiguous_on(alpha, stream);
            const Tensor weights = support.is_valid() ? contiguous_on(support, stream) : Tensor{};
            make_home(grad_image, stream);
            make_home(grad_alpha, stream);
            make_home(error, stream);
            kernels::launch_sfm_ray_gradients(
                targets.ptr<float>(), coverage.ptr<float>(), grad_image.ptr<float>(), grad_alpha.ptr<float>(),
                optional(error), static_cast<int>(targets.numel()), repeat, stream, optional(weights), carve_weight);
        }

        void bind_votes(const SkyVoteCounts& votes, const cudaStream_t stream) {
            make_home(votes.visible, stream);
            make_home(votes.sky, stream);
            make_home(votes.foreground, stream);
        }

        void vote_floaters(BackendState&, const SkyView& view, In means, In raw_opacity, In zone_flags, In core_mask,
                           const std::array<float, 3> capture_center, const float min_capture_radius,
                           const std::array<float, 3> up, const SkyVoteCounts& votes) {
            const auto stream = core::getCurrentCUDAStream();
            const SkyRender sky(view.camera, stream);
            view.camera_center.sync_to_stream(stream);
            means.sync_to_stream(stream);
            raw_opacity.sync_to_stream(stream);
            const Tensor seal = contiguous_on(view.seal_depth, stream);
            const Tensor foreground = contiguous_on(view.backward_mask, stream);
            const bool rendered = view.alpha.is_valid() && view.depth.is_valid();
            const Tensor alpha = rendered ? contiguous_on(view.alpha, stream) : Tensor{};
            const Tensor depth = rendered ? contiguous_on(view.depth, stream) : Tensor{};
            if (zone_flags.is_valid())
                zone_flags.sync_to_stream(stream);
            if (core_mask.is_valid())
                core_mask.sync_to_stream(stream);
            bind_votes(votes, stream);
            kernels::launch_accumulate_sky_floater_votes(
                means.ptr<float>(), raw_opacity.ptr<float>(),
                zone_flags.is_valid() ? zone_flags.ptr<uint8_t>() : nullptr,
                zone_flags.is_valid() ? static_cast<int>(zone_flags.numel()) : 0,
                core_mask.is_valid() ? core_mask.ptr<bool>() : nullptr,
                core_mask.is_valid() ? static_cast<int>(core_mask.numel()) : 0, means.shape()[0], sky.view,
                seal.ptr<float>(), foreground.ptr<uint8_t>(), optional(alpha), optional(depth),
                view.camera_center.ptr<float>(), capture_center.data(), min_capture_radius, up.data(),
                words(votes.visible), words(votes.sky), words(votes.foreground), stream);
        }

        void suppress_floaters(In means, In sh0, Out raw_opacity, const SkyVoteCountsIn& votes, In coefficients,
                               const int degree, const SkyResidual* residual, const std::array<float, 3> capture_center,
                               const int min_visible, const float min_sky_ratio, const float far_radius, Out killed) {
            const auto stream = core::getCurrentCUDAStream();
            for (const auto* tensor : {&means, &sh0, &coefficients, &votes.visible, &votes.sky, &votes.foreground})
                tensor->sync_to_stream(stream);
            make_home(raw_opacity, stream);
            make_home(killed, stream);
            const ResidualView grid(residual, stream);
            kernels::launch_suppress_sky_floaters(
                means.ptr<float>(), sh0.ptr<float>(), raw_opacity.ptr<float>(), words(votes.visible), words(votes.sky),
                words(votes.foreground), means.shape()[0], coefficients.ptr<float>(), degree, grid.get(),
                capture_center.data(), min_visible, min_sky_ratio, far_radius, killed.ptr<uint32_t>(), stream);
        }

        void vote_sfm_sky(BackendState&, const SkyView& view, In means, In raw_opacity, In coefficients,
                          const int degree, const SkyResidual* residual, In raw_render, In corrected_render, In photo,
                          In valid, const std::array<float, 3> up, const SkyVoteCounts& votes) {
            const auto stream = core::getCurrentCUDAStream();
            const SkyRender sky(view.camera, stream);
            view.camera_center.sync_to_stream(stream);
            coefficients.sync_to_stream(stream);
            const Tensor positions = contiguous_on(means, stream);
            const Tensor opacity = contiguous_on(raw_opacity, stream);
            const Tensor raw = contiguous_on(raw_render, stream);
            const Tensor corrected = contiguous_on(corrected_render, stream);
            const Tensor pixels = contiguous_on(photo, stream);
            const Tensor seal = contiguous_on(view.seal_depth, stream);
            const Tensor foreground = view.backward_mask.is_valid() ? contiguous_on(view.backward_mask, stream) : Tensor{};
            const Tensor covered = valid.is_valid() ? contiguous_on(valid, stream) : Tensor{};
            const Tensor alpha = contiguous_on(view.alpha, stream);
            const Tensor depth = contiguous_on(view.depth, stream);
            bind_votes(votes, stream);
            const ResidualView grid(residual, stream);
            kernels::launch_accumulate_sfm_sky_evidence(
                positions.ptr<float>(), opacity.ptr<float>(), positions.shape()[0], sky.view, coefficients.ptr<float>(),
                degree, grid.get(), raw.ptr<float>(), kernels::FloatImageView(corrected), photo_view(pixels),
                seal.ptr<float>(), foreground.is_valid() ? foreground.ptr<uint8_t>() : nullptr, optional(covered),
                alpha.ptr<float>(), depth.ptr<float>(), view.camera_center.ptr<float>(), up.data(),
                words(votes.visible), words(votes.sky), words(votes.foreground), stream);
        }

        void suppress_sfm_sky(Out raw_opacity, const SkyVoteCountsIn& votes, const int min_visible, const int min_sky,
                              const int min_sky_to_foreground, In frozen, Out killed) {
            const auto stream = core::getCurrentCUDAStream();
            for (const auto* tensor : {&votes.visible, &votes.sky, &votes.foreground})
                tensor->sync_to_stream(stream);
            const Tensor keep = frozen.is_valid() ? contiguous_on(frozen, stream) : Tensor{};
            make_home(raw_opacity, stream);
            make_home(killed, stream);
            kernels::launch_suppress_sfm_sky_redundant(
                raw_opacity.ptr<float>(), words(votes.visible), words(votes.sky), words(votes.foreground),
                raw_opacity.numel(), min_visible, min_sky, min_sky_to_foreground, killed.ptr<uint32_t>(), stream,
                keep.is_valid() ? keep.ptr<bool>() : nullptr, keep.is_valid() ? keep.numel() : 0);
        }

        const BackgroundOps kCudaBackgroundOps{
            .create = create,
            .render = render,
            .backward = backward,
            .step = step,
            .step_residual = step_residual,
            .bake_residual = bake_residual,
            .complete_sphere = complete_sphere,
            .sfm_ray_labels = sfm_ray_labels,
            .sfm_sky_masks = sfm_sky_masks,
            .sfm_ray_gradients = sfm_ray_gradients,
            .vote_floaters = vote_floaters,
            .suppress_floaters = suppress_floaters,
            .vote_sfm_sky = vote_sfm_sky,
            .suppress_sfm_sky = suppress_sfm_sky,
        };
    } // namespace

    const BackgroundOps& cuda_background_ops() {
        return kCudaBackgroundOps;
    }
} // namespace lfs::training
