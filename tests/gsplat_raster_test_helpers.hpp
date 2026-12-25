/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "cuda_backend_test.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat_rasterizer_cuda.hpp"
#include <expected>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace lfs::test {
    struct GsplatTestContext : training::GsplatRasterizeContext {
        gpu_ops::GsplatSaved* saved = nullptr;
        void release() { training::cuda_gsplat_ops().release(*saved); }
    };

    // cuda_gsplat_ops, with GsplatParams::surface_depth set on request: gsplat_render has no argument for it.
    inline const gpu_ops::GsplatRasterOps& gsplat_test_ops(const bool surface_depth) {
        static const gpu_ops::GsplatRasterOps with_surface_depth = [] {
            auto ops = training::cuda_gsplat_ops();
            ops.forward = [](gpu_ops::GsplatSaved& saved, const gpu_ops::SplatInputs& splats, const core::Tensor& view,
                             const core::Tensor& radial, const core::Tensor& tangential, const core::Tensor& bg_color,
                             const core::Tensor& bg_image, const gpu_ops::GsplatParams& params,
                             const gpu_ops::RenderOutputs& outputs) {
                auto surface = params;
                surface.surface_depth = true;
                return training::cuda_gsplat_ops().forward(saved, splats, view, radial, tangential, bg_color, bg_image,
                                                           surface, outputs);
            };
            return ops;
        }();
        return surface_depth ? with_surface_depth : training::cuda_gsplat_ops();
    }

    // Test camera binding; the fixture retains its renderer between forwards.
    class GsplatTestRenderer {
    public:
        gpu_ops::GsplatSaved gsplat_saved;
        // Scratch of the tests that call the launchers themselves.
        gsplat_lfs::Workspace workspace;

        std::expected<std::pair<training::RenderOutput, GsplatTestContext>, std::string>
        gsplat_rasterize_forward(core::Camera& camera, core::SplatData& model, core::Tensor& bg,
                                 int x = 0, int y = 0, int w = 0, int h = 0, float scale = 1.f,
                                 bool aa = false, training::GsplatRenderMode mode = training::GsplatRenderMode::RGB,
                                 bool = false, const core::Tensor& bg_image = {}, bool surface_depth = false) {
            const auto& ops = gsplat_test_ops(surface_depth);
            if (!gsplat_saved.backend)
                gsplat_saved.backend = ops.create();
            training::RenderOutput output;
            const auto result = training::gsplat_render(ops, gsplat_saved, camera, model, bg,
                                                        x, y, w, h, scale, aa, mode, bg_image, output);
            if (result.code != gpu_ops::RasterResult::Code::Success)
                return std::unexpected(std::string(result.message));
            GsplatTestContext ctx;
            static_cast<training::GsplatRasterizeContext&>(ctx) = training::cuda_gsplat_frame(gsplat_saved);
            ctx.saved = &gsplat_saved;
            return std::pair{std::move(output), std::move(ctx)};
        }

        // An armed optimizer (arm_fused_shN_step) gets its SH-rest step back instead of a gradient, as in the
        // trainer: pass it to AdamOptimizer::step_shN_from_color_grad before the next backward.
        std::optional<gpu_ops::ShColorGradient> gsplat_rasterize_backward(GsplatTestContext& ctx, const core::Tensor& image,
                                                                          const core::Tensor& alpha, core::SplatData& model, training::AdamOptimizer& optimizer,
                                                                          const core::Tensor& error = {}, const core::Tensor& edge = {}, core::Tensor scores = {},
                                                                          const core::Tensor& depth = {}, const core::Tensor& normal = {}, float flatten_weight = 0.f,
                                                                          bool value_only_geometry_grad = false, bool discard_shN_grad = false) {
            core::Tensor unused;
            const bool renders_color = ctx.render_mode != training::GsplatRenderMode::D &&
                                       ctx.render_mode != training::GsplatRenderMode::ED;
            std::optional<gpu_ops::ShColorGradient> shN_step;
            if (!discard_shN_grad && renders_color && optimizer.begin_fused_shN_step(model, ctx.sh_degree))
                shN_step.emplace();
            auto gradients = training::gsplat_gradients(optimizer, depth, normal, flatten_weight);
            gradients.value_only_geometry_grad = value_only_geometry_grad;
            gradients.sh_color_gradient = shN_step ? &*shN_step : nullptr;
            gradients.discard_sh_rest = discard_shN_grad;
            training::cuda_gsplat_ops().backward(*ctx.saved, image, alpha, gradients,
                                                 model._densification_info, error, edge, scores,
                                                 optimizer.collect_projected_screen_share() ? model._max_screen_share : unused);
            return shN_step;
        }

        training::RenderOutput gsplat_rasterize(const core::Camera& camera, core::SplatData& model,
                                                core::Tensor& bg, float scale = 1.f, bool aa = false,
                                                training::GsplatRenderMode mode = training::GsplatRenderMode::RGB, bool = false,
                                                const core::Tensor& bg_image = {}, bool surface_depth = false) {
            const auto& ops = gsplat_test_ops(surface_depth);
            if (!gsplat_saved.backend)
                gsplat_saved.backend = ops.create();
            training::RenderOutput output;
            const auto result = training::gsplat_render(ops, gsplat_saved, camera, model, bg,
                                                        0, 0, 0, 0, scale, aa, mode, bg_image, output);
            if (result.code != gpu_ops::RasterResult::Code::Success)
                throw std::runtime_error(std::string(result.message));
            ops.release(gsplat_saved);
            return output;
        }

        // Adds the removal energy of the live forward frame.
        void accumulate_pop_scores(const core::Tensor& bg, const core::Tensor& bg_image, core::Tensor& scores) {
            training::cuda_gsplat_ops().pop_scores(gsplat_saved, bg, bg_image, scores);
        }

        // The live forward frame itself; the test context is a copy of it.
        training::GsplatRasterizeContext& frame() {
            return const_cast<training::GsplatRasterizeContext&>(training::cuda_gsplat_frame(gsplat_saved));
        }

        bool release_gsplat_caches() {
            const auto& ops = training::cuda_gsplat_ops();
            ops.release(gsplat_saved);
            return ops.release_caches(gsplat_saved);
        }
    };

    class GsplatBackendTest : public CudaBackendTest, public GsplatTestRenderer {};
} // namespace lfs::test
