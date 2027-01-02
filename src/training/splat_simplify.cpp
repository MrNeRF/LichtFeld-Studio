/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "splat_simplify.hpp"
#include "core/cuda/memory_arena.hpp"
#include "rasterization/fast_rasterizer.hpp"

namespace lfs::training {
    namespace {
        lfs::Error simplify_error(std::string message, lfs::ErrorCode code = lfs::ErrorCode::InvalidArgument) {
            return lfs::make_error({.code = code, .domain = lfs::ErrorDomain::Rendering, .user_message = std::move(message), .detection = LFS_SOURCE_SITE_CURRENT()});
        }
    } // namespace

    lfs::Result<std::unique_ptr<core::SplatData>> simplify_model(
        core::SplatData& model, const core::SplatSimplifyOptions& options,
        std::span<const std::shared_ptr<core::Camera>> views,
        core::SplatSimplifyProgressCallback progress) try {
        auto reduce = [&](std::span<const double> weights) -> lfs::Result<std::unique_ptr<core::SplatData>> {
            auto result = core::simplify_splats(model, options, [&](float fraction, const std::string& stage) { return !progress || progress(weights.empty() ? fraction : 0.5f + 0.5f * fraction, stage); }, weights);
            if (!result)
                return simplify_error(result.error(), result.error() == "Cancelled" ? lfs::ErrorCode::Cancelled : lfs::ErrorCode::InvalidArgument);
            return std::move(*result);
        };
        if (options.method == core::SplatSimplifyMethod::Voxel)
            return reduce({});
        if (model.temporal_time_range || model.temporal_rows || model.playback_timeline)
            return simplify_error("SPARSE requires a static model");
        if (!core::simplify_requires_views(static_cast<int>(model.visible_count()), options))
            return reduce({});
        if (views.empty())
            return simplify_error("SPARSE requires aligned pinhole cameras for this target. Supply --simplify-cameras or choose sparse-merge.");
        for (const auto& camera : views) {
            if (!camera || !core::valid_sparse_view(*camera))
                return simplify_error("SPARSE requires supported global-shutter pinhole cameras");
        }
        if (model.has_deleted_mask())
            model.apply_deleted();
        // The viewport can share the rasterizer arena with the worker.
        const core::RasterizerMemoryArena::ScopedBeginFrameTimeout arena_timeout(2000);
        auto scores = core::Tensor::zeros({model.size(), sizeof(double)}, core::Device::CUDA, core::DataType::UInt8);
        auto background = core::Tensor::zeros({3}, core::Device::CUDA);
        for (size_t i = 0; i < views.size(); ++i) {
            if (progress && !progress(0.5f * float(i) / float(views.size()), "SPARSE"))
                return simplify_error("Cancelled", lfs::ErrorCode::Cancelled);
            auto rendered = fast_rasterize_forward(*views[i], model, background, 0, 0, 0, 0, false, {}, false, false, 1.0f, false);
            if (!rendered)
                return std::move(rendered).error();
            auto result = fast_accumulate_visibility(rendered->second, scores);
            rendered->second.release_forward_context();
            if (!result)
                return std::move(result).error();
        }
        const auto host = scores.cpu();
        const std::span<const double> weights{reinterpret_cast<const double*>(host.data_ptr()), model.size()};
        return reduce(weights);
    } catch (const std::exception& e) {
        return lfs::make_error({.code = lfs::ErrorCode::Internal, .domain = lfs::ErrorDomain::Rendering, .user_message = e.what(), .detection = LFS_SOURCE_SITE_CURRENT()});
    }
} // namespace lfs::training
