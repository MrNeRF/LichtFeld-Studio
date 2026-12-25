/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/gpu_backend_fwd.hpp"
#include "core/shared_image_ops.hpp"
#include "lfs/training/ops/adam.hpp"
#include "lfs/training/ops/background.hpp"
#include "lfs/training/ops/bilateral.hpp"
#include "lfs/training/ops/blob.hpp"
#include "lfs/training/ops/calibration.hpp"
#include "lfs/training/ops/extra_loss.hpp"
#include "lfs/training/ops/geometry.hpp"
#include "lfs/training/ops/gsplat.hpp"
#include "lfs/training/ops/lidar.hpp"
#include "lfs/training/ops/loss.hpp"
#include "lfs/training/ops/lpips.hpp"
#include "lfs/training/ops/masks.hpp"
#include "lfs/training/ops/mcmc.hpp"
#include "lfs/training/ops/morton.hpp"
#include "lfs/training/ops/mrnf.hpp"
#include "lfs/training/ops/popspa.hpp"
#include "lfs/training/ops/pose.hpp"
#include "lfs/training/ops/ppisp.hpp"
#include "lfs/training/ops/raster.hpp"
#include "lfs/training/ops/refine.hpp"
#include "lfs/training/ops/session.hpp"
#include "lfs/training/ops/sh.hpp"
#include "lfs/training/ops/structure.hpp"
#include "lfs/training/ops/temporal.hpp"
#include "lfs/training/ops/training_image.hpp"

#include <bitset>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::core::param {
    struct TrainingParameters;
}

namespace lfs::training {

    namespace ops = lfs::gpu_ops;

    struct TrainingOps {
        core::GpuBackend backend = core::GpuBackend::CUDA;
        const ops::CalibrationOps* calibration = nullptr;
        const ops::PoseOps* pose = nullptr;
        const ops::PhotometricOps* photometric = nullptr;
        const ops::AdamOps* adam = nullptr;
        const ops::McmcOps* mcmc = nullptr;
        const ops::MrnfOps* mrnf = nullptr;
        const ops::GeometryLossOps* geometry = nullptr;
        const ops::FastRasterOps* fast = nullptr;
        const ops::MortonOps* morton = nullptr;
        const ops::MaskOps* masks = nullptr;
        const ops::ExtraLossOps* extra_loss = nullptr;
        const ops::BilateralOps* bilateral = nullptr;
        const ops::TrainingImageOps* training_image = nullptr;
        const ops::ShOps* sh = nullptr;
        const ops::PPISPOps* ppisp = nullptr;
        const ops::ControllerOps* controller = nullptr;
        const ops::GsplatRasterOps* gsplat = nullptr;
        const ops::RefineOps* refine = nullptr;
        const ops::SessionOps* session = nullptr;
        const ops::SharedImageOps* shared_image = nullptr;
        const ops::LpipsOps* lpips = nullptr;
        const ops::StructureOps* structure = nullptr;
        const ops::BlobOps* blob = nullptr;
        const ops::PopspaOps* popspa = nullptr;
        const ops::BackgroundOps* background = nullptr;
        const ops::LidarOps* lidar = nullptr;
        const ops::TemporalOps* temporal = nullptr;
    };

    enum class Family {
        Session,
        Fast,
        Gsplat,
        Photometric,
        Geometry,
        Masks,
        ExtraLoss,
        Adam,
        Mcmc,
        Mrnf,
        Refine,
        Bilateral,
        PPISP,
        Controller,
        Morton,
        Sh,
        TrainingImage,
        SharedImage,
        Lpips,
        Blob,
        Structure,
        Popspa,
        Background,
        Lidar,
        Temporal,
        Count
    };

    using FamilySet = std::bitset<static_cast<size_t>(Family::Count)>;

    const TrainingOps& training_ops(core::GpuBackend backend);

    // Throws the missing-family message when this backend has no Sh table.
    const ops::ShOps& training_sh_ops();
    const ops::SessionOps& training_session_ops();
    const ops::MortonOps& training_morton_ops();

    // Called after configuration defaults and input-dependent options are resolved.
    // input_dependencies covers the selected loader and preprocessing path.
    FamilySet required_training_families(
        const core::param::TrainingParameters& resolved,
        FamilySet input_dependencies);

    // Image conversion used by every training loader.
    FamilySet training_loader_dependencies(const core::param::TrainingParameters& resolved);

    std::vector<std::string_view> missing_training_families(
        const TrainingOps& ops, FamilySet required);

    std::string_view training_family_name(Family family);

    std::string training_unavailable_message(
        core::GpuBackend backend, const std::vector<std::string_view>& missing);

    // Empty when the cached table can run this configuration.
    std::optional<std::string> unavailable_training_reason(
        const core::param::TrainingParameters& resolved,
        core::GpuBackend backend,
        FamilySet input_dependencies);

    // Empty when this one family is present on the backend's table.
    std::optional<std::string> unavailable_training_family(
        core::GpuBackend backend, Family family);

} // namespace lfs::training
