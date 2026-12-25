/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/gpu_backend_fwd.hpp"
#include "core/tensor_image.hpp"
#include "lfs/training/face_weights.hpp"
#include "lfs/training/fastgs_phase_memory.hpp"
#include "lfs/training/ops/appearance.hpp"
#include "lfs/training/ops/background.hpp"
#include "lfs/training/ops/calibration.hpp"
#include "lfs/training/ops/lidar.hpp"
#include "lfs/training/ops/raster.hpp"

#include <array>
#include <span>

// Entry points beside the per-family tables. A backend without them returns none, and callers then take the
// family table's path.
namespace lfs::gpu_ops {

    // The chart of a photograph resampled out of a wider source lens. Its control field lives on the source sensor.
    struct CalibrationLens {
        core::UndistortParams view{}; // view.view == 0: the photograph is its own sensor
        float limit = 0.f;            // core::fisheye_radial_limit of the source lens
    };

    // CalibrationOps on such charts. `validity` is UInt8 [H, W], 1 where the last sample fell inside the photograph.
    struct CalibrationLensOps {
        void (*sample)(const CalibrationTile&, const CalibrationLens&, In field, int slot, In photo, In render,
                       Out output, Out validity, const CalibrationMaps&) = nullptr;
        // Mapped tiles need chunks == 1. An invalid `validity` counts every pixel the field reaches.
        void (*accumulate)(const CalibrationTile&, const CalibrationLens&, In field, int slot, In image, In render,
                           In grad, In weight, In validity, float values, In gpu_values, int margin, int chunks, bool first,
                           Out partials) = nullptr;
        void (*update)(const CalibrationTile&, const CalibrationLens&, Out field, int slot, In partials, int chunks,
                       float step) = nullptr;
        // Clears the gradient ([H, W] or [3, H, W]) where validity is 0.
        void (*clear_outside)(In validity, Out gradient) = nullptr;
        void (*follow)(const CalibrationTile&, const CalibrationLens&, In field, int slot, In prior, Out output,
                       int channels) = nullptr;
    };

    using training::FaceImage;
    using training::FaceWeights;
    using training::SourceImage;

    // MortonOps::permutation sorting in memory the caller already holds.
    struct MortonSortOps {
        size_t (*scratch_bytes)(size_t rows) = nullptr;
        // scratch is UInt8 [>= scratch_bytes(rows)].
        Tensor (*permutation)(In means, In scratch) = nullptr;
    };

    // Limits on the shapes of splats, as separate passes; a null one runs on tensor operations. Masks are optional
    // Bool [n]; a row past the end of one is not marked. Rows that are not finite are left alone, except by
    // sanitize_rotations.
    struct SplatShapeOps {
        // Shortest axis <= middle axis * max_flatness, but not below exp(min_log_scale). `only` keeps to its rows.
        void (*flatten)(Out log_scales, In frozen, In only, float max_flatness, float min_log_scale) = nullptr;
        // Also drops from the first moments of log_scales what points past a limit that was applied. Moments with
        // bits == 32 are Float32 [N, 3] in `packed`.
        void (*clamp)(Out log_scales, In frozen, const ShapeClamp&, const LidarMoments&) = nullptr;
        // Identity for rows without a direction, and unit length for those far from it.
        void (*sanitize_rotations)(Out rotations, In frozen, In deleted) = nullptr;
    };

    // Pixel rays of the calibrated lenses that are projected without undistorting their images.
    struct LensOps {
        // UInt8 [H, W], 1 where the pixel centre has a ray below the limit. The camera's pose is not read. The
        // result shares its storage with other calls, so it is read-only.
        Tensor (*validity)(const SkyCamera&) = nullptr;
        // Camera-space rays [h, w, 3] of the pixels from (x, y) on, scaled to unit z, or to unit length where the
        // lens is a fisheye; not finite beyond the limit.
        void (*rays)(const core::UndistortParams& lens, float limit, int x, int y, Out rays) = nullptr;
        // The unit ray of one point of the source sensor, on the host; false beyond the limit.
        bool (*unproject)(const core::UndistortParams& lens, float limit, float x, float y,
                          std::array<float, 3>& ray) = nullptr;

        // The pinhole faces one wide photograph is split into. The faces of one photograph share its lens.
        FaceWeights (*face_weights)(std::span<const core::UndistortParams> faces, int index, float domain_area,
                                    int x, int y, int width, int height) = nullptr;
        // Sum of all face measures, read back.
        float (*faces_area)(std::span<const core::UndistortParams> faces) = nullptr;
        // Puts the renders of the faces back together on the photograph's own sensor.
        SourceImage (*stitch_faces)(std::span<const FaceImage> images, In evaluation_mask) = nullptr;
        // Drops cached rays and validity masks, which are computed again on demand.
        void (*release_caches)() = nullptr;
    };

} // namespace lfs::gpu_ops

namespace lfs::training {

    struct TrainingOpExtensions {
        core::GpuBackend backend;
        const gpu_ops::CalibrationLensOps* calibration_lens = nullptr;
        const gpu_ops::LensOps* lens = nullptr;
        const gpu_ops::AppearanceOps* appearance = nullptr;
        const gpu_ops::MortonSortOps* morton_sort = nullptr;
        const gpu_ops::SplatShapeOps* splat_shape = nullptr;
        // Arena use of the last successful FastRasterOps::backward, for the splat budget. No rows before one.
        FastGSPhaseMemory (*fast_phase_memory)(const gpu_ops::FastSaved&) = nullptr;
        // Hands the pool the blocks cached for per-step images. Does not wait for the GPU.
        void (*release_frame_blocks)() = nullptr;
        // While a run trains, its memory pool keeps freed blocks within a smaller budget.
        void (*set_pool_training_budget)(bool active) = nullptr;
        // Whether an earlier error lost the GPU for the rest of the process.
        bool (*device_lost)() noexcept = nullptr;
        // Mean distance [N] of each Float32 [N, 3] point to its three nearest neighbors.
        core::Tensor (*mean_neighbor_distances)(const core::Tensor& points) = nullptr;
        // Growth passes accept a densification row [N] of accumulated error alone, without the weights above it.
        bool error_only_densification = false;
    };

    [[nodiscard]] const TrainingOpExtensions& training_op_extensions(core::GpuBackend backend);

    // Only with a Vulkan build.
    [[nodiscard]] const gpu_ops::SplatShapeOps& vulkan_splat_shape_ops();

    // Null without a CUDA build.
    [[nodiscard]] const TrainingOpExtensions* cuda_training_op_extensions();

} // namespace lfs::training
