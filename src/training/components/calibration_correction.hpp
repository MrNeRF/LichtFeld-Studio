// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "core/camera_types.h"
#include "core/tensor.hpp"
#include "core/tensor_image.hpp"

#include "lfs/training/ops/extensions.hpp"

namespace lfs::training {
    class CalibrationCorrection {
    public:
        static constexpr int grid = 9;
        explicit CalibrationCorrection(int slots);
        core::Tensor& field() { return field_; }
        const core::Tensor& field() const { return field_; }

        // Pixels per radian of the photograph: its focal lengths, or for an equirectangular panorama its angular
        // rate (width / 2 pi per radian of longitude, height / pi per radian of latitude), which also continues
        // across the left and right edge.
        struct Lens {
            float fx, fy;
            bool wrap;
        };
        static Lens lens(core::CameraModelType model, float fx, float fy, int width, int height);

        // A photograph with alpha: foreground and alpha are warped, then composited over `background`, a [3] colour or
        // a [3, H, W] image read at the destination pixel, so the background is not shifted with the photograph.
        // `stable`, when given, receives the full photograph composited the same way over the [3] colour
        // `stable_background`.
        struct Composite {
            const core::Tensor *alpha, *background, *stable_background;
            core::Tensor* stable;
        };

        // The source maps cover the full photograph. Outputs cover the render tile. `view` is the lens a wide
        // photograph was resampled out of; its field then lives on the source sensor.
        core::Tensor warp(int slot, float fx, float fy, int x, int y, const core::Tensor& photo,
                          const core::Tensor& render, core::Tensor& mask, core::Tensor& structure,
                          core::Tensor& edge, bool first_tile = true, const Composite* composite = nullptr,
                          bool wrap = false, const core::UndistortParams* view = nullptr);
        // The gradient contains both image terms when appearance and geometry are decoupled. `margin` is the loss's
        // valid padding: pixels that close to the tile's edge have no loss term of their own and add no curvature.
        // `gpu_values`, Float32 [1], replaces `values` where the loss kept its denominator on the GPU.
        void accumulate(const core::Tensor& render, const core::Tensor& gradient, const core::Tensor& weight,
                        float values, int margin = 0, const core::Tensor& gpu_values = {});
        // Clears a gradient of the last warped tile where the sample falls outside the photograph: the target there
        // is the render itself, and no loss term may push it.
        void clear_outside(core::Tensor& gradient) const;
        // 2D UInt8 [H, W] validity mask of the last warped tile (1 inside the photograph, 0 outside).
        const core::Tensor& validity() const;
        // A depth ([H, W]) or unit normal ([3, H, W]) prior of the last warped photograph, at the prior's own
        // resolution, read through the field: bilinear over the valid taps, renormalised, and invalid (zero) where
        // no tap is valid or the sample falls outside.
        core::Tensor follow(const core::Tensor& prior, bool normal) const;
        void update();
        // A report before the start step would only show the zero field.
        static bool report_due(int iteration, int total_iterations, int start_iteration);
        void report(int iteration) const;

        // The returned image and displacement grid are in the photograph's scoring coordinates. The fit uses the
        // training grid and solver with full steps, so it corrects what training can correct, not more.
        static core::Tensor align_for_scoring(const core::Tensor& render, const core::Tensor& photo,
                                              const core::Tensor& mask, core::Tensor& displacement, core::Tensor* raw = nullptr);

        using Tile = gpu_ops::CalibrationTile;

    private:
        // The share of each solved step an update takes: half in training, the full step in the scoring alignment, which
        // runs a fixed number of iterations.
        static constexpr float training_step = .5f, scoring_step = 1.f;
        CalibrationCorrection(int slots, float step);
        core::Tensor sample_image(int slot, float sx, float sy, int x, int y, const core::Tensor& source,
                                  const core::Tensor& fallback, core::Tensor& mask, core::Tensor& structure,
                                  core::Tensor& edge, bool first_tile, const Composite* composite = nullptr,
                                  bool wrap = false, const core::UndistortParams* view = nullptr);
        [[nodiscard]] int chunks() const;
        const gpu_ops::CalibrationOps* ops_;
        const gpu_ops::CalibrationLensOps* lens_ops_ = nullptr;
        Tile tile_{};
        int slot_ = 0;
        bool first_tile_ = true;
        float step_;
        core::Tensor field_, image_, mask_, structure_, edge_, partials_;
        mutable core::Tensor validity_;
        gpu_ops::CalibrationLens lens_{};
    };
} // namespace lfs::training
