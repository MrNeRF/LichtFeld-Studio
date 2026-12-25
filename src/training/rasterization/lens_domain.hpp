/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/camera_types.h"
#include "core/error.hpp"
#include "core/tensor.hpp"
#include "core/tensor_image.hpp"
#include "lfs/training/ops/background.hpp"
#include "lfs/training/ops/raster.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

// The calibrated lens a FastGS view is projected through, and the part of the image its rays reach.
namespace lfs::training {

    // Process-wide results that depend only on a camera calibration. Keys hold bit patterns, so
    // that a hit has exactly the inputs of the computation it replaces.
    template <std::size_t KeyWords, class Value, std::size_t MaxEntries = 4096>
    class CalibrationCache {
    public:
        using Key = std::array<std::uint32_t, KeyWords>;

        [[nodiscard]] std::optional<Value> find(const Key& key) {
            const std::lock_guard lock(mutex_);
            const auto it = values_.find(key);
            return it != values_.end() ? std::optional<Value>(it->second) : std::nullopt;
        }

        void store(const Key& key, const Value value) {
            const std::lock_guard lock(mutex_);
            if (values_.size() >= MaxEntries && !values_.contains(key))
                values_.clear();
            values_.insert_or_assign(key, value);
        }

        void clear() noexcept {
            decltype(values_) dropped; // Destroyed only after unlocking.
            const std::lock_guard lock(mutex_);
            dropped.swap(values_);
        }

    private:
        struct KeyHash {
            std::size_t operator()(const Key& key) const noexcept {
                std::uint64_t hash = 0;
                for (const std::uint32_t word : key) {
                    hash = (hash ^ word) * 0x9e3779b97f4a7c15ull;
                    hash ^= hash >> 32;
                }
                return static_cast<std::size_t>(hash);
            }
        };

        std::mutex mutex_;
        std::unordered_map<Key, Value, KeyHash> values_;
    };

    // An unrectified fisheye or thin-prism fisheye camera, or an unrectified pinhole whose OpenCV lens FastGS
    // projects, renders through its calibrated lens in both rasterizers; undistorted views and plain pinholes
    // through their pinhole intrinsics.
    [[nodiscard]] bool renders_through_calibrated_lens(const core::Camera& camera);

    // The lens FastGS projects the camera through, and the lens domain its rays, sky, supervision and evaluation
    // share: core::resolve_native_lens, its reason an error naming the camera.
    [[nodiscard]] std::expected<core::NativeLens, lfs::Error> resolve_fastgs_lens(const core::Camera& camera);

    // Bounds a DistortedPerspective lens to the camera's unprojected sensor perimeter plus a tight margin, so that
    // off-screen splats cannot enter the zone where the OpenCV polynomial blows up. Other lenses pass through.
    [[nodiscard]] core::NativeLens solve_distorted_perspective_render_domain(const core::Camera& camera,
                                                                             core::NativeLens lens);
    // The same with the clip box of the full sensor. Solved once per calibration.
    [[nodiscard]] core::NativeLens tighten_distorted_perspective_render_domain(const core::Camera& camera,
                                                                               core::NativeLens lens);

    [[nodiscard]] gpu_ops::FastNativeLens fast_native_lens(const core::NativeLens& lens);

    // Source-lens parameters of a resolved native lens at the camera's current intrinsics, for parent::unproject.
    [[nodiscard]] core::UndistortParams native_lens_params(const core::Camera& camera, const core::NativeLens& lens);

    // The rays of the camera's own image through a resolved native lens, without its pose.
    [[nodiscard]] gpu_ops::SkyCamera native_lens_camera(const core::Camera& camera, const core::NativeLens& lens);

    // Calibrated pixel validity [H, W] UInt8 of a resolved native lens at the camera's current size: 1 where the
    // pixel centre has a ray below the lens limit. Empty for a pinhole and on backends without native lenses.
    [[nodiscard]] core::Tensor native_lens_validity(const core::Camera& camera, const core::NativeLens& lens);

    // One render of a camera: the size of the whole image and the tile of it. A zero tile size is the whole image.
    struct RenderTile {
        int full_width = 0;
        int full_height = 0;
        int x = 0;
        int y = 0;
        int width = 0;
        int height = 0;
    };

    // native_lens_params in the pixels of a render: a scaled render has proportionally smaller intrinsics.
    [[nodiscard]] core::UndistortParams native_render_lens_params(const core::Camera& camera, const core::NativeLens& lens,
                                                                  const RenderTile& tile);

    // The same validity over the pixels of a render: resampled to the size of a scaled render, where a pixel is valid
    // only if every camera pixel under it is, then cropped to the tile. Empty for pinhole renders. Read-only: the
    // result can share its storage with later calls.
    [[nodiscard]] core::Tensor native_render_validity(const core::Camera& camera, const core::NativeLens& lens,
                                                      const RenderTile& tile,
                                                      core::DataType dtype = core::DataType::Float32);

    // Drops the shared validity masks of scaled renders, before the GPU goes away.
    void release_lens_domain_caches() noexcept;

} // namespace lfs::training
