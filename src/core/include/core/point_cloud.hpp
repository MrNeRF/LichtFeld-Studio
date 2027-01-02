/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lfs::core {
    // Unified point cloud structure using lfs::core::Tensor
    struct PointCloud {
        Tensor means;  // [N, 3] float32
        Tensor colors; // [N, 3] uint8 or float32

        // For Gaussian point clouds (optional, can be empty for basic point clouds)
        Tensor normals;      // [N, 3] float32
        Tensor reflectivity; // Optional [N] float32 normalized in [0, 1]
        // True when sibling validated surface_seeds.ply was already merged at load time,
        // allowing Step-0 volumetric TSDF gap-fill to skip redundant re-seeding.
        bool has_surface_seeds = false;
        // Populated only when a COLMAP sparse model mixes tracked multi-view landmarks
        // (track_count > 0) with untracked dense points (track_count == 0), so Step-0
        // volumetric TSDF and depth-anchor fitting can transactionally seed from clean
        // multi-view geometry without discarding the original cloud if TSDF skips or fails.
        std::shared_ptr<PointCloud> tracked_sfm_cloud;
        // PLY export may request the conventional zero normal columns without
        // materialising an [N,3] tensor. This is intentionally separate from
        // `normals`: callers that provide actual normals still take precedence.
        bool emit_zero_normals = false;
        Tensor sh0;      // [N, 3, 1] float32
        Tensor shN;      // [N, 3, (sh_degree+1)^2-1] float32
        Tensor opacity;  // [N, 1] float32
        Tensor scaling;  // [N, 3] float32
        Tensor rotation; // [N, 4] float32

        // Optional immutable-streaming generation used by the visualizer's
        // merged point-cloud render cache and scene bounds cache. Zero keeps
        // the mutable behavior (always refreshed); file loaders and publishers
        // set non-zero revisions to enable caching.
        uint64_t render_cache_revision = 0;
        // Tracks geometry-only mutations separately from color-only updates (such as
        // live scan-wavefront ticks or one-shot loop-closure dimming) so downstream
        // renderers skip redundant position buffer copies/uploads when means did not change.
        uint64_t positions_revision = 0;
        // Hints the Vulkan point-cloud renderer to stay in linear streaming mode
        // while live streaming/wavefront color ticks are active so >=131k-point clouds
        // never re-chunk spatially or trigger full position re-uploads on color updates.
        bool prefer_linear_streaming = false;

        [[nodiscard]] uint64_t effectivePositionsRevision() const noexcept {
            return positions_revision != 0 ? positions_revision : render_cache_revision;
        }

        // Ring history of dirty-tail updates for streaming publishers. Consumers
        // holding a cached revision matching an unbroken suffix of this history
        // (and matching tensor pointers) only need to re-copy [min_begin .. N).
        struct RenderDirtyRecord {
            uint64_t revision = 0;
            size_t begin = 0;
        };
        static constexpr size_t kRenderDirtyHistorySize = 8;
        std::array<RenderDirtyRecord, kRenderDirtyHistorySize> render_dirty_history{};
        uint8_t render_dirty_history_len = 0;
        uint8_t render_dirty_history_head = 0;

        void recordRenderDirtyRange(const uint64_t new_revision, const size_t dirty_begin) noexcept {
            const uint64_t prev_pos = effectivePositionsRevision();
            render_cache_revision = new_revision;
            if (dirty_begin == 0) {
                positions_revision = std::max(prev_pos + 1, new_revision);
                render_dirty_history_len = 0;
                render_dirty_history_head = 0;
                return;
            }
            positions_revision = prev_pos != 0 ? prev_pos + 1 : new_revision;
            render_dirty_history[render_dirty_history_head] = {new_revision, dirty_begin};
            render_dirty_history_head = static_cast<uint8_t>((render_dirty_history_head + 1) % kRenderDirtyHistorySize);
            if (render_dirty_history_len < kRenderDirtyHistorySize)
                ++render_dirty_history_len;
        }

        void recordRenderColorDirtyRange(const uint64_t new_revision, const size_t dirty_begin) noexcept {
            if (positions_revision == 0)
                positions_revision = render_cache_revision;
            render_cache_revision = new_revision;
            if (dirty_begin == 0) {
                render_dirty_history_len = 0;
                render_dirty_history_head = 0;
                return;
            }
            render_dirty_history[render_dirty_history_head] = {new_revision, dirty_begin};
            render_dirty_history_head = static_cast<uint8_t>((render_dirty_history_head + 1) % kRenderDirtyHistorySize);
            if (render_dirty_history_len < kRenderDirtyHistorySize)
                ++render_dirty_history_len;
        }

        [[nodiscard]] std::optional<size_t> dirtyBeginSince(const uint64_t cached_revision) const noexcept {
            if (cached_revision == 0 || render_cache_revision <= cached_revision)
                return std::nullopt;
            const uint64_t steps = render_cache_revision - cached_revision;
            if (steps > render_dirty_history_len)
                return std::nullopt;
            size_t min_begin = std::numeric_limits<size_t>::max();
            uint64_t expected_rev = render_cache_revision;
            for (uint64_t s = 0; s < steps; ++s) {
                const size_t idx =
                    (render_dirty_history_head + kRenderDirtyHistorySize - 1 - static_cast<size_t>(s)) %
                    kRenderDirtyHistorySize;
                const auto& rec = render_dirty_history[idx];
                if (rec.revision != expected_rev)
                    return std::nullopt;
                min_begin = std::min(min_begin, rec.begin);
                --expected_rev;
            }
            return min_begin;
        }

        // Metadata
        std::vector<std::string> attribute_names;

        // Constructor for basic point cloud (means + colors only)
        PointCloud(Tensor pos, Tensor col)
            : means(std::move(pos)),
              colors(std::move(col)) {}

        // Default constructor
        PointCloud() = default;

        // Check if this is a Gaussian point cloud (has additional attributes)
        bool is_gaussian() const {
            return sh0.is_valid() && sh0.numel() > 0;
        }

        // Get number of points
        int64_t size() const {
            return means.is_valid() && means.numel() > 0 ? means.shape()[0] : 0;
        }

        // Move to device
        PointCloud to(Device device) const {
            PointCloud pc;
            pc.means = means.is_valid() ? means.to(device) : means;
            pc.colors = colors.is_valid() ? colors.to(device) : colors;
            pc.normals = normals.is_valid() ? normals.to(device) : normals;
            pc.reflectivity = reflectivity.is_valid() ? reflectivity.to(device) : reflectivity;
            pc.emit_zero_normals = emit_zero_normals;
            pc.sh0 = sh0.is_valid() ? sh0.to(device) : sh0;
            pc.shN = shN.is_valid() ? shN.to(device) : shN;
            pc.opacity = opacity.is_valid() ? opacity.to(device) : opacity;
            pc.scaling = scaling.is_valid() ? scaling.to(device) : scaling;
            pc.rotation = rotation.is_valid() ? rotation.to(device) : rotation;
            pc.render_cache_revision = render_cache_revision;
            pc.positions_revision = positions_revision;
            pc.prefer_linear_streaming = prefer_linear_streaming;
            pc.render_dirty_history = render_dirty_history;
            pc.render_dirty_history_len = render_dirty_history_len;
            pc.render_dirty_history_head = render_dirty_history_head;
            pc.attribute_names = attribute_names;
            return pc;
        }

        PointCloud cpu() const { return to(Device::CPU); }
        PointCloud cuda() const { return to(Device::CUDA); }

        PointCloud select_rows(const Tensor& selector) const {
            PointCloud pc;
            const auto sel = (means.is_valid() && selector.device() != means.device())
                                 ? selector.to(means.device())
                                 : selector;
            const bool is_mask = sel.dtype() == DataType::Bool || sel.dtype() == DataType::UInt8;
            const auto pick = [&](const Tensor& t) -> Tensor {
                if (!t.is_valid())
                    return t;
                return is_mask ? static_cast<Tensor>(t[sel]) : t.index_select(0, sel);
            };
            pc.means = pick(means);
            pc.colors = pick(colors);
            pc.normals = pick(normals);
            pc.reflectivity = pick(reflectivity);
            pc.emit_zero_normals = emit_zero_normals;
            pc.sh0 = pick(sh0);
            pc.shN = pick(shN);
            pc.opacity = pick(opacity);
            pc.scaling = pick(scaling);
            pc.rotation = pick(rotation);
            pc.attribute_names = attribute_names;
            return pc;
        }

        // Convert colors to float [0,1] if they're uint8
        void normalize_colors() {
            if (colors.is_valid() && colors.numel() > 0 && colors.dtype() == DataType::UInt8) {
                colors = colors.to(DataType::Float32) / 255.0f;
            }
        }
    };
} // namespace lfs::core
