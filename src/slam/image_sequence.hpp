/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lfs::slam {

    struct ImageSequenceTrack {
        std::string name;
        std::filesystem::path directory;
        std::vector<std::filesystem::path> image_paths;
        std::vector<std::filesystem::path> mask_paths; // Aligned 1:1 with image_paths; empty if no mask.
        int width = 0;
        int height = 0;
        bool has_masks = false;
    };

    struct ImageSequenceInfo {
        std::filesystem::path root;
        std::vector<ImageSequenceTrack> tracks; // 1 for monocular, 2 for synchronized dual-camera rig.
        size_t frame_count = 0;

        [[nodiscard]] bool isDual() const { return tracks.size() == 2; }
        [[nodiscard]] bool hasMasks() const {
            for (const auto& t : tracks)
                if (t.has_masks)
                    return true;
            return false;
        }
    };

    // Fast non-throwing check for whether a directory looks like a mono or dual-camera image sequence.
    [[nodiscard]] bool isImageSequenceDirectory(const std::filesystem::path& path);

    // Discovers a monocular or synchronized dual-camera image sequence (and optional masks) under root.
    // Throws std::invalid_argument / std::runtime_error if root is not a valid image sequence.
    [[nodiscard]] ImageSequenceInfo discoverImageSequence(const std::filesystem::path& root);

    // Separable O(H*W) box erosion on an [H, W] CPU uint8 binary mask (nonzero = valid, 0 = masked out).
    // Returns an immutable unpinned CPU uint8 [H, W] tensor with values 0 or 255.
    [[nodiscard]] core::Tensor erodeBinaryMaskU8(const core::Tensor& mask, int radius);

    // Exact point-wise equivalent of erodeBinaryMaskU8(mask, radius)[y, x] != 0.
    // Avoids full-frame erosion work when testing only a few thousand detected keypoints.
    [[nodiscard]] inline bool maskSquareClear(const uint8_t* mask, int w, int h, int x, int y, int radius) noexcept {
        if (!mask || x < 0 || y < 0 || x >= w || y >= h)
            return false;
        const int x0 = std::max(0, x - radius);
        const int x1 = std::min(w - 1, x + radius);
        const int y0 = std::max(0, y - radius);
        const int y1 = std::min(h - 1, y + radius);
        for (int yy = y0; yy <= y1; ++yy) {
            const uint8_t* row = mask + static_cast<size_t>(yy) * static_cast<size_t>(w);
            for (int xx = x0; xx <= x1; ++xx) {
                if (row[xx] == 0)
                    return false;
            }
        }
        return true;
    }

    // Loads binary masks (H x W uint8 CPU, 255 = valid, 0 = masked) with exact compressed-byte
    // deduplication so static per-frame mask files decode once and share one immutable Tensor.
    class CachedMaskLoader {
    public:
        [[nodiscard]] core::Tensor load(const std::filesystem::path& path, int target_width, int target_height);
        void reset();

    private:
        std::filesystem::path last_path_;
        std::vector<uint8_t> last_file_bytes_;
        int last_width_ = 0;
        int last_height_ = 0;
        core::Tensor last_tensor_;
    };

} // namespace lfs::slam
