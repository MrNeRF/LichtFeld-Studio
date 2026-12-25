/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace lfs::io::video {

    // One lattice point, padded so that both CPU and CUDA load it with a single aligned read.
    struct alignas(16) CubeLutSample {
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        float padding = 0.0f;
    };

    // Immutable 3D LUT. Consumers share one payload, so editing the source file while a
    // recording is being processed cannot change its colors.
    class LFS_MEDIA_API CubeLut {
    public:
        static constexpr int kMinSize = 2;
        static constexpr int kMaxSize = 65;

        // `rgb` holds size^3 red-fastest triplets. Throws std::invalid_argument on bad input.
        [[nodiscard]] static std::shared_ptr<const CubeLut> create(
            int size, const std::vector<float>& rgb,
            const std::array<float, 3>& domain_min = {0.0f, 0.0f, 0.0f},
            const std::array<float, 3>& domain_max = {1.0f, 1.0f, 1.0f});

        [[nodiscard]] int size() const noexcept { return size_; }
        [[nodiscard]] const std::vector<CubeLutSample>& lattice() const noexcept { return lattice_; }
        [[nodiscard]] const std::array<float, 3>& domainMin() const noexcept { return domain_min_; }
        [[nodiscard]] const std::array<float, 3>& domainMax() const noexcept { return domain_max_; }
        // Covers size, domain and samples only: comments, titles and file names do not matter.
        [[nodiscard]] uint64_t contentHash() const noexcept { return content_hash_; }

    private:
        CubeLut() = default;

        int size_ = 0;
        std::array<float, 3> domain_min_{};
        std::array<float, 3> domain_max_{};
        std::vector<CubeLutSample> lattice_;
        uint64_t content_hash_ = 0;
    };

    // Strict .cube reader for 3D LUTs. 1D LUTs, shapers and unknown keywords are rejected
    // with a std::invalid_argument that names the offending line.
    [[nodiscard]] LFS_MEDIA_API std::shared_ptr<const CubeLut> parseCubeLut(std::string_view text);
    // Always reads the file, but shares the LUT with earlier loads of the same bytes while it is in use.
    [[nodiscard]] LFS_MEDIA_API std::shared_ptr<const CubeLut> loadCubeLut(const std::filesystem::path& path);

} // namespace lfs::io::video
