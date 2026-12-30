/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "kernels/support_envelope.cuh"
#include <array>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace lfs::training {

    // Camera pose sample reused between camera-hull construction and envelope estimation.
    struct SupportEnvelopeCameraSample {
        std::array<float, 3> position{};
        std::array<float, 3> right{};
        std::array<float, 3> up{};
        bool has_orientation = false;
    };

    // Immutable camera-oriented ground support envelope built once from initial SfM landmarks.
    // Fails open (remains invalid) on omnidirectional, indoor, or sparse/unverified captures.
    class SupportEnvelope {
    public:
        static constexpr int kMinBins = 96;
        static constexpr int kMaxBins = 192;
        static constexpr int kGridCap = 208;
        static constexpr uint32_t kFormatVersion = 3u;

        [[nodiscard]] bool valid() const noexcept {
            return _grid.is_valid() && _nx > 0 && _ny > 0 && _inv_cell > 0.0f;
        }

        void clear() noexcept {
            _grid = lfs::core::Tensor();
            _host_grid.clear();
            _nx = 0;
            _ny = 0;
            _n = {0.0f, 0.0f, 0.0f};
            _e1 = {0.0f, 0.0f, 0.0f};
            _e2 = {0.0f, 0.0f, 0.0f};
            _u0 = 0.0f;
            _v0 = 0.0f;
            _inv_cell = 0.0f;
            _floor_h = 0.0f;
            _floor_margin = 0.0f;
            _observer_uvh_dev = lfs::core::Tensor();
            _observer_uvh.clear();
        }

        [[nodiscard]] const lfs::core::Tensor& grid() const noexcept { return _grid; }
        [[nodiscard]] const lfs::core::Tensor& observer_uvh_dev() const noexcept { return _observer_uvh_dev; }
        [[nodiscard]] int nx() const noexcept { return _nx; }
        [[nodiscard]] int ny() const noexcept { return _ny; }

        [[nodiscard]] mrnf_strategy::SupportEnvelopeParams kernel_params() const noexcept;
        [[nodiscard]] mrnf_strategy::SupportEnvelopeParams host_params() const noexcept;

        // Builds the single-grid lower support envelope from camera samples and initial means.
        // Optional initial_opacity_raw excludes previously suppressed seed outliers (logit <= -5).
        // Optional max_spread_mult > 0 rejects cells whose vertical (p95 - p05) exceeds
        // max_spread_mult * cell without re-imputing them from neighboring cells.
        bool build(const std::vector<SupportEnvelopeCameraSample>& cameras,
                   const lfs::core::Tensor& initial_means,
                   const lfs::core::Tensor& initial_opacity_raw = {},
                   double max_spread_mult = 0.0,
                   std::string* last_logged_summary = nullptr);

        void write(std::ostream& os) const;
        void read(std::istream& is);

    private:
        lfs::core::Tensor _grid; // [nx * ny] float32 CUDA: local h_cut (NaN if unsupported/ambiguous)
        std::vector<float> _host_grid;
        int _nx = 0;
        int _ny = 0;
        std::array<float, 3> _n{0.0f, 0.0f, 0.0f};
        std::array<float, 3> _e1{0.0f, 0.0f, 0.0f};
        std::array<float, 3> _e2{0.0f, 0.0f, 0.0f};
        float _u0 = 0.0f;
        float _v0 = 0.0f;
        float _inv_cell = 0.0f;
        float _floor_h = 0.0f;
        float _floor_margin = 0.0f;
        lfs::core::Tensor _observer_uvh_dev; // [M * 3] float32 CUDA packed (u, v, h) anchors
        std::vector<std::array<float, 3>> _observer_uvh;
    };

} // namespace lfs::training
