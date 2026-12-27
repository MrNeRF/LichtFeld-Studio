/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Immutable multiscale camera free-space clearance field builder & host/CUDA container.
// Inspired by SERV (Signed Evidence Ratio Voting) by Juan Rafael Salas Molina:
//   https://juanrafaelsalas.github.io/serv/
//   https://github.com/JuanRafaelSalas/LichtFeld-Studio
//   https://juanrafaelsalas.github.io/serv/paper/serv.pdf

#pragma once

#include "core/tensor.hpp"
#include "lfs/training/camera_clearance.cuh"
#include "support_envelope.hpp"
#include <array>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace lfs::training {

    class CameraClearance {
    public:
        static constexpr uint32_t kFormatVersion = 1u;

        [[nodiscard]] bool valid() const noexcept {
            return !_host_spheres.empty() && _dev_spheres.is_valid();
        }

        void clear() noexcept;

        [[nodiscard]] int num_spheres() const noexcept { return static_cast<int>(_host_spheres.size()); }
        [[nodiscard]] int num_levels() const noexcept { return _num_levels; }

        // Host-accessible exact lookup (used on CPU during seed admission).
        [[nodiscard]] mrnf_strategy::CameraClearanceParams host_params() const noexcept;
        // CUDA device-accessible exact lookup (used by MRNF/FastGS CUDA kernels).
        [[nodiscard]] mrnf_strategy::CameraClearanceParams kernel_params() const noexcept;

        // Builds conservative per-camera clearance spheres from training camera centers and
        // valid initial landmarks. Fails open (remains invalid) when cameras < 4 or landmarks < 64.
        bool build(const std::vector<SupportEnvelopeCameraSample>& cameras,
                   const lfs::core::Tensor& initial_means,
                   const lfs::core::Tensor& initial_opacity_raw = {},
                   std::string* last_logged_summary = nullptr);

        // Builds directly from explicit spheres (used by unit tests and checkpoint reload).
        bool build_from_spheres(std::vector<mrnf_strategy::CameraClearanceSphere> spheres);

        void write(std::ostream& os) const;
        void read(std::istream& is);

    private:
        bool rebuild_index(std::vector<mrnf_strategy::CameraClearanceSphere> spheres);

        std::vector<mrnf_strategy::CameraClearanceSphere> _host_spheres;
        lfs::core::Tensor _dev_spheres; // raw bytes holding CameraClearanceSphere[num_spheres]

        int _num_levels = 0;
        std::array<float, 3> _origin{};
        std::array<float, mrnf_strategy::CameraClearanceParams::kMaxLevels> _inv_cell{};
        std::array<std::vector<std::uint64_t>, mrnf_strategy::CameraClearanceParams::kMaxLevels> _host_keys;
        std::array<std::vector<mrnf_strategy::CameraClearanceRange>, mrnf_strategy::CameraClearanceParams::kMaxLevels> _host_ranges;
        std::array<lfs::core::Tensor, mrnf_strategy::CameraClearanceParams::kMaxLevels> _dev_keys;
        std::array<lfs::core::Tensor, mrnf_strategy::CameraClearanceParams::kMaxLevels> _dev_ranges;
        std::array<std::uint32_t, mrnf_strategy::CameraClearanceParams::kMaxLevels> _hash_mask{};
    };

} // namespace lfs::training
