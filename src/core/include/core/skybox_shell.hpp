/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/splat_data.hpp"

#include <array>
#include <memory>
#include <string_view>

namespace lfs::core {

    class Scene;
    using NodeId = int32_t;

    inline constexpr std::string_view kSkyboxBackgroundNodeName = "Background";

    struct SkyboxShellOptions {
        int subdivisions = 5; // Icosphere subdivisions (5 -> 10,242 splats, ~2.1 deg spacing)
        float radius = 0.0f;  // <= 0 auto-fits outside the reference model and inside the far plane
        std::array<float, 3> center{0.0f, 0.0f, 0.0f};
        bool auto_center = true;        // Derive shell center from reference_model when available
        int max_sh_degree = 3;          // SH degree of the generated SplatData (shN stays zero)
        float overlap_scale = 1.15f;    // Tangent disc sigma in multiples of mean icosphere edge length
        float normal_thickness = 0.05f; // Radial thickness as a fraction of tangent sigma
        float opacity = 0.90f;          // Soft-opaque discs for crack-free, seam-free 4pi blending
        Device device = Device::CUDA;   // Target tensor device
    };

    // Returns true when the learned skybox produces non-zero radiance anywhere on the sphere.
    // Closed-scene black locks evaluate to false so no background shell node is created.
    [[nodiscard]] LFS_CORE_API bool skybox_snapshot_is_non_black(const SkyboxSHSnapshot& snapshot) noexcept;

    // Generates a spherical geodesic Gaussian shell around the scene colored analytically from the
    // learned SH skybox. Returns nullptr when the skybox is black or invalid.
    [[nodiscard]] LFS_CORE_API std::unique_ptr<SplatData> build_skybox_shell_splat_data(
        const SkyboxSHSnapshot& snapshot,
        const SplatData* reference_model = nullptr,
        const SkyboxShellOptions& options = {});

    // Upserts a separate sibling SPLAT node named kSkyboxBackgroundNodeName ("Background")
    // next to the training model (or first non-background SPLAT node), matching its parent
    // and local transform. Returns NULL_NODE when the skybox is black or the scene has no
    // reference splat model.
    [[nodiscard]] LFS_CORE_API NodeId upsert_skybox_background_node(
        Scene& scene,
        const SkyboxSHSnapshot& snapshot,
        const SkyboxShellOptions& options = {});

} // namespace lfs::core
