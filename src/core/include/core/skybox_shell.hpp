/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/splat_data.hpp"

#include <array>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <string_view>

namespace lfs::core {

    class Scene;
    class SceneNode;
    using NodeId = int32_t;

    inline constexpr std::string_view kSkysphereNodeName = "Skysphere";
    inline constexpr std::string_view kLegacySkyboxBackgroundNodeName = "Background";
    inline constexpr std::string_view kSkyboxBackgroundNodeName = kSkysphereNodeName;

    [[nodiscard]] inline constexpr bool is_skybox_background_node_name(const std::string_view name) noexcept {
        return name == kSkysphereNodeName || name == kLegacySkyboxBackgroundNodeName;
    }

    // Finds the skysphere node ("Skysphere", or legacy "Background") in `scene`.
    [[nodiscard]] LFS_CORE_API const SceneNode* find_skybox_background_node(const Scene& scene) noexcept;

    // True when `node` is the model-less transient "Skysphere" scene-tree handle
    // controlling analytic skysphere visibility while a trainer is attached.
    [[nodiscard]] LFS_CORE_API bool is_skybox_handle(const SceneNode& node) noexcept;

    // Upserts a model-less transient "Skysphere" handle node as a sibling of the training model,
    // preserving visible/locked from any existing skysphere or legacy Background node.
    [[nodiscard]] LFS_CORE_API NodeId upsert_skybox_handle_node(Scene& scene);
    // Smooth C1 band contraction bounds as fractions of the skysphere shell radius R:
    // - Primary band maps (kSkyboxContractionInnerRatio*R, inf) -> (inner, kSkyboxContractionRadiusRatio*R).
    // - Continue-training drift up to kSkyboxContractionTriggerRatio*R is left untouched.
    // - Stray splats escaping past trigger on an already-contracted model are mapped into
    //   (kSkyboxContractionRadiusRatio*R, kSkyboxContractionStrayCapRatio*R) without touching
    //   previously contracted mountains, while staying strictly in front of shell discs across wide FOVs.
    inline constexpr float kSkyboxContractionInnerRatio = 0.65f;
    inline constexpr float kSkyboxContractionRadiusRatio = 0.78f;
    inline constexpr float kSkyboxContractionTriggerRatio = 0.82f;
    inline constexpr float kSkyboxContractionStrayCapRatio = 0.85f;

    struct SkyboxShellBounds {
        std::array<float, 3> center{0.0f, 0.0f, 0.0f};
        float radius = 0.0f;

        [[nodiscard]] bool valid() const noexcept {
            return radius > 0.0f;
        }
    };

    struct SkyboxShellOptions {
        int subdivisions = 5; // Icosphere subdivisions (5 -> 10,242 splats, ~2.1 deg spacing)
        // Residual skies bake a detail-adaptive cube quadtree shell instead of the
        // icosphere. Requests for subdivisions <= 4 always keep the small icosphere.
        bool adaptive = true;
        float radius = 0.0f; // Optional lower bound for compatibility export
        std::array<float, 3> center{0.0f, 0.0f, 0.0f};
        bool auto_center = true;         // Derive shell center from reference_model when available
        int max_sh_degree = 3;           // SH degree of the generated SplatData (shN stays zero)
        float overlap_scale = 1.25f;     // Tangent disc sigma in multiples of mean icosphere edge length
        float normal_thickness = 0.05f;  // Radial thickness as a fraction of tangent sigma
        float opacity = 0.995f;          // Watertight discs for crack-free, seam-free 4pi blending
        float min_elevation_sin = -1.0f; // Keep vertices with dot(u, up_axis) >= min_elevation_sin (-1 = full 4pi)
        float min_auto_radius = 25.0f;   // Minimum auto-fit shell radius when radius <= 0
        Device device = Device::CUDA;    // Target tensor device
        float camera_extent = 0.f;       // Maximum camera distance from center
    };

    // Returns standard LiDAR skybox shell options (watertight 4pi sphere so open street vistas
    // past the scan boundary never drop into a black pit below 0 deg elevation).
    [[nodiscard]] inline SkyboxShellOptions make_lidar_skybox_shell_options() noexcept {
        SkyboxShellOptions opts{};
        opts.subdivisions = 5;
        opts.overlap_scale = 1.15f;
        opts.normal_thickness = 0.03f;
        opts.opacity = 0.995f;
        opts.min_elevation_sin = -1.0f;
        opts.min_auto_radius = 220.0f;
        return opts;
    }

    // Returns true when the learned skybox produces non-zero radiance anywhere on the sphere.
    // Closed-scene black locks evaluate to false so no background shell node is created.
    [[nodiscard]] LFS_CORE_API bool skybox_snapshot_is_non_black(const SkyboxSHSnapshot& snapshot) noexcept;

    // Computes the enclosing skybox sphere (center, radius) for `reference_model` using the same
    // rules as `build_skybox_shell_splat_data`. If `snapshot` is non-null and carries pinned bounds
    // (`snapshot->shell_radius > 0`) while `options.radius <= 0`, returns those exact bounds.
    [[nodiscard]] LFS_CORE_API SkyboxShellBounds compute_skybox_shell_bounds(
        const SplatData* reference_model,
        const SkyboxShellOptions& options = {},
        const SkyboxSHSnapshot* snapshot = nullptr);

    // Recovers the enclosing sphere (center, radius) from an existing spherical or hemispherical
    // skybox shell SplatData via least-squares sphere fitting. Returns std::nullopt if the splats
    // do not form a valid spherical shell (e.g., < 12 vertices or high radial residual). For an
    // adaptive shell this is the leaf sphere; its backing lattice does not enter the fit.
    [[nodiscard]] LFS_CORE_API std::optional<SkyboxShellBounds> compute_skybox_shell_bounds_from_shell(
        const SplatData& skybox_shell);

    // Returns a [N] Bool mask on `model.means().device()` marking every live (non-deleted) Gaussian
    // whose center lies strictly outside `bounds` (or is non-finite). `model_to_skybox` maps model
    // local coordinates into the skybox sphere's coordinate frame.
    [[nodiscard]] LFS_CORE_API Tensor skybox_outside_mask(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox = glm::mat4{1.0f});

    // Returns a [N] Bool mask on `model.means().device()` marking every live (non-deleted) Gaussian
    // with any non-finite coordinate in `means`.
    [[nodiscard]] LFS_CORE_API Tensor skybox_nonfinite_mask(const SplatData& model);

    // Returns true when radial contraction inside `bounds` is geometrically safe for `model`
    // (non-temporal, invertible transform, and foreground scene scale safely inside the identity core).
    [[nodiscard]] LFS_CORE_API bool skybox_contraction_is_safe(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox = glm::mat4{1.0f}) noexcept;

    // Smoothly contracts finite live Gaussians beyond r0 = 0.5 * R_c into the interior of `bounds`
    // (R_c = kSkyboxContractionRadiusRatio * bounds.radius) in-place using g(r) = R_c - r0^2 / r
    // and exact local Jacobian covariance scaling. Only activates if at least one finite live row
    // lies strictly outside `bounds.radius` and `skybox_contraction_is_safe` holds.
    // Returns a [N] Bool mask of moved rows, or an invalid Tensor when no contraction occurred.
    [[nodiscard]] LFS_CORE_API Tensor contract_splats_into_skybox(
        SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox = glm::mat4{1.0f});

    // Returns a copy of `model` with all non-finite (and soft-deleted) rows removed and finite far
    // Gaussians smoothly contracted inside `bounds` (or falls back to pruning if contraction is unsafe).
    // Returns std::nullopt when no live Gaussian lies outside `bounds` (idempotent no-op).
    [[nodiscard]] LFS_CORE_API std::optional<SplatData> with_splats_inside_skybox(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox = glm::mat4{1.0f});

    // Returns a copy of `model` with all Gaussians outside `bounds` (and soft-deleted rows) removed,
    // or std::nullopt if no live Gaussian lies outside `bounds` (or pruning would remove all splats).
    [[nodiscard]] LFS_CORE_API std::optional<SplatData> without_splats_outside_skybox(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox = glm::mat4{1.0f});

    // Generates a Gaussian shell around the scene colored from the learned sky. Residual skies
    // yield a 2:1-balanced cube quadtree that follows the sky's detail (at most ~190k SH0
    // splats): tight leaves on the shell radius and a watertight base lattice at 1.25 times
    // that radius behind them. SH-only skies yield a geodesic icosphere. Returns nullptr when
    // the skybox is black or invalid.
    [[nodiscard]] LFS_CORE_API std::unique_ptr<SplatData> build_skybox_shell_splat_data(
        const SkyboxSHSnapshot& snapshot,
        const SplatData* reference_model = nullptr,
        const SkyboxShellOptions& options = {});

    // Upserts a separate sibling SPLAT node named kSkyboxBackgroundNodeName ("Background")
    // next to the training model (or first non-background SPLAT node), matching its parent
    // and local transform. Does not mutate the anchor model so paused/resumable sessions
    // keep all splats intact. Returns NULL_NODE when the skybox is black or no reference exists.
    [[nodiscard]] LFS_CORE_API NodeId upsert_skybox_background_node(
        Scene& scene,
        const SkyboxSHSnapshot& snapshot,
        const SkyboxShellOptions& options = {});

} // namespace lfs::core
