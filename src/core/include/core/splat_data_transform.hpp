/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include <cstddef>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace lfs::geometry {
    class BoundingBox;
}

namespace lfs::core {

    // Forward declarations
    class SplatData;
    class Tensor;
    struct PointCloud;
    struct CropPolygonData;

    // Temporal motion can absorb a translation, rotation, and positive uniform scale.
    [[nodiscard]] LFS_CORE_API bool supports_temporal_splat_transform(const glm::mat4& transform_matrix);

    /**
     * @brief Apply a transformation matrix to SplatData
     * @param splat_data The splat data to transform (modified in-place)
     * @param transform_matrix 4x4 transformation matrix
     * @return Reference to the modified splat_data
     */
    LFS_CORE_API SplatData& transform(SplatData& splat_data, const glm::mat4& transform_matrix);
    // Per-splat row-major Float32 [N,4,4] TRS transforms. Shares the affine
    // covariance factorization and SH basis/least-squares convention above.
    LFS_CORE_API SplatData& transform(SplatData& splat_data, const Tensor& transform_matrices);
    // Row i uses transform_matrices[matrix_index[i]]: Float32 [M,4,4] and Int32 [N]. SH rotations are fitted
    // once per matrix, so many rows sharing a matrix cost little more than the copy.
    LFS_CORE_API SplatData& transform(SplatData& splat_data, const Tensor& transform_matrices, const Tensor& matrix_index);

    /**
     * @brief transform() for attributes held with canonical SH (sh0 [N,3] or [N,1,3], shN [N,K,3])
     *
     * Replaces the tensors instead of writing into them, so they may be shared. Leaves the
     * scene scale to the caller: returns the uniform scale of a similarity transform, else 0.
     */
    LFS_CORE_API float transform_canonical(Tensor& means, Tensor& rotation, Tensor& scaling, Tensor& sh0,
                                           Tensor& shN, int sh_degree, const glm::mat4& transform_matrix);
    // Row i uses matrices[matrix_index[i]] (Float32 [M,4,4], Int32 [N]) on canonical tensors, on their own
    // device: means [N,3], rotation [N,4], scaling [N,3] and shN [N,K,3] when sh_degree > 0. SH rotations are
    // fitted once per matrix. Replaces the tensors instead of writing into them.
    LFS_CORE_API void transform_canonical(Tensor& means, Tensor& rotation, Tensor& scaling, Tensor& shN, int sh_degree,
                                          const Tensor& matrices, const Tensor& matrix_index);

    /**
     * @brief The scene scale transform() leaves after moving the means: their median distance from their
     * centre, unless that is within 10% of the current scale. For transforms that are not similarities.
     */
    LFS_CORE_API float transformed_scene_scale(const Tensor& means, float scene_scale);

    LFS_CORE_API Tensor compute_cropbox_mask(const Tensor& means,
                                             const glm::vec3& crop_min,
                                             const glm::vec3& crop_max,
                                             const glm::mat4& points_to_cropbox);

    // Rows of means (first three columns) inside the extruded polygon: |z| <= half_depth in the
    // polygon frame and the even-odd rule over the outline, the test crop_polygon::containsPoint makes.
    LFS_CORE_API Tensor compute_crop_polygon_mask(const Tensor& means,
                                                  std::span<const glm::vec2> vertices,
                                                  float half_depth,
                                                  const glm::mat4& points_to_polygon);

    // Soft crop: mark gaussians as deleted in-place (for undo/redo support)
    // Returns the applied deletion mask
    LFS_CORE_API Tensor soft_crop_by_cropbox(SplatData& splat_data,
                                             const lfs::geometry::BoundingBox& bounding_box,
                                             bool inverse = false);

    // Soft crop by ellipsoid: mark gaussians as deleted if outside ellipsoid
    // transform: world-to-ellipsoid-local transform (combined with node world transform)
    // radii: ellipsoid semi-axes
    LFS_CORE_API Tensor soft_crop_by_ellipsoid(SplatData& splat_data,
                                               const glm::mat4& transform,
                                               const glm::vec3& radii,
                                               bool inverse = false);

    // Soft crop by an extruded polygon: mark gaussians as deleted if outside the prism
    // world_to_local: world-to-polygon-local transform (combined with node world transform)
    // Inside means |z| <= half_depth and the even-odd rule holds for (x, y).
    LFS_CORE_API Tensor soft_crop_by_polygon(SplatData& splat_data,
                                             const glm::mat4& world_to_local,
                                             const CropPolygonData& polygon);

    /**
     * @brief Randomly select a subset of splats
     * @param splat_data The splat data to modify (modified in-place)
     * @param num_required_splat Number of splats to keep
     * @param seed Random seed for reproducibility (default: 0)
     */
    // A noise infill leads a model in training: opaque Gaussians in a frozen range at row 0. Frozen rows never train and are
    // never removed, so the range stays first and whole and these raw opacities tell it from other frozen rows: a row that
    // renders invisible until the noise appears, and a noise row, the logit of 0.99.
    inline constexpr float kHiddenOpacity = -40.0f;
    inline constexpr float kShownNoiseOpacity = 4.59512f;
    struct NoiseInfillRange {
        std::size_t count;
        bool hidden;
    };
    [[nodiscard]] LFS_CORE_API std::optional<NoiseInfillRange> find_noise_infill(const SplatData& model);
    // Rows [0, count) of a model with a noise infill; 0 without one.
    [[nodiscard]] LFS_CORE_API std::size_t noise_infill_rows(const SplatData& model);
    // A copy of `model` without its noise infill and its deleted rows, for an export, which never carries the noise; none if
    // it has no noise.
    [[nodiscard]] LFS_CORE_API std::optional<SplatData> without_noise_infill(const SplatData& model);

    LFS_CORE_API void random_choose(SplatData& splat_data, int num_required_splat, int seed = 0);

    enum class BoundsBackend {
        Auto,
        Host,
    };

    /**
     * @brief Compute the axis-aligned bounding box of SplatData
     * @param splat_data The splat data to compute bounds for
     * @param[out] min_bounds Output minimum corner (x, y, z)
     * @param[out] max_bounds Output maximum corner (x, y, z)
     * @param padding Optional padding to add around the bounds (default: 0.0f)
     * @param use_percentile If true, use 1st/99th percentile to exclude outliers (default: false)
     * @return true if bounds were computed successfully, false if splat data is empty/invalid
     */
    LFS_CORE_API bool compute_bounds(const SplatData& splat_data,
                                     glm::vec3& min_bounds,
                                     glm::vec3& max_bounds,
                                     float padding = 0.0f,
                                     bool use_percentile = false);

    LFS_CORE_API bool compute_bounds(const SplatData& splat_data,
                                     glm::vec3& min_bounds,
                                     glm::vec3& max_bounds,
                                     float padding,
                                     bool use_percentile,
                                     BoundsBackend backend);

    /**
     * @brief Compute the axis-aligned bounding box of PointCloud
     * @param point_cloud The point cloud to compute bounds for
     * @param[out] min_bounds Output minimum corner (x, y, z)
     * @param[out] max_bounds Output maximum corner (x, y, z)
     * @param padding Optional padding to add around the bounds (default: 0.0f)
     * @param use_percentile If true, use 1st/99th percentile to exclude outliers (default: false)
     * @return true if bounds were computed successfully, false if point cloud is empty/invalid
     */
    LFS_CORE_API bool compute_bounds(const PointCloud& point_cloud,
                                     glm::vec3& min_bounds,
                                     glm::vec3& max_bounds,
                                     float padding = 0.0f,
                                     bool use_percentile = false);

    LFS_CORE_API bool compute_bounds(const PointCloud& point_cloud,
                                     glm::vec3& min_bounds,
                                     glm::vec3& max_bounds,
                                     float padding,
                                     bool use_percentile,
                                     BoundsBackend backend);

    // Extract gaussians where mask is non-zero
    LFS_CORE_API SplatData extract_by_mask(const SplatData& splat_data, const Tensor& mask);

    // Copy a model's full SH layout into a float swizzled destination, retaining
    // inactive coefficients and decoding half/q16 storage on its own backend.
    LFS_CORE_API void copy_sh_coefficients(const SplatData& model, Tensor& destination,
                                           size_t destination_offset, uint32_t destination_rest);

    // Full-detail splats of a model with an LOD tree: the leaves that are not soft-deleted, with
    // LOD-encoded linear opacity converted back to logits. Fails when the leaves stream from disk.
    LFS_CORE_API lfs::Result<SplatData> extract_lod_leaves(const SplatData& splat_data);

    // Flat render view of a model with an LOD tree: shares its tensors, hides the interior nodes
    // through the deleted mask and converts LOD-encoded linear opacity to logits. Rows keep their
    // order, so selection and transform indices stay valid.
    LFS_CORE_API std::shared_ptr<SplatData> make_lod_leaf_view(const SplatData& splat_data);

} // namespace lfs::core
