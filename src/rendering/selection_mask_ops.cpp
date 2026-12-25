/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "selection_ops.hpp"
#include "selection_tensor_utils.hpp"

#include "core/crop_polygon.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_filters.hpp"
#include "core/tensor_labels.hpp"
#include "rendering/render_constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/gtc/type_ptr.hpp>
#include <optional>
#include <stdexcept>
#include <vector>

namespace lfs::rendering {
    namespace {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::GpuBackend;
        using lfs::core::GpuBackendScope;
        using lfs::core::Tensor;

        using detail::groupInput;
        using detail::matchBackend;
        using detail::requireGpuBackend;

        [[nodiscard]] bool nodeMaskRestrictsSelection(const std::vector<bool>& mask) {
            return std::any_of(mask.begin(), mask.end(), [](const bool enabled) { return !enabled; });
        }

        [[nodiscard]] Tensor asBool(const Tensor& tensor) {
            if (tensor.dtype() == DataType::Bool) {
                return tensor;
            }
            return tensor != 0;
        }

        [[nodiscard]] Tensor meansNx3(const Tensor& means, const std::size_t n, const GpuBackend backend) {
            Tensor contig = matchBackend(means, backend);
            if (contig.dtype() != DataType::Float32) {
                contig = contig.to(DataType::Float32);
            }
            contig = contig.contiguous();
            if (contig.ndim() == 2 && contig.size(1) == 3 && contig.size(0) == n) {
                return contig;
            }
            if (contig.numel() == n * 3) {
                return contig.reshape(lfs::core::TensorShape({n, std::size_t{3}}));
            }
            throw std::runtime_error("selection mask ops expect means with shape [N, 3]");
        }

        void validate_locked_group_mask(const core::Tensor& mask, const core::GpuBackend backend) {
            if (mask.is_valid() && (mask.dtype() != core::DataType::Bool || mask.numel() != 256 ||
                                    !mask.is_contiguous() || core::gpu_backend_of(mask) != backend))
                throw std::invalid_argument(
                    "Selection group locks must be 256 dense boolean flags on the selection backend");
        }
    } // namespace

    namespace {
        void updateGroupLabels(const Tensor& selection, const Tensor* indices, const Tensor& existing_mask,
                               Tensor& output_mask, uint8_t group_id, const Tensor& locked_groups, bool add_mode,
                               const Tensor* transform_indices, const std::vector<bool>& valid_nodes,
                               bool replace_mode) {
            const auto backend = requireGpuBackend(selection, "selection group updates require a GPU mask");
            const GpuBackendScope scope(backend);
            validate_locked_group_mask(locked_groups, backend);
            const auto n = selection.numel();
            const auto m = indices ? output_mask.numel() : n;
            const auto selected = asBool(matchBackend(selection, backend).flatten());
            const auto old = existing_mask.is_valid() && existing_mask.numel() == m
                                 ? groupInput(existing_mask, backend, DataType::UInt8)
                                 : Tensor{};
            const auto ids = indices ? groupInput(*indices, backend, DataType::Int32) : Tensor{};
            Tensor categories, allowed;
            if (nodeMaskRestrictsSelection(valid_nodes) && transform_indices && transform_indices->is_valid() &&
                transform_indices->numel() == n) {
                categories = groupInput(*transform_indices, backend, DataType::Int32);
                allowed = Tensor::from_vector(valid_nodes, {valid_nodes.size()}, Device::GPU);
            }
            if (!output_mask.is_valid() || output_mask.numel() != m || output_mask.dtype() != DataType::UInt8 ||
                lfs::core::gpu_backend_of(output_mask) != backend)
                output_mask = Tensor::empty({m}, Device::GPU, DataType::UInt8);
            const auto mode = replace_mode ? lfs::core::LabelUpdateMode::Replace
                              : add_mode   ? lfs::core::LabelUpdateMode::Add
                                           : lfs::core::LabelUpdateMode::Remove;
            lfs::core::update_labels(output_mask, selected,
                                     {.label = group_id,
                                      .mode = mode,
                                      .existing = old.is_valid() ? &old : nullptr,
                                      .locked = locked_groups.is_valid() ? &locked_groups : nullptr,
                                      .indices = indices ? &ids : nullptr,
                                      .categories = categories.is_valid() ? &categories : nullptr,
                                      .allowed = allowed.is_valid() ? &allowed : nullptr});
        }
    } // namespace

    void apply_selection_group_tensor_mask(const Tensor& cumulative_selection, const Tensor& existing_mask,
                                           Tensor& output_mask, uint8_t group_id, const Tensor& locked_groups,
                                           bool add_mode, const Tensor* transform_indices,
                                           const std::vector<bool>& valid_nodes, bool replace_mode) {
        if (!cumulative_selection.is_valid() || cumulative_selection.size(0) == 0)
            return;
        updateGroupLabels(cumulative_selection, nullptr, existing_mask, output_mask, group_id, locked_groups, add_mode,
                          transform_indices, valid_nodes, replace_mode);
    }

    void apply_selection_group_indexed_tensor_mask(const Tensor& visible_selection, const Tensor& visible_indices,
                                                   const Tensor& existing_mask, Tensor& output_mask, uint8_t group_id,
                                                   const Tensor& locked_groups, bool add_mode,
                                                   const Tensor* transform_indices,
                                                   const std::vector<bool>& valid_nodes, bool replace_mode) {
        if (!visible_selection.is_valid() || !visible_indices.is_valid() || !output_mask.is_valid() ||
            visible_selection.size(0) == 0 || visible_indices.numel() != visible_selection.numel())
            return;
        updateGroupLabels(visible_selection, &visible_indices, existing_mask, output_mask, group_id, locked_groups,
                          add_mode, transform_indices, valid_nodes, replace_mode);
    }

    bool filter_selection_by_node_mask(Tensor& selection, const Tensor& indices, const std::vector<bool>& valid) {
        if (!selection.is_valid())
            return false;
        if (valid.empty() || !nodeMaskRestrictsSelection(valid) || selection.numel() == 0)
            return true;
        if (!indices.is_valid() || indices.numel() != selection.numel()) {
            selection.zero_();
            return false;
        }
        const auto backend = requireGpuBackend(selection, "node filtering requires a GPU mask");
        const GpuBackendScope scope(backend);
        const auto ids = groupInput(indices, backend, DataType::Int32);
        const auto allowed = Tensor::from_vector(valid, {valid.size()}, Device::GPU);
        lfs::core::filter_points(selection, nullptr, {.indices = &ids, .allowed = &allowed});
        return true;
    }

    namespace {
        // Rows whose index names no transform fail the filter instead of borrowing the nearest one.
        void preparePointFilter(lfs::core::PointFilter& filter, Tensor& matrices, Tensor& ids, Tensor& known,
                                const Tensor* transforms, const Tensor* indices, size_t n, GpuBackend backend) {
            if (transforms && transforms->is_valid() && transforms->numel()) {
                matrices = groupInput(*transforms, backend, DataType::Float32);
                filter.transforms = &matrices;
            }
            if (indices && indices->is_valid() && indices->numel() == n) {
                ids = groupInput(*indices, backend, DataType::Int32);
                filter.indices = &ids;
            }
            if (filter.transforms && filter.indices) {
                known = Tensor::ones({matrices.numel() / 16}, Device::GPU, DataType::Bool);
                filter.allowed = &known;
            }
        }
    } // namespace

    namespace {
        // The crop polygon on the host: its outline and world-to-polygon matrix (column-major,
        // like the crop box transform). Empty when the tensors do not describe a valid prism.
        struct HostCropPolygon {
            std::vector<glm::vec2> vertices;
            glm::mat4 world_to_polygon{1.0f};
            float half_depth = 0.0f;
            bool inverse = false;
        };

        [[nodiscard]] std::optional<HostCropPolygon> hostCropPolygon(const SelectionCropPolygon* polygon) {
            if (!polygon || !polygon->transform || !polygon->transform->is_valid() || polygon->transform->numel() < 16 ||
                !polygon->vertices || !polygon->vertices->is_valid() || polygon->vertices->ndim() != 2 ||
                polygon->vertices->size(1) != 2 ||
                !core::crop_polygon::isValidHalfDepth(polygon->half_depth))
                return std::nullopt;
            const auto matrix = polygon->transform->to(DataType::Float32).cpu().contiguous().to_vector();
            const auto outline = polygon->vertices->to(DataType::Float32).cpu().contiguous().to_vector();
            HostCropPolygon host{.world_to_polygon = glm::make_mat4(matrix.data()),
                                 .half_depth = polygon->half_depth,
                                 .inverse = polygon->inverse};
            host.vertices.reserve(outline.size() / 2);
            for (size_t i = 0; i + 1 < outline.size(); i += 2)
                host.vertices.emplace_back(outline[i], outline[i + 1]);
            if (!core::crop_polygon::isValidOutline(host.vertices))
                return std::nullopt;
            return host;
        }

        // Points in world space as filter_points places them: row-major [T,4,4] model transforms
        // picked per point by its index, clamped to [0, T-1], or the first without indices.
        [[nodiscard]] Tensor worldPoints(const Tensor& points, const Tensor& matrices, const Tensor& ids) {
            if (!matrices.is_valid() || matrices.numel() < 16)
                return points;
            const int count = static_cast<int>(matrices.numel() / 16);
            const auto rows = matrices.reshape({count, 16});
            const int n = static_cast<int>(points.size(0));
            const auto picked = ids.is_valid() ? rows.index_select(0, ids.clamp(0, count - 1))
                                               : rows.slice(0, 0, 1).expand({n, 16});
            const auto x = points.slice(1, 0, 1), y = points.slice(1, 1, 2), z = points.slice(1, 2, 3);
            const auto row = [&](const size_t r) {
                return picked.slice(1, 4 * r, 4 * r + 1) * x + picked.slice(1, 4 * r + 1, 4 * r + 2) * y +
                       picked.slice(1, 4 * r + 2, 4 * r + 3) * z + picked.slice(1, 4 * r + 3, 4 * r + 4);
            };
            return Tensor::cat({row(0), row(1), row(2)}, 1).contiguous();
        }
    } // namespace

    bool filter_selection_by_crop(Tensor& selection, const Tensor& means, const Tensor* box_transform,
                                  const Tensor* box_min, const Tensor* box_max, bool box_inverse,
                                  const Tensor* ellipsoid_transform, const Tensor* ellipsoid_radii,
                                  bool ellipsoid_inverse, const Tensor* transforms, const Tensor* indices, const int scope_node_index,
                                  const SelectionCropPolygon* crop_polygon) {
        if (!selection.is_valid() || !means.is_valid() || means.size(0) != selection.numel())
            return false;
        const auto complete = [](const Tensor* t, size_t n) { return t && t->is_valid() && t->numel() >= n; };
        const bool box = complete(box_transform, 16) && complete(box_min, 3) && complete(box_max, 3);
        const bool ellipsoid = complete(ellipsoid_transform, 16) && complete(ellipsoid_radii, 3);
        const auto polygon = hostCropPolygon(crop_polygon);
        // A volume the caller passed but that cannot be read must not pass for "no volume".
        const bool all_volumes_evaluated = (box || !(box_transform || box_min || box_max)) &&
                                           (ellipsoid || !(ellipsoid_transform || ellipsoid_radii)) &&
                                           (polygon || !crop_polygon);
        if ((!box && !ellipsoid && !polygon) || selection.numel() == 0)
            return all_volumes_evaluated;
        const auto backend = requireGpuBackend(selection, "crop filtering requires a GPU mask");
        const GpuBackendScope scope(backend);
        const auto points = meansNx3(means, selection.numel(), backend);
        Tensor matrices, ids, known, bt, bmin, bmax, et, radii;
        lfs::core::PointFilter filter{.box_inverse = box_inverse, .ellipsoid_inverse = ellipsoid_inverse};
        preparePointFilter(filter, matrices, ids, known, transforms, indices, selection.numel(), backend);
        const auto shape = [&](const Tensor& t, size_t n) {
            return groupInput(t, backend, DataType::Float32).slice(0, 0, n);
        };
        if (box) {
            bt = shape(*box_transform, 16);
            bmin = shape(*box_min, 3);
            bmax = shape(*box_max, 3);
            filter.box_transform = &bt;
            filter.box_min = &bmin;
            filter.box_max = &bmax;
        }
        if (ellipsoid) {
            et = shape(*ellipsoid_transform, 16);
            radii = shape(*ellipsoid_radii, 3);
            filter.ellipsoid_transform = &et;
            filter.ellipsoid_radii = &radii;
        }
        if (scope_node_index >= 0 && !ids.is_valid() && scope_node_index != 0)
            return all_volumes_evaluated;
        const auto original = scope_node_index >= 0 && ids.is_valid() ? selection.clone() : Tensor{};
        if (box || ellipsoid || filter.allowed)
            lfs::core::filter_points(selection, &points, filter);
        if (polygon) {
            // |z| <= half_depth in the polygon frame and the even-odd rule over the outline.
            const auto inside = lfs::core::compute_crop_polygon_mask(worldPoints(points, matrices, ids), polygon->vertices,
                                                                     polygon->half_depth, polygon->world_to_polygon);
            selection.masked_fill_(polygon->inverse ? inside : inside.logical_not(), 0.0f);
        }
        if (original.is_valid())
            selection.copy_from(Tensor::where(ids == scope_node_index, selection, original));
        return all_volumes_evaluated;
    }

    void filter_selection_by_screen_window(Tensor& selection, const Tensor& means, const std::array<float, 9>& rotation,
                                           const std::array<float, 3>& translation, core::PointProjectionModel model,
                                           int width, int height, float fx, float fy, float cx, float cy, float ortho,
                                           float near_depth, float far_depth, float scale_x, float scale_y,
                                           float offset_x, float offset_y, const Tensor* transforms,
                                           const Tensor* indices) {
        if (!selection.is_valid() || !means.is_valid() || width <= 0 || height <= 0 || selection.numel() == 0 ||
            means.size(0) != selection.numel())
            return;
        const auto backend = requireGpuBackend(selection, "screen filtering requires a GPU mask");
        const GpuBackendScope scope(backend);
        const auto points = meansNx3(means, selection.numel(), backend);
        const float sanitized_ortho = sanitizeRasterOrthoScale(ortho);
        // The point filter only keeps depths in front of its eye. An orthographic window may
        // reach behind the camera; stepping back along the view keeps the image and shifts the depths.
        std::array<float, 3> eye = translation;
        if (model == core::PointProjectionModel::Orthographic && std::isfinite(near_depth) && near_depth <= 0.0f) {
            const float setback = std::max(1.0f, -near_depth) * 1.0e-3f - near_depth;
            for (size_t axis = 0; axis < 3; ++axis)
                eye[axis] += rotation[6 + axis] * setback;
            near_depth += setback;
            far_depth += setback;
        }
        const lfs::core::PointFilterWindow window{.projection = {.rotation = rotation,
                                                                 .translation = eye,
                                                                 .focal_x = fx,
                                                                 .focal_y = fy,
                                                                 .center_x = cx,
                                                                 .center_y = cy,
                                                                 .ortho_scale = sanitized_ortho,
                                                                 .width = width,
                                                                 .height = height,
                                                                 .model = model},
                                                  .near_depth = near_depth,
                                                  .far_depth = far_depth,
                                                  .scale_x = scale_x,
                                                  .scale_y = scale_y,
                                                  .offset_x = offset_x,
                                                  .offset_y = offset_y};
        lfs::core::PointFilter filter{.window = &window};
        Tensor matrices, ids, known;
        preparePointFilter(filter, matrices, ids, known, transforms, indices, selection.numel(), backend);
        lfs::core::filter_points(selection, &points, filter);
    }

    void merge_selection_mask_or(Tensor& accumulated_mask, const Tensor& delta_mask) {
        if (!accumulated_mask.is_valid() || !delta_mask.is_valid() || accumulated_mask.numel() == 0 ||
            accumulated_mask.numel() != delta_mask.numel()) {
            return;
        }
        if (accumulated_mask.device() == Device::CPU) {
            accumulated_mask.copy_from(accumulated_mask | delta_mask);
            return;
        }
        const GpuBackend backend = requireGpuBackend(accumulated_mask, "merge_selection_mask_or requires a GPU mask");
        GpuBackendScope scope(backend);
        const Tensor delta = matchBackend(delta_mask, backend);
        if (accumulated_mask.dtype() == DataType::Bool && delta.dtype() == DataType::Bool) {
            accumulated_mask.masked_fill_(asBool(delta), 1.0f);
            return;
        }
        accumulated_mask.copy_from(accumulated_mask | delta);
    }

} // namespace lfs::rendering
