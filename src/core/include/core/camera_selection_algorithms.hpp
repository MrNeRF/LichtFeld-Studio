/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <glm/glm.hpp>
#include <limits>
#include <nanoflann.hpp>
#include <numbers>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace lfs::core::camera_selection {

    template <class Apply>
    bool apply_if_ready(const bool cancelled, const bool failed, Apply apply) {
        if (cancelled || failed)
            return false;
        apply();
        return true;
    }

    template <class Cancelled>
    std::vector<size_t> every_n(const size_t count, const int n, Cancelled cancelled) {
        std::vector<size_t> selected;
        const auto step = static_cast<size_t>(std::max(1, n));
        for (size_t i = 0; i < count; i += step) {
            if (cancelled())
                break;
            selected.push_back(i);
        }
        return selected;
    }

    // Every n-th image of each camera, given the camera key of every image. The images of a
    // rig alternate between its lenses, so counting them together can drop a whole lens.
    // With one camera, or one image per camera, this is every_n() over all images.
    template <class Key, class Cancelled>
    std::vector<size_t> every_n_grouped(const std::vector<Key>& group_keys, const int n, Cancelled cancelled) {
        std::unordered_map<Key, size_t> seen;
        for (const auto& key : group_keys)
            ++seen[key];
        if (seen.size() <= 1 || seen.size() == group_keys.size())
            return every_n(group_keys.size(), n, cancelled);

        seen.clear();
        std::vector<size_t> selected;
        const auto step = static_cast<size_t>(std::max(1, n));
        for (size_t i = 0; i < group_keys.size(); ++i) {
            if (cancelled())
                break;
            if (seen[group_keys[i]]++ % step == 0)
                selected.push_back(i);
        }
        return selected;
    }

    template <class Generator>
    std::vector<size_t> random(const size_t count, const float percentage, Generator& generator) {
        std::vector<size_t> selected(count);
        std::iota(selected.begin(), selected.end(), size_t{0});
        std::shuffle(selected.begin(), selected.end(), generator);
        const auto target = static_cast<size_t>(std::clamp(
            std::floor(static_cast<double>(std::clamp(percentage, 0.0F, 100.0F)) * count / 100.0 + 0.5),
            0.0, static_cast<double>(count)));
        selected.resize(target);
        return selected;
    }

    struct CameraSelectionGridCell {
        int x = 0, y = 0, z = 0;
        bool operator==(const CameraSelectionGridCell&) const = default;
    };
    struct CameraSelectionGridCellHash {
        size_t operator()(const CameraSelectionGridCell& cell) const noexcept {
            size_t value = std::hash<int>{}(cell.x);
            value ^= std::hash<int>{}(cell.y) + 0x9e3779b9 + (value << 6U) + (value >> 2U);
            value ^= std::hash<int>{}(cell.z) + 0x9e3779b9 + (value << 6U) + (value >> 2U);
            return value;
        }
    };
    struct CameraSelectionPointCloud {
        const float* points = nullptr;
        size_t count = 0;
        [[nodiscard]] size_t kdtree_get_point_count() const { return count; }
        [[nodiscard]] float kdtree_get_pt(const size_t index, const size_t dimension) const {
            return points[index * 3 + dimension];
        }
        template <class BBox>
        bool kdtree_get_bbox(BBox&) const { return false; }
    };
    using CameraSelectionKDTree = nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<float, CameraSelectionPointCloud>, CameraSelectionPointCloud, 3>;

    // Cosine of the angle between two viewing directions. Two full-sphere cameras (fov is a half angle, so pi) both
    // see every direction, whichever way they are headed.
    template <class Snapshot>
    float camera_selection_direction_cos(const Snapshot& first, const Snapshot& second) {
        if (std::min(first.fov, second.fov) >= std::numbers::pi_v<float>)
            return 1.0F;
        return std::clamp(glm::dot(first.forward, second.forward), -1.0F, 1.0F);
    }

    // Finds the nearest camera standing elsewhere, preferring one that faces a similar direction. Dual-lens 360 cameras
    // and multi-camera rigs place opposite- or side-facing lenses only centimeters apart at the same timestamp, so the
    // plain nearest distance is the rig baseline and not the step along the path. Only a similar direction bounds the
    // search, so any number of co-located or differently facing cameras can lie in between.
    template <class Cameras>
    class CameraSelectionSpacingResult {
    public:
        using DistanceType = float;
        using IndexType = CameraSelectionKDTree::IndexType;

        CameraSelectionSpacingResult(const Cameras& cameras, const std::vector<size_t>& pose_indices, const size_t point)
            : cameras_(cameras),
              pose_indices_(pose_indices),
              camera_(cameras[pose_indices[point]]) {}

        bool addPoint(const DistanceType squared, const IndexType index) {
            constexpr float co_located_squared = 1.e-18F;
            constexpr float similar_direction_cos = 0.70710678F; // cos(45 deg)
            if (squared <= co_located_squared)
                return true;
            const float direction_cos = camera_selection_direction_cos(camera_, cameras_[pose_indices_[index]]);
            any_ = std::min(any_, squared);
            if (direction_cos > 0.0F)
                same_hemisphere_ = std::min(same_hemisphere_, squared);
            if (direction_cos >= similar_direction_cos)
                similar_ = std::min(similar_, squared);
            return true;
        }
        [[nodiscard]] DistanceType worstDist() const { return similar_; }
        [[nodiscard]] bool full() const { return true; }
        void sort() {}

        // Infinite when every other camera is co-located with this one.
        [[nodiscard]] float squared_distance() const {
            if (std::isfinite(similar_))
                return similar_;
            return std::isfinite(same_hemisphere_) ? same_hemisphere_ : any_;
        }

    private:
        const Cameras& cameras_;
        const std::vector<size_t>& pose_indices_;
        const typename Cameras::value_type& camera_;
        float similar_ = std::numeric_limits<float>::infinity();
        float same_hemisphere_ = std::numeric_limits<float>::infinity();
        float any_ = std::numeric_limits<float>::infinity();
    };

    template <class Snapshot>
    float camera_selection_overlap(const Snapshot& first,
                                   const Snapshot& second,
                                   const float spacing) {
        const float dot = camera_selection_direction_cos(first, second);
        const float angular = std::max(0.0F, 1.0F - std::acos(dot) / std::max(first.fov + second.fov, 1.e-6F));
        const float distance = glm::distance(first.center, second.center);
        const float normalized = distance / std::max(1.5F * spacing, 1.e-6F);
        return 100.0F * angular / (1.0F + normalized * normalized);
    }

    // Spatially and angularly distinct camera selection visiting candidates in caller-specified
    // priority order (e.g. descending sharpness so the sharpest frame wins in every neighborhood).
    template <class Cameras, class Cancelled, class Report>
    std::vector<size_t> distinct_ordered(const Cameras& cameras,
                                         const std::vector<size_t>& candidate_order,
                                         const float overlap,
                                         Cancelled cancelled,
                                         Report report) {
        std::vector<size_t> selected;
        const size_t count = cameras.size();
        std::vector<float> positions;
        std::vector<size_t> pose_indices;
        positions.reserve(count * 3);
        pose_indices.reserve(count);
        for (size_t index = 0; index < count; ++index)
            if (cameras[index].pose_valid) {
                positions.insert(positions.end(),
                                 {cameras[index].center.x, cameras[index].center.y, cameras[index].center.z});
                pose_indices.push_back(index);
            }
        if (pose_indices.empty())
            return selected;
        CameraSelectionPointCloud cloud{positions.data(), pose_indices.size()};
        CameraSelectionKDTree tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
        tree.buildIndex();

        std::vector<float> distances;
        distances.reserve(pose_indices.size());
        for (size_t point = 0; point < pose_indices.size(); ++point) {
            if (cancelled())
                break;
            CameraSelectionSpacingResult result(cameras, pose_indices, point);
            tree.findNeighbors(result, positions.data() + point * 3, nanoflann::SearchParameters(0));
            if (const float squared = result.squared_distance(); std::isfinite(squared))
                distances.push_back(std::sqrt(squared));
            if ((point & 63U) == 0U)
                report(0.4F * static_cast<float>(point) / std::max<size_t>(pose_indices.size(), 1));
        }
        std::sort(distances.begin(), distances.end());
        const float spacing = distances.empty() ? 1.0F : std::max(distances[distances.size() / 2], 1.e-6F);
        const float threshold = std::clamp(overlap, 0.0F, 100.0F);
        if (threshold <= 0.0F) {
            for (const size_t index : candidate_order) {
                if (index < count && cameras[index].pose_valid) {
                    selected.push_back(index);
                    break;
                }
            }
        } else {
            const float radius = 1.5F * spacing * std::sqrt(std::max(0.0F, 100.0F / threshold - 1.0F));
            // Cells no smaller than the spacing keep their integer coordinates in range far from the origin.
            const float cell_size = std::max(radius, spacing);
            std::unordered_map<CameraSelectionGridCell, std::vector<size_t>, CameraSelectionGridCellHash> grid;
            const auto cell_for = [cell_size](const glm::vec3 point) {
                return CameraSelectionGridCell{
                    static_cast<int>(std::floor(point.x / cell_size)),
                    static_cast<int>(std::floor(point.y / cell_size)),
                    static_cast<int>(std::floor(point.z / cell_size))};
            };
            for (size_t step = 0; step < candidate_order.size(); ++step) {
                if (cancelled())
                    break;
                const size_t index = candidate_order[step];
                if (index >= count)
                    continue;
                const auto& candidate = cameras[index];
                if (!candidate.pose_valid)
                    continue;
                const auto cell = cell_for(candidate.center);
                bool keep = true;
                for (int x = -1; keep && x <= 1; ++x)
                    for (int y = -1; keep && y <= 1; ++y)
                        for (int z = -1; keep && z <= 1; ++z)
                            if (const auto found = grid.find({cell.x + x, cell.y + y, cell.z + z}); found != grid.end())
                                for (const auto prior : found->second)
                                    if (camera_selection_overlap(candidate, cameras[prior], spacing) >= threshold) {
                                        keep = false;
                                        break;
                                    }
                if (keep) {
                    selected.push_back(index);
                    grid[cell].push_back(index);
                }
                if ((step & 63U) == 0U)
                    report(0.4F + 0.5F * static_cast<float>(step) / std::max<size_t>(candidate_order.size(), 1));
            }
        }
        return selected;
    }

    template <class Cameras, class Cancelled, class Report>
    std::vector<size_t> distinct(const Cameras& cameras, const float overlap, Cancelled cancelled, Report report) {
        std::vector<size_t> order(cameras.size());
        std::iota(order.begin(), order.end(), size_t{0});
        return distinct_ordered(cameras, order, overlap, cancelled, report);
    }

    template <class Snapshot>
    float crop_coverage(const Snapshot& camera, const std::vector<glm::vec3>& points,
                        const glm::mat4& world_to_local, const glm::vec3 box_min,
                        const glm::vec3 box_max) {
        if (!camera.pose_valid || points.size() < 8)
            return 0.0F;
        const glm::vec3 local_center = glm::vec3(world_to_local * glm::vec4(camera.center, 1.0F));
        if (glm::all(glm::greaterThanEqual(local_center, box_min)) &&
            glm::all(glm::lessThanEqual(local_center, box_max)))
            return 100.0F;
        constexpr float near_z = 1.e-6F;
        std::array<glm::vec3, 8> view;
        for (size_t i = 0; i < view.size(); ++i)
            view[i] = glm::vec3(camera.world_to_camera * glm::vec4(points[i], 1.0F));
        float min_x = camera.width, max_x = 0.0F, min_y = camera.height, max_y = 0.0F;
        bool projected = false;
        const auto project = [&](const glm::vec3& p) {
            const float x = camera.focal_x * p.x / p.z + camera.center_x;
            const float y = camera.focal_y * p.y / p.z + camera.center_y;
            min_x = std::min(min_x, x);
            max_x = std::max(max_x, x);
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
            projected = true;
        };
        for (const auto& p : view)
            if (p.z >= near_z)
                project(p);
        // Corner order is x-major, then y, then z; differing one bit is an edge.
        for (size_t i = 0; i < view.size(); ++i) {
            for (const size_t bit : {size_t{1}, size_t{2}, size_t{4}}) {
                const size_t j = i ^ bit;
                if (j <= i || (view[i].z >= near_z) == (view[j].z >= near_z))
                    continue;
                const float t = (near_z - view[i].z) / (view[j].z - view[i].z);
                auto p = view[i] + t * (view[j] - view[i]);
                p.z = near_z;
                project(p);
            }
        }
        if (!projected)
            return 0.0F;
        const float width = std::max(0.0F, std::min(camera.width, max_x) - std::max(0.0F, min_x));
        const float height = std::max(0.0F, std::min(camera.height, max_y) - std::max(0.0F, min_y));
        return 100.0F * width * height / std::max(camera.width * camera.height, 1.e-6F);
    }
} // namespace lfs::core::camera_selection
