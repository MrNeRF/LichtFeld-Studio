/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "geometry/level_estimation.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nanoflann.hpp>
#include <numbers>
#include <random>
#include <unordered_set>

namespace lfs::geometry {
    namespace {
        using Vec = Eigen::Vector3d;

        constexpr std::size_t MIN_POINTS = 200;
        constexpr std::size_t MAX_POINTS = 400'000;
        constexpr std::size_t MAX_PATCHES = 12'000;
        constexpr std::size_t MIN_VIEWS = 5;
        constexpr std::size_t NEIGHBORS = 24;
        constexpr std::size_t DIRECTIONS = 6000;

        double sinDegrees(const double degrees) { return std::sin(degrees * std::numbers::pi / 180.0); }
        double cosDegrees(const double degrees) { return std::cos(degrees * std::numbers::pi / 180.0); }
        Vec toVec(const glm::vec3& v) { return {v.x, v.y, v.z}; }
        glm::vec3 toGlm(const Vec& v) { return {static_cast<float>(v.x()), static_cast<float>(v.y()), static_cast<float>(v.z())}; }
        bool finite(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

        // Tukey weight: 1 at zero, 0 from the limit on.
        double tukey(const double value, const double limit) {
            const double t = 1.0 - (value / limit) * (value / limit);
            return t > 0.0 ? t * t : 0.0;
        }

        template <typename T>
        T quantile(std::vector<T> values, const double fraction) {
            const auto at = values.begin() + static_cast<std::ptrdiff_t>(fraction * static_cast<double>(values.size() - 1));
            std::nth_element(values.begin(), at, values.end());
            return *at;
        }

        struct Cloud {
            std::vector<glm::vec3> points;
            [[nodiscard]] std::size_t kdtree_get_point_count() const { return points.size(); }
            [[nodiscard]] float kdtree_get_pt(const std::size_t i, const std::size_t axis) const { return points[i][static_cast<int>(axis)]; }
            template <class Box>
            bool kdtree_get_bbox(Box&) const { return false; }
        };
        using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, Cloud>, Cloud, 3>;

        struct Patch {
            Vec center;
            Vec normal;
        };

        // Small flat pieces of surface, spread evenly over space so that a richly textured wall does not
        // outweigh a plain floor.
        std::vector<Patch> flatPatches(const std::span<const glm::vec3> input) {
            Cloud cloud;
            const std::size_t stride = std::max<std::size_t>(1, (input.size() + MAX_POINTS - 1) / MAX_POINTS);
            cloud.points.reserve(input.size() / stride + 1);
            for (std::size_t i = 0; i < input.size(); i += stride)
                if (finite(input[i]))
                    cloud.points.push_back(input[i]);
            if (cloud.points.size() < MIN_POINTS)
                return {};

            // Stray points far outside must not decide the cell size.
            glm::vec3 low, high;
            for (int axis = 0; axis < 3; ++axis) {
                std::vector<float> values(cloud.points.size());
                std::ranges::transform(cloud.points, values.begin(), [axis](const glm::vec3& p) { return p[axis]; });
                low[axis] = quantile(values, 0.02);
                high[axis] = quantile(std::move(values), 0.98);
            }
            const glm::vec3 extent = high - low;
            const float cell = std::max({extent.x, extent.y, extent.z}) / 120.0f;
            if (!(cell > 0.0f))
                return {};
            const glm::vec3 box_low = low - 0.5f * extent - cell, box_high = high + 0.5f * extent + cell;

            std::vector<std::size_t> order;
            std::unordered_set<std::uint64_t> cells;
            for (std::size_t i = 0; i < cloud.points.size(); ++i) {
                const auto& p = cloud.points[i];
                if (glm::any(glm::lessThan(p, box_low)) || glm::any(glm::greaterThan(p, box_high)))
                    continue;
                const auto index = glm::uvec3((p - box_low) / cell);
                if (cells.insert((std::uint64_t{index.x} << 42) | (std::uint64_t{index.y} << 21) | index.z).second)
                    order.push_back(i);
            }
            std::ranges::shuffle(order, std::mt19937(1));
            order.resize(std::min(order.size(), MAX_PATCHES));

            const Tree tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(16));
            std::vector<Patch> patches;
            patches.reserve(order.size());
            std::array<std::uint32_t, NEIGHBORS> near;
            std::array<float, NEIGHBORS> distances;
            for (const auto index : order) {
                const auto& center = cloud.points[index];
                const auto found = tree.knnSearch(&center.x, NEIGHBORS, near.data(), distances.data());
                Vec mean = Vec::Zero();
                for (std::size_t i = 0; i < found; ++i)
                    mean += toVec(cloud.points[near[i]]);
                mean /= static_cast<double>(found);
                Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
                for (std::size_t i = 0; i < found; ++i) {
                    const Vec d = toVec(cloud.points[near[i]]) - mean;
                    scatter += d * d.transpose();
                }
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(scatter);
                const Vec spread = eigen.eigenvalues();
                // Flat, and not a line, whose normal is arbitrary.
                if (spread[0] < 0.05 * spread[1] && spread[1] > 0.1 * spread[2])
                    patches.push_back({toVec(center), eigen.eigenvectors().col(0)});
            }
            return patches;
        }

        double surfaceScore(const std::vector<Patch>& patches, const Vec& u) {
            if (patches.size() < MIN_POINTS)
                return 0.0;
            const double level = sinDegrees(12.0), upright = sinDegrees(10.0);
            double sum = 0.0;
            for (const auto& patch : patches) {
                const double c = std::abs(patch.normal.dot(u));
                sum += tukey(std::sqrt(std::max(0.0, 1.0 - c * c)), level) + tukey(c, upright);
            }
            return sum / static_cast<double>(patches.size());
        }

        // The wall directions, or any two axes, at right angles to u.
        std::array<Vec, 2> sideAxes(const std::vector<Patch>& patches, const Vec& u) {
            const Vec a = u.unitOrthogonal(), b = u.cross(a);
            std::array<double, 180> score{};
            for (const auto& patch : patches) {
                const double x = patch.normal.dot(a), y = patch.normal.dot(b);
                if (std::hypot(x, y) < 0.95)
                    continue;
                const double angle = std::atan2(y, x);
                for (std::size_t i = 0; i < score.size(); ++i)
                    score[i] += tukey(std::sin(2.0 * (angle - static_cast<double>(i) * std::numbers::pi / 360.0)), sinDegrees(12.0));
            }
            const double turn = static_cast<double>(std::ranges::max_element(score) - score.begin()) * std::numbers::pi / 360.0;
            return {Vec(std::cos(turn) * a + std::sin(turn) * b), Vec(-std::sin(turn) * a + std::cos(turn) * b)};
        }
    } // namespace

    std::optional<LevelEstimate> estimateLevel(const std::span<const glm::vec3> points, const std::span<const LevelView> views) {
        const auto patches = flatPatches(points);

        std::vector<Vec> rights, downs;
        std::size_t known = 0;
        for (const auto& view : views) {
            const Vec right = toVec(view.right), down = toVec(view.down);
            if (!right.allFinite() || !down.allFinite() || !(right.norm() > 0.0) || !(down.norm() > 0.0))
                continue;
            rights.push_back(right.normalized());
            downs.push_back(down.normalized());
            known += view.orientation_known;
        }
        const bool have_views = rights.size() >= MIN_VIEWS;
        const bool have_surfaces = patches.size() >= MIN_POINTS;
        if (!have_views && !have_surfaces)
            return std::nullopt;

        // A few photos upside down or aimed at the floor do not move the median.
        Vec prior = Vec::Zero();
        if (have_views) {
            for (int axis = 0; axis < 3; ++axis) {
                std::vector<double> values(downs.size());
                std::ranges::transform(downs, values.begin(), [axis](const Vec& d) { return d[axis]; });
                prior[axis] = quantile(std::move(values), 0.5);
            }
            if (prior.norm() > 1e-6)
                prior.normalize();
            else
                prior.setZero();
        }
        const bool have_prior = prior.squaredNorm() > 0.0;

        // Search directions near the photos' own down. A wall is about 90 degrees away and stays out.
        std::vector<Vec> directions;
        std::vector<double> scores;
        const double golden = std::numbers::pi * (3.0 - std::sqrt(5.0));
        for (std::size_t k = 0; k < DIRECTIONS; ++k) {
            const double y = 1.0 - (2.0 * static_cast<double>(k) + 1.0) / static_cast<double>(DIRECTIONS);
            const double r = std::sqrt(1.0 - y * y), phi = golden * static_cast<double>(k);
            const Vec u(std::cos(phi) * r, y, std::sin(phi) * r);
            if (have_prior ? u.dot(prior) <= cosDegrees(50.0) : u.y() < 0.0)
                continue;
            double score = surfaceScore(patches, u);
            if (have_views) {
                double level = 0.0;
                for (const auto& right : rights)
                    level += tukey(right.dot(u), sinDegrees(15.0));
                score += level / static_cast<double>(rights.size());
            }
            directions.push_back(u);
            scores.push_back(score);
        }
        const auto best = static_cast<std::size_t>(std::ranges::max_element(scores) - scores.begin());
        Vec u = directions[best];

        // Refine with narrowing limits. The surfaces take over from the photos, which people tilt by a
        // degree or two, only when they fix both tilt axes: parallel walls alone leave one open.
        constexpr double MIN_SURFACE_GAP = 0.1;
        double surface_gap = 0.0, support = 0.0;
        for (const double limit : {12.0, 12.0, 9.0, 9.0, 6.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0}) {
            Eigen::Matrix3d fit = Eigen::Matrix3d::Zero();
            if (have_surfaces) {
                std::size_t used = 0;
                for (const auto& patch : patches) {
                    const double c = std::abs(patch.normal.dot(u));
                    const double weight = tukey(std::sqrt(std::max(0.0, 1.0 - c * c)), sinDegrees(limit)) - tukey(c, sinDegrees(limit));
                    used += weight != 0.0;
                    fit += weight * patch.normal * patch.normal.transpose();
                }
                fit /= static_cast<double>(patches.size());
                support = static_cast<double>(used) / static_cast<double>(patches.size());
                const Vec values = fit.selfadjointView<Eigen::Lower>().eigenvalues();
                surface_gap = values[2] - values[1];
            }
            if (have_views) {
                const double share = limit > 5.0 || surface_gap < MIN_SURFACE_GAP ? 1.0 : 0.1;
                for (const auto& right : rights)
                    fit -= share / static_cast<double>(rights.size()) *
                           tukey(right.dot(u), sinDegrees(std::max(limit, 8.0))) * right * right.transpose();
            }
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(fit);
            const Vec next = eigen.eigenvectors().col(2);
            u = next.dot(u) < 0.0 ? Vec(-next) : next;
        }

        LevelEstimate result;
        const auto [side_a, side_b] = sideAxes(patches, u);
        std::vector<Vec> others{side_a, -side_a, side_b, -side_b};
        Vec likely = Vec::Zero();
        if (have_views) {
            // Phones held upright usually store the photo lying on its side with the floor on the right.
            // Try that first when the files do not say.
            for (std::size_t i = 0; i < rights.size(); ++i)
                likely += known * 2 < rights.size() ? rights[i] : downs[i];
        }
        std::ranges::stable_sort(others, std::greater{}, [&](const Vec& v) { return v.dot(likely); });
        others.insert(have_views ? others.end() : others.begin(), -u);
        result.down.push_back(toGlm(u));
        for (const auto& other : others)
            result.down.push_back(toGlm(other));

        if (!have_views)
            return result;
        std::size_t upside_down = 0;
        std::vector<double> tilts, rolls;
        for (std::size_t i = 0; i < rights.size(); ++i) {
            upside_down += downs[i].dot(u) < -0.2;
            tilts.push_back(downs[i].dot(u));
            rolls.push_back(std::abs(rights[i].dot(u)));
        }
        const auto count = static_cast<double>(rights.size());
        const bool orientation_known = static_cast<double>(known) >= 0.8 * count;
        if (orientation_known && static_cast<double>(upside_down) > 0.1 * count) {
            result.confidence = LevelConfidence::PhotosDisagree;
            return result;
        }
        double runner_up = 0.0;
        for (std::size_t i = 0; i < directions.size(); ++i)
            if (std::abs(directions[i].dot(u)) < cosDegrees(20.0))
                runner_up = std::max(runner_up, scores[i]);
        // A photo without a rotation tag may lie on its side, which makes a wall look like the floor.
        // Photos that mostly look steeply up or down cannot tell the two apart either.
        if (orientation_known && surface_gap >= MIN_SURFACE_GAP && support >= 0.15 && scores[best] >= 1.15 * runner_up &&
            quantile(std::move(rolls), 0.5) <= sinDegrees(8.0) && quantile(std::move(tilts), 0.5) >= cosDegrees(30.0))
            result.confidence = LevelConfidence::Reliable;
        return result;
    }

    std::optional<float> estimateFloorHeight(const std::span<const glm::vec3> points, const std::span<const LevelView> views,
                                             const glm::vec3& down) {
        const auto patches = flatPatches(points);
        if (patches.empty() || !finite(down) || !(glm::length(down) > 0.0f))
            return std::nullopt;
        const Vec up = -toVec(down).normalized();
        std::vector<double> all, level;
        for (const auto& patch : patches) {
            const double height = patch.center.dot(up);
            all.push_back(height);
            if (std::abs(patch.normal.dot(up)) > cosDegrees(10.0))
                level.push_back(height);
        }
        const double low = quantile(all, 0.01), high = quantile(std::move(all), 0.99);
        const double bin = (high - low) / 100.0;
        if (level.size() <= 20 || !(bin > 0.0))
            return std::nullopt;
        // Keeps a ceiling from passing for the floor.
        double top = std::numeric_limits<double>::infinity();
        std::vector<double> heights;
        for (const auto& view : views)
            if (finite(view.center))
                heights.push_back(toVec(view.center).dot(up));
        if (!heights.empty())
            top = quantile(std::move(heights), 0.5);

        std::array<double, 108> counts{};
        for (const double height : level) {
            const double at = (height - low) / bin + 4.0;
            if (height < top && at >= 1.0 && at < static_cast<double>(counts.size() - 1)) {
                const auto i = static_cast<std::size_t>(at);
                counts[i] += 1.0;
                counts[i - 1] += 0.5;
                counts[i + 1] += 0.5;
            }
        }
        // The lowest strong level wins: the strongest is often a table.
        const double enough = std::max(5.0, 0.25 * *std::ranges::max_element(counts));
        const auto first = std::ranges::find_if(counts, [enough](const double n) { return n >= enough; });
        if (first == counts.end())
            return std::nullopt;
        const auto peak = std::max_element(first, std::min(first + 4, counts.end()));
        const double center = low + (static_cast<double>(peak - counts.begin()) - 3.5) * bin;
        std::erase_if(level, [&](const double height) { return std::abs(height - center) >= 1.5 * bin; });
        if (level.empty())
            return std::nullopt;
        return static_cast<float>(quantile(std::move(level), 0.5));
    }
} // namespace lfs::geometry
