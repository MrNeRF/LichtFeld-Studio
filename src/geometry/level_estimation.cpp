/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "geometry/level_estimation.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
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
        Vec toVec(const glm::dvec3& v) { return {v.x, v.y, v.z}; }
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

        double surfaceScore(const std::span<const LevelPatch> patches, const Vec& u, const double level_weight) {
            if (patches.size() < MIN_POINTS)
                return 0.0;
            const double level = sinDegrees(12.0), upright = sinDegrees(10.0);
            double sum = 0.0;
            for (const auto& patch : patches) {
                const double c = std::abs(toVec(patch.normal).dot(u));
                sum += level_weight * tukey(std::sqrt(std::max(0.0, 1.0 - c * c)), level) + tukey(c, upright);
            }
            return sum / static_cast<double>(patches.size());
        }

        // The wall directions, or any two axes, at right angles to u.
        std::array<Vec, 2> sideAxes(const std::span<const LevelPatch> patches, const Vec& u) {
            const Vec a = u.unitOrthogonal(), b = u.cross(a);
            std::array<double, 180> score{};
            for (const auto& patch : patches) {
                const double x = toVec(patch.normal).dot(a), y = toVec(patch.normal).dot(b);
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

    std::vector<LevelPatch> findFlatPatches(const std::span<const glm::vec3> points) {
        std::vector<glm::dvec3> kept;
        const std::size_t stride = std::max<std::size_t>(1, (points.size() + MAX_POINTS - 1) / MAX_POINTS);
        kept.reserve(points.size() / stride + 1);
        for (std::size_t i = 0; i < points.size(); i += stride)
            if (finite(points[i]))
                kept.emplace_back(points[i]);
        if (kept.size() < MIN_POINTS)
            return {};

        // Stray points far outside must not decide the cell size. In double, because the extent of finite
        // float coordinates may not fit a float.
        glm::dvec3 low, high;
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<double> values(kept.size());
            std::ranges::transform(kept, values.begin(), [axis](const glm::dvec3& p) { return p[axis]; });
            low[axis] = quantile(values, 0.02);
            high[axis] = quantile(std::move(values), 0.98);
        }
        const glm::dvec3 extent = high - low;
        const double cell = std::max({extent.x, extent.y, extent.z}) / 120.0;
        if (!std::isfinite(cell) || !(cell > 0.0))
            return {};
        const glm::dvec3 box_low = low - 0.5 * extent - cell, box_high = high + 0.5 * extent + cell;

        // Counted in cells from the corner of the box, so every coordinate lies between 0 and 243. This also
        // keeps the precision of a scene that is far from its origin.
        Cloud cloud;
        std::vector<std::size_t> order;
        std::unordered_set<std::uint64_t> cells;
        std::erase_if(kept, [&](const glm::dvec3& p) {
            return glm::any(glm::lessThan(p, box_low)) || glm::any(glm::greaterThan(p, box_high));
        });
        for (const auto& p : kept) {
            const glm::dvec3 local = (p - box_low) / cell;
            const glm::uvec3 index(local);
            if (cells.insert((std::uint64_t{index.x} << 42) | (std::uint64_t{index.y} << 21) | index.z).second)
                order.push_back(cloud.points.size());
            cloud.points.emplace_back(local);
        }
        if (cloud.points.empty())
            return {};
        std::ranges::shuffle(order, std::mt19937(1));
        order.resize(std::min(order.size(), MAX_PATCHES));

        const Tree tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(16));
        std::vector<LevelPatch> patches;
        patches.reserve(order.size());
        std::array<std::uint32_t, NEIGHBORS> near;
        std::array<float, NEIGHBORS> distances;
        for (const auto index : order) {
            const auto found = tree.knnSearch(&cloud.points[index].x, NEIGHBORS, near.data(), distances.data());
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
            if (spread[0] < 0.05 * spread[1] && spread[1] > 0.1 * spread[2]) {
                const Vec normal = eigen.eigenvectors().col(0);
                patches.push_back({kept[index], {normal.x(), normal.y(), normal.z()}});
            }
        }
        return patches;
    }

    std::optional<LevelEstimate> estimateLevel(const std::span<const LevelPatch> patches, const std::span<const LevelView> views) {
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
        const double cone = cosDegrees(50.0);
        // Photos that all look the same way fix only the roll. The small pull toward their own down settles
        // the pitch then, and is too weak to matter where surfaces or other photos have a say.
        constexpr double PRIOR_PULL = 0.05;
        // Without photos every surface direction of a room explains it equally well, so prefer the largest.
        // Any weight up to 2 would still stand a ground of two gentle slopes on edge, along their ridge.
        const double level_weight = have_views ? 1.0 : 3.0;
        std::vector<Vec> directions;
        std::vector<double> scores;
        const double golden = std::numbers::pi * (3.0 - std::sqrt(5.0));
        for (std::size_t k = 0; k < DIRECTIONS; ++k) {
            const double y = 1.0 - (2.0 * static_cast<double>(k) + 1.0) / static_cast<double>(DIRECTIONS);
            const double r = std::sqrt(1.0 - y * y), phi = golden * static_cast<double>(k);
            const Vec u(std::cos(phi) * r, y, std::sin(phi) * r);
            if (have_prior ? u.dot(prior) <= cone : u.y() < 0.0)
                continue;
            double score = surfaceScore(patches, u, level_weight) + PRIOR_PULL * u.dot(prior);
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
        double surface_gap = 0.0, support = 0.0, upright = 0.0;
        bool was_fixed = false;
        for (const double limit : {12.0, 12.0, 9.0, 9.0, 6.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0}) {
            Eigen::Matrix3d fit = Eigen::Matrix3d::Zero();
            if (have_surfaces) {
                std::size_t used = 0, walls = 0;
                for (const auto& patch : patches) {
                    const double c = std::abs(toVec(patch.normal).dot(u));
                    const double weight = tukey(std::sqrt(std::max(0.0, 1.0 - c * c)), sinDegrees(limit)) - tukey(c, sinDegrees(limit));
                    used += weight != 0.0;
                    walls += weight < 0.0;
                    fit += weight * toVec(patch.normal) * toVec(patch.normal).transpose();
                }
                fit /= static_cast<double>(patches.size());
                support = static_cast<double>(used) / static_cast<double>(patches.size());
                upright = static_cast<double>(walls) / static_cast<double>(patches.size());
                const Vec values = fit.selfadjointView<Eigen::Lower>().eigenvalues();
                surface_gap = values[2] - values[1];
            }
            if (have_views) {
                const double share = limit > 5.0 || surface_gap < MIN_SURFACE_GAP ? 1.0 : 0.1;
                for (const auto& right : rights)
                    fit -= share / static_cast<double>(rights.size()) *
                           tukey(right.dot(u), sinDegrees(std::max(limit, 8.0))) * right * right.transpose();
            }
            const Vec values = fit.selfadjointView<Eigen::Lower>().eigenvalues();
            const double gap = values[2] - values[1];
            // The largest eigenvector is noise along every axis that neither surfaces nor photos fix. Hold
            // those axes where the photos, or without them the search, put the direction.
            constexpr double MIN_GAP = 0.02;
            if (gap >= MIN_GAP)
                was_fixed = true;
            else if (was_fixed)
                break; // The narrower limit lost what fixed the direction, as on a gentle slope.
            const Vec hold = have_prior ? prior : u;
            fit += std::max(0.0, MIN_GAP - gap) * hold * hold.transpose();
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(fit);
            Vec next = eigen.eigenvectors().col(2);
            if (next.dot(u) < 0.0)
                next = -next;
            // Leaving the search cone takes evidence: photos aimed steeply down do lie that far from it.
            // Without photos, nothing outside the current limit took part in the fit.
            if (have_prior ? gap < MIN_GAP && next.dot(prior) <= cone : next.dot(u) < cosDegrees(limit))
                break;
            u = next;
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
        // One slope seen by level photos looks like a level floor seen by tilted ones, unless walls or photos
        // to different sides settle the tilt.
        Eigen::Matrix3d turns = Eigen::Matrix3d::Zero();
        for (const auto& right : rights)
            turns += right * right.transpose() / count;
        const Vec spread = turns.selfadjointView<Eigen::Lower>().eigenvalues();
        const bool tilt_settled = upright >= 0.05 || spread[1] - spread[0] >= 0.05;
        // A photo without a rotation tag may lie on its side, which makes a wall look like the floor.
        // Photos that mostly look steeply up or down cannot tell the two apart either.
        if (orientation_known && tilt_settled && surface_gap >= MIN_SURFACE_GAP && support >= 0.15 && scores[best] >= 1.15 * runner_up &&
            quantile(std::move(rolls), 0.5) <= sinDegrees(8.0) && quantile(std::move(tilts), 0.5) >= cosDegrees(30.0))
            result.confidence = LevelConfidence::Reliable;
        return result;
    }

    std::optional<float> estimateFloorHeight(const std::span<const LevelPatch> patches, const std::span<const LevelView> views,
                                             const glm::vec3& down) {
        if (patches.empty() || !finite(down) || !(toVec(down).norm() > 0.0))
            return std::nullopt;
        const Vec up = -toVec(down).normalized();
        const auto toHeight = [](const double height) -> std::optional<float> {
            if (std::abs(height) > static_cast<double>(std::numeric_limits<float>::max()))
                return std::nullopt;
            return static_cast<float>(height);
        };
        std::vector<double> all, level;
        for (const auto& patch : patches) {
            const double height = toVec(patch.center).dot(up);
            all.push_back(height);
            if (std::abs(toVec(patch.normal).dot(up)) > cosDegrees(10.0))
                level.push_back(height);
        }
        const double low = quantile(all, 0.01), high = quantile(std::move(all), 0.99);
        const double bin = (high - low) / 100.0;
        if (level.size() <= 20)
            return std::nullopt;
        // Keeps a ceiling from passing for the floor.
        double top = std::numeric_limits<double>::infinity();
        std::vector<double> heights;
        for (const auto& view : views)
            if (finite(view.center))
                heights.push_back(toVec(view.center).dot(up));
        if (!heights.empty())
            top = quantile(std::move(heights), 0.5);
        if (!(bin > 0.0)) // Everything lies in one exact plane.
            return low < top ? toHeight(low) : std::nullopt;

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
        const auto peak = std::max_element(first, first + std::min<std::ptrdiff_t>(4, counts.end() - first));
        const double center = low + (static_cast<double>(peak - counts.begin()) - 3.5) * bin;
        std::erase_if(level, [&](const double height) { return std::abs(height - center) >= 1.5 * bin; });
        if (level.empty())
            return std::nullopt;
        return toHeight(quantile(std::move(level), 0.5));
    }
} // namespace lfs::geometry
