/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "depth_sparse_check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>
#include <tbb/parallel_for.h>
#include <utility>

namespace lfs::slam {
    namespace {
        constexpr int kCellPixels = 8;
        constexpr double kNeighborRadius = 0.08; // In normalized image units, about 4.6 degrees.
        constexpr size_t kMaxNeighbors = 16;
        constexpr size_t kMinNeighbors = 6;
        constexpr double kMajority = 0.6;
        constexpr double kMaxLogError = 0.15;    // Well above the noise of calibrated depth and landmarks.
        constexpr double kSameSurfaceLog = 0.08; // A view placed a point when its depth is this close.

        bool usable(const core::Tensor& depth, const int width, const int height) {
            return depth.is_valid() && depth.device() == core::Device::CPU && depth.is_contiguous() &&
                   depth.dtype() == core::DataType::Float32 && depth.numel() == size_t(width) * size_t(height);
        }

        bool positive(const double value) { return std::isfinite(value) && value > 0; }

        struct Sample {
            double x = 0, y = 0;
            float landmark_depth = 0;
            float log_error = 0; // Positive where the depth map lies behind the landmark.
        };
    } // namespace

    SparseDepthCheck::SparseDepthCheck(std::vector<SparseCheckView> views, const std::span<const glm::dvec3> landmarks,
                                       const std::stop_token stop)
        : views_(std::move(views)),
          evidence_(views_.size()) {
        tbb::parallel_for(size_t{0}, views_.size(), [&](const size_t i) {
            if (!stop.stop_requested())
                evidence_[i] = examine(views_[i], landmarks);
        });
    }

    size_t SparseDepthCheck::contradictedViews() const {
        return size_t(std::ranges::count_if(evidence_, [](const Evidence& e) { return e.contradicted_cells > 0; }));
    }

    SparseDepthCheck::Evidence SparseDepthCheck::examine(const SparseCheckView& view,
                                                         const std::span<const glm::dvec3> landmarks) const {
        Evidence out;
        if (view.width <= 0 || view.height <= 0 || !(view.fx > 0 && view.fy > 0) || !view.depth)
            return out;
        const auto depth = view.depth();
        if (!usable(depth, view.width, view.height))
            return out;
        const float* z = depth.ptr<float>();

        // Landmarks binned by the search radius, so a query only visits its 3x3 surrounding bins.
        const double radius_x = kNeighborRadius * view.fx, radius_y = kNeighborRadius * view.fy;
        const int bin_cols = int(view.width / radius_x) + 1, bin_rows = int(view.height / radius_y) + 1;
        std::vector<std::vector<Sample>> bins(size_t(bin_cols) * size_t(bin_rows));
        const glm::dmat3 world_to_camera = glm::transpose(view.rotation);
        for (const auto& landmark : landmarks) {
            const glm::dvec3 pc = world_to_camera * (landmark - view.center);
            if (!positive(pc.z))
                continue;
            const double x = view.fx * pc.x / pc.z + view.cx, y = view.fy * pc.y / pc.z + view.cy;
            if (!(x >= 0 && y >= 0 && x <= view.width - 1 && y <= view.height - 1))
                continue;
            const float predicted = z[size_t(std::lround(y)) * size_t(view.width) + size_t(std::lround(x))];
            if (!positive(predicted))
                continue;
            const int bx = std::min(int(x / radius_x), bin_cols - 1), by = std::min(int(y / radius_y), bin_rows - 1);
            bins[size_t(by) * size_t(bin_cols) + size_t(bx)].push_back(
                {x, y, float(pc.z), float(std::log(double(predicted) / pc.z))});
        }

        out.cols = (view.width + kCellPixels - 1) / kCellPixels;
        out.rows = (view.height + kCellPixels - 1) / kCellPixels;
        const size_t cells = size_t(out.cols) * size_t(out.rows);
        out.verdict.assign(cells, Verdict::Unknown);
        out.nearest_contradiction.assign(cells, 0.f);

        std::vector<std::pair<double, const Sample*>> found;
        std::array<double, kMaxNeighbors> directions{};
        for (int row = 0; row < out.rows; ++row) {
            for (int col = 0; col < out.cols; ++col) {
                const double x = std::min((col + 0.5) * kCellPixels, view.width - 1.0);
                const double y = std::min((row + 0.5) * kCellPixels, view.height - 1.0);
                const int bx = std::min(int(x / radius_x), bin_cols - 1), by = std::min(int(y / radius_y), bin_rows - 1);
                found.clear();
                for (int j = std::max(0, by - 1); j <= std::min(bin_rows - 1, by + 1); ++j) {
                    for (int i = std::max(0, bx - 1); i <= std::min(bin_cols - 1, bx + 1); ++i) {
                        for (const auto& sample : bins[size_t(j) * size_t(bin_cols) + size_t(i)]) {
                            const double distance = std::hypot((sample.x - x) / radius_x, (sample.y - y) / radius_y);
                            if (distance <= 1.0)
                                found.emplace_back(distance, &sample);
                        }
                    }
                }
                if (found.size() < kMinNeighbors)
                    continue;
                if (found.size() > kMaxNeighbors) {
                    std::ranges::nth_element(found, found.begin() + kMaxNeighbors, {}, &std::pair<double, const Sample*>::first);
                    found.resize(kMaxNeighbors);
                }

                size_t behind = 0;
                double closest = std::numeric_limits<double>::infinity();
                for (const auto& [distance, sample] : found) {
                    if (sample->log_error > kMaxLogError) {
                        directions[behind++] = std::atan2(sample->y - y, sample->x - x);
                        closest = std::min(closest, double(sample->landmark_depth));
                    }
                }
                const size_t cell = size_t(row) * size_t(out.cols) + size_t(col);
                if (double(found.size() - behind) >= kMajority * double(found.size())) {
                    out.verdict[cell] = Verdict::Agrees;
                    continue;
                }
                if (double(behind) < kMajority * double(found.size()))
                    continue;
                // The landmarks must surround the cell: a narrow object says nothing about what is beside it.
                std::sort(directions.begin(), directions.begin() + behind);
                double gap = directions[0] + 2.0 * std::numbers::pi - directions[behind - 1];
                for (size_t k = 1; k < behind; ++k)
                    gap = std::max(gap, directions[k] - directions[k - 1]);
                if (gap >= std::numbers::pi)
                    continue;
                out.verdict[cell] = Verdict::Contradicted;
                out.nearest_contradiction[cell] = float(closest);
                ++out.contradicted_cells;
            }
        }
        return out;
    }

    SparseDepthCheck::Verdict SparseDepthCheck::verdictAt(const Evidence& evidence, const int x, const int y,
                                                          const float depth) {
        const size_t cell = size_t(y / kCellPixels) * size_t(evidence.cols) + size_t(x / kCellPixels);
        // An object in front of every contradicting landmark does not belong to the wrong surface.
        if (evidence.verdict[cell] == Verdict::Contradicted && depth < evidence.nearest_contradiction[cell])
            return Verdict::Unknown;
        return evidence.verdict[cell];
    }

    core::Tensor SparseDepthCheck::maskDepth(const size_t view, const core::Tensor& depth) const {
        const auto& camera = views_.at(view);
        const auto& evidence = evidence_.at(view);
        if (!evidence.contradicted_cells || !usable(depth, camera.width, camera.height))
            return depth;
        auto out = core::Tensor::empty_unpinned({size_t(camera.height), size_t(camera.width)});
        const float* source = depth.ptr<float>();
        float* target = out.ptr<float>();
        for (int y = 0; y < camera.height; ++y) {
            for (int x = 0; x < camera.width; ++x) {
                const size_t i = size_t(y) * size_t(camera.width) + size_t(x);
                target[i] = verdictAt(evidence, x, y, source[i]) == Verdict::Contradicted ? 0.f : source[i];
            }
        }
        return out;
    }

    std::vector<uint8_t> SparseDepthCheck::contradictedPoints(const std::span<const float> xyz,
                                                              const std::stop_token stop) const {
        const size_t count = xyz.size() / 3;
        std::vector<uint8_t> flags(count, 0);
        std::vector<std::atomic<uint32_t>> against(count), in_favor(count);

        const auto vote = [&](const size_t v, const Verdict wanted, std::vector<std::atomic<uint32_t>>& votes,
                              const bool candidates_only) {
            const auto& view = views_[v];
            const auto& evidence = evidence_[v];
            if (evidence.verdict.empty() || stop.stop_requested())
                return;
            const auto depth = view.depth();
            if (!usable(depth, view.width, view.height))
                return;
            const float* z = depth.ptr<float>();
            const glm::dmat3 world_to_camera = glm::transpose(view.rotation);
            for (size_t i = 0; i < count; ++i) {
                if (candidates_only && against[i].load(std::memory_order_relaxed) == 0)
                    continue;
                const glm::dvec3 pc =
                    world_to_camera * (glm::dvec3(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]) - view.center);
                if (!positive(pc.z))
                    continue;
                const double px = view.fx * pc.x / pc.z + view.cx, py = view.fy * pc.y / pc.z + view.cy;
                if (!(px >= 0 && py >= 0 && px <= view.width - 1 && py <= view.height - 1))
                    continue;
                const int x = int(std::lround(px)), y = int(std::lround(py));
                const float placed = z[size_t(y) * size_t(view.width) + size_t(x)];
                if (!positive(placed) || std::abs(std::log(double(placed) / pc.z)) > kSameSurfaceLog)
                    continue;
                if (verdictAt(evidence, x, y, placed) == wanted)
                    votes[i].fetch_add(1, std::memory_order_relaxed);
            }
        };

        tbb::parallel_for(size_t{0}, views_.size(), [&](const size_t v) {
            if (evidence_[v].contradicted_cells)
                vote(v, Verdict::Contradicted, against, false);
        });
        if (std::ranges::none_of(against, [](const auto& votes) { return votes.load(std::memory_order_relaxed) > 0; }))
            return flags;
        tbb::parallel_for(size_t{0}, views_.size(), [&](const size_t v) { vote(v, Verdict::Agrees, in_favor, true); });
        if (stop.stop_requested())
            return flags;
        for (size_t i = 0; i < count; ++i)
            flags[i] = against[i].load(std::memory_order_relaxed) > 2 * in_favor[i].load(std::memory_order_relaxed);
        return flags;
    }
} // namespace lfs::slam
