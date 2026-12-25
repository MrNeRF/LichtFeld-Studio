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
        constexpr double kTightLogError = 0.055; // Coherent surrounded bias threshold (~5.7%, catches aerial craters).
        constexpr size_t kMinTightNeighbors = 8;
        constexpr double kTightMajority = 0.75;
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
        return size_t(std::ranges::count_if(evidence_, [](const Evidence& e) {
            return e.contradicted_cells > 0 || e.learned_contradicted_cells > 0;
        }));
    }

    SparseDepthCheck::GridEvidence SparseDepthCheck::examineDepth(const SparseCheckView& view,
                                                                  const core::Tensor& depth,
                                                                  const std::span<const glm::dvec3> landmarks) {
        GridEvidence out;
        if (view.width <= 0 || view.height <= 0 || !(view.fx > 0 && view.fy > 0) || !usable(depth, view.width, view.height))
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
        out.median_log_bias.assign(cells, 0.f);

        std::vector<std::pair<double, const Sample*>> found;
        std::array<double, kMaxNeighbors> directions{};
        std::array<float, kMaxNeighbors> bias_buf{};
        std::array<float, kMaxNeighbors> tight_bias_buf{};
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
                size_t behind_tight = 0;
                double closest = std::numeric_limits<double>::infinity();
                double closest_tight = std::numeric_limits<double>::infinity();
                std::array<double, kMaxNeighbors> tight_directions{};
                for (const auto& [distance, sample] : found) {
                    if (sample->log_error > kMaxLogError) {
                        bias_buf[behind] = sample->log_error;
                        directions[behind++] = std::atan2(sample->y - y, sample->x - x);
                        closest = std::min(closest, double(sample->landmark_depth));
                    }
                    if (sample->log_error > kTightLogError) {
                        tight_bias_buf[behind_tight] = sample->log_error;
                        tight_directions[behind_tight++] = std::atan2(sample->y - y, sample->x - x);
                        closest_tight = std::min(closest_tight, double(sample->landmark_depth));
                    }
                }
                const size_t cell = size_t(row) * size_t(out.cols) + size_t(col);
                auto median_of = [](std::array<float, kMaxNeighbors>& vals, const size_t count) -> float {
                    if (count == 0)
                        return 0.f;
                    const size_t mid = count / 2;
                    std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(mid), vals.begin() + std::ptrdiff_t(count));
                    return vals[mid];
                };
                auto surrounded = [](std::array<double, kMaxNeighbors>& dirs, const size_t count) -> bool {
                    if (count < 3)
                        return false;
                    std::sort(dirs.begin(), dirs.begin() + std::ptrdiff_t(count));
                    double gap = dirs[0] + 2.0 * std::numbers::pi - dirs[count - 1];
                    for (size_t k = 1; k < count; ++k)
                        gap = std::max(gap, dirs[k] - dirs[k - 1]);
                    return gap < std::numbers::pi;
                };
                if (double(behind) >= kMajority * double(found.size()) && surrounded(directions, behind)) {
                    out.verdict[cell] = Verdict::Contradicted;
                    out.nearest_contradiction[cell] = float(closest);
                    out.median_log_bias[cell] = median_of(bias_buf, behind);
                    ++out.contradicted_cells;
                    continue;
                }
                if (found.size() >= kMinTightNeighbors &&
                    double(behind_tight) >= kTightMajority * double(found.size()) &&
                    surrounded(tight_directions, behind_tight)) {
                    out.verdict[cell] = Verdict::Contradicted;
                    out.nearest_contradiction[cell] = float(closest_tight);
                    out.median_log_bias[cell] = median_of(tight_bias_buf, behind_tight);
                    ++out.contradicted_cells;
                    continue;
                }
                if (double(found.size() - behind_tight) >= kMajority * double(found.size())) {
                    out.verdict[cell] = Verdict::Agrees;
                    continue;
                }
            }
        }
        return out;
    }

    SparseDepthCheck::Evidence SparseDepthCheck::examine(const SparseCheckView& view,
                                                         const std::span<const glm::dvec3> landmarks) const {
        Evidence out;
        if (view.width <= 0 || view.height <= 0 || !(view.fx > 0 && view.fy > 0) || !view.depth)
            return out;
        const auto depth = view.depth();
        out.final_grid = examineDepth(view, depth, landmarks);
        out.cols = out.final_grid.cols;
        out.rows = out.final_grid.rows;
        out.contradicted_cells = out.final_grid.contradicted_cells;
        // When MVS refined high-texture landmark pixels while leaving smooth gaps at raw
        // learned depth (confidence <= 0), evaluate the pre-MVS learned depth against the
        // same landmarks so unrefined crater pixels between landmarks are still detected.
        if (view.learned_depth && usable(view.confidence, view.width, view.height)) {
            const auto learned = view.learned_depth();
            out.learned_grid = examineDepth(view, learned, landmarks);
            out.learned_contradicted_cells = out.learned_grid.contradicted_cells;
        }
        return out;
    }

    SparseDepthCheck::Verdict SparseDepthCheck::verdictAt(const GridEvidence& grid, const int x, const int y,
                                                          const float depth) {
        if (grid.verdict.empty())
            return Verdict::Unknown;
        const size_t cell = size_t(y / kCellPixels) * size_t(grid.cols) + size_t(x / kCellPixels);
        // An object in front of every contradicting landmark does not belong to the wrong surface.
        if (grid.verdict[cell] == Verdict::Contradicted && depth < grid.nearest_contradiction[cell])
            return Verdict::Unknown;
        return grid.verdict[cell];
    }

    SparseDepthCheck::Verdict SparseDepthCheck::learnedVerdictAt(const GridEvidence& grid, const int x, const int y,
                                                                 const float depth, const float learned_depth,
                                                                 const float confidence) {
        if (grid.verdict.empty() || !positive(depth))
            return Verdict::Unknown;
        const size_t cell = size_t(y / kCellPixels) * size_t(grid.cols) + size_t(x / kCellPixels);
        if (grid.verdict[cell] != Verdict::Contradicted)
            return grid.verdict[cell];
        if (depth < grid.nearest_contradiction[cell])
            return Verdict::Unknown;
        if (confidence <= 0.f)
            return Verdict::Contradicted;
        // For MVS-refined pixels (confidence > 0) seeded by a contradicted learned prior,
        // keep pixels that moved forward to the landmark surface and reject only those that
        // remained trapped behind the landmarks near the contradicted seed depth.
        if (positive(learned_depth)) {
            const double implied_behind = std::log(double(depth) / double(learned_depth)) +
                                          double(grid.median_log_bias[cell]);
            if (implied_behind > kTightLogError)
                return Verdict::Contradicted;
        }
        return Verdict::Unknown;
    }

    core::Tensor SparseDepthCheck::maskDepth(const size_t view, const core::Tensor& depth) const {
        const auto& camera = views_.at(view);
        const auto& evidence = evidence_.at(view);
        if ((evidence.contradicted_cells == 0 && evidence.learned_contradicted_cells == 0) ||
            !usable(depth, camera.width, camera.height))
            return depth;
        const float* conf =
            (evidence.learned_contradicted_cells > 0 && usable(camera.confidence, camera.width, camera.height))
                ? camera.confidence.ptr<float>()
                : nullptr;
        core::Tensor learned_t;
        const float* learned_ptr = nullptr;
        if (conf && camera.learned_depth) {
            learned_t = camera.learned_depth();
            if (usable(learned_t, camera.width, camera.height))
                learned_ptr = learned_t.ptr<float>();
        }
        auto out = core::Tensor::empty_unpinned({size_t(camera.height), size_t(camera.width)});
        const float* source = depth.ptr<float>();
        float* target = out.ptr<float>();
        for (int y = 0; y < camera.height; ++y) {
            for (int x = 0; x < camera.width; ++x) {
                const size_t i = size_t(y) * size_t(camera.width) + size_t(x);
                const bool final_bad = verdictAt(evidence.final_grid, x, y, source[i]) == Verdict::Contradicted;
                const bool learned_bad =
                    conf &&
                    learnedVerdictAt(evidence.learned_grid, x, y, source[i],
                                     learned_ptr ? learned_ptr[i] : 0.f, conf[i]) == Verdict::Contradicted;
                target[i] = (final_bad || learned_bad) ? 0.f : source[i];
            }
        }
        return out;
    }

    std::vector<uint8_t> SparseDepthCheck::contradictedPoints(const std::span<const float> xyz,
                                                              const std::stop_token stop) const {
        const size_t count = xyz.size() / 3;
        std::vector<uint8_t> flags(count, 0);
        std::vector<std::atomic<uint32_t>> against(count), in_favor(count);

        const auto pixel_verdict = [](const Evidence& evidence, const float* conf, const float* learned_ptr,
                                      const int width, const int x, const int y, const float placed) {
            if (conf && !evidence.learned_grid.verdict.empty()) {
                const size_t idx = size_t(y) * size_t(width) + size_t(x);
                const Verdict lv = learnedVerdictAt(evidence.learned_grid, x, y, placed,
                                                    learned_ptr ? learned_ptr[idx] : 0.f, conf[idx]);
                if (lv == Verdict::Contradicted)
                    return Verdict::Contradicted;
            }
            return verdictAt(evidence.final_grid, x, y, placed);
        };

        const auto vote = [&](const size_t v, const Verdict wanted, std::vector<std::atomic<uint32_t>>& votes,
                              const bool candidates_only) {
            const auto& view = views_[v];
            const auto& evidence = evidence_[v];
            if (evidence.final_grid.verdict.empty() || stop.stop_requested())
                return;
            const auto depth = view.depth();
            if (!usable(depth, view.width, view.height))
                return;
            const float* z = depth.ptr<float>();
            const float* conf =
                (!evidence.learned_grid.verdict.empty() && usable(view.confidence, view.width, view.height))
                    ? view.confidence.ptr<float>()
                    : nullptr;
            core::Tensor learned_t;
            const float* learned_ptr = nullptr;
            if (conf && view.learned_depth) {
                learned_t = view.learned_depth();
                if (usable(learned_t, view.width, view.height))
                    learned_ptr = learned_t.ptr<float>();
            }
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
                if (pixel_verdict(evidence, conf, learned_ptr, view.width, x, y, placed) == wanted)
                    votes[i].fetch_add(1, std::memory_order_relaxed);
            }
        };

        tbb::parallel_for(size_t{0}, views_.size(), [&](const size_t v) {
            if (evidence_[v].contradicted_cells || evidence_[v].learned_contradicted_cells)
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
