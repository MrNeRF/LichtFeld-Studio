/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "geometry/model_registration.hpp"

#include <Eigen/Dense>
#include <nanoflann.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>

namespace lfs::geometry {
    namespace {
        using Vec3 = Eigen::Vector3f;
        using Mat3 = Eigen::Matrix3f;

        constexpr std::size_t MIN_POINTS = 200;
        // Reference surface patches used for matching. The voxel size follows from it.
        constexpr std::size_t REFERENCE_PATCHES = 8'000;
        // The moving model is matched at patch counts from MIN to MAX, one halving per step, which
        // sweeps the unknown scale in steps of sqrt(2).
        constexpr std::size_t MIN_LADDER_PATCHES = 700;
        constexpr std::size_t MAX_LADDER_PATCHES = 48'000;
        constexpr float NORMAL_RADIUS = 3.5f; // In voxels, as in KISS-Matcher.
        constexpr float FEATURE_RADIUS = 5.0f;
        constexpr std::size_t MAX_KEYPOINTS = 5'000;
        constexpr std::size_t MAX_MATCHES = 2'000;
        // Half a ladder step plus descriptor tolerance, then the agreement within one clique.
        constexpr float LADDER_LOG_SCALE = 0.30f;
        constexpr float CLIQUE_LOG_SCALE = 0.08f;
        constexpr std::size_t PIVOTS = 400;
        constexpr std::size_t CLIQUES_PER_PIVOT = 4;
        constexpr std::size_t HYPOTHESES_PER_LEVEL = 30;
        constexpr std::size_t REFINED_HYPOTHESES = 24;
        constexpr std::size_t LEADERS = 6;
        constexpr std::size_t RIVALS = 3;
        constexpr std::size_t FINALISTS = 4;
        constexpr float POLISH_RADIUS = 0.8f;
        // Acceptance, calibrated in test_model_registration.cpp.
        constexpr double MIN_SIMILARITY = 0.07;
        constexpr double MIN_OVERLAP = 0.20;
        constexpr double MIN_LEAD = 1.35;
        // Smallest eigenvalue of the normalized point-to-plane system. Planes, tubes and corridors stay
        // below 0.0005, captures of a real interior from 0.006 up even when they share little.
        constexpr double MIN_OBSERVABILITY = 0.005;
        // Largest last update of the final pose, in match radii. Photos of an open rubble field needed over 50
        // steps, and were several percent off in scale while still moving by 0.06 per step.
        constexpr double MAX_LAST_STEP = 0.01;

        struct Similarity {
            float scale = 1.0f;
            Mat3 rotation = Mat3::Identity();
            Vec3 translation = Vec3::Zero();

            Vec3 operator()(const Vec3& p) const { return scale * (rotation * p) + translation; }
        };

        // Unwinds a stopped search from any depth. Never leaves this file.
        struct Stopped {};
        void throwIfStopped(const std::stop_token& stop) {
            if (stop.stop_requested())
                throw Stopped{};
        }
        // For the body of a long plain loop.
        void pollStop(const std::size_t i, const std::stop_token& stop) {
            if (i % 16'384 == 0)
                throwIfStopped(stop);
        }

        // Rethrows the first exception of any worker on the calling thread, and stops between grains.
        template <typename F>
        void parallelFor(const std::size_t count, const std::stop_token& stop, F&& body) {
            throwIfStopped(stop);
            const std::size_t workers = std::min<std::size_t>(
                std::max(1u, std::thread::hardware_concurrency()), std::max<std::size_t>(1, count / 64));
            const std::size_t grain = std::max<std::size_t>(1, std::min<std::size_t>(256, count / (workers * 8)));
            std::atomic<std::size_t> next{0};
            std::atomic<bool> failed{false};
            std::exception_ptr failure;
            std::mutex failure_mutex;
            const auto run = [&]() noexcept {
                try {
                    for (std::size_t begin = next.fetch_add(grain); begin < count; begin = next.fetch_add(grain)) {
                        if (failed.load(std::memory_order_relaxed) || stop.stop_requested())
                            return;
                        for (std::size_t i = begin; i < std::min(count, begin + grain); ++i)
                            body(i);
                    }
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): kept, and rethrown on the calling thread below.
                    const std::lock_guard lock(failure_mutex);
                    if (!failure)
                        failure = std::current_exception();
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            {
                std::vector<std::jthread> threads;
                threads.reserve(workers - 1);
                try {
                    for (std::size_t i = 1; i < workers; ++i)
                        threads.emplace_back(run);
                } catch (const std::system_error&) {
                    // LFS-CENSUS-OK(empty-catch): out of threads, the ones that started share the work.
                }
                run();
            }
            if (failure)
                std::rethrow_exception(failure);
            throwIfStopped(stop);
        }

        class PointTree {
        public:
            explicit PointTree(const std::vector<Vec3>& points)
                : adaptor_{&points},
                  tree_(3, adaptor_, nanoflann::KDTreeSingleIndexAdaptorParams(12)) {}
            PointTree(const PointTree&) = delete;
            PointTree& operator=(const PointTree&) = delete;

            void within(const Vec3& p, const float radius,
                        std::vector<nanoflann::ResultItem<std::uint32_t, float>>& out) const {
                out.clear();
                nanoflann::SearchParameters unsorted;
                unsorted.sorted = false;
                tree_.radiusSearch(p.data(), radius * radius, out, unsorted);
            }
            // Closest point within the radius.
            std::optional<std::uint32_t> nearest(const Vec3& p, const float radius) const {
                std::uint32_t index = 0;
                float distance = 0.0f;
                // The bound prunes the tree. Most queries of a wrong pose have no point nearby.
                nanoflann::RKNNResultSet<float, std::uint32_t> result(1, radius * radius);
                result.init(&index, &distance);
                if (!tree_.findNeighbors(result, p.data()) || result.size() == 0)
                    return std::nullopt;
                return index;
            }

            // Up to N closest points within the radius, nearest first. Returns how many there are.
            template <std::size_t N>
            std::size_t nearest(const Vec3& p, const float radius, std::array<std::uint32_t, N>& indices, std::array<float, N>& squared) const {
                nanoflann::RKNNResultSet<float, std::uint32_t> result(N, radius * radius);
                result.init(indices.data(), squared.data());
                tree_.findNeighbors(result, p.data());
                return result.size();
            }

        private:
            struct Adaptor {
                const std::vector<Vec3>* points;
                std::size_t kdtree_get_point_count() const { return points->size(); }
                float kdtree_get_pt(const std::size_t i, const std::size_t dim) const {
                    return (*points)[i][static_cast<Eigen::Index>(dim)];
                }
                template <class Box>
                bool kdtree_get_bbox(Box&) const { return false; }
            };
            Adaptor adaptor_;
            nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, Adaptor>, Adaptor, 3, std::uint32_t> tree_;
        };

        struct Samples {
            std::vector<Vec3> points;
            std::vector<Vec3> colors;
        };

        struct Surface {
            float voxel = 0.0f;
            std::vector<Vec3> points;
            std::vector<Vec3> normals; // Sign is arbitrary.
            std::vector<Vec3> colors;
        };

        std::uint64_t voxelKey(const Vec3& p, const float inverse_size) {
            const auto cell = [&](const float v) {
                return static_cast<std::uint64_t>(static_cast<std::int64_t>(std::floor(v * inverse_size)) + (1 << 20)) & 0x1fffff;
            };
            return cell(p.x()) | cell(p.y()) << 21 | cell(p.z()) << 42;
        }

        Samples voxelAverage(const Samples& in, const float voxel, const std::stop_token& stop) {
            struct Cell {
                Vec3 point = Vec3::Zero();
                Vec3 color = Vec3::Zero();
                float count = 0.0f;
            };
            std::unordered_map<std::uint64_t, std::uint32_t> index;
            index.reserve(in.points.size() / 4);
            std::vector<Cell> cells;
            for (std::size_t i = 0; i < in.points.size(); ++i) {
                if (i % 16'384 == 0)
                    throwIfStopped(stop);
                const auto [it, added] = index.try_emplace(voxelKey(in.points[i], 1.0f / voxel), static_cast<std::uint32_t>(cells.size()));
                if (added)
                    cells.emplace_back();
                auto& cell = cells[it->second];
                cell.point += in.points[i];
                cell.color += in.colors[i];
                cell.count += 1.0f;
            }
            Samples out;
            out.points.reserve(cells.size());
            out.colors.reserve(cells.size());
            for (const auto& cell : cells) {
                out.points.push_back(cell.point / cell.count);
                out.colors.push_back(cell.color / cell.count);
            }
            return out;
        }

        // Normals from local PCA. Patches without a surface around them are dropped: they are floaters.
        Surface buildSurface(const Samples& samples, const float voxel, const std::stop_token& stop) {
            const Samples cells = voxelAverage(samples, voxel, stop);
            const PointTree tree(cells.points);
            std::vector<Vec3> normals(cells.points.size(), Vec3::Zero());
            parallelFor(cells.points.size(), stop, [&](const std::size_t i) {
                thread_local std::vector<nanoflann::ResultItem<std::uint32_t, float>> near;
                tree.within(cells.points[i], NORMAL_RADIUS * voxel, near);
                if (near.size() < 7)
                    return;
                Vec3 mean = Vec3::Zero();
                for (const auto& n : near)
                    mean += cells.points[n.first];
                mean /= static_cast<float>(near.size());
                Mat3 covariance = Mat3::Zero();
                for (const auto& n : near) {
                    const Vec3 d = cells.points[n.first] - mean;
                    covariance += d * d.transpose();
                }
                Eigen::SelfAdjointEigenSolver<Mat3> solver;
                solver.computeDirect(covariance);
                const auto& values = solver.eigenvalues();
                // Lines have no normal (the linearity test of KISS-Matcher).
                if (!(values[2] > 0.0f) || (values[2] - values[1]) / values[2] > 0.97f)
                    return;
                normals[i] = solver.eigenvectors().col(0).normalized();
            });
            Surface out;
            out.voxel = voxel;
            for (std::size_t i = 0; i < normals.size(); ++i) {
                if (normals[i].squaredNorm() < 0.5f)
                    continue;
                out.points.push_back(cells.points[i]);
                out.normals.push_back(normals[i]);
                out.colors.push_back(cells.colors[i]);
            }
            return out;
        }

        // Voxel size that leaves about this many occupied cells.
        float voxelForCount(const Samples& samples, const float extent, const std::size_t count, const std::stop_token& stop) {
            float low = extent * 1e-4f;
            float high = extent;
            for (int i = 0; i < 14; ++i) {
                throwIfStopped(stop);
                const float mid = std::sqrt(low * high);
                std::vector<std::uint64_t> keys(samples.points.size());
                std::ranges::transform(samples.points, keys.begin(), [&](const Vec3& p) { return voxelKey(p, 1.0f / mid); });
                std::ranges::sort(keys);
                const auto occupied = static_cast<std::size_t>(std::ranges::unique(keys).begin() - keys.begin());
                (occupied > count ? low : high) = mid;
            }
            return std::sqrt(low * high);
        }

        // ---------------------------------------------------------------- descriptors

        constexpr int BINS = 11;
        using Descriptor = Eigen::Matrix<float, 3 * BINS, 1>;

        // Flipping the normals of a neighborhood mirrors the second and third angle.
        Descriptor mirrored(const Descriptor& d) {
            Descriptor out = d;
            out.segment<BINS>(BINS) = d.segment<BINS>(BINS).reverse();
            out.segment<BINS>(2 * BINS) = d.segment<BINS>(2 * BINS).reverse();
            return out;
        }

        struct Features {
            std::vector<std::uint32_t> keypoints; // Into the surface.
            std::vector<Descriptor> descriptors;
        };

        Features describe(const Surface& surface, const std::stop_token& stop) {
            const std::size_t count = surface.points.size();
            const float radius = FEATURE_RADIUS * surface.voxel;
            const PointTree tree(surface.points);
            std::vector<std::vector<nanoflann::ResultItem<std::uint32_t, float>>> near(count);
            std::vector<Vec3> normals = surface.normals;
            std::vector<Descriptor> simple(count);

            // Splats carry no inside or outside. Point each normal away from the bulk of its
            // neighborhood, a choice that rotation, scale and density leave alone.
            parallelFor(count, stop, [&](const std::size_t i) {
                tree.within(surface.points[i], radius, near[i]);
                Vec3 mean = Vec3::Zero();
                for (const auto& n : near[i])
                    mean += surface.points[n.first];
                mean /= static_cast<float>(near[i].size());
                if ((mean - surface.points[i]).dot(normals[i]) > 0.0f)
                    normals[i] = -normals[i];
            });
            parallelFor(count, stop, [&](const std::size_t i) {
                Descriptor h = Descriptor::Zero();
                const Vec3& u = normals[i];
                float total = 0.0f;
                for (const auto& n : near[i]) {
                    if (n.first == i || n.second <= 0.0f)
                        continue;
                    const Vec3 d = (surface.points[n.first] - surface.points[i]) / std::sqrt(n.second);
                    Vec3 v = d.cross(u);
                    const float length = v.norm();
                    if (length < 1e-4f)
                        continue;
                    v /= length;
                    const Vec3 w = u.cross(v);
                    const Vec3 other = normals[n.first].dot(u) < 0.0f ? Vec3(-normals[n.first]) : normals[n.first];
                    const float alpha = v.dot(other);
                    const float phi = u.dot(d);
                    const float theta = std::atan2(w.dot(other), u.dot(other)) / (0.5f * std::numbers::pi_v<float>);
                    const auto add = [&](const int block, const float value) {
                        const float position = std::clamp((value + 1.0f) * 0.5f * BINS - 0.5f, 0.0f, BINS - 1.0f);
                        const int bin = std::min(static_cast<int>(position), BINS - 2);
                        const float fraction = position - static_cast<float>(bin);
                        h[block * BINS + bin] += 1.0f - fraction;
                        h[block * BINS + bin + 1] += fraction;
                    };
                    add(0, alpha);
                    add(1, phi);
                    add(2, theta);
                    total += 1.0f;
                }
                simple[i] = total > 0.0f ? Descriptor(h / total) : h;
            });

            std::vector<Descriptor> full(count);
            parallelFor(count, stop, [&](const std::size_t i) {
                Descriptor sum = Descriptor::Zero();
                float weights = 0.0f;
                for (const auto& n : near[i]) {
                    if (n.first == i || n.second <= 0.0f)
                        continue;
                    const float weight = surface.voxel / std::sqrt(n.second);
                    sum += weight * (normals[n.first].dot(normals[i]) < 0.0f ? mirrored(simple[n.first]) : simple[n.first]);
                    weights += weight;
                }
                full[i] = simple[i] + (weights > 0.0f ? Descriptor(sum / weights) : sum);
                // Square roots compare histograms by Hellinger distance, less ruled by their peaks.
                full[i] = full[i].cwiseSqrt().normalized();
            });

            // Flat patches all look alike. Keep the ones that differ most from the average.
            Descriptor mean = Descriptor::Zero();
            for (const auto& d : full)
                mean += d;
            mean /= static_cast<float>(std::max<std::size_t>(1, count));
            std::vector<std::uint32_t> order(count);
            std::iota(order.begin(), order.end(), 0u);
            const std::size_t kept = std::min(MAX_KEYPOINTS, std::max<std::size_t>(count * 2 / 3, std::min<std::size_t>(count, 500)));
            std::vector<float> saliency(count);
            for (std::size_t i = 0; i < count; ++i)
                saliency[i] = (full[i] - mean).squaredNorm();
            std::ranges::nth_element(order, order.begin() + static_cast<std::ptrdiff_t>(kept), std::greater{},
                                     [&](const std::uint32_t i) { return saliency[i]; });
            order.resize(kept);
            std::ranges::sort(order);
            Features out;
            out.keypoints = std::move(order);
            out.descriptors.reserve(kept);
            for (const auto i : out.keypoints)
                out.descriptors.push_back(full[i]);
            return out;
        }

        struct Match {
            std::uint32_t moving;
            std::uint32_t reference;
            float ratio;
        };

        // Mutual nearest descriptors, most distinctive first.
        std::vector<Match> matchFeatures(const Features& moving, const Features& reference, const std::stop_token& stop) {
            struct Best {
                std::uint32_t index = 0;
                float first = -2.0f;
                float second = -2.0f;
            };
            const auto search = [&stop](const std::vector<Descriptor>& from, const std::vector<Descriptor>& to) {
                Eigen::Matrix<float, Eigen::Dynamic, 3 * BINS, Eigen::RowMajor> table(static_cast<Eigen::Index>(to.size()), 3 * BINS);
                for (std::size_t i = 0; i < to.size(); ++i)
                    table.row(static_cast<Eigen::Index>(i)) = to[i].transpose();
                std::vector<Best> best(from.size());
                parallelFor(from.size(), stop, [&](const std::size_t i) {
                    const Eigen::VectorXf scores = table * from[i];
                    for (Eigen::Index j = 0; j < scores.size(); ++j) {
                        if (scores[j] > best[i].first) {
                            best[i].second = best[i].first;
                            best[i].first = scores[j];
                            best[i].index = static_cast<std::uint32_t>(j);
                        } else if (scores[j] > best[i].second) {
                            best[i].second = scores[j];
                        }
                    }
                });
                return best;
            };
            const auto forward = search(moving.descriptors, reference.descriptors);
            const auto backward = search(reference.descriptors, moving.descriptors);
            std::vector<Match> matches;
            for (std::size_t i = 0; i < forward.size(); ++i) {
                const auto j = forward[i].index;
                if (backward[j].index != i)
                    continue;
                const float ratio = (1.0f - forward[i].first) / std::max(1e-6f, 1.0f - forward[i].second);
                matches.push_back({moving.keypoints[i], reference.keypoints[j], ratio});
            }
            std::ranges::sort(matches, {}, &Match::ratio);
            if (matches.size() > MAX_MATCHES)
                matches.resize(MAX_MATCHES);
            return matches;
        }

        // ---------------------------------------------------------------- hypotheses

        std::optional<Similarity> fitSimilarity(const Eigen::Matrix3Xf& from, const Eigen::Matrix3Xf& to) {
            const Eigen::Matrix4f m = Eigen::umeyama(from, to, true);
            Similarity out;
            out.scale = m.col(0).head<3>().norm();
            if (!std::isfinite(out.scale) || !(out.scale > 0.0f) || !m.allFinite())
                return std::nullopt;
            out.rotation = m.topLeftCorner<3, 3>() / out.scale;
            out.translation = m.col(3).head<3>();
            return out;
        }

        struct Hypothesis {
            Similarity pose;
            double score = 0.0;
        };

        // Poses in normalized units, compared at the center of the moving model.
        bool posesWithin(const Similarity& a, const Similarity& b, const float degrees, const float log_scale, const float distance) {
            const float cosine = ((a.rotation.transpose() * b.rotation).trace() - 1.0f) * 0.5f;
            return cosine > std::cos(degrees * std::numbers::pi_v<float> / 180.0f) &&
                   std::abs(std::log(a.scale / b.scale)) < log_scale && (a.translation - b.translation).norm() < distance;
        }
        // Tight while candidates compete: a near miss a few degrees off must not displace the right pose.
        bool sameCandidate(const Similarity& a, const Similarity& b) { return posesWithin(a, b, 3.0f, 0.04f, 0.03f); }
        // Loose for the runner-up, which has to be a different answer and not a variation of the best one.
        bool sameAnswer(const Similarity& a, const Similarity& b) { return posesWithin(a, b, 15.0f, 0.15f, 0.1f); }

        std::vector<Hypothesis> cliqueHypotheses(const Surface& moving, const Surface& reference,
                                                 const std::vector<Match>& matches, const std::stop_token& stop) {
            const std::size_t n = matches.size();
            if (n < 4)
                return {};
            const float ladder_scale = reference.voxel / moving.voxel;
            const float min_edge = 6.0f * moving.voxel;
            const std::size_t words = (n + 63) / 64;
            std::vector<std::uint64_t> graph(n * words, 0);
            std::vector<float> log_scale(n * n, 0.0f);
            parallelFor(n, stop, [&](const std::size_t i) {
                const auto& a = matches[i];
                for (std::size_t j = 0; j < n; ++j) {
                    const auto& b = matches[j];
                    const Vec3 from = moving.points[b.moving] - moving.points[a.moving];
                    const Vec3 to = reference.points[b.reference] - reference.points[a.reference];
                    const float from_length = from.norm();
                    const float to_length = to.norm();
                    if (from_length < min_edge || to_length < 6.0f * reference.voxel)
                        continue;
                    const float ratio = std::log(to_length / (from_length * ladder_scale));
                    if (std::abs(ratio) > LADDER_LOG_SCALE)
                        continue;
                    // Angles between the edge and both normals survive any similarity transform.
                    const auto angle = [](const Vec3& normal, const Vec3& edge, const float length) {
                        return std::abs(normal.dot(edge)) / length;
                    };
                    if (std::abs(angle(moving.normals[a.moving], from, from_length) - angle(reference.normals[a.reference], to, to_length)) > 0.25f ||
                        std::abs(angle(moving.normals[b.moving], from, from_length) - angle(reference.normals[b.reference], to, to_length)) > 0.25f)
                        continue;
                    graph[i * words + j / 64] |= std::uint64_t{1} << (j % 64);
                    log_scale[i * n + j] = ratio;
                }
            });
            const auto connected = [&](const std::size_t i, const std::size_t j) {
                return (graph[i * words + j / 64] >> (j % 64) & 1) != 0;
            };
            const auto shared = [&](const std::size_t i, const std::size_t j) {
                std::uint32_t count = 0;
                for (std::size_t w = 0; w < words; ++w)
                    count += static_cast<std::uint32_t>(std::popcount(graph[i * words + w] & graph[j * words + w]));
                return count;
            };

            // Edges backed by the most common neighbors, at most a few per match for spread.
            struct Edge {
                std::uint32_t a, b, support;
            };
            std::vector<std::array<Edge, 3>> strongest(n);
            parallelFor(n, stop, [&](const std::size_t i) {
                strongest[i].fill({0, 0, 0});
                for (std::size_t j = i + 1; j < n; ++j) {
                    if (!connected(i, j))
                        continue;
                    const Edge edge{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), shared(i, j)};
                    auto& list = strongest[i];
                    if (edge.support > list[2].support) {
                        list[2] = edge;
                        std::ranges::sort(list, std::greater{}, &Edge::support);
                    }
                }
            });
            std::vector<Edge> pivots;
            for (const auto& list : strongest) {
                for (const auto& edge : list) {
                    if (edge.support > 0)
                        pivots.push_back(edge);
                }
            }
            std::ranges::sort(pivots, std::greater{}, &Edge::support);
            if (pivots.size() > PIVOTS)
                pivots.resize(PIVOTS);

            const float tolerance = 2.5f * reference.voxel;
            std::vector<std::array<Hypothesis, CLIQUES_PER_PIVOT>> found(pivots.size());
            parallelFor(pivots.size(), stop, [&](const std::size_t p) {
                const auto [a, b, support] = pivots[p];
                const float edge_scale = log_scale[a * n + b];
                std::vector<std::pair<std::uint32_t, std::uint32_t>> thirds;
                for (std::size_t c = 0; c < n; ++c) {
                    if (!connected(a, c) || !connected(b, c) ||
                        std::abs(log_scale[a * n + c] - edge_scale) > CLIQUE_LOG_SCALE ||
                        std::abs(log_scale[b * n + c] - edge_scale) > CLIQUE_LOG_SCALE)
                        continue;
                    const Vec3 ab = moving.points[matches[b].moving] - moving.points[matches[a].moving];
                    const Vec3 ac = moving.points[matches[c].moving] - moving.points[matches[a].moving];
                    if (ab.cross(ac).norm() < 0.2f * ab.norm() * ac.norm())
                        continue;
                    thirds.emplace_back(shared(a, c) + shared(b, c), static_cast<std::uint32_t>(c));
                }
                const std::size_t kept = std::min(thirds.size(), CLIQUES_PER_PIVOT);
                std::ranges::partial_sort(thirds, thirds.begin() + static_cast<std::ptrdiff_t>(kept), std::greater{});
                for (std::size_t t = 0; t < kept; ++t) {
                    const std::array clique{a, b, thirds[t].second};
                    Eigen::Matrix3Xf from(3, 3), to(3, 3);
                    for (int k = 0; k < 3; ++k) {
                        from.col(k) = moving.points[matches[clique[static_cast<std::size_t>(k)]].moving];
                        to.col(k) = reference.points[matches[clique[static_cast<std::size_t>(k)]].reference];
                    }
                    auto pose = fitSimilarity(from, to);
                    // One consensus refit replaces the three noisy points with every match that agrees.
                    double votes = 0.0;
                    for (int pass = 0; pose && pass < 2; ++pass) {
                        std::vector<std::uint32_t> inliers;
                        for (std::uint32_t m = 0; m < n; ++m) {
                            if (((*pose)(moving.points[matches[m].moving]) - reference.points[matches[m].reference]).squaredNorm() < tolerance * tolerance)
                                inliers.push_back(m);
                        }
                        votes = static_cast<double>(inliers.size());
                        if (pass == 1 || inliers.size() < 4)
                            break;
                        from.resize(3, static_cast<Eigen::Index>(inliers.size()));
                        to.resize(3, static_cast<Eigen::Index>(inliers.size()));
                        for (std::size_t k = 0; k < inliers.size(); ++k) {
                            from.col(static_cast<Eigen::Index>(k)) = moving.points[matches[inliers[k]].moving];
                            to.col(static_cast<Eigen::Index>(k)) = reference.points[matches[inliers[k]].reference];
                        }
                        pose = fitSimilarity(from, to);
                    }
                    if (pose)
                        found[p][t] = {*pose, votes};
                }
            });
            std::vector<Hypothesis> all;
            for (const auto& list : found) {
                for (const auto& h : list) {
                    if (h.score > 0.0)
                        all.push_back(h);
                }
            }
            std::ranges::sort(all, std::greater{}, &Hypothesis::score);
            std::vector<Hypothesis> distinct;
            for (const auto& h : all) {
                if (std::ranges::none_of(distinct, [&](const Hypothesis& d) { return sameCandidate(d.pose, h.pose); }))
                    distinct.push_back(h);
                if (distinct.size() == HYPOTHESES_PER_LEVEL)
                    break;
            }
            return distinct;
        }

        // ---------------------------------------------------------------- verification

        struct Agreement {
            double similarity = 0.0;
            double overlap = 0.0;
        };

        // Shared surface over the union of both surfaces, measured in cells of the reference. A pose that
        // shrinks the moving model onto one patch explains little of the union, and one that inflates it
        // enlarges the union, so neither scores well.
        Agreement measureAgreement(const Similarity& pose, const std::vector<Surface>& moving_levels,
                                   const Surface& reference, const PointTree& tree) {
            const float wanted = reference.voxel / pose.scale;
            const auto& moving = *std::ranges::min_element(moving_levels, {}, [&](const Surface& s) {
                return std::abs(std::log(s.voxel / wanted));
            });
            // Cells of the nearest ladder step cover this many reference cells each.
            const double cell_area = std::pow(static_cast<double>(moving.voxel) / wanted, 2.0);
            const float radius = 1.5f * reference.voxel;
            std::vector<std::uint8_t> reference_hit(reference.points.size(), 0);
            std::size_t moving_hit = 0;
            Vec3 mean_a = Vec3::Zero(), mean_b = Vec3::Zero(), square_a = Vec3::Zero(), square_b = Vec3::Zero(), product = Vec3::Zero();
            for (std::size_t i = 0; i < moving.points.size(); ++i) {
                const auto j = tree.nearest(pose(moving.points[i]), radius);
                if (!j || std::abs((pose.rotation * moving.normals[i]).dot(reference.normals[*j])) < 0.75f)
                    continue;
                ++moving_hit;
                reference_hit[*j] = 1;
                const Vec3& a = moving.colors[i];
                const Vec3& b = reference.colors[*j];
                mean_a += a;
                mean_b += b;
                square_a += a.cwiseProduct(a);
                square_b += b.cwiseProduct(b);
                product += a.cwiseProduct(b);
            }
            if (moving_hit < 30)
                return {};
            const double moving_area = static_cast<double>(moving.points.size()) * cell_area;
            const double reference_area = static_cast<double>(reference.points.size());
            // A coarse moving level cannot touch every reference cell, so its own hits count as well.
            const double shared = std::min({static_cast<double>(moving_hit) * cell_area,
                                            static_cast<double>(std::ranges::count(reference_hit, 1)) * std::max(1.0, cell_area),
                                            reference_area});
            // Correlation ignores the exposure and white balance that separate two captures. It only
            // moves the score within a band: geometry decides, color settles mirrored rooms.
            const float count = static_cast<float>(moving_hit);
            const Vec3 variance_a = square_a / count - (mean_a / count).cwiseAbs2();
            const Vec3 variance_b = square_b / count - (mean_b / count).cwiseAbs2();
            const Vec3 covariance = product / count - (mean_a / count).cwiseProduct(mean_b / count);
            const float spread = std::sqrt(variance_a.sum() * variance_b.sum());
            const double correlation = spread > 1e-5f ? std::clamp(covariance.sum() / spread, 0.0f, 1.0f) : 0.5;
            const double weight = 0.6 + 0.4 * correlation;
            return {.similarity = weight * shared / (moving_area + reference_area - shared),
                    .overlap = shared / std::min(moving_area, reference_area)};
        }

        struct Refinement {
            Similarity pose;
            bool valid = false;     // False when too little matched to say anything about the pose.
            double last_step = 0.0; // Largest component of the last update, relative to the match radius.
        };

        // Symmetric point-to-plane ICP over rotation, translation and scale. Matches run both ways, so the
        // scale is not biased towards whichever model is denser.
        Refinement refine(Similarity pose, const Surface& moving, const Surface& reference, const PointTree& moving_tree,
                          const PointTree& reference_tree, const float radius_from, const float radius_to,
                          const int iterations, const std::stop_token& stop, const std::size_t stride = 1) {
            using Vec7 = Eigen::Matrix<double, 7, 1>;
            using Mat7 = Eigen::Matrix<double, 7, 7>;
            struct Sum {
                Mat7 a = Mat7::Zero();
                Vec7 b = Vec7::Zero();
                double weight = 0.0;
            };
            double last_step = 0.0;
            constexpr std::size_t CHUNKS = 32;
            for (int iteration = 0; iteration < iterations; ++iteration) {
                // The radius tightens over the first half, the rest settles at the final radius.
                const float t = std::min(1.0f, 2.0f * static_cast<float>(iteration) / static_cast<float>(iterations));
                const float radius = radius_from * std::pow(radius_to / radius_from, t);
                const float welsch = radius / 3.0f;
                const Mat3 inverse_rotation = pose.rotation.transpose();
                const Vec3 pivot = pose(moving.points[moving.points.size() / 2]);
                std::array<Sum, CHUNKS> sums;
                const auto add = [&](Sum& sum, const std::uint32_t m, const std::uint32_t r) {
                    const Vec3 p = pose(moving.points[m]);
                    const Vec3& q = reference.points[r];
                    Vec3 normal = pose.rotation * moving.normals[m];
                    const float cosine = normal.dot(reference.normals[r]);
                    if (std::abs(cosine) < 0.7f)
                        return;
                    normal = ((cosine < 0.0f ? Vec3(-normal) : normal) + reference.normals[r]).normalized();
                    const Vec3 delta = p - q;
                    const double robust = std::exp(-0.5 * static_cast<double>(delta.squaredNorm() / (welsch * welsch)));
                    const Eigen::Vector3d arm = (p - pivot).cast<double>();
                    const auto row = [&](const Eigen::Vector3d& direction, const double weight) {
                        Vec7 jacobian;
                        jacobian << arm.cross(direction), direction, arm.dot(direction);
                        const double residual = delta.cast<double>().dot(direction);
                        sum.a.noalias() += weight * jacobian * jacobian.transpose();
                        sum.b.noalias() -= weight * residual * jacobian;
                    };
                    row(normal.cast<double>(), robust);
                    // A faint pull between points holds directions that flat scenes leave free.
                    for (int axis = 0; axis < 3; ++axis)
                        row(Eigen::Vector3d::Unit(axis), 0.02 * robust);
                    sum.weight += robust;
                };
                parallelFor(CHUNKS, stop, [&](const std::size_t chunk) {
                    for (std::size_t i = chunk * stride; i < moving.points.size(); i += CHUNKS * stride) {
                        if (const auto j = reference_tree.nearest(pose(moving.points[i]), radius))
                            add(sums[chunk], static_cast<std::uint32_t>(i), *j);
                    }
                    for (std::size_t i = chunk * stride; i < reference.points.size(); i += CHUNKS * stride) {
                        const Vec3 local = inverse_rotation * (reference.points[i] - pose.translation) / pose.scale;
                        if (const auto j = moving_tree.nearest(local, radius / pose.scale))
                            add(sums[chunk], *j, static_cast<std::uint32_t>(i));
                    }
                });
                Sum total;
                for (const auto& sum : sums) {
                    total.a += sum.a;
                    total.b += sum.b;
                    total.weight += sum.weight;
                }
                if (!(total.weight >= 10.0))
                    return {pose, false, 0.0};
                total.a.diagonal() *= 1.0 + 1e-6;
                const Vec7 step = total.a.ldlt().solve(total.b);
                if (!step.allFinite())
                    return {pose, false, 0.0};
                const Eigen::Vector3d turn = step.head<3>();
                const double angle = std::min(turn.norm(), 0.2);
                Mat3 rotation = Mat3::Identity();
                if (angle > 1e-12)
                    rotation = Eigen::AngleAxisd(angle, turn.normalized()).toRotationMatrix().cast<float>();
                const float growth = static_cast<float>(std::exp(std::clamp(step[6], -0.1, 0.1)));
                pose.translation = growth * (rotation * (pose.translation - pivot)) + pivot + step.segment<3>(3).cast<float>();
                pose.rotation = Eigen::Quaternionf(rotation * pose.rotation).normalized().toRotationMatrix();
                pose.scale *= growth;
                last_step = step.cwiseAbs().maxCoeff() / radius;
                if ((t >= 1.0f || radius_from == radius_to) && last_step < 1e-3)
                    break;
            }
            return {pose, true, last_step};
        }

        // Smallest eigenvalue of a symmetric system, or nothing when it cannot be told.
        std::optional<double> smallestEigenvalue(const Eigen::Matrix<double, 7, 7>& system) {
            if (!system.allFinite())
                return std::nullopt;
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 7, 7>> solver(system, Eigen::EigenvaluesOnly);
            if (solver.info() != Eigen::Success || !std::isfinite(solver.eigenvalues()[0]))
                return std::nullopt;
            return std::max(0.0, solver.eigenvalues()[0]);
        }

        struct Evidence {
            double rms = 0.0;
            // How firmly the surfaces hold the least certain direction of the pose, 0 when nothing does.
            double observability = 0.0;
        };

        // Residual of a final pose, and whether the shared surface determines it at all. Two planes agree
        // perfectly wherever they slide, so agreement alone cannot tell. The point-to-plane system without
        // the pull between points has a small eigenvalue for each direction that leaves the residual alone.
        std::optional<Evidence> assess(const Similarity& pose, const Surface& moving, const Surface& reference,
                                       const PointTree& moving_tree, const PointTree& reference_tree, const float radius,
                                       const std::stop_token& stop) {
            struct Contact {
                Eigen::Vector3d point, normal;
                double weight, residual;
            };
            constexpr std::size_t CHUNKS = 32;
            std::array<std::vector<Contact>, CHUNKS> contacts;
            const float welsch = radius / 3.0f;
            const Mat3 inverse_rotation = pose.rotation.transpose();
            const auto add = [&](std::vector<Contact>& out, const std::uint32_t m, const std::uint32_t r) {
                const Vec3 p = pose(moving.points[m]);
                const Vec3 normal = pose.rotation * moving.normals[m];
                const float cosine = normal.dot(reference.normals[r]);
                if (std::abs(cosine) < 0.7f)
                    return;
                const Vec3 mean = ((cosine < 0.0f ? Vec3(-normal) : normal) + reference.normals[r]).normalized();
                const Vec3 delta = p - reference.points[r];
                out.push_back({p.cast<double>(), mean.cast<double>(),
                               std::exp(-0.5 * static_cast<double>(delta.squaredNorm() / (welsch * welsch))),
                               static_cast<double>(delta.dot(mean))});
            };
            parallelFor(CHUNKS, stop, [&](const std::size_t chunk) {
                for (std::size_t i = chunk; i < moving.points.size(); i += CHUNKS) {
                    if (const auto j = reference_tree.nearest(pose(moving.points[i]), radius))
                        add(contacts[chunk], static_cast<std::uint32_t>(i), *j);
                }
                for (std::size_t i = chunk; i < reference.points.size(); i += CHUNKS) {
                    const Vec3 local = inverse_rotation * (reference.points[i] - pose.translation) / pose.scale;
                    if (const auto j = moving_tree.nearest(local, radius / pose.scale))
                        add(contacts[chunk], *j, static_cast<std::uint32_t>(i));
                }
            });
            double weight = 0.0, error = 0.0;
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            for (const auto& list : contacts) {
                for (const auto& c : list) {
                    weight += c.weight;
                    error += c.weight * c.residual * c.residual;
                    center += c.weight * c.point;
                }
            }
            if (!(weight >= 10.0))
                return std::nullopt;
            center /= weight;
            double spread = 0.0;
            for (const auto& list : contacts) {
                for (const auto& c : list)
                    spread += c.weight * (c.point - center).squaredNorm();
            }
            spread = std::sqrt(spread / weight);
            if (!(spread > 0.0))
                return std::nullopt;
            // Arms in units of the contact spread make turns, moves and growth comparable.
            Eigen::Matrix<double, 7, 7> system = Eigen::Matrix<double, 7, 7>::Zero();
            for (const auto& list : contacts) {
                for (const auto& c : list) {
                    const Eigen::Vector3d arm = (c.point - center) / spread;
                    Eigen::Matrix<double, 7, 1> row;
                    row << arm.cross(c.normal), c.normal, arm.dot(c.normal);
                    system.noalias() += c.weight / weight * row * row.transpose();
                }
            }
            const auto smallest = smallestEigenvalue(system);
            if (!smallest || !std::isfinite(error))
                return std::nullopt;
            return Evidence{.rms = std::sqrt(error / weight), .observability = *smallest};
        }

        // ---------------------------------------------------------------- sharpening

        constexpr std::size_t MAX_DETAILS = 120'000;
        constexpr std::size_t MIN_DETAILS = 2'000;
        constexpr double MIN_DETAIL_CONTACTS = 300.0;
        // Contacts after weighting, as an effective count. Real scans keep over 300 at the coarsest step.
        constexpr double MIN_EFFECTIVE_CONTACTS = 100.0;

        struct Details {
            std::vector<Vec3> points, normals, colors;
            std::vector<float> sizes; // Geometric mean of the two long axes.
        };

        // Whether weighted contacts hold every direction of a pose. The pull between points is left out, as in
        // assess(), because it makes any system look solvable.
        struct Support {
            Eigen::Matrix<double, 7, 7> planes = Eigen::Matrix<double, 7, 7>::Zero();
            Eigen::Vector3d first = Eigen::Vector3d::Zero();
            double second = 0.0, weight = 0.0, squares = 0.0;

            void add(const Eigen::Vector3d& arm, const Eigen::Vector3d& normal, const double w) {
                Eigen::Matrix<double, 7, 1> row;
                row << arm.cross(normal), normal, arm.dot(normal);
                planes.noalias() += w * row * row.transpose();
                first += w * arm;
                second += w * arm.squaredNorm();
                weight += w;
                squares += w * w;
            }
            void operator+=(const Support& o) {
                planes += o.planes;
                first += o.first;
                second += o.second;
                weight += o.weight;
                squares += o.squares;
            }
            bool determinesPose(const double splat_size) const {
                // Contacts that carry the sum, as opposed to those that merely exist.
                if (!(weight > 0.0) || !(weight * weight >= MIN_EFFECTIVE_CONTACTS * squares))
                    return false;
                const Eigen::Vector3d center = first / weight;
                const double spread = std::sqrt(second / weight - center.squaredNorm());
                if (!(spread > splat_size)) // All in one spot.
                    return false;
                // Same units as in assess(): arms from the center of the contacts, in units of their spread.
                Eigen::Matrix<double, 7, 7> units = Eigen::Matrix<double, 7, 7>::Identity();
                Eigen::Matrix3d cross;
                cross << 0.0, -center.z(), center.y(), center.z(), 0.0, -center.x(), -center.y(), center.x(), 0.0;
                units.topLeftCorner<3, 3>() /= spread;
                units.block<3, 3>(0, 3) = -cross / spread;
                units.block<1, 3>(6, 3) = -center.transpose() / spread;
                units(6, 6) /= spread;
                const auto smallest = smallestEigenvalue(units * planes * units.transpose() / weight);
                return smallest && *smallest >= MIN_OBSERVABILITY;
            }
        };

        // Every stride-th splat, with the color of the patch it stands for.
        Details thinned(const Details& in, const std::size_t stride, const std::stop_token& stop) {
            const PointTree tree(in.points);
            const std::size_t count = in.points.size() / stride;
            Details out{.points = std::vector<Vec3>(count), .normals = std::vector<Vec3>(count), .colors = std::vector<Vec3>(count), .sizes = std::vector<float>(count)};
            const float growth = std::sqrt(static_cast<float>(stride));
            parallelFor(count, stop, [&](const std::size_t i) {
                const std::size_t from = i * stride;
                std::array<std::uint32_t, 16> near{};
                std::array<float, 16> squared{};
                const auto found = std::min(stride, tree.nearest(in.points[from], std::numeric_limits<float>::max(), near, squared));
                Vec3 color = Vec3::Zero();
                for (std::size_t k = 0; k < found; ++k)
                    color += in.colors[near[k]];
                out.points[i] = in.points[from];
                out.normals[i] = in.normals[from];
                out.colors[i] = color / static_cast<float>(found);
                out.sizes[i] = growth * in.sizes[from];
            });
            return out;
        }

        // Aligns splat to splat. Even voxels blur what lies close to the cameras, where splats are far smaller
        // than the scene. Here each contact is searched and weighted in units of its own two splats, so the
        // fine ones decide. Colors choose among the neighbors and keep contacts from sliding along a surface.
        // Gain and offset per channel are fitted on the way, because captures differ in exposure.
        Refinement sharpen(Similarity pose, const Details& moving, const Details& reference, const int iterations, const std::stop_token& stop) {
            using Vec7 = Eigen::Matrix<double, 7, 1>;
            using Mat7 = Eigen::Matrix<double, 7, 7>;
            constexpr std::size_t CHUNKS = 256; // Runs of splats that lie together, see normalizeDetails().
            constexpr std::size_t NEIGHBORS = 8;
            constexpr float REACH_FROM = 6.0f, REACH_TO = 2.0f; // In splat sizes.
            struct Sum {
                Mat7 a = Mat7::Zero();
                Vec7 b = Vec7::Zero();
                double contacts = 0.0, weight = 0.0;
                Support support;
                Eigen::Vector3d mean_m = Eigen::Vector3d::Zero(), mean_r = Eigen::Vector3d::Zero();
                Eigen::Vector3d square_m = Eigen::Vector3d::Zero(), square_r = Eigen::Vector3d::Zero();
                void operator+=(const Sum& o) {
                    a += o.a;
                    b += o.b;
                    contacts += o.contacts;
                    weight += o.weight;
                    support += o.support;
                    mean_m += o.mean_m;
                    mean_r += o.mean_r;
                    square_m += o.square_m;
                    square_r += o.square_r;
                }
            };
            const auto quantile = [](std::vector<float> values, const double fraction) {
                const auto nth = values.begin() + static_cast<std::ptrdiff_t>(fraction * static_cast<double>(values.size() - 1));
                std::ranges::nth_element(values, nth);
                return *nth;
            };
            const PointTree moving_tree(moving.points), reference_tree(reference.points);
            const float floor_m = quantile(moving.sizes, 0.05), floor_r = quantile(reference.sizes, 0.05);
            // Contacts with the few larger splats count for little and would widen every search.
            const float large_m = quantile(moving.sizes, 0.9), large_r = quantile(reference.sizes, 0.9);
            const float typical = quantile(reference.sizes, 0.5);
            Vec3 gain = Vec3::Ones(), offset = Vec3::Zero();
            float color_spread = 0.0f; // Unknown until the first pass, which matches by distance alone.
            double last_step = std::numeric_limits<double>::max();
            for (int iteration = 0; iteration < iterations; ++iteration) {
                const float t = std::min(1.0f, 2.0f * static_cast<float>(iteration) / static_cast<float>(iterations));
                const float reach = REACH_FROM * std::pow(REACH_TO / REACH_FROM, t);
                const Mat3 inverse_rotation = pose.rotation.transpose();
                const Vec3 pivot = pose(moving.points.front());
                const float smallest = pose.scale * floor_m + floor_r;
                const auto color_distance = [&](const std::uint32_t m, const std::uint32_t r) {
                    if (color_spread <= 0.0f)
                        return 0.0f;
                    return (gain.cwiseProduct(moving.colors[m]) + offset - reference.colors[r]).squaredNorm() / (color_spread * color_spread);
                };
                const auto size = [&](const std::uint32_t m, const std::uint32_t r) {
                    return std::max(pose.scale * moving.sizes[m] + reference.sizes[r], smallest);
                };
                const auto add = [&](Sum& sum, const std::uint32_t m, const std::uint32_t r) {
                    const Vec3 p = pose(moving.points[m]);
                    const Vec3 delta = p - reference.points[r];
                    const float unit = size(m, r);
                    const float distance = delta.squaredNorm() / (unit * unit * reach * reach);
                    Vec3 normal = pose.rotation * moving.normals[m];
                    const float cosine = normal.dot(reference.normals[r]);
                    if (distance > 1.0f || std::abs(cosine) < 0.7f)
                        return;
                    normal = ((cosine < 0.0f ? Vec3(-normal) : normal) + reference.normals[r]).normalized();
                    const double close = std::exp(-4.5 * distance);
                    sum.contacts += 1.0;
                    const Eigen::Vector3d cm = moving.colors[m].cast<double>(), cr = reference.colors[r].cast<double>();
                    sum.weight += close;
                    sum.mean_m += close * cm;
                    sum.mean_r += close * cr;
                    sum.square_m += close * cm.cwiseAbs2();
                    sum.square_r += close * cr.cwiseAbs2();
                    // Relative to the smallest splats, which keeps the numbers near one.
                    const double weight = close * std::exp(-0.5 * color_distance(m, r)) * std::pow(smallest / unit, 2.0);
                    const Eigen::Vector3d arm = (p - pivot).cast<double>();
                    const auto row = [&](const Eigen::Vector3d& direction, const double w) {
                        Vec7 jacobian;
                        jacobian << arm.cross(direction), direction, arm.dot(direction);
                        sum.a.noalias() += w * jacobian * jacobian.transpose();
                        sum.b.noalias() -= w * delta.cast<double>().dot(direction) * jacobian;
                    };
                    row(normal.cast<double>(), weight);
                    sum.support.add(arm, normal.cast<double>(), weight);
                    for (int axis = 0; axis < 3; ++axis)
                        row(Eigen::Vector3d::Unit(axis), 0.1 * weight);
                };
                std::array<Sum, CHUNKS> sums;
                parallelFor(CHUNKS, stop, [&](const std::size_t chunk) {
                    std::array<std::uint32_t, NEIGHBORS> near{};
                    std::array<float, NEIGHBORS> squared{};
                    const auto pick = [&](const std::size_t found, const float to_reference, const auto& pair) {
                        std::optional<std::uint32_t> best;
                        float lowest = std::numeric_limits<float>::max();
                        for (std::size_t k = 0; k < found; ++k) {
                            const auto [m, r] = pair(near[k]);
                            const float unit = size(m, r) * reach;
                            const float cost = squared[k] * to_reference * to_reference / (unit * unit) + color_distance(m, r);
                            if (cost < lowest) {
                                lowest = cost;
                                best = near[k];
                            }
                        }
                        return best;
                    };
                    // Every other splat asks, over all splats of the other side.
                    for (std::size_t i = moving.points.size() * chunk / CHUNKS; i < moving.points.size() * (chunk + 1) / CHUNKS; i += 2) {
                        const auto m = static_cast<std::uint32_t>(i);
                        const float radius = reach * std::max(pose.scale * moving.sizes[i] + large_r, smallest);
                        const auto found = reference_tree.nearest(pose(moving.points[i]), radius, near, squared);
                        if (const auto r = pick(found, 1.0f, [m](const std::uint32_t other) { return std::pair(m, other); }))
                            add(sums[chunk], m, *r);
                    }
                    for (std::size_t i = reference.points.size() * chunk / CHUNKS; i < reference.points.size() * (chunk + 1) / CHUNKS; i += 2) {
                        const auto r = static_cast<std::uint32_t>(i);
                        const Vec3 local = inverse_rotation * (reference.points[i] - pose.translation) / pose.scale;
                        const float radius = reach * std::max(pose.scale * large_m + reference.sizes[i], smallest);
                        const auto found = moving_tree.nearest(local, radius / pose.scale, near, squared);
                        if (const auto m = pick(found, pose.scale, [r](const std::uint32_t other) { return std::pair(other, r); }))
                            add(sums[chunk], *m, r);
                    }
                });
                Sum total;
                for (const auto& sum : sums)
                    total += sum;
                if (!(total.contacts >= MIN_DETAIL_CONTACTS) || !(total.weight > 0.0))
                    return {pose, false, 0.0};
                const Eigen::Array3d mean_m = total.mean_m / total.weight, mean_r = total.mean_r / total.weight;
                const Eigen::Array3d spread_m = (total.square_m.array() / total.weight - mean_m.square()).max(0.0).sqrt();
                const Eigen::Array3d spread_r = (total.square_r.array() / total.weight - mean_r.square()).max(0.0).sqrt();
                const Eigen::Array3d ratio = (spread_m > 0.01).select(spread_r / spread_m.max(1e-6), 1.0).max(0.2).min(5.0);
                const bool first = color_spread <= 0.0f;
                gain = ratio.cast<float>().matrix();
                offset = (mean_r - ratio * mean_m).cast<float>().matrix();
                color_spread = std::max(0.02f, 0.5f * static_cast<float>(spread_r.matrix().norm()));
                if (first)
                    continue; // Learned the exposure. The pose moves once colors take part.

                // Splats that coincide or lie in one plane leave the system singular. Its solution can then be no
                // step at all, which would pass for convergence.
                if (!total.support.determinesPose(typical))
                    return {pose, false, 0.0};
                total.a.diagonal() *= 1.0 + 1e-9;
                const auto factors = total.a.ldlt();
                if (factors.info() != Eigen::Success || !factors.isPositive())
                    return {pose, false, 0.0};
                const Vec7 step = factors.solve(total.b);
                if (!step.allFinite())
                    return {pose, false, 0.0};
                const Eigen::Vector3d turn = step.head<3>();
                const double angle = std::min(turn.norm(), 0.05);
                Mat3 rotation = Mat3::Identity();
                if (angle > 1e-12)
                    rotation = Eigen::AngleAxisd(angle, turn.normalized()).toRotationMatrix().cast<float>();
                const float growth = static_cast<float>(std::exp(std::clamp(step[6], -0.02, 0.02)));
                pose.translation = growth * (rotation * (pose.translation - pivot)) + pivot + step.segment<3>(3).cast<float>();
                pose.rotation = Eigen::Quaternionf(rotation * pose.rotation).normalized().toRotationMatrix();
                pose.scale *= growth;
                last_step = step.cwiseAbs().maxCoeff() / typical;
                if (t >= 1.0f && last_step < 5e-3)
                    break;
            }
            return {pose, true, last_step};
        }

        // From coarse to fine. What the surfaces leave can be tens of the smallest splats, and matching those at
        // once would lock on to the wrong neighbors.
        Refinement sharpen(Similarity pose, const Details& moving, const Details& reference, const std::stop_token& stop) {
            for (const std::size_t stride : {16, 4}) {
                const auto coarse = sharpen(pose, thinned(moving, stride, stop), thinned(reference, stride, stop), 40, stop);
                if (coarse.valid)
                    pose = coarse.pose;
            }
            return sharpen(pose, moving, reference, 60, stop);
        }

        // ---------------------------------------------------------------- input

        struct Normalized {
            Samples samples;
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            double extent = 1.0;
        };

        float percentile(std::vector<float> values, const double fraction) {
            const auto nth = values.begin() + static_cast<std::ptrdiff_t>(fraction * static_cast<double>(values.size() - 1));
            std::ranges::nth_element(values, nth);
            return *nth;
        }

        // Centers the cloud on its median, scales it to unit size and drops the far tail, where
        // captures of open scenes keep their sky and background shell.
        std::optional<Normalized> normalize(const RegistrationCloud& cloud, const std::stop_token& stop) {
            std::vector<std::size_t> valid;
            for (std::size_t i = 0; i < cloud.points.size(); ++i) {
                pollStop(i, stop);
                const auto& p = cloud.points[i];
                if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
                    valid.push_back(i);
            }
            if (valid.size() < MIN_POINTS)
                return std::nullopt;
            Normalized out;
            for (int axis = 0; axis < 3; ++axis) {
                throwIfStopped(stop);
                std::vector<float> values;
                values.reserve(valid.size());
                for (const auto i : valid)
                    values.push_back(cloud.points[i][axis]);
                out.center[axis] = percentile(std::move(values), 0.5);
            }
            std::vector<float> distances;
            distances.reserve(valid.size());
            const auto offset = [&](const std::size_t i) {
                const auto& p = cloud.points[i];
                return Eigen::Vector3d(Eigen::Vector3d(p.x, p.y, p.z) - out.center);
            };
            for (const auto i : valid)
                distances.push_back(static_cast<float>(offset(i).norm()));
            throwIfStopped(stop);
            const double limit = std::min(1.5 * percentile(distances, 0.95), 6.0 * percentile(distances, 0.5));
            if (!(limit > 0.0))
                return std::nullopt;
            out.extent = limit;
            const bool colored = cloud.colors.size() == cloud.points.size();
            for (std::size_t k = 0; k < valid.size(); ++k) {
                pollStop(k, stop);
                if (distances[k] > limit)
                    continue;
                out.samples.points.push_back((offset(valid[k]) / limit).cast<float>());
                const auto color = colored ? cloud.colors[valid[k]] : glm::vec3(0.5f);
                out.samples.colors.emplace_back(color.x, color.y, color.z);
            }
            return out.samples.points.size() < MIN_POINTS ? std::nullopt : std::optional(std::move(out));
        }

        // Interleaved bits of a point in the unit ball.
        std::uint64_t mortonCode(const Vec3& p) {
            std::uint64_t code = 0;
            for (int axis = 0; axis < 3; ++axis) {
                const auto cell = static_cast<std::uint32_t>(std::clamp((p[axis] + 1.0f) * 1023.0f, 0.0f, 2047.0f));
                for (int bit = 0; bit < 11; ++bit)
                    code |= static_cast<std::uint64_t>(cell >> bit & 1u) << (3 * bit + axis);
            }
            return code;
        }

        // The splats of a cloud in its normalized frame. Empty when there are too few to sharpen with.
        std::optional<Details> normalizeDetails(const RegistrationCloud& cloud, const Normalized& frame, const std::stop_token& stop) {
            Details out;
            // Neighbors in space next to each other in memory make the searches several times faster.
            std::vector<std::pair<std::uint64_t, std::uint32_t>> order;
            order.reserve(cloud.details.size());
            for (std::size_t i = 0; i < cloud.details.size(); ++i) {
                pollStop(i, stop);
                const auto& at = cloud.details[i].position;
                const Eigen::Vector3d p = (Eigen::Vector3d(at.x, at.y, at.z) - frame.center) / frame.extent;
                if (p.allFinite() && p.norm() <= 1.0)
                    order.emplace_back(mortonCode(p.cast<float>()), static_cast<std::uint32_t>(i));
            }
            throwIfStopped(stop);
            std::ranges::sort(order);
            for (std::size_t i = 0; i < order.size(); ++i) {
                pollStop(i, stop);
                const auto index = order[i].second;
                const auto& splat = cloud.details[index];
                const Eigen::Vector3d p = (Eigen::Vector3d(splat.position.x, splat.position.y, splat.position.z) - frame.center) / frame.extent;
                std::array<float, 3> scale{splat.scale.x, splat.scale.y, splat.scale.z};
                const auto axis = static_cast<int>(std::ranges::min_element(scale) - scale.begin());
                glm::vec3 local(0.0f);
                local[axis] = 1.0f;
                const glm::vec3 normal = glm::normalize(splat.rotation) * local;
                const float size = std::sqrt(scale[static_cast<std::size_t>((axis + 1) % 3)] * scale[static_cast<std::size_t>((axis + 2) % 3)]);
                if (!(size > 0.0f) || !std::isfinite(size) || !std::isfinite(normal.x + normal.y + normal.z))
                    continue;
                out.points.push_back(p.cast<float>());
                out.normals.emplace_back(normal.x, normal.y, normal.z);
                out.colors.emplace_back(splat.color.x, splat.color.y, splat.color.z);
                out.sizes.push_back(static_cast<float>(size / frame.extent));
            }
            return out.points.size() < MIN_DETAILS ? std::nullopt : std::optional(std::move(out));
        }

        std::optional<Similarity> toNormalized(const glm::dmat4& transform, const Normalized& moving, const Normalized& reference) {
            Eigen::Matrix3d linear;
            for (int c = 0; c < 3; ++c) {
                for (int r = 0; r < 3; ++r)
                    linear(r, c) = transform[c][r];
            }
            const double determinant = linear.determinant();
            if (!(determinant > 0.0) || !std::isfinite(determinant))
                return std::nullopt;
            const double scale = std::cbrt(determinant);
            const Eigen::Vector3d translation(transform[3][0], transform[3][1], transform[3][2]);
            Similarity out;
            out.scale = static_cast<float>(scale * moving.extent / reference.extent);
            out.rotation = Eigen::Quaterniond(Eigen::Matrix3d(linear / scale)).normalized().toRotationMatrix().cast<float>();
            out.translation = ((linear * moving.center + translation - reference.center) / reference.extent).cast<float>();
            return out;
        }

        glm::dmat4 fromNormalized(const Similarity& pose, const Normalized& moving, const Normalized& reference) {
            const double scale = static_cast<double>(pose.scale) * reference.extent / moving.extent;
            const Eigen::Matrix3d linear = scale * Eigen::Quaterniond(Eigen::Matrix3d(pose.rotation.cast<double>())).normalized().toRotationMatrix();
            const Eigen::Vector3d translation = reference.extent * pose.translation.cast<double>() + reference.center - linear * moving.center;
            glm::dmat4 out(1.0);
            for (int c = 0; c < 3; ++c) {
                for (int r = 0; r < 3; ++r)
                    out[c][r] = linear(r, c);
                out[3][c] = translation[c];
            }
            return out;
        }

        RegistrationCloud sampleSurface(const std::span<const RegistrationSplat> splats,
                                        const std::size_t sample_count, const std::uint32_t seed, const std::stop_token& stop) {
            std::vector<std::size_t> valid;
            std::vector<float> largest;
            for (std::size_t i = 0; i < splats.size(); ++i) {
                pollStop(i, stop);
                const auto& s = splats[i];
                // Written so that NaN fails every test. One bad value would poison the area table.
                const float turn = glm::dot(s.rotation, s.rotation);
                if (!(s.opacity >= 0.1f && s.opacity <= 1.0f) || !std::isfinite(s.position.x + s.position.y + s.position.z) ||
                    !(std::min({s.scale.x, s.scale.y, s.scale.z}) >= 0.0f) || !std::isfinite(s.scale.x + s.scale.y + s.scale.z) ||
                    !(turn > 1e-12f) || !std::isfinite(turn) || !std::isfinite(s.color.x + s.color.y + s.color.z))
                    continue;
                valid.push_back(i);
                largest.push_back(std::max({s.scale.x, s.scale.y, s.scale.z}));
            }
            if (valid.empty())
                return {};
            // Large Gaussians are mostly sky and haze. A plain wall can be a few large ones too, but those are opaque
            // thin disks, still small against the scene.
            glm::vec3 center(0.0f);
            for (int axis = 0; axis < 3; ++axis) {
                throwIfStopped(stop);
                std::vector<float> values(valid.size());
                std::ranges::transform(valid, values.begin(), [&](const std::size_t i) { return splats[i].position[axis]; });
                center[axis] = percentile(std::move(values), 0.5);
            }
            throwIfStopped(stop);
            std::vector<float> distances(valid.size());
            std::ranges::transform(valid, distances.begin(), [&](const std::size_t i) { return glm::length(splats[i].position - center); });
            const float disk_limit = 0.1f * percentile(std::move(distances), 0.5);
            throwIfStopped(stop);
            const float blob_limit = std::min(disk_limit, 4.0f * percentile(largest, 0.95));
            std::vector<double> cumulative;
            std::vector<std::size_t> kept;
            double area = 0.0;
            const float floor = 0.05f * percentile(largest, 0.5);
            for (std::size_t k = 0; k < valid.size(); ++k) {
                pollStop(k, stop);
                const auto& s = splats[valid[k]];
                const float smallest = std::min({s.scale.x, s.scale.y, s.scale.z});
                const float middle = s.scale.x + s.scale.y + s.scale.z - largest[k] - smallest;
                if (largest[k] > (s.opacity > 0.8f && smallest < 0.02f * middle ? disk_limit : blob_limit))
                    continue;
                area += static_cast<double>(s.opacity) * std::max(largest[k], floor) * std::max(middle, floor) + 1e-30;
                cumulative.push_back(area);
                kept.push_back(valid[k]);
            }
            if (kept.empty())
                return {};
            RegistrationCloud out;
            out.points.reserve(sample_count);
            out.colors.reserve(sample_count);
            std::mt19937 random(seed);
            std::normal_distribution<float> gaussian;
            std::uniform_real_distribution<double> jitter(0.0, 1.0);
            std::size_t index = 0;
            for (std::size_t i = 0; i < sample_count; ++i) {
                const double target = (static_cast<double>(i) + jitter(random)) / static_cast<double>(sample_count) * area;
                while (index + 1 < cumulative.size() && cumulative[index] < target)
                    ++index;
                pollStop(i, stop);
                const auto& s = splats[kept[index]];
                const glm::vec3 local(gaussian(random), gaussian(random), gaussian(random));
                out.points.push_back(s.position + glm::normalize(s.rotation) * (glm::clamp(local, -1.5f, 1.5f) * s.scale));
                out.colors.push_back(s.color);
            }
            throwIfStopped(stop);
            std::erase_if(kept, [&](const std::size_t i) {
                const auto& s = splats[i];
                const float smallest = std::min({s.scale.x, s.scale.y, s.scale.z});
                const float middle = s.scale.x + s.scale.y + s.scale.z - std::max({s.scale.x, s.scale.y, s.scale.z}) - smallest;
                return s.opacity < 0.5f || smallest > 0.35f * middle;
            });
            throwIfStopped(stop);
            std::ranges::shuffle(kept, random);
            kept.resize(std::min(kept.size(), MAX_DETAILS));
            out.details.reserve(kept.size());
            for (const auto i : kept)
                out.details.push_back(splats[i]);
            return out;
        }
    } // namespace

    RegistrationCloud sampleRegistrationCloud(const std::span<const RegistrationSplat> splats,
                                              const std::size_t sample_count, const std::uint32_t seed, const std::stop_token stop) {
        try {
            return sampleSurface(splats, sample_count, seed, stop);
        } catch (const Stopped&) {
            // LFS-CENSUS-OK(empty-catch): the caller asked for this.
            return {};
        }
    }

    bool transformSplats(std::vector<RegistrationSplat>& splats, const glm::mat4& transform, const std::stop_token& stop) {
        const glm::mat3 linear(transform);
        const glm::vec3 offset(transform[3]);
        const float determinant = glm::determinant(linear);
        const float size = std::max({glm::length(linear[0]), glm::length(linear[1]), glm::length(linear[2])});
        if (!std::isfinite(determinant) || !std::isfinite(size) || !std::isfinite(offset.x + offset.y + offset.z) ||
            !(std::abs(determinant) > 1e-9f * size * size * size))
            return false;
        // An ellipsoid has no handedness, so a mirrored similarity turns it like its negative does.
        const float scale = std::cbrt(determinant);
        const glm::mat3 turn = linear / scale;
        const glm::mat3 gram = glm::transpose(turn) * turn;
        bool uniform = true;
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r)
                uniform &= std::abs(gram[c][r] - (c == r ? 1.0f : 0.0f)) < 1e-4f;
        }
        const glm::quat rotation = uniform ? glm::normalize(glm::quat_cast(turn)) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        try {
            parallelFor(splats.size(), stop, [&](const std::size_t i) {
                auto& splat = splats[i];
                splat.position = linear * splat.position + offset;
                if (uniform) {
                    splat.rotation = rotation * splat.rotation;
                    splat.scale *= std::abs(scale);
                    return;
                }
                const float length = glm::dot(splat.rotation, splat.rotation);
                if (!(length > 1e-12f) || !std::isfinite(length)) {
                    splat.opacity = 0.0f; // Skipped by the sampler.
                    return;
                }
                const glm::mat3 axes = linear * glm::mat3_cast(splat.rotation / std::sqrt(length));
                Eigen::Matrix3d shape;
                for (int c = 0; c < 3; ++c) {
                    for (int r = 0; r < 3; ++r)
                        shape(r, c) = static_cast<double>(axes[c][r]) * splat.scale[c];
                }
                if (!shape.allFinite()) {
                    splat.opacity = 0.0f;
                    return;
                }
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(shape * shape.transpose());
                if (solver.info() != Eigen::Success) {
                    splat.opacity = 0.0f;
                    return;
                }
                Eigen::Matrix3d basis = solver.eigenvectors();
                if (basis.determinant() < 0.0)
                    basis.col(0) = -basis.col(0);
                const Eigen::Quaternionf q = Eigen::Quaterniond(basis).normalized().cast<float>();
                const Eigen::Vector3f sizes = solver.eigenvalues().cwiseMax(0.0).cwiseSqrt().cast<float>();
                splat.rotation = glm::quat(q.w(), q.x(), q.y(), q.z());
                splat.scale = {sizes.x(), sizes.y(), sizes.z()};
            });
        } catch (const Stopped&) {
            // LFS-CENSUS-OK(empty-catch): the caller asked for this.
            return false;
        }
        return true;
    }

    namespace {
        std::expected<RegistrationResult, RegistrationError> search(
            const RegistrationCloud& moving_cloud, const RegistrationCloud& reference_cloud, const RegistrationOptions& options) {
            const auto report = [&](const float fraction) {
                if (options.progress)
                    options.progress(fraction);
                return !options.stop.stop_requested();
            };
            if (!report(0.0f))
                return std::unexpected(RegistrationError::Cancelled);
            const auto moving = normalize(moving_cloud, options.stop);
            const auto reference = normalize(reference_cloud, options.stop);
            if (!moving || !reference)
                return std::unexpected(RegistrationError::TooFewPoints);

            const auto surface = buildSurface(reference->samples, voxelForCount(reference->samples, 1.0f, REFERENCE_PATCHES, options.stop), options.stop);
            if (surface.points.size() < MIN_POINTS)
                return std::unexpected(RegistrationError::TooFewPoints);
            const PointTree surface_tree(surface.points);

            // Ladder of moving surfaces. Matching patch size against patch size recovers the scale.
            std::vector<Surface> ladder;
            const float finest = voxelForCount(moving->samples, 1.0f, std::min(MAX_LADDER_PATCHES, moving->samples.points.size() / 3), options.stop);
            for (float voxel = finest;; voxel *= std::numbers::sqrt2_v<float>) {
                auto level = buildSurface(moving->samples, voxel, options.stop);
                const auto size = level.points.size();
                if (size >= MIN_POINTS)
                    ladder.push_back(std::move(level));
                if (size < MIN_LADDER_PATCHES || voxel > 1.0f)
                    break;
                if (options.stop.stop_requested())
                    return std::unexpected(RegistrationError::Cancelled);
            }
            if (ladder.empty())
                return std::unexpected(RegistrationError::TooFewPoints);
            if (!report(0.15f))
                return std::unexpected(RegistrationError::Cancelled);

            std::vector<Hypothesis> hypotheses;
            for (const auto& guess : options.initial_guesses) {
                if (const auto pose = toNormalized(guess, *moving, *reference))
                    hypotheses.push_back({*pose, 0.0});
            }
            const std::size_t guesses = hypotheses.size();
            if (options.global_search) {
                const auto reference_features = describe(surface, options.stop);
                for (std::size_t i = 0; i < ladder.size(); ++i) {
                    const auto matches = matchFeatures(describe(ladder[i], options.stop), reference_features, options.stop);
                    const auto found = cliqueHypotheses(ladder[i], surface, matches, options.stop);
                    hypotheses.insert(hypotheses.end(), found.begin(), found.end());
                    if (!report(0.15f + 0.55f * static_cast<float>(i + 1) / static_cast<float>(ladder.size())))
                        return std::unexpected(RegistrationError::Cancelled);
                }
            }
            if (hypotheses.empty())
                return std::unexpected(RegistrationError::NoMatch);

            parallelFor(hypotheses.size(), options.stop, [&](const std::size_t i) {
                hypotheses[i].score = measureAgreement(hypotheses[i].pose, ladder, surface, surface_tree).similarity;
            });
            // Guesses from the user are always refined, whatever they score before that.
            std::ranges::sort(hypotheses.begin() + static_cast<std::ptrdiff_t>(guesses), hypotheses.end(), std::greater{}, &Hypothesis::score);
            std::vector<Hypothesis> candidates;
            for (std::size_t i = 0; i < hypotheses.size() && candidates.size() < guesses + REFINED_HYPOTHESES; ++i) {
                if (i < guesses || std::ranges::none_of(candidates, [&](const Hypothesis& c) { return sameCandidate(c.pose, hypotheses[i].pose); }))
                    candidates.push_back(hypotheses[i]);
            }

            const auto levelFor = [&](const float voxel) -> const Surface& {
                return *std::ranges::min_element(ladder, {}, [&](const Surface& s) { return std::abs(std::log(s.voxel / voxel)); });
            };
            const auto settle = [&](Hypothesis& candidate, const float radius, const int iterations, const std::size_t stride) {
                const auto& level = levelFor(surface.voxel / candidate.pose.scale);
                const PointTree level_tree(level.points);
                const auto refined = refine(candidate.pose, level, surface, level_tree, surface_tree,
                                            radius * surface.voxel, 1.5f * surface.voxel, iterations, options.stop, stride);
                candidate.pose = refined.pose;
                candidate.score = refined.valid ? measureAgreement(candidate.pose, ladder, surface, surface_tree).similarity : 0.0;
            };
            const auto distinct = [&](const std::size_t limit, const auto& same, std::vector<Hypothesis> kept = {}) {
                const std::size_t total = kept.size() + limit;
                std::ranges::sort(candidates, std::greater{}, &Hypothesis::score);
                for (const auto& c : candidates) {
                    if (kept.size() < total && c.score > 0.0 &&
                        std::ranges::none_of(kept, [&](const Hypothesis& k) { return same(k.pose, c.pose); }))
                        kept.push_back(c);
                }
                return kept;
            };
            // A guess on its own is close. Reaching further would let it slide along walls and floors.
            const float basin = options.global_search ? 6.0f : 3.0f;
            // A short pass over half of the patches sorts the candidates, the leaders get the rest.
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                settle(candidates[i], basin, 12, 2);
                if (!report(0.7f + 0.1f * static_cast<float>(i + 1) / static_cast<float>(candidates.size())))
                    return std::unexpected(RegistrationError::Cancelled);
            }
            // Rivals with another answer stay in even when variations of one pose fill the lead. Without them
            // an ambiguous scene would look settled.
            candidates = distinct(RIVALS, sameAnswer, distinct(LEADERS, sameCandidate));
            for (auto& candidate : candidates) {
                settle(candidate, basin, 30, 1);
                if (options.stop.stop_requested())
                    return std::unexpected(RegistrationError::Cancelled);
            }
            candidates = distinct(FINALISTS, sameAnswer);
            if (candidates.empty())
                return std::unexpected(RegistrationError::NoMatch);
            if (!report(0.85f))
                return std::unexpected(RegistrationError::Cancelled);

            // Polish the leading distinct poses on finer patches and judge them there. The right pose keeps
            // its agreement at that size, while a chance fit loses it.
            const float fine_voxel = std::max(surface.voxel * 0.45f, voxelForCount(reference->samples, 1.0f, reference->samples.points.size() / 5, options.stop));
            const auto fine_reference = buildSurface(reference->samples, fine_voxel, options.stop);
            if (fine_reference.points.size() < MIN_POINTS)
                return std::unexpected(RegistrationError::TooFewPoints);
            const PointTree reference_tree(fine_reference.points);
            struct Final {
                Similarity pose;
                Agreement agreement;
            };
            std::vector<Final> finals;
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                std::vector<Surface> fine_moving;
                fine_moving.push_back(buildSurface(moving->samples, fine_voxel / candidates[i].pose.scale, options.stop));
                if (fine_moving.front().points.size() >= MIN_POINTS) {
                    const PointTree moving_tree(fine_moving.front().points);
                    const auto refined = refine(candidates[i].pose, fine_moving.front(), fine_reference, moving_tree, reference_tree,
                                                3.0f * surface.voxel, 1.5f * fine_voxel, 16, options.stop, 2);
                    if (refined.valid)
                        finals.push_back({refined.pose, measureAgreement(refined.pose, fine_moving, fine_reference, reference_tree)});
                }
                if (!report(0.85f + 0.1f * static_cast<float>(i + 1) / static_cast<float>(candidates.size())))
                    return std::unexpected(RegistrationError::Cancelled);
            }
            if (finals.empty())
                return std::unexpected(RegistrationError::NoMatch);
            std::ranges::sort(finals, std::greater{}, [](const Final& f) { return f.agreement.similarity; });
            auto best = finals.front();
            RegistrationResult result;
            for (const auto& other : finals) {
                if (!sameAnswer(best.pose, other.pose)) {
                    result.runner_up = other.agreement.similarity;
                    break;
                }
            }
            // The surviving pose runs to convergence on a quarter of the patches, then settles on the closest
            // matches only, which ignore what one capture lacks.
            // Everything reported below is measured again on the pose that this leaves.
            const std::vector<Surface> fine_moving{buildSurface(moving->samples, fine_voxel / best.pose.scale, options.stop)};
            if (fine_moving.front().points.size() < MIN_POINTS)
                return std::unexpected(RegistrationError::NoMatch);
            const PointTree moving_tree(fine_moving.front().points);
            const auto settled = refine(best.pose, fine_moving.front(), fine_reference, moving_tree, reference_tree,
                                        1.5f * fine_voxel, 1.5f * fine_voxel, 200, options.stop, 4);
            if (!settled.valid)
                return std::unexpected(RegistrationError::NoMatch);
            const auto polished = refine(settled.pose, fine_moving.front(), fine_reference, moving_tree, reference_tree,
                                         1.5f * fine_voxel, POLISH_RADIUS * fine_voxel, 100, options.stop);
            if (!polished.valid)
                return std::unexpected(RegistrationError::NoMatch);
            // The rivals did not get this treatment, so the lead is judged on what all of them had.
            const double contest = best.agreement.similarity;
            best = {polished.pose, measureAgreement(polished.pose, fine_moving, fine_reference, reference_tree)};
            if (!report(0.96f))
                return std::unexpected(RegistrationError::Cancelled);
            // The splats themselves have the last word, as long as they only sharpen what the surfaces found.
            const auto moving_details = normalizeDetails(moving_cloud, *moving, options.stop);
            const auto reference_details = normalizeDetails(reference_cloud, *reference, options.stop);
            bool converged = polished.last_step <= MAX_LAST_STEP;
            if (moving_details && reference_details) {
                const auto sharp = sharpen(best.pose, *moving_details, *reference_details, options.stop);
                if (sharp.valid && sharp.last_step < 0.1 && posesWithin(sharp.pose, best.pose, 2.0f, 0.04f, 0.03f)) {
                    const auto agreement = measureAgreement(sharp.pose, fine_moving, fine_reference, reference_tree);
                    if (agreement.similarity >= 0.9 * best.agreement.similarity) {
                        best = {sharp.pose, agreement};
                        converged = true;
                        result.sharpened = true;
                    }
                }
            }
            const auto evidence = assess(best.pose, fine_moving.front(), fine_reference, moving_tree, reference_tree,
                                         POLISH_RADIUS * fine_voxel, options.stop);
            if (!evidence)
                return std::unexpected(RegistrationError::NoMatch);
            if (!report(1.0f))
                return std::unexpected(RegistrationError::Cancelled);
            result.transform = fromNormalized(best.pose, *moving, *reference);
            result.scale = glm::length(glm::dvec3(result.transform[0]));
            result.similarity = best.agreement.similarity;
            result.overlap = std::min(1.0, best.agreement.overlap);
            result.rms = evidence->rms * reference->extent;
            result.observability = evidence->observability;
            // Without a search the caller vouches for the place, so less shared surface is enough.
            // It also has to end near the guess, or something else pulled it away.
            const bool near_guess = options.global_search || std::ranges::any_of(options.initial_guesses, [&](const glm::dmat4& guess) {
                                        const auto start = toNormalized(guess, *moving, *reference);
                                        return start && posesWithin(best.pose, *start, 8.0f, 0.1f, 0.08f);
                                    });
            const double strictness = options.global_search ? 1.0 : 0.5;
            result.reliable = near_guess && converged && result.observability >= MIN_OBSERVABILITY &&
                              result.similarity >= strictness * MIN_SIMILARITY && result.overlap >= strictness * MIN_OVERLAP &&
                              (!options.global_search || std::min(contest, result.similarity) >= MIN_LEAD * result.runner_up);
            return result;
        }
    } // namespace

    std::expected<RegistrationResult, RegistrationError> registerModels(
        const RegistrationCloud& moving, const RegistrationCloud& reference, const RegistrationOptions& options) {
        try {
            return search(moving, reference, options);
        } catch (const Stopped&) {
            // LFS-CENSUS-OK(empty-catch): the caller asked for this.
            return std::unexpected(RegistrationError::Cancelled);
        }
    }
} // namespace lfs::geometry
