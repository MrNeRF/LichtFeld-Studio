/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "depth_sparse_check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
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
        constexpr double kSameSurfaceLog = 0.08;        // A view placed a point when its depth is this close.
        constexpr double kSupportSameSurfaceLog = 0.02; // Tight agreement required for SupportedSurface to veto contradictions.

        // Two-sided forward-surface contradiction parameters (Astra-4 #1).
        constexpr size_t kMaxPlaneNeighbors = 32;
        constexpr size_t kMinPlaneNeighbors = 12;
        constexpr size_t kMinFrontNeighbors = 8;
        constexpr double kFrontMajority = 0.65;
        constexpr double kFrontMinLogError = 0.025; // ~2.5% closer than landmark plane.
        constexpr double kFrontBandHalfLog = 0.06;  // Tight depth band around erroneous dense surface; preserves closer foreground.
        constexpr float kStrongForegroundConfidenceVeto = 0.5f;
        constexpr double kMinPlaneInlierFraction = 0.72;
        constexpr double kMinPlaneEigenRatio = 0.04;
        constexpr double kMinIncidenceCos = 0.15;
        constexpr double kMaxRelativePlaneRoughness = 0.05;

        // Multi-view photometric verification parameters.
        constexpr double kMinParallaxRad = 3.0 * std::numbers::pi / 180.0;
        constexpr double kMaxParallaxRad = 65.0 * std::numbers::pi / 180.0;
        constexpr double kMinIndependentBaselineAngleRad = 3.0 * std::numbers::pi / 180.0;
        constexpr double kMinBaselineDepthRatio = 0.04;
        constexpr size_t kMaxPhotoSources = 8;
        constexpr int kPatchHalfRadius = 2; // 5x5 grid with stride 2 px (9x9 px footprint).
        constexpr int kPatchStridePx = 2;
        constexpr float kMinPatchStd = 3.0f;
        constexpr float kMinSourcePatchStd = 2.0f;
        constexpr double kMinPlaneZncc = 0.50;
        constexpr double kMinZnccAdvantage = 0.12;
        constexpr double kMaxResidualRatioForReject = 0.50;
        constexpr double kMinDenseFavoredZncc = 0.45;
        constexpr double kMinDenseFavoredMargin = 0.08;

        bool usable(const core::Tensor& depth, const int width, const int height) {
            return depth.is_valid() && depth.device() == core::Device::CPU && depth.is_contiguous() &&
                   depth.dtype() == core::DataType::Float32 && depth.numel() == size_t(width) * size_t(height);
        }

        bool positive(const double value) { return std::isfinite(value) && value > 0; }

        struct Sample {
            double x = 0, y = 0;
            float landmark_depth = 0;
            float log_error = 0; // Positive where the depth map lies behind the landmark.
            glm::dvec3 world{0};
        };

        template <size_t N>
        float medianOf(std::array<float, N>& vals, const size_t count) {
            if (count == 0)
                return 0.f;
            const size_t mid = count / 2;
            std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(mid), vals.begin() + std::ptrdiff_t(count));
            return vals[mid];
        }

        template <size_t N>
        bool isSurrounded(std::array<double, N>& dirs, const size_t count) {
            if (count < 3)
                return false;
            std::sort(dirs.begin(), dirs.begin() + std::ptrdiff_t(count));
            double gap = dirs[0] + 2.0 * std::numbers::pi - dirs[count - 1];
            for (size_t k = 1; k < count; ++k)
                gap = std::max(gap, dirs[k] - dirs[k - 1]);
            return gap < std::numbers::pi;
        }

        // Exact symmetric 3x3 Jacobi eigendecomposition sorted in ascending eigenvalue order.
        void eigenSymmetric3x3(const std::array<std::array<double, 3>, 3>& a_in,
                               std::array<double, 3>& evals,
                               std::array<glm::dvec3, 3>& evecs) {
            auto a = a_in;
            std::array<std::array<double, 3>, 3> v = {{{1.0, 0.0, 0.0},
                                                       {0.0, 1.0, 0.0},
                                                       {0.0, 0.0, 1.0}}};
            for (int iter = 0; iter < 24; ++iter) {
                int p = 0, q = 1;
                double max_off = std::abs(a[0][1]);
                if (std::abs(a[0][2]) > max_off) {
                    p = 0;
                    q = 2;
                    max_off = std::abs(a[0][2]);
                }
                if (std::abs(a[1][2]) > max_off) {
                    p = 1;
                    q = 2;
                    max_off = std::abs(a[1][2]);
                }
                if (max_off < 1e-14)
                    break;
                const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                              : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = a[q][p] = 0.0;
                const int r = 3 - p - q;
                const double arp = a[r][p], arq = a[r][q];
                a[r][p] = a[p][r] = c * arp - s * arq;
                a[r][q] = a[q][r] = s * arp + c * arq;
                for (int k = 0; k < 3; ++k) {
                    const double vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
            std::array<int, 3> order{0, 1, 2};
            std::sort(order.begin(), order.end(), [&](int i, int j) { return a[i][i] < a[j][j]; });
            for (int k = 0; k < 3; ++k) {
                const int idx = order[k];
                evals[k] = a[idx][idx];
                evecs[k] = glm::dvec3(v[0][idx], v[1][idx], v[2][idx]);
            }
        }

        struct LocalPlaneFit {
            bool valid = false;
            glm::dvec3 point{0.0};
            glm::dvec3 normal{0.0};
            double sigma_plane = 0.0;
        };

        // Fits a robust single-layer local plane to up to 32 world landmarks via deterministic RANSAC
        // followed by PCA refit, rejecting collinear or ambiguous multi-layer neighborhoods.
        LocalPlaneFit fitRobustLocalPlane(const std::vector<std::pair<double, const Sample*>>& neighbors,
                                          const glm::dvec3& camera_center) {
            LocalPlaneFit fit;
            const size_t n = neighbors.size();
            if (n < kMinFrontNeighbors)
                return fit;

            std::array<double, kMaxPlaneNeighbors> depths{};
            for (size_t i = 0; i < n; ++i)
                depths[i] = double(neighbors[i].second->landmark_depth);
            std::nth_element(depths.begin(), depths.begin() + std::ptrdiff_t(n / 2), depths.begin() + std::ptrdiff_t(n));
            const double median_depth = depths[n / 2];
            if (!positive(median_depth))
                return fit;

            const double ransac_band = std::max(0.025 * median_depth, 0.015);
            double best_loss = std::numeric_limits<double>::infinity();
            glm::dvec3 best_n(0.0);
            glm::dvec3 best_p0(0.0);
            bool found_plane = false;

            // Deterministic well-spaced triplets over sorted neighbors.
            constexpr size_t kMaxTriplets = 36;
            const size_t step_a = std::max<size_t>(1, n / 6);
            size_t tried = 0;
            for (size_t a = 0; a < n && tried < kMaxTriplets; a += step_a) {
                for (size_t b = a + std::max<size_t>(1, n / 5); b < n && tried < kMaxTriplets; b += std::max<size_t>(1, n / 4)) {
                    const size_t c = (b + std::max<size_t>(1, n / 3)) % n;
                    if (c == a || c == b)
                        continue;
                    ++tried;
                    const glm::dvec3& pa = neighbors[a].second->world;
                    const glm::dvec3& pb = neighbors[b].second->world;
                    const glm::dvec3& pc = neighbors[c].second->world;
                    const glm::dvec3 cr = glm::cross(pb - pa, pc - pa);
                    const double cr_len = glm::length(cr);
                    if (!(cr_len > 1e-6))
                        continue;
                    const glm::dvec3 cand_n = cr / cr_len;
                    double loss = 0.0;
                    for (size_t k = 0; k < n; ++k) {
                        const double d = std::abs(glm::dot(cand_n, neighbors[k].second->world - pa));
                        const double clipped = std::min(d, ransac_band);
                        loss += clipped * clipped;
                    }
                    if (loss < best_loss) {
                        best_loss = loss;
                        best_n = cand_n;
                        best_p0 = pa;
                        found_plane = true;
                    }
                }
            }
            if (!found_plane)
                return fit;

            // Refit with PCA on RANSAC inliers.
            glm::dvec3 mean(0.0);
            size_t inliers = 0;
            std::array<uint8_t, kMaxPlaneNeighbors> is_inlier{};
            for (size_t k = 0; k < n; ++k) {
                const double d = std::abs(glm::dot(best_n, neighbors[k].second->world - best_p0));
                if (d <= ransac_band) {
                    is_inlier[k] = 1;
                    mean += neighbors[k].second->world;
                    ++inliers;
                }
            }
            if (inliers < kMinFrontNeighbors || double(inliers) < kMinPlaneInlierFraction * double(n))
                return fit;
            mean /= double(inliers);

            std::array<std::array<double, 3>, 3> cov{{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};
            for (size_t k = 0; k < n; ++k) {
                if (!is_inlier[k])
                    continue;
                const glm::dvec3 d = neighbors[k].second->world - mean;
                cov[0][0] += d.x * d.x;
                cov[0][1] += d.x * d.y;
                cov[0][2] += d.x * d.z;
                cov[1][1] += d.y * d.y;
                cov[1][2] += d.y * d.z;
                cov[2][2] += d.z * d.z;
            }
            cov[1][0] = cov[0][1];
            cov[2][0] = cov[0][2];
            cov[2][1] = cov[1][2];

            std::array<double, 3> evals{};
            std::array<glm::dvec3, 3> evecs{};
            eigenSymmetric3x3(cov, evals, evecs);
            // Reject collinear / degenerate 1D landmark sets (e.g. pole/edge).
            if (!(evals[2] > 1e-8) || evals[1] < kMinPlaneEigenRatio * evals[2])
                return fit;

            glm::dvec3 normal = glm::normalize(evecs[0]);
            if (glm::dot(normal, camera_center - mean) < 0.0)
                normal = -normal;

            // Compute robust MAD plane residual over all neighborhood landmarks and reject multi-layer regions.
            std::array<double, kMaxPlaneNeighbors> signed_r{};
            for (size_t k = 0; k < n; ++k)
                signed_r[k] = glm::dot(normal, neighbors[k].second->world - mean);
            std::array<double, kMaxPlaneNeighbors> sorted_r = signed_r;
            std::nth_element(sorted_r.begin(), sorted_r.begin() + std::ptrdiff_t(n / 2), sorted_r.begin() + std::ptrdiff_t(n));
            const double med_r = sorted_r[n / 2];
            const glm::dvec3 plane_pt = mean + med_r * normal;

            std::array<double, kMaxPlaneNeighbors> abs_r{};
            for (size_t k = 0; k < n; ++k)
                abs_r[k] = std::abs(signed_r[k] - med_r);
            std::nth_element(abs_r.begin(), abs_r.begin() + std::ptrdiff_t(n / 2), abs_r.begin() + std::ptrdiff_t(n));
            const double sigma_plane = 1.4826 * abs_r[n / 2];
            if (!std::isfinite(sigma_plane) || sigma_plane > kMaxRelativePlaneRoughness * median_depth)
                return fit;

            const double layer_tol = std::max(3.5 * sigma_plane, 0.025 * median_depth);
            size_t layer_inliers = 0;
            for (size_t k = 0; k < n; ++k) {
                if (std::abs(signed_r[k] - med_r) <= layer_tol)
                    ++layer_inliers;
            }
            if (double(layer_inliers) < kMinPlaneInlierFraction * double(n))
                return fit;

            fit.valid = true;
            fit.point = plane_pt;
            fit.normal = normal;
            fit.sigma_plane = sigma_plane;
            return fit;
        }

        struct GrayViewData {
            int width = 0;
            int height = 0;
            std::vector<float> luma;   // [0..255]
            std::vector<uint8_t> mask; // Optional: empty means all valid; otherwise 1 = valid.
            bool valid = false;

            [[nodiscard]] bool sampleBilinear(const double x, const double y, float& out_luma) const noexcept {
                if (!valid || !(x >= 0.5 && y >= 0.5 && x <= double(width) - 1.5 && y <= double(height) - 1.5))
                    return false;
                const int x0 = int(std::floor(x));
                const int y0 = int(std::floor(y));
                const int x1 = x0 + 1;
                const int y1 = y0 + 1;
                const size_t i00 = size_t(y0) * size_t(width) + size_t(x0);
                const size_t i10 = i00 + 1;
                const size_t i01 = size_t(y1) * size_t(width) + size_t(x0);
                const size_t i11 = i01 + 1;
                if (!mask.empty() && (!mask[i00] || !mask[i10] || !mask[i01] || !mask[i11]))
                    return false;
                const float fx = float(x - double(x0));
                const float fy = float(y - double(y0));
                const float v0 = luma[i00] * (1.f - fx) + luma[i10] * fx;
                const float v1 = luma[i01] * (1.f - fx) + luma[i11] * fx;
                out_luma = v0 * (1.f - fy) + v1 * fy;
                return std::isfinite(out_luma);
            }
        };

        std::shared_ptr<const GrayViewData> extractGrayView(const SparseCheckView& view) {
            auto out = std::make_shared<GrayViewData>();
            if (!view.rgb || view.width <= 0 || view.height <= 0)
                return out;
            const auto rgb_t = view.rgb();
            if (!rgb_t.is_valid() || rgb_t.device() != core::Device::CPU || !rgb_t.is_contiguous())
                return out;
            const size_t pixels = size_t(view.width) * size_t(view.height);
            out->width = view.width;
            out->height = view.height;
            out->luma.resize(pixels);

            const bool is_hwc3 = rgb_t.ndim() == 3 && rgb_t.shape()[0] == size_t(view.height) &&
                                 rgb_t.shape()[1] == size_t(view.width) && rgb_t.shape()[2] == 3;
            const bool is_hw = rgb_t.ndim() == 2 && rgb_t.shape()[0] == size_t(view.height) &&
                               rgb_t.shape()[1] == size_t(view.width);
            if (!is_hwc3 && !is_hw)
                return out;

            if (rgb_t.dtype() == core::DataType::UInt8) {
                const uint8_t* p = rgb_t.ptr<uint8_t>();
                if (is_hwc3) {
                    for (size_t i = 0; i < pixels; ++i)
                        out->luma[i] = 0.299f * float(p[3 * i]) + 0.587f * float(p[3 * i + 1]) + 0.114f * float(p[3 * i + 2]);
                } else {
                    for (size_t i = 0; i < pixels; ++i)
                        out->luma[i] = float(p[i]);
                }
            } else if (rgb_t.dtype() == core::DataType::Float32) {
                const float* p = rgb_t.ptr<float>();
                float max_val = 0.f;
                const size_t probe_step = std::max<size_t>(1, pixels / 1024);
                for (size_t i = 0; i < pixels; i += probe_step) {
                    const float v = is_hwc3 ? std::max({p[3 * i], p[3 * i + 1], p[3 * i + 2]}) : p[i];
                    if (std::isfinite(v))
                        max_val = std::max(max_val, v);
                }
                const float scale = (max_val <= 1.5f) ? 255.f : 1.f;
                if (is_hwc3) {
                    for (size_t i = 0; i < pixels; ++i)
                        out->luma[i] = scale * (0.299f * p[3 * i] + 0.587f * p[3 * i + 1] + 0.114f * p[3 * i + 2]);
                } else {
                    for (size_t i = 0; i < pixels; ++i)
                        out->luma[i] = scale * p[i];
                }
            } else {
                return out;
            }

            if (view.valid_mask.is_valid() && view.valid_mask.device() == core::Device::CPU &&
                view.valid_mask.is_contiguous() && view.valid_mask.numel() == pixels) {
                out->mask.resize(pixels, 0);
                if (view.valid_mask.dtype() == core::DataType::UInt8) {
                    const uint8_t* m = view.valid_mask.ptr<uint8_t>();
                    for (size_t i = 0; i < pixels; ++i)
                        out->mask[i] = m[i] > 0 ? 1 : 0;
                } else if (view.valid_mask.dtype() == core::DataType::Float32) {
                    const float* m = view.valid_mask.ptr<float>();
                    for (size_t i = 0; i < pixels; ++i)
                        out->mask[i] = (std::isfinite(m[i]) && m[i] > 0.5f) ? 1 : 0;
                }
            }
            out->valid = true;
            return out;
        }

        // Matched-sample planar-homography ZNCC comparing both the landmark plane hypothesis (plane_pt)
        // and the closer dense hypothesis (dense_pt) over the EXACT SAME valid pixel subset.
        // Returns false (abstain) whenever either hypothesis fails projection, falls out of bounds,
        // is masked, or lacks texture — NEVER substitutes -1.0 for an invalid dense patch.
        bool comparePlanarPatchPairZncc(const SparseCheckView& ref_view,
                                        const GrayViewData& ref_gray,
                                        const SparseCheckView& src_view,
                                        const GrayViewData& src_gray,
                                        const glm::dmat3& src_w2c,
                                        const double ref_cx,
                                        const double ref_cy,
                                        const glm::dvec3& plane_pt,
                                        const glm::dvec3& dense_pt,
                                        const glm::dvec3& plane_n,
                                        double& out_zncc_plane,
                                        double& out_zncc_dense) {
            constexpr int kSide = 2 * kPatchHalfRadius + 1;
            constexpr int kMaxSamples = kSide * kSide;
            constexpr int kMinValidSamples = (kMaxSamples * 3) / 4;

            const double plane_d = glm::dot(plane_n, plane_pt - ref_view.center);
            const double dense_d = glm::dot(plane_n, dense_pt - ref_view.center);
            if (!(plane_d < -1e-6) || !(dense_d < -1e-6))
                return false;

            std::array<float, kMaxSamples> r_vals{};
            std::array<float, kMaxSamples> p_vals{};
            std::array<float, kMaxSamples> d_vals{};
            int count = 0;
            for (int dy = -kPatchHalfRadius; dy <= kPatchHalfRadius; ++dy) {
                const double ry = ref_cy + double(dy * kPatchStridePx);
                for (int dx = -kPatchHalfRadius; dx <= kPatchHalfRadius; ++dx) {
                    const double rx = ref_cx + double(dx * kPatchStridePx);
                    float rv = 0.f;
                    if (!ref_gray.sampleBilinear(rx, ry, rv))
                        continue;
                    const glm::dvec3 ray_w =
                        ref_view.rotation * glm::dvec3((rx - ref_view.cx) / ref_view.fx,
                                                       (ry - ref_view.cy) / ref_view.fy, 1.0);
                    const double denom = glm::dot(plane_n, ray_w);
                    if (!(denom < -1e-6))
                        continue;

                    const double zp_ref = plane_d / denom;
                    const double zd_ref = dense_d / denom;
                    if (!positive(zp_ref) || !positive(zd_ref))
                        continue;

                    const glm::dvec3 xp_world = ref_view.center + zp_ref * ray_w;
                    const glm::dvec3 psp = src_w2c * (xp_world - src_view.center);
                    if (!positive(psp.z))
                        continue;
                    const double spx = src_view.fx * psp.x / psp.z + src_view.cx;
                    const double spy = src_view.fy * psp.y / psp.z + src_view.cy;
                    float pv = 0.f;
                    if (!src_gray.sampleBilinear(spx, spy, pv))
                        continue;

                    const glm::dvec3 xd_world = ref_view.center + zd_ref * ray_w;
                    const glm::dvec3 psd = src_w2c * (xd_world - src_view.center);
                    if (!positive(psd.z))
                        continue;
                    const double sdx = src_view.fx * psd.x / psd.z + src_view.cx;
                    const double sdy = src_view.fy * psd.y / psd.z + src_view.cy;
                    float dv = 0.f;
                    if (!src_gray.sampleBilinear(sdx, sdy, dv))
                        continue;

                    r_vals[size_t(count)] = rv;
                    p_vals[size_t(count)] = pv;
                    d_vals[size_t(count)] = dv;
                    ++count;
                }
            }
            if (count < kMinValidSamples)
                return false;

            double sum_r = 0.0, sum_p = 0.0, sum_d = 0.0;
            for (int i = 0; i < count; ++i) {
                sum_r += double(r_vals[size_t(i)]);
                sum_p += double(p_vals[size_t(i)]);
                sum_d += double(d_vals[size_t(i)]);
            }
            const double mean_r = sum_r / double(count);
            const double mean_p = sum_p / double(count);
            const double mean_d = sum_d / double(count);

            double var_r = 0.0, var_p = 0.0, var_d = 0.0, cov_p = 0.0, cov_d = 0.0;
            for (int i = 0; i < count; ++i) {
                const double dr = double(r_vals[size_t(i)]) - mean_r;
                const double dp = double(p_vals[size_t(i)]) - mean_p;
                const double dd = double(d_vals[size_t(i)]) - mean_d;
                var_r += dr * dr;
                var_p += dp * dp;
                var_d += dd * dd;
                cov_p += dr * dp;
                cov_d += dr * dd;
            }
            const double std_r = std::sqrt(var_r / double(count));
            const double std_p = std::sqrt(var_p / double(count));
            const double std_d = std::sqrt(var_d / double(count));
            if (std_r < double(kMinPatchStd) ||
                std_p < double(kMinSourcePatchStd) ||
                std_d < double(kMinSourcePatchStd)) {
                return false;
            }
            const double denom_p = std::sqrt(var_r * var_p);
            const double denom_d = std::sqrt(var_r * var_d);
            if (!(denom_p > 1e-9) || !(denom_d > 1e-9))
                return false;
            out_zncc_plane = std::clamp(cov_p / denom_p, -1.0, 1.0);
            out_zncc_dense = std::clamp(cov_d / denom_d, -1.0, 1.0);
            return std::isfinite(out_zncc_plane) && std::isfinite(out_zncc_dense);
        }

        size_t countIndependentViewingDirections(const std::vector<glm::dvec3>& dirs) {
            std::vector<glm::dvec3> chosen;
            chosen.reserve(dirs.size());
            const double cos_thresh = std::cos(kMinIndependentBaselineAngleRad);
            for (const auto& d : dirs) {
                bool independent = true;
                for (const auto& prev : chosen) {
                    if (glm::dot(d, prev) > cos_thresh) {
                        independent = false;
                        break;
                    }
                }
                if (independent)
                    chosen.push_back(d);
            }
            return chosen.size();
        }
    } // namespace

    SparseDepthCheck::SparseDepthCheck(std::vector<SparseCheckView> views, const std::span<const glm::dvec3> landmarks,
                                       const std::stop_token stop)
        : views_(std::move(views)),
          evidence_(views_.size()) {
        tbb::parallel_for(size_t{0}, views_.size(), [&](const size_t i) {
            if (!stop.stop_requested())
                evidence_[i] = examine(views_[i], landmarks);
        });
        if (!stop.stop_requested())
            verifyFrontCandidates(stop);
    }

    size_t SparseDepthCheck::contradictedViews() const {
        return size_t(std::ranges::count_if(evidence_, [](const Evidence& e) {
            return e.contradicted_cells > 0 || e.learned_contradicted_cells > 0;
        }));
    }

    SparseDepthVote SparseDepthCheck::pixelVote(const size_t view, const int x, const int y, const float depth) const {
        if (view >= views_.size() || view >= evidence_.size())
            return SparseDepthVote::Unknown;
        const auto& cam = views_[view];
        if (x < 0 || y < 0 || x >= cam.width || y >= cam.height)
            return SparseDepthVote::Unknown;
        return verdictAt(evidence_[view].final_grid, x, y, depth);
    }

    SparseDepthCheck::GridEvidence SparseDepthCheck::examineDepth(const SparseCheckView& view,
                                                                  const core::Tensor& depth,
                                                                  const std::span<const glm::dvec3> landmarks) {
        GridEvidence out;
        if (view.width <= 0 || view.height <= 0 || !(view.fx > 0 && view.fy > 0) || !usable(depth, view.width, view.height))
            return out;
        const float* z = depth.ptr<float>();

        // Landmarks binned by the search radius, so a query only visits its 3x3 (or 5x5 adaptive) bins.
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
                {x, y, float(pc.z), float(std::log(double(predicted) / pc.z)), landmark});
        }

        out.cols = (view.width + kCellPixels - 1) / kCellPixels;
        out.rows = (view.height + kCellPixels - 1) / kCellPixels;
        const size_t cells = size_t(out.cols) * size_t(out.rows);
        out.verdict.assign(cells, SparseDepthVote::Unknown);
        out.nearest_contradiction.assign(cells, 0.f);
        out.median_log_bias.assign(cells, 0.f);
        out.front_cutoff.assign(cells, 0.f);
        out.front_band_min.assign(cells, 0.f);

        std::vector<std::pair<double, const Sample*>> found;
        std::vector<std::pair<double, const Sample*>> plane_found;
        std::array<double, kMaxNeighbors> directions{};
        std::array<float, kMaxNeighbors> bias_buf{};
        std::array<float, kMaxNeighbors> tight_bias_buf{};
        std::array<double, kMaxPlaneNeighbors> front_directions{};
        std::array<float, kCellPixels * kCellPixels> cell_depths{};
        const double min_focal = std::min(view.fx, view.fy);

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
                const size_t cell = size_t(row) * size_t(out.cols) + size_t(col);
                if (found.size() >= kMinNeighbors) {
                    std::vector<std::pair<double, const Sample*>> behind_set = found;
                    if (behind_set.size() > kMaxNeighbors) {
                        std::ranges::nth_element(behind_set, behind_set.begin() + kMaxNeighbors, {},
                                                 &std::pair<double, const Sample*>::first);
                        behind_set.resize(kMaxNeighbors);
                    }

                    size_t behind = 0;
                    size_t behind_tight = 0;
                    size_t supported = 0;
                    double closest = std::numeric_limits<double>::infinity();
                    double closest_tight = std::numeric_limits<double>::infinity();
                    std::array<double, kMaxNeighbors> tight_directions{};
                    for (const auto& [distance, sample] : behind_set) {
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
                        if (sample->log_error >= -kFrontMinLogError && sample->log_error <= kTightLogError)
                            ++supported;
                    }
                    if (double(behind) >= kMajority * double(behind_set.size()) && isSurrounded(directions, behind)) {
                        out.verdict[cell] = SparseDepthVote::BehindSurface;
                        out.nearest_contradiction[cell] = float(closest);
                        out.median_log_bias[cell] = medianOf(bias_buf, behind);
                        ++out.contradicted_cells;
                        continue;
                    }
                    if (behind_set.size() >= kMinTightNeighbors &&
                        double(behind_tight) >= kTightMajority * double(behind_set.size()) &&
                        isSurrounded(tight_directions, behind_tight)) {
                        out.verdict[cell] = SparseDepthVote::BehindSurface;
                        out.nearest_contradiction[cell] = float(closest_tight);
                        out.median_log_bias[cell] = medianOf(tight_bias_buf, behind_tight);
                        ++out.contradicted_cells;
                        continue;
                    }
                    if (double(supported) >= kMajority * double(behind_set.size())) {
                        out.verdict[cell] = SparseDepthVote::SupportedSurface;
                        continue;
                    }
                }

                // Candidate InFrontOfSurface evaluation: fit a robust local plane from an adaptive
                // neighborhood of up to 32 landmarks when dense depth lies significantly closer.
                if (!view.rgb)
                    continue;
                size_t cell_depth_count = 0;
                const int y0 = row * kCellPixels;
                const int y1 = std::min(view.height, y0 + kCellPixels);
                const int x0 = col * kCellPixels;
                const int x1 = std::min(view.width, x0 + kCellPixels);
                for (int py = y0; py < y1; ++py) {
                    const float* row_z = z + size_t(py) * size_t(view.width);
                    for (int px = x0; px < x1; ++px) {
                        if (positive(row_z[px]))
                            cell_depths[cell_depth_count++] = row_z[px];
                    }
                }
                if (cell_depth_count == 0)
                    continue;
                const double d_pred = double(medianOf(cell_depths, cell_depth_count));
                if (!positive(d_pred))
                    continue;

                plane_found = found;
                if (plane_found.size() < kMinPlaneNeighbors) {
                    plane_found.clear();
                    for (int j = std::max(0, by - 2); j <= std::min(bin_rows - 1, by + 2); ++j) {
                        for (int i = std::max(0, bx - 2); i <= std::min(bin_cols - 1, bx + 2); ++i) {
                            for (const auto& sample : bins[size_t(j) * size_t(bin_cols) + size_t(i)]) {
                                const double distance = std::hypot((sample.x - x) / (2.0 * radius_x),
                                                                   (sample.y - y) / (2.0 * radius_y));
                                if (distance <= 1.0)
                                    plane_found.emplace_back(distance, &sample);
                            }
                        }
                    }
                }
                if (plane_found.size() < kMinFrontNeighbors)
                    continue;
                if (plane_found.size() > kMaxPlaneNeighbors) {
                    std::ranges::nth_element(plane_found, plane_found.begin() + kMaxPlaneNeighbors, {},
                                             &std::pair<double, const Sample*>::first);
                    plane_found.resize(kMaxPlaneNeighbors);
                }
                std::ranges::sort(plane_found, {}, &std::pair<double, const Sample*>::first);

                size_t front_count = 0;
                for (const auto& [distance, sample] : plane_found) {
                    if (sample->log_error < -kFrontMinLogError)
                        front_directions[front_count++] = std::atan2(sample->y - y, sample->x - x);
                }
                if (double(front_count) < kFrontMajority * double(plane_found.size()) ||
                    !isSurrounded(front_directions, front_count))
                    continue;

                const LocalPlaneFit plane = fitRobustLocalPlane(plane_found, view.center);
                if (!plane.valid)
                    continue;

                const glm::dvec3 ray_world =
                    view.rotation * glm::dvec3((x - view.cx) / view.fx, (y - view.cy) / view.fy, 1.0);
                const glm::dvec3 ray_unit = glm::normalize(ray_world);
                const double cos_inc = -glm::dot(plane.normal, ray_unit);
                if (!(cos_inc >= kMinIncidenceCos))
                    continue;
                const double denom = glm::dot(plane.normal, ray_world);
                if (!(denom < -1e-6))
                    continue;
                const double z_plane = glm::dot(plane.normal, plane.point - view.center) / denom;
                if (!positive(z_plane))
                    continue;

                const double sigma_plane_z = plane.sigma_plane / cos_inc;
                const double sigma_tri = 0.006 * z_plane;
                const double sigma_calib = z_plane * (1.5 / min_focal);
                const double sigma_total = std::hypot(sigma_plane_z, std::hypot(sigma_tri, sigma_calib));
                const double min_front_gap = std::max(3.0 * sigma_total, kFrontMinLogError * z_plane);
                if (!(z_plane - d_pred > min_front_gap) || !(std::log(d_pred / z_plane) < -kFrontMinLogError))
                    continue;

                out.front_candidates.push_back(FrontCandidate{
                    .cell = cell,
                    .cx_px = x,
                    .cy_px = y,
                    .plane_point = view.center + z_plane * ray_world,
                    .plane_normal = plane.normal,
                    .plane_depth = z_plane,
                    .dense_depth = d_pred,
                    .sigma_total = sigma_total,
                });
            }
        }
        return out;
    }

    SparseDepthCheck::Evidence SparseDepthCheck::examine(const SparseCheckView& view,
                                                         const std::span<const glm::dvec3> landmarks) const {
        Evidence out;
        if (view.authoritative_lidar || view.width <= 0 || view.height <= 0 || !(view.fx > 0 && view.fy > 0) || !view.depth)
            return out;
        const auto depth = view.depth();
        out.final_grid = examineDepth(view, depth, landmarks);
        out.cols = out.final_grid.cols;
        out.rows = out.final_grid.rows;
        out.contradicted_cells = out.final_grid.contradicted_cells;
        // When MVS refined high-texture landmark pixels while leaving smooth gaps at raw
        // learned depth (confidence <= 0), evaluate the pre-MVS learned depth against the
        // same landmarks so unrefined crater/mound pixels between landmarks are still detected.
        if (view.learned_depth && usable(view.confidence, view.width, view.height)) {
            const auto learned = view.learned_depth();
            out.learned_grid = examineDepth(view, learned, landmarks);
            out.learned_contradicted_cells = out.learned_grid.contradicted_cells;
        }
        return out;
    }

    void SparseDepthCheck::verifyFrontCandidates(const std::stop_token stop) {
        size_t rgb_views = 0;
        bool any_candidates = false;
        for (size_t v = 0; v < views_.size(); ++v) {
            if (views_[v].rgb && views_[v].width > 0 && views_[v].height > 0 &&
                views_[v].fx > 0 && views_[v].fy > 0) {
                ++rgb_views;
            }
            if (!evidence_[v].final_grid.front_candidates.empty() ||
                !evidence_[v].learned_grid.front_candidates.empty()) {
                any_candidates = true;
            }
        }
        if (rgb_views < 2 || !any_candidates || stop.stop_requested()) {
            for (auto& ev : evidence_) {
                ev.final_grid.front_candidates.clear();
                ev.learned_grid.front_candidates.clear();
            }
            return;
        }

        // Lazily cache decoded grayscale images across participating views for the duration of this pass.
        std::vector<std::shared_ptr<const GrayViewData>> gray_cache(views_.size());
        std::vector<std::once_flag> gray_once(views_.size());
        const auto get_gray = [&](const size_t idx) -> std::shared_ptr<const GrayViewData> {
            std::call_once(gray_once[idx], [&] { gray_cache[idx] = extractGrayView(views_[idx]); });
            return gray_cache[idx];
        };

        std::vector<glm::dmat3> w2c_mats(views_.size(), glm::dmat3(1.0));
        for (size_t v = 0; v < views_.size(); ++v)
            w2c_mats[v] = glm::transpose(views_[v].rotation);

        auto verify_grid = [&](const size_t v, GridEvidence& grid) {
            if (views_[v].authoritative_lidar || grid.front_candidates.empty() || stop.stop_requested()) {
                grid.front_candidates.clear();
                grid.front_candidates.shrink_to_fit();
                return;
            }
            const auto& ref_view = views_[v];
            const auto ref_gray = get_gray(v);
            if (!ref_gray || !ref_gray->valid) {
                grid.front_candidates.clear();
                return;
            }

            struct SourceScore {
                size_t view_idx = 0;
                double score = 0.0;
                glm::dvec3 view_dir{0.0};
            };
            std::vector<SourceScore> sources;
            std::vector<glm::dvec3> confirming_dirs;

            for (const auto& cand : grid.front_candidates) {
                if (stop.stop_requested())
                    break;
                const glm::dvec3 ray_world =
                    ref_view.rotation * glm::dvec3((cand.cx_px - ref_view.cx) / ref_view.fx,
                                                   (cand.cy_px - ref_view.cy) / ref_view.fy, 1.0);
                const glm::dvec3 x_plane = cand.plane_point;
                const glm::dvec3 x_dense = ref_view.center + cand.dense_depth * ray_world;
                const glm::dvec3 u_ref = glm::normalize(ref_view.center - x_plane);
                const double min_baseline = kMinBaselineDepthRatio * cand.plane_depth;

                sources.clear();
                for (size_t s = 0; s < views_.size(); ++s) {
                    if (s == v || !views_[s].rgb)
                        continue;
                    const auto& src = views_[s];
                    if (src.width <= 0 || src.height <= 0 || !(src.fx > 0 && src.fy > 0))
                        continue;
                    const double baseline = glm::length(src.center - ref_view.center);
                    if (!(baseline >= min_baseline))
                        continue;
                    const glm::dvec3 to_src = src.center - x_plane;
                    const double dist_src = glm::length(to_src);
                    if (!(dist_src > 1e-4))
                        continue;
                    const glm::dvec3 u_src = to_src / dist_src;
                    if (glm::dot(cand.plane_normal, u_src) < kMinIncidenceCos)
                        continue;
                    const double parallax = std::acos(std::clamp(glm::dot(u_ref, u_src), -1.0, 1.0));
                    if (parallax < kMinParallaxRad || parallax > kMaxParallaxRad)
                        continue;
                    const glm::dvec3 ps = w2c_mats[s] * (x_plane - src.center);
                    if (!positive(ps.z))
                        continue;
                    const double sx = src.fx * ps.x / ps.z + src.cx;
                    const double sy = src.fy * ps.y / ps.z + src.cy;
                    const double margin = double(kPatchHalfRadius * kPatchStridePx + 2);
                    if (!(sx >= margin && sy >= margin && sx <= src.width - 1 - margin && sy <= src.height - 1 - margin))
                        continue;

                    // Prefer moderate parallax (~15 deg) and cross-pass/time diversity when available.
                    constexpr double kIdealParallaxRad = 15.0 * std::numbers::pi / 180.0;
                    double score = -std::abs(parallax - kIdealParallaxRad);
                    if (std::isfinite(ref_view.timestamp) && std::isfinite(src.timestamp) &&
                        std::abs(src.timestamp - ref_view.timestamp) > 1.0) {
                        score += 0.15;
                    }
                    if (src.observer_group != ref_view.observer_group)
                        score += 0.05;
                    sources.push_back({s, score, u_src});
                }
                if (sources.size() < 2)
                    continue;

                std::ranges::sort(sources, [](const SourceScore& a, const SourceScore& b) {
                    return a.score > b.score;
                });

                // Select up to kMaxPhotoSources prioritizing angular diversity across independent baselines.
                std::vector<SourceScore> selected;
                selected.reserve(kMaxPhotoSources);
                const double cos_sep = std::cos(kMinIndependentBaselineAngleRad);
                for (const auto& sc : sources) {
                    bool distinct = true;
                    for (const auto& chosen : selected) {
                        if (glm::dot(sc.view_dir, chosen.view_dir) > cos_sep) {
                            distinct = false;
                            break;
                        }
                    }
                    if (distinct) {
                        selected.push_back(sc);
                        if (selected.size() >= kMaxPhotoSources)
                            break;
                    }
                }
                if (selected.size() < 2)
                    continue;

                confirming_dirs.clear();
                size_t dense_favored = 0;
                for (const auto& sc : selected) {
                    const auto src_gray = get_gray(sc.view_idx);
                    if (!src_gray || !src_gray->valid)
                        continue;
                    double zncc_plane = 0.0;
                    double zncc_dense = 0.0;
                    // Compare hypotheses ONLY when BOTH patches are valid over matched samples.
                    // Missing, masked, occluded, or out-of-bounds dense patches abstain cleanly.
                    if (!comparePlanarPatchPairZncc(
                            ref_view, *ref_gray, views_[sc.view_idx], *src_gray, w2c_mats[sc.view_idx],
                            cand.cx_px, cand.cy_px, x_plane, x_dense, cand.plane_normal,
                            zncc_plane, zncc_dense)) {
                        continue;
                    }

                    const bool strong_dense_support =
                        (zncc_dense >= kMinDenseFavoredZncc && (zncc_dense - zncc_plane) >= kMinDenseFavoredMargin) ||
                        (zncc_dense >= 0.70 && zncc_dense >= zncc_plane - 0.05);
                    if (strong_dense_support) {
                        ++dense_favored;
                    } else if (zncc_plane >= kMinPlaneZncc &&
                               (zncc_plane - zncc_dense) >= kMinZnccAdvantage &&
                               (1.0 - zncc_plane) <= kMaxResidualRatioForReject * (1.0 - zncc_dense)) {
                        confirming_dirs.push_back(sc.view_dir);
                    }
                }

                // Strong measured foreground support in ANY source view acts as a strict veto.
                const size_t independent_confirming = countIndependentViewingDirections(confirming_dirs);
                if (dense_favored == 0 && independent_confirming >= 2) {
                    grid.verdict[cand.cell] = SparseDepthVote::InFrontOfSurface;
                    const double cutoff = cand.plane_depth - std::max(2.0 * cand.sigma_total, 0.02 * cand.plane_depth);
                    const double band_min =
                        std::max(0.0, std::min(cand.dense_depth * std::exp(-kFrontBandHalfLog),
                                               cand.dense_depth - 2.5 * cand.sigma_total));
                    grid.front_cutoff[cand.cell] = float(std::max(0.0, cutoff));
                    grid.front_band_min[cand.cell] = float(band_min);
                    grid.median_log_bias[cand.cell] = float(std::log(cand.dense_depth / cand.plane_depth));
                    ++grid.contradicted_cells;
                }
            }
            grid.front_candidates.clear();
            grid.front_candidates.shrink_to_fit();
        };

        tbb::parallel_for(size_t{0}, views_.size(), [&](const size_t v) {
            if (stop.stop_requested())
                return;
            auto& ev = evidence_[v];
            verify_grid(v, ev.final_grid);
            verify_grid(v, ev.learned_grid);
            ev.contradicted_cells = ev.final_grid.contradicted_cells;
            ev.learned_contradicted_cells = ev.learned_grid.contradicted_cells;
        });
        for (auto& view : views_) {
            view.rgb = {};
            view.valid_mask = {};
        }
    }

    SparseDepthVote SparseDepthCheck::verdictAt(const GridEvidence& grid, const int x, const int y,
                                                const float depth) {
        if (grid.verdict.empty())
            return SparseDepthVote::Unknown;
        const size_t cell = size_t(y / kCellPixels) * size_t(grid.cols) + size_t(x / kCellPixels);
        const auto v = grid.verdict[cell];
        // An object in front of every behind-contradicting landmark does not belong to the wrong surface.
        if (v == SparseDepthVote::BehindSurface && depth < grid.nearest_contradiction[cell])
            return SparseDepthVote::Unknown;
        // For a verified InFrontOfSurface cell, reject ONLY depths lying inside the contradicted
        // dense depth band [front_band_min, front_cutoff) so closer foreground objects crossing the
        // same 8x8 cell are strictly preserved.
        if (v == SparseDepthVote::InFrontOfSurface) {
            if (!positive(depth) || depth >= grid.front_cutoff[cell] || depth < grid.front_band_min[cell])
                return SparseDepthVote::Unknown;
            return SparseDepthVote::InFrontOfSurface;
        }
        return v;
    }

    SparseDepthVote SparseDepthCheck::learnedVerdictAt(const GridEvidence& grid, const int x, const int y,
                                                       const float depth, const float learned_depth,
                                                       const float confidence) {
        if (grid.verdict.empty() || !positive(depth))
            return SparseDepthVote::Unknown;
        const size_t cell = size_t(y / kCellPixels) * size_t(grid.cols) + size_t(x / kCellPixels);
        const auto v = grid.verdict[cell];
        if (v == SparseDepthVote::InFrontOfSurface) {
            if (depth >= grid.front_cutoff[cell] || depth < grid.front_band_min[cell])
                return SparseDepthVote::Unknown;
            if (confidence <= 0.f)
                return SparseDepthVote::InFrontOfSurface;
            // Retain MVS confidence protection: strong measured foreground confidence vetoes
            // learned-depth rejection; weak MVS pixels are rejected only if trapped at the
            // contradicted learned seed depth.
            if (confidence >= kStrongForegroundConfidenceVeto)
                return SparseDepthVote::Unknown;
            if (positive(learned_depth)) {
                const double rel_to_seed = std::log(double(depth) / double(learned_depth));
                const double implied_front = rel_to_seed + double(grid.median_log_bias[cell]);
                if (std::abs(rel_to_seed) <= kFrontBandHalfLog && implied_front < -kFrontMinLogError)
                    return SparseDepthVote::InFrontOfSurface;
            }
            return SparseDepthVote::Unknown;
        }
        if (v != SparseDepthVote::BehindSurface)
            return v;
        if (depth < grid.nearest_contradiction[cell])
            return SparseDepthVote::Unknown;
        if (confidence <= 0.f)
            return SparseDepthVote::BehindSurface;
        // For MVS-refined pixels (confidence > 0) seeded by a contradicted learned prior,
        // keep pixels that moved forward to the landmark surface and reject only those that
        // remained trapped behind the landmarks near the contradicted seed depth.
        if (positive(learned_depth)) {
            const double implied_behind = std::log(double(depth) / double(learned_depth)) +
                                          double(grid.median_log_bias[cell]);
            if (implied_behind > kTightLogError)
                return SparseDepthVote::BehindSurface;
        }
        return SparseDepthVote::Unknown;
    }

    core::Tensor SparseDepthCheck::maskDepth(const size_t view, const core::Tensor& depth) const {
        const auto& camera = views_.at(view);
        const auto& evidence = evidence_.at(view);
        if (camera.authoritative_lidar ||
            (evidence.contradicted_cells == 0 && evidence.learned_contradicted_cells == 0) ||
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
                const bool final_bad = isContradictedVote(verdictAt(evidence.final_grid, x, y, source[i]));
                const bool learned_bad =
                    conf &&
                    isContradictedVote(learnedVerdictAt(evidence.learned_grid, x, y, source[i],
                                                        learned_ptr ? learned_ptr[i] : 0.f, conf[i]));
                target[i] = (final_bad || learned_bad) ? 0.f : source[i];
            }
        }
        return out;
    }

    std::vector<uint8_t> SparseDepthCheck::contradictedPoints(const std::span<const float> xyz,
                                                              const std::stop_token stop) const {
        const size_t count = xyz.size() / 3;
        std::vector<uint8_t> flags(count, 0);
        if (!count || stop.stop_requested() || !contradictedViews())
            return flags;

        // Compacted surface rows need not be spatially ordered. Partition once,
        // retaining the original row number for the final mask.
        struct Point {
            glm::vec3 world;
            size_t row;
        };
        struct Block {
            glm::dvec3 lo, hi;
            size_t begin, end;
        };
        std::vector<Point> points;
        points.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const glm::vec3 p(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
                points.push_back({p, i});
        }
        if (points.empty())
            return flags;
        std::vector<Block> blocks;
        const auto partition = [&](auto&& self, size_t begin, size_t end) -> void {
            auto lo = points[begin].world, hi = lo;
            for (size_t i = begin + 1; i < end; ++i) {
                lo = glm::min(lo, points[i].world);
                hi = glm::max(hi, points[i].world);
            }
            if (end - begin <= 128) {
                blocks.push_back({glm::dvec3(lo), glm::dvec3(hi), begin, end});
                return;
            }
            const auto extent = hi - lo;
            int axis = extent.y > extent.x ? 1 : 0;
            if (extent.z > extent[axis])
                axis = 2;
            const size_t mid = begin + (end - begin) / 2;
            std::nth_element(points.begin() + begin, points.begin() + mid, points.begin() + end,
                             [axis](const Point& a, const Point& b) { return a.world[axis] < b.world[axis]; });
            self(self, begin, mid);
            self(self, mid, end);
        };
        partition(partition, 0, points.size());

        // Accumulate independent point-level contradictions, support votes, and authoritative LiDAR vetoes.
        // Rejecting a 3D point requires >= 2 independent contradicting views, zero LiDAR veto,
        // and strictly more contradictions than 2 * support votes.
        // Collect per-view contradicting hits without shared atomic CAS races, then aggregate in
        // deterministic ascending view order checking pairwise independent baseline/angle across up to
        // kMaxStoredContraViews contradicting views per point.
        std::vector<std::atomic<int32_t>> support_votes(points.size());
        std::vector<std::atomic<uint8_t>> lidar_veto(points.size());
        struct ContraHit {
            uint32_t pt_idx = 0;
            float pc_z = 0.f;
            uint8_t is_in_front = 0;
        };
        std::vector<std::vector<ContraHit>> view_contra_hits(views_.size());
        const double lo_ratio = std::exp(-kSameSurfaceLog), hi_ratio = std::exp(kSameSurfaceLog);
        const double cos_indep_sep = std::cos(kMinIndependentBaselineAngleRad);
        const auto same_surface = [&](const double placed, const double z) {
            const double lo = z * lo_ratio, hi = z * hi_ratio;
            // Preserve the log test at rounding ties on either threshold.
            const double guard = z * (8 * std::numeric_limits<double>::epsilon());
            if (placed < lo - guard || placed > hi + guard)
                return false;
            if (placed > lo + guard && placed < hi - guard)
                return true;
            return std::abs(std::log(placed / z)) <= kSameSurfaceLog;
        };

        const auto pixel_verdict = [](const Evidence& evidence, const float* conf, const float* learned_ptr,
                                      const int width, const int x, const int y, const float placed) {
            if (conf && !evidence.learned_grid.verdict.empty()) {
                const size_t idx = size_t(y) * size_t(width) + size_t(x);
                const SparseDepthVote lv = learnedVerdictAt(evidence.learned_grid, x, y, placed,
                                                            learned_ptr ? learned_ptr[idx] : 0.f, conf[idx]);
                if (isContradictedVote(lv))
                    return lv;
            }
            return verdictAt(evidence.final_grid, x, y, placed);
        };

        tbb::parallel_for(size_t{0}, views_.size(), [&](const size_t v) {
            const auto& view = views_[v];
            const auto& evidence = evidence_[v];
            const auto& cells = evidence.final_grid.verdict;
            if (stop.stop_requested())
                return;
            if (!view.authoritative_lidar &&
                (cells.empty() ||
                 (!contradicted(v) && std::ranges::find(cells, SparseDepthVote::SupportedSurface) == cells.end()))) {
                return;
            }
            const auto depth = view.depth ? view.depth() : core::Tensor{};
            if (!usable(depth, view.width, view.height))
                return;
            const float* z = depth.ptr<float>();
            const float* conf =
                (!view.authoritative_lidar && evidence.learned_contradicted_cells &&
                 usable(view.confidence, view.width, view.height))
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
            float max_depth = 0;
            for (size_t i = 0, pixels = depth.numel(); i < pixels; ++i)
                max_depth = std::max(max_depth, z[i]);
            const double far_z = double(max_depth) * hi_ratio * (1 + 8 * std::numeric_limits<double>::epsilon());
            auto& local_hits = view_contra_hits[v];
            for (const auto& block : blocks) {
                const auto lo = block.lo - view.center, hi = block.hi - view.center;
                // Bound each camera coordinate by its extremal box corners. A
                // block straddling the camera plane needs individual projection.
                const auto bounds = [&](int axis) {
                    const auto r = view.rotation[axis];
                    const auto negative = glm::lessThan(r, glm::dvec3(0));
                    // Allow for different contraction of the final matrix product.
                    const double pad = 8 * std::numeric_limits<double>::epsilon() *
                                       glm::dot(glm::abs(r), glm::max(glm::abs(lo), glm::abs(hi)));
                    return std::pair{glm::dot(r, glm::mix(lo, hi, negative)) - pad,
                                     glm::dot(r, glm::mix(hi, lo, negative)) + pad};
                };
                const auto [min_z, max_z] = bounds(2);
                if (max_z <= 0 || min_z > far_z)
                    continue;
                const auto outside = [&](int axis, double f, double c, int size) {
                    const auto [a, b] = bounds(axis);
                    return f * a / (a > 0 ? max_z : min_z) + c > size - 1 ||
                           f * b / (b > 0 ? min_z : max_z) + c < 0;
                };
                if (min_z > 0 && (outside(0, view.fx, view.cx, view.width) ||
                                  outside(1, view.fy, view.cy, view.height)))
                    continue;
                for (size_t i = block.begin; i < block.end; ++i) {
                    const glm::dvec3 pw(points[i].world);
                    const auto pc = world_to_camera * (pw - view.center);
                    if (!positive(pc.z) || pc.z > far_z)
                        continue;
                    const double px = view.fx * pc.x / pc.z + view.cx, py = view.fy * pc.y / pc.z + view.cy;
                    if (!(px >= 0 && py >= 0 && px <= view.width - 1 && py <= view.height - 1))
                        continue;
                    const int x = int(std::lround(px)), y = int(std::lround(py));
                    const float placed = z[size_t(y) * size_t(view.width) + size_t(x)];
                    if (!positive(placed) || !same_surface(placed, pc.z))
                        continue;
                    if (view.authoritative_lidar) {
                        lidar_veto[i].store(1, std::memory_order_relaxed);
                        continue;
                    }
                    const auto verdict = pixel_verdict(evidence, conf, learned_ptr, view.width, x, y, float(pc.z));
                    if (verdict == SparseDepthVote::SupportedSurface) {
                        if (std::abs(std::log(double(placed) / pc.z)) <= kSupportSameSurfaceLog)
                            support_votes[i].fetch_add(1, std::memory_order_relaxed);
                    } else if (isContradictedVote(verdict)) {
                        local_hits.push_back(ContraHit{
                            static_cast<uint32_t>(i),
                            static_cast<float>(pc.z),
                            static_cast<uint8_t>(verdict == SparseDepthVote::InFrontOfSurface ? 1u : 0u),
                        });
                    }
                }
            }
        });
        if (stop.stop_requested())
            return flags;

        struct StoredContra {
            uint32_t view_idx = 0;
            float pc_z = 0.f;
            uint8_t is_in_front = 0;
        };
        std::vector<int32_t> contra_votes(points.size(), 0);
        std::vector<uint8_t> has_independent_contra(points.size(), 0);
        std::vector<int32_t> history_slot(points.size(), -1);
        std::vector<std::vector<StoredContra>> histories;

        for (size_t v = 0; v < views_.size(); ++v) {
            const glm::dvec3& c_curr = views_[v].center;
            for (const auto& hit : view_contra_hits[v]) {
                const size_t i = size_t(hit.pt_idx);
                if (lidar_veto[i].load(std::memory_order_relaxed) != 0)
                    continue;
                ++contra_votes[i];
                if (has_independent_contra[i] != 0)
                    continue;
                int32_t slot = history_slot[i];
                if (slot < 0) {
                    slot = static_cast<int32_t>(histories.size());
                    history_slot[i] = slot;
                    histories.emplace_back();
                }
                auto& hist = histories[size_t(slot)];
                const glm::dvec3 pw(points[i].world);
                const glm::dvec3 d_curr = c_curr - pw;
                const double len_curr = glm::length(d_curr);
                const glm::dvec3 u_curr = (len_curr > 1e-12) ? (d_curr / len_curr) : glm::dvec3(0.0);
                for (const auto& prev : hist) {
                    if (prev.view_idx == uint32_t(v))
                        continue;
                    const glm::dvec3& c_prev = views_[prev.view_idx].center;
                    const double baseline = glm::length(c_curr - c_prev);
                    if (hit.is_in_front != 0 || prev.is_in_front != 0) {
                        const glm::dvec3 d_prev = c_prev - pw;
                        const double len_prev = glm::length(d_prev);
                        if (len_curr > 1e-12 && len_prev > 1e-12) {
                            const glm::dvec3 u_prev = d_prev / len_prev;
                            const double req_depth = std::max(double(hit.pc_z), double(prev.pc_z));
                            if (baseline >= kMinBaselineDepthRatio * req_depth &&
                                glm::dot(u_prev, u_curr) <= cos_indep_sep) {
                                has_independent_contra[i] = 1;
                                std::vector<StoredContra>().swap(hist);
                                break;
                            }
                        }
                    } else if (baseline > 1e-3) {
                        has_independent_contra[i] = 1;
                        std::vector<StoredContra>().swap(hist);
                        break;
                    }
                }
                if (has_independent_contra[i] == 0) {
                    hist.push_back(StoredContra{
                        static_cast<uint32_t>(v),
                        hit.pc_z,
                        hit.is_in_front,
                    });
                }
            }
        }

        for (size_t i = 0; i < points.size(); ++i) {
            if (lidar_veto[i].load(std::memory_order_relaxed) != 0)
                continue;
            const int32_t c = contra_votes[i];
            const int32_t s = support_votes[i].load(std::memory_order_relaxed);
            flags[points[i].row] = (c >= 2 && has_independent_contra[i] != 0 && c > 2 * s) ? 1 : 0;
        }
        return flags;
    }
} // namespace lfs::slam
