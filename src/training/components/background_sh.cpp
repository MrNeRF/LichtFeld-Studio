/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"

#include "core/assert.hpp"
#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "kernels/background_sh.hpp"
#include "kernels/background_sh_math.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <glm/glm.hpp>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::training {
    namespace {

        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        namespace sky = lfs::training::background_sh;

        constexpr std::uint32_t kFormatVersion = 1;
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kShC0 = 0.28209479177387814;
        constexpr std::array<float, 3> kDefaultUpAxis{0.0f, -1.0f, 0.0f};

        constexpr int kParallaxAzBins = 64;
        constexpr int kParallaxElBins = 32;
        constexpr int kParallaxBins = kParallaxAzBins * kParallaxElBins;
        constexpr int kParallaxMaxWidth = 128;
        constexpr size_t kParallaxMaxTrainImgs = 400;

        [[nodiscard]] constexpr int coefficient_count(const int degree) { return (degree + 1) * (degree + 1); }

        struct UpFrame {
            glm::dvec3 e1{1.0, 0.0, 0.0};
            glm::dvec3 e2{0.0, 0.0, 1.0};
            glm::dvec3 u{0.0, -1.0, 0.0};
        };

        [[nodiscard]] UpFrame build_up_frame(const glm::dvec3& raw_up) {
            const double norm = glm::length(raw_up);
            const glm::dvec3 u = (norm > 1e-8 && std::isfinite(norm)) ? (raw_up / norm) : glm::dvec3(0.0, -1.0, 0.0);
            const glm::dvec3 ref = std::abs(u.x) < 0.9 ? glm::dvec3(1.0, 0.0, 0.0) : glm::dvec3(0.0, 0.0, 1.0);
            const glm::dvec3 e1 = glm::normalize(glm::cross(ref, u));
            return {.e1 = e1, .e2 = glm::cross(u, e1), .u = u};
        }

        [[nodiscard]] std::array<float, 3> normalized_up_axis(const std::array<float, 3>& raw) {
            const auto u = build_up_frame({raw[0], raw[1], raw[2]}).u;
            return {static_cast<float>(u.x), static_cast<float>(u.y), static_cast<float>(u.z)};
        }

        // 64 area-uniform Fibonacci directions over 4pi in the (e1, e2, up) frame.
        [[nodiscard]] Tensor build_sphere_floor_basis(const int degree, const std::array<float, 3>& up_axis) {
            constexpr int M = kernels::kBackgroundShFloorSamples;
            const int k_count = coefficient_count(degree);
            const auto frame = build_up_frame({up_axis[0], up_axis[1], up_axis[2]});
            const double golden = kPi * (3.0 - std::sqrt(5.0));

            std::vector<float> y_sphere(static_cast<size_t>(M * k_count), 0.0f);
            double basis[sky::kMaxCoeffs]{};
            for (int m = 0; m < M; ++m) {
                const double z = -1.0 + (2.0 * m + 1.0) / static_cast<double>(M);
                const double r = std::sqrt(std::max(1.0 - z * z, 0.0));
                const double phi = static_cast<double>(m) * golden;
                const glm::dvec3 d = glm::normalize(r * std::cos(phi) * frame.e1 + r * std::sin(phi) * frame.e2 + z * frame.u);
                sky::eval_basis<3, double>(d.x, d.y, d.z, basis);
                for (int k = 0; k < k_count; ++k)
                    y_sphere[static_cast<size_t>(m * k_count + k)] = static_cast<float>(basis[k]);
            }
            return Tensor::from_vector(y_sphere, {static_cast<size_t>(M), static_cast<size_t>(k_count)}, Device::CUDA);
        }

        [[nodiscard]] double median_value(std::vector<double>& values) {
            const size_t n = values.size();
            const size_t mid = n / 2;
            std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
            const double hi = values[mid];
            if ((n & 1u) != 0u)
                return hi;
            const double lo = *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
            return 0.5 * (lo + hi);
        }

        [[nodiscard]] bool solve_spd_cholesky(const int k, const std::vector<double>& a_in,
                                              const std::vector<double>& rhs, std::vector<double>& out_x) {
            std::vector<double> L(static_cast<size_t>(k * k), 0.0);
            double max_diag = 0.0;
            for (int i = 0; i < k; ++i)
                max_diag = std::max(max_diag, std::abs(a_in[static_cast<size_t>(i * k + i)]));
            const double jitter_base = std::max(max_diag * 1e-12, 1e-15);

            bool factored = false;
            for (int attempt = 0; attempt < 4 && !factored; ++attempt) {
                std::fill(L.begin(), L.end(), 0.0);
                const double jitter = attempt == 0 ? 0.0 : jitter_base * std::pow(100.0, static_cast<double>(attempt));
                factored = true;
                for (int i = 0; i < k && factored; ++i) {
                    for (int j = 0; j <= i; ++j) {
                        double sum = a_in[static_cast<size_t>(i * k + j)] + (i == j ? jitter : 0.0);
                        for (int p = 0; p < j; ++p)
                            sum -= L[static_cast<size_t>(i * k + p)] * L[static_cast<size_t>(j * k + p)];
                        if (i == j) {
                            if (!(sum > 0.0) || !std::isfinite(sum)) {
                                factored = false;
                                break;
                            }
                            L[static_cast<size_t>(i * k + j)] = std::sqrt(sum);
                        } else {
                            L[static_cast<size_t>(i * k + j)] = sum / L[static_cast<size_t>(j * k + j)];
                        }
                    }
                }
            }
            if (!factored)
                return false;

            out_x.assign(static_cast<size_t>(k * 3), 0.0);
            std::vector<double> y(static_cast<size_t>(k), 0.0);
            for (int c = 0; c < 3; ++c) {
                for (int i = 0; i < k; ++i) {
                    double sum = rhs[static_cast<size_t>(i * 3 + c)];
                    for (int p = 0; p < i; ++p)
                        sum -= L[static_cast<size_t>(i * k + p)] * y[static_cast<size_t>(p)];
                    y[static_cast<size_t>(i)] = sum / L[static_cast<size_t>(i * k + i)];
                }
                for (int i = k - 1; i >= 0; --i) {
                    double sum = y[static_cast<size_t>(i)];
                    for (int p = i + 1; p < k; ++p)
                        sum -= L[static_cast<size_t>(p * k + i)] * out_x[static_cast<size_t>(p * 3 + c)];
                    out_x[static_cast<size_t>(i * 3 + c)] = sum / L[static_cast<size_t>(i * k + i)];
                }
            }
            return true;
        }

        struct SmoothBinRecord {
            int bin = 0;
            glm::vec3 mu{0.0f};
        };

        struct CameraBinSummary {
            glm::dvec3 cam_center{0.0};
            std::vector<int> obs_bins;
            std::vector<SmoothBinRecord> smooth_bins;
            std::vector<float> val_samples;
            bool valid = false;
        };

        [[nodiscard]] CameraBinSummary bin_single_view(
            const std::array<double, 9>& r_w2c,
            const glm::dvec3& cam_center,
            const double fx, const double fy, const double cx, const double cy,
            const int model, const int width, const int height,
            const float* rgb_hwc, const UpFrame& frame) {
            CameraBinSummary summary;
            summary.cam_center = cam_center;
            const bool needs_focal = model != sky::kModelOrtho && model != sky::kModelEquirectangular;
            if (width <= 0 || height <= 0 || !rgb_hwc || (needs_focal && (!(fx > 0.0) || !(fy > 0.0))))
                return summary;

            const bool is_fisheye = (model == sky::kModelFisheye || model == sky::kModelThinPrismFisheye);
            const double fisheye_max_theta = 0.49 * kPi;
            constexpr double kSmoothGradThreshSq = 0.022 * 0.022;

            std::array<int, kParallaxBins> cnt{};
            std::array<int, kParallaxBins> cnt_s{};
            std::array<glm::dvec3, kParallaxBins> sum_s{};
            summary.val_samples.reserve(static_cast<size_t>(width * height) / 16 + 1);
            size_t valid_pixel_idx = 0;

            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    if (is_fisheye) {
                        const double u = (x + 0.5 - cx) / fx;
                        const double v = (y + 0.5 - cy) / fy;
                        if (std::hypot(u, v) >= fisheye_max_theta)
                            continue;
                    }

                    double cam_dir[3];
                    sky::camera_ray<double>(model, x, y, width, height, fx, fy, cx, cy, cam_dir);
                    const glm::dvec3 w = glm::normalize(glm::dvec3(
                        r_w2c[0] * cam_dir[0] + r_w2c[3] * cam_dir[1] + r_w2c[6] * cam_dir[2],
                        r_w2c[1] * cam_dir[0] + r_w2c[4] * cam_dir[1] + r_w2c[7] * cam_dir[2],
                        r_w2c[2] * cam_dir[0] + r_w2c[5] * cam_dir[1] + r_w2c[8] * cam_dir[2]));

                    const size_t base = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3;
                    const glm::dvec3 rgb(rgb_hwc[base + 0], rgb_hwc[base + 1], rgb_hwc[base + 2]);
                    if ((valid_pixel_idx++ & 15u) == 0u)
                        summary.val_samples.push_back(static_cast<float>(std::max({rgb.r, rgb.g, rgb.b})));

                    double gmag_sq = 0.0;
                    if (x > 0 && x + 1 < width) {
                        const glm::dvec3 gx = 0.5 * (glm::dvec3(rgb_hwc[base + 3], rgb_hwc[base + 4], rgb_hwc[base + 5]) -
                                                     glm::dvec3(rgb_hwc[base - 3], rgb_hwc[base - 2], rgb_hwc[base - 1]));
                        gmag_sq += glm::dot(gx, gx);
                    }
                    if (y > 0 && y + 1 < height) {
                        const size_t stride = static_cast<size_t>(width) * 3;
                        const glm::dvec3 gy =
                            0.5 * (glm::dvec3(rgb_hwc[base + stride], rgb_hwc[base + stride + 1], rgb_hwc[base + stride + 2]) -
                                   glm::dvec3(rgb_hwc[base - stride], rgb_hwc[base - stride + 1], rgb_hwc[base - stride + 2]));
                        gmag_sq += glm::dot(gy, gy);
                    }
                    gmag_sq /= 3.0;

                    const double el = std::asin(std::clamp(glm::dot(w, frame.u), -1.0, 1.0));
                    const double az = std::atan2(glm::dot(w, frame.e2), glm::dot(w, frame.e1));
                    const int iel = std::clamp(static_cast<int>(std::floor((el + 0.5 * kPi) / kPi * kParallaxElBins)),
                                               0, kParallaxElBins - 1);
                    const int iaz = std::clamp(static_cast<int>(std::floor((az + kPi) / (2.0 * kPi) * kParallaxAzBins)),
                                               0, kParallaxAzBins - 1);
                    const size_t bidx = static_cast<size_t>(iel * kParallaxAzBins + iaz);

                    ++cnt[bidx];
                    if (gmag_sq < kSmoothGradThreshSq) {
                        ++cnt_s[bidx];
                        sum_s[bidx] += rgb;
                    }
                }
            }

            summary.obs_bins.reserve(256);
            summary.smooth_bins.reserve(128);
            for (int b = 0; b < kParallaxBins; ++b) {
                const int c = cnt[static_cast<size_t>(b)];
                if (c <= 0)
                    continue;
                summary.obs_bins.push_back(b);
                const int cs = cnt_s[static_cast<size_t>(b)];
                if (cs >= 2 && static_cast<double>(cs) >= 0.4 * static_cast<double>(c)) {
                    summary.smooth_bins.push_back(SmoothBinRecord{
                        .bin = b,
                        .mu = glm::vec3(sum_s[static_cast<size_t>(b)] / static_cast<double>(cs)),
                    });
                }
            }
            summary.valid = valid_pixel_idx > 0;
            return summary;
        }

        void accumulate_sh_normal_eqs(std::vector<double>& A, std::vector<double>& rhs, const int k_count,
                                      const glm::dvec3& dir, const double weight, const glm::dvec3& target_rgb) {
            double basis[sky::kMaxCoeffs]{};
            sky::eval_basis<3, double>(dir.x, dir.y, dir.z, basis);
            const glm::dvec3 shifted = weight * (target_rgb - glm::dvec3(sky::kColorOffset));
            for (int i = 0; i < k_count; ++i) {
                const double yi = basis[i];
                const double wyi = weight * yi;
                for (int j = 0; j <= i; ++j)
                    A[static_cast<size_t>(i * k_count + j)] += wyi * basis[j];
                rhs[static_cast<size_t>(i * 3 + 0)] += yi * shifted.r;
                rhs[static_cast<size_t>(i * 3 + 1)] += yi * shifted.g;
                rhs[static_cast<size_t>(i * 3 + 2)] += yi * shifted.b;
            }
        }

        struct ParallaxFitSolveResult {
            std::vector<float> coeffs;
            ParallaxFitSummary summary{};
        };

        [[nodiscard]] ParallaxFitSolveResult solve_parallax_bins(
            const std::vector<CameraBinSummary>& summaries,
            const UpFrame& frame,
            const double r_orb,
            const int degree) {
            const int k_count = coefficient_count(degree);
            ParallaxFitSolveResult result;
            result.coeffs.assign(static_cast<size_t>(k_count * 3), 0.0f);

            const auto set_closed_scene = [&]() {
                std::fill(result.coeffs.begin(), result.coeffs.end(), 0.0f);
                const float dark_dc = static_cast<float>((-0.05 - static_cast<double>(sky::kColorOffset)) / kShC0);
                result.coeffs[0] = result.coeffs[1] = result.coeffs[2] = dark_dc;
                result.summary.closed_scene = true;
            };

            std::array<glm::dvec3, kParallaxBins> bin_dirs{};
            std::array<double, kParallaxBins> bin_el_deg{};
            std::array<double, kParallaxBins> bin_omega{};
            double tot_omega = 0.0;
            for (int j = 0; j < kParallaxElBins; ++j) {
                const double el = (j + 0.5) / kParallaxElBins * kPi - 0.5 * kPi;
                const double ce = std::cos(el), se = std::sin(el);
                const double el_deg = el * (180.0 / kPi);
                for (int i = 0; i < kParallaxAzBins; ++i) {
                    const double az = (i + 0.5) / kParallaxAzBins * (2.0 * kPi) - kPi;
                    const size_t b = static_cast<size_t>(j * kParallaxAzBins + i);
                    bin_dirs[b] = ce * std::cos(az) * frame.e1 + ce * std::sin(az) * frame.e2 + se * frame.u;
                    bin_el_deg[b] = el_deg;
                    bin_omega[b] = ce;
                    tot_omega += ce;
                }
            }

            std::array<int, kParallaxBins> cam_cnt{};
            std::array<int, kParallaxBins> ps_cnt{};
            std::array<glm::dvec3, kParallaxBins> ps_mu{};
            std::array<glm::dvec3, kParallaxBins> ps_mu2{};
            std::array<glm::dvec3, kParallaxBins> ps_cp{};
            std::array<double, kParallaxBins> ps_cp2{};

            struct Stage2Obs {
                glm::vec3 rgb{0.0f};
                glm::vec3 cam_center{0.0f};
            };
            std::vector<std::vector<Stage2Obs>> stage2_records(kParallaxBins);
            std::vector<double> val_samples;

            for (const auto& s : summaries) {
                if (!s.valid)
                    continue;
                ++result.summary.views_used;
                val_samples.insert(val_samples.end(), s.val_samples.begin(), s.val_samples.end());
                for (const int b : s.obs_bins)
                    ++cam_cnt[static_cast<size_t>(b)];
                for (const auto& rec : s.smooth_bins) {
                    const size_t b = static_cast<size_t>(rec.bin);
                    const glm::dvec3 m(rec.mu);
                    const glm::dvec3 cp = s.cam_center - glm::dot(bin_dirs[b], s.cam_center) * bin_dirs[b];
                    ++ps_cnt[b];
                    ps_mu[b] += m;
                    ps_mu2[b] += m * m;
                    ps_cp[b] += cp;
                    ps_cp2[b] += glm::dot(cp, cp);
                    if (bin_el_deg[b] > 5.0)
                        stage2_records[b].push_back({rec.mu, glm::vec3(s.cam_center)});
                }
            }

            if (val_samples.empty() || result.summary.views_used == 0) {
                set_closed_scene();
                return result;
            }

            const double v_thresh = std::max(0.45, median_value(val_samples));
            const double r_orb_safe = std::max(r_orb, 1e-8);

            // Stage 1: fast upper-hemisphere parallax sky diagnostic summary (Stage 2 decides open vs closed).
            double s1_omega = 0.0;
            int s1_bins = 0;
            for (size_t b = 0; b < kParallaxBins; ++b) {
                if (ps_cnt[b] < 4 || bin_el_deg[b] <= 5.0)
                    continue;
                const double sks = static_cast<double>(ps_cnt[b]);
                if (sks / static_cast<double>(std::max(cam_cnt[b], 1)) < 0.40)
                    continue;
                const glm::dvec3 mean = ps_mu[b] / sks;
                if (std::max({mean.r, mean.g, mean.b}) <= v_thresh)
                    continue;
                const glm::dvec3 var = glm::max(ps_mu2[b] / sks - mean * mean, glm::dvec3(0.0));
                if (std::sqrt((var.r + var.g + var.b) / 3.0) >= 0.060)
                    continue;
                const glm::dvec3 cpb = ps_cp[b] / sks;
                const double ps_spread = std::sqrt(std::max(ps_cp2[b] / sks - glm::dot(cpb, cpb), 0.0)) / r_orb_safe;
                if (ps_spread < 0.15)
                    continue;
                ++s1_bins;
                s1_omega += bin_omega[b];
            }

            result.summary.stage1_bins = s1_bins;
            result.summary.stage1_sky_fraction = static_cast<float>(s1_omega / tot_omega);

            // Stage 2: occlusion-robust bright-cluster MAD consensus per upper-hemisphere bin.
            // Runs even when Stage 1's untrimmed variance is inflated by partial roof/arcade/tree
            // occlusion (e.g. courtyards and tree-lined streets), while still requiring bright,
            // smooth, low-variance, wide-baseline consensus so closed interiors stay locked black.
            std::array<double, kParallaxBins> p_sky{};
            std::array<glm::dvec3, kParallaxBins> tr_mu{};
            std::array<double, kParallaxBins> p_sky_narrow{};
            std::array<glm::dvec3, kParallaxBins> tr_mu_narrow{};
            int n_s2 = 0;
            int n_s2_narrow = 0;
            std::vector<double> ch_vals;
            std::vector<size_t> bright_idx;
            std::vector<size_t> inliers;
            constexpr double kInvSqrt3 = 0.5773502691896258;
            const double v_thresh_narrow = std::max(0.65, v_thresh);

            for (size_t b = 0; b < kParallaxBins; ++b) {
                const auto& recs = stage2_records[b];
                if (recs.size() < 4)
                    continue;
                bright_idx.clear();
                for (size_t i = 0; i < recs.size(); ++i) {
                    const auto& c = recs[i].rgb;
                    if (std::max({c.r, c.g, c.b}) > v_thresh)
                        bright_idx.push_back(i);
                }
                if (bright_idx.size() < 4)
                    continue;
                glm::dvec3 med(0.0);
                for (int c = 0; c < 3; ++c) {
                    ch_vals.resize(bright_idx.size());
                    for (size_t i = 0; i < bright_idx.size(); ++i)
                        ch_vals[i] = recs[bright_idx[i]].rgb[c];
                    med[c] = median_value(ch_vals);
                }
                inliers.clear();
                for (const size_t i : bright_idx) {
                    if (glm::length(glm::dvec3(recs[i].rgb) - med) * kInvSqrt3 < 0.08)
                        inliers.push_back(i);
                }
                const size_t ni = inliers.size();
                if (ni < 4 || static_cast<double>(ni) / static_cast<double>(std::max(cam_cnt[b], 1)) < 0.25)
                    continue;

                const double inv_ni = 1.0 / static_cast<double>(ni);
                glm::dvec3 mu_i(0.0);
                for (const size_t idx : inliers)
                    mu_i += glm::dvec3(recs[idx].rgb);
                mu_i *= inv_ni;
                const double mu_max = std::max({mu_i.r, mu_i.g, mu_i.b});
                if (mu_max <= v_thresh)
                    continue;

                double var_sum = 0.0;
                glm::dvec3 cp_mean(0.0);
                const glm::dvec3& d = bin_dirs[b];
                for (const size_t idx : inliers) {
                    const glm::dvec3 diff = glm::dvec3(recs[idx].rgb) - mu_i;
                    var_sum += glm::dot(diff, diff);
                    const glm::dvec3 c(recs[idx].cam_center);
                    cp_mean += c - glm::dot(c, d) * d;
                }
                const double sig_i = std::sqrt((var_sum * inv_ni) / 3.0);
                if (sig_i >= 0.055)
                    continue;

                const double ratio = sig_i / 0.035;
                const double w_bin = std::exp(-0.5 * ratio * ratio);
                // Stage 2b candidate: bright, smooth, multi-view consistent sky strip (e.g. narrow
                // canyons/alleys where cameras walk linearly and lack wide lateral parallax spread).
                if (mu_max > v_thresh_narrow) {
                    tr_mu_narrow[b] = mu_i;
                    p_sky_narrow[b] = w_bin;
                    ++n_s2_narrow;
                }

                cp_mean *= inv_ni;
                double cp_var = 0.0;
                for (const size_t idx : inliers) {
                    const glm::dvec3 c(recs[idx].cam_center);
                    const glm::dvec3 dp = (c - glm::dot(c, d) * d) - cp_mean;
                    cp_var += glm::dot(dp, dp);
                }
                if (std::sqrt(std::max(cp_var * inv_ni, 0.0)) / r_orb_safe < 0.15)
                    continue;

                tr_mu[b] = mu_i;
                p_sky[b] = w_bin;
                ++n_s2;
            }

            double sum_wd = 0.0, lower_omega = 0.0;
            for (size_t b = 0; b < kParallaxBins; ++b) {
                sum_wd += bin_omega[b] * p_sky[b];
                if (bin_el_deg[b] < -20.0)
                    lower_omega += bin_omega[b];
            }
            result.summary.stage2_bins = n_s2;
            result.summary.stage2_sky_fraction = static_cast<float>(sum_wd / tot_omega);
            bool used_narrow_sky = false;
            if (sum_wd / tot_omega < 0.004) {
                double sum_wd_narrow = 0.0;
                for (size_t b = 0; b < kParallaxBins; ++b)
                    sum_wd_narrow += bin_omega[b] * p_sky_narrow[b];
                if (n_s2_narrow >= 2 && sum_wd_narrow > 0.0) {
                    p_sky = p_sky_narrow;
                    tr_mu = tr_mu_narrow;
                    sum_wd = sum_wd_narrow;
                    result.summary.stage2_bins = n_s2_narrow;
                    result.summary.stage2_sky_fraction = static_cast<float>(sum_wd_narrow / tot_omega);
                    used_narrow_sky = true;
                } else {
                    set_closed_scene();
                    return result;
                }
            }

            constexpr std::array<double, sky::kMaxCoeffs> kDirichletPen{
                0.0, 2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0, 6.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0};
            std::vector<double> A(static_cast<size_t>(k_count * k_count), 0.0);
            std::vector<double> rhs(static_cast<size_t>(k_count * 3), 0.0);
            const double lower_scale = (lower_omega > 0.0) ? (0.008 * sum_wd / lower_omega) : 0.0;
            const double sky_frac = (tot_omega > 0.0) ? (sum_wd / tot_omega) : 0.0;
            const double narrow_t = std::clamp(1.0 - sky_frac / 0.05, 0.0, 1.0);
            const double dirichlet_scale =
                (used_narrow_sky || sky_frac < 0.05) ? (2.5e-4 + 0.08 * narrow_t * narrow_t) : 2.5e-4;

            for (size_t b = 0; b < kParallaxBins; ++b) {
                const double wd = bin_omega[b] * p_sky[b];
                if (wd > 0.0) {
                    accumulate_sh_normal_eqs(A, rhs, k_count, bin_dirs[b], wd, tr_mu[b]);
                } else if (bin_el_deg[b] < -20.0 && lower_scale > 0.0) {
                    accumulate_sh_normal_eqs(A, rhs, k_count, bin_dirs[b], lower_scale * bin_omega[b], glm::dvec3(0.20));
                }
            }
            for (int i = 0; i < k_count; ++i) {
                for (int j = 0; j < i; ++j)
                    A[static_cast<size_t>(j * k_count + i)] = A[static_cast<size_t>(i * k_count + j)];
                A[static_cast<size_t>(i * k_count + i)] += dirichlet_scale * sum_wd * kDirichletPen[static_cast<size_t>(i)];
            }

            std::vector<double> solved;
            if (!solve_spd_cholesky(k_count, A, rhs, solved)) {
                set_closed_scene();
                return result;
            }
            for (size_t i = 0; i < solved.size(); ++i)
                result.coeffs[i] = static_cast<float>(solved[i]);
            result.summary.closed_scene = false;
            result.summary.narrow_sky = used_narrow_sky || (sky_frac < 0.03);
            return result;
        }

        // Exact invariance predicate for a closed-scene black lock.
        [[nodiscard]] bool is_closed_black_state(
            const float* values_3k3, const size_t values_size,
            const float* c_init_k3, const size_t c_init_size, const int num_coeffs) noexcept {
            const size_t n = static_cast<size_t>(3 * num_coeffs);
            if (num_coeffs < 1 || !values_3k3 || !c_init_k3 || values_size < 2 * n || c_init_size != n)
                return false;
            constexpr float kShC0F32 = static_cast<float>(kShC0);
            constexpr float kClosedThreshold = sky::kColorOffset + 0.05f;
            for (int c = 0; c < 3; ++c) {
                const float dc = values_3k3[static_cast<size_t>(c)];
                if (!std::isfinite(dc) || std::fma(dc, kShC0F32, kClosedThreshold) > 0.0f)
                    return false;
            }
            for (size_t i = 3; i < n; ++i) {
                if (values_3k3[i] != 0.0f)
                    return false;
            }
            for (size_t i = 0; i < n; ++i) {
                if (c_init_k3[i] != values_3k3[i] || values_3k3[n + i] != 0.0f)
                    return false;
            }
            return true;
        }

        [[nodiscard]] std::vector<size_t> select_parallax_indices(const size_t total) {
            const size_t stride = total > kParallaxMaxTrainImgs ? std::max<size_t>(1, total / kParallaxMaxTrainImgs) : 1;
            std::vector<size_t> selected;
            selected.reserve(std::min(total, kParallaxMaxTrainImgs + 1));
            for (size_t i = 0; i < total; i += stride)
                selected.push_back(i);
            return selected;
        }

        [[nodiscard]] std::pair<UpFrame, double> compute_orbit_frame(
            const std::vector<glm::dvec3>& centers, const glm::dvec3& mean_up) {
            double r_orb = 0.0;
            if (!centers.empty()) {
                glm::dvec3 centroid(0.0);
                for (const auto& c : centers)
                    centroid += c;
                centroid /= static_cast<double>(centers.size());
                for (const auto& c : centers)
                    r_orb = std::max(r_orb, glm::length(c - centroid));
            }
            return {build_up_frame(mean_up), r_orb};
        }

        [[nodiscard]] kernels::BackgroundShCamera sky_camera(const lfs::core::Camera& camera) {
            const auto [fx, fy, cx, cy] = camera.get_intrinsics();
            const int model = camera.is_undistort_prepared()
                                  ? sky::kModelPinhole
                                  : static_cast<int>(camera.camera_model_type());
            return {.world_to_camera = camera.world_view_transform_ptr(),
                    .fx = fx,
                    .fy = fy,
                    .cx = cx,
                    .cy = cy,
                    .width = camera.image_width(),
                    .height = camera.image_height(),
                    .model = model};
        }

        [[nodiscard]] kernels::BackgroundShMask sky_mask(const BackgroundSHMask* mask, const size_t height,
                                                         const size_t width, Tensor& contiguous,
                                                         Tensor& fg_bwd_contiguous,
                                                         const cudaStream_t stream) {
            if (!mask)
                return {};
            kernels::BackgroundShMask result{.segment_and_ignore = mask->segment_and_ignore};
            if (mask->mask.is_valid() && mask->mask.numel() > 0) {
                const auto& m = mask->mask;
                const bool shape_matches =
                    (m.ndim() == 2 && m.shape() == lfs::core::TensorShape{height, width}) ||
                    (m.ndim() == 3 && m.shape() == lfs::core::TensorShape{1, height, width});
                if (!shape_matches) {
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true, std::memory_order_relaxed))
                        LOG_WARN("Sky background: mask shape does not match {}x{} render; using the sky everywhere",
                                 width, height);
                } else {
                    LFS_ASSERT_MSG(m.device() == Device::CUDA, "sky mask must reside on CUDA");
                    LFS_ASSERT_MSG(m.dtype() == DataType::Float32 || m.dtype() == DataType::UInt8,
                                   "sky mask must have Float32 or UInt8 dtype");
                    contiguous = m.is_contiguous() ? m : m.contiguous();
                    contiguous.sync_to_stream(stream);
                    if (contiguous.dtype() == DataType::Float32)
                        result.mask_f32 = contiguous.ptr<float>();
                    else
                        result.mask_u8 = contiguous.ptr<uint8_t>();
                }
            }
            if (mask->sky_fg_bwd_mask.is_valid() && mask->sky_fg_bwd_mask.numel() > 0) {
                const auto& fg = mask->sky_fg_bwd_mask;
                if (fg.device() == Device::CUDA && fg.dtype() == DataType::UInt8 &&
                    ((fg.ndim() == 2 && fg.shape() == lfs::core::TensorShape{height, width}) ||
                     (fg.ndim() == 3 && fg.shape() == lfs::core::TensorShape{1, height, width}))) {
                    fg_bwd_contiguous = fg.is_contiguous() ? fg : fg.contiguous();
                    fg_bwd_contiguous.sync_to_stream(stream);
                    result.sky_fg_bwd_mask = fg_bwd_contiguous.ptr<uint8_t>();
                }
            }
            return result;
        }

        [[nodiscard]] Tensor contiguous_on(const Tensor& tensor, const cudaStream_t stream) {
            Tensor result = tensor.is_contiguous() ? tensor : tensor.contiguous();
            result.sync_to_stream(stream);
            return result;
        }

        void make_home(Tensor& tensor, const cudaStream_t stream) {
            if (tensor.stream() != stream)
                tensor.set_stream(stream);
        }

        template <typename T>
        void write_value(std::ostream& os, const T& value) {
            os.write(reinterpret_cast<const char*>(&value), sizeof(value));
        }

        template <typename T>
        [[nodiscard]] T read_value(std::istream& is, const char* field) {
            T value{};
            lfs::core::serialization_detail::read_exact(is, &value, sizeof(value), field);
            return value;
        }

    } // namespace

    BackgroundSH::BackgroundSH(const int degree, const BackgroundSHConfig config)
        : degree_(degree),
          config_(config) {
        LFS_ASSERT_MSG(degree >= 0 && degree <= kMaxDegree, "sky degree must be within 0..3");
        const auto k = static_cast<size_t>(num_coeffs());
        values_ = Tensor::zeros({3, k, 3}, Device::CUDA, DataType::Float32);
        grad_ = Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32);
        c_init_ = Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32);
        y_sphere_ = build_sphere_floor_basis(degree_, up_axis_);
    }

    ParallaxFitSummary BackgroundSH::fit_parallax_prior_from_views(const std::vector<ParallaxViewInput>& views) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<glm::dvec3> centers;
        glm::dvec3 mean_up(0.0);
        for (const auto& v : views) {
            if (v.width <= 0 || v.height <= 0 || v.rgb_hwc.size() < static_cast<size_t>(v.width * v.height * 3))
                continue;
            centers.emplace_back(v.cam_center[0], v.cam_center[1], v.cam_center[2]);
            mean_up += glm::dvec3(-v.rotation_w2c[3], -v.rotation_w2c[4], -v.rotation_w2c[5]);
        }

        const auto [frame, r_orb] = compute_orbit_frame(centers, mean_up);
        up_axis_ = {static_cast<float>(frame.u.x), static_cast<float>(frame.u.y), static_cast<float>(frame.u.z)};
        y_sphere_ = build_sphere_floor_basis(degree_, up_axis_);

        const auto selected = select_parallax_indices(views.size());
        std::vector<CameraBinSummary> summaries(selected.size());
        for (size_t idx = 0; idx < selected.size(); ++idx) {
            const auto& v = views[selected[idx]];
            if (v.width <= 0 || v.height <= 0 || v.rgb_hwc.size() < static_cast<size_t>(v.width * v.height * 3))
                continue;
            summaries[idx] = bin_single_view(
                v.rotation_w2c, {v.cam_center[0], v.cam_center[1], v.cam_center[2]},
                v.fx, v.fy, v.cx, v.cy, v.model, v.width, v.height, v.rgb_hwc.data(), frame);
        }

        const auto solved = solve_parallax_bins(summaries, frame, r_orb, degree_);
        const auto k = static_cast<size_t>(num_coeffs());
        std::vector<float> full_values(3 * k * 3, 0.0f);
        std::copy(solved.coeffs.begin(), solved.coeffs.end(), full_values.begin());
        values_ = Tensor::from_vector(full_values, {3, k, 3}, Device::CUDA);
        c_init_ = Tensor::from_vector(solved.coeffs, {k, 3}, Device::CUDA);
        grad_.zero_();
        step_ = 0;
        closed_black_ = is_closed_black_state(full_values.data(), full_values.size(),
                                              solved.coeffs.data(), solved.coeffs.size(), num_coeffs());

        const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        LOG_INFO("Sky parallax prior: {} views, s1={} ({:.2f}%), s2={} ({:.1f}%), closed={}, narrow={}, elapsed={:.0f}ms",
                 solved.summary.views_used, solved.summary.stage1_bins,
                 solved.summary.stage1_sky_fraction * 100.0f, solved.summary.stage2_bins,
                 solved.summary.stage2_sky_fraction * 100.0f, solved.summary.closed_scene,
                 solved.summary.narrow_sky, elapsed_ms);
        return solved.summary;
    }

    ParallaxFitSummary BackgroundSH::fit_parallax_prior(
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
        struct CameraJob {
            std::filesystem::path image_path;
            std::array<double, 9> r_w2c{};
            glm::dvec3 cam_center{0.0};
            double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
            int ref_width = 0, ref_height = 0, model = 0;
        };

        std::unordered_set<int> seen_photographs;
        std::vector<CameraJob> jobs;
        jobs.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (!cam || !cam->has_image() || cam->image_path().empty() || !lfs::core::native_fs::exists(cam->image_path()))
                continue;
            const bool has_undistort_src = cam->is_undistort_prepared() &&
                                           cam->undistort_params().src_width > 0 &&
                                           cam->undistort_params().src_height > 0;
            const bool is_split_view = has_undistort_src && lfs::core::is_view(cam->undistort_params());
            if (is_split_view && !seen_photographs.insert(cam->photograph_uid()).second)
                continue;

            const auto r_vec = cam->R().cpu().contiguous().to_vector();
            const auto t_vec = cam->T().cpu().contiguous().to_vector();
            if (r_vec.size() != 9 || t_vec.size() != 3)
                continue;

            std::array<double, 9> r_view{};
            for (size_t i = 0; i < 9; ++i)
                r_view[i] = static_cast<double>(r_vec[i]);

            CameraJob job{.image_path = cam->image_path()};
            // Camera center -R^T * T is invariant under view rotation V (R_view = V^T R_src, T_view = V^T T_src).
            for (int j = 0; j < 3; ++j)
                job.cam_center[j] = -(r_view[j] * t_vec[0] + r_view[3 + j] * t_vec[1] + r_view[6 + j] * t_vec[2]);

            if (has_undistort_src) {
                const auto& up = cam->undistort_params();
                job.fx = static_cast<double>(up.src_fx);
                job.fy = static_cast<double>(up.src_fy);
                job.cx = static_cast<double>(up.src_cx);
                job.cy = static_cast<double>(up.src_cy);
                job.ref_width = up.src_width;
                job.ref_height = up.src_height;
                job.model = static_cast<int>(up.model_type);
                if (is_split_view) {
                    // Undo make_pinhole_view's rotation: R_view = V^T * R_src => R_src = V * R_view.
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            job.r_w2c[static_cast<size_t>(r * 3 + c)] =
                                static_cast<double>(up.view_rotation[r * 3 + 0]) * r_view[0 * 3 + c] +
                                static_cast<double>(up.view_rotation[r * 3 + 1]) * r_view[1 * 3 + c] +
                                static_cast<double>(up.view_rotation[r * 3 + 2]) * r_view[2 * 3 + c];
                        }
                    }
                } else {
                    job.r_w2c = r_view;
                }
            } else {
                const int ref_w = cam->camera_width() > 0 ? cam->camera_width() : cam->image_width();
                const int ref_h = cam->camera_height() > 0 ? cam->camera_height() : cam->image_height();
                if (ref_w <= 0 || ref_h <= 0)
                    continue;
                job.fx = cam->focal_x();
                job.fy = cam->focal_y();
                job.cx = cam->center_x();
                job.cy = cam->center_y();
                job.ref_width = ref_w;
                job.ref_height = ref_h;
                job.model = static_cast<int>(cam->camera_model_type());
                job.r_w2c = r_view;
            }
            jobs.push_back(std::move(job));
        }

        const auto selected = select_parallax_indices(jobs.size());
        std::vector<ParallaxViewInput> decoded(selected.size());
        std::atomic<size_t> next_index{0};
        const size_t num_workers = std::min<size_t>(
            4, std::max<size_t>(1, std::min<size_t>(selected.size(), std::thread::hardware_concurrency())));

        auto worker = [&]() {
            constexpr float kInv255 = 1.0f / 255.0f;
            for (;;) {
                const size_t slot = next_index.fetch_add(1, std::memory_order_relaxed);
                if (slot >= selected.size())
                    break;
                const auto& job = jobs[selected[slot]];
                try {
                    auto [raw_u8, w, h, ch] = lfs::core::load_image_dct_preview(job.image_path, kParallaxMaxWidth);
                    if (!raw_u8 || w <= 0 || h <= 0 || ch < 3) {
                        if (raw_u8)
                            lfs::core::free_image(raw_u8);
                        continue;
                    }
                    const size_t n_elems = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
                    auto& out = decoded[slot];
                    out.rotation_w2c = job.r_w2c;
                    out.cam_center = {job.cam_center.x, job.cam_center.y, job.cam_center.z};
                    const double sx = static_cast<double>(w) / static_cast<double>(job.ref_width);
                    const double sy = static_cast<double>(h) / static_cast<double>(job.ref_height);
                    out.fx = job.fx * sx;
                    out.fy = job.fy * sy;
                    out.cx = job.cx * sx;
                    out.cy = job.cy * sy;
                    out.model = job.model;
                    out.width = w;
                    out.height = h;
                    out.rgb_hwc.resize(n_elems);
                    for (size_t i = 0; i < n_elems; ++i)
                        out.rgb_hwc[i] = static_cast<float>(raw_u8[i]) * kInv255;
                    lfs::core::free_image(raw_u8);
                } catch (const std::exception& e) {
                    LOG_DEBUG("Sky parallax prior: skipping '{}': {}", lfs::core::path_to_utf8(job.image_path), e.what());
                }
            }
        };

        if (num_workers <= 1) {
            worker();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(num_workers);
            for (size_t t = 0; t < num_workers; ++t)
                threads.emplace_back(worker);
            for (auto& t : threads)
                t.join();
        }
        return fit_parallax_prior_from_views(decoded);
    }

    void BackgroundSH::render(const lfs::core::Camera& camera, Tensor& out, const BackgroundSHMask* mask,
                              const Tensor& kept_background) const {
        const auto view = sky_camera(camera);
        const auto height = static_cast<size_t>(view.height);
        const auto width = static_cast<size_t>(view.width);
        const lfs::core::TensorShape shape{3, height, width};
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        if (!out.is_valid() || out.device() != Device::CUDA || out.shape() != shape ||
            out.dtype() != DataType::Float32 || !out.is_contiguous())
            out = Tensor::empty(shape, Device::CUDA, DataType::Float32);
        make_home(out, stream);
        camera.world_view_transform().sync_to_stream(stream);
        values_.sync_to_stream(stream);

        Tensor mask_storage, fg_bwd_storage;
        const auto kernel_mask = sky_mask(mask, height, width, mask_storage, fg_bwd_storage, stream);
        Tensor kept;
        if (kernel_mask.mask_f32 || kernel_mask.mask_u8) {
            LFS_ASSERT_MSG(kept_background.is_valid() && kept_background.device() == Device::CUDA &&
                               kept_background.shape() == shape && kept_background.dtype() == DataType::Float32,
                           "a masked sky needs a CUDA [3, H, W] Float32 background for its kept pixels");
            kept = contiguous_on(kept_background, stream);
        }
        kernels::launch_background_sh_forward(values_.ptr<float>(), degree_, view, kernel_mask,
                                              kept.is_valid() ? kept.ptr<float>() : nullptr, out.ptr<float>(), stream);
    }

    void BackgroundSH::backward(const lfs::core::Camera& camera, const Tensor& grad_image, const Tensor& alpha,
                                const BackgroundSHMask* mask) {
        const auto view = sky_camera(camera);
        const auto height = static_cast<size_t>(view.height);
        const auto width = static_cast<size_t>(view.width);
        const bool grad_shape_ok =
            grad_image.shape() == lfs::core::TensorShape{3, height, width};
        const bool alpha_shape_ok =
            alpha.shape() == lfs::core::TensorShape{1, height, width} ||
            alpha.shape() == lfs::core::TensorShape{height, width};
        LFS_ASSERT_MSG(grad_image.is_valid() && grad_image.device() == Device::CUDA &&
                           grad_image.dtype() == DataType::Float32 && grad_shape_ok,
                       "sky backward needs a CUDA [3, H, W] Float32 image gradient of the render");
        LFS_ASSERT_MSG(alpha.is_valid() && alpha.device() == Device::CUDA &&
                           alpha.dtype() == DataType::Float32 && alpha_shape_ok,
                       "sky backward needs a CUDA [1, H, W] or [H, W] Float32 alpha of the render");
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        camera.world_view_transform().sync_to_stream(stream);
        const Tensor grad_in = contiguous_on(grad_image, stream);
        const Tensor alpha_in = contiguous_on(alpha, stream);
        Tensor mask_storage, fg_bwd_storage;
        const auto kernel_mask = sky_mask(mask, height, width, mask_storage, fg_bwd_storage, stream);
        make_home(grad_, stream);
        values_.sync_to_stream(stream);
        kernels::launch_background_sh_backward(values_.ptr<float>(), degree_, view, kernel_mask,
                                               grad_in.ptr<float>(), alpha_in.ptr<float>(), grad_.ptr<float>(),
                                               !closed_black_, stream);
    }

    void BackgroundSH::step() {
        ++step_;
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const double bc1 = 1.0 - std::pow(static_cast<double>(config_.beta1), static_cast<double>(step_));
        const double bc2 = 1.0 - std::pow(static_cast<double>(config_.beta2), static_cast<double>(step_));
        const kernels::BackgroundShAdam adam{
            .lr_dc = config_.lr_dc,
            .lr_rest = config_.lr_rest,
            .beta1 = config_.beta1,
            .beta2 = config_.beta2,
            .eps = config_.eps,
            .bias_correction1_rcp = static_cast<float>(1.0 / bc1),
            .bias_correction2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(bc2)),
            .lambda_anc = config_.lambda_anc,
            .lambda_lap = config_.lambda_lap,
            .lambda_floor = closed_black_ ? 0.0f : config_.lambda_floor,
            .floor_min = config_.floor_min,
            .lambda_lower_soft = closed_black_ ? 0.0f : config_.lambda_lower_soft,
            .lower_target = config_.lower_target};
        make_home(values_, stream);
        make_home(grad_, stream);
        if (c_init_.is_valid())
            c_init_.sync_to_stream(stream);
        if (y_sphere_.is_valid())
            y_sphere_.sync_to_stream(stream);
        kernels::launch_background_sh_adam(values_.ptr<float>(), grad_.ptr<float>(),
                                           c_init_.is_valid() ? c_init_.ptr<float>() : nullptr,
                                           y_sphere_.is_valid() ? y_sphere_.ptr<float>() : nullptr,
                                           num_coeffs(), adam, stream);
    }

    void BackgroundSH::zero_grad() {
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        make_home(grad_, stream);
        grad_.zero_();
    }

    void BackgroundSH::reset() {
        const auto k = static_cast<size_t>(num_coeffs());
        values_.zero_();
        grad_.zero_();
        c_init_ = Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32);
        up_axis_ = kDefaultUpAxis;
        y_sphere_ = build_sphere_floor_basis(degree_, up_axis_);
        step_ = 0;
        closed_black_ = false;
    }

    void BackgroundSH::initialize_neutral_learnable(const std::array<float, 3>& rgb) {
        const auto k = static_cast<size_t>(num_coeffs());
        std::vector<float> coeffs(3 * k, 0.0f);
        for (int c = 0; c < 3; ++c) {
            const float clamped = std::clamp(std::isfinite(rgb[c]) ? rgb[c] : 0.5f, 0.08f, 1.0f);
            coeffs[static_cast<size_t>(c)] = static_cast<float>((static_cast<double>(clamped) - sky::kColorOffset) / kShC0);
        }
        std::vector<float> full_values(3 * k * 3, 0.0f);
        std::copy(coeffs.begin(), coeffs.end(), full_values.begin());
        values_ = Tensor::from_vector(full_values, {3, k, 3}, Device::CUDA);
        c_init_ = Tensor::from_vector(coeffs, {k, 3}, Device::CUDA);
        grad_.zero_();
        step_ = 0;
        closed_black_ = false;
    }

    std::vector<float> BackgroundSH::coefficient_values() const {
        auto all = values_.to_vector();
        all.resize(static_cast<size_t>(3 * num_coeffs()));
        return all;
    }

    void BackgroundSH::set_coefficient_values(const std::vector<float>& coefficients) {
        const auto n = static_cast<size_t>(3 * num_coeffs());
        LFS_ASSERT_MSG(coefficients.size() == n, "sky coefficients must be [K, 3]");
        auto all = values_.to_vector();
        std::copy(coefficients.begin(), coefficients.end(), all.begin());
        values_ = Tensor::from_vector(all, values_.shape(), Device::CUDA);
        const auto c_init_vec = c_init_.to_vector();
        closed_black_ = is_closed_black_state(all.data(), all.size(), c_init_vec.data(), c_init_vec.size(), num_coeffs());
    }

    void BackgroundSH::set_prior_anchor(const std::vector<float>& c_init, const std::array<float, 3>& up_axis) {
        const auto k = static_cast<size_t>(num_coeffs());
        LFS_ASSERT_MSG(c_init.size() == 3 * k, "sky anchor c_init must be [K, 3]");
        c_init_ = Tensor::from_vector(c_init, {k, 3}, Device::CUDA);
        up_axis_ = normalized_up_axis(up_axis);
        y_sphere_ = build_sphere_floor_basis(degree_, up_axis_);
        const auto all = values_.to_vector();
        closed_black_ = is_closed_black_state(all.data(), all.size(), c_init.data(), c_init.size(), num_coeffs());
    }

    void BackgroundSH::serialize(std::ostream& os) const {
        write_value(os, kFormatVersion);
        write_value(os, static_cast<std::int32_t>(degree_));
        write_value(os, static_cast<std::int64_t>(step_));
        os << values_;
        os << c_init_;
        write_value(os, up_axis_[0]);
        write_value(os, up_axis_[1]);
        write_value(os, up_axis_[2]);
    }

    BackgroundSH::DecodedRecord BackgroundSH::deserialize_record(std::istream& is) {
        const auto version = read_value<std::uint32_t>(is, "sky format version");
        if (version != kFormatVersion)
            throw std::runtime_error("unsupported sky format version " + std::to_string(version));
        const auto degree = read_value<std::int32_t>(is, "sky degree");
        if (degree < 0 || degree > kMaxDegree)
            throw std::runtime_error("sky degree " + std::to_string(degree) + " is outside 0..3");
        const auto step = read_value<std::int64_t>(is, "sky step");
        if (step < 0)
            throw std::runtime_error("sky step count is negative");

        Tensor values, c_init;
        is >> values;
        if (!is)
            throw std::runtime_error("sky values are cut short");
        const auto k = static_cast<size_t>(coefficient_count(degree));
        if (values.dtype() != DataType::Float32 || values.shape() != lfs::core::TensorShape{3, k, 3})
            throw std::runtime_error("sky values do not match degree " + std::to_string(degree));
        const Tensor values_cpu = values.cpu().contiguous();
        const float* const ptr = values_cpu.ptr<float>();
        const size_t slice_elems = 3 * k;
        for (size_t i = 0; i < 3 * slice_elems; ++i) {
            if (!std::isfinite(ptr[i]))
                throw std::runtime_error("sky state contains non-finite values");
        }
        for (size_t i = 0; i < slice_elems; ++i) {
            if (ptr[2 * slice_elems + i] < 0.0f)
                throw std::runtime_error("sky second moment contains negative values");
        }

        is >> c_init;
        if (!is)
            throw std::runtime_error("sky anchor c_init is cut short");
        if (c_init.dtype() != DataType::Float32 || c_init.shape() != lfs::core::TensorShape{k, 3})
            throw std::runtime_error("sky anchor c_init does not match degree " + std::to_string(degree));
        const Tensor c_init_cpu = c_init.cpu().contiguous();
        const float* const c_ptr = c_init_cpu.ptr<float>();
        for (size_t i = 0; i < slice_elems; ++i) {
            if (!std::isfinite(c_ptr[i]))
                throw std::runtime_error("sky anchor c_init contains non-finite values");
        }

        std::array<float, 3> up_axis{
            read_value<float>(is, "sky up axis x"),
            read_value<float>(is, "sky up axis y"),
            read_value<float>(is, "sky up axis z"),
        };
        const double norm = glm::length(glm::dvec3(up_axis[0], up_axis[1], up_axis[2]));
        if (!std::isfinite(norm) || !(norm > 1e-6))
            throw std::runtime_error("sky up axis is invalid");
        up_axis = {static_cast<float>(up_axis[0] / norm),
                   static_cast<float>(up_axis[1] / norm),
                   static_cast<float>(up_axis[2] / norm)};

        return {.degree = degree, .step = step, .values_cpu = values_cpu, .c_init_cpu = c_init_cpu, .up_axis = up_axis};
    }

    BackgroundSH::State BackgroundSH::state_from_record(DecodedRecord&& record) {
        const auto k = static_cast<size_t>(coefficient_count(record.degree));
        const auto up = normalized_up_axis(record.up_axis);
        const bool closed =
            record.values_cpu.is_valid() && record.c_init_cpu.is_valid() &&
            is_closed_black_state(record.values_cpu.ptr<float>(), record.values_cpu.numel(),
                                  record.c_init_cpu.ptr<float>(), record.c_init_cpu.numel(), static_cast<int>(k));
        return {.degree = record.degree,
                .step = record.step,
                .values = record.values_cpu.cuda().contiguous(),
                .grad = Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32),
                .c_init = record.c_init_cpu.is_valid()
                              ? record.c_init_cpu.cuda().contiguous()
                              : Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32),
                .y_sphere = build_sphere_floor_basis(record.degree, up),
                .up_axis = up,
                .closed_black = closed};
    }

    BackgroundSH::State BackgroundSH::deserialize(std::istream& is) {
        return state_from_record(deserialize_record(is));
    }

    void BackgroundSH::adopt(State&& state) noexcept {
        degree_ = state.degree;
        step_ = state.step;
        values_ = std::move(state.values);
        grad_ = std::move(state.grad);
        up_axis_ = normalized_up_axis(state.up_axis);
        const auto k = static_cast<size_t>(num_coeffs());
        c_init_ = (state.c_init.is_valid() && state.c_init.shape() == lfs::core::TensorShape{k, 3})
                      ? std::move(state.c_init)
                      : Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32);
        y_sphere_ = (state.y_sphere.is_valid() &&
                     state.y_sphere.shape() == lfs::core::TensorShape{kernels::kBackgroundShFloorSamples, k})
                        ? std::move(state.y_sphere)
                        : build_sphere_floor_basis(degree_, up_axis_);
        closed_black_ = state.closed_black;
    }

} // namespace lfs::training
