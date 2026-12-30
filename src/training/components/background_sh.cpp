/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"

#include "core/assert.hpp"
#include "core/camera.hpp"
#include "core/camera_lens_geometry.hpp"
#include "core/cuda/initial_scales.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "io/cache_image_loader.hpp"
#include "kernels/background_sh.hpp"
#include "kernels/background_sh_math.hpp"
#include "kernels/parent_projection.cuh"
#include "rasterization/fast_rasterizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <format>
#include <glm/glm.hpp>
#include <istream>
#include <limits>
#include <nanoflann.hpp>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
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
        constexpr std::uint32_t kFormatVersionWithResidual = 2;
        constexpr std::uint32_t kFormatVersionWithResidualAndPrior = 3;
        constexpr std::uint32_t kFormatVersionWithConfidence = 4;
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kShC0 = 0.28209479177387814;
        constexpr std::array<float, 3> kDefaultUpAxis{0.0f, -1.0f, 0.0f};

        struct CameraCenterAdaptor {
            std::span<const std::array<float, 3>> centers;
            [[nodiscard]] size_t kdtree_get_point_count() const { return centers.size(); }
            [[nodiscard]] float kdtree_get_pt(const size_t idx, const size_t dim) const { return centers[idx][dim]; }
            template <class BBox>
            bool kdtree_get_bbox(BBox&) const { return false; }
        };
        using CameraCenterKDTree =
            nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, CameraCenterAdaptor>,
                                                CameraCenterAdaptor, 3>;

        constexpr int kParallaxAzBins = 64;
        constexpr int kParallaxElBins = 32;
        constexpr int kParallaxBins = kParallaxAzBins * kParallaxElBins;
        constexpr int kParallaxMaxWidth = 128;
        constexpr size_t kParallaxMaxTrainImgs = 400;
        // Minimum mean resultant length of camera -Y_cam vectors to trust mean_up.
        // Vertical nadir/zenith rigs spin -Y_cam horizontally so their average cancels to pitch noise.
        constexpr double kMinCameraUpCoherence = 0.35;
        constexpr double kMinOpticalAxisDominance = 0.70;
        constexpr double kLeveledUpAlignmentCos = 0.90;
        constexpr double kMinOneSidedForwardCoherence = 0.50;

        [[nodiscard]] constexpr int coefficient_count(const int degree) { return (degree + 1) * (degree + 1); }

        struct UpFrame {
            glm::dvec3 e1{1.0, 0.0, 0.0};
            glm::dvec3 e2{0.0, 0.0, 1.0};
            glm::dvec3 u{0.0, -1.0, 0.0};
        };

        [[nodiscard]] std::pair<glm::dvec3, double> dominant_symmetric_axis(std::array<std::array<double, 3>, 3> a) {
            std::array<std::array<double, 3>, 3> v{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
            for (int sweep = 0; sweep < 15; ++sweep) {
                for (int p = 0; p < 3; ++p) {
                    for (int q = p + 1; q < 3; ++q) {
                        const double apq = a[p][q];
                        if (std::abs(apq) <= 1e-15)
                            continue;
                        const double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                        const double c = 1.0 / std::sqrt(1.0 + t * t);
                        const double s = t * c;
                        const double app = a[p][p] - t * apq;
                        const double aqq = a[q][q] + t * apq;
                        a[p][p] = app;
                        a[q][q] = aqq;
                        a[p][q] = a[q][p] = 0.0;
                        for (int r = 0; r < 3; ++r) {
                            if (r != p && r != q) {
                                const double arp = a[r][p];
                                const double arq = a[r][q];
                                a[r][p] = a[p][r] = c * arp - s * arq;
                                a[r][q] = a[q][r] = s * arp + c * arq;
                            }
                            const double vrp = v[r][p];
                            const double vrq = v[r][q];
                            v[r][p] = c * vrp - s * vrq;
                            v[r][q] = s * vrp + c * vrq;
                        }
                    }
                }
            }
            int best = 0;
            if (a[1][1] > a[best][best])
                best = 1;
            if (a[2][2] > a[best][best])
                best = 2;
            glm::dvec3 axis(v[0][best], v[1][best], v[2][best]);
            const double norm = glm::length(axis);
            if (!(norm > 1e-12) || !std::isfinite(norm))
                return {glm::dvec3(kDefaultUpAxis[0], kDefaultUpAxis[1], kDefaultUpAxis[2]), 0.0};
            return {axis / norm, a[best][best]};
        }

        [[nodiscard]] bool is_better_sky_fit(const ParallaxFitSummary& cand, const ParallaxFitSummary& base) {
            if (cand.closed_scene != base.closed_scene)
                return !cand.closed_scene;
            if (cand.closed_scene)
                return false;
            if (cand.narrow_sky != base.narrow_sky)
                return !cand.narrow_sky;
            if (std::abs(cand.stage2_sky_fraction - base.stage2_sky_fraction) > 0.01f)
                return cand.stage2_sky_fraction > base.stage2_sky_fraction;
            if (std::abs(cand.stage1_sky_fraction - base.stage1_sky_fraction) > 0.01f)
                return cand.stage1_sky_fraction > base.stage1_sky_fraction;
            return false;
        }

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
            const int model, const float* distortion, const int num_distortion,
            const float radial_limit, const int width, const int height,
            const float* rgb_hwc, const uint8_t* valid, const UpFrame& frame) {
            CameraBinSummary summary;
            summary.cam_center = cam_center;
            const bool needs_focal = model != sky::kModelOrtho && model != sky::kModelEquirectangular;
            if (width <= 0 || height <= 0 || !rgb_hwc || (needs_focal && (!(fx > 0.0) || !(fy > 0.0))))
                return summary;

            const bool is_fisheye = (model == sky::kModelFisheye || model == sky::kModelThinPrismFisheye);
            // A native fisheye or distorted perspective lens, whose rays parent::unproject inverts.
            const bool calibrated =
                (is_fisheye || model == sky::kModelPinhole) && distortion && radial_limit > 0.0f;
            const double fisheye_max_theta = 0.49 * kPi;
            constexpr double kSmoothGradThreshSq = 0.022 * 0.022;

            lfs::core::UndistortParams lens{};
            if (calibrated) {
                lens.src_fx = static_cast<float>(fx);
                lens.src_fy = static_cast<float>(fy);
                lens.src_cx = static_cast<float>(cx);
                lens.src_cy = static_cast<float>(cy);
                lens.src_width = width;
                lens.src_height = height;
                lens.model_type = static_cast<lfs::core::CameraModelType>(model);
                lens.num_distortion = std::clamp(num_distortion, 0, 12);
                std::copy_n(distortion, lens.num_distortion, lens.distortion);
            }

            std::array<int, kParallaxBins> cnt{};
            std::array<int, kParallaxBins> cnt_s{};
            std::array<glm::dvec3, kParallaxBins> sum_s{};
            summary.val_samples.reserve(static_cast<size_t>(width * height) / 16 + 1);
            size_t valid_pixel_idx = 0;

            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    // An ignored pixel never votes, nor does its color through a neighbor's gradient.
                    const size_t pixel = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
                    if (valid && (!valid[pixel] || (x > 0 && x + 1 < width && (!valid[pixel - 1] || !valid[pixel + 1])) ||
                                  (y > 0 && y + 1 < height &&
                                   (!valid[pixel - static_cast<size_t>(width)] || !valid[pixel + static_cast<size_t>(width)]))))
                        continue;
                    double cam_dir[3];
                    if (calibrated) {
                        float3 calibrated_dir{};
                        if (!parent::unproject(lens, static_cast<float>(x) + 0.5f,
                                               static_cast<float>(y) + 0.5f, radial_limit, calibrated_dir))
                            continue;
                        cam_dir[0] = calibrated_dir.x;
                        cam_dir[1] = calibrated_dir.y;
                        cam_dir[2] = calibrated_dir.z;
                    } else {
                        if (is_fisheye) {
                            const double u = (x + 0.5 - cx) / fx;
                            const double v = (y + 0.5 - cy) / fy;
                            if (std::hypot(u, v) >= fisheye_max_theta)
                                continue;
                        }
                        sky::camera_ray<double>(model, x, y, width, height, fx, fy, cx, cy, cam_dir);
                    }

                    const glm::dvec3 w = glm::normalize(glm::dvec3(
                        r_w2c[0] * cam_dir[0] + r_w2c[3] * cam_dir[1] + r_w2c[6] * cam_dir[2],
                        r_w2c[1] * cam_dir[0] + r_w2c[4] * cam_dir[1] + r_w2c[7] * cam_dir[2],
                        r_w2c[2] * cam_dir[0] + r_w2c[5] * cam_dir[1] + r_w2c[8] * cam_dir[2]));

                    const size_t base = pixel * 3;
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
            std::vector<float> p_sky_grid;
            std::vector<float> rgb_sky_grid;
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

            glm::dvec3 horizon_rgb_sum(0.0);
            double horizon_w_sum = 0.0;
            glm::dvec3 all_rgb_sum(0.0);
            double all_w_sum = 0.0;
            for (size_t b = 0; b < kParallaxBins; ++b) {
                const double wd = bin_omega[b] * p_sky[b];
                if (wd > 0.0) {
                    all_rgb_sum += wd * tr_mu[b];
                    all_w_sum += wd;
                    if (bin_el_deg[b] <= 30.0) {
                        horizon_rgb_sum += wd * tr_mu[b];
                        horizon_w_sum += wd;
                    }
                }
            }
            const glm::dvec3 lower_anchor_rgb =
                horizon_w_sum > 0.0
                    ? (horizon_rgb_sum / horizon_w_sum)
                    : (all_w_sum > 0.0 ? (all_rgb_sum / all_w_sum) : glm::dvec3(0.50));

            for (size_t b = 0; b < kParallaxBins; ++b) {
                const double wd = bin_omega[b] * p_sky[b];
                if (wd > 0.0) {
                    accumulate_sh_normal_eqs(A, rhs, k_count, bin_dirs[b], wd, tr_mu[b]);
                } else if (bin_el_deg[b] < -20.0 && lower_scale > 0.0) {
                    accumulate_sh_normal_eqs(A, rhs, k_count, bin_dirs[b], lower_scale * bin_omega[b], lower_anchor_rgb);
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
            result.p_sky_grid.resize(kParallaxBins, 0.0f);
            result.rgb_sky_grid.resize(kParallaxBins * 3, 0.0f);
            for (size_t b = 0; b < kParallaxBins; ++b) {
                result.p_sky_grid[b] = static_cast<float>(p_sky[b]);
                result.rgb_sky_grid[b * 3 + 0] = static_cast<float>(tr_mu[b].r);
                result.rgb_sky_grid[b * 3 + 1] = static_cast<float>(tr_mu[b].g);
                result.rgb_sky_grid[b * 3 + 2] = static_cast<float>(tr_mu[b].b);
            }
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

        [[nodiscard]] std::vector<size_t> select_parallax_indices(const size_t total,
                                                                  const std::vector<int>& camera_ids = {}) {
            if (total == 0)
                return {};
            if (total <= kParallaxMaxTrainImgs) {
                std::vector<size_t> selected(total);
                for (size_t i = 0; i < total; ++i)
                    selected[i] = i;
                return selected;
            }
            if (camera_ids.size() == total) {
                std::map<int, std::vector<size_t>> by_camera;
                for (size_t i = 0; i < total; ++i)
                    by_camera[camera_ids[i]].push_back(i);
                if (by_camera.size() > 1 && by_camera.size() <= kParallaxMaxTrainImgs) {
                    std::vector<size_t> selected;
                    selected.reserve(kParallaxMaxTrainImgs + by_camera.size());
                    for (const auto& [cam_id, indices] : by_camera) {
                        (void)cam_id;
                        const size_t quota = std::max<size_t>(
                            1, static_cast<size_t>(std::llround(
                                   static_cast<double>(kParallaxMaxTrainImgs) *
                                   static_cast<double>(indices.size()) / static_cast<double>(total))));
                        if (indices.size() <= quota) {
                            selected.insert(selected.end(), indices.begin(), indices.end());
                        } else {
                            for (size_t k = 0; k < quota; ++k) {
                                const size_t pos =
                                    (quota == 1) ? 0 : (k * (indices.size() - 1)) / (quota - 1);
                                selected.push_back(indices[pos]);
                            }
                        }
                    }
                    std::sort(selected.begin(), selected.end());
                    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
                    if (selected.size() > kParallaxMaxTrainImgs) {
                        std::vector<size_t> trimmed;
                        trimmed.reserve(kParallaxMaxTrainImgs);
                        for (size_t k = 0; k < kParallaxMaxTrainImgs; ++k) {
                            const size_t pos = (k * (selected.size() - 1)) / (kParallaxMaxTrainImgs - 1);
                            trimmed.push_back(selected[pos]);
                        }
                        return trimmed;
                    }
                    return selected;
                }
            }
            const size_t stride = std::max<size_t>(1, total / kParallaxMaxTrainImgs);
            std::vector<size_t> selected;
            selected.reserve(std::min(total, kParallaxMaxTrainImgs + 1));
            for (size_t i = 0; i < total; i += stride)
                selected.push_back(i);
            return selected;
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
                    contiguous = m.contiguous();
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
                    fg_bwd_contiguous = fg.contiguous();
                    fg_bwd_contiguous.sync_to_stream(stream);
                    result.sky_fg_bwd_mask = fg_bwd_contiguous.ptr<uint8_t>();
                }
            }
            return result;
        }

        [[nodiscard]] Tensor contiguous_on(const Tensor& tensor, const cudaStream_t stream) {
            Tensor result = tensor.contiguous();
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

    ParallaxFitSummary BackgroundSH::fit_parallax_prior_from_views(
        const std::vector<ParallaxViewInput>& views, const bool retain_mv_thumbs) {
        clear_multiview_thumbs();
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<glm::dvec3> centers;
        glm::dvec3 sum_up(0.0);
        glm::dvec3 sum_fwd(0.0);
        std::array<std::array<double, 3>, 3> fwd_scatter{{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}};
        auto horizontal = fwd_scatter;
        size_t valid_views = 0;
        for (const auto& v : views) {
            if (v.width <= 0 || v.height <= 0 || v.rgb_hwc.size() < static_cast<size_t>(v.width * v.height * 3))
                continue;
            centers.emplace_back(v.cam_center[0], v.cam_center[1], v.cam_center[2]);
            glm::dvec3 cam_up(-v.rotation_w2c[3], -v.rotation_w2c[4], -v.rotation_w2c[5]);
            if (const double n = glm::length(cam_up); n > 1e-8 && std::isfinite(n))
                sum_up += cam_up / n;
            glm::dvec3 cam_fwd(v.rotation_w2c[6], v.rotation_w2c[7], v.rotation_w2c[8]);
            if (const double n = glm::length(cam_fwd); n > 1e-8 && std::isfinite(n)) {
                cam_fwd /= n;
                sum_fwd += cam_fwd;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        fwd_scatter[r][c] += cam_fwd[r] * cam_fwd[c];
            }
            // With small roll, each image right axis constrains gravity to a plane.
            // Solve the least squares intersection, independent of the distribution of pitch.
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    horizontal[r][c] += v.rotation_w2c[r] * v.rotation_w2c[c];
            ++valid_views;
        }

        double r_orb = 0.0;
        if (!centers.empty()) {
            glm::dvec3 centroid(0.0);
            for (const auto& c : centers)
                centroid += c;
            centroid /= static_cast<double>(centers.size());
            for (const auto& c : centers)
                r_orb = std::max(r_orb, glm::length(c - centroid));
        }

        const auto selected = select_parallax_indices(views.size());
        std::vector<float> radial_limits(views.size(), 0.0f);
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& v = views[i];
            if (v.native_lens_domain) {
                radial_limits[i] = v.fisheye_radial_limit;
            } else if ((v.model == sky::kModelFisheye || v.model == sky::kModelThinPrismFisheye) &&
                       v.num_distortion > 0) {
                radial_limits[i] = v.fisheye_radial_limit > 0.0f
                                       ? v.fisheye_radial_limit
                                       : static_cast<float>(lfs::core::fisheye_radial_limit(v.distortion.data()));
            }
        }
        const auto evaluate_frame = [&](const UpFrame& candidate_frame) {
            std::vector<CameraBinSummary> summaries(selected.size());
            for (size_t idx = 0; idx < selected.size(); ++idx) {
                const size_t view_idx = selected[idx];
                const auto& v = views[view_idx];
                if (v.width <= 0 || v.height <= 0 || v.rgb_hwc.size() < static_cast<size_t>(v.width * v.height * 3))
                    continue;
                LFS_ASSERT_MSG(v.valid.empty() || v.valid.size() == static_cast<size_t>(v.width * v.height),
                               "parallax view validity must hold one byte per pixel");
                summaries[idx] = bin_single_view(
                    v.rotation_w2c, {v.cam_center[0], v.cam_center[1], v.cam_center[2]},
                    v.fx, v.fy, v.cx, v.cy, v.model, v.distortion.data(), v.num_distortion,
                    radial_limits[view_idx], v.width, v.height, v.rgb_hwc.data(),
                    v.valid.empty() ? nullptr : v.valid.data(), candidate_frame);
            }
            return solve_parallax_bins(summaries, candidate_frame, r_orb, degree_);
        };

        const double up_coherence = valid_views > 0 ? glm::length(sum_up) / static_cast<double>(valid_views) : 0.0;
        UpFrame frame{};
        ParallaxFitSolveResult solved{};
        if (valid_views > 0 && up_coherence >= kMinCameraUpCoherence) {
            frame = build_up_frame(sum_up);
            for (auto& row : horizontal)
                for (auto& x : row)
                    x /= static_cast<double>(valid_views);
            const auto largest = dominant_symmetric_axis(horizontal).second;
            for (auto& row : horizontal)
                for (auto& x : row)
                    x = -x;
            auto [normal, neg_smallest] = dominant_symmetric_axis(horizontal);
            // Require a well conditioned fan of horizontal axes and small roll residual.
            if (largest < 0.95 && -neg_smallest < 0.0025 && std::abs(glm::dot(normal, frame.u)) > 0.9)
                frame = build_up_frame(glm::dot(normal, frame.u) < 0.0 ? -normal : normal);
            solved = evaluate_frame(frame);
        } else {
            const glm::dvec3 default_up(kDefaultUpAxis[0], kDefaultUpAxis[1], kDefaultUpAxis[2]);
            glm::dvec3 axis = default_up;
            if (valid_views > 0) {
                const double inv_n = 1.0 / static_cast<double>(valid_views);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        fwd_scatter[r][c] *= inv_n;
                const auto [opt_axis, opt_lambda] = dominant_symmetric_axis(fwd_scatter);
                if (opt_lambda >= kMinOpticalAxisDominance &&
                    std::abs(glm::dot(opt_axis, default_up)) < kLeveledUpAlignmentCos) {
                    axis = opt_axis;
                }
                const double fwd_coherence = glm::length(sum_fwd) * inv_n;
                if (fwd_coherence > kMinOneSidedForwardCoherence) {
                    if (glm::dot(axis, sum_fwd) > 0.0)
                        axis = -axis;
                } else {
                    const double d_def = glm::dot(axis, default_up);
                    if (d_def < -1e-6 || (std::abs(d_def) <= 1e-6 && axis.z < 0.0))
                        axis = -axis;
                }
            }

            const UpFrame frame_pos = build_up_frame(axis);
            auto solved_pos = evaluate_frame(frame_pos);
            const UpFrame frame_neg = build_up_frame(-axis);
            auto solved_neg = evaluate_frame(frame_neg);
            if (is_better_sky_fit(solved_neg.summary, solved_pos.summary)) {
                frame = frame_neg;
                solved = std::move(solved_neg);
            } else {
                frame = frame_pos;
                solved = std::move(solved_pos);
            }
        }

        up_axis_ = {static_cast<float>(frame.u.x), static_cast<float>(frame.u.y), static_cast<float>(frame.u.z)};
        y_sphere_ = build_sphere_floor_basis(degree_, up_axis_);

        const auto k = static_cast<size_t>(num_coeffs());
        std::vector<float> full_values(3 * k * 3, 0.0f);
        std::copy(solved.coeffs.begin(), solved.coeffs.end(), full_values.begin());
        values_ = Tensor::from_vector(full_values, {3, k, 3}, Device::CUDA);
        c_init_ = Tensor::from_vector(solved.coeffs, {k, 3}, Device::CUDA);
        grad_.zero_();
        step_ = 0;
        closed_black_ = is_closed_black_state(full_values.data(), full_values.size(),
                                              solved.coeffs.data(), solved.coeffs.size(), num_coeffs());
        sky_frame_e1_ = {static_cast<float>(frame.e1.x), static_cast<float>(frame.e1.y), static_cast<float>(frame.e1.z)};
        sky_frame_e2_ = {static_cast<float>(frame.e2.x), static_cast<float>(frame.e2.y), static_cast<float>(frame.e2.z)};
        sky_frame_u_ = {static_cast<float>(frame.u.x), static_cast<float>(frame.u.y), static_cast<float>(frame.u.z)};
        if (!closed_black_ && solved.p_sky_grid.size() == static_cast<size_t>(kParallaxBins) &&
            solved.rgb_sky_grid.size() == static_cast<size_t>(kParallaxBins * 3)) {
            sky_prior_p_cpu_ = solved.p_sky_grid;
            sky_prior_rgb_cpu_ = solved.rgb_sky_grid;
            sky_prior_p_ = Tensor::from_vector(
                solved.p_sky_grid, {static_cast<size_t>(kParallaxElBins), static_cast<size_t>(kParallaxAzBins)}, Device::CUDA);
            sky_prior_rgb_ = Tensor::from_vector(
                solved.rgb_sky_grid, {static_cast<size_t>(kParallaxElBins), static_cast<size_t>(kParallaxAzBins), 3}, Device::CUDA);
        } else {
            sky_prior_p_cpu_.clear();
            sky_prior_rgb_cpu_.clear();
            sky_prior_p_ = {};
            sky_prior_rgb_ = {};
        }

        clear_multiview_thumbs();
        if (retain_mv_thumbs && !closed_black_) {
            populate_multiview_thumbs(views);
        }

        const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        LOG_INFO("Sky parallax prior: {} views, up=({:.3f},{:.3f},{:.3f}), s1={} ({:.2f}%), s2={} ({:.1f}%), closed={}, narrow={}, elapsed={:.0f}ms",
                 solved.summary.views_used, up_axis_[0], up_axis_[1], up_axis_[2], solved.summary.stage1_bins,
                 solved.summary.stage1_sky_fraction * 100.0f, solved.summary.stage2_bins,
                 solved.summary.stage2_sky_fraction * 100.0f, solved.summary.closed_scene,
                 solved.summary.narrow_sky, elapsed_ms);
        return solved.summary;
    }

    namespace {
        template <typename Body>
        void parallel_for(const size_t count, const Body& body) {
            const size_t num_workers =
                std::min<size_t>(4, std::max<size_t>(1, std::min<size_t>(count, std::thread::hardware_concurrency())));
            std::atomic<size_t> next{0};
            const auto worker = [&] {
                for (size_t i = next++; i < count; i = next++)
                    body(i);
            };
            if (num_workers <= 1) {
                worker();
                return;
            }
            std::vector<std::thread> threads;
            threads.reserve(num_workers);
            for (size_t t = 0; t < num_workers; ++t)
                threads.emplace_back(worker);
            for (auto& t : threads)
                t.join();
        }

        // A preview pixel is kept only when no ignored mask pixel lies under a full-resolution pixel it reads.
        std::vector<uint8_t> kept_preview_pixels(const lfs::core::Tensor& mask, const lfs::core::PreviewFootprint& footprint,
                                                 const SourceMaskPolicy& masks) {
            const int mask_height = static_cast<int>(mask.shape()[0]);
            const int mask_width = static_cast<int>(mask.shape()[1]);
            const float* values = mask.ptr<float>();
            // The mask spans the image at its own resolution.
            const auto mask_range = [](const std::array<int, 2>& range, const int source, const int size) {
                const auto first = static_cast<int>(static_cast<int64_t>(range[0]) * size / source);
                const auto end = static_cast<int>((static_cast<int64_t>(range[1] + 1) * size + source - 1) / source);
                return std::array<int, 2>{first, std::min(end, size) - 1};
            };
            const size_t width = footprint.columns.size();
            const size_t height = footprint.rows.size();
            std::vector<std::array<int, 2>> mask_columns(width);
            for (size_t x = 0; x < width; ++x)
                mask_columns[x] = mask_range(footprint.columns[x], footprint.source_width, mask_width);

            // ignored_under[row * width + x]: mask row `row` holds an ignored pixel under preview column x.
            std::vector<uint8_t> ignored_under(static_cast<size_t>(mask_height) * width);
            std::vector<int> ignored_before(static_cast<size_t>(mask_width) + 1, 0);
            for (int row = 0; row < mask_height; ++row) {
                const float* row_values = values + static_cast<size_t>(row) * static_cast<size_t>(mask_width);
                for (int x = 0; x < mask_width; ++x) {
                    const float value = masks.invert ? 1.0f - row_values[x] : row_values[x];
                    ignored_before[static_cast<size_t>(x) + 1] =
                        ignored_before[static_cast<size_t>(x)] + (value < masks.ignored_below ? 1 : 0);
                }
                for (size_t x = 0; x < width; ++x)
                    ignored_under[static_cast<size_t>(row) * width + x] =
                        ignored_before[static_cast<size_t>(mask_columns[x][1]) + 1] >
                        ignored_before[static_cast<size_t>(mask_columns[x][0])];
            }

            std::vector<uint8_t> kept(width * height, 1u);
            for (size_t y = 0; y < height; ++y) {
                const auto [first, last] = mask_range(footprint.rows[y], footprint.source_height, mask_height);
                for (int row = first; row <= last; ++row)
                    for (size_t x = 0; x < width; ++x)
                        if (ignored_under[static_cast<size_t>(row) * width + x])
                            kept[y * width + x] = 0u;
            }
            return kept;
        }
    } // namespace

    std::vector<ParallaxViewInput> BackgroundSH::decode_parallax_views(
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras, const SourceMaskPolicy& masks) const {
        struct CameraJob {
            std::filesystem::path image_path;
            lfs::core::Tensor memory_mask;
            std::filesystem::path mask_path;
            std::vector<std::filesystem::path> extra_mask_paths;
            bool alpha_mask = false;
            std::array<double, 9> r_w2c{};
            glm::dvec3 cam_center{0.0};
            double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
            int ref_width = 0, ref_height = 0, model = 0;
            bool has_distortion = false;
            std::array<float, 12> distortion{};
            int num_distortion = 0;
            float fisheye_radial_limit = 0.0f;
            bool native_lens_domain = false;
            bool has_rolling_shutter = false;
            bool rs_thumbnail_safe = false;
            int photograph_uid = -1;
            int camera_id = -1;
            std::vector<ParallaxThumbnailFace> thumbnail_faces;
        };

        double cam_min[3] = {1e30, 1e30, 1e30};
        double cam_max[3] = {-1e30, -1e30, -1e30};
        int cam_bounds_n = 0;
        for (const auto& cam : cameras) {
            if (!cam || !cam->R().is_valid() || !cam->T().is_valid())
                continue;
            const auto r_v = cam->R().cpu().contiguous().to_vector();
            const auto t_v = cam->T().cpu().contiguous().to_vector();
            if (r_v.size() != 9 || t_v.size() != 3)
                continue;
            for (int a = 0; a < 3; ++a) {
                const double c = -(static_cast<double>(r_v[a]) * static_cast<double>(t_v[0]) +
                                   static_cast<double>(r_v[3 + a]) * static_cast<double>(t_v[1]) +
                                   static_cast<double>(r_v[6 + a]) * static_cast<double>(t_v[2]));
                if (std::isfinite(c)) {
                    cam_min[a] = std::min(cam_min[a], c);
                    cam_max[a] = std::max(cam_max[a], c);
                }
            }
            ++cam_bounds_n;
        }
        double thumb_trans_limit = 0.002;
        if (cam_bounds_n >= 2) {
            const double dx = cam_max[0] - cam_min[0];
            const double dy = cam_max[1] - cam_min[1];
            const double dz = cam_max[2] - cam_min[2];
            const double extent = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (std::isfinite(extent) && extent > 0.0)
                thumb_trans_limit = std::clamp(0.0015 * extent, 1e-4, 0.025);
        }
        auto rolling_shutter_thumbnail_safe = [&](const lfs::core::Camera& cam) noexcept -> bool {
            if (!cam.has_rolling_shutter())
                return true;
            const auto& rs = cam.rolling_shutter();
            const auto rel_motion = [](const std::array<float, 16>& m) -> std::pair<double, double> {
                const double tr = static_cast<double>(m[0]) + static_cast<double>(m[5]) + static_cast<double>(m[10]);
                const double cos_a = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
                const double ang = std::acos(cos_a);
                const double tx = static_cast<double>(m[3]);
                const double ty = static_cast<double>(m[7]);
                const double tz = static_cast<double>(m[11]);
                return {ang, std::sqrt(tx * tx + ty * ty + tz * tz)};
            };
            const auto [ang_s, trans_s] = rel_motion(rs.start_rel);
            const auto [ang_e, trans_e] = rel_motion(rs.end_rel);
            double max_ang = std::max(ang_s, ang_e);
            double max_trans = std::max(trans_s, trans_e);
            if (rs.readout_seconds > 0.0f) {
                const double half_dt = 0.5 * static_cast<double>(rs.readout_seconds);
                const double w_norm = std::sqrt(
                    static_cast<double>(rs.omega_camera[0]) * static_cast<double>(rs.omega_camera[0]) +
                    static_cast<double>(rs.omega_camera[1]) * static_cast<double>(rs.omega_camera[1]) +
                    static_cast<double>(rs.omega_camera[2]) * static_cast<double>(rs.omega_camera[2]));
                const double v_norm = std::sqrt(
                    static_cast<double>(rs.velocity_camera[0]) * static_cast<double>(rs.velocity_camera[0]) +
                    static_cast<double>(rs.velocity_camera[1]) * static_cast<double>(rs.velocity_camera[1]) +
                    static_cast<double>(rs.velocity_camera[2]) * static_cast<double>(rs.velocity_camera[2]));
                max_ang = std::max(max_ang, w_norm * half_dt);
                max_trans = std::max(max_trans, v_norm * half_dt);
            }
            // At 96x96 90-deg thumbnail scale (f=48 px), 0.006 rad is <= 0.29 px rotational skew
            // and thumb_trans_limit bounds translational parallax relative to capture spatial extent.
            return std::isfinite(max_ang) && std::isfinite(max_trans) &&
                   max_ang <= 0.006 && max_trans <= thumb_trans_limit;
        };

        std::unordered_map<int, size_t> split_job_by_photograph;
        std::vector<std::pair<std::array<float, 12>, float>> radial_limit_by_calibration;
        std::vector<CameraJob> jobs;
        jobs.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (!cam || !cam->has_image() || cam->image_path().empty() || !lfs::core::native_fs::exists(cam->image_path()))
                continue;
            const bool has_undistort_src = cam->is_undistort_prepared() &&
                                           cam->undistort_params().src_width > 0 &&
                                           cam->undistort_params().src_height > 0;
            const bool is_split_view = has_undistort_src && lfs::core::is_view(cam->undistort_params());

            const auto r_vec = cam->R().cpu().contiguous().to_vector();
            const auto t_vec = cam->T().cpu().contiguous().to_vector();
            if (r_vec.size() != 9 || t_vec.size() != 3)
                continue;

            std::array<double, 9> r_view{};
            for (size_t i = 0; i < 9; ++i)
                r_view[i] = static_cast<double>(r_vec[i]);

            CameraJob job{.image_path = cam->image_path()};
            if (masks.ignored_below > 0.0f) {
                job.memory_mask = cam->raw_mask_tensor();
                if (job.memory_mask.is_valid()) {
                    job.extra_mask_paths = cam->extra_mask_paths();
                } else if (cam->has_mask()) {
                    const auto all_masks = cam->all_mask_paths();
                    if (!all_masks.empty()) {
                        job.mask_path = all_masks.front();
                        if (all_masks.size() > 1)
                            job.extra_mask_paths.assign(all_masks.begin() + 1, all_masks.end());
                    }
                }
                job.alpha_mask = !job.memory_mask.is_valid() && job.mask_path.empty() && masks.use_alpha &&
                                 cam->has_alpha();
            }
            job.photograph_uid = cam->photograph_uid();
            job.camera_id = cam->camera_id();
            job.has_rolling_shutter = cam->has_rolling_shutter();
            job.rs_thumbnail_safe = rolling_shutter_thumbnail_safe(*cam);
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
                job.has_distortion = true;
                job.num_distortion = std::clamp(up.num_distortion, 0, 12);
                std::copy_n(up.distortion, job.num_distortion, job.distortion.begin());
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
                job.has_distortion = cam->has_distortion();
                job.num_distortion = lfs::core::packCameraDistortionFromTensors(
                    cam->camera_model_type(), cam->radial_distortion(), cam->tangential_distortion(),
                    job.distortion);
                job.r_w2c = r_view;
                if (!gut_lens_domain_ && renders_through_calibrated_lens(*cam)) {
                    const auto lens = resolve_fastgs_lens(*cam);
                    if (!lens)
                        continue;
                    std::copy(std::begin(lens->distortion), std::end(lens->distortion), job.distortion.begin());
                    job.num_distortion = lens->num_distortion;
                    job.fisheye_radial_limit = lens->domain_limit;
                    job.native_lens_domain = true;
                }
            }
            if ((job.model == sky::kModelFisheye || job.model == sky::kModelThinPrismFisheye) &&
                !job.native_lens_domain) {
                auto cached = std::find_if(radial_limit_by_calibration.begin(), radial_limit_by_calibration.end(),
                                           [&](const auto& entry) { return entry.first == job.distortion; });
                if (cached == radial_limit_by_calibration.end()) {
                    cached = radial_limit_by_calibration.emplace(
                        radial_limit_by_calibration.end(), job.distortion,
                        static_cast<float>(lfs::core::fisheye_radial_limit(job.distortion.data())));
                }
                job.fisheye_radial_limit = cached->second;
            }

            if (is_split_view) {
                const auto& up = cam->undistort_params();
                ParallaxThumbnailFace face{};
                face.rotation_w2c = r_view;
                face.cam_center = {job.cam_center.x, job.cam_center.y, job.cam_center.z};
                std::copy(std::begin(up.view_rotation), std::end(up.view_rotation),
                          face.source_from_face.begin());
                face.fx = up.dst_fx;
                face.fy = up.dst_fy;
                face.cx = up.dst_cx;
                face.cy = up.dst_cy;
                face.width = up.dst_width;
                face.height = up.dst_height;

                const auto [it, inserted] =
                    split_job_by_photograph.emplace(job.photograph_uid, jobs.size());
                if (inserted)
                    jobs.push_back(std::move(job));
                else {
                    jobs[it->second].has_rolling_shutter =
                        jobs[it->second].has_rolling_shutter || job.has_rolling_shutter;
                    jobs[it->second].rs_thumbnail_safe =
                        jobs[it->second].rs_thumbnail_safe && job.rs_thumbnail_safe;
                }
                jobs[it->second].thumbnail_faces.push_back(std::move(face));
            } else {
                jobs.push_back(std::move(job));
            }
        }

        std::vector<int> job_camera_ids;
        job_camera_ids.reserve(jobs.size());
        for (const auto& job : jobs)
            job_camera_ids.push_back(job.camera_id);
        const auto selected = select_parallax_indices(jobs.size(), job_camera_ids);
        std::vector<ParallaxViewInput> decoded(selected.size());
        std::vector<size_t> footprint_of_slot;
        size_t masked_slots = 0;
        if (masks.ignored_below > 0.0f || !masks.aperture_circles.empty()) {
            for (const size_t idx : selected) {
                const auto& job = jobs[idx];
                const bool has_circle = masks.aperture_circles.contains(job.camera_id);
                if (job.memory_mask.is_valid() || !job.mask_path.empty() || job.alpha_mask || has_circle)
                    ++masked_slots;
            }
            if (masked_slots > 0) {
                footprint_of_slot.assign(selected.size(), selected.size());
                size_t next_fp = 0;
                for (size_t slot = 0; slot < selected.size(); ++slot) {
                    const auto& job = jobs[selected[slot]];
                    const bool has_circle = masks.aperture_circles.contains(job.camera_id);
                    if (job.memory_mask.is_valid() || !job.mask_path.empty() || job.alpha_mask || has_circle)
                        footprint_of_slot[slot] = next_fp++;
                }
            }
        }
        std::vector<lfs::core::PreviewFootprint> footprints(masked_slots);
        parallel_for(selected.size(), [&](const size_t slot) {
            constexpr float kInv255 = 1.0f / 255.0f;
            const auto& job = jobs[selected[slot]];
            lfs::core::PreviewFootprint* slot_fp =
                (!footprint_of_slot.empty() && footprint_of_slot[slot] < footprints.size())
                    ? &footprints[footprint_of_slot[slot]]
                    : nullptr;
            try {
                auto [raw_u8, w, h, ch] = lfs::core::load_image_dct_preview(
                    job.image_path, kParallaxMaxWidth, slot_fp);
                if (!raw_u8 || w <= 0 || h <= 0 || ch < 3) {
                    if (raw_u8)
                        lfs::core::free_image(raw_u8);
                    return;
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
                out.has_distortion = job.has_distortion;
                out.width = w;
                out.height = h;
                out.rgb_hwc.resize(n_elems);
                for (size_t i = 0; i < n_elems; ++i)
                    out.rgb_hwc[i] = static_cast<float>(raw_u8[i]) * kInv255;
                out.distortion = job.distortion;
                out.num_distortion = job.num_distortion;
                out.fisheye_radial_limit = job.fisheye_radial_limit;
                out.native_lens_domain = job.native_lens_domain;
                out.has_rolling_shutter = job.has_rolling_shutter;
                out.rs_thumbnail_safe = job.rs_thumbnail_safe;
                out.photograph_uid = job.photograph_uid;
                out.thumbnail_faces = job.thumbnail_faces;
                lfs::core::free_image(raw_u8);
            } catch (const std::exception& e) {
                LOG_DEBUG("Sky parallax prior: skipping '{}': {}", lfs::core::path_to_utf8(job.image_path), e.what());
            }
        });
        const auto apply_aperture_circles = [&]() {
            if (masks.aperture_circles.empty())
                return;
            for (size_t slot = 0; slot < selected.size(); ++slot) {
                auto& view = decoded[slot];
                if (view.width <= 0 || view.height <= 0)
                    continue;
                const auto it = masks.aperture_circles.find(jobs[selected[slot]].camera_id);
                if (it == masks.aperture_circles.end())
                    continue;
                const auto [cx_n, cy_n, r_n] = it->second;
                if (!(r_n > 0.0f))
                    continue;
                const size_t n_px = static_cast<size_t>(view.width) * static_cast<size_t>(view.height);
                if (view.valid.size() != n_px)
                    view.valid.assign(n_px, uint8_t{1});
                const lfs::core::PreviewFootprint* fp =
                    (!footprint_of_slot.empty() && footprint_of_slot[slot] < footprints.size() &&
                     footprints[footprint_of_slot[slot]].source_width > 0 &&
                     footprints[footprint_of_slot[slot]].source_height > 0 &&
                     static_cast<int>(footprints[footprint_of_slot[slot]].columns.size()) == view.width &&
                     static_cast<int>(footprints[footprint_of_slot[slot]].rows.size()) == view.height)
                        ? &footprints[footprint_of_slot[slot]]
                        : nullptr;
                if (fp) {
                    // Reject any preview pixel whose full-resolution source footprint crosses the aperture boundary.
                    const double cx_src = static_cast<double>(cx_n) * static_cast<double>(fp->source_width);
                    const double cy_src = static_cast<double>(cy_n) * static_cast<double>(fp->source_height);
                    const double r_src =
                        static_cast<double>(r_n) * static_cast<double>(std::min(fp->source_width, fp->source_height));
                    const double r2 = r_src * r_src;
                    for (int y = 0; y < view.height; ++y) {
                        const auto [ry0, ry1] = fp->rows[static_cast<size_t>(y)];
                        const double dy0 = static_cast<double>(ry0) - cy_src;
                        const double dy1 = static_cast<double>(ry1 + 1) - cy_src;
                        const double dy_max2 = std::max(dy0 * dy0, dy1 * dy1);
                        uint8_t* row = view.valid.data() + static_cast<size_t>(y) * static_cast<size_t>(view.width);
                        for (int x = 0; x < view.width; ++x) {
                            const auto [rx0, rx1] = fp->columns[static_cast<size_t>(x)];
                            const double dx0 = static_cast<double>(rx0) - cx_src;
                            const double dx1 = static_cast<double>(rx1 + 1) - cx_src;
                            const double dx_max2 = std::max(dx0 * dx0, dx1 * dx1);
                            if (dx_max2 + dy_max2 > r2)
                                row[x] = 0;
                        }
                    }
                } else {
                    const double cx_px = static_cast<double>(cx_n) * static_cast<double>(view.width);
                    const double cy_px = static_cast<double>(cy_n) * static_cast<double>(view.height);
                    const double r_px = static_cast<double>(r_n) * static_cast<double>(std::min(view.width, view.height));
                    const double r2 = r_px * r_px;
                    for (int y = 0; y < view.height; ++y) {
                        const double dy0 = static_cast<double>(y) - cy_px;
                        const double dy1 = static_cast<double>(y + 1) - cy_px;
                        const double dy_max2 = std::max(dy0 * dy0, dy1 * dy1);
                        uint8_t* row = view.valid.data() + static_cast<size_t>(y) * static_cast<size_t>(view.width);
                        for (int x = 0; x < view.width; ++x) {
                            const double dx0 = static_cast<double>(x) - cx_px;
                            const double dx1 = static_cast<double>(x + 1) - cx_px;
                            const double dx_max2 = std::max(dx0 * dx0, dx1 * dx1);
                            if (dx_max2 + dy_max2 > r2)
                                row[x] = 0;
                        }
                    }
                }
            }
        };
        if (!(masks.ignored_below > 0.0f)) {
            apply_aperture_circles();
            return decoded;
        }

        std::unordered_map<std::string, std::vector<size_t>> slots_by_mask;
        for (size_t slot = 0; slot < selected.size(); ++slot) {
            const auto& job = jobs[selected[slot]];
            if (decoded[slot].width <= 0)
                continue;
            std::string mask_key;
            if (job.memory_mask.is_valid())
                mask_key = std::format("memory:{}", job.memory_mask.data_ptr());
            else if (!job.mask_path.empty())
                mask_key = "file:" + lfs::core::path_to_utf8(job.mask_path);
            else if (job.alpha_mask)
                mask_key = "alpha:" + lfs::core::path_to_utf8(job.image_path);
            if (!mask_key.empty()) {
                for (const auto& extra : job.extra_mask_paths)
                    mask_key += "|extra:" + lfs::core::path_to_utf8(extra);
                slots_by_mask[std::move(mask_key)].push_back(slot);
            }
        }
        std::vector<const std::vector<size_t>*> mask_groups;
        mask_groups.reserve(slots_by_mask.size());
        for (const auto& [source, slots] : slots_by_mask)
            mask_groups.push_back(&slots);
        parallel_for(mask_groups.size(), [&](const size_t group) {
            const auto& slots = *mask_groups[group];
            const auto& job = jobs[selected[slots.front()]];
            try {
                lfs::core::Tensor mask;
                if (job.memory_mask.is_valid()) {
                    mask = job.memory_mask.as_device(lfs::core::Device::CUDA).contiguous();
                    mask = mask.dtype() == lfs::core::DataType::UInt8 ? lfs::core::cuda::normalize_mask_bytes(mask)
                                                                      : mask.as_dtype(lfs::core::DataType::Float32);
                } else if (!job.mask_path.empty()) {
                    mask = lfs::io::load_mask_image_cpu_decoded(job.mask_path, lfs::io::LoadParams{});
                } else {
                    mask = lfs::io::load_rgba_image_cpu_decoded(job.image_path, 1, 0).slice(0, 3, 4);
                }
                if (mask.ndim() == 3 && mask.shape()[0] == 1)
                    mask = mask.squeeze(0);
                else if (mask.ndim() == 3 && mask.shape()[2] == 1)
                    mask = mask.squeeze(2);
                if (mask.ndim() != 2 || mask.numel() == 0)
                    throw std::runtime_error("mask is not a single-channel image");
                for (const auto& extra_path : job.extra_mask_paths) {
                    auto extra = lfs::io::load_mask_image_cpu_decoded(extra_path, lfs::io::LoadParams{});
                    if (extra.ndim() == 3 && extra.shape()[0] == 1)
                        extra = extra.squeeze(0);
                    else if (extra.ndim() == 3 && extra.shape()[2] == 1)
                        extra = extra.squeeze(2);
                    if (extra.ndim() != 2 || extra.numel() == 0)
                        throw std::runtime_error("extra camera mask is not a single-channel image");
                    if (extra.shape()[0] != mask.shape()[0] || extra.shape()[1] != mask.shape()[1]) {
                        extra = lfs::core::lanczos_resize_grayscale(
                            extra, static_cast<int>(mask.shape()[0]), static_cast<int>(mask.shape()[1]),
                            2, nullptr, false, lfs::core::MaskSampling::Continuous);
                    }
                    mask = masks.invert ? mask.maximum(extra) : mask.minimum(extra);
                }
                mask = mask.cpu().contiguous();
                std::vector<uint8_t> kept;
                const lfs::core::PreviewFootprint* kept_footprint = nullptr;
                for (const size_t slot : slots) {
                    auto& view = decoded[slot];
                    const auto& footprint = footprints[footprint_of_slot[slot]];
                    LFS_ASSERT_MSG(footprint.columns.size() == static_cast<size_t>(view.width) &&
                                       footprint.rows.size() == static_cast<size_t>(view.height),
                                   "a masked preview needs the footprint of every pixel");
                    if (!kept_footprint || footprint != *kept_footprint) {
                        kept = kept_preview_pixels(mask, footprint, masks);
                        kept_footprint = &footprint;
                    }
                    view.valid = kept;
                }
            } catch (const std::exception& e) {
                LOG_WARN("Sky parallax prior: skipping {} view(s) of '{}', their mask failed to load: {}",
                         slots.size(), lfs::core::path_to_utf8(job.image_path), e.what());
                for (const size_t slot : slots)
                    decoded[slot] = {};
            }
        });
        apply_aperture_circles();
        return decoded;
    }

    namespace {
        size_t reject_unresolved_seeds(const lfs::core::Tensor& means, lfs::core::Tensor& opacity_raw,
                                       const float radius) {
            if (!(radius > 0.0f) || !means.is_valid())
                return 0;
            LFS_ASSERT_MSG(means.ndim() == 2 && means.shape()[1] == 3 &&
                               means.device() == lfs::core::Device::CUDA &&
                               means.dtype() == lfs::core::DataType::Float32,
                           "unresolved seed means must be CUDA Float32 [N, 3]");
            if (means.shape()[0] == 0)
                return 0;
            LFS_ASSERT_MSG(opacity_raw.is_valid() && opacity_raw.dtype() == lfs::core::DataType::Float32 &&
                               opacity_raw.numel() == means.shape()[0],
                           "unresolved seed opacities must provide one Float32 value per point");
            const auto pts = means.contiguous();
            const size_t n = pts.shape()[0];
            auto spacing = lfs::core::Tensor::empty({n}, lfs::core::Device::CUDA);
            lfs::core::cuda::mean_knn_distances(pts, spacing);
            // Local-density scale-invariant outlier threshold: catch extreme floating
            // triangulation spikes (> 50x median 3-NN spacing) even on large walking captures
            // where the global capture radius exceeds every point's local spacing.
            float eff_radius = radius;
            if (n >= 64) {
                const auto sp_cpu = spacing.cpu().contiguous();
                std::vector<float> vals(sp_cpu.ptr<float>(), sp_cpu.ptr<float>() + n);
                const size_t mid = vals.size() / 2;
                std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
                const float med = vals[mid];
                if (std::isfinite(med) && med > 1e-6f) {
                    eff_radius = std::min(radius, std::max(0.25f * radius, 50.0f * med));
                }
            }
            const lfs::core::TensorShape flat_shape({n});
            const auto op_cuda = opacity_raw.reshape(flat_shape).as_device(lfs::core::Device::CUDA);
            const auto reject_mask = (spacing > eff_radius).logical_and(op_cuda > -10.0f);
            const size_t rejected = reject_mask.count_nonzero();
            if (rejected > 0) {
                if (opacity_raw.device() == lfs::core::Device::CUDA && opacity_raw.is_contiguous()) {
                    opacity_raw.reshape(flat_shape).masked_fill_(reject_mask, -10.0f);
                } else {
                    auto updated = op_cuda.masked_fill(reject_mask, -10.0f).reshape(opacity_raw.shape());
                    opacity_raw.copy_from(updated.as_device(opacity_raw.device()));
                }
            }
            return rejected;
        }

        struct ThumbnailCandidate {
            const ParallaxViewInput* source = nullptr;
            const ParallaxThumbnailFace* face = nullptr;
            int width = 0;
            int height = 0;
        };

        [[nodiscard]] uint32_t encode_photograph_uid(const int photograph_uid) {
            return photograph_uid >= 0 ? static_cast<uint32_t>(photograph_uid) + 1u : 0u;
        }

        [[nodiscard]] bool sample_preview_bilinear(
            const ParallaxViewInput& source, float x, const float y, std::array<float, 3>& rgb) {
            const bool wrap = source.model == sky::kModelEquirectangular;
            if (!std::isfinite(x) || !std::isfinite(y) || y < 0.0f || y > static_cast<float>(source.height - 1))
                return false;
            if (wrap) {
                const float width = static_cast<float>(source.width);
                x = std::fmod(x, width);
                if (x < 0.0f)
                    x += width;
                if (!(x < width))
                    x = 0.0f;
            } else if (x < 0.0f || x > static_cast<float>(source.width - 1)) {
                return false;
            }

            const int x0 = std::clamp(static_cast<int>(std::floor(x)), 0, source.width - 1);
            const int y0 = static_cast<int>(std::floor(y));
            const int x1 = wrap ? (x0 + 1) % source.width : std::min(x0 + 1, source.width - 1);
            const int y1 = std::min(y0 + 1, source.height - 1);
            const float tx = x - static_cast<float>(x0);
            const float ty = y - static_cast<float>(y0);
            const size_t row0 = static_cast<size_t>(y0) * static_cast<size_t>(source.width);
            const size_t row1 = static_cast<size_t>(y1) * static_cast<size_t>(source.width);
            const size_t i00 = (row0 + static_cast<size_t>(x0)) * 3u;
            const size_t i10 = (row0 + static_cast<size_t>(x1)) * 3u;
            const size_t i01 = (row1 + static_cast<size_t>(x0)) * 3u;
            const size_t i11 = (row1 + static_cast<size_t>(x1)) * 3u;
            if (!source.valid.empty() && !(source.valid[i00 / 3u] && source.valid[i10 / 3u] &&
                                           source.valid[i01 / 3u] && source.valid[i11 / 3u]))
                return false;
            for (int c = 0; c < 3; ++c) {
                const float top = std::lerp(source.rgb_hwc[i00 + static_cast<size_t>(c)],
                                            source.rgb_hwc[i10 + static_cast<size_t>(c)], tx);
                const float bottom = std::lerp(source.rgb_hwc[i01 + static_cast<size_t>(c)],
                                               source.rgb_hwc[i11 + static_cast<size_t>(c)], tx);
                rgb[static_cast<size_t>(c)] = std::lerp(top, bottom, ty);
            }
            return true;
        }

        void append_face_thumbnail(const ParallaxViewInput& source, const ParallaxThumbnailFace& face,
                                   const kernels::SfmThumbCamera& camera, std::vector<uint8_t>& rgba_blob) {
            lfs::core::UndistortParams params{};
            params.src_fx = static_cast<float>(source.fx);
            params.src_fy = static_cast<float>(source.fy);
            params.src_cx = static_cast<float>(source.cx);
            params.src_cy = static_cast<float>(source.cy);
            params.dst_fx = camera.fx;
            params.dst_fy = camera.fy;
            params.dst_cx = camera.cx;
            params.dst_cy = camera.cy;
            params.src_width = source.width;
            params.src_height = source.height;
            params.dst_width = camera.width;
            params.dst_height = camera.height;
            params.model_type = static_cast<lfs::core::CameraModelType>(source.model);
            params.num_distortion = std::clamp(source.num_distortion, 0, 12);
            std::copy_n(source.distortion.begin(), params.num_distortion, params.distortion);
            const bool fisheye = source.model == sky::kModelFisheye ||
                                 source.model == sky::kModelThinPrismFisheye;
            params.view = (source.model != sky::kModelPinhole);
            if (params.view)
                std::copy(face.source_from_face.begin(), face.source_from_face.end(), params.view_rotation);

            const float radial_limit = source.fisheye_radial_limit > 0.0f
                                           ? source.fisheye_radial_limit
                                           : (fisheye
                                                  ? static_cast<float>(lfs::core::fisheye_radial_limit(source.distortion.data()))
                                                  : 0.0f);
            const size_t base_offset = rgba_blob.size();
            const size_t pixels = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            constexpr size_t kChannels = kernels::kSfmThumbChannels;
            rgba_blob.resize(base_offset + pixels * kChannels, 0u);
            for (int y = 0; y < camera.height; ++y) {
                for (int x = 0; x < camera.width; ++x) {
                    const float nx = (static_cast<float>(x) + 0.5f - params.dst_cx) / params.dst_fx;
                    const float ny = (static_cast<float>(y) + 0.5f - params.dst_cy) / params.dst_fy;
                    if (fisheye) {
                        const auto* r = params.view_rotation;
                        const float3 direction{
                            r[0] * nx + r[1] * ny + r[2],
                            r[3] * nx + r[4] * ny + r[5],
                            r[6] * nx + r[7] * ny + r[8],
                        };
                        if (!(parent::density(params, direction, radial_limit) > 0.0f))
                            continue;
                    } else if (source.model == sky::kModelPinhole && source.native_lens_domain && radial_limit > 0.0f) {
                        float dx_out = 0.0f, dy_out = 0.0f, xx = 0.0f, xy = 0.0f, yy = 0.0f;
                        if (!(nx * nx + ny * ny < radial_limit * radial_limit) ||
                            !lfs::core::detail::opencv_lens(params.distortion, nx, ny, dx_out, dy_out, xx, xy, yy))
                            continue;
                    }
                    const float2 source_position = lfs::core::detail::source_position(
                        static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f, params);
                    std::array<float, 3> rgb{};
                    if (!sample_preview_bilinear(source, source_position.x, source_position.y, rgb))
                        continue;
                    const size_t texel =
                        base_offset +
                        (static_cast<size_t>(y) * static_cast<size_t>(camera.width) + static_cast<size_t>(x)) * kChannels;
                    for (int c = 0; c < 3; ++c) {
                        const float value = std::clamp(rgb[static_cast<size_t>(c)], 0.0f, 1.0f);
                        rgba_blob[texel + static_cast<size_t>(c)] = static_cast<uint8_t>(std::lround(value * 255.0f));
                    }
                    rgba_blob[texel + 3u] = kernels::kSfmThumbValid;
                }
            }
        }
    } // namespace

    void BackgroundSH::populate_multiview_thumbs(const std::vector<ParallaxViewInput>& views) {
        clear_multiview_thumbs();
        std::deque<ParallaxThumbnailFace> synthesized_faces;
        std::vector<ThumbnailCandidate> candidates;
        auto push_virtual_face = [&](const ParallaxViewInput& view,
                                     const std::array<float, 9>& source_from_face,
                                     const int width, const int height,
                                     const double fx, const double fy,
                                     const double cx, const double cy) {
            ParallaxThumbnailFace face{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double sum = 0.0;
                    for (int k = 0; k < 3; ++k)
                        sum += static_cast<double>(source_from_face[static_cast<size_t>(k * 3 + r)]) *
                               view.rotation_w2c[static_cast<size_t>(k * 3 + c)];
                    face.rotation_w2c[static_cast<size_t>(r * 3 + c)] = sum;
                }
            }
            face.cam_center = view.cam_center;
            face.source_from_face = source_from_face;
            face.fx = fx;
            face.fy = fy;
            face.cx = cx;
            face.cy = cy;
            face.width = width;
            face.height = height;
            synthesized_faces.push_back(face);
            candidates.push_back({.source = &view, .face = &synthesized_faces.back(), .width = width, .height = height});
        };
        for (const auto& view : views) {
            if (view.has_rolling_shutter && !view.rs_thumbnail_safe)
                continue;
            const bool valid_source = view.width > 0 && view.height > 0 && view.fx > 0.0 && view.fy > 0.0 &&
                                      view.rgb_hwc.size() >= static_cast<size_t>(view.width) *
                                                                 static_cast<size_t>(view.height) * 3u;
            if (!valid_source)
                continue;
            if (!view.thumbnail_faces.empty()) {
                for (const auto& face : view.thumbnail_faces) {
                    if (face.width <= 0 || face.height <= 0 || !(face.fx > 0.0) || !(face.fy > 0.0))
                        continue;
                    const auto [width, height] = lfs::core::resized_image_dimensions(
                        face.width, face.height, -1, kParallaxMaxWidth);
                    if (width >= 8 && height >= 8)
                        candidates.push_back({.source = &view, .face = &face, .width = width, .height = height});
                }
            } else if (view.model == sky::kModelPinhole && !view.has_distortion &&
                       view.width >= 8 && view.height >= 8) {
                candidates.push_back({.source = &view, .width = view.width, .height = view.height});
            } else if (view.model == sky::kModelPinhole && view.has_distortion &&
                       view.width >= 8 && view.height >= 8) {
                constexpr std::array<float, 9> kIdentity{1.0f, 0.0f, 0.0f,
                                                         0.0f, 1.0f, 0.0f,
                                                         0.0f, 0.0f, 1.0f};
                push_virtual_face(view, kIdentity, view.width, view.height,
                                  view.fx, view.fy, view.cx, view.cy);
            } else if ((view.model == sky::kModelFisheye || view.model == sky::kModelThinPrismFisheye) &&
                       view.width >= 16 && view.height >= 16) {
                // Synthesize 90-deg tangent pinhole faces so native fisheye lenses participate
                // identically in multi-view aperture verification without enlarging SfmThumbCamera.
                const int face_dim = std::clamp(std::min(view.width, view.height) / 2, 16, 96);
                const double half = 0.5 * static_cast<double>(face_dim);
                constexpr std::array<float, 9> kFwd{1.0f, 0.0f, 0.0f,
                                                    0.0f, 1.0f, 0.0f,
                                                    0.0f, 0.0f, 1.0f};
                push_virtual_face(view, kFwd, face_dim, face_dim, half, half, half, half);
                const bool wide_fov = !(view.fisheye_radial_limit > 0.0f && view.fisheye_radial_limit <= 0.95f);
                if (wide_fov) {
                    constexpr float kC60 = 0.5f;
                    constexpr float kS60 = 0.8660254037844386f;
                    const std::array<std::array<float, 9>, 4> kRing{{
                        // Yaw -60 deg (left), yaw +60 deg (right)
                        {kC60, 0.0f, -kS60, 0.0f, 1.0f, 0.0f, kS60, 0.0f, kC60},
                        {kC60, 0.0f, kS60, 0.0f, 1.0f, 0.0f, -kS60, 0.0f, kC60},
                        // Pitch +60 deg (up toward -Y), pitch -60 deg (down toward +Y)
                        {1.0f, 0.0f, 0.0f, 0.0f, kC60, -kS60, 0.0f, kS60, kC60},
                        {1.0f, 0.0f, 0.0f, 0.0f, kC60, kS60, 0.0f, -kS60, kC60},
                    }};
                    for (const auto& s2f : kRing)
                        push_virtual_face(view, s2f, face_dim, face_dim, half, half, half, half);
                }
            }
        }
        // Photographs are sampled whole, so every face orientation of a split photograph gets verified.
        constexpr size_t kMaxMvThumbs = static_cast<size_t>(kernels::kMaxSfmThumbCount);
        std::vector<std::pair<size_t, size_t>> photograph_ranges;
        for (size_t begin = 0; begin < candidates.size();) {
            size_t end = begin + 1;
            while (end < candidates.size() && candidates[end].source == candidates[begin].source)
                ++end;
            photograph_ranges.emplace_back(begin, end);
            begin = end;
        }
        const size_t n_photographs = photograph_ranges.size();
        const size_t n_photographs_keep =
            candidates.size() <= kMaxMvThumbs
                ? n_photographs
                : std::max<size_t>(1, (kMaxMvThumbs * n_photographs) / candidates.size());
        std::vector<ThumbnailCandidate> selected;
        selected.reserve(kMaxMvThumbs);
        for (size_t k = 0; k < n_photographs_keep; ++k) {
            const auto [begin, end] = photograph_ranges[(k * n_photographs) / n_photographs_keep];
            if (selected.size() + (end - begin) > kMaxMvThumbs)
                break;
            selected.insert(selected.end(), candidates.begin() + static_cast<std::ptrdiff_t>(begin),
                            candidates.begin() + static_cast<std::ptrdiff_t>(end));
        }
        if (selected.size() < 3)
            return;
        constexpr size_t kChannels = kernels::kSfmThumbChannels;
        std::vector<kernels::SfmThumbCamera> cam_meta;
        cam_meta.reserve(selected.size());
        std::vector<uint8_t> rgba_blob;
        size_t total_bytes = 0;
        for (const auto& candidate : selected) {
            const size_t bytes = static_cast<size_t>(candidate.width) *
                                 static_cast<size_t>(candidate.height) * kChannels;
            if (bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - total_bytes)
                return;
            total_bytes += bytes;
        }
        rgba_blob.reserve(total_bytes);
        std::unordered_set<uint32_t> photograph_ids;
        size_t unknown_photographs = 0;
        for (const auto& candidate : selected) {
            const auto& source = *candidate.source;
            kernels::SfmThumbCamera tc{};
            if (candidate.face) {
                const auto& face = *candidate.face;
                for (int r = 0; r < 9; ++r)
                    tc.r[r] = static_cast<float>(face.rotation_w2c[static_cast<size_t>(r)]);
                for (int c = 0; c < 3; ++c)
                    tc.c[c] = static_cast<float>(face.cam_center[static_cast<size_t>(c)]);
                const double scale_x = static_cast<double>(candidate.width) / static_cast<double>(face.width);
                const double scale_y = static_cast<double>(candidate.height) / static_cast<double>(face.height);
                tc.fx = static_cast<float>(face.fx * scale_x);
                tc.fy = static_cast<float>(face.fy * scale_y);
                tc.cx = static_cast<float>(face.cx * scale_x);
                tc.cy = static_cast<float>(face.cy * scale_y);
            } else {
                for (int r = 0; r < 9; ++r)
                    tc.r[r] = static_cast<float>(source.rotation_w2c[static_cast<size_t>(r)]);
                for (int c = 0; c < 3; ++c)
                    tc.c[c] = static_cast<float>(source.cam_center[static_cast<size_t>(c)]);
                tc.fx = static_cast<float>(source.fx);
                tc.fy = static_cast<float>(source.fy);
                tc.cx = static_cast<float>(source.cx);
                tc.cy = static_cast<float>(source.cy);
            }
            tc.width = candidate.width;
            tc.height = candidate.height;
            tc.rgb_offset = static_cast<uint32_t>(rgba_blob.size());
            tc.pad = encode_photograph_uid(source.photograph_uid);
            if (tc.pad != 0u)
                photograph_ids.insert(tc.pad);
            else
                ++unknown_photographs;
            cam_meta.push_back(tc);
            if (candidate.face) {
                append_face_thumbnail(source, *candidate.face, tc, rgba_blob);
            } else {
                const size_t pixels = static_cast<size_t>(source.width) * static_cast<size_t>(source.height);
                const size_t base_offset = rgba_blob.size();
                rgba_blob.resize(base_offset + pixels * kChannels);
                for (size_t p = 0; p < pixels; ++p) {
                    for (size_t c = 0; c < 3; ++c) {
                        const float value = std::clamp(source.rgb_hwc[p * 3u + c], 0.0f, 1.0f);
                        rgba_blob[base_offset + p * kChannels + c] = static_cast<uint8_t>(std::lround(value * 255.0f));
                    }
                    rgba_blob[base_offset + p * kChannels + 3u] =
                        source.valid.empty() || source.valid[p] ? kernels::kSfmThumbValid : uint8_t{0};
                }
            }
        }
        std::vector<int32_t> cam_words(cam_meta.size() * (sizeof(kernels::SfmThumbCamera) / sizeof(int32_t)));
        std::memcpy(cam_words.data(), cam_meta.data(), cam_meta.size() * sizeof(kernels::SfmThumbCamera));
        mv_thumb_cams_ = Tensor::from_vector(cam_words, {cam_words.size()}, Device::CUDA).contiguous();
        Tensor rgb_cpu = Tensor::empty({rgba_blob.size()}, Device::CPU, DataType::UInt8);
        std::memcpy(rgb_cpu.ptr<uint8_t>(), rgba_blob.data(), rgba_blob.size());
        mv_thumb_rgb_ = rgb_cpu.cuda().contiguous();
        mv_thumb_count_ = static_cast<int>(cam_meta.size());
        LOG_INFO("SfM multiview thumbnails: {} photographs, {} faces",
                 photograph_ids.size() + unknown_photographs, cam_meta.size());
    }

    void BackgroundSH::build_multiview_thumbs(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                              const SourceMaskPolicy& masks) {
        if (closed_black_) {
            clear_multiview_thumbs();
            return;
        }
        double mv_min[3] = {1e30, 1e30, 1e30};
        double mv_max[3] = {-1e30, -1e30, -1e30};
        int mv_bounds_n = 0;
        for (const auto& cam : cameras) {
            if (!cam || !cam->R().is_valid() || !cam->T().is_valid())
                continue;
            const auto r_v = cam->R().cpu().contiguous().to_vector();
            const auto t_v = cam->T().cpu().contiguous().to_vector();
            if (r_v.size() != 9 || t_v.size() != 3)
                continue;
            for (int a = 0; a < 3; ++a) {
                const double c = -(static_cast<double>(r_v[a]) * static_cast<double>(t_v[0]) +
                                   static_cast<double>(r_v[3 + a]) * static_cast<double>(t_v[1]) +
                                   static_cast<double>(r_v[6 + a]) * static_cast<double>(t_v[2]));
                if (std::isfinite(c)) {
                    mv_min[a] = std::min(mv_min[a], c);
                    mv_max[a] = std::max(mv_max[a], c);
                }
            }
            ++mv_bounds_n;
        }
        double mv_trans_limit = 0.002;
        if (mv_bounds_n >= 2) {
            const double dx = mv_max[0] - mv_min[0];
            const double dy = mv_max[1] - mv_min[1];
            const double dz = mv_max[2] - mv_min[2];
            const double extent = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (std::isfinite(extent) && extent > 0.0)
                mv_trans_limit = std::clamp(0.0015 * extent, 1e-4, 0.025);
        }
        std::vector<std::shared_ptr<lfs::core::Camera>> eligible_cameras;
        eligible_cameras.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (!cam)
                continue;
            if (!cam->has_rolling_shutter()) {
                eligible_cameras.push_back(cam);
                continue;
            }
            const auto& rs = cam->rolling_shutter();
            const auto rel_motion = [](const std::array<float, 16>& m) -> std::pair<double, double> {
                const double tr = static_cast<double>(m[0]) + static_cast<double>(m[5]) + static_cast<double>(m[10]);
                const double cos_a = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
                const double ang = std::acos(cos_a);
                const double tx = static_cast<double>(m[3]);
                const double ty = static_cast<double>(m[7]);
                const double tz = static_cast<double>(m[11]);
                return {ang, std::sqrt(tx * tx + ty * ty + tz * tz)};
            };
            const auto [ang_s, trans_s] = rel_motion(rs.start_rel);
            const auto [ang_e, trans_e] = rel_motion(rs.end_rel);
            double max_ang = std::max(ang_s, ang_e);
            double max_trans = std::max(trans_s, trans_e);
            if (rs.readout_seconds > 0.0f) {
                const double half_dt = 0.5 * static_cast<double>(rs.readout_seconds);
                const double w_norm = std::sqrt(
                    static_cast<double>(rs.omega_camera[0]) * static_cast<double>(rs.omega_camera[0]) +
                    static_cast<double>(rs.omega_camera[1]) * static_cast<double>(rs.omega_camera[1]) +
                    static_cast<double>(rs.omega_camera[2]) * static_cast<double>(rs.omega_camera[2]));
                const double v_norm = std::sqrt(
                    static_cast<double>(rs.velocity_camera[0]) * static_cast<double>(rs.velocity_camera[0]) +
                    static_cast<double>(rs.velocity_camera[1]) * static_cast<double>(rs.velocity_camera[1]) +
                    static_cast<double>(rs.velocity_camera[2]) * static_cast<double>(rs.velocity_camera[2]));
                max_ang = std::max(max_ang, w_norm * half_dt);
                max_trans = std::max(max_trans, v_norm * half_dt);
            }
            if (std::isfinite(max_ang) && std::isfinite(max_trans) &&
                max_ang <= 0.006 && max_trans <= mv_trans_limit)
                eligible_cameras.push_back(cam);
        }
        if (eligible_cameras.empty()) {
            clear_multiview_thumbs();
            return;
        }
        populate_multiview_thumbs(decode_parallax_views(eligible_cameras, masks));
    }

    ParallaxFitSummary BackgroundSH::fit_parallax_prior(
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras, const bool retain_mv_thumbs,
        const SourceMaskPolicy& masks) {
        return fit_parallax_prior_from_views(decode_parallax_views(cameras, masks), retain_mv_thumbs);
    }

    float BackgroundSH::residual_strength() const noexcept {
        if (!has_residual_map())
            return 0.0f;
        if (step_ < res_warmup_start_)
            return 0.0f;
        if (res_warmup_ramp_ <= 0)
            return 1.0f;
        return std::clamp(
            static_cast<float>(step_ - res_warmup_start_) / static_cast<float>(res_warmup_ramp_),
            0.0f, 1.0f);
    }

    void BackgroundSH::enable_residual_map(const bool use_prior_gate, const int width, const int height,
                                           const std::int64_t warmup_start_step,
                                           const std::int64_t warmup_ramp_steps) {
        if (closed_black_ || width <= 0 || height <= 0 || width > 4096 || height > 2048) {
            res_enabled_ = false;
            return;
        }
        res_enabled_ = true;
        res_use_prior_gate_ = use_prior_gate;
        res_warmup_start_ = std::max<std::int64_t>(0, warmup_start_step);
        res_warmup_ramp_ = std::max<std::int64_t>(0, warmup_ramp_steps);
        const auto h = static_cast<size_t>(height);
        const auto w = static_cast<size_t>(width);
        const bool freshly_allocated = !res_state_.is_valid() || res_width_ != width || res_height_ != height;
        if (freshly_allocated) {
            allocate_residual_domain(use_prior_gate, width, height);
        } else {
            if (!res_grad_.is_valid() || res_grad_.shape() != lfs::core::TensorShape{h, w, 3})
                res_grad_ = Tensor::zeros({h, w, 3}, Device::CUDA, DataType::Float32);
            if (!res_hits_.is_valid() || res_hits_.shape() != lfs::core::TensorShape{h, w})
                res_hits_ = Tensor::zeros({h, w}, Device::CUDA, DataType::Float32);
        }
        // Keep sky_frame synced with up_axis_ when freshly allocated without a parallax prior
        // (preserving any checkpoint-adopted sky frame on resume).
        if (freshly_allocated && !sky_prior_p_.is_valid()) {
            const auto frame = build_up_frame({up_axis_[0], up_axis_[1], up_axis_[2]});
            sky_frame_e1_ = {static_cast<float>(frame.e1.x), static_cast<float>(frame.e1.y), static_cast<float>(frame.e1.z)};
            sky_frame_e2_ = {static_cast<float>(frame.e2.x), static_cast<float>(frame.e2.y), static_cast<float>(frame.e2.z)};
            sky_frame_u_ = {static_cast<float>(frame.u.x), static_cast<float>(frame.u.y), static_cast<float>(frame.u.z)};
        }

        // Warm-start R_sky from the multi-view parallax-verified sky prior (tr_mu - SH3) so clouds
        // and solar aureole already match C_bg before densification, breaking the 3D-cloud deadlock.
        if ((use_prior_gate || confidence_.is_valid()) && has_sky_prior() && res_step_ == 0 &&
            sky_prior_p_cpu_.size() == static_cast<size_t>(kParallaxBins) &&
            sky_prior_rgb_cpu_.size() == static_cast<size_t>(kParallaxBins * 3)) {
            const auto coeffs_cpu = values_.slice(0, 0, 1).cpu().contiguous();
            const float* cptr = coeffs_cpu.ptr<float>();
            std::vector<float> init_state(3 * h * w * 3u, 0.0f);
            std::vector<float> prior_weight(confidence_.is_valid() ? h * w : 0);
            const double el_span = std::max(0.5 * kPi - static_cast<double>(res_el_min_), 1e-4);
            for (int y = 0; y < height; ++y) {
                const double el =
                    static_cast<double>(res_el_min_) +
                    (static_cast<double>(y) / std::max(static_cast<double>(height - 1), 1.0)) * el_span;
                const double ce = std::cos(el);
                const double se = std::sin(el);
                const double vf = (el + 0.5 * kPi) / kPi * static_cast<double>(kParallaxElBins) - 0.5;
                const int py0 = std::clamp(static_cast<int>(std::floor(vf)), 0, kParallaxElBins - 1);
                const int py1 = std::min(py0 + 1, kParallaxElBins - 1);
                const double fy = std::clamp(vf - static_cast<double>(py0), 0.0, 1.0);
                for (int x = 0; x < width; ++x) {
                    const double az =
                        (static_cast<double>(x) + 0.5) / static_cast<double>(width) * (2.0 * kPi) - kPi;
                    const double uf = (az + kPi) / (2.0 * kPi) * static_cast<double>(kParallaxAzBins) - 0.5;
                    const int px0_raw = static_cast<int>(std::floor(uf));
                    const double fx = uf - static_cast<double>(px0_raw);
                    const int px0 = ((px0_raw % kParallaxAzBins) + kParallaxAzBins) % kParallaxAzBins;
                    const int px1 = (px0 + 1) % kParallaxAzBins;
                    const double w00 = (1.0 - fx) * (1.0 - fy);
                    const double w10 = fx * (1.0 - fy);
                    const double w01 = (1.0 - fx) * fy;
                    const double w11 = fx * fy;
                    const size_t b00 = static_cast<size_t>(py0 * kParallaxAzBins + px0);
                    const size_t b10 = static_cast<size_t>(py0 * kParallaxAzBins + px1);
                    const size_t b01 = static_cast<size_t>(py1 * kParallaxAzBins + px0);
                    const size_t b11 = static_cast<size_t>(py1 * kParallaxAzBins + px1);
                    const double p00 = sky_prior_p_cpu_[b00];
                    const double p10 = sky_prior_p_cpu_[b10];
                    const double p01 = sky_prior_p_cpu_[b01];
                    const double p11 = sky_prior_p_cpu_[b11];
                    const double p_sum = w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11;
                    if (p_sum <= 0.20)
                        continue;
                    const double t_blend = std::clamp((p_sum - 0.20) / 0.30, 0.0, 1.0);
                    const double blend = t_blend * t_blend * (3.0 - 2.0 * t_blend);
                    if (!prior_weight.empty())
                        prior_weight[y * w + x] = static_cast<float>(8.0 * blend * p_sum);
                    const double wx = ce * std::cos(az) * sky_frame_e1_[0] +
                                      ce * std::sin(az) * sky_frame_e2_[0] + se * sky_frame_u_[0];
                    const double wy = ce * std::cos(az) * sky_frame_e1_[1] +
                                      ce * std::sin(az) * sky_frame_e2_[1] + se * sky_frame_u_[1];
                    const double wz = ce * std::cos(az) * sky_frame_e1_[2] +
                                      ce * std::sin(az) * sky_frame_e2_[2] + se * sky_frame_u_[2];
                    float sh_rgb[3];
                    lfs::core::eval_skybox_sh_rgb_unclamped(
                        cptr, degree_, static_cast<float>(wx), static_cast<float>(wy), static_cast<float>(wz), sh_rgb);
                    const size_t dst = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 3u;
                    for (int c = 0; c < 3; ++c) {
                        const double mu_c =
                            (w00 * p00 * sky_prior_rgb_cpu_[b00 * 3 + c] +
                             w10 * p10 * sky_prior_rgb_cpu_[b10 * 3 + c] +
                             w01 * p01 * sky_prior_rgb_cpu_[b01 * 3 + c] +
                             w11 * p11 * sky_prior_rgb_cpu_[b11 * 3 + c]) /
                            p_sum;
                        const double delta = (mu_c - static_cast<double>(sh_rgb[c])) * blend;
                        init_state[dst + c] = static_cast<float>(std::clamp(delta, -0.8, 1.5));
                    }
                }
            }
            res_state_ = Tensor::from_vector(init_state, {3, h, w, 3}, Device::CUDA);
            // Multi-view estimates are a decaying initial observation. They
            // never restrict the support of the learned residual.
            if (!prior_weight.empty())
                confidence_ = Tensor::from_vector(prior_weight, {h, w}, Device::CUDA);
        }

        if (confidence_.is_valid() && !completed_residual_.is_valid() && residual_strength() > 0.f)
            complete_sphere();

        LOG_INFO("Sky directional residual map enabled: {}x{} (prior_gate={}, warmup={}+{})",
                 res_width_, res_height_, res_use_prior_gate_, res_warmup_start_, res_warmup_ramp_);
    }

    // A complete sphere needs unenclosed SfM support and a power-of-two 2:1 grid for the completion pyramid.
    bool BackgroundSH::residual_domain_complete(const bool use_prior_gate, const int width,
                                                const int height) const noexcept {
        return has_sfm_support() && !sfm_enclosed_ && !use_prior_gate && width == 2 * height && height >= 2 &&
               (height & (height - 1)) == 0;
    }

    void BackgroundSH::allocate_residual_domain(const bool use_prior_gate, const int width, const int height) {
        const auto h = static_cast<size_t>(height);
        const auto w = static_cast<size_t>(width);
        const bool complete = residual_domain_complete(use_prior_gate, width, height);
        res_use_prior_gate_ = use_prior_gate;
        res_width_ = width;
        res_height_ = height;
        res_el_min_ = complete ? -static_cast<float>(kPi * 0.5) : -0.04f;
        res_step_ = 0;
        res_state_ = Tensor::zeros({3, h, w, 3}, Device::CUDA, DataType::Float32);
        res_grad_ = Tensor::zeros({h, w, 3}, Device::CUDA, DataType::Float32);
        res_hits_ = Tensor::zeros({h, w}, Device::CUDA, DataType::Float32);
        confidence_ = complete ? Tensor::zeros({h, w}, Device::CUDA, DataType::Float32) : Tensor{};
        completed_residual_ = {};
        render_residual_ = {};
        completion_scratch_ = {};
        res_baked_scratch_ = {};
    }

    kernels::SkyResidualGrid BackgroundSH::residual_grid(cudaStream_t stream) const {
        const float strength = residual_strength();
        if (!(strength > 0.f) || !has_residual_map())
            return {};
        render_residual().sync_to_stream(stream);
        const bool use_prior = res_use_prior_gate_ && sky_prior_p_.is_valid();
        if (use_prior)
            sky_prior_p_.sync_to_stream(stream);
        return {.res_rgb = render_residual().ptr<float>(),
                .prior_p = use_prior ? sky_prior_p_.ptr<float>() : nullptr,
                .width = res_width_,
                .height = res_height_,
                .el_min = res_el_min_,
                .prior_az_bins = use_prior ? kParallaxAzBins : 0,
                .prior_el_bins = use_prior ? kParallaxElBins : 0,
                .e1 = {sky_frame_e1_[0], sky_frame_e1_[1], sky_frame_e1_[2]},
                .e2 = {sky_frame_e2_[0], sky_frame_e2_[1], sky_frame_e2_[2]},
                .u = {sky_frame_u_[0], sky_frame_u_[1], sky_frame_u_[2]},
                .strength = strength};
    }

    void BackgroundSH::complete_sphere() {
        auto& result = completed_residual_;
        const auto stream = lfs::core::getCurrentCUDAStream();
        const auto h = static_cast<size_t>(res_height_);
        const auto w = static_cast<size_t>(res_width_);
        if (!result.is_valid())
            result = Tensor::empty({h, w, 3}, Device::CUDA, DataType::Float32);
        // One packed float4 pyramid and two ping-pong grids.
        if (!completion_scratch_.is_valid())
            completion_scratch_ = Tensor::empty({4, h, w, 4}, Device::CUDA, DataType::Float32);
        make_home(result, stream);
        make_home(completion_scratch_, stream);
        values_.sync_to_stream(stream);
        res_state_.sync_to_stream(stream);
        confidence_.sync_to_stream(stream);
        c_init_.sync_to_stream(stream);
        const kernels::SkyResidualGrid grid{
            .res_rgb = res_state_.ptr<float>(),
            .width = res_width_,
            .height = res_height_,
            .el_min = res_el_min_,
            .e1 = {sky_frame_e1_[0], sky_frame_e1_[1], sky_frame_e1_[2]},
            .e2 = {sky_frame_e2_[0], sky_frame_e2_[1], sky_frame_e2_[2]},
            .u = {sky_frame_u_[0], sky_frame_u_[1], sky_frame_u_[2]},
            .strength = 1.f};
        kernels::launch_complete_sphere(grid, values_.ptr<float>(), degree_, confidence_.ptr<float>(),
                                        completion_scratch_.ptr<float>(), result.ptr<float>(), c_init_.ptr<float>(), stream);
        refresh_render_residual();
    }

    void BackgroundSH::refresh_render_residual() {
        if (!confidence_.is_valid() || !completed_residual_.is_valid() || !res_state_.is_valid() ||
            res_width_ <= 0 || res_height_ <= 0)
            return;
        const auto stream = lfs::core::getCurrentCUDAStream();
        const auto h = static_cast<size_t>(res_height_);
        const auto w = static_cast<size_t>(res_width_);
        if (!render_residual_.is_valid() || render_residual_.shape() != lfs::core::TensorShape{h, w, 3})
            render_residual_ = Tensor::empty({h, w, 3}, Device::CUDA, DataType::Float32);
        make_home(render_residual_, stream);
        res_state_.sync_to_stream(stream);
        completed_residual_.sync_to_stream(stream);
        confidence_.sync_to_stream(stream);
        kernels::launch_compose_sky_residual(res_state_.ptr<float>(), completed_residual_.ptr<float>(),
                                             confidence_.ptr<float>(), res_width_, res_height_,
                                             render_residual_.ptr<float>(), stream);
    }

    void BackgroundSH::bake_residual_to_snapshot(lfs::core::SkyboxSHSnapshot& snapshot) const {
        const float strength = residual_strength();
        if (!(strength > 0.0f) || !has_residual_map()) {
            snapshot.res_width = 0;
            snapshot.res_height = 0;
            snapshot.res_rgb.clear();
            return;
        }
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto h = static_cast<size_t>(res_height_);
        const auto w = static_cast<size_t>(res_width_);
        if (!res_baked_scratch_.is_valid() || res_baked_scratch_.shape() != lfs::core::TensorShape{h, w, 3}) {
            res_baked_scratch_ = Tensor::empty({h, w, 3}, Device::CUDA, DataType::Float32);
        }
        make_home(res_baked_scratch_, stream);
        // Bake the exact cached completion used by forward, including its refresh cadence and ramp.
        kernels::launch_bake_sky_residual(residual_grid(stream), res_baked_scratch_.ptr<float>(), stream);

        const Tensor baked_cpu = res_baked_scratch_.cpu().contiguous();
        const float* ptr = baked_cpu.ptr<float>();
        snapshot.res_width = res_width_;
        snapshot.res_height = res_height_;
        snapshot.res_el_min = res_el_min_;
        snapshot.res_e1 = sky_frame_e1_;
        snapshot.res_e2 = sky_frame_e2_;
        snapshot.res_u = sky_frame_u_;
        snapshot.res_rgb.assign(ptr, ptr + h * w * 3u);
    }

    size_t BackgroundSH::filter_sfm_sky_init_points(
        const Tensor& means,
        const Tensor& sh0,
        Tensor& raw_opacities,
        const std::span<const std::array<float, 3>> centers,
        const float capture_radius) const {
        if (!has_sky_prior() || sky_prior_p_cpu_.size() != static_cast<size_t>(kParallaxBins) ||
            sky_prior_rgb_cpu_.size() != static_cast<size_t>(kParallaxBins * 3) ||
            !means.is_valid() || !sh0.is_valid() || !raw_opacities.is_valid() || centers.empty() ||
            !(capture_radius > 1e-4f)) {
            return 0;
        }
        LFS_ASSERT_MSG(means.ndim() == 2 && means.shape()[1] == 3 && means.dtype() == DataType::Float32,
                       "SfM sky init means must be Float32 [N, 3]");
        LFS_ASSERT_MSG(sh0.ndim() >= 2 && sh0.dtype() == DataType::Float32 &&
                           sh0.numel() >= means.shape()[0] * 3,
                       "SfM sky init SH0 must provide three Float32 values per point");
        LFS_ASSERT_MSG(raw_opacities.dtype() == DataType::Float32,
                       "SfM sky init opacities must be Float32");
        const size_t n = static_cast<size_t>(means.shape()[0]);
        if (n == 0 || static_cast<size_t>(sh0.shape()[0]) < n || raw_opacities.numel() != n)
            return 0;

        const Tensor means_cpu = means.cpu().contiguous();
        const Tensor sh0_cpu = sh0.cpu().contiguous();
        const Tensor op_cpu = raw_opacities.cpu().contiguous();
        const float* mp = means_cpu.ptr<float>();
        const float* sp = sh0_cpu.ptr<float>();
        const float* op = op_cpu.ptr<float>();
        std::vector<float> new_op(op, op + n);

        const CameraCenterAdaptor center_cloud{centers};
        CameraCenterKDTree center_tree(3, center_cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
        const double min_r = 1.8 * static_cast<double>(capture_radius);
        const double min_r2 = min_r * min_r;
        const double far_r = 4.0 * static_cast<double>(capture_radius);
        const double far_r2 = far_r * far_r;
        constexpr double kMinElev = 0.13; // ~7.5 deg above horizon
        size_t suppressed = 0;

        for (size_t i = 0; i < n; ++i) {
            if (op[i] <= -10.0f || !std::isfinite(mp[i * 3 + 0]) ||
                !std::isfinite(mp[i * 3 + 1]) || !std::isfinite(mp[i * 3 + 2]))
                continue;
            size_t nearest = 0;
            float nearest_distance_sq = 0.0f;
            nanoflann::KNNResultSet<float> result(1);
            result.init(&nearest, &nearest_distance_sq);
            center_tree.findNeighbors(result, mp + i * 3, nanoflann::SearchParameters(0));
            const double dx = static_cast<double>(mp[i * 3 + 0]) - static_cast<double>(centers[nearest][0]);
            const double dy = static_cast<double>(mp[i * 3 + 1]) - static_cast<double>(centers[nearest][1]);
            const double dz = static_cast<double>(mp[i * 3 + 2]) - static_cast<double>(centers[nearest][2]);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!std::isfinite(r2) || r2 < min_r2)
                continue;
            const double inv_r = 1.0 / std::sqrt(r2);
            const double wx = dx * inv_r;
            const double wy = dy * inv_r;
            const double wz = dz * inv_r;
            const double sin_el = std::clamp(
                wx * sky_frame_u_[0] + wy * sky_frame_u_[1] + wz * sky_frame_u_[2], -1.0, 1.0);
            const double el = std::asin(sin_el);
            if (el <= kMinElev)
                continue;

            const double ex = wx * sky_frame_e1_[0] + wy * sky_frame_e1_[1] + wz * sky_frame_e1_[2];
            const double ey = wx * sky_frame_e2_[0] + wy * sky_frame_e2_[1] + wz * sky_frame_e2_[2];
            const double az = std::atan2(ey, ex);
            const int iel = std::clamp(
                static_cast<int>(std::floor((el + 0.5 * kPi) / kPi * kParallaxElBins)), 0, kParallaxElBins - 1);
            const int iaz = std::clamp(
                static_cast<int>(std::floor((az + kPi) / (2.0 * kPi) * kParallaxAzBins)), 0, kParallaxAzBins - 1);

            const int b0 = iel * kParallaxAzBins + iaz;
            const float p0 = sky_prior_p_cpu_[static_cast<size_t>(b0)];
            if (p0 < 0.35f)
                continue;
            float p_min = p0;
            for (int da = -1; da <= 1; ++da) {
                const int na = (iaz + da + kParallaxAzBins) % kParallaxAzBins;
                p_min = std::min(p_min, sky_prior_p_cpu_[static_cast<size_t>(iel * kParallaxAzBins + na)]);
            }
            if (p_min < 0.15f)
                continue;

            const float cr = std::clamp(static_cast<float>(0.5 + kShC0 * sp[i * 3 + 0]), 0.0f, 1.5f);
            const float cg = std::clamp(static_cast<float>(0.5 + kShC0 * sp[i * 3 + 1]), 0.0f, 1.5f);
            const float cb = std::clamp(static_cast<float>(0.5 + kShC0 * sp[i * 3 + 2]), 0.0f, 1.5f);
            const float sr = sky_prior_rgb_cpu_[static_cast<size_t>(b0 * 3 + 0)];
            const float sg = sky_prior_rgb_cpu_[static_cast<size_t>(b0 * 3 + 1)];
            const float sb = sky_prior_rgb_cpu_[static_cast<size_t>(b0 * 3 + 2)];
            const float diff = std::sqrt(((cr - sr) * (cr - sr) + (cg - sg) * (cg - sg) + (cb - sb) * (cb - sb)) / 3.0f);
            const float lum = std::max({cr, cg, cb});
            const float cmin = std::min({cr, cg, cb});
            const float sat = lum > 1e-4f ? (lum - cmin) / lum : 0.0f;
            const bool is_far_sky =
                (r2 >= far_r2) && (diff < 0.30f || (lum > 0.62f && sat < 0.22f));
            const bool is_strict_mid_sky =
                (r2 < far_r2) && (p0 >= 0.50f && p_min >= 0.30f && diff < 0.12f);
            if (is_far_sky || is_strict_mid_sky) {
                new_op[i] = -10.0f;
                ++suppressed;
            }
        }

        if (suppressed > 0) {
            const Tensor updated = Tensor::from_vector(new_op, raw_opacities.shape(), raw_opacities.device());
            raw_opacities.copy_from(updated);
        }
        return suppressed;
    }

    bool BackgroundSH::is_sky_prior_point(
        const float pos[3],
        const float rgb[3],
        const std::array<float, 3>& origin,
        const float min_dist,
        const bool require_prior_agreement) const {
        if (closed_black_)
            return false;
        const double dx = static_cast<double>(pos[0]) - static_cast<double>(origin[0]);
        const double dy = static_cast<double>(pos[1]) - static_cast<double>(origin[1]);
        const double dz = static_cast<double>(pos[2]) - static_cast<double>(origin[2]);
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (!std::isfinite(r2) || r2 < static_cast<double>(min_dist) * static_cast<double>(min_dist))
            return false;
        const double inv_r = 1.0 / std::sqrt(r2);
        const double wx = dx * inv_r;
        const double wy = dy * inv_r;
        const double wz = dz * inv_r;
        const double sin_el = std::clamp(
            wx * sky_frame_u_[0] + wy * sky_frame_u_[1] + wz * sky_frame_u_[2], -1.0, 1.0);
        const double el = std::asin(sin_el);
        if (el <= 0.14)
            return false;

        const float lum = std::max({rgb[0], rgb[1], rgb[2]});
        const float cmin = std::min({rgb[0], rgb[1], rgb[2]});
        const float sat = lum > 1e-4f ? (lum - cmin) / lum : 0.0f;
        const bool bright_sky_like = (lum > 0.72f && sat < 0.22f);

        if (sky_prior_p_cpu_.size() == static_cast<size_t>(kParallaxBins) &&
            sky_prior_rgb_cpu_.size() == static_cast<size_t>(kParallaxBins * 3)) {
            const double ex = wx * sky_frame_e1_[0] + wy * sky_frame_e1_[1] + wz * sky_frame_e1_[2];
            const double ey = wx * sky_frame_e2_[0] + wy * sky_frame_e2_[1] + wz * sky_frame_e2_[2];
            const double az = std::atan2(ey, ex);
            const int iel = std::clamp(
                static_cast<int>(std::floor((el + 0.5 * kPi) / kPi * kParallaxElBins)), 0, kParallaxElBins - 1);
            const int iaz = std::clamp(
                static_cast<int>(std::floor((az + kPi) / (2.0 * kPi) * kParallaxAzBins)), 0, kParallaxAzBins - 1);
            const size_t b0 = static_cast<size_t>(iel * kParallaxAzBins + iaz);
            const float p0 = sky_prior_p_cpu_[b0];
            if (p0 >= 0.30f) {
                const float sr = sky_prior_rgb_cpu_[b0 * 3 + 0];
                const float sg = sky_prior_rgb_cpu_[b0 * 3 + 1];
                const float sb = sky_prior_rgb_cpu_[b0 * 3 + 2];
                const float diff = std::sqrt(((rgb[0] - sr) * (rgb[0] - sr) + (rgb[1] - sg) * (rgb[1] - sg) +
                                              (rgb[2] - sb) * (rgb[2] - sb)) /
                                             3.0f);
                if (diff < 0.28f || bright_sky_like)
                    return true;
            }
        }
        if (require_prior_agreement)
            return false;
        return (el > 0.25 && bright_sky_like);
    }

    kernels::BackgroundShCamera background_ray_camera(const lfs::core::Camera& camera, const bool gut_lens_domain) {
        const auto [fx, fy, cx, cy] = camera.get_intrinsics();
        const int model = camera.is_undistort_prepared()
                              ? sky::kModelPinhole
                              : static_cast<int>(camera.camera_model_type());
        kernels::BackgroundShCamera view{.world_to_camera = camera.world_view_transform_ptr(),
                                         .fx = fx,
                                         .fy = fy,
                                         .cx = cx,
                                         .cy = cy,
                                         .width = camera.image_width(),
                                         .height = camera.image_height(),
                                         .model = model};
        if (camera.has_rolling_shutter()) {
            const auto stream = lfs::core::getCurrentCUDAStream();
            camera.world_view_transform_start().sync_to_stream(stream);
            camera.world_view_transform_end().sync_to_stream(stream);
            // FastGS reserves zero for global shutter. Core numbers readout directions 0..3.
            view.shutter = {camera.world_view_transform_start_ptr(), camera.world_view_transform_end_ptr(),
                            static_cast<int>(camera.shutter_type()) + 1, view.width, view.height};
        }
        // GUT keeps the ideal rays of a distorted pinhole; FastGS renders it through its OpenCV lens.
        const bool native_perspective =
            model == sky::kModelPinhole && !gut_lens_domain && renders_through_calibrated_lens(camera);
        if (!native_perspective && model != sky::kModelFisheye && model != sky::kModelThinPrismFisheye)
            return view;
        view.calibrated = true;
        if (!gut_lens_domain) {
            view.native_lens_domain = true;
            const auto lens = resolve_fastgs_lens(camera);
            if (!lens)
                return view; // no limit: the lens sees nothing
            std::copy(std::begin(lens->distortion), std::end(lens->distortion), view.distortion);
            view.num_distortion = lens->num_distortion;
            view.radial_limit = lens->domain_limit;
            return view;
        }
        // Cameras hold their coefficients in host tensors, so packing them copies at most twelve floats.
        std::array<float, 12> k{};
        view.num_distortion = lfs::core::packCameraDistortionFromTensors(
            camera.camera_model_type(), camera.radial_distortion(), camera.tangential_distortion(), k);
        if (model == sky::kModelFisheye) { // OpenCV fisheye: k1..k4 only
            std::fill(k.begin() + 4, k.end(), 0.0f);
            view.num_distortion = std::min(view.num_distortion, 4);
        }
        std::copy(k.begin(), k.end(), view.distortion);
        if (!kernels::finite_intrinsics(view) || !std::ranges::all_of(k, [](const float v) { return std::isfinite(v); }))
            return view; // no limit: the lens sees nothing
        // Exact double-precision match to OpenCVFisheyeCameraModel / ThinPrismFisheyeCameraModel
        // max_angle_d in gsplat Cameras.cuh so FP32 rounding never admits post-fold roots.
        const double fold_d = kernels::compute_fisheye_first_fold_angle_d(k[0], k[1], k[2], k[3]);
        const double dx_d =
            std::max(static_cast<double>(view.width) - static_cast<double>(view.cx), static_cast<double>(view.cx));
        const double dy_d =
            std::max(static_cast<double>(view.height) - static_cast<double>(view.cy), static_cast<double>(view.cy));
        const double corner_d = std::hypot(dx_d, dy_d);
        view.gut_max_angle_d = std::min(
            fold_d, std::max(corner_d / static_cast<double>(view.fx), corner_d / static_cast<double>(view.fy)));
        view.gut_max_angle = static_cast<float>(view.gut_max_angle_d);
        view.radial_limit = view.gut_max_angle;
        return view;
    }

    void scale_background_ray_camera(kernels::BackgroundShCamera& view, const int width, const int height) {
        const float sx = static_cast<float>(width) / static_cast<float>(std::max(view.width, 1));
        const float sy = static_cast<float>(height) / static_cast<float>(std::max(view.height, 1));
        view.fx *= sx;
        view.fy *= sy;
        view.cx *= sx;
        view.cy *= sy;
        view.width = width;
        view.height = height;
        if (view.shutter.shutter_type != fast_lfs::rasterization::RollingShutterParams::Global) {
            view.shutter.width = width;
            view.shutter.height = height;
        }
    }

    kernels::BackgroundShCamera BackgroundSH::sky_camera(const lfs::core::Camera& camera) const {
        return background_ray_camera(camera, gut_lens_domain_);
    }

    void BackgroundSH::render(const lfs::core::Camera& camera, Tensor& out, const BackgroundSHMask* mask,
                              const Tensor& kept_background, std::optional<std::array<float, 3>> kept_solid_rgb,
                              const int render_width, const int render_height) const {
        auto view = sky_camera(camera);
        if (render_width > 0 && render_height > 0)
            scale_background_ray_camera(view, render_width, render_height);
        const auto height = static_cast<size_t>(view.height);
        const auto width = static_cast<size_t>(view.width);
        const lfs::core::TensorShape shape{3, height, width};
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rays = kernels::cache_camera_rays(view, stream);
        if (!out.is_valid() || out.device() != Device::CUDA || out.shape() != shape ||
            out.dtype() != DataType::Float32 || !out.is_contiguous())
            out = Tensor::empty(shape, Device::CUDA, DataType::Float32);
        make_home(out, stream);
        camera.world_view_transform().sync_to_stream(stream);
        values_.sync_to_stream(stream);

        Tensor mask_storage, fg_bwd_storage;
        auto kernel_mask = sky_mask(mask, height, width, mask_storage, fg_bwd_storage, stream);
        if (mask && mask->skip_outside_circle) {
            const auto& c = *mask->skip_outside_circle;
            if (std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]) && c[2] > 0.0f) {
                const double cx_px = static_cast<double>(c[0]) * static_cast<double>(width);
                const double cy_px = static_cast<double>(c[1]) * static_cast<double>(height);
                const double r_px = static_cast<double>(c[2]) * static_cast<double>(std::min(width, height));
                const double r2_px = r_px * r_px;
                if (std::isfinite(cx_px) && std::isfinite(cy_px) && std::isfinite(r2_px)) {
                    kernel_mask.has_skip_outside_circle = true;
                    kernel_mask.skip_cx_px = static_cast<float>(cx_px);
                    kernel_mask.skip_cy_px = static_cast<float>(cy_px);
                    kernel_mask.skip_r2_px = static_cast<float>(r2_px);
                }
            }
        }
        Tensor kept;
        if (kept_solid_rgb) {
            kernel_mask.has_kept_solid = true;
            std::copy(kept_solid_rgb->begin(), kept_solid_rgb->end(), kernel_mask.kept_solid);
        } else if (kernel_mask.mask_f32 || kernel_mask.mask_u8) {
            LFS_ASSERT_MSG(kept_background.is_valid() && kept_background.device() == Device::CUDA &&
                               kept_background.shape() == shape && kept_background.dtype() == DataType::Float32,
                           "a masked sky needs a CUDA [3, H, W] Float32 background for its kept pixels");
            kept = contiguous_on(kept_background, stream);
        }
        const auto res = residual_grid(stream);
        const bool use_res = res.res_rgb != nullptr;
        kernels::launch_background_sh_forward(values_.ptr<float>(), degree_, view, kernel_mask,
                                              kept.is_valid() ? kept.ptr<float>() : nullptr, out.ptr<float>(), stream,
                                              use_res ? &res : nullptr);
    }

    void BackgroundSH::backward(const lfs::core::Camera& camera, const Tensor& grad_image, const Tensor& alpha,
                                const BackgroundSHMask* mask, const Tensor* direct_target,
                                const float* direct_exposure_ev, const Tensor* direct_valid_mask) {
        auto view = sky_camera(camera);
        LFS_ASSERT_MSG(grad_image.is_valid() && grad_image.ndim() == 3, "sky gradient must be CHW");
        scale_background_ray_camera(view, static_cast<int>(grad_image.shape()[2]), static_cast<int>(grad_image.shape()[1]));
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
        const auto rays = kernels::cache_camera_rays(view, stream);
        camera.world_view_transform().sync_to_stream(stream);
        const Tensor grad_in = contiguous_on(grad_image, stream);
        const Tensor alpha_in = contiguous_on(alpha, stream);
        Tensor direct_storage;
        kernels::PhotoCHW direct_view{};
        if (direct_target != nullptr && direct_target->is_valid() &&
            direct_target->device() == Device::CUDA &&
            direct_target->shape() == lfs::core::TensorShape{3, height, width} &&
            (direct_target->dtype() == DataType::Float32 || direct_target->dtype() == DataType::UInt8)) {
            direct_storage = contiguous_on(*direct_target, stream);
            direct_view = kernels::PhotoCHW(direct_storage.data_ptr(), direct_storage.dtype() == DataType::UInt8);
        }
        Tensor mask_storage, fg_bwd_storage;
        const auto kernel_mask = sky_mask(mask, height, width, mask_storage, fg_bwd_storage, stream);
        make_home(grad_, stream);
        values_.sync_to_stream(stream);

        const auto res = residual_grid(stream);
        const bool use_res = res.res_rgb != nullptr && res_grad_.is_valid() && res_hits_.is_valid();
        if (use_res) {
            make_home(res_grad_, stream);
            make_home(res_hits_, stream);
        }
        Tensor direct_valid_storage;
        const float* direct_valid_ptr = nullptr;
        if (direct_valid_mask != nullptr && direct_valid_mask->is_valid() &&
            direct_valid_mask->device() == Device::CUDA &&
            direct_valid_mask->dtype() == DataType::Float32 &&
            direct_valid_mask->numel() == height * width) {
            direct_valid_storage = contiguous_on(*direct_valid_mask, stream);
            direct_valid_ptr = direct_valid_storage.ptr<float>();
        }
        kernels::launch_background_sh_backward(
            values_.ptr<float>(), degree_, view, kernel_mask,
            grad_in.ptr<float>(), alpha_in.ptr<float>(), grad_.ptr<float>(),
            !closed_black_, stream,
            use_res ? &res : nullptr,
            use_res ? res_grad_.ptr<float>() : nullptr,
            use_res ? res_hits_.ptr<float>() : nullptr,
            direct_view,
            direct_exposure_ev,
            direct_valid_ptr);
    }

    void BackgroundSH::update_sfm_refinement_horizon(const size_t refinement_horizon) noexcept {
        sfm_refinement_horizon_ = refinement_horizon;
        if (sfm_view_count_ == 0) {
            sfm_bootstrap_steps_ = 0;
            return;
        }
        const size_t photos = sfm_photo_count_ ? sfm_photo_count_ : sfm_view_count_;
        sfm_bootstrap_steps_ =
            (sfm_view_count_ == photos || refinement_horizon == 0 || sfm_view_count_ <= refinement_horizon / 2)
                ? sfm_view_count_
                : std::max<size_t>(1, std::min(photos, refinement_horizon / 2));
    }

    void BackgroundSH::set_sfm_support(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                       const Tensor& means,
                                       const size_t refinement_horizon) {
        sfm_view_count_ = 0;
        sfm_photo_count_ = 0;
        sfm_bootstrap_steps_ = 0;
        sfm_refinement_horizon_ = 0;
        sfm_points_ = {};
        sfm_capture_radius_ = 0.0f;
        sfm_enclosed_ = false;
        if (cameras.empty() || !means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 ||
            means.shape()[0] < 2048 || means.device() != Device::CUDA || means.dtype() != DataType::Float32)
            return;

        // Accept all finite pinhole and calibrated native/GUT lens views (distorted pinhole,
        // OpenCV fisheye, thin-prism fisheye) through the unified geometric SfM sky pipeline.
        std::unordered_set<int> seen;
        std::vector<const lfs::core::Camera*> photographs;
        for (const auto& camera : cameras) {
            if (!camera)
                return;
            const auto view = sky_camera(*camera);
            if ((view.model != sky::kModelPinhole && !view.calibrated) ||
                !kernels::finite_intrinsics(view) ||
                (view.calibrated && !(view.radial_limit > 0.0f)))
                return;
            if (seen.insert(camera->photograph_uid()).second)
                photographs.push_back(camera.get());
        }

        // Estimate enclosure from the solid angle subtended by triangulated surfaces.
        // Sample a fixed number of landmarks to avoid a dependence on the reconstruction density.
        const auto host = means.cpu().contiguous();
        const auto* points = host.ptr<float>();
        const size_t n = means.shape()[0];
        const size_t samples = std::min<size_t>(n, 100000);
        const auto frame = build_up_frame({up_axis_[0], up_axis_[1], up_axis_[2]});
        constexpr int az_bins = 64, sin_bins = 32, half = az_bins * sin_bins / 2;
        constexpr int kZenithRows = 4;
        int upper = 0, lower = 0, zenith = 0, views = 0;
        std::vector<glm::dvec3> sample_centers;
        sample_centers.reserve(32);
        for (size_t i = 0; i < photographs.size(); i += (photographs.size() + 31) / 32) {
            const auto c = photographs[i]->cam_position().cpu().to_vector();
            if (c.size() != 3)
                continue;
            sample_centers.emplace_back(c[0], c[1], c[2]);
            std::array<int, half * 2> bins{};
            for (size_t j = 0; j < samples; ++j) {
                const auto* p = points + 3 * (j * n / samples);
                const glm::dvec3 d(p[0] - c[0], p[1] - c[1], p[2] - c[2]);
                const double r = glm::length(d);
                if (!(r > 0.0) || !std::isfinite(r))
                    continue;
                const double az = std::atan2(glm::dot(d, frame.e2), glm::dot(d, frame.e1));
                const int x = std::clamp(int((az / (2 * kPi) + 0.5) * az_bins), 0, az_bins - 1);
                const int y = std::clamp(int((glm::dot(d, frame.u) / r + 1) * sin_bins / 2), 0, sin_bins - 1);
                ++bins[y * az_bins + x];
            }
            for (int j = 0; j < half; ++j) {
                lower += bins[j] >= 2;
                upper += bins[j + half] >= 2;
            }
            for (int y = sin_bins - kZenithRows; y < sin_bins; ++y)
                for (int x = 0; x < az_bins; ++x)
                    zenith += bins[y * az_bins + x] >= 2;
            ++views;
        }
        if (!views)
            return;
        if (!sample_centers.empty()) {
            glm::dvec3 centroid(0.0);
            for (const auto& c : sample_centers)
                centroid += c;
            centroid /= static_cast<double>(sample_centers.size());
            double cam_med = 0.0;
            if (sample_centers.size() >= 2) {
                std::vector<double> dists;
                dists.reserve(sample_centers.size());
                for (const auto& c : sample_centers) {
                    const double d = glm::length(c - centroid);
                    if (std::isfinite(d))
                        dists.push_back(d);
                }
                if (!dists.empty())
                    cam_med = median_value(dists);
            }
            const size_t lm_samples = std::min<size_t>(n, 2048);
            std::vector<double> lm_dists;
            lm_dists.reserve(lm_samples);
            for (size_t j = 0; j < lm_samples; ++j) {
                const auto* p = points + 3 * (j * n / lm_samples);
                const double d = glm::length(glm::dvec3(p[0], p[1], p[2]) - centroid);
                if (d > 0.0 && std::isfinite(d))
                    lm_dists.push_back(d);
            }
            const double lm_med = lm_dists.empty() ? 0.0 : median_value(lm_dists);
            // Floor capture radius by landmark scale so near-rotational captures never disable F.
            sfm_capture_radius_ = static_cast<float>(std::max(cam_med, 0.25 * lm_med));
        }
        float sky_prior_coverage = 0.0f;
        if (has_sky_prior() && sky_prior_p_cpu_.size() == static_cast<size_t>(kParallaxBins)) {
            double weighted_sky = 0.0;
            double total_omega = 0.0;
            for (int j = 0; j < kParallaxElBins; ++j) {
                const double el = (j + 0.5) / kParallaxElBins * kPi - 0.5 * kPi;
                const double omega = std::cos(el);
                for (int i = 0; i < kParallaxAzBins; ++i) {
                    const size_t b = static_cast<size_t>(j * kParallaxAzBins + i);
                    weighted_sky += omega * static_cast<double>(sky_prior_p_cpu_[b]);
                    total_omega += omega;
                }
            }
            if (total_omega > 0.0)
                sky_prior_coverage = static_cast<float>(weighted_sky / total_omega);
        }
        // Only veto enclosure when the solid-angle sky prior confirms substantial open sky (>= 5% of sphere,
        // matching the narrow-sky threshold in solve_sky_parallax_prior); predominantly roofed/tunnel captures
        // (>50% upper/lower, >25% zenith) with only a narrow sky slit stay enclosed.
        sfm_enclosed_ = sky_prior_coverage < 0.05f && upper > half * views / 2 && lower > half * views / 2 &&
                        zenith > az_bins * kZenithRows * views / 4;
        sfm_view_count_ = cameras.size();
        sfm_photo_count_ = photographs.size();
        update_sfm_refinement_horizon(refinement_horizon);
        sfm_points_ = means.clone().contiguous();
        LOG_INFO("SfM solid angle coverage upper={:.3f} lower={:.3f} zenith={:.3f} enclosed={} r_cap={:.2f} bootstrap={} from {} centers",
                 double(upper) / (half * views), double(lower) / (half * views),
                 double(zenith) / (az_bins * kZenithRows * views), sfm_enclosed_, sfm_capture_radius_,
                 sfm_bootstrap_steps_, views);
    }

    void BackgroundSH::prune_sfm_support_by_opacity(
        const Tensor& opacity_raw,
        const std::vector<std::shared_ptr<lfs::core::Camera>>* cameras) {
        if (!sfm_points_.is_valid() || !opacity_raw.is_valid())
            return;
        const size_t n = sfm_points_.shape()[0];
        if (n == 0 || opacity_raw.numel() != n || opacity_raw.dtype() != DataType::Float32) {
            LOG_WARN("prune_sfm_support_by_opacity skipped: mismatch n={} opacity_numel={}", n, opacity_raw.numel());
            return;
        }
        const auto pts_cpu = sfm_points_.cpu().contiguous();
        const auto op_cpu = opacity_raw.cpu().contiguous();
        const float* pts = pts_cpu.ptr<float>();
        const float* op = op_cpu.ptr<float>();
        std::vector<float> kept;
        kept.reserve(n * 3);
        for (size_t i = 0; i < n; ++i) {
            if (op[i] > -4.5f) {
                kept.push_back(pts[3 * i + 0]);
                kept.push_back(pts[3 * i + 1]);
                kept.push_back(pts[3 * i + 2]);
            }
        }
        const size_t kept_n = kept.size() / 3;
        if (kept_n < n && kept_n >= 2048) {
            Tensor pruned = Tensor::from_vector(kept, {kept_n, 3}, Device::CUDA).contiguous();
            if (cameras != nullptr && !cameras->empty()) {
                set_sfm_support(*cameras, pruned, sfm_refinement_horizon_);
            } else {
                sfm_points_ = std::move(pruned);
            }
        } else if (kept_n < 2048) {
            sfm_points_ = {};
            sfm_view_count_ = 0;
            sfm_photo_count_ = 0;
            sfm_bootstrap_steps_ = 0;
            sfm_refinement_horizon_ = 0;
            sfm_enclosed_ = false;
            sfm_capture_radius_ = 0.0f;
            LOG_WARN("Cleared SfM support after opacity pruning kept {} / {} landmarks", kept_n, n);
        }
    }

    SfmSeedRejection BackgroundSH::reject_sfm_seeds(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                                    const Tensor& means,
                                                    const Tensor& sh0,
                                                    const std::span<const std::array<float, 3>> centers,
                                                    const float unresolved_radius,
                                                    Tensor* const model_opacity,
                                                    const bool prune_support) {
        SfmSeedRejection result;
        if (!means.is_valid() || means.ndim() != 2 || means.shape()[0] == 0)
            return result;
        const size_t n = static_cast<size_t>(means.shape()[0]);
        LFS_ASSERT_MSG(!model_opacity || (model_opacity->is_valid() && model_opacity->numel() == n),
                       "SfM seed rejection needs one model logit per seed");
        Tensor rejection = Tensor::zeros({n, 1}, Device::CUDA, DataType::Float32);
        if (has_sfm_support())
            result.unresolved = reject_unresolved_seeds(means, rejection, unresolved_radius);
        // Use the current SfM capture radius when available (falling back to unresolved_radius);
        // pruning below refreshes sfm_capture_radius_ on the surviving support points.
        const float capture_radius =
            has_sfm_support() && sfm_capture_radius_ > 0.0f ? sfm_capture_radius_ : unresolved_radius;
        if (sh0.is_valid())
            result.sky = filter_sfm_sky_init_points(means, sh0, rejection, centers, capture_radius);
        if (result.unresolved + result.sky == 0)
            return result;
        if (has_sfm_support() && prune_support)
            prune_sfm_support_by_opacity(rejection, &cameras);
        if (model_opacity)
            model_opacity->masked_fill_((rejection < 0.0f).reshape(model_opacity->shape()), -10.0f);
        return result;
    }

    bool BackgroundSH::build_sfm_sky_masks(const lfs::core::Camera& camera,
                                           const Tensor& photo_chw,
                                           Tensor& fg_seal_out,
                                           Tensor& fg_bwd_out,
                                           Tensor& seal_depth_out,
                                           const Tensor& validity) const {
        if ((!has_sky_prior() && !has_sfm_support()) || !photo_chw.is_valid() || photo_chw.device() != Device::CUDA ||
            (photo_chw.dtype() != DataType::Float32 && photo_chw.dtype() != DataType::UInt8) ||
            photo_chw.ndim() != 3 || photo_chw.shape()[0] != 3) {
            return false;
        }
        auto view = sky_camera(camera);
        scale_background_ray_camera(view, static_cast<int>(photo_chw.shape()[2]), static_cast<int>(photo_chw.shape()[1]));
        if ((view.model != sky::kModelPinhole && !view.calibrated) ||
            !kernels::finite_intrinsics(view) ||
            (view.calibrated && !(view.radial_limit > 0.0f)))
            return false;
        const auto height = static_cast<size_t>(view.height);
        const auto width = static_cast<size_t>(view.width);
        if (height == 0 || width == 0)
            return false;

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rays = kernels::cache_camera_rays(view, stream);
        camera.world_view_transform().sync_to_stream(stream);
        values_.sync_to_stream(stream);
        const Tensor photo_in = contiguous_on(photo_chw, stream);
        const kernels::PhotoCHW photo(photo_in.data_ptr(), photo_in.dtype() == DataType::UInt8);

        Tensor validity_u8;
        if (validity.is_valid() && validity.numel() > 0) {
            Tensor normalized = validity;
            if (normalized.ndim() == 3 && normalized.shape()[0] == 1)
                normalized = normalized.squeeze(0);
            if (normalized.ndim() != 2 || normalized.shape() != lfs::core::TensorShape{height, width}) {
                static std::atomic<bool> warned_shape{false};
                if (!warned_shape.exchange(true, std::memory_order_relaxed))
                    LOG_WARN("SfM sky validity shape does not match {}x{} view; skipping SfM sky labels", width, height);
                return false;
            } else if (normalized.dtype() != DataType::Float32 && normalized.dtype() != DataType::UInt8 &&
                       normalized.dtype() != DataType::Bool) {
                static std::atomic<bool> warned_dtype{false};
                if (!warned_dtype.exchange(true, std::memory_order_relaxed))
                    LOG_WARN("SfM sky validity has unsupported dtype; skipping SfM sky labels");
                return false;
            } else if (normalized.dtype() == DataType::UInt8 && normalized.device() == Device::CUDA &&
                       normalized.is_contiguous()) {
                normalized.sync_to_stream(stream);
                validity_u8 = normalized;
            } else {
                const lfs::core::CUDAStreamGuard stream_guard(stream);
                if (normalized.device() != Device::CUDA)
                    normalized = normalized.to(Device::CUDA, stream);
                else
                    normalized.sync_to_stream(stream);
                if (normalized.dtype() == DataType::Float32) {
                    normalized = normalized.ge(0.5f).to(DataType::UInt8);
                } else if (normalized.dtype() == DataType::Bool) {
                    normalized = normalized.to(DataType::UInt8);
                }
                if (!normalized.is_contiguous())
                    normalized = normalized.contiguous();
                validity_u8 = normalized;
                make_home(validity_u8, stream);
                validity_u8.sync_to_stream(stream);
            }
        }
        const uint8_t* valid_ptr = validity_u8.is_valid() ? validity_u8.ptr<uint8_t>() : nullptr;

        auto ensure_u8 = [&](Tensor& t) {
            if (!t.is_valid() || t.device() != Device::CUDA || t.dtype() != DataType::UInt8 ||
                t.shape() != lfs::core::TensorShape{height, width}) {
                t = Tensor::empty({height, width}, Device::CUDA, DataType::UInt8);
            }
            make_home(t, stream);
        };
        ensure_u8(sfm_raw_scratch_);
        ensure_u8(sfm_clear_scratch_);
        ensure_u8(fg_seal_out);
        ensure_u8(fg_bwd_out);
        if (!seal_depth_out.is_valid() || seal_depth_out.device() != Device::CUDA ||
            seal_depth_out.dtype() != DataType::Float32 ||
            seal_depth_out.shape() != lfs::core::TensorShape{height, width}) {
            seal_depth_out = Tensor::empty({height, width}, Device::CUDA, DataType::Float32);
        }
        make_home(seal_depth_out, stream);

        // Unified geometric SfM sky classification across all pinhole and calibrated lens models.
        constexpr size_t side = kernels::kSupportPatch;
        const size_t cols = (width + side - 1) / side;
        const size_t rows = (height + side - 1) / side;
        const size_t patches = cols * rows;
        if (!sfm_patch_scratch_.is_valid() || sfm_patch_scratch_.numel() < patches * 12)
            sfm_patch_scratch_ = Tensor::empty({patches * 12}, Device::CUDA, DataType::Float32);
        make_home(sfm_patch_scratch_, stream);

        // Resolution-scaled 2x-extent support grid keeps landmark density per support cell
        // invariant between 1600w and 4K (16px at <=1066p, 32px at 2160p).
        const int min_dim = static_cast<int>(std::min(width, height));
        const int sup_scale = std::max(1, static_cast<int>(std::lround(static_cast<float>(min_dim) / 1066.0f)));
        const int scols = (static_cast<int>(cols) + sup_scale - 1) / sup_scale;
        const int srows = (static_cast<int>(rows) + sup_scale - 1) / sup_scale;
        const int off_x = scols / 2;
        const int off_y = srows / 2;
        const size_t ex_cells = static_cast<size_t>(scols + 2 * off_x) * static_cast<size_t>(srows + 2 * off_y);
        const size_t scells = static_cast<size_t>(scols) * static_cast<size_t>(srows);
        const size_t links_u32 = (patches + 1u) / 2u;
        const size_t patch_sup_words = (patches + 31u) / 32u;
        const size_t u32_needed = 2u * ex_cells + static_cast<size_t>(2 * scols) + 128u + links_u32 + patch_sup_words;
        const size_t u8_needed = scells + 2u * patches;
        if (!sfm_geom_u32_.is_valid() || sfm_geom_u32_.numel() < u32_needed)
            sfm_geom_u32_ = Tensor::empty({u32_needed}, Device::CUDA, DataType::Int32);
        if (!sfm_geom_u8_.is_valid() || sfm_geom_u8_.numel() < u8_needed)
            sfm_geom_u8_ = Tensor::empty({u8_needed}, Device::CUDA, DataType::UInt8);
        if (!sfm_geom_plane_z_.is_valid() || sfm_geom_plane_z_.numel() < scells)
            sfm_geom_plane_z_ = Tensor::empty({scells}, Device::CUDA, DataType::Float32);
        if (!sfm_geom_dome_.is_valid() || sfm_geom_dome_.numel() < patches * 4u)
            sfm_geom_dome_ = Tensor::empty({patches * 4u}, Device::CUDA, DataType::Float32);
        if (!sfm_geom_gain_.is_valid() || sfm_geom_gain_.numel() < 2u)
            sfm_geom_gain_ = Tensor::empty({2u}, Device::CUDA, DataType::Float32);
        make_home(sfm_geom_u32_, stream);
        make_home(sfm_geom_u8_, stream);
        make_home(sfm_geom_plane_z_, stream);
        make_home(sfm_geom_dome_, stream);
        make_home(sfm_geom_gain_, stream);

        kernels::SfmMultiViewThumbs mv_thumbs{};
        if (mv_thumb_count_ >= 3 && mv_thumb_cams_.is_valid() && mv_thumb_rgb_.is_valid()) {
            mv_thumb_cams_.sync_to_stream(stream);
            mv_thumb_rgb_.sync_to_stream(stream);
            mv_thumbs = kernels::SfmMultiViewThumbs{
                .cams = reinterpret_cast<const kernels::SfmThumbCamera*>(mv_thumb_cams_.ptr<int32_t>()),
                .rgb = mv_thumb_rgb_.ptr<uint8_t>(),
                .count = mv_thumb_count_};
        }

        auto* u32_base = reinterpret_cast<uint32_t*>(sfm_geom_u32_.ptr<int32_t>());
        auto* u8_base = sfm_geom_u8_.ptr<uint8_t>();
        auto* gain_hist_ptr = u32_base + 2u * ex_cells + static_cast<size_t>(2 * scols);
        const kernels::SfmSupportGeometry geom{
            .sup_scale = sup_scale,
            .scols = scols,
            .srows = srows,
            .off_x = off_x,
            .off_y = off_y,
            .max_finite_depth = (sfm_capture_radius_ > 0.0f) ? 8.0f * sfm_capture_radius_ : 0.0f,
            .sup_count = u32_base,
            .sup_zmin_bits = u32_base + ex_cells,
            .edge_hits = u32_base + 2u * ex_cells,
            .cell_flags = u8_base,
            .cell_plane_z = sfm_geom_plane_z_.ptr<float>(),
            .patch_dome = reinterpret_cast<float4*>(sfm_geom_dome_.ptr<float>()),
            .gain_hist = gain_hist_ptr,
            .photo_gain = sfm_geom_gain_.ptr<float>(),
            .flood_links = reinterpret_cast<uint16_t*>(gain_hist_ptr + 128u),
            .flood_a = u8_base + scells,
            .flood_b = u8_base + scells + patches,
            .patch_sup = gain_hist_ptr + 128u + links_u32,
            .mv_thumbs = mv_thumbs};

        const float* points_ptr = nullptr;
        int points_count = 0;
        if (has_sfm_support()) {
            sfm_points_.sync_to_stream(stream);
            points_ptr = sfm_points_.ptr<float>();
            points_count = static_cast<int>(sfm_points_.shape()[0]);
        }
        kernels::SfmSkyPriorGrid prior{};
        const kernels::SfmSkyPriorGrid* prior_ptr = nullptr;
        if (has_sky_prior()) {
            sky_prior_p_.sync_to_stream(stream);
            sky_prior_rgb_.sync_to_stream(stream);
            prior = kernels::SfmSkyPriorGrid{
                .p_sky = sky_prior_p_.ptr<float>(),
                .rgb_sky = sky_prior_rgb_.ptr<float>(),
                .e1 = {sky_frame_e1_[0], sky_frame_e1_[1], sky_frame_e1_[2]},
                .e2 = {sky_frame_e2_[0], sky_frame_e2_[1], sky_frame_e2_[2]},
                .u = {sky_frame_u_[0], sky_frame_u_[1], sky_frame_u_[2]},
                .az_bins = kParallaxAzBins,
                .el_bins = kParallaxElBins};
            prior_ptr = &prior;
        }
        const float* sh_ptr = (values_.is_valid() && !is_closed_black()) ? values_.ptr<float>() : nullptr;
        const bool enclosed = has_sfm_support() && sfm_enclosed_;
        kernels::launch_sfm_ray_labels(
            view, make_float3(up_axis_[0], up_axis_[1], up_axis_[2]),
            points_ptr, points_count, enclosed,
            sfm_patch_scratch_.ptr<float>(), photo, sfm_raw_scratch_.ptr<uint8_t>(),
            sfm_clear_scratch_.ptr<uint8_t>(), fg_seal_out.ptr<uint8_t>(), fg_bwd_out.ptr<uint8_t>(),
            seal_depth_out.ptr<float>(), stream, refinement_weight() > 0.f, sh_ptr, degree_, prior_ptr,
            &geom, valid_ptr, residual_grid(stream));
        if (enclosed) {
            // The enclosure label conveys no depth. Fit geometry for
            // one pass before asking it to cover the whole image. An
            // explicit coverage loss needs no random backdrop here.
            fg_seal_out.zero_();
            if (step_ < static_cast<std::int64_t>(sfm_view_count_))
                seal_depth_out.zero_();
        }
        return true;
    }

    void BackgroundSH::accumulate_sky_floater_votes(
        const Tensor& means,
        const Tensor& raw_opacities,
        const Tensor& zone_flags,
        const Tensor& core_mask,
        const lfs::core::Camera& camera,
        const Tensor& seal_depth,
        const Tensor& fg_bwd,
        const Tensor& rendered_alpha,
        const Tensor& rendered_depth,
        const std::array<float, 3>& cap_center,
        const float min_cap_radius,
        Tensor& vis_cnt,
        Tensor& sky_cnt,
        Tensor& fg_cnt) const {
        if (!means.is_valid() || !raw_opacities.is_valid() || !seal_depth.is_valid() || !fg_bwd.is_valid() ||
            !vis_cnt.is_valid() || !sky_cnt.is_valid() || !fg_cnt.is_valid())
            return;
        // Pinholes and calibrated native lenses, whose GUT and FastGS depth (camera z through a perspective lens, the
        // ray distance through a fisheye) project_camera_point gives the kernel to compare.
        auto view = sky_camera(camera);
        if (fg_bwd.ndim() != 2 && !(fg_bwd.ndim() == 3 && fg_bwd.shape()[0] == 1))
            return;
        scale_background_ray_camera(view, static_cast<int>(fg_bwd.shape()[fg_bwd.ndim() - 1]),
                                    static_cast<int>(fg_bwd.shape()[fg_bwd.ndim() - 2]));
        if (view.model != sky::kModelPinhole && !view.calibrated)
            return;
        const size_t n = static_cast<size_t>(means.shape()[0]);
        const size_t img_pix = static_cast<size_t>(view.width) * static_cast<size_t>(view.height);
        if (n == 0 || img_pix == 0 || means.device() != Device::CUDA || raw_opacities.device() != Device::CUDA ||
            seal_depth.device() != Device::CUDA || fg_bwd.device() != Device::CUDA ||
            vis_cnt.device() != Device::CUDA || sky_cnt.device() != Device::CUDA || fg_cnt.device() != Device::CUDA ||
            vis_cnt.dtype() != DataType::Int32 || sky_cnt.dtype() != DataType::Int32 ||
            fg_cnt.dtype() != DataType::Int32 || vis_cnt.numel() < n || sky_cnt.numel() < n || fg_cnt.numel() < n ||
            raw_opacities.numel() < n || seal_depth.dtype() != DataType::Float32 || seal_depth.numel() != img_pix ||
            fg_bwd.dtype() != DataType::UInt8 || fg_bwd.numel() != img_pix)
            return;
        const auto& cam_pos = camera.cam_position();
        if (!cam_pos.is_valid() || cam_pos.device() != Device::CUDA || cam_pos.numel() < 3)
            return;
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rays = kernels::cache_camera_rays(view, stream);
        camera.world_view_transform().sync_to_stream(stream);
        cam_pos.sync_to_stream(stream);
        const float up_v[3] = {up_axis_[0], up_axis_[1], up_axis_[2]};
        const float cap_c[3] = {cap_center[0], cap_center[1], cap_center[2]};
        means.sync_to_stream(stream);
        raw_opacities.sync_to_stream(stream);
        seal_depth.sync_to_stream(stream);
        fg_bwd.sync_to_stream(stream);
        Tensor alpha_c, depth_c;
        const float* ra_ptr = nullptr;
        const float* rd_ptr = nullptr;
        if (rendered_alpha.is_valid() && rendered_depth.is_valid() &&
            rendered_alpha.device() == Device::CUDA && rendered_depth.device() == Device::CUDA &&
            rendered_alpha.dtype() == DataType::Float32 && rendered_depth.dtype() == DataType::Float32 &&
            rendered_alpha.numel() == img_pix && rendered_depth.numel() == img_pix) {
            alpha_c = contiguous_on(rendered_alpha, stream);
            depth_c = contiguous_on(rendered_depth, stream);
            ra_ptr = alpha_c.ptr<float>();
            rd_ptr = depth_c.ptr<float>();
        }
        const uint8_t* zf_ptr = nullptr;
        int zf_n = 0;
        if (zone_flags.is_valid() && zone_flags.dtype() == DataType::UInt8 && zone_flags.numel() >= n) {
            zone_flags.sync_to_stream(stream);
            zf_ptr = zone_flags.ptr<uint8_t>();
            zf_n = static_cast<int>(zone_flags.numel());
        }
        const bool* cm_ptr = nullptr;
        int cm_n = 0;
        if (core_mask.is_valid() && core_mask.dtype() == DataType::Bool && core_mask.numel() >= n) {
            core_mask.sync_to_stream(stream);
            cm_ptr = core_mask.ptr<bool>();
            cm_n = static_cast<int>(core_mask.numel());
        }
        make_home(vis_cnt, stream);
        make_home(sky_cnt, stream);
        make_home(fg_cnt, stream);
        kernels::launch_accumulate_sky_floater_votes(
            means.ptr<float>(), raw_opacities.ptr<float>(), zf_ptr, zf_n, cm_ptr, cm_n, n, view,
            seal_depth.ptr<float>(), fg_bwd.ptr<uint8_t>(), ra_ptr, rd_ptr, camera.cam_position_ptr(), cap_c,
            min_cap_radius, up_v,
            reinterpret_cast<uint32_t*>(vis_cnt.ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(sky_cnt.ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(fg_cnt.ptr<int32_t>()), stream);
    }

    size_t BackgroundSH::suppress_sky_floaters(
        const Tensor& means,
        const Tensor& sh0,
        Tensor& raw_opacities,
        const Tensor& vis_cnt,
        const Tensor& sky_cnt,
        const Tensor& fg_cnt,
        const std::array<float, 3>& cap_center,
        const int min_vis,
        const float min_sky_ratio,
        const float far_uncond_radius) const {
        if (!means.is_valid() || !sh0.is_valid() || !raw_opacities.is_valid() || !values_.is_valid() ||
            !vis_cnt.is_valid() || !sky_cnt.is_valid() || !fg_cnt.is_valid())
            return 0;
        const size_t n = static_cast<size_t>(means.shape()[0]);
        if (n == 0 || means.device() != Device::CUDA || sh0.device() != Device::CUDA ||
            raw_opacities.device() != Device::CUDA || vis_cnt.device() != Device::CUDA ||
            sky_cnt.device() != Device::CUDA || fg_cnt.device() != Device::CUDA ||
            vis_cnt.dtype() != DataType::Int32 || sky_cnt.dtype() != DataType::Int32 ||
            fg_cnt.dtype() != DataType::Int32 || sh0.shape()[0] < n || raw_opacities.numel() < n ||
            vis_cnt.numel() < n || sky_cnt.numel() < n || fg_cnt.numel() < n)
            return 0;
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        means.sync_to_stream(stream);
        sh0.sync_to_stream(stream);
        raw_opacities.sync_to_stream(stream);
        values_.sync_to_stream(stream);
        vis_cnt.sync_to_stream(stream);
        sky_cnt.sync_to_stream(stream);
        fg_cnt.sync_to_stream(stream);

        Tensor killed_gpu = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        make_home(killed_gpu, stream);
        const auto res = residual_grid(stream);
        const bool use_res = res.res_rgb != nullptr;
        const float cap_c[3] = {cap_center[0], cap_center[1], cap_center[2]};
        kernels::launch_suppress_sky_floaters(
            means.ptr<float>(), sh0.ptr<float>(), raw_opacities.ptr<float>(),
            reinterpret_cast<const uint32_t*>(vis_cnt.ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(sky_cnt.ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(fg_cnt.ptr<int32_t>()),
            n, values_.ptr<float>(), degree_, use_res ? &res : nullptr, cap_c, min_vis, min_sky_ratio,
            far_uncond_radius,
            reinterpret_cast<uint32_t*>(killed_gpu.ptr<int32_t>()), stream);
        const auto killed_cpu = killed_gpu.cpu().contiguous();
        return static_cast<size_t>(static_cast<uint32_t>(killed_cpu.ptr<int32_t>()[0]));
    }

    bool BackgroundSH::accumulate_sfm_sky_evidence(
        const Tensor& means,
        const Tensor& raw_opacities,
        const lfs::core::Camera& camera,
        const Tensor& raw_render_chw,
        const Tensor& corr_render_chw,
        const Tensor& photo_chw,
        const Tensor& seal_depth,
        const Tensor& valid_mask,
        const Tensor& rendered_alpha,
        const Tensor& rendered_depth,
        Tensor& vis_cnt,
        Tensor& sky_cnt,
        Tensor& fg_cnt,
        const Tensor& fg_bwd_mask, const Tensor& corrected_sky,
        const FastRasterizeContext* render,
        const Tensor& log_scales,
        const Tensor& rotations) const {
        if (!means.is_valid() || !raw_opacities.is_valid() || !values_.is_valid() ||
            !raw_render_chw.is_valid() || !corr_render_chw.is_valid() || !photo_chw.is_valid() ||
            !seal_depth.is_valid() || !rendered_alpha.is_valid() || !rendered_depth.is_valid() ||
            !vis_cnt.is_valid() || !sky_cnt.is_valid() || !fg_cnt.is_valid())
            return false;
        if (raw_render_chw.device() != Device::CUDA || corr_render_chw.device() != Device::CUDA ||
            photo_chw.device() != Device::CUDA || raw_render_chw.dtype() != DataType::Float32 ||
            (corr_render_chw.dtype() != DataType::Float32 && corr_render_chw.dtype() != DataType::Float16) ||
            (photo_chw.dtype() != DataType::Float32 && photo_chw.dtype() != DataType::UInt8) ||
            raw_render_chw.ndim() != 3 || raw_render_chw.shape()[0] != 3 ||
            corr_render_chw.ndim() != 3 || corr_render_chw.shape()[0] != 3 ||
            photo_chw.ndim() != 3 || photo_chw.shape()[0] != 3)
            return false;
        // Pinholes and calibrated native lenses, whose GUT and FastGS depth (camera z through a perspective lens, the
        // ray distance through a fisheye) project_camera_point gives the kernel to compare.
        auto view = sky_camera(camera);
        scale_background_ray_camera(view, static_cast<int>(raw_render_chw.shape()[2]), static_cast<int>(raw_render_chw.shape()[1]));
        if (render) {
            view.mip_filter = render->mip_filter;
            if (camera.has_rolling_shutter()) {
                view.shutter = render->forward_ctx.rolling.params;
                view.fx = render->focal_x;
                view.fy = render->focal_y;
                view.cx = render->center_x;
                view.cy = render->center_y;
            }
            const auto& lens = render->forward_ctx.lens;
            if (lens.domain_limit > 0.0f)
                view.radial_limit = lens.domain_limit;
            view.render_min_dx = lens.render_min_dx;
            view.render_max_dx = lens.render_max_dx;
            view.render_min_dy = lens.render_min_dy;
            view.render_max_dy = lens.render_max_dy;
        }
        if (view.model != sky::kModelPinhole && !view.calibrated)
            return false;
        if (means.ndim() != 2 || means.shape()[1] != 3)
            return false;
        const size_t n = static_cast<size_t>(means.shape()[0]);
        const size_t img_h = static_cast<size_t>(view.height);
        const size_t img_w = static_cast<size_t>(view.width);
        const size_t img_pix = img_h * img_w;
        if (n == 0 || img_pix == 0 ||
            raw_render_chw.shape()[1] != img_h || raw_render_chw.shape()[2] != img_w ||
            corr_render_chw.shape()[1] != img_h || corr_render_chw.shape()[2] != img_w ||
            photo_chw.shape()[1] != img_h || photo_chw.shape()[2] != img_w ||
            seal_depth.device() != Device::CUDA || seal_depth.dtype() != DataType::Float32 ||
            seal_depth.numel() != img_pix ||
            rendered_alpha.device() != Device::CUDA || rendered_depth.device() != Device::CUDA ||
            rendered_alpha.dtype() != DataType::Float32 || rendered_depth.dtype() != DataType::Float32 ||
            rendered_alpha.numel() != img_pix || rendered_depth.numel() != img_pix ||
            means.device() != Device::CUDA || means.dtype() != DataType::Float32 ||
            raw_opacities.device() != Device::CUDA || raw_opacities.dtype() != DataType::Float32 ||
            vis_cnt.device() != Device::CUDA || sky_cnt.device() != Device::CUDA ||
            fg_cnt.device() != Device::CUDA || vis_cnt.dtype() != DataType::Int32 ||
            sky_cnt.dtype() != DataType::Int32 || fg_cnt.dtype() != DataType::Int32 ||
            raw_opacities.numel() < n || vis_cnt.numel() < n || sky_cnt.numel() < n || fg_cnt.numel() < n)
            return false;
        const auto& cam_pos = camera.cam_position();
        if (!cam_pos.is_valid() || cam_pos.device() != Device::CUDA || cam_pos.numel() < 3)
            return false;
        if (fg_bwd_mask.is_valid() &&
            (fg_bwd_mask.device() != Device::CUDA || fg_bwd_mask.dtype() != DataType::UInt8 ||
             fg_bwd_mask.numel() != img_pix))
            return false;
        if (valid_mask.is_valid() &&
            (valid_mask.device() != Device::CUDA || valid_mask.numel() != img_pix))
            return false;
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rays = kernels::cache_camera_rays(view, stream);
        camera.world_view_transform().sync_to_stream(stream);
        cam_pos.sync_to_stream(stream);
        const float up_v[3] = {up_axis_[0], up_axis_[1], up_axis_[2]};
        const Tensor means_in = contiguous_on(means, stream);
        const Tensor raw_opacities_in = contiguous_on(raw_opacities, stream);
        values_.sync_to_stream(stream);
        Tensor sky_in;
        if (corrected_sky.is_valid()) {
            if (corrected_sky.device() != Device::CUDA || corrected_sky.shape() != photo_chw.shape() ||
                (corrected_sky.dtype() != DataType::Float32 && corrected_sky.dtype() != DataType::Float16))
                return false;
            sky_in = contiguous_on(corrected_sky, stream);
        }
        const Tensor raw_in = contiguous_on(raw_render_chw, stream);
        const Tensor corr_in = contiguous_on(corr_render_chw, stream);
        const Tensor photo_in = contiguous_on(photo_chw, stream);
        const kernels::PhotoCHW photo(photo_in.data_ptr(), photo_in.dtype() == DataType::UInt8);
        const Tensor sd_c = contiguous_on(seal_depth, stream);
        const float* const sd_ptr = sd_c.ptr<float>();
        Tensor fg_bwd_c;
        const uint8_t* fg_bwd_ptr = nullptr;
        if (fg_bwd_mask.is_valid()) {
            fg_bwd_c = contiguous_on(fg_bwd_mask, stream);
            fg_bwd_ptr = fg_bwd_c.ptr<uint8_t>();
        }
        Tensor vm_c;
        const float* vm_ptr = nullptr;
        if (valid_mask.is_valid()) {
            valid_mask.sync_to_stream(stream);
            if (valid_mask.dtype() == DataType::Float32 && valid_mask.is_contiguous()) {
                vm_ptr = valid_mask.ptr<float>();
            } else {
                const lfs::core::CUDAStreamGuard stream_guard(stream);
                vm_c = valid_mask.to(DataType::Float32).contiguous();
                vm_ptr = vm_c.ptr<float>();
            }
        }
        const Tensor alpha_c = contiguous_on(rendered_alpha, stream);
        const Tensor depth_c = contiguous_on(rendered_depth, stream);
        const float* const ra_ptr = alpha_c.ptr<float>();
        const float* const rd_ptr = depth_c.ptr<float>();
        const auto res = residual_grid(stream);
        const bool use_res = res.res_rgb != nullptr;
        make_home(vis_cnt, stream);
        make_home(sky_cnt, stream);
        make_home(fg_cnt, stream);
        Tensor scales_c;
        const float* scales_ptr = nullptr;
        Tensor rots_c;
        const float* rots_ptr = nullptr;
        if (log_scales.is_valid() && rotations.is_valid() &&
            log_scales.device() == Device::CUDA && rotations.device() == Device::CUDA &&
            log_scales.dtype() == DataType::Float32 && rotations.dtype() == DataType::Float32 &&
            log_scales.ndim() == 2 && log_scales.shape()[0] >= n && log_scales.shape()[1] == 3 &&
            rotations.ndim() == 2 && rotations.shape()[0] >= n && rotations.shape()[1] == 4) {
            scales_c = contiguous_on(log_scales, stream);
            rots_c = contiguous_on(rotations, stream);
            scales_ptr = scales_c.ptr<float>();
            rots_ptr = rots_c.ptr<float>();
        }
        kernels::launch_accumulate_sfm_sky_evidence(
            means_in.ptr<float>(), raw_opacities_in.ptr<float>(), n, view,
            values_.ptr<float>(), degree_, use_res ? &res : nullptr,
            raw_in.ptr<float>(), kernels::FloatImageView(corr_in), photo,
            sd_ptr, fg_bwd_ptr, vm_ptr, ra_ptr, rd_ptr, camera.cam_position_ptr(), up_v,
            reinterpret_cast<uint32_t*>(vis_cnt.ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(sky_cnt.ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(fg_cnt.ptr<int32_t>()), stream, kernels::FloatImageView(sky_in),
            scales_ptr, rots_ptr);
        return true;
    }

    size_t BackgroundSH::suppress_sfm_sky_redundant(
        Tensor& raw_opacities,
        const Tensor& vis_cnt,
        const Tensor& sky_cnt,
        const Tensor& fg_cnt,
        const int min_vis,
        const int min_sky_hits,
        const int min_sky_to_fg_ratio,
        const Tensor& frozen_mask) const {
        if (!raw_opacities.is_valid() || !vis_cnt.is_valid() || !sky_cnt.is_valid() || !fg_cnt.is_valid())
            return 0;
        const size_t n = static_cast<size_t>(raw_opacities.numel());
        if (n == 0 || raw_opacities.device() != Device::CUDA || vis_cnt.device() != Device::CUDA ||
            sky_cnt.device() != Device::CUDA || fg_cnt.device() != Device::CUDA ||
            vis_cnt.dtype() != DataType::Int32 || sky_cnt.dtype() != DataType::Int32 ||
            fg_cnt.dtype() != DataType::Int32 || vis_cnt.numel() < n || sky_cnt.numel() < n ||
            fg_cnt.numel() < n)
            return 0;
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        raw_opacities.sync_to_stream(stream);
        vis_cnt.sync_to_stream(stream);
        sky_cnt.sync_to_stream(stream);
        fg_cnt.sync_to_stream(stream);
        Tensor frozen_c;
        const bool* frozen_ptr = nullptr;
        size_t frozen_n = 0;
        if (frozen_mask.is_valid() && frozen_mask.device() == Device::CUDA &&
            frozen_mask.dtype() == DataType::Bool && frozen_mask.numel() > 0) {
            frozen_c = contiguous_on(frozen_mask, stream);
            frozen_ptr = frozen_c.ptr<bool>();
            frozen_n = static_cast<size_t>(frozen_c.numel());
        }
        Tensor killed_gpu = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        make_home(killed_gpu, stream);
        kernels::launch_suppress_sfm_sky_redundant(
            raw_opacities.ptr<float>(),
            reinterpret_cast<const uint32_t*>(vis_cnt.ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(sky_cnt.ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(fg_cnt.ptr<int32_t>()),
            n, min_vis, min_sky_hits, min_sky_to_fg_ratio,
            reinterpret_cast<uint32_t*>(killed_gpu.ptr<int32_t>()), stream, frozen_ptr, frozen_n);
        const auto killed_cpu = killed_gpu.cpu().contiguous();
        return static_cast<size_t>(static_cast<uint32_t>(killed_cpu.ptr<int32_t>()[0]));
    }

    void BackgroundSH::step() {
        ++step_;
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const double bc1 = 1.0 - std::pow(static_cast<double>(config_.beta1), static_cast<double>(step_));
        const double bc2 = 1.0 - std::pow(static_cast<double>(config_.beta2), static_cast<double>(step_));
        const float lr_decay = 1.0f / (1.0f + static_cast<float>(step_ - 1) / 8000.0f);
        const kernels::BackgroundShAdam adam{
            .lr_dc = config_.lr_dc * lr_decay,
            .lr_rest = config_.lr_rest * lr_decay,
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

        const float strength = residual_strength();
        if (strength > 0.0f && has_residual_map() && res_grad_.is_valid() && res_hits_.is_valid()) {
            ++res_step_;
            const double r_bc1 = 1.0 - std::pow(static_cast<double>(config_.beta1), static_cast<double>(res_step_));
            const double r_bc2 = 1.0 - std::pow(static_cast<double>(config_.beta2), static_cast<double>(res_step_));
            const float res_lr_decay = std::max(0.20f, 1.0f / (1.0f + static_cast<float>(res_step_ - 1) / 8000.0f));
            if (confidence_.is_valid())
                make_home(confidence_, stream);
            const auto repeat = refinement_weight();
            if (repeat > 0.f && completed_residual_.is_valid())
                completed_residual_.sync_to_stream(stream);
            const kernels::SkyResidualAdam radam{
                .lr = 0.012f * res_lr_decay * strength,
                .beta1 = config_.beta1,
                .beta2 = config_.beta2,
                .eps = config_.eps,
                .bias_correction1_rcp = static_cast<float>(1.0 / r_bc1),
                .bias_correction2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(r_bc2)),
                .lambda_tv = 1.5e-6f,
                .tv_eps = 2.0e-3f,
                .lambda_l2 = 5.0e-7f,
                .min_hits = 0.25f,
                .unhit_decay = 0.9998f,
                .confidence = confidence_.is_valid() ? confidence_.ptr<float>() : nullptr,
                .consensus = repeat > 0.f && completed_residual_.is_valid() ? completed_residual_.ptr<float>() : nullptr,
                .repeat = repeat,
                .view_count = static_cast<float>(sfm_view_count_),
                .el_min = res_el_min_,
                .coefficients = values_.ptr<float>(),
                .reference = c_init_.ptr<float>(),
                .degree = degree_,
                .grid = residual_grid(stream)};
            make_home(res_state_, stream);
            make_home(res_grad_, stream);
            make_home(res_hits_, stream);
            kernels::launch_background_sh_res_adam(
                res_state_.ptr<float>(), res_grad_.ptr<float>(), res_hits_.ptr<float>(),
                res_width_, res_height_, radam, stream);
            if (confidence_.is_valid()) {
                if (res_step_ == 1 || res_step_ % 16 == 0 || !completed_residual_.is_valid())
                    complete_sphere();
                else
                    refresh_render_residual();
            }
        }
    }

    void BackgroundSH::zero_grad() {
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        make_home(grad_, stream);
        grad_.zero_();
        if (res_enabled_ && res_grad_.is_valid() && res_hits_.is_valid()) {
            make_home(res_grad_, stream);
            make_home(res_hits_, stream);
            res_grad_.zero_();
            res_hits_.zero_();
        }
    }

    void BackgroundSH::reset() {
        sfm_view_count_ = 0;
        sfm_photo_count_ = 0;
        sfm_bootstrap_steps_ = 0;
        sfm_refinement_horizon_ = 0;
        sfm_points_ = {};
        sfm_capture_radius_ = 0.0f;
        sfm_enclosed_ = false;
        sfm_patch_scratch_ = {};
        sfm_geom_u32_ = {};
        sfm_geom_u8_ = {};
        sfm_geom_plane_z_ = {};
        sfm_geom_dome_ = {};
        sfm_geom_gain_ = {};
        sky_votes_ = {};
        clear_multiview_thumbs();
        {
            const std::lock_guard lock(lens_fold_mutex_);
            lens_folds_.clear();
        }
        confidence_ = {};
        completed_residual_ = {};
        render_residual_ = {};
        completion_scratch_ = {};
        const auto k = static_cast<size_t>(num_coeffs());
        values_.zero_();
        grad_.zero_();
        c_init_ = Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32);
        up_axis_ = kDefaultUpAxis;
        y_sphere_ = build_sphere_floor_basis(degree_, up_axis_);
        step_ = 0;
        closed_black_ = false;
        sky_prior_p_cpu_.clear();
        sky_prior_rgb_cpu_.clear();
        sky_prior_p_ = {};
        sky_prior_rgb_ = {};
        res_enabled_ = false;
        res_use_prior_gate_ = false;
        res_width_ = 0;
        res_height_ = 0;
        res_step_ = 0;
        res_warmup_start_ = 0;
        res_warmup_ramp_ = 0;
        res_el_min_ = -0.04f;
        sky_frame_e1_ = {1.0f, 0.0f, 0.0f};
        sky_frame_e2_ = {0.0f, 0.0f, 1.0f};
        sky_frame_u_ = kDefaultUpAxis;
        res_state_ = {};
        res_grad_ = {};
        res_hits_ = {};
        res_baked_scratch_ = {};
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
        sky_prior_p_cpu_.clear();
        sky_prior_rgb_cpu_.clear();
        sky_prior_p_ = {};
        sky_prior_rgb_ = {};
        res_step_ = 0;
        if (res_state_.is_valid())
            res_state_.zero_();
        if (res_grad_.is_valid())
            res_grad_.zero_();
        if (res_hits_.is_valid())
            res_hits_.zero_();
        if (confidence_.is_valid())
            confidence_.zero_();
        completed_residual_ = {};
        render_residual_ = {};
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
        const bool has_res = has_residual_map();
        const bool has_prior = has_sky_prior();
        const bool extended = has_res || has_prior;
        const bool save_confidence = has_res && confidence_.is_valid();
        write_value(os, save_confidence ? kFormatVersionWithConfidence : (extended ? kFormatVersionWithResidualAndPrior : kFormatVersion));
        write_value(os, static_cast<std::int32_t>(degree_));
        write_value(os, static_cast<std::int64_t>(step_));
        os << values_;
        os << c_init_;
        write_value(os, up_axis_[0]);
        write_value(os, up_axis_[1]);
        write_value(os, up_axis_[2]);
        if (extended) {
            write_value(os, static_cast<std::uint8_t>(has_res ? 1u : 0u));
            write_value(os, static_cast<std::uint8_t>(has_prior ? 1u : 0u));
            for (float v : sky_frame_e1_)
                write_value(os, v);
            for (float v : sky_frame_e2_)
                write_value(os, v);
            for (float v : sky_frame_u_)
                write_value(os, v);
            if (has_res) {
                write_value(os, res_step_);
                write_value(os, res_warmup_start_);
                write_value(os, res_warmup_ramp_);
                write_value(os, static_cast<std::int32_t>(res_width_));
                write_value(os, static_cast<std::int32_t>(res_height_));
                write_value(os, res_el_min_);
                write_value(os, static_cast<std::uint8_t>(res_use_prior_gate_ ? 1u : 0u));
                os << res_state_;
                if (save_confidence)
                    os << confidence_;
                const bool has_baked = residual_strength() > 0.0f;
                write_value(os, static_cast<std::uint8_t>(has_baked ? 1u : 0u));
                if (has_baked) {
                    lfs::core::SkyboxSHSnapshot tmp_snap{};
                    bake_residual_to_snapshot(tmp_snap);
                    const auto h = static_cast<size_t>(res_height_);
                    const auto w = static_cast<size_t>(res_width_);
                    const Tensor baked_cpu = Tensor::from_vector(tmp_snap.res_rgb, {h, w, 3}, Device::CPU);
                    os << baked_cpu;
                }
            }
            if (has_prior) {
                os << sky_prior_p_;
                os << sky_prior_rgb_;
            }
        }
    }

    BackgroundSH::DecodedRecord BackgroundSH::deserialize_record(std::istream& is) {
        const auto version = read_value<std::uint32_t>(is, "sky format version");
        if (version != kFormatVersion && version != kFormatVersionWithResidual &&
            version != kFormatVersionWithResidualAndPrior && version != kFormatVersionWithConfidence)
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

        DecodedRecord rec{
            .degree = degree,
            .step = step,
            .values_cpu = values_cpu,
            .c_init_cpu = c_init_cpu,
            .up_axis = up_axis};

        if (version == kFormatVersionWithResidual) {
            rec.res_step = read_value<std::int64_t>(is, "sky res step");
            rec.res_width = read_value<std::int32_t>(is, "sky res width");
            rec.res_height = read_value<std::int32_t>(is, "sky res height");
            rec.res_el_min = read_value<float>(is, "sky res el_min");
            rec.res_use_prior_gate = read_value<std::uint8_t>(is, "sky res prior_gate") != 0u;
            for (float& v : rec.res_e1)
                v = read_value<float>(is, "sky res e1");
            for (float& v : rec.res_e2)
                v = read_value<float>(is, "sky res e2");
            for (float& v : rec.res_u)
                v = read_value<float>(is, "sky res u");
            Tensor res_state, res_baked;
            is >> res_state;
            is >> res_baked;
            if (!is || rec.res_step < 0 || !std::isfinite(rec.res_el_min) ||
                rec.res_width <= 0 || rec.res_height <= 0 ||
                rec.res_width > 4096 || rec.res_height > 2048 ||
                !std::isfinite(rec.res_e1[0]) || !std::isfinite(rec.res_e1[1]) || !std::isfinite(rec.res_e1[2]) ||
                !std::isfinite(rec.res_e2[0]) || !std::isfinite(rec.res_e2[1]) || !std::isfinite(rec.res_e2[2]) ||
                !std::isfinite(rec.res_u[0]) || !std::isfinite(rec.res_u[1]) || !std::isfinite(rec.res_u[2]) ||
                res_state.dtype() != DataType::Float32 ||
                res_state.shape() != lfs::core::TensorShape{3, static_cast<size_t>(rec.res_height),
                                                            static_cast<size_t>(rec.res_width), 3} ||
                res_baked.dtype() != DataType::Float32 ||
                res_baked.shape() != lfs::core::TensorShape{static_cast<size_t>(rec.res_height),
                                                            static_cast<size_t>(rec.res_width), 3}) {
                throw std::runtime_error("sky residual map block is invalid or truncated");
            }
            rec.res_state_cpu = res_state.cpu().contiguous();
            rec.res_baked_cpu = res_baked.cpu().contiguous();
        } else if (version >= kFormatVersionWithResidualAndPrior) {
            const bool has_res = read_value<std::uint8_t>(is, "sky has_res") != 0u;
            const bool has_prior = read_value<std::uint8_t>(is, "sky has_prior") != 0u;
            for (float& v : rec.res_e1)
                v = read_value<float>(is, "sky res e1");
            for (float& v : rec.res_e2)
                v = read_value<float>(is, "sky res e2");
            for (float& v : rec.res_u)
                v = read_value<float>(is, "sky res u");
            if (!std::isfinite(rec.res_e1[0]) || !std::isfinite(rec.res_e1[1]) || !std::isfinite(rec.res_e1[2]) ||
                !std::isfinite(rec.res_e2[0]) || !std::isfinite(rec.res_e2[1]) || !std::isfinite(rec.res_e2[2]) ||
                !std::isfinite(rec.res_u[0]) || !std::isfinite(rec.res_u[1]) || !std::isfinite(rec.res_u[2])) {
                throw std::runtime_error("sky frame basis is non-finite");
            }
            if (has_res) {
                rec.res_step = read_value<std::int64_t>(is, "sky res step");
                rec.res_warmup_start = read_value<std::int64_t>(is, "sky res warmup_start");
                rec.res_warmup_ramp = read_value<std::int64_t>(is, "sky res warmup_ramp");
                rec.res_width = read_value<std::int32_t>(is, "sky res width");
                rec.res_height = read_value<std::int32_t>(is, "sky res height");
                rec.res_el_min = read_value<float>(is, "sky res el_min");
                rec.res_use_prior_gate = read_value<std::uint8_t>(is, "sky res prior_gate") != 0u;
                Tensor res_state;
                is >> res_state;
                if (version == kFormatVersionWithConfidence) {
                    Tensor confidence;
                    is >> confidence;
                    if (!is || confidence.dtype() != DataType::Float32 ||
                        confidence.shape() != lfs::core::TensorShape{static_cast<size_t>(rec.res_height),
                                                                     static_cast<size_t>(rec.res_width)} ||
                        rec.res_width != 2 * static_cast<int64_t>(rec.res_height) || rec.res_height < 2 ||
                        rec.res_height > 2048 || (rec.res_height & (rec.res_height - 1)) != 0)
                        throw std::runtime_error("invalid sky confidence map");
                    rec.confidence_cpu = confidence.cpu().contiguous();
                }
                const bool has_baked = read_value<std::uint8_t>(is, "sky res has_baked") != 0u;
                Tensor res_baked;
                if (has_baked) {
                    is >> res_baked;
                }
                if (!is || rec.res_step < 0 || rec.res_warmup_start < 0 || rec.res_warmup_ramp < 0 ||
                    !std::isfinite(rec.res_el_min) ||
                    rec.res_width <= 0 || rec.res_height <= 0 ||
                    rec.res_width > 4096 || rec.res_height > 2048 ||
                    res_state.dtype() != DataType::Float32 ||
                    res_state.shape() != lfs::core::TensorShape{3, static_cast<size_t>(rec.res_height),
                                                                static_cast<size_t>(rec.res_width), 3}) {
                    throw std::runtime_error("sky residual map block is invalid or truncated");
                }
                rec.res_state_cpu = res_state.cpu().contiguous();
                if (has_baked) {
                    if (res_baked.dtype() != DataType::Float32 ||
                        res_baked.shape() != lfs::core::TensorShape{static_cast<size_t>(rec.res_height),
                                                                    static_cast<size_t>(rec.res_width), 3}) {
                        throw std::runtime_error("sky baked residual block is invalid or truncated");
                    }
                    rec.res_baked_cpu = res_baked.cpu().contiguous();
                }
            }
            if (has_prior) {
                Tensor prior_p, prior_rgb;
                is >> prior_p;
                is >> prior_rgb;
                if (!is || prior_p.dtype() != DataType::Float32 ||
                    prior_p.shape() != lfs::core::TensorShape{static_cast<size_t>(kParallaxElBins),
                                                              static_cast<size_t>(kParallaxAzBins)} ||
                    prior_rgb.dtype() != DataType::Float32 ||
                    prior_rgb.shape() != lfs::core::TensorShape{static_cast<size_t>(kParallaxElBins),
                                                                static_cast<size_t>(kParallaxAzBins), 3}) {
                    throw std::runtime_error("sky parallax prior block is invalid or truncated");
                }
                rec.sky_prior_p_cpu = prior_p.cpu().contiguous();
                rec.sky_prior_rgb_cpu = prior_rgb.cpu().contiguous();
            }
        }
        return rec;
    }

    BackgroundSH::State BackgroundSH::state_from_record(DecodedRecord&& record) {
        const auto k = static_cast<size_t>(coefficient_count(record.degree));
        const auto up = normalized_up_axis(record.up_axis);
        const bool closed =
            record.values_cpu.is_valid() && record.c_init_cpu.is_valid() &&
            is_closed_black_state(record.values_cpu.ptr<float>(), record.values_cpu.numel(),
                                  record.c_init_cpu.ptr<float>(), record.c_init_cpu.numel(), static_cast<int>(k));
        State st{.degree = record.degree,
                 .step = record.step,
                 .values = record.values_cpu.cuda().contiguous(),
                 .grad = Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32),
                 .c_init = record.c_init_cpu.is_valid()
                               ? record.c_init_cpu.cuda().contiguous()
                               : Tensor::zeros({k, 3}, Device::CUDA, DataType::Float32),
                 .y_sphere = build_sphere_floor_basis(record.degree, up),
                 .up_axis = up,
                 .closed_black = closed,
                 .res_e1 = record.res_e1,
                 .res_e2 = record.res_e2,
                 .res_u = record.res_u};
        if (record.res_state_cpu.is_valid() && record.res_width > 0 && record.res_height > 0) {
            st.res_step = record.res_step;
            st.res_warmup_start = record.res_warmup_start;
            st.res_warmup_ramp = record.res_warmup_ramp;
            st.res_width = record.res_width;
            st.res_height = record.res_height;
            st.res_el_min = record.res_el_min;
            st.res_use_prior_gate = record.res_use_prior_gate;
            st.res_state = record.res_state_cpu.cuda().contiguous();
            if (record.confidence_cpu.is_valid())
                st.confidence = record.confidence_cpu.cuda().contiguous();
        }
        if (record.sky_prior_p_cpu.is_valid() && record.sky_prior_rgb_cpu.is_valid()) {
            const float* pp = record.sky_prior_p_cpu.ptr<float>();
            const float* pr = record.sky_prior_rgb_cpu.ptr<float>();
            st.sky_prior_p_cpu.assign(pp, pp + record.sky_prior_p_cpu.numel());
            st.sky_prior_rgb_cpu.assign(pr, pr + record.sky_prior_rgb_cpu.numel());
            st.sky_prior_p = record.sky_prior_p_cpu.cuda().contiguous();
            st.sky_prior_rgb = record.sky_prior_rgb_cpu.cuda().contiguous();
        }
        return st;
    }

    BackgroundSH::State BackgroundSH::deserialize(std::istream& is) {
        return state_from_record(deserialize_record(is));
    }

    SkyVotes& BackgroundSH::prepare_sky_votes(const size_t splat_count) {
        auto& votes = sky_votes_;
        const auto sized = [splat_count](const Tensor& field) {
            return field.is_valid() && field.numel() == splat_count;
        };
        if (!sized(votes.vis) || !sized(votes.sky) || !sized(votes.fg)) {
            votes.vis = Tensor::zeros({splat_count}, Device::CUDA, DataType::Int32);
            votes.sky = Tensor::zeros({splat_count}, Device::CUDA, DataType::Int32);
            votes.fg = Tensor::zeros({splat_count}, Device::CUDA, DataType::Int32);
            votes.views = 0;
        } else if (votes.views == 0) {
            votes.vis.zero_();
            votes.sky.zero_();
            votes.fg.zero_();
        }
        return votes;
    }

    void BackgroundSH::serialize_sky_votes(std::ostream& os) const {
        write_value(os, static_cast<std::int32_t>(sky_votes_.views));
        os << sky_votes_.vis << sky_votes_.sky << sky_votes_.fg;
        write_value(os, std::uint32_t{1}); // Version of the optional resolution suffix.
        write_value(os, static_cast<std::int32_t>(sky_votes_.render_factor));
    }

    SkyVotes BackgroundSH::deserialize_sky_votes(std::istream& is, const size_t splat_count) {
        SkyVotes votes;
        votes.views = read_value<std::int32_t>(is, "sky vote views");
        if (votes.views <= 0)
            throw std::runtime_error("sky vote window is empty");
        for (Tensor* const field : {&votes.vis, &votes.sky, &votes.fg}) {
            is >> *field;
            if (!is || field->dtype() != DataType::Int32 || field->shape() != lfs::core::TensorShape{splat_count})
                throw std::runtime_error("sky votes do not match the splats");
            *field = field->cuda().contiguous();
        }
        // A legacy window could have been collected at any resolution. Discard it
        // before refinement can spend it, even if the first resumed view is full size.
        if (is.rdbuf()->sgetc() == std::char_traits<char>::eof())
            return {};
        if (read_value<std::uint32_t>(is, "sky vote resolution version") != 1)
            throw std::runtime_error("unsupported sky vote resolution version");
        votes.render_factor = read_value<std::int32_t>(is, "sky vote render factor");
        if (votes.render_factor <= 0)
            throw std::runtime_error("invalid sky vote render factor");
        return votes;
    }

    void BackgroundSH::adopt(State&& state) noexcept {
        sfm_view_count_ = 0;
        sfm_photo_count_ = 0;
        sfm_bootstrap_steps_ = 0;
        sfm_refinement_horizon_ = 0;
        sfm_points_ = {};
        sfm_capture_radius_ = 0.0f;
        sfm_enclosed_ = false;
        sfm_patch_scratch_ = {};
        sfm_geom_u32_ = {};
        sfm_geom_u8_ = {};
        sfm_geom_plane_z_ = {};
        sfm_geom_dome_ = {};
        sfm_geom_gain_ = {};
        sky_votes_ = std::move(state.sky_votes);
        clear_multiview_thumbs();
        {
            const std::lock_guard lock(lens_fold_mutex_);
            lens_folds_.clear();
        }
        confidence_ = {};
        completed_residual_ = {};
        render_residual_ = {};
        completion_scratch_ = {};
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
        const bool has_res_state = state.res_state.is_valid() && state.res_width > 0 && state.res_height > 0 && !closed_black_;
        const bool has_prior_state = state.sky_prior_p.is_valid() && state.sky_prior_rgb.is_valid() && !closed_black_;
        if (has_res_state || has_prior_state) {
            sky_frame_e1_ = state.res_e1;
            sky_frame_e2_ = state.res_e2;
            sky_frame_u_ = state.res_u;
        } else {
            const auto frame = build_up_frame({up_axis_[0], up_axis_[1], up_axis_[2]});
            sky_frame_e1_ = {static_cast<float>(frame.e1.x), static_cast<float>(frame.e1.y), static_cast<float>(frame.e1.z)};
            sky_frame_e2_ = {static_cast<float>(frame.e2.x), static_cast<float>(frame.e2.y), static_cast<float>(frame.e2.z)};
            sky_frame_u_ = {static_cast<float>(frame.u.x), static_cast<float>(frame.u.y), static_cast<float>(frame.u.z)};
        }
        if (has_prior_state) {
            sky_prior_p_ = std::move(state.sky_prior_p);
            sky_prior_rgb_ = std::move(state.sky_prior_rgb);
            sky_prior_p_cpu_ = std::move(state.sky_prior_p_cpu);
            sky_prior_rgb_cpu_ = std::move(state.sky_prior_rgb_cpu);
        } else {
            sky_prior_p_ = {};
            sky_prior_rgb_ = {};
            sky_prior_p_cpu_.clear();
            sky_prior_rgb_cpu_.clear();
        }
        if (has_res_state) {
            res_enabled_ = true;
            res_use_prior_gate_ = state.res_use_prior_gate;
            res_width_ = state.res_width;
            res_height_ = state.res_height;
            res_el_min_ = state.res_el_min;
            res_step_ = state.res_step;
            res_warmup_start_ = std::max<std::int64_t>(0, state.res_warmup_start);
            res_warmup_ramp_ = std::max<std::int64_t>(0, state.res_warmup_ramp);
            res_state_ = std::move(state.res_state);
            confidence_ = std::move(state.confidence);
            if (confidence_.is_valid())
                complete_sphere();
            const auto h = static_cast<size_t>(res_height_);
            const auto w = static_cast<size_t>(res_width_);
            res_grad_ = Tensor::zeros({h, w, 3}, Device::CUDA, DataType::Float32);
            res_hits_ = Tensor::zeros({h, w}, Device::CUDA, DataType::Float32);
        } else {
            res_enabled_ = false;
            res_use_prior_gate_ = false;
            res_width_ = 0;
            res_height_ = 0;
            res_step_ = 0;
            res_warmup_start_ = 0;
            res_warmup_ramp_ = 0;
            res_state_ = {};
            res_grad_ = {};
            res_hits_ = {};
        }
    }

    std::optional<std::array<float, 3>> compute_fisheye_skybox_skip_circle(
        const std::array<float, 3>& guard_circle,
        const int render_width,
        const int render_height,
        const bool calibration_active,
        const float solver_reach_frac,
        const float loaded_displacement_px,
        const float safety_margin_px) noexcept {
        const float cx_norm = guard_circle[0];
        const float cy_norm = guard_circle[1];
        const float r_norm = guard_circle[2];
        if (render_width <= 0 || render_height <= 0 ||
            !std::isfinite(cx_norm) || !std::isfinite(cy_norm) || !std::isfinite(r_norm) || r_norm <= 0.0f ||
            !std::isfinite(safety_margin_px) || safety_margin_px < 0.0f) {
            return std::nullopt;
        }
        const float min_render_dim = static_cast<float>(std::min(render_width, render_height));
        float max_warp_px = 0.0f;
        if (calibration_active) {
            if (!std::isfinite(solver_reach_frac) || solver_reach_frac < 0.0f ||
                !std::isfinite(loaded_displacement_px) || loaded_displacement_px < 0.0f) {
                return std::nullopt;
            }
            const float solver_reach_px = solver_reach_frac * min_render_dim;
            max_warp_px = std::max(solver_reach_px, loaded_displacement_px);
            if (!std::isfinite(max_warp_px) || max_warp_px < 0.0f) {
                return std::nullopt;
            }
        }
        const float r_skip_px = r_norm * min_render_dim + max_warp_px + safety_margin_px;
        const float cx_px = cx_norm * static_cast<float>(render_width);
        const float cy_px = cy_norm * static_cast<float>(render_height);
        const float max_corner_dist = std::hypot(
            std::max(cx_px, static_cast<float>(render_width) - cx_px),
            std::max(cy_px, static_cast<float>(render_height) - cy_px));
        if (!std::isfinite(r_skip_px) || r_skip_px <= 0.0f || r_skip_px >= max_corner_dist) {
            return std::nullopt;
        }
        return std::array<float, 3>{cx_norm, cy_norm, r_skip_px / min_render_dim};
    }

} // namespace lfs::training
