/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn/models/anycalib.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/nn/weight_file.hpp"
#include "core/source_site.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_impl.hpp"
#include "nn_kernels.hpp"
#include "nn_nvtx.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace lfs::core::nn::models {
    namespace {
        TensorShape shape_of(std::initializer_list<std::size_t> dims) {
            return TensorShape(std::vector<std::size_t>(dims));
        }

        lfs::Error anycalib_error(const lfs::ErrorCode code, std::string detail) {
            return lfs::make_error({
                .code = code,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "AnyCalib camera calibration failed",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        Tensor as_compute(Tensor t, DataType dtype) {
            if (t.dtype() != dtype)
                t = t.to(dtype);
            return t;
        }

        Tensor concat_seq_b1(const Tensor& a, const Tensor& b) {
            LFS_ASSERT_MSG(a.is_valid() && b.is_valid(), "concat requires valid tensors");
            LFS_ASSERT_MSG(a.dtype() == b.dtype() && a.device() == b.device(),
                           "concat dtype/device mismatch");
            LFS_ASSERT_MSG(a.ndim() == 3 && b.ndim() == 3 && a.shape()[0] == 1 &&
                               b.shape()[0] == 1 && a.shape()[2] == b.shape()[2],
                           "AnyCalib sequence concat requires B=1 and matching embed_dim");
            auto a_c = a.contiguous();
            auto b_c = b.contiguous();
            auto out = Tensor::empty(
                shape_of({1, a_c.shape()[1] + b_c.shape()[1], a_c.shape()[2]}),
                a_c.device(), a_c.dtype());
            out.set_stream(a_c.stream());
            const cudaStream_t stream = out.stream();
            LFS_CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), a_c.data_ptr(), a_c.bytes(),
                                           cudaMemcpyDeviceToDevice, stream));
            LFS_CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(out.data_ptr()) + a_c.bytes(),
                                           b_c.data_ptr(), b_c.bytes(), cudaMemcpyDeviceToDevice,
                                           stream));
            return out;
        }

        std::string block_name(int block, std::string_view suffix) {
            return std::format("backbone.blocks.{}.{}", block, suffix);
        }

        bool is_fp32_weight_name(std::string_view name) {
            if (name == "image_mean" || name == "image_std" ||
                name == "backbone.cls_token" || name == "backbone.pos_embed" ||
                name == "head.tangent_head.2.weight" || name == "head.tangent_head.2.bias" ||
                name == "head.upsampling_weights_head.2.weight" ||
                name == "head.upsampling_weights_head.2.bias") {
                return true;
            }
            if (name.starts_with("backbone.blocks.")) {
                const auto third_dot = name.find('.', std::string_view("backbone.blocks.").size());
                if (third_dot != std::string_view::npos) {
                    const auto suffix = name.substr(third_dot + 1);
                    return suffix == "norm1.weight" || suffix == "norm1.bias" ||
                           suffix == "norm2.weight" || suffix == "norm2.bias" ||
                           suffix == "ls1.gamma" || suffix == "ls2.gamma";
                }
            }
            return false;
        }

        // Solve small dense linear system A x = b (n <= 8) via Gaussian elimination with partial pivoting.
        template <int MaxN>
        bool solve_linear(int n, std::array<std::array<double, MaxN>, MaxN> A,
                          std::array<double, MaxN> b, std::array<double, MaxN>& x) {
            for (int col = 0; col < n; ++col) {
                int pivot = col;
                double max_abs = std::abs(A[col][col]);
                for (int r = col + 1; r < n; ++r) {
                    const double v = std::abs(A[r][col]);
                    if (v > max_abs) {
                        max_abs = v;
                        pivot = r;
                    }
                }
                if (!(max_abs > 1e-18) || !std::isfinite(max_abs))
                    return false;
                if (pivot != col) {
                    std::swap(A[col], A[pivot]);
                    std::swap(b[col], b[pivot]);
                }
                const double inv_diag = 1.0 / A[col][col];
                for (int r = col + 1; r < n; ++r) {
                    const double f = A[r][col] * inv_diag;
                    if (f == 0.0)
                        continue;
                    for (int c = col + 1; c < n; ++c)
                        A[r][c] -= f * A[col][c];
                    b[r] -= f * b[col];
                }
            }
            for (int r = n - 1; r >= 0; --r) {
                double s = b[r];
                for (int c = r + 1; c < n; ++c)
                    s -= A[r][c] * x[c];
                x[r] = s / A[r][r];
                if (!std::isfinite(x[r]))
                    return false;
            }
            return true;
        }

        struct Vec3 {
            double x = 0.0;
            double y = 0.0;
            double z = 1.0;
        };

        inline double dot3(const Vec3& a, const Vec3& b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }

        inline Vec3 normalize3(const Vec3& v) {
            const double n = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
            if (!(n > 1e-15))
                return {0.0, 0.0, 1.0};
            return {v.x / n, v.y / n, v.z / n};
        }

        // Unit3::get_tangent_basis at x: returns two orthonormal 3D vectors (e0, e1) perpendicular to x.
        inline void tangent_basis(const Vec3& x, Vec3& e0, Vec3& e1) {
            if (std::abs(x.y) >= 1.0 - 1e-12) {
                e0 = {1.0, 0.0, 0.0};
            } else {
                const double norm = std::hypot(x.z, x.x);
                e0 = {x.z / norm, 0.0, -x.x / norm};
            }
            // e1 = x cross e0
            e1 = {
                x.y * e0.z - x.z * e0.y,
                x.z * e0.x - x.x * e0.z,
                x.x * e0.y - x.y * e0.x,
            };
        }

        inline double geodesic_distance(const Vec3& x, const Vec3& y) {
            const double dx = x.x - y.x;
            const double dy = x.y - y.y;
            const double dz = x.z - y.z;
            const double half_chord = std::clamp(0.5 * std::sqrt(dx * dx + dy * dy + dz * dz),
                                                 0.0, 1.0 - 1e-15);
            return 2.0 * std::asin(half_chord);
        }

        // Unit3::logmap(ref, y) and d(logmap(ref, y))/dy (2x3 row-major)
        inline void logmap_and_jac_wrt_y(const Vec3& ref, const Vec3& y,
                                         double out_res[2], double out_jac[2][3]) {
            Vec3 e0, e1;
            tangent_basis(ref, e0, e1);
            const double b0y = dot3(e0, y);
            const double b1y = dot3(e1, y);
            const double cos_t = std::clamp(dot3(ref, y), -1.0, 1.0);
            constexpr double kEpsParallel = 1e-4;
            double theta_cosec = 1.0;
            double t1 = 1.0 / 3.0;
            if (cos_t < 1.0 - kEpsParallel) {
                const double theta = geodesic_distance(ref, y);
                const double sin2 = std::max(1.0 - cos_t * cos_t, 1e-15);
                const double inv_sin = 1.0 / std::sqrt(sin2);
                theta_cosec = theta * inv_sin;
                t1 = (1.0 - cos_t * theta_cosec) / sin2;
            }
            out_res[0] = theta_cosec * b0y;
            out_res[1] = theta_cosec * b1y;

            const double d0 = ref.x - y.x;
            const double d1 = ref.y - y.y;
            const double d2 = ref.z - y.z;
            out_jac[0][0] = -t1 * b0y * d0 + theta_cosec * e0.x;
            out_jac[0][1] = -t1 * b0y * d1 + theta_cosec * e0.y;
            out_jac[0][2] = -t1 * b0y * d2 + theta_cosec * e0.z;
            out_jac[1][0] = -t1 * b1y * d0 + theta_cosec * e1.x;
            out_jac[1][1] = -t1 * b1y * d1 + theta_cosec * e1.y;
            out_jac[1][2] = -t1 * b1y * d2 + theta_cosec * e1.z;
        }

        bool newton_undistort_radial(double rd, const double* k, int num_k, double& ru) {
            double r = rd;
            auto eval_dist = [&](double rv) {
                const double r2 = rv * rv;
                double dist = 1.0;
                double rp = r2;
                for (int i = 0; i < num_k; ++i) {
                    dist += k[i] * rp;
                    rp *= r2;
                }
                return dist;
            };
            for (int it = 0; it < 25; ++it) {
                const double r2 = r * r;
                double dist = 1.0;
                double ddist_dr2 = 0.0;
                double rp_prev = 1.0;
                double rp = r2;
                for (int i = 0; i < num_k; ++i) {
                    dist += k[i] * rp;
                    ddist_dr2 += static_cast<double>(i + 1) * k[i] * rp_prev;
                    rp_prev = rp;
                    rp *= r2;
                }
                const double f = r * dist - rd;
                if (std::abs(f) < 1e-9) {
                    ru = r;
                    return std::isfinite(r) && r >= 0.0;
                }
                const double df = dist + 2.0 * r2 * ddist_dr2;
                if (!std::isfinite(df) || !(std::abs(df) > 1e-12))
                    return false;
                const double step = f / df;
                r -= step;
                if (!std::isfinite(r) || r < 0.0)
                    return false;
                if (std::abs(step) < 1e-7) {
                    ru = r;
                    return std::isfinite(r) && r >= 0.0 && std::abs(r * eval_dist(r) - rd) < 1e-4;
                }
            }
            ru = r;
            return std::isfinite(r) && r >= 0.0 && std::abs(r * eval_dist(r) - rd) < 1e-3;
        }

        bool newton_theta_from_kb_radius(double rd, const double* k, int num_k, double& theta_out) {
            double t = std::min(rd, std::numbers::pi * 0.49);
            for (int it = 0; it < 25; ++it) {
                const double t2 = t * t;
                double poly = 1.0;
                double dpoly = 1.0;
                double tp = t2;
                for (int i = 0; i < num_k; ++i) {
                    poly += k[i] * tp;
                    dpoly += static_cast<double>(3 + 2 * i) * k[i] * tp;
                    tp *= t2;
                }
                const double f = t * poly - rd;
                if (std::abs(f) < 1e-9) {
                    theta_out = t;
                    return std::isfinite(t) && t >= 0.0 && t < std::numbers::pi;
                }
                if (!(std::abs(dpoly) > 1e-12))
                    return false;
                const double step = f / dpoly;
                t -= step;
                if (std::abs(step) < 1e-7) {
                    theta_out = t;
                    return std::isfinite(t) && t >= 0.0 && t < std::numbers::pi;
                }
            }
            theta_out = t;
            return std::isfinite(t) && t >= 0.0 && t < std::numbers::pi;
        }

        // Unified camera unprojection for GN refinement.
        // params layout:
        //   SimplePinhole:       [f, cx, cy]                       (dim = 3)
        //   Pinhole:             [fx, fy, cx, cy]                  (dim = 4)
        //   SimpleRadial:        [f, cx, cy, k1, (k2)]             (dim = 3 + num_k)
        //   SimpleKannalaBrandt: [f, cx, cy, k1, k2, k3, k4]       (dim = 3 + num_k)
        bool unproject_pixel(AnyCalibCameraModel model, int num_k, const double* p,
                             double u, double v, Vec3& ray) {
            if (model == AnyCalibCameraModel::SimplePinhole) {
                const double f = p[0];
                if (!(f > 1.0))
                    return false;
                const double mx = (u - p[1]) / f;
                const double my = (v - p[2]) / f;
                ray = normalize3({mx, my, 1.0});
                return true;
            }
            if (model == AnyCalibCameraModel::Pinhole) {
                const double fx = p[0];
                const double fy = p[1];
                if (!(fx > 1.0) || !(fy > 1.0))
                    return false;
                const double mx = (u - p[2]) / fx;
                const double my = (v - p[3]) / fy;
                ray = normalize3({mx, my, 1.0});
                return true;
            }
            if (model == AnyCalibCameraModel::SimpleRadial) {
                const double f = p[0];
                if (!(f > 1.0))
                    return false;
                const double mx = (u - p[1]) / f;
                const double my = (v - p[2]) / f;
                const double rd = std::hypot(mx, my);
                if (rd < 1e-12) {
                    ray = {0.0, 0.0, 1.0};
                    return true;
                }
                double ru = rd;
                if (!newton_undistort_radial(rd, p + 3, num_k, ru))
                    return false;
                const double scale = ru / rd;
                ray = normalize3({mx * scale, my * scale, 1.0});
                return true;
            }
            // SimpleKannalaBrandt
            const double f = p[0];
            if (!(f > 1.0))
                return false;
            const double mx = (u - p[1]) / f;
            const double my = (v - p[2]) / f;
            const double rd = std::hypot(mx, my);
            if (rd < 1e-12) {
                ray = {0.0, 0.0, 1.0};
                return true;
            }
            double theta = 0.0;
            if (!newton_theta_from_kb_radius(rd, p + 3, num_k, theta))
                return false;
            const double s = std::sin(theta) / rd;
            ray = {mx * s, my * s, std::cos(theta)};
            return true;
        }

        // Analytic Jacobian d(ray)/d(params) (3 x D) for Pinhole/SimplePinhole, central FD for distortion models.
        bool unproject_and_jac(AnyCalibCameraModel model, int num_k, int dim, const double* p,
                               double u, double v, Vec3& ray, double jac_b[3][8]) {
            if (!unproject_pixel(model, num_k, p, u, v, ray))
                return false;

            if (model == AnyCalibCameraModel::SimplePinhole) {
                const double f = p[0];
                const double inv_f = 1.0 / f;
                const double mx = (u - p[1]) * inv_f;
                const double my = (v - p[2]) * inv_f;
                const double inv_r = ray.z; // 1 / sqrt(mx^2 + my^2 + 1)
                // d(normalize(mx, my, 1))/d(mx, my) = inv_r * (I_3x2 - ray * ray_xy^T)
                const double db_dmx[3] = {
                    inv_r * (1.0 - ray.x * ray.x),
                    inv_r * (-ray.y * ray.x),
                    inv_r * (-ray.z * ray.x),
                };
                const double db_dmy[3] = {
                    inv_r * (-ray.x * ray.y),
                    inv_r * (1.0 - ray.y * ray.y),
                    inv_r * (-ray.z * ray.y),
                };
                for (int r = 0; r < 3; ++r) {
                    jac_b[r][0] = -(db_dmx[r] * mx + db_dmy[r] * my) * inv_f; // df
                    jac_b[r][1] = -db_dmx[r] * inv_f;                         // dcx
                    jac_b[r][2] = -db_dmy[r] * inv_f;                         // dcy
                }
                return true;
            }
            if (model == AnyCalibCameraModel::Pinhole) {
                const double inv_fx = 1.0 / p[0];
                const double inv_fy = 1.0 / p[1];
                const double mx = (u - p[2]) * inv_fx;
                const double my = (v - p[3]) * inv_fy;
                const double inv_r = ray.z;
                const double db_dmx[3] = {
                    inv_r * (1.0 - ray.x * ray.x),
                    inv_r * (-ray.y * ray.x),
                    inv_r * (-ray.z * ray.x),
                };
                const double db_dmy[3] = {
                    inv_r * (-ray.x * ray.y),
                    inv_r * (1.0 - ray.y * ray.y),
                    inv_r * (-ray.z * ray.y),
                };
                for (int r = 0; r < 3; ++r) {
                    jac_b[r][0] = -db_dmx[r] * mx * inv_fx; // dfx
                    jac_b[r][1] = -db_dmy[r] * my * inv_fy; // dfy
                    jac_b[r][2] = -db_dmx[r] * inv_fx;      // dcx
                    jac_b[r][3] = -db_dmy[r] * inv_fy;      // dcy
                }
                return true;
            }

            // Distortion models: accurate central finite differences on the 3D bearing
            std::array<double, 8> p_tmp{};
            for (int d = 0; d < dim; ++d)
                p_tmp[d] = p[d];
            for (int d = 0; d < dim; ++d) {
                const double step = (d < 3) ? 1e-4 * std::max(1.0, std::abs(p[d])) : 1e-5;
                p_tmp[d] = p[d] + step;
                Vec3 r_plus;
                if (!unproject_pixel(model, num_k, p_tmp.data(), u, v, r_plus)) {
                    p_tmp[d] = p[d];
                    return false;
                }
                p_tmp[d] = p[d] - step;
                Vec3 r_minus;
                if (!unproject_pixel(model, num_k, p_tmp.data(), u, v, r_minus)) {
                    p_tmp[d] = p[d];
                    return false;
                }
                p_tmp[d] = p[d];
                const double inv2h = 0.5 / step;
                jac_b[0][d] = (r_plus.x - r_minus.x) * inv2h;
                jac_b[1][d] = (r_plus.y - r_minus.y) * inv2h;
                jac_b[2][d] = (r_plus.z - r_minus.z) * inv2h;
            }
            return true;
        }

        using ExpectedShapes = std::unordered_map<std::string, std::vector<std::size_t>>;

        void expect_tensor(ExpectedShapes& expected, std::string name,
                           std::initializer_list<std::size_t> shape) {
            const auto [_, inserted] = expected.emplace(std::move(name), shape);
            LFS_ASSERT_MSG(inserted, "duplicate expected AnyCalib tensor");
        }

        void expect_rcu(ExpectedShapes& expected, const std::string& prefix, std::size_t feat) {
            expect_tensor(expected, prefix + ".conv.0.weight", {feat, feat, 3, 3});
            expect_tensor(expected, prefix + ".conv.0.bias", {feat});
            expect_tensor(expected, prefix + ".conv.2.weight", {feat, feat, 3, 3});
            expect_tensor(expected, prefix + ".conv.2.bias", {feat});
        }

        ExpectedShapes expected_anycalib_shapes(const AnyCalibConfig& cfg) {
            ExpectedShapes expected;
            const std::size_t dim = static_cast<std::size_t>(cfg.embed_dim);
            const std::size_t mlp = static_cast<std::size_t>(cfg.mlp_hidden_dim);
            const std::size_t ps = static_cast<std::size_t>(cfg.patch_size);
            const std::size_t dhat = static_cast<std::size_t>(cfg.dim_dhat);
            const std::size_t head_mid = dhat / 2;
            const std::size_t up_ch = static_cast<std::size_t>(9 * cfg.up_factor * cfg.up_factor);

            expect_tensor(expected, "image_mean", {1, 3, 1, 1});
            expect_tensor(expected, "image_std", {1, 3, 1, 1});
            expect_tensor(expected, "backbone.cls_token", {1, 1, dim});
            expect_tensor(expected, "backbone.patch_embed.proj.weight", {dim, 3, ps, ps});
            expect_tensor(expected, "backbone.patch_embed.proj.bias", {dim});
            expect_tensor(expected, "backbone.pos_embed",
                          {1, static_cast<std::size_t>(cfg.pos_grid * cfg.pos_grid + 1), dim});
            for (int b = 0; b < cfg.num_blocks; ++b) {
                for (const char* suffix : {"norm1.weight", "norm1.bias", "attn.proj.bias",
                                           "ls1.gamma", "norm2.weight", "norm2.bias",
                                           "mlp.fc2.bias", "ls2.gamma"})
                    expect_tensor(expected, block_name(b, suffix), {dim});
                expect_tensor(expected, block_name(b, "attn.qkv.bias"), {3 * dim});
                expect_tensor(expected, block_name(b, "mlp.fc1.bias"), {mlp});
                expect_tensor(expected, block_name(b, "attn.qkv.weight"), {3 * dim, dim});
                expect_tensor(expected, block_name(b, "attn.proj.weight"), {dim, dim});
                expect_tensor(expected, block_name(b, "mlp.fc1.weight"), {mlp, dim});
                expect_tensor(expected, block_name(b, "mlp.fc2.weight"), {dim, mlp});
            }
            for (int i = 0; i < 4; ++i) {
                const std::size_t pc = static_cast<std::size_t>(cfg.post_process_channels[i]);
                expect_tensor(expected, std::format("decoder.reassemble_blocks.projects.{}.weight", i),
                              {pc, dim, 1, 1});
                expect_tensor(expected, std::format("decoder.reassemble_blocks.projects.{}.bias", i), {pc});
                expect_tensor(expected, std::format("decoder.convs.{}.weight", i), {dhat, pc, 3, 3});
                expect_tensor(expected, std::format("decoder.convs.{}.bias", i), {dhat});
            }
            expect_rcu(expected, "decoder.fusion_blocks.0.res_conv_unit2", dhat);
            for (int i = 1; i < 4; ++i) {
                expect_rcu(expected, std::format("decoder.fusion_blocks.{}.res_conv_unit1", i), dhat);
                expect_rcu(expected, std::format("decoder.fusion_blocks.{}.res_conv_unit2", i), dhat);
            }
            expect_tensor(expected, "decoder.project.0.weight", {dhat, dhat, 3, 3});
            expect_tensor(expected, "decoder.project.0.bias", {dhat});
            expect_tensor(expected, "head.tangent_head.0.weight", {head_mid, dhat, 3, 3});
            expect_tensor(expected, "head.tangent_head.0.bias", {head_mid});
            expect_tensor(expected, "head.tangent_head.2.weight", {2, head_mid, 1, 1});
            expect_tensor(expected, "head.tangent_head.2.bias", {2});
            expect_tensor(expected, "head.upsampling_weights_head.0.weight", {head_mid, dhat, 3, 3});
            expect_tensor(expected, "head.upsampling_weights_head.0.bias", {head_mid});
            expect_tensor(expected, "head.upsampling_weights_head.2.weight", {up_ch, head_mid, 1, 1});
            expect_tensor(expected, "head.upsampling_weights_head.2.bias", {up_ch});
            return expected;
        }

        lfs::Result<ExpectedShapes> validate_anycalib_archive(const WeightFile& file,
                                                              const AnyCalibConfig& cfg) {
            try {
                auto expected = expected_anycalib_shapes(cfg);
                const auto names = file.names();
                if (names.size() != expected.size())
                    throw std::invalid_argument(std::format(
                        "archive has {} tensors but configuration requires {}", names.size(),
                        expected.size()));
                for (const auto& name : names) {
                    const auto it = expected.find(name);
                    if (it == expected.end())
                        throw std::invalid_argument(std::format("unexpected tensor {}", name));
                    const auto* info = file.info(name);
                    LFS_ASSERT_MSG(info != nullptr, "WeightFile name has no TensorInfo");
                    if (info->shape.rank() != it->second.size())
                        throw std::invalid_argument(std::format("tensor {} has wrong rank", name));
                    for (std::size_t axis = 0; axis < it->second.size(); ++axis) {
                        if (info->shape[axis] != it->second[axis])
                            throw std::invalid_argument(std::format(
                                "tensor {} shape differs at axis {}", name, axis));
                    }
                    if (info->dtype != DataType::Float16 && info->dtype != DataType::Float32)
                        throw std::invalid_argument(std::format(
                            "tensor {} must use float16 or float32 storage", name));
                }
                return expected;
            } catch (const std::exception& error) {
                return lfs::make_error({
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::Core,
                    .user_message = "AnyCalib camera calibration failed",
                    .detail = std::format("AnyCalib archive validation failed: {}", error.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }
    } // namespace

    lfs::Result<AnyCalib> AnyCalib::load(const std::filesystem::path& weights_path, Device device) {
        if (device != Device::CUDA)
            return anycalib_error(lfs::ErrorCode::InvalidArgument, "AnyCalib requires CUDA");
        auto file = WeightFile::open(weights_path);
        if (!file)
            return file.error();
        return load(*file, device);
    }

    lfs::Result<AnyCalib> AnyCalib::load(const WeightFile& file, Device device) {
        if (device != Device::CUDA)
            return anycalib_error(lfs::ErrorCode::InvalidArgument, "AnyCalib requires CUDA");

        AnyCalib model;
        model.device_ = device;

        try {
            const auto& meta = file.meta();
            if (meta.value("architecture", "") != "anycalib_gen" ||
                meta.value("architecture_schema", 0) != 1)
                return anycalib_error(lfs::ErrorCode::Unsupported,
                                      "Weight file is not a supported AnyCalib schema");
            if (meta.contains("encoder")) {
                const auto& enc = meta.at("encoder");
                model.config_.patch_size = enc.value("patch_size", 14);
                model.config_.embed_dim = enc.value("embed_dim", 1024);
                model.config_.num_blocks = enc.value("num_blocks", 24);
                model.config_.num_heads = enc.value("num_heads", 16);
                model.config_.head_dim = enc.value("head_dim", 64);
                model.config_.mlp_hidden_dim = enc.value("mlp_hidden_dim", 4096);
                model.config_.pos_grid = enc.value("pos_grid", 37);
                model.config_.norm_eps = enc.value("norm_eps", 1e-6f);
                model.config_.position_offset = enc.value("position_offset", 0.1f);
                model.config_.position_antialias = enc.value("position_antialias", false);
                if (enc.contains("tap_indices") && enc.at("tap_indices").size() == 4) {
                    for (int i = 0; i < 4; ++i)
                        model.config_.tap_indices[i] = enc.at("tap_indices").at(i).get<int>();
                }
            }
            if (meta.contains("decoder")) {
                const auto& dec = meta.at("decoder");
                model.config_.dim_dhat = dec.value("dim_dhat", 256);
                model.config_.up_factor = dec.value("up_factor", 7);
                if (dec.contains("post_process_channels") &&
                    dec.at("post_process_channels").size() == 4) {
                    for (int i = 0; i < 4; ++i)
                        model.config_.post_process_channels[i] =
                            dec.at("post_process_channels").at(i).get<int>();
                }
            }
            if (meta.contains("preprocess")) {
                const auto& pre = meta.at("preprocess");
                model.config_.target_resolution = pre.value("target_resolution", 102400);
                model.config_.edge_divisible_by = pre.value("edge_divisible_by", 14);
                if (pre.contains("ar_range") && pre.at("ar_range").size() == 2) {
                    model.config_.ar_min = pre.at("ar_range").at(0).get<double>();
                    model.config_.ar_max = pre.at("ar_range").at(1).get<double>();
                }
            }
            const auto& cfg = model.config_;
            const bool cfg_ok = cfg.patch_size == 14 && cfg.embed_dim > 0 && cfg.embed_dim <= 2048 &&
                                cfg.num_blocks > 0 && cfg.num_blocks <= 40 && cfg.num_heads > 0 &&
                                cfg.head_dim == 64 && cfg.num_heads * cfg.head_dim == cfg.embed_dim &&
                                cfg.mlp_hidden_dim == 4 * cfg.embed_dim && cfg.pos_grid == 37 &&
                                cfg.dim_dhat > 0 && (cfg.dim_dhat % 2) == 0 && cfg.up_factor > 0 &&
                                cfg.target_resolution > 0 && cfg.edge_divisible_by == cfg.patch_size &&
                                cfg.ar_min > 0.0 && cfg.ar_max >= cfg.ar_min;
            if (!cfg_ok)
                throw std::invalid_argument("invalid AnyCalib configuration values");
        } catch (const std::exception& e) {
            return lfs::make_error({
                .code = lfs::ErrorCode::DataLoss,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "AnyCalib camera calibration failed",
                .detail = std::format("Invalid AnyCalib metadata: {}", e.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        auto validated = validate_anycalib_archive(file, model.config_);
        if (!validated)
            return std::move(validated.error());

        const bool use_taps = kernels::conv3x3_mma_available();
        model.weights_.reserve(validated->size());
        for (const auto& [name, _] : *validated) {
            const DataType target_dtype =
                is_fp32_weight_name(name) ? DataType::Float32 : model.config_.compute_dtype;
            auto t = file.load(name, device, target_dtype);
            if (!t)
                return t.error();
            Tensor w_tensor = std::move(*t);
            if (use_taps && w_tensor.dtype() == DataType::Float16 && w_tensor.ndim() == 4 &&
                w_tensor.shape()[2] == 3 && w_tensor.shape()[3] == 3 &&
                w_tensor.shape()[1] % 8 == 0 &&
                (name.starts_with("decoder.") || name.starts_with("head."))) {
                auto taps = Tensor::empty(
                    shape_of({9, w_tensor.shape()[0], w_tensor.shape()[1]}), device,
                    DataType::Float16);
                kernels::conv3x3_weight_taps(w_tensor.data_ptr(), taps.data_ptr(),
                                             static_cast<int>(w_tensor.shape()[0]),
                                             static_cast<int>(w_tensor.shape()[1]), taps.stream());
                model.weight_taps_.emplace(name, std::move(taps));
            }
            model.weights_.emplace(name, std::move(w_tensor));
        }
        if (!model.weight_taps_.empty())
            LFS_CUDA_CHECK(cudaStreamSynchronize(model.weight_taps_.begin()->second.stream()));

        return model;
    }

    const Tensor& AnyCalib::w(std::string_view name) const {
        const auto it = weights_.find(std::string(name));
        LFS_ASSERT_MSG(it != weights_.end(), std::format("Missing AnyCalib weight: {}", name));
        return it->second;
    }

    Tensor AnyCalib::ensure_workspace(std::size_t bytes, const Tensor& like) const {
        if (bytes == 0)
            return like;
        if (workspace_.is_valid() && workspace_.bytes() >= bytes &&
            workspace_.dtype() == like.dtype() && workspace_.device() == like.device()) {
            workspace_.set_stream(like.stream());
            return workspace_;
        }
        const std::size_t elem = dtype_size(like.dtype());
        const std::size_t count = (bytes + elem - 1) / elem;
        workspace_ = Tensor::empty(shape_of({count}), like.device(), like.dtype());
        workspace_.set_stream(like.stream());
        return workspace_;
    }

    Tensor AnyCalib::conv1x1(const Tensor& x, std::string_view weight,
                             std::string_view bias) const {
        Conv2dParams p;
        const auto& ww = w(weight);
        const Tensor* bb = bias.empty() ? nullptr : &w(bias);
        const auto bytes = conv2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        return conv2d(x, ww, bb, p, &ws);
    }

    Tensor AnyCalib::conv3x3(const Tensor& x, std::string_view weight, std::string_view bias,
                             Activation activation) const {
        Conv2dParams p;
        p.pad_h = 1;
        p.pad_w = 1;
        p.pad_mode = ConvPadMode::Zeros;
        p.activation = activation;
        const auto& ww = w(weight);
        const Tensor* bb = bias.empty() ? nullptr : &w(bias);
        const Tensor* taps = nullptr;
        if (x.dtype() == DataType::Float16) {
            const auto tap_it = weight_taps_.find(std::string(weight));
            if (tap_it != weight_taps_.end())
                taps = &tap_it->second;
        }
        const auto bytes = taps != nullptr ? 0 : conv2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        return conv2d(x, ww, bb, p, &ws, taps);
    }

    Tensor AnyCalib::gemm_nn(const Tensor& x, std::string_view weight, std::string_view bias,
                             Activation activation) const {
        return gemm(x, w(weight), false, true, &w(bias), activation);
    }

    Tensor AnyCalib::transformer_norm(const Tensor& x, const Tensor& weight,
                                      const Tensor& bias) const {
        if (!config_.fp32_transformer_state)
            return layer_norm(x, weight, bias, config_.norm_eps);
        auto output = Tensor::empty(x.shape(), x.device(), x.dtype());
        output.set_stream(x.stream());
        kernels::layer_norm_fp32_welford(
            static_cast<const float*>(x.data_ptr()), static_cast<const float*>(weight.data_ptr()),
            static_cast<const float*>(bias.data_ptr()), static_cast<float*>(output.data_ptr()),
            static_cast<int>(x.shape()[0] * x.shape()[1]), static_cast<int>(x.shape()[2]),
            config_.norm_eps, x.stream());
        return output;
    }

    Tensor AnyCalib::rcu(const Tensor& x, std::string_view prefix) const {
        auto y = conv3x3(x, std::format("{}.conv.0.weight", prefix),
                         std::format("{}.conv.0.bias", prefix), Activation::Relu);
        y = conv3x3(y, std::format("{}.conv.2.weight", prefix),
                    std::format("{}.conv.2.bias", prefix), Activation::Relu);
        return x.add(y);
    }

    AnyCalib::~AnyCalib() {
        // Detach caller-owned CUDA streams before member destructors invoke cudaFreeAsync.
        for (auto& [name, tensor] : weights_) {
            (void)name;
            if (tensor.is_valid())
                tensor.set_stream(nullptr);
        }
        for (auto& [name, tensor] : weight_taps_) {
            (void)name;
            if (tensor.is_valid())
                tensor.set_stream(nullptr);
        }
        if (workspace_.is_valid())
            workspace_.set_stream(nullptr);
    }

    lfs::Result<AnyCalibOutputs> AnyCalib::forward(const Tensor& rgb,
                                                   const AnyCalibFitOptions& fit) const {
        if (!rgb.is_valid() || rgb.ndim() != 4 || rgb.shape()[0] != 1 || rgb.shape()[1] != 3)
            return anycalib_error(lfs::ErrorCode::InvalidArgument, "AnyCalib RGB must be [1, 3, H, W]");
        if (rgb.device() != Device::CUDA)
            return anycalib_error(lfs::ErrorCode::InvalidArgument, "AnyCalib RGB must be on CUDA");

        NvtxRange nvtx("anycalib/forward");
        const cudaStream_t stream = rgb.stream();
        lfs::core::CUDAStreamGuard stream_guard(stream);
        if (!weights_stream_set_ || weights_stream_ != stream) {
            for (auto& [name, tensor] : weights_) {
                (void)name;
                tensor.set_stream(stream);
            }
            for (auto& [name, tensor] : weight_taps_) {
                (void)name;
                tensor.set_stream(stream);
            }
            if (workspace_.is_valid())
                workspace_.set_stream(stream);
            weights_stream_ = stream;
            weights_stream_set_ = true;
        }

        const int ho = static_cast<int>(rgb.shape()[2]);
        const int wo = static_cast<int>(rgb.shape()[3]);
        if (ho <= 0 || wo <= 0)
            return anycalib_error(lfs::ErrorCode::InvalidArgument, "Empty image");

        // Compute target size matching upstream AnyCalib.compute_target_size
        const double target_ar =
            std::clamp(static_cast<double>(ho) / static_cast<double>(wo), config_.ar_min, config_.ar_max);
        const double wf = std::sqrt(static_cast<double>(config_.target_resolution) / target_ar);
        const double hf = target_ar * wf;
        const int div = config_.edge_divisible_by;
        const int ht = std::max(div, static_cast<int>(std::llround(hf / div)) * div);
        const int wt = std::max(div, static_cast<int>(std::llround(wf / div)) * div);

        // Upstream AnyCalib.set_im_size: optional upsample -> center crop -> downsample
        Tensor im = rgb.contiguous();
        if (im.dtype() != DataType::Float32)
            im = im.to(DataType::Float32);
        im.set_stream(stream);

        double scale_x = 1.0;
        double scale_y = 1.0;
        double shift_x = 0.0;
        double shift_y = 0.0;

        if (ho != ht || wo != wt) {
            int h = ho;
            int w_cur = wo;
            double scale1_x = 1.0;
            double scale1_y = 1.0;
            if (h < ht || w_cur < wt) {
                const double s1 = std::max(static_cast<double>(ht) / h, static_cast<double>(wt) / w_cur);
                const int h1 = std::max(ht, static_cast<int>(std::floor(h * s1)));
                const int w1 = std::max(wt, static_cast<int>(std::floor(w_cur * s1)));
                auto up = Tensor::empty(
                    shape_of({1, 3, static_cast<std::size_t>(h1), static_cast<std::size_t>(w1)}),
                    im.device(), DataType::Float32);
                up.set_stream(stream);
                kernels::resize2d(im.data_ptr(), up.data_ptr(), 1, 3, h, w_cur, h1, w1,
                                  static_cast<int>(ResizeMode::Cubic),
                                  static_cast<int>(CoordTransform::HalfPixel),
                                  DataType::Float32, stream);
                im = up.clamp(0.0f, 1.0f);
                scale1_x = static_cast<double>(w1) / w_cur;
                scale1_y = static_cast<double>(h1) / h;
                h = h1;
                w_cur = w1;
            }

            // Center crop to target aspect ratio
            const double ar_t = static_cast<double>(wt) / static_cast<double>(ht);
            if (static_cast<double>(w_cur) / static_cast<double>(h) > ar_t) {
                const int crop_w = std::max(0, static_cast<int>(std::llround(w_cur - h * ar_t)));
                if (crop_w > 0 && crop_w < w_cur) {
                    const int x0 = crop_w / 2;
                    const int x1 = w_cur - crop_w + x0;
                    im = im.slice(3, static_cast<std::size_t>(x0), static_cast<std::size_t>(x1)).contiguous();
                    shift_x = -static_cast<double>(x0);
                    w_cur = x1 - x0;
                }
            } else {
                const int crop_h = std::max(0, static_cast<int>(std::llround(h - w_cur / ar_t)));
                if (crop_h > 0 && crop_h < h) {
                    const int y0 = crop_h / 2;
                    const int y1 = h - crop_h + y0;
                    im = im.slice(2, static_cast<std::size_t>(y0), static_cast<std::size_t>(y1)).contiguous();
                    shift_y = -static_cast<double>(y0);
                    h = y1 - y0;
                }
            }

            // Antialiased bicubic downsample to target size (ht, wt), matching upstream AnyCalib.
            if (h != ht || w_cur != wt) {
                im = resize2d_pil(im, ht, wt, ResizeMode::Cubic).clamp(0.0f, 1.0f);
            }

            const double scale2_x = static_cast<double>(wt) / w_cur;
            const double scale2_y = static_cast<double>(ht) / h;
            scale_x = scale1_x * scale2_x;
            scale_y = scale1_y * scale2_y;
            shift_x *= scale2_x;
            shift_y *= scale2_y;
        }

        // Normalize RGB with ImageNet mean/std
        const DataType compute = config_.compute_dtype;
        auto normalized = Tensor::empty(im.shape(), im.device(), compute);
        normalized.set_stream(stream);
        kernels::normalize_rgb(static_cast<const float*>(im.data_ptr()),
                               static_cast<const float*>(w("image_mean").data_ptr()),
                               static_cast<const float*>(w("image_std").data_ptr()),
                               normalized.data_ptr(), ht * wt, compute, stream);

        // Patch embedding
        const int ph = ht / config_.patch_size;
        const int pw = wt / config_.patch_size;
        Conv2dParams patch;
        patch.stride_h = config_.patch_size;
        patch.stride_w = config_.patch_size;
        const auto& p_weight = w("backbone.patch_embed.proj.weight");
        const auto& p_bias = w("backbone.patch_embed.proj.bias");
        Tensor pws = ensure_workspace(
            conv2d_workspace_bytes(normalized.shape(), p_weight.shape(), patch, normalized.dtype()),
            normalized);
        auto conv = conv2d(normalized, p_weight, &p_bias, patch, &pws);
        auto tokens = conv.reshape(shape_of({1, static_cast<std::size_t>(config_.embed_dim),
                                             static_cast<std::size_t>(ph * pw)}))
                          .permute({0, 2, 1})
                          .contiguous();
        if (config_.fp32_transformer_state && tokens.dtype() != DataType::Float32)
            tokens = tokens.to(DataType::Float32);
        auto cls = config_.fp32_transformer_state ? w("backbone.cls_token")
                                                  : as_compute(w("backbone.cls_token"), compute);
        Tensor x = concat_seq_b1(cls, tokens);

        // Interpolate positional embedding (interpolate_offset = 0.1)
        const auto& pos = w("backbone.pos_embed");
        auto pos_cls = pos.slice(1, 0, 1).contiguous();
        auto pos_patches = pos.slice(1, 1, pos.shape()[1]).contiguous();
        const int src = config_.pos_grid;
        auto pos_spatial = pos_patches
                               .reshape(shape_of({1, static_cast<std::size_t>(src),
                                                  static_cast<std::size_t>(src),
                                                  static_cast<std::size_t>(config_.embed_dim)}))
                               .permute({0, 3, 1, 2})
                               .contiguous();
        pos_spatial.set_stream(stream);
        Tensor pos_resized;
        if (ph == src && pw == src) {
            pos_resized = pos_spatial;
        } else {
            pos_resized = Tensor::empty(
                shape_of({1, static_cast<std::size_t>(config_.embed_dim),
                          static_cast<std::size_t>(ph), static_cast<std::size_t>(pw)}),
                pos_spatial.device(), pos_spatial.dtype());
            pos_resized.set_stream(stream);
            const float inv_h = static_cast<float>(src) /
                                (static_cast<float>(ph) + config_.position_offset);
            const float inv_w = static_cast<float>(src) /
                                (static_cast<float>(pw) + config_.position_offset);
            kernels::resize2d_scaled(pos_spatial.data_ptr(), pos_resized.data_ptr(), 1,
                                     config_.embed_dim, src, src, ph, pw,
                                     static_cast<int>(ResizeMode::Cubic), inv_h, inv_w,
                                     pos_spatial.dtype(), stream);
        }
        auto pos_flat = pos_resized.permute({0, 2, 3, 1})
                            .contiguous()
                            .reshape(shape_of({1, static_cast<std::size_t>(ph * pw),
                                               static_cast<std::size_t>(config_.embed_dim)}));
        auto pe = as_compute(concat_seq_b1(pos_cls, pos_flat),
                             config_.fp32_transformer_state ? DataType::Float32 : compute);
        x = x.add(pe);

        // 24 ViT-L blocks (norm_layer=False: tap raw block outputs at [4, 11, 17, 23])
        std::array<Tensor, 4> taps;
        for (int b = 0; b < config_.num_blocks; ++b) {
            auto n1 = transformer_norm(x, w(block_name(b, "norm1.weight")),
                                       w(block_name(b, "norm1.bias")));
            auto qkv = gemm_nn(config_.fp32_transformer_state ? as_compute(std::move(n1), compute) : n1,
                               block_name(b, "attn.qkv.weight"),
                               block_name(b, "attn.qkv.bias"));
            auto split = split_qkv(qkv, config_.num_heads);
            auto attn = merge_heads(attention(split[0], split[1], split[2], nullptr, 0.0f,
                                              config_.fp32_transformer_state));
            Tensor y;
            if (config_.fp32_transformer_state) {
                auto res = gemm_nn(attn, block_name(b, "attn.proj.weight"),
                                   block_name(b, "attn.proj.bias"));
                res = res.to(DataType::Float32).mul(w(block_name(b, "ls1.gamma")));
                y = x.add(res);
            } else {
                y = gemm(attn, w(block_name(b, "attn.proj.weight")), false, true,
                         &w(block_name(b, "attn.proj.bias")), Activation::None, &x,
                         &w(block_name(b, "ls1.gamma")));
            }

            auto n2 = transformer_norm(y, w(block_name(b, "norm2.weight")),
                                       w(block_name(b, "norm2.bias")));
            auto h = gemm_nn(config_.fp32_transformer_state ? as_compute(std::move(n2), compute) : n2,
                             block_name(b, "mlp.fc1.weight"),
                             block_name(b, "mlp.fc1.bias"), Activation::GeluErf);
            if (config_.fp32_transformer_state) {
                Tensor res;
                const auto& fc2_w = w(block_name(b, "mlp.fc2.weight"));
                const auto& fc2_b = w(block_name(b, "mlp.fc2.bias"));
                if (h.dtype() == DataType::Float16 && h.shape()[0] == 1 && (h.shape()[2] % 64) == 0) {
                    res = Tensor::empty(shape_of({1, h.shape()[1], fc2_w.shape()[0]}), h.device(),
                                        h.dtype());
                    res.set_stream(h.stream());
                    kernels::gemm_fp16_splitk2(h.data_ptr(), fc2_w.data_ptr(), fc2_b.data_ptr(),
                                               res.data_ptr(), static_cast<int>(h.shape()[1]),
                                               static_cast<int>(fc2_w.shape()[0]),
                                               static_cast<int>(h.shape()[2]), h.stream());
                } else {
                    res = gemm(h, fc2_w, false, true, &fc2_b);
                }
                res = res.to(DataType::Float32).mul(w(block_name(b, "ls2.gamma")));
                x = y.add(res);
            } else {
                x = gemm(h, w(block_name(b, "mlp.fc2.weight")), false, true,
                         &w(block_name(b, "mlp.fc2.bias")), Activation::None, &y,
                         &w(block_name(b, "ls2.gamma")));
            }

            for (int ti = 0; ti < 4; ++ti) {
                if (b == config_.tap_indices[ti]) {
                    auto patch_tok = x.slice(1, 1, x.shape()[1]).contiguous();
                    auto spatial = patch_tok
                                       .reshape(shape_of({1, static_cast<std::size_t>(ph),
                                                          static_cast<std::size_t>(pw),
                                                          static_cast<std::size_t>(config_.embed_dim)}))
                                       .permute({0, 3, 1, 2})
                                       .contiguous();
                    taps[ti] = as_compute(std::move(spatial), compute);
                }
            }
        }

        // LightDPTDecoder: reassemble (1x1 -> 2x bilinear HalfPixel) -> 3x3 conv -> fusion -> project
        const int lh = ph * 2;
        const int lw = pw * 2;
        std::array<Tensor, 4> feats;
        for (int i = 0; i < 4; ++i) {
            auto proj = conv1x1(taps[i],
                                std::format("decoder.reassemble_blocks.projects.{}.weight", i),
                                std::format("decoder.reassemble_blocks.projects.{}.bias", i));
            auto up = Tensor::empty(
                shape_of({1, proj.shape()[1], static_cast<std::size_t>(lh), static_cast<std::size_t>(lw)}),
                proj.device(), proj.dtype());
            up.set_stream(stream);
            kernels::resize2d(proj.data_ptr(), up.data_ptr(), 1, static_cast<int>(proj.shape()[1]),
                              ph, pw, lh, lw, static_cast<int>(ResizeMode::Bilinear),
                              static_cast<int>(CoordTransform::HalfPixel), proj.dtype(), stream);
            feats[i] = conv3x3(up, std::format("decoder.convs.{}.weight", i),
                               std::format("decoder.convs.{}.bias", i));
        }

        Tensor fused = rcu(feats[3], "decoder.fusion_blocks.0.res_conv_unit2");
        for (int i = 1; i < 4; ++i) {
            auto r = rcu(feats[3 - i], std::format("decoder.fusion_blocks.{}.res_conv_unit1", i));
            fused = r.add(fused);
            fused = rcu(fused, std::format("decoder.fusion_blocks.{}.res_conv_unit2", i));
        }
        fused = conv3x3(fused, "decoder.project.0.weight", "decoder.project.0.bias", Activation::Relu);

        // ConvexTangentDecoder
        auto tan_mid = conv3x3(fused, "head.tangent_head.0.weight", "head.tangent_head.0.bias",
                               Activation::Relu);
        auto tan_lr = conv1x1(tan_mid.to(DataType::Float32), "head.tangent_head.2.weight",
                              "head.tangent_head.2.bias");

        auto w_mid = conv3x3(fused, "head.upsampling_weights_head.0.weight",
                             "head.upsampling_weights_head.0.bias", Activation::Relu);
        auto w_lr = conv1x1(w_mid.to(DataType::Float32), "head.upsampling_weights_head.2.weight",
                            "head.upsampling_weights_head.2.bias");

        auto [rays, tangent_coords] = convex_upsample_expmap(tan_lr, w_lr, config_.up_factor);

        auto fitted = fit_camera(rays, wo, ho, scale_x, scale_y, shift_x, shift_y, fit);
        if (!fitted)
            return fitted.error();

        AnyCalibOutputs out;
        out.rays = std::move(rays);
        out.tangent_coords = std::move(tangent_coords);
        out.pred_height = ht;
        out.pred_width = wt;
        out.orig_height = ho;
        out.orig_width = wo;
        out.scale_x = scale_x;
        out.scale_y = scale_y;
        out.shift_x = shift_x;
        out.shift_y = shift_y;
        out.intrinsics = std::move(*fitted);
        return out;
    }

    lfs::Result<AnyCalibIntrinsics> AnyCalib::fit_camera(const Tensor& rays,
                                                         int orig_width,
                                                         int orig_height,
                                                         double scale_x,
                                                         double scale_y,
                                                         double shift_x,
                                                         double shift_y,
                                                         const AnyCalibFitOptions& fit) {
        if (!rays.is_valid() || rays.ndim() != 4 || rays.shape()[0] != 1 || rays.shape()[3] != 3)
            return anycalib_error(lfs::ErrorCode::InvalidArgument, "AnyCalib rays must be [1, H, W, 3]");
        if (orig_width <= 0 || orig_height <= 0 || !std::isfinite(scale_x) || !(scale_x > 0.0) ||
            !std::isfinite(scale_y) || !(scale_y > 0.0) || !std::isfinite(shift_x) ||
            !std::isfinite(shift_y)) {
            return anycalib_error(lfs::ErrorCode::InvalidArgument,
                                  "AnyCalib fit_camera requires positive dimensions and finite positive scales");
        }

        Tensor rays_cpu = rays.device() == Device::CPU ? rays.contiguous() : rays.cpu().contiguous();
        if (rays_cpu.dtype() != DataType::Float32)
            rays_cpu = rays_cpu.to(DataType::Float32);

        const int ht = static_cast<int>(rays_cpu.shape()[1]);
        const int wt = static_cast<int>(rays_cpu.shape()[2]);
        const int npix = ht * wt;
        const float* rptr = rays_cpu.ptr<float>();

        const double cos_half_max = std::cos(0.5 * fit.max_fov_deg * std::numbers::pi / 180.0);
        const bool fix_pp = fit.fix_principal_point;
        const double orig_cx = (fit.fixed_cxcy[0] > 0.0) ? fit.fixed_cxcy[0] : 0.5 * orig_width;
        const double orig_cy = (fit.fixed_cxcy[1] > 0.0) ? fit.fixed_cxcy[1] : 0.5 * orig_height;
        // Map fixed original-image principal point into pred_size coords
        const double fixed_cx_pred = orig_cx * scale_x + shift_x;
        const double fixed_cy_pred = orig_cy * scale_y + shift_y;

        const int num_k = (fit.model == AnyCalibCameraModel::SimpleRadial)
                              ? std::clamp(fit.num_radial_coeffs, 1, 2)
                              : (fit.model == AnyCalibCameraModel::SimpleKannalaBrandt ? 4 : 0);
        const int num_f = (fit.model == AnyCalibCameraModel::Pinhole) ? 2 : 1;
        const int full_dim = num_f + 2 + num_k;

        std::array<double, 8> params{};
        bool linear_ok = false;
        const double fac = static_cast<double>(std::max(wt, ht));

        // 1. Closed-form linear least-squares initialization (matching upstream camera.fit)
        if (fit.model == AnyCalibCameraModel::SimplePinhole) {
            if (!fix_pp) {
                std::array<std::array<double, 8>, 8> AtA{};
                std::array<double, 8> Atb{};
                for (int y = 0; y < ht; ++y) {
                    const double v = (y + 0.5) / fac;
                    for (int x = 0; x < wt; ++x) {
                        const int idx = (y * wt + x) * 3;
                        const double bz = rptr[idx + 2];
                        if (bz <= cos_half_max || bz <= 1e-6)
                            continue;
                        const double px = rptr[idx + 0] / bz;
                        const double py = rptr[idx + 1] / bz;
                        const double u = (x + 0.5) / fac;
                        // Row 0: [u, -1, 0] * s = px
                        AtA[0][0] += u * u + v * v;
                        AtA[0][1] -= u;
                        AtA[0][2] -= v;
                        AtA[1][1] += 1.0;
                        AtA[2][2] += 1.0;
                        Atb[0] += u * px + v * py;
                        Atb[1] -= px;
                        Atb[2] -= py;
                    }
                }
                AtA[1][0] = AtA[0][1];
                AtA[2][0] = AtA[0][2];
                std::array<double, 8> sol{};
                if (solve_linear<8>(3, AtA, Atb, sol) && sol[0] > 1e-9) {
                    const double f = fac / sol[0];
                    params[0] = f;
                    params[1] = sol[1] * f;
                    params[2] = sol[2] * f;
                    linear_ok = true;
                }
            } else {
                double num = 0.0, den = 0.0;
                for (int y = 0; y < ht; ++y) {
                    const double dv = (y + 0.5) - fixed_cy_pred;
                    for (int x = 0; x < wt; ++x) {
                        const int idx = (y * wt + x) * 3;
                        const double bz = rptr[idx + 2];
                        if (bz <= cos_half_max || bz <= 1e-6)
                            continue;
                        const double du = (x + 0.5) - fixed_cx_pred;
                        const double px = rptr[idx + 0] / bz;
                        const double py = rptr[idx + 1] / bz;
                        num += du * px + dv * py;
                        den += du * du + dv * dv;
                    }
                }
                if (num > 1e-9 && den > 1e-9) {
                    params[0] = den / num;
                    params[1] = fixed_cx_pred;
                    params[2] = fixed_cy_pred;
                    linear_ok = true;
                }
            }
        } else if (fit.model == AnyCalibCameraModel::Pinhole) {
            if (!fix_pp) {
                std::array<std::array<double, 8>, 8> Ax{}, Ay{};
                std::array<double, 8> bx{}, by{};
                for (int y = 0; y < ht; ++y) {
                    const double v = (y + 0.5) / static_cast<double>(ht);
                    for (int x = 0; x < wt; ++x) {
                        const int idx = (y * wt + x) * 3;
                        const double bz = rptr[idx + 2];
                        if (bz <= cos_half_max || bz <= 1e-6)
                            continue;
                        const double u = (x + 0.5) / static_cast<double>(wt);
                        const double px = rptr[idx + 0] / bz;
                        const double py = rptr[idx + 1] / bz;
                        Ax[0][0] += u * u;
                        Ax[0][1] -= u;
                        Ax[1][1] += 1.0;
                        bx[0] += u * px;
                        bx[1] -= px;
                        Ay[0][0] += v * v;
                        Ay[0][1] -= v;
                        Ay[1][1] += 1.0;
                        by[0] += v * py;
                        by[1] -= py;
                    }
                }
                Ax[1][0] = Ax[0][1];
                Ay[1][0] = Ay[0][1];
                std::array<double, 8> sx{}, sy{};
                if (solve_linear<8>(2, Ax, bx, sx) && solve_linear<8>(2, Ay, by, sy) &&
                    sx[0] > 1e-9 && sy[0] > 1e-9) {
                    params[0] = wt / sx[0];
                    params[1] = ht / sy[0];
                    params[2] = sx[1] * params[0];
                    params[3] = sy[1] * params[1];
                    linear_ok = true;
                }
            } else {
                double nx = 0.0, dx = 0.0, ny = 0.0, dy = 0.0;
                for (int y = 0; y < ht; ++y) {
                    const double dv = (y + 0.5) - fixed_cy_pred;
                    for (int x = 0; x < wt; ++x) {
                        const int idx = (y * wt + x) * 3;
                        const double bz = rptr[idx + 2];
                        if (bz <= cos_half_max || bz <= 1e-6)
                            continue;
                        const double du = (x + 0.5) - fixed_cx_pred;
                        nx += du * (rptr[idx + 0] / bz);
                        dx += du * du;
                        ny += dv * (rptr[idx + 1] / bz);
                        dy += dv * dv;
                    }
                }
                if (nx > 1e-9 && ny > 1e-9) {
                    params[0] = dx / nx;
                    params[1] = dy / ny;
                    params[2] = fixed_cx_pred;
                    params[3] = fixed_cy_pred;
                    linear_ok = true;
                }
            }
        } else if (fit.model == AnyCalibCameraModel::SimpleRadial) {
            const int nvar = (fix_pp ? 1 : 3) + num_k;
            const int k_off = fix_pp ? 1 : 3;
            std::array<std::array<double, 8>, 8> AtA{};
            std::array<double, 8> Atb{};
            for (int y = 0; y < ht; ++y) {
                const double v = fix_pp ? ((y + 0.5) - fixed_cy_pred) / fac : (y + 0.5) / fac;
                for (int x = 0; x < wt; ++x) {
                    const int idx = (y * wt + x) * 3;
                    const double bz = rptr[idx + 2];
                    if (bz <= cos_half_max || bz <= 1e-6)
                        continue;
                    const double u = fix_pp ? ((x + 0.5) - fixed_cx_pred) / fac : (x + 0.5) / fac;
                    const double px = rptr[idx + 0] / bz;
                    const double py = rptr[idx + 1] / bz;
                    const double r2 = px * px + py * py;
                    double rx[8]{}, ry[8]{};
                    rx[0] = u;
                    ry[0] = v;
                    if (!fix_pp) {
                        rx[1] = -1.0;
                        ry[2] = -1.0;
                    }
                    double rp = r2;
                    for (int k = 0; k < num_k; ++k) {
                        rx[k_off + k] = -px * rp;
                        ry[k_off + k] = -py * rp;
                        rp *= r2;
                    }
                    for (int a = 0; a < nvar; ++a) {
                        Atb[a] += rx[a] * px + ry[a] * py;
                        for (int b = a; b < nvar; ++b)
                            AtA[a][b] += rx[a] * rx[b] + ry[a] * ry[b];
                    }
                }
            }
            for (int a = 0; a < nvar; ++a)
                for (int b = 0; b < a; ++b)
                    AtA[a][b] = AtA[b][a];
            std::array<double, 8> sol{};
            if (solve_linear<8>(nvar, AtA, Atb, sol) && sol[0] > 1e-9) {
                const double f = fac / sol[0];
                params[0] = f;
                params[1] = fix_pp ? fixed_cx_pred : sol[1] * f;
                params[2] = fix_pp ? fixed_cy_pred : sol[2] * f;
                for (int k = 0; k < num_k; ++k)
                    params[3 + k] = sol[k_off + k];
                linear_ok = true;
            }
        } else {
            // SimpleKannalaBrandt (k1..k4)
            const int nvar = (fix_pp ? 1 : 3) + num_k;
            const int k_off = fix_pp ? 1 : 3;
            std::array<std::array<double, 8>, 8> AtA{};
            std::array<double, 8> Atb{};
            for (int y = 0; y < ht; ++y) {
                const double v = fix_pp ? ((y + 0.5) - fixed_cy_pred) / fac : (y + 0.5) / fac;
                for (int x = 0; x < wt; ++x) {
                    const int idx = (y * wt + x) * 3;
                    const double bx = rptr[idx + 0];
                    const double by = rptr[idx + 1];
                    const double bz = rptr[idx + 2];
                    const double rr = std::hypot(bx, by);
                    const double theta = std::atan2(rr, bz);
                    const double scale_b = (rr > 1e-12) ? (theta / rr) : 1.0;
                    const double bsx = bx * scale_b;
                    const double bsy = by * scale_b;
                    const double u = fix_pp ? ((x + 0.5) - fixed_cx_pred) / fac : (x + 0.5) / fac;
                    double rx[8]{}, ry[8]{};
                    rx[0] = u;
                    ry[0] = v;
                    if (!fix_pp) {
                        rx[1] = -1.0;
                        ry[2] = -1.0;
                    }
                    const double t2 = theta * theta;
                    double tp = t2;
                    for (int k = 0; k < num_k; ++k) {
                        rx[k_off + k] = -tp * bsx;
                        ry[k_off + k] = -tp * bsy;
                        tp *= t2;
                    }
                    for (int a = 0; a < nvar; ++a) {
                        Atb[a] += rx[a] * bsx + ry[a] * bsy;
                        for (int b = a; b < nvar; ++b)
                            AtA[a][b] += rx[a] * rx[b] + ry[a] * ry[b];
                    }
                }
            }
            for (int a = 0; a < nvar; ++a)
                for (int b = 0; b < a; ++b)
                    AtA[a][b] = AtA[b][a];
            std::array<double, 8> sol{};
            if (solve_linear<8>(nvar, AtA, Atb, sol) && sol[0] > 1e-9) {
                const double f = fac / sol[0];
                params[0] = f;
                params[1] = fix_pp ? fixed_cx_pred : sol[1] * f;
                params[2] = fix_pp ? fixed_cy_pred : sol[2] * f;
                for (int k = 0; k < num_k; ++k)
                    params[3 + k] = sol[k_off + k];
                linear_ok = true;
            }
        }

        if (!linear_ok)
            return anycalib_error(lfs::ErrorCode::InvalidArgument,
                                  "AnyCalib linear camera fit failed (degenerate rays)");

        // 2. Nonlinear Gauss-Newton refinement in S^2 tangent space (with LM fallback safeguard)
        std::vector<int> opt_idx;
        for (int i = 0; i < full_dim; ++i) {
            if (fix_pp && (i == num_f || i == num_f + 1))
                continue;
            opt_idx.push_back(i);
        }
        const int odim = static_cast<int>(opt_idx.size());

        // Stride = 2 (~25k pixels, >3000x overdetermined for <=7 params): identical fit in <1.5 ms.
        const int stride = (ht >= 64 && wt >= 64) ? 2 : 1;

        struct CostEval {
            double mean_cost = std::numeric_limits<double>::infinity();
            int valid_cnt = 0;
        };
        auto eval_cost = [&](const std::array<double, 8>& p, int eval_stride) -> CostEval {
            double cost_sum = 0.0;
            int valid_cnt = 0;
            for (int y = 0; y < ht; y += eval_stride) {
                const double v = y + 0.5;
                for (int x = 0; x < wt; x += eval_stride) {
                    Vec3 fit_ray;
                    if (!unproject_pixel(fit.model, num_k, p.data(), x + 0.5, v, fit_ray))
                        continue;
                    const int idx = (y * wt + x) * 3;
                    const Vec3 obs_ray = normalize3({rptr[idx + 0], rptr[idx + 1], rptr[idx + 2]});
                    const double ang = geodesic_distance(obs_ray, fit_ray);
                    cost_sum += ang * ang;
                    ++valid_cnt;
                }
            }
            return {valid_cnt > 0 ? cost_sum / valid_cnt : std::numeric_limits<double>::infinity(),
                    valid_cnt};
        };

        const CostEval init_eval = eval_cost(params, stride);
        double cur_cost = init_eval.mean_cost;
        const int min_valid_cnt = std::max(16, (init_eval.valid_cnt * 98) / 100);
        double lambda = 1e-6;

        for (int iter = 0; iter < fit.max_gn_iters && odim > 0; ++iter) {
            std::array<std::array<double, 8>, 8> H{};
            std::array<double, 8> g{};
            int valid_cnt = 0;

            for (int y = 0; y < ht; y += stride) {
                const double v = y + 0.5;
                for (int x = 0; x < wt; x += stride) {
                    Vec3 fit_ray;
                    double jb[3][8]{};
                    if (!unproject_and_jac(fit.model, num_k, full_dim, params.data(),
                                           x + 0.5, v, fit_ray, jb)) {
                        continue;
                    }
                    const int idx = (y * wt + x) * 3;
                    const Vec3 obs_ray = normalize3({rptr[idx + 0], rptr[idx + 1], rptr[idx + 2]});
                    double res[2]{};
                    double jlog[2][3]{};
                    logmap_and_jac_wrt_y(obs_ray, fit_ray, res, jlog);

                    double j[2][8]{};
                    for (int a = 0; a < odim; ++a) {
                        const int pi = opt_idx[a];
                        j[0][a] = jlog[0][0] * jb[0][pi] + jlog[0][1] * jb[1][pi] +
                                  jlog[0][2] * jb[2][pi];
                        j[1][a] = jlog[1][0] * jb[0][pi] + jlog[1][1] * jb[1][pi] +
                                  jlog[1][2] * jb[2][pi];
                    }
                    for (int a = 0; a < odim; ++a) {
                        g[a] -= j[0][a] * res[0] + j[1][a] * res[1];
                        for (int b = a; b < odim; ++b)
                            H[a][b] += j[0][a] * j[0][b] + j[1][a] * j[1][b];
                    }
                    ++valid_cnt;
                }
            }
            if (valid_cnt < 16)
                break;

            for (int a = 0; a < odim; ++a) {
                for (int b = 0; b < a; ++b)
                    H[a][b] = H[b][a];
            }

            // Try pure GN step first, damp if cost increases
            bool accepted = false;
            double max_step = 0.0;
            for (int attempt = 0; attempt < 5; ++attempt) {
                auto H_try = H;
                if (attempt > 0) {
                    for (int a = 0; a < odim; ++a)
                        H_try[a][a] += lambda * std::max(1.0, H[a][a]);
                }
                std::array<double, 8> delta{};
                if (!solve_linear<8>(odim, H_try, g, delta)) {
                    lambda *= 10.0;
                    continue;
                }
                auto p_try = params;
                max_step = 0.0;
                for (int a = 0; a < odim; ++a) {
                    p_try[opt_idx[a]] += delta[a];
                    max_step = std::max(max_step, std::abs(delta[a]));
                }
                const CostEval new_eval = eval_cost(p_try, stride);
                if (std::isfinite(new_eval.mean_cost) && new_eval.valid_cnt >= min_valid_cnt &&
                    new_eval.mean_cost <= cur_cost) {
                    params = p_try;
                    cur_cost = new_eval.mean_cost;
                    lambda = std::max(1e-8, lambda * 0.3);
                    accepted = true;
                    break;
                }
                lambda *= 10.0;
            }
            if (!accepted || max_step < 1e-6)
                break;
        }

        // Compute final RMS angular error in degrees
        const double final_mse_rad2 = eval_cost(params, stride).mean_cost;
        const double rms_deg =
            std::isfinite(final_mse_rad2) ? std::sqrt(final_mse_rad2) * (180.0 / std::numbers::pi) : 180.0;

        // Reverse scale and shift back to original image coordinates
        AnyCalibIntrinsics out;
        out.model = fit.model;
        out.image_width = orig_width;
        out.image_height = orig_height;
        out.rms_angular_error_deg = rms_deg;
        out.num_distortion = num_k;
        for (int k = 0; k < num_k; ++k)
            out.distortion[k] = params[num_f + 2 + k];

        if (num_f == 1) {
            const double s = 0.5 * (scale_x + scale_y);
            out.fx = params[0] / s;
            out.fy = out.fx;
            out.cx = (params[1] - shift_x) / scale_x;
            out.cy = (params[2] - shift_y) / scale_y;
        } else {
            out.fx = params[0] / scale_x;
            out.fy = params[1] / scale_y;
            out.cx = (params[2] - shift_x) / scale_x;
            out.cy = (params[3] - shift_y) / scale_y;
        }

        // Compute model-agnostic horizontal and vertical FOV from original-image edge unprojections
        std::array<double, 8> orig_params{};
        if (num_f == 1) {
            orig_params[0] = out.fx;
            orig_params[1] = out.cx;
            orig_params[2] = out.cy;
            for (int k = 0; k < num_k; ++k)
                orig_params[3 + k] = out.distortion[k];
        } else {
            orig_params[0] = out.fx;
            orig_params[1] = out.fy;
            orig_params[2] = out.cx;
            orig_params[3] = out.cy;
        }
        Vec3 r_top, r_bot, r_left, r_right;
        if (unproject_pixel(fit.model, num_k, orig_params.data(), out.cx, 0.0, r_top) &&
            unproject_pixel(fit.model, num_k, orig_params.data(), out.cx, static_cast<double>(orig_height), r_bot)) {
            out.vfov_deg = (std::acos(std::clamp(r_top.z, -1.0, 1.0)) +
                            std::acos(std::clamp(r_bot.z, -1.0, 1.0))) *
                           (180.0 / std::numbers::pi);
        } else {
            out.vfov_deg = 2.0 * std::atan(0.5 * orig_height / std::max(out.fy, 1.0)) *
                           (180.0 / std::numbers::pi);
        }
        if (unproject_pixel(fit.model, num_k, orig_params.data(), 0.0, out.cy, r_left) &&
            unproject_pixel(fit.model, num_k, orig_params.data(), static_cast<double>(orig_width), out.cy, r_right)) {
            out.hfov_deg = (std::acos(std::clamp(r_left.z, -1.0, 1.0)) +
                            std::acos(std::clamp(r_right.z, -1.0, 1.0))) *
                           (180.0 / std::numbers::pi);
        } else {
            out.hfov_deg = 2.0 * std::atan(0.5 * orig_width / std::max(out.fx, 1.0)) *
                           (180.0 / std::numbers::pi);
        }

        out.valid = std::isfinite(out.fx) && std::isfinite(out.fy) &&
                    out.fx > 1.0 && out.fy > 1.0 &&
                    std::isfinite(out.cx) && std::isfinite(out.cy);
        (void)npix;
        return out;
    }

} // namespace lfs::core::nn::models
