/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/geometry.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>

namespace lfs::slam::engine {

    namespace {
        Eigen::Matrix3d leftJacobianSO3(const Eigen::Vector3d& omega) {
            const double theta2 = omega.squaredNorm();
            const Eigen::Matrix3d K = skew(omega);
            if (theta2 < 1e-12)
                return Eigen::Matrix3d::Identity() + 0.5 * K + (1.0 / 6.0) * (K * K);
            const double theta = std::sqrt(theta2);
            const double a = (1.0 - std::cos(theta)) / theta2;
            const double b = (theta - std::sin(theta)) / (theta2 * theta);
            return Eigen::Matrix3d::Identity() + a * K + b * (K * K);
        }

        Eigen::Matrix3d leftJacobianInvSO3(const Eigen::Vector3d& omega) {
            const double theta2 = omega.squaredNorm();
            const Eigen::Matrix3d K = skew(omega);
            if (theta2 < 1e-12)
                return Eigen::Matrix3d::Identity() - 0.5 * K + (1.0 / 12.0) * (K * K);
            const double theta = std::sqrt(theta2);
            const double half = 0.5 * theta;
            const double c = (1.0 / theta2) * (1.0 - half / std::tan(half));
            return Eigen::Matrix3d::Identity() - 0.5 * K + c * (K * K);
        }

        // Monomial index maps for degree <= 1, <= 2, <= 3 polynomials in (x, y, z):
        // Deg <= 1 (4 terms):  [x, y, z, 1]
        // Deg <= 2 (10 terms): [x2, xy, y2, xz, yz, z2, x, y, z, 1]
        // Deg <= 3 (20 terms): [x3, x2y, xy2, y3, x2z, xyz, y2z, xz2, yz2, z3,
        //                       x2, xy, y2, xz, yz, z2, x, y, z, 1]
        using Poly1 = std::array<double, 4>;
        using Poly2 = std::array<double, 10>;
        using Poly3 = std::array<double, 20>;

        constexpr int kMul11[4][4] = {
            // x, y, z, 1 -> index in Poly2: [x2, xy, y2, xz, yz, z2, x, y, z, 1]
            {0, 1, 3, 6},
            {1, 2, 4, 7},
            {3, 4, 5, 8},
            {6, 7, 8, 9},
        };

        constexpr int kMul21[10][4] = {
            // [x2, xy, y2, xz, yz, z2, x, y, z, 1] * [x, y, z, 1] -> index in Poly3
            {0, 1, 4, 10},    // x2 * (x,y,z,1) = x3, x2y, x2z, x2
            {1, 2, 5, 11},    // xy * (x,y,z,1) = x2y, xy2, xyz, xy
            {2, 3, 6, 12},    // y2 * (x,y,z,1) = xy2, y3, y2z, y2
            {4, 5, 7, 13},    // xz * (x,y,z,1) = x2z, xyz, xz2, xz
            {5, 6, 8, 14},    // yz * (x,y,z,1) = xyz, y2z, yz2, yz
            {7, 8, 9, 15},    // z2 * (x,y,z,1) = xz2, yz2, z3, z2
            {10, 11, 13, 16}, // x * (x,y,z,1) = x2, xy, xz, x
            {11, 12, 14, 17}, // y * (x,y,z,1) = xy, y2, yz, y
            {13, 14, 15, 18}, // z * (x,y,z,1) = xz, yz, z2, z
            {16, 17, 18, 19}, // 1 * (x,y,z,1) = x, y, z, 1
        };

        Poly2 mul11(const Poly1& a, const Poly1& b) {
            Poly2 out{};
            out.fill(0.0);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    out[kMul11[i][j]] += a[i] * b[j];
            return out;
        }

        Poly3 mul21(const Poly2& a, const Poly1& b) {
            Poly3 out{};
            out.fill(0.0);
            for (int i = 0; i < 10; ++i)
                for (int j = 0; j < 4; ++j)
                    out[kMul21[i][j]] += a[i] * b[j];
            return out;
        }

        Poly2 add2(const Poly2& a, const Poly2& b) {
            Poly2 out;
            for (int i = 0; i < 10; ++i)
                out[i] = a[i] + b[i];
            return out;
        }

        Poly2 sub2(const Poly2& a, const Poly2& b) {
            Poly2 out;
            for (int i = 0; i < 10; ++i)
                out[i] = a[i] - b[i];
            return out;
        }

        Poly3 add3(const Poly3& a, const Poly3& b) {
            Poly3 out;
            for (int i = 0; i < 20; ++i)
                out[i] = a[i] + b[i];
            return out;
        }

        Poly3 sub3(const Poly3& a, const Poly3& b) {
            Poly3 out;
            for (int i = 0; i < 20; ++i)
                out[i] = a[i] - b[i];
            return out;
        }

        // Solve real roots of cubic c3*t^3 + c2*t^2 + c1*t + c0 = 0 (returns 1 to 3 roots).
        std::vector<double> solveRealCubic(double c3, double c2, double c1, double c0) {
            std::vector<double> roots;
            if (std::abs(c3) < 1e-14) {
                if (std::abs(c2) < 1e-14) {
                    if (std::abs(c1) > 1e-14)
                        roots.push_back(-c0 / c1);
                    return roots;
                }
                const double disc = c1 * c1 - 4.0 * c2 * c0;
                if (disc >= 0.0) {
                    const double s = std::sqrt(disc);
                    roots.push_back((-c1 - s) / (2.0 * c2));
                    roots.push_back((-c1 + s) / (2.0 * c2));
                }
                return roots;
            }
            const double a = c2 / c3;
            const double b = c1 / c3;
            const double c = c0 / c3;
            const double p = b - a * a / 3.0;
            const double q = (2.0 * a * a * a) / 27.0 - (a * b) / 3.0 + c;
            const double disc = 0.25 * q * q + (p * p * p) / 27.0;
            const double shift = a / 3.0;
            if (disc > 1e-14) {
                const double s = std::sqrt(disc);
                roots.push_back(std::cbrt(-0.5 * q + s) + std::cbrt(-0.5 * q - s) - shift);
            } else if (disc >= -1e-14) {
                const double u = std::cbrt(-0.5 * q);
                roots.push_back(2.0 * u - shift);
                roots.push_back(-u - shift);
            } else {
                const double r = std::sqrt(std::max(0.0, -p / 3.0));
                const double cos_arg = std::clamp(-0.5 * q / std::max(1e-30, r * r * r), -1.0, 1.0);
                const double phi = std::acos(cos_arg);
                constexpr double kTwoPiOver3 = 2.0 * std::numbers::pi / 3.0;
                roots.push_back(2.0 * r * std::cos(phi / 3.0) - shift);
                roots.push_back(2.0 * r * std::cos((phi + 2.0 * std::numbers::pi) / 3.0) - shift);
                roots.push_back(2.0 * r * std::cos((phi + 4.0 * std::numbers::pi) / 3.0) - shift);
                (void)kTwoPiOver3;
            }
            // Polish each root with 2 Newton iterations
            for (double& r : roots) {
                for (int k = 0; k < 2; ++k) {
                    const double f = ((r + a) * r + b) * r + c;
                    const double df = (3.0 * r + 2.0 * a) * r + b;
                    if (std::abs(df) > 1e-14)
                        r -= f / df;
                }
            }
            return roots;
        }
    } // namespace

    SE3 expSE3(const Eigen::Matrix<double, 6, 1>& xi) {
        const Eigen::Vector3d omega = xi.head<3>();
        const Eigen::Vector3d v = xi.tail<3>();
        return {expSO3(omega), leftJacobianSO3(omega) * v};
    }

    Eigen::Matrix<double, 6, 1> logSE3(const SE3& T) {
        Eigen::Matrix<double, 6, 1> xi;
        const Eigen::Vector3d omega = logSO3(T.R);
        xi.head<3>() = omega;
        xi.tail<3>() = leftJacobianInvSO3(omega) * T.t;
        return xi;
    }

    Sim3 expSim3(const Eigen::Matrix<double, 7, 1>& xi) {
        const Eigen::Vector3d omega = xi.head<3>();
        const Eigen::Vector3d v = xi.segment<3>(3);
        const double sigma = xi[6];
        const double s = std::exp(sigma);
        const Eigen::Matrix3d R = expSO3(omega);
        // Accurate W matrix for Sim(3) translation exponential (small-angle & general).
        Eigen::Matrix3d W = Eigen::Matrix3d::Identity();
        const double theta2 = omega.squaredNorm();
        const double theta = std::sqrt(theta2);
        const Eigen::Matrix3d K = skew(omega);
        const Eigen::Matrix3d K2 = K * K;
        if (std::abs(sigma) < 1e-6) {
            W = leftJacobianSO3(omega);
        } else {
            const double A = (s - 1.0) / sigma;
            if (theta < 1e-6) {
                const double B = ((sigma - 1.0) * s + 1.0) / (sigma * sigma);
                W = A * Eigen::Matrix3d::Identity() + B * K;
            } else {
                const double s2t2 = sigma * sigma + theta2;
                const double sin_t = std::sin(theta);
                const double cos_t = std::cos(theta);
                const double B = (s * (sigma * sin_t - theta * cos_t) + theta) / (theta * s2t2);
                const double C = A / theta2 - (s * (sigma * cos_t + theta * sin_t) - sigma) / (theta2 * s2t2);
                W = A * Eigen::Matrix3d::Identity() + B * K + C * K2;
            }
        }
        return {s, R, W * v};
    }

    Eigen::Matrix<double, 7, 1> logSim3(const Sim3& S) {
        Eigen::Matrix<double, 7, 1> xi;
        const Eigen::Vector3d omega = logSO3(S.R);
        const double sigma = std::log(std::max(1e-12, S.s));
        xi.head<3>() = omega;
        xi[6] = sigma;
        // Compute W and invert (3x3) for exact logarithm.
        Eigen::Matrix<double, 7, 1> probe = xi;
        probe.segment<3>(3).setZero();
        // Rebuild W directly
        Eigen::Matrix3d W;
        const double theta2 = omega.squaredNorm();
        const double theta = std::sqrt(theta2);
        const Eigen::Matrix3d K = skew(omega);
        if (std::abs(sigma) < 1e-6) {
            W = leftJacobianSO3(omega);
        } else {
            const double s = S.s;
            const double A = (s - 1.0) / sigma;
            if (theta < 1e-6) {
                const double B = ((sigma - 1.0) * s + 1.0) / (sigma * sigma);
                W = A * Eigen::Matrix3d::Identity() + B * K;
            } else {
                const double s2t2 = sigma * sigma + theta2;
                const double sin_t = std::sin(theta);
                const double cos_t = std::cos(theta);
                const double B = (s * (sigma * sin_t - theta * cos_t) + theta) / (theta * s2t2);
                const double C = A / theta2 - (s * (sigma * cos_t + theta * sin_t) - sigma) / (theta2 * s2t2);
                W = A * Eigen::Matrix3d::Identity() + B * K + C * (K * K);
            }
        }
        xi.segment<3>(3) = W.lu().solve(S.t);
        return xi;
    }

    std::vector<Eigen::Matrix3d> solveEssential5Point(
        const std::array<Eigen::Vector3d, 5>& b1,
        const std::array<Eigen::Vector3d, 5>& b2) {
        Eigen::Matrix<double, 5, 9> Q;
        for (int i = 0; i < 5; ++i) {
            const auto& u = b1[i];
            const auto& v = b2[i];
            Q(i, 0) = v.x() * u.x();
            Q(i, 1) = v.x() * u.y();
            Q(i, 2) = v.x() * u.z();
            Q(i, 3) = v.y() * u.x();
            Q(i, 4) = v.y() * u.y();
            Q(i, 5) = v.y() * u.z();
            Q(i, 6) = v.z() * u.x();
            Q(i, 7) = v.z() * u.y();
            Q(i, 8) = v.z() * u.z();
        }

        // Nullspace of Q is the last 4 columns of V in Q = U S V^T.
        Eigen::JacobiSVD<Eigen::Matrix<double, 5, 9>> svd(Q, Eigen::ComputeFullV);
        const Eigen::Matrix<double, 9, 4> nullspace = svd.matrixV().rightCols<4>();

        // Represent E(x, y, z) = x*E0 + y*E1 + z*E2 + E3 where each entry is Poly1.
        std::array<std::array<Poly1, 3>, 3> E;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const int idx = r * 3 + c;
                E[r][c] = {nullspace(idx, 0), nullspace(idx, 1), nullspace(idx, 2), nullspace(idx, 3)};
            }
        }

        // Compute EEt = E * E^T (3x3 of Poly2) and trace(EEt) (Poly2).
        std::array<std::array<Poly2, 3>, 3> EEt;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                Poly2 sum{};
                sum.fill(0.0);
                for (int k = 0; k < 3; ++k)
                    sum = add2(sum, mul11(E[r][k], E[c][k]));
                EEt[r][c] = sum;
            }
        }
        Poly2 tr = add2(add2(EEt[0][0], EEt[1][1]), EEt[2][2]);
        for (double& v : tr)
            v *= 0.5;

        // Build 10x20 constraint matrix A:
        // Rows 0..8: EEt * E - 0.5 * trace(EEt) * E = 0
        // Row 9: det(E) = 0
        Eigen::Matrix<double, 10, 20> A;
        int row = 0;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                Poly3 eq{};
                eq.fill(0.0);
                for (int k = 0; k < 3; ++k)
                    eq = add3(eq, mul21(EEt[r][k], E[k][c]));
                eq = sub3(eq, mul21(tr, E[r][c]));
                for (int j = 0; j < 20; ++j)
                    A(row, j) = eq[j];
                ++row;
            }
        }
        // det(E) = E00*(E11*E22 - E12*E21) - E01*(E10*E22 - E12*E20) + E02*(E10*E21 - E11*E20)
        const Poly2 m0 = sub2(mul11(E[1][1], E[2][2]), mul11(E[1][2], E[2][1]));
        const Poly2 m1 = sub2(mul11(E[1][0], E[2][2]), mul11(E[1][2], E[2][0]));
        const Poly2 m2 = sub2(mul11(E[1][0], E[2][1]), mul11(E[1][1], E[2][0]));
        const Poly3 det_eq = add3(sub3(mul21(m0, E[0][0]), mul21(m1, E[0][1])), mul21(m2, E[0][2]));
        for (int j = 0; j < 20; ++j)
            A(9, j) = det_eq[j];

        // Eliminate degree-3 monomials (cols 0..9) in terms of basis B (cols 10..19).
        const Eigen::Matrix<double, 10, 10> A_left = A.leftCols<10>();
        const Eigen::Matrix<double, 10, 10> A_right = A.rightCols<10>();
        const Eigen::FullPivLU<Eigen::Matrix<double, 10, 10>> lu(A_left);
        if (!lu.isInvertible())
            return {};
        const Eigen::Matrix<double, 10, 10> C = -lu.solve(A_right);
        if (!C.allFinite())
            return {};

        // Multiplication-by-x action matrix on B = [x2, xy, y2, xz, yz, z2, x, y, z, 1].
        Eigen::Matrix<double, 10, 10> Mx = Eigen::Matrix<double, 10, 10>::Zero();
        Mx.row(0) = C.row(0); // x * x2 = x3
        Mx.row(1) = C.row(1); // x * xy = x2y
        Mx.row(2) = C.row(2); // x * y2 = xy2
        Mx.row(3) = C.row(4); // x * xz = x2z
        Mx.row(4) = C.row(5); // x * yz = xyz
        Mx.row(5) = C.row(7); // x * z2 = xz2
        Mx(6, 0) = 1.0;       // x * x  = x2
        Mx(7, 1) = 1.0;       // x * y  = xy
        Mx(8, 3) = 1.0;       // x * z  = xz
        Mx(9, 6) = 1.0;       // x * 1  = x

        Eigen::EigenSolver<Eigen::Matrix<double, 10, 10>> es(Mx, true);
        if (es.info() != Eigen::Success)
            return {};

        std::vector<Eigen::Matrix3d> solutions;
        solutions.reserve(10);
        const auto& evals = es.eigenvalues();
        const auto& evecs = es.eigenvectors();
        for (int i = 0; i < 10; ++i) {
            if (std::abs(evals[i].imag()) > 1e-6)
                continue;
            const double w = evecs(9, i).real();
            if (!std::isfinite(w) || std::abs(w) < 1e-12)
                continue;
            const double x = evecs(6, i).real() / w;
            const double y = evecs(7, i).real() / w;
            const double z = evecs(8, i).real() / w;
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            Eigen::Matrix<double, 9, 1> e_vec =
                x * nullspace.col(0) + y * nullspace.col(1) + z * nullspace.col(2) + nullspace.col(3);
            const double n = e_vec.norm();
            if (!(n > 1e-12))
                continue;
            e_vec /= n;
            Eigen::Matrix3d E_mat;
            E_mat << e_vec[0], e_vec[1], e_vec[2],
                e_vec[3], e_vec[4], e_vec[5],
                e_vec[6], e_vec[7], e_vec[8];
            solutions.push_back(E_mat);
        }
        return solutions;
    }

    std::array<SE3, 4> decomposeEssential(const Eigen::Matrix3d& E) {
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d U = svd.matrixU();
        Eigen::Matrix3d Vt = svd.matrixV().transpose();
        if (U.determinant() < 0.0)
            U.col(2) *= -1.0;
        if (Vt.determinant() < 0.0)
            Vt.row(2) *= -1.0;

        Eigen::Matrix3d W;
        W << 0.0, -1.0, 0.0,
            1.0, 0.0, 0.0,
            0.0, 0.0, 1.0;

        const Eigen::Matrix3d R1 = U * W * Vt;
        const Eigen::Matrix3d R2 = U * W.transpose() * Vt;
        const Eigen::Vector3d t = U.col(2).normalized();
        return {{
            {R1, t},
            {R1, -t},
            {R2, t},
            {R2, -t},
        }};
    }

    std::optional<Eigen::Matrix3d> solveHomography4Point(
        const std::array<Eigen::Vector2d, 4>& p1,
        const std::array<Eigen::Vector2d, 4>& p2) {
        Eigen::Matrix<double, 8, 9> A;
        for (int i = 0; i < 4; ++i) {
            const double x = p1[i].x(), y = p1[i].y();
            const double u = p2[i].x(), v = p2[i].y();
            A.row(2 * i) << -x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u;
            A.row(2 * i + 1) << 0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v;
        }
        Eigen::JacobiSVD<Eigen::Matrix<double, 8, 9>> svd(A, Eigen::ComputeFullV);
        const Eigen::Matrix<double, 9, 1> h = svd.matrixV().col(8);
        if (!h.allFinite() || h.norm() < 1e-12)
            return std::nullopt;
        Eigen::Matrix3d H;
        H << h[0], h[1], h[2],
            h[3], h[4], h[5],
            h[6], h[7], h[8];
        if (std::abs(H.determinant()) < 1e-12)
            return std::nullopt;
        return H;
    }

    std::vector<SE3> decomposeHomography(const Eigen::Matrix3d& H_in) {
        // Faugeras-Lustman SVD decomposition of calibrated homography H = R + t*n^T / d.
        Eigen::JacobiSVD<Eigen::Matrix3d> svd_init(H_in);
        const double d_mid = svd_init.singularValues()[1];
        if (!std::isfinite(d_mid) || d_mid < 1e-12)
            return {};
        Eigen::Matrix3d H = H_in / d_mid;
        if (H.determinant() < 0.0)
            H = -H;

        Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
        const Eigen::Vector3d s = svd.singularValues();
        const double d1 = s[0], d2 = s[1], d3 = s[2];
        if (d1 - d3 < 1e-7) {
            // Pure rotation (no translation parallax).
            return {};
        }
        Eigen::Matrix3d U = svd.matrixU();
        Eigen::Matrix3d V = svd.matrixV();
        const double det_sign = U.determinant() * V.determinant();
        if (det_sign < 0.0) {
            U.col(2) *= -1.0;
        }

        const double denom = d1 * d1 - d3 * d3;
        if (!(denom > 1e-14))
            return {};
        const double x1 = std::sqrt(std::max(0.0, (d1 * d1 - d2 * d2) / denom));
        const double x3 = std::sqrt(std::max(0.0, (d2 * d2 - d3 * d3) / denom));

        const double sin_theta = std::sqrt(std::max(0.0, (d1 * d1 - d2 * d2) * (d2 * d2 - d3 * d3))) / ((d1 + d3) * d2);
        const double cos_theta = (d2 * d2 + d1 * d3) / ((d1 + d3) * d2);

        std::vector<SE3> poses;
        poses.reserve(4);
        for (int sgn1 : {-1, 1}) {
            for (int sgn3 : {-1, 1}) {
                // Only sign combinations with sgn1 * sgn3 = +1 or -1 give 4 distinct solutions;
                // d' > 0 branch covers all unique (R, +-t) up to scale.
                const double e1 = double(sgn1);
                const double e3 = double(sgn3);
                Eigen::Matrix3d Rp;
                Rp << cos_theta, 0.0, -e1 * e3 * sin_theta,
                    0.0, 1.0, 0.0,
                    e1 * e3 * sin_theta, 0.0, cos_theta;
                Eigen::Vector3d tp((d1 - d3) * e1 * x1, 0.0, -(d1 - d3) * e3 * x3);
                Eigen::Matrix3d R = U * Rp * V.transpose();
                if (R.determinant() < 0.0)
                    continue;
                Eigen::Vector3d t = U * tp;
                const double tn = t.norm();
                if (tn > 1e-12)
                    poses.push_back({R, t / tn});
            }
        }
        return poses;
    }

    std::vector<SE3> solveP3P(
        const std::array<Eigen::Vector3d, 3>& bearings,
        const std::array<Eigen::Vector3d, 3>& world_points) {
        // Lambda-Twist P3P (Persson & Nordberg 2018) on unit bearing vectors.
        const Eigen::Vector3d& y1 = bearings[0];
        const Eigen::Vector3d& y2 = bearings[1];
        const Eigen::Vector3d& y3 = bearings[2];
        const Eigen::Vector3d& X1 = world_points[0];
        const Eigen::Vector3d& X2 = world_points[1];
        const Eigen::Vector3d& X3 = world_points[2];

        const double a12 = (X1 - X2).squaredNorm();
        const double a13 = (X1 - X3).squaredNorm();
        const double a23 = (X2 - X3).squaredNorm();
        if (a12 < 1e-12 || a13 < 1e-12 || a23 < 1e-12)
            return {};

        const double b12 = -2.0 * y1.dot(y2);
        const double b13 = -2.0 * y1.dot(y3);
        const double b23 = -2.0 * y2.dot(y3);

        // Quadratic forms M_ij: lambda^T M_ij lambda = a_ij
        Eigen::Matrix3d M12 = Eigen::Matrix3d::Zero();
        M12(0, 0) = 1.0;
        M12(1, 1) = 1.0;
        M12(0, 1) = M12(1, 0) = 0.5 * b12;

        Eigen::Matrix3d M13 = Eigen::Matrix3d::Zero();
        M13(0, 0) = 1.0;
        M13(2, 2) = 1.0;
        M13(0, 2) = M13(2, 0) = 0.5 * b13;

        Eigen::Matrix3d M23 = Eigen::Matrix3d::Zero();
        M23(1, 1) = 1.0;
        M23(2, 2) = 1.0;
        M23(1, 2) = M23(2, 1) = 0.5 * b23;

        // Homogeneous forms D1, D2: lambda^T D1 lambda = 0, lambda^T D2 lambda = 0
        const Eigen::Matrix3d D1 = M12 * a23 - M23 * a12;
        const Eigen::Matrix3d D2 = M13 * a23 - M23 * a13;

        // Cubic det(D1 + gamma * D2) = c3*g^3 + c2*g^2 + c1*g + c0 = 0
        auto det3 = [](const Eigen::Vector3d& c0, const Eigen::Vector3d& c1, const Eigen::Vector3d& c2) {
            return c0.dot(c1.cross(c2));
        };
        const double c0 = D1.determinant();
        const double c3 = D2.determinant();
        const double c1 = det3(D2.col(0), D1.col(1), D1.col(2)) +
                          det3(D1.col(0), D2.col(1), D1.col(2)) +
                          det3(D1.col(0), D1.col(1), D2.col(2));
        const double c2 = det3(D1.col(0), D2.col(1), D2.col(2)) +
                          det3(D2.col(0), D1.col(1), D2.col(2)) +
                          det3(D2.col(0), D2.col(1), D1.col(2));

        const auto gammas = solveRealCubic(c3, c2, c1, c0);
        if (gammas.empty())
            return {};

        // Choose a real root gamma where D0 = D1 + gamma*D2 is indefinite (one pos, one neg, one ~0 eigenvalue).
        Eigen::Matrix3d D0;
        Eigen::Vector3d w1, w2;
        bool factored = false;
        for (const double g : gammas) {
            D0 = D1 + g * D2;
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(D0);
            if (es.info() != Eigen::Success)
                continue;
            const Eigen::Vector3d ev = es.eigenvalues();
            const Eigen::Matrix3d V = es.eigenvectors();
            // Sort by |ev| ascending to identify the near-zero eigenvalue.
            std::array<int, 3> ord = {0, 1, 2};
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return std::abs(ev[a]) < std::abs(ev[b]); });
            const double e1 = ev[ord[1]];
            const double e2 = ev[ord[2]];
            if (e1 * e2 >= 0.0)
                continue;
            const double s1 = std::sqrt(std::abs(e1));
            const double s2 = std::sqrt(std::abs(e2));
            w1 = s1 * V.col(ord[1]) + s2 * V.col(ord[2]);
            w2 = s1 * V.col(ord[1]) - s2 * V.col(ord[2]);
            factored = true;
            break;
        }
        if (!factored)
            return {};

        std::vector<Eigen::Vector3d> lambdas;
        lambdas.reserve(4);
        const std::array<Eigen::Vector3d, 2> planes = {w1, w2};
        for (const auto& w : planes) {
            // Parameterize w^T lambda = 0 with two basis vectors u, v in R^3 orthogonal to w:
            // lambda = alpha * u + beta * v. Substitute into lambda^T D1 lambda = 0 (or D2).
            Eigen::Vector3d wn = w.normalized();
            Eigen::Vector3d tmp = std::abs(wn.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
            Eigen::Vector3d u = wn.cross(tmp).normalized();
            Eigen::Vector3d v = wn.cross(u);

            // Pick whichever of D1, D2 gives better conditioned quadratic on span(u, v).
            auto solve_on_plane = [&](const Eigen::Matrix3d& D) {
                const double q2 = u.dot(D * u);
                const double q1 = 2.0 * u.dot(D * v);
                const double q0 = v.dot(D * v);
                if (std::abs(q2) + std::abs(q1) + std::abs(q0) < 1e-14)
                    return false;
                auto push_dir = [&](Eigen::Vector3d dir) {
                    if (dir.x() < 0.0)
                        dir = -dir;
                    if (dir.x() <= 1e-9 || dir.y() <= 1e-9 || dir.z() <= 1e-9)
                        return;
                    const double rhs = dir.dot(M23 * dir);
                    if (!(rhs > 1e-12))
                        return;
                    const double scale = std::sqrt(a23 / rhs);
                    Eigen::Vector3d l = scale * dir;
                    // 2 Gauss-Newton polish iterations on exact distance equations.
                    for (int iter = 0; iter < 2; ++iter) {
                        Eigen::Vector3d r;
                        r[0] = l[0] * l[0] + l[1] * l[1] + b12 * l[0] * l[1] - a12;
                        r[1] = l[0] * l[0] + l[2] * l[2] + b13 * l[0] * l[2] - a13;
                        r[2] = l[1] * l[1] + l[2] * l[2] + b23 * l[1] * l[2] - a23;
                        Eigen::Matrix3d J;
                        J << 2.0 * l[0] + b12 * l[1], 2.0 * l[1] + b12 * l[0], 0.0,
                            2.0 * l[0] + b13 * l[2], 0.0, 2.0 * l[2] + b13 * l[0],
                            0.0, 2.0 * l[1] + b23 * l[2], 2.0 * l[2] + b23 * l[1];
                        const Eigen::Vector3d dl = J.fullPivLu().solve(r);
                        if (!dl.allFinite())
                            break;
                        l -= dl;
                    }
                    if (l.allFinite() && l.x() > 1e-6 && l.y() > 1e-6 && l.z() > 1e-6)
                        lambdas.push_back(l);
                };
                if (std::abs(q2) > 1e-12) {
                    const double disc = q1 * q1 - 4.0 * q2 * q0;
                    if (disc < -1e-10)
                        return true;
                    const double sq = std::sqrt(std::max(0.0, disc));
                    const double t1 = (-q1 + sq) / (2.0 * q2);
                    const double t2 = (-q1 - sq) / (2.0 * q2);
                    push_dir(t1 * u + v);
                    if (sq > 1e-10)
                        push_dir(t2 * u + v);
                } else if (std::abs(q1) > 1e-12) {
                    push_dir(u);
                    push_dir((-q0 / q1) * u + v);
                }
                return true;
            };
            if (!solve_on_plane(D1))
                solve_on_plane(D2);
        }

        // Convert each valid (l1, l2, l3) to SE3 pose T_cw via 3-point rigid alignment.
        std::vector<SE3> poses;
        poses.reserve(lambdas.size());
        const Eigen::Vector3d mu_w = (X1 + X2 + X3) / 3.0;
        Eigen::Matrix3d W_pts;
        W_pts.col(0) = X1 - mu_w;
        W_pts.col(1) = X2 - mu_w;
        W_pts.col(2) = X3 - mu_w;

        for (const auto& l : lambdas) {
            const Eigen::Vector3d P1 = l[0] * y1;
            const Eigen::Vector3d P2 = l[1] * y2;
            const Eigen::Vector3d P3 = l[2] * y3;
            const Eigen::Vector3d mu_c = (P1 + P2 + P3) / 3.0;
            Eigen::Matrix3d C_pts;
            C_pts.col(0) = P1 - mu_c;
            C_pts.col(1) = P2 - mu_c;
            C_pts.col(2) = P3 - mu_c;

            const Eigen::Matrix3d H = C_pts * W_pts.transpose();
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d U = svd.matrixU();
            const Eigen::Matrix3d V = svd.matrixV();
            Eigen::Matrix3d R = U * V.transpose();
            if (R.determinant() < 0.0) {
                U.col(2) *= -1.0;
                R = U * V.transpose();
            }
            const Eigen::Vector3d t = mu_c - R * mu_w;
            if (R.allFinite() && t.allFinite())
                poses.push_back({R, t});
        }
        return poses;
    }

    TriangulatedPoint triangulateRays(
        const Eigen::Vector3d& origin1, const Eigen::Vector3d& dir1_unit,
        const Eigen::Vector3d& origin2, const Eigen::Vector3d& dir2_unit) {
        TriangulatedPoint out;
        const Eigen::Vector3d w0 = origin1 - origin2;
        const double b = dir1_unit.dot(dir2_unit);
        const double denom = 1.0 - b * b;
        out.cos_parallax = std::clamp(b, -1.0, 1.0);
        if (!(denom > 1e-10))
            return out;
        const double d = dir1_unit.dot(w0);
        const double e = dir2_unit.dot(w0);
        const double t1 = (b * e - d) / denom;
        const double t2 = (e - b * d) / denom;
        if (!std::isfinite(t1) || !std::isfinite(t2) || !(t1 > 1e-4) || !(t2 > 1e-4))
            return out;
        out.depth1 = t1;
        out.depth2 = t2;
        out.position = 0.5 * ((origin1 + t1 * dir1_unit) + (origin2 + t2 * dir2_unit));
        out.valid = out.position.allFinite();
        return out;
    }

    TriangulatedPoint triangulateRigObservations(
        const SE3& T1_cw, const Eigen::Vector3d& rig_origin1, const Eigen::Vector3d& rig_dir1,
        const SE3& T2_cw, const Eigen::Vector3d& rig_origin2, const Eigen::Vector3d& rig_dir2) {
        const SE3 T1_wc = T1_cw.inverse();
        const SE3 T2_wc = T2_cw.inverse();
        const Eigen::Vector3d o1 = T1_wc * rig_origin1;
        const Eigen::Vector3d d1 = (T1_wc.R * rig_dir1).normalized();
        const Eigen::Vector3d o2 = T2_wc * rig_origin2;
        const Eigen::Vector3d d2 = (T2_wc.R * rig_dir2).normalized();
        return triangulateRays(o1, d1, o2, d2);
    }

    std::optional<Sim3> solveUmeyamaSim3(
        const std::span<const Eigen::Vector3d> src,
        const std::span<const Eigen::Vector3d> dst,
        const bool fix_scale) {
        const size_t n = src.size();
        if (n < 3 || dst.size() != n)
            return std::nullopt;
        Eigen::Vector3d mu_s = Eigen::Vector3d::Zero();
        Eigen::Vector3d mu_d = Eigen::Vector3d::Zero();
        for (size_t i = 0; i < n; ++i) {
            mu_s += src[i];
            mu_d += dst[i];
        }
        mu_s /= double(n);
        mu_d /= double(n);

        Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
        double var_s = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const Eigen::Vector3d xs = src[i] - mu_s;
            const Eigen::Vector3d xd = dst[i] - mu_d;
            cov += xd * xs.transpose();
            var_s += xs.squaredNorm();
        }
        cov /= double(n);
        var_s /= double(n);
        if (!(var_s > 1e-12))
            return std::nullopt;

        Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d U = svd.matrixU();
        const Eigen::Matrix3d V = svd.matrixV();
        Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
        if (U.determinant() * V.determinant() < 0.0)
            D(2, 2) = -1.0;

        const Eigen::Matrix3d R = U * D * V.transpose();
        double scale = 1.0;
        if (!fix_scale) {
            const Eigen::Vector3d sv = svd.singularValues();
            scale = (sv[0] * D(0, 0) + sv[1] * D(1, 1) + sv[2] * D(2, 2)) / var_s;
            if (!std::isfinite(scale) || !(scale > 1e-6))
                return std::nullopt;
        }
        const Eigen::Vector3d t = mu_d - scale * (R * mu_s);
        Sim3 out{scale, R, t};
        return out.finite() ? std::optional<Sim3>(out) : std::nullopt;
    }

    PnpRansacResult solvePnpRansac(
        const CameraModel& camera,
        const std::span<const PnpObservation> observations,
        const double reprojection_threshold_px,
        const int max_iterations,
        const uint64_t seed) {
        PnpRansacResult best;
        const size_t n = observations.size();
        if (n < 4)
            return best;

        const double thresh_sq = reprojection_threshold_px * reprojection_threshold_px;
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<size_t> dist(0, n - 1);
        double best_score = std::numeric_limits<double>::infinity();
        best.inliers.assign(n, 0);

        // On wide-baseline rigs (>= 10 cm inter-sensor baseline), central P3P is only
        // geometrically exact when all 3 sampled rays share the same sensor optical center;
        // purely uniform triples across N sensors waste (1 - 1/N^2) of iterations (75% on
        // 2-cam rigs, 96% on 5-cam rigs) on parallax-corrupted hypotheses. Sample mostly
        // from same-sensor buckets while reserving a global mixed-sensor fallback fraction
        // so thin frames where no single sensor holds >= 3 inliers can still recover a pose.
        // Compact near-concentric rigs (< 10 cm baseline) keep pure global sampling so
        // opposite-hemisphere correspondences continue to condition 360-degree poses well.
        struct SensorBucket {
            unsigned sensor = 0;
            std::vector<size_t> indices;
        };
        std::vector<SensorBucket> valid_buckets;
        std::vector<size_t> bucket_cum_weights;
        std::vector<int> obs_to_bucket;
        size_t total_bucket_obs = 0;
        if (camera.isRig() && camera.maxPairwiseBaseline() >= 0.10) {
            const unsigned n_sensors = camera.sensorCount();
            std::vector<std::vector<size_t>> per_sensor(n_sensors);
            for (size_t k = 0; k < n; ++k) {
                const unsigned s = observations[k].sensor;
                if (s < n_sensors && camera.usesSensor(s))
                    per_sensor[s].push_back(k);
            }
            for (unsigned s = 0; s < n_sensors; ++s) {
                if (per_sensor[s].size() >= 3) {
                    total_bucket_obs += per_sensor[s].size();
                    bucket_cum_weights.push_back(total_bucket_obs);
                    valid_buckets.push_back({s, std::move(per_sensor[s])});
                }
            }
            if (!valid_buckets.empty()) {
                obs_to_bucket.assign(n, -1);
                for (size_t bi = 0; bi < valid_buckets.size(); ++bi) {
                    for (const size_t idx : valid_buckets[bi].indices)
                        obs_to_bucket[idx] = static_cast<int>(bi);
                }
            }
        }
        const bool use_sensor_buckets = !valid_buckets.empty();
        const double p_same_sensor =
            use_sensor_buckets
                ? ((total_bucket_obs == n)
                       ? 0.90
                       : std::clamp(double(total_bucket_obs) / double(n), 0.25, 0.85))
                : 0.0;
        const double p_global_mix = 1.0 - p_same_sensor;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<size_t> cur_bucket_inliers(valid_buckets.size(), 0);

        auto draw_three_distinct = [&](size_t pool_size, size_t& a, size_t& b, size_t& c) {
            a = std::uniform_int_distribution<size_t>(0, pool_size - 1)(rng);
            b = std::uniform_int_distribution<size_t>(0, pool_size - 2)(rng);
            if (b >= a)
                ++b;
            c = std::uniform_int_distribution<size_t>(0, pool_size - 3)(rng);
            const size_t lo = std::min(a, b);
            const size_t hi = std::max(a, b);
            if (c >= lo)
                ++c;
            if (c >= hi)
                ++c;
        };

        int dynamic_limit = max_iterations;
        std::vector<uint8_t> cur_inliers(n, 0);

        for (int iter = 0; iter < dynamic_limit; ++iter) {
            size_t i0 = 0, i1 = 0, i2 = 0;
            if (use_sensor_buckets) {
                if (u01(rng) < p_same_sensor) {
                    const size_t pick = std::uniform_int_distribution<size_t>(0, total_bucket_obs - 1)(rng);
                    const size_t bi = static_cast<size_t>(
                        std::upper_bound(bucket_cum_weights.begin(), bucket_cum_weights.end(), pick) -
                        bucket_cum_weights.begin());
                    const auto& bucket = valid_buckets[std::min(bi, valid_buckets.size() - 1)].indices;
                    size_t a = 0, b = 0, c = 0;
                    draw_three_distinct(bucket.size(), a, b, c);
                    i0 = bucket[a];
                    i1 = bucket[b];
                    i2 = bucket[c];
                } else {
                    draw_three_distinct(n, i0, i1, i2);
                }
            } else {
                i0 = dist(rng);
                i1 = dist(rng);
                i2 = dist(rng);
                if (i0 == i1 || i0 == i2 || i1 == i2)
                    continue;
            }
            const unsigned s0 = observations[i0].sensor;
            const bool same_rig_sensor =
                camera.isRig() && s0 == observations[i1].sensor && s0 == observations[i2].sensor;
            const std::array<Eigen::Vector3d, 3> bearings =
                same_rig_sensor
                    ? std::array<Eigen::Vector3d, 3>{
                          camera.R_sr(s0) * observations[i0].rig_dir,
                          camera.R_sr(s0) * observations[i1].rig_dir,
                          camera.R_sr(s0) * observations[i2].rig_dir,
                      }
                    : std::array<Eigen::Vector3d, 3>{
                          observations[i0].rig_dir,
                          observations[i1].rig_dir,
                          observations[i2].rig_dir,
                      };
            const std::array<Eigen::Vector3d, 3> world = {
                observations[i0].world,
                observations[i1].world,
                observations[i2].world,
            };
            auto candidates = solveP3P(bearings, world);
            if (same_rig_sensor) {
                const Eigen::Matrix3d R_rs = camera.R_sr(s0).transpose();
                const Eigen::Vector3d& t_sr = camera.t_sr(s0);
                for (auto& pose : candidates) {
                    pose.R = orthonormalizeSO3(R_rs * pose.R);
                    pose.t = R_rs * (pose.t - t_sr);
                }
            }
            for (const auto& pose : candidates) {
                size_t count = 0;
                double msac_score = 0.0;
                std::fill(cur_inliers.begin(), cur_inliers.end(), uint8_t(0));
                if (use_sensor_buckets)
                    std::fill(cur_bucket_inliers.begin(), cur_bucket_inliers.end(), size_t(0));
                for (size_t k = 0; k < n; ++k) {
                    const auto& obs = observations[k];
                    const Eigen::Vector3d p_rig = pose * obs.world;
                    Eigen::Vector2d uv;
                    if (camera.projectRig(obs.sensor, p_rig, uv, true)) {
                        const double err2 = (uv - obs.pixel).squaredNorm();
                        if (err2 < thresh_sq) {
                            cur_inliers[k] = 1;
                            ++count;
                            if (use_sensor_buckets && obs_to_bucket[k] >= 0)
                                ++cur_bucket_inliers[size_t(obs_to_bucket[k])];
                            msac_score += err2;
                        } else {
                            msac_score += thresh_sq;
                        }
                    } else {
                        msac_score += thresh_sq;
                    }
                }
                if (count > best.inlier_count || (count == best.inlier_count && msac_score < best_score)) {
                    best.success = count >= 8;
                    best.pose_cw = pose;
                    best.inlier_count = count;
                    best.inliers = cur_inliers;
                    best_score = msac_score;
                    // Adaptive RANSAC stopping bound (99.5% confidence).
                    double p_all_inliers = 0.0;
                    if (use_sensor_buckets) {
                        double p_bucket = 0.0;
                        for (size_t bi = 0; bi < valid_buckets.size(); ++bi) {
                            const size_t nb = valid_buckets[bi].indices.size();
                            const size_t kb = cur_bucket_inliers[bi];
                            if (kb >= 3) {
                                const double w_b = double(nb) / double(total_bucket_obs);
                                const double p_b = (double(kb) / double(nb)) *
                                                   (double(kb - 1) / double(nb - 1)) *
                                                   (double(kb - 2) / double(nb - 2));
                                p_bucket += w_b * p_b;
                            }
                        }
                        if (p_bucket > 0.0) {
                            // Conservative exact lower bound on drawing an exact central single-sensor inlier triple.
                            p_all_inliers = p_same_sensor * p_bucket;
                        } else if (count >= 3) {
                            // No single sensor holds >= 3 inliers; rely on the mixed-sensor fallback rate.
                            const double p_global = (double(count) / double(n)) *
                                                    (double(count - 1) / double(n - 1)) *
                                                    (double(count - 2) / double(n - 2));
                            p_all_inliers = p_global_mix * p_global;
                        }
                    } else {
                        const double ratio = double(count) / double(n);
                        p_all_inliers = ratio * ratio * ratio;
                    }
                    if (p_all_inliers > 1e-6 && p_all_inliers < 0.999999) {
                        const int needed = int(std::ceil(std::log(0.005) / std::log(1.0 - p_all_inliers)));
                        dynamic_limit = std::min(dynamic_limit, std::max(30, needed));
                    } else if (p_all_inliers >= 0.999999) {
                        dynamic_limit = std::min(dynamic_limit, iter + 10);
                    }
                }
            }
        }
        return best;
    }

    Sim3RansacResult solveSim3Ransac(
        const CameraModel& camera,
        const SE3& T_a_cw,
        const SE3& T_b_cw,
        const std::span<const Sim3Observation> observations,
        const bool fix_scale,
        const double reprojection_threshold_px,
        const int max_iterations,
        const uint64_t seed) {
        Sim3RansacResult best;
        const size_t n = observations.size();
        if (n < 6)
            return best;

        // Transform world landmarks into each keyframe's camera frame once.
        std::vector<Eigen::Vector3d> pa_cam(n), pb_cam(n);
        for (size_t i = 0; i < n; ++i) {
            pa_cam[i] = T_a_cw * observations[i].point_a;
            pb_cam[i] = T_b_cw * observations[i].point_b;
        }

        const double thresh_sq = reprojection_threshold_px * reprojection_threshold_px;
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<size_t> dist(0, n - 1);
        double best_score = std::numeric_limits<double>::infinity();
        best.inliers.assign(n, 0);
        std::vector<uint8_t> cur_inliers(n, 0);
        std::vector<uint8_t> refit_inliers(n, 0);
        std::vector<Eigen::Vector3d> inl_src;
        std::vector<Eigen::Vector3d> inl_dst;
        inl_src.reserve(n);
        inl_dst.reserve(n);

        auto evaluate_cand = [&](const Sim3& cand, std::vector<uint8_t>& out_inliers,
                                 size_t& out_count, double& out_score) {
            const Sim3 inv = cand.inverse();
            out_count = 0;
            out_score = 0.0;
            std::fill(out_inliers.begin(), out_inliers.end(), uint8_t(0));
            for (size_t k = 0; k < n; ++k) {
                Eigen::Vector2d uv_a, uv_b;
                const bool ok_a = camera.projectRig(observations[k].sensor_a, cand * pb_cam[k], uv_a, true);
                const bool ok_b = camera.projectRig(observations[k].sensor_b, inv * pa_cam[k], uv_b, true);
                if (ok_a && ok_b) {
                    const double err_a = (uv_a - observations[k].pixel_a).squaredNorm();
                    const double err_b = (uv_b - observations[k].pixel_b).squaredNorm();
                    if (err_a < thresh_sq && err_b < thresh_sq) {
                        out_inliers[k] = 1;
                        ++out_count;
                        out_score += 0.5 * (err_a + err_b);
                        continue;
                    }
                }
                out_score += thresh_sq;
            }
        };

        int dynamic_limit = max_iterations;
        for (int iter = 0; iter < dynamic_limit; ++iter) {
            size_t i0 = dist(rng), i1 = dist(rng), i2 = dist(rng);
            if (i0 == i1 || i0 == i2 || i1 == i2)
                continue;
            const std::array<Eigen::Vector3d, 3> src = {pb_cam[i0], pb_cam[i1], pb_cam[i2]};
            const std::array<Eigen::Vector3d, 3> dst = {pa_cam[i0], pa_cam[i1], pa_cam[i2]};
            const auto cand = solveUmeyamaSim3(src, dst, fix_scale);
            if (!cand)
                continue;
            if (!fix_scale && (cand->s < 0.125 || cand->s > 8.0))
                continue;

            size_t count = 0;
            double score = 0.0;
            evaluate_cand(*cand, cur_inliers, count, score);

            if (count > best.inlier_count || (count == best.inlier_count && score < best_score)) {
                best.success = count >= 12;
                best.S_a_from_b = *cand;
                best.inlier_count = count;
                best.inliers = cur_inliers;
                best_score = score;

                // Local Optimization (LO-RANSAC): refit Umeyama on all inliers whenever a new best is found.
                for (int lo = 0; lo < 2 && best.inlier_count >= 6; ++lo) {
                    inl_src.clear();
                    inl_dst.clear();
                    for (size_t k = 0; k < n; ++k) {
                        if (best.inliers[k]) {
                            inl_src.push_back(pb_cam[k]);
                            inl_dst.push_back(pa_cam[k]);
                        }
                    }
                    const auto refit = solveUmeyamaSim3(inl_src, inl_dst, fix_scale);
                    if (!refit || (!fix_scale && (refit->s < 0.125 || refit->s > 8.0)))
                        break;
                    size_t rcount = 0;
                    double rscore = 0.0;
                    evaluate_cand(*refit, refit_inliers, rcount, rscore);
                    if (rcount > best.inlier_count || (rcount == best.inlier_count && rscore < best_score - 1e-9)) {
                        const bool grew = rcount > best.inlier_count;
                        best.success = rcount >= 12;
                        best.S_a_from_b = *refit;
                        best.inlier_count = rcount;
                        best.inliers = refit_inliers;
                        best_score = rscore;
                        if (!grew)
                            break;
                    } else {
                        break;
                    }
                }

                const double ratio = double(best.inlier_count) / double(n);
                const double p3 = ratio * ratio * ratio;
                if (p3 > 1e-6 && p3 < 0.999999) {
                    const int needed = int(std::ceil(std::log(0.005) / std::log(1.0 - p3)));
                    dynamic_limit = std::min(dynamic_limit, std::max(40, needed));
                } else if (p3 >= 0.999999) {
                    dynamic_limit = std::min(dynamic_limit, iter + 10);
                }
            }
        }
        return best;
    }

} // namespace lfs::slam::engine
