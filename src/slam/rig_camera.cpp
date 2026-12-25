/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rig_camera.hpp"
#include "rig_camera_detail.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <limits>

namespace lfs::slam::rig {
    namespace {

        constexpr double kEpsilon = 1e-12;
        constexpr double kPi = 3.141592653589793238462643383279502884;

        bool finite(const Eigen::Vector2d& v) { return v.allFinite(); }
        bool finite(const Eigen::Vector3d& v) { return v.allFinite(); }

        bool fail(std::string* reason, const char* message) {
            if (reason)
                *reason = message;
            return false;
        }

        double theta_radius(const LensCalibration& c, double theta) {
            const double t2 = theta * theta;
            const auto& k = c.theta_polynomial;
            return theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
        }

        double theta_derivative(const LensCalibration& c, double theta) {
            const double t2 = theta * theta;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t6 * t2;
            const auto& k = c.theta_polynomial;
            return 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 +
                   7.0 * k[2] * t6 + 9.0 * k[3] * t8;
        }

        double theta_radius5(const LensCalibration& c, double theta) {
            const double t2 = theta * theta;
            const auto& k = c.theta_polynomial5;
            // Horner evaluation in theta^2 matches the pinned Silver Bullet
            // shader's KB forward polynomial, including its fifth term.
            return theta * (1.0 + t2 *
                                      (k[0] + t2 * (k[1] + t2 *
                                                               (k[2] + t2 * (k[3] + t2 * k[4])))));
        }

        double theta_derivative5(const LensCalibration& c, double theta) {
            const double t2 = theta * theta;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double t10 = t8 * t2;
            const auto& k = c.theta_polynomial5;
            return 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 +
                   7.0 * k[2] * t6 + 9.0 * k[3] * t8 + 11.0 * k[4] * t10;
        }

        Eigen::Vector2d distort_theta5(const LensCalibration& c, Eigen::Vector2d q) {
            const double x = q.x(), y = q.y();
            const double r2 = q.squaredNorm();
            const double p1 = c.theta_tangential[0];
            const double p2 = c.theta_tangential[1];
            // Brown-Conrady is applied to the normalized radial point after
            // KB, as in fisheye_to_hequirect.wgsl in the pinned reference.
            return {
                x + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
                y + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
            };
        }

        std::optional<Eigen::Vector2d> undistort_theta5(
            const LensCalibration& c, Eigen::Vector2d target) {
            const double radial_max = theta_radius5(c, c.theta_max);
            if (!finite(target) || !(radial_max >= 0.0) || !std::isfinite(radial_max))
                return std::nullopt;
            // Tangential distortion can move an in-domain edge point outside
            // the radial circle. Bound the Newton search by a conservative
            // Brown-Conrady image-domain envelope rather than radial_max
            // alone, while still requiring the converged undistorted point to
            // lie in the declared radial domain.
            const double tangent_strength =
                std::max(std::abs(c.theta_tangential[0]), std::abs(c.theta_tangential[1]));
            const double tangent_bound = radial_max +
                                         4.0 * tangent_strength * radial_max * radial_max;
            if (!std::isfinite(tangent_bound) ||
                target.norm() > tangent_bound * (1.0 + 1e-10))
                return std::nullopt;
            Eigen::Vector2d q = target;
            const double q_limit = std::max(1.0, tangent_bound) * (1.0 + 1e-10);
            const double radial_limit = radial_max * (1.0 + 1e-8) + 1e-12;
            for (int iteration = 0; iteration < 32; ++iteration) {
                if (!finite(q) || q.norm() > q_limit)
                    return std::nullopt;
                const Eigen::Vector2d error = distort_theta5(c, q) - target;
                if (!finite(error))
                    return std::nullopt;
                if (error.squaredNorm() <= 1e-22)
                    return q.norm() <= radial_limit
                               ? std::optional<Eigen::Vector2d>(q)
                               : std::nullopt;
                const double x = q.x(), y = q.y();
                const double p1 = c.theta_tangential[0];
                const double p2 = c.theta_tangential[1];
                Eigen::Matrix2d jacobian;
                jacobian(0, 0) = 1.0 + 2.0 * p1 * y + 6.0 * p2 * x;
                jacobian(0, 1) = 2.0 * p1 * x + 2.0 * p2 * y;
                jacobian(1, 0) = jacobian(0, 1);
                jacobian(1, 1) = 1.0 + 6.0 * p1 * y + 2.0 * p2 * x;
                const double determinant = jacobian.determinant();
                if (!jacobian.allFinite() || !std::isfinite(determinant) ||
                    std::abs(determinant) <= 1e-14)
                    return std::nullopt;
                const Eigen::Vector2d step = jacobian.inverse() * error;
                if (!finite(step))
                    return std::nullopt;
                const double old_error = error.squaredNorm();
                double factor = 1.0;
                bool accepted = false;
                for (int trial = 0; trial < 10; ++trial) {
                    const Eigen::Vector2d candidate = q - factor * step;
                    if (finite(candidate) && candidate.norm() <= q_limit &&
                        (distort_theta5(c, candidate) - target).squaredNorm() < old_error) {
                        q = candidate;
                        accepted = true;
                        break;
                    }
                    factor *= 0.5;
                }
                if (!accepted)
                    return std::nullopt;
            }
            return q.norm() <= radial_limit && (distort_theta5(c, q) - target).norm() <= 1e-10
                       ? std::optional<Eigen::Vector2d>(q)
                       : std::nullopt;
        }

        Eigen::Vector2d distort_unified(const LensCalibration& c, Eigen::Vector2d q) {
            const auto& k = c.insta360_distortion;
            const double x = q.x(), y = q.y();
            const double r2 = x * x + y * y;
            const double r4 = r2 * r2;
            const double r6 = r4 * r2;
            return {
                x * (1.0 + k[0] * r2 + k[1] * r4 + k[2] * r6) +
                    2.0 * k[3] * x * y + k[4] * (r2 + 2.0 * x * x),
                y * (1.0 + k[0] * r2 + k[1] * r4 + k[2] * r6) +
                    2.0 * k[4] * x * y + k[3] * (r2 + 2.0 * y * y),
            };
        }

        Eigen::Matrix2d unified_distortion_jacobian(const LensCalibration& c, Eigen::Vector2d q) {
            const auto& k = c.insta360_distortion;
            const double x = q.x(), y = q.y();
            const double r2 = x * x + y * y, r4 = r2 * r2;
            const double radial = 1.0 + k[0] * r2 + k[1] * r4 + k[2] * r4 * r2;
            const double radial_slope = 2.0 * (k[0] + 2.0 * k[1] * r2 + 3.0 * k[2] * r4);
            Eigen::Matrix2d jacobian;
            jacobian(0, 0) = radial + x * x * radial_slope + 2.0 * k[3] * y + 6.0 * k[4] * x;
            jacobian(0, 1) = x * y * radial_slope + 2.0 * k[3] * x + 2.0 * k[4] * y;
            jacobian(1, 0) = x * y * radial_slope + 2.0 * k[4] * y + 2.0 * k[3] * x;
            jacobian(1, 1) = radial + y * y * radial_slope + 2.0 * k[4] * x + 6.0 * k[3] * y;
            return jacobian;
        }

        std::optional<Eigen::Vector2d> undistort_unified(const LensCalibration& c,
                                                         Eigen::Vector2d target) {
            Eigen::Vector2d q = target;
            for (int i = 0; i < 48; ++i) {
                if (!finite(q))
                    return std::nullopt;
                const Eigen::Vector2d error = distort_unified(c, q) - target;
                if (error.norm() < 1e-10)
                    return q;
                const Eigen::Matrix2d jacobian = unified_distortion_jacobian(c, q);
                if (!jacobian.allFinite() || std::abs(jacobian.determinant()) <= 1e-14)
                    return std::nullopt;
                const Eigen::Vector2d step = jacobian.inverse() * error;
                if (!finite(step))
                    return std::nullopt;
                // Backtracking keeps Newton inside the calibrated branch near the
                // high-distortion edge while retaining a deterministic bounded cost.
                double factor = 1.0;
                const double old_error = error.squaredNorm();
                bool accepted = false;
                for (int trial = 0; trial < 8; ++trial) {
                    const Eigen::Vector2d candidate = q - factor * step;
                    if (candidate.norm() <= 1e5 &&
                        (distort_unified(c, candidate) - target).squaredNorm() < old_error) {
                        q = candidate;
                        accepted = true;
                        break;
                    }
                    factor *= 0.5;
                }
                if (!accepted)
                    return std::nullopt;
            }
            return (distort_unified(c, q) - target).norm() < 1e-8
                       ? std::optional<Eigen::Vector2d>(q)
                       : std::nullopt;
        }

        std::optional<Eigen::Vector3d> unified_inverse(const LensCalibration& c,
                                                       Eigen::Vector2d q,
                                                       InverseBranch branch) {
            const double r2 = q.squaredNorm();
            const double discriminant = 1.0 + (1.0 - c.insta360_distortion[5] *
                                                         c.insta360_distortion[5]) *
                                                  r2;
            if (!(discriminant >= -1e-12) || !std::isfinite(discriminant))
                return std::nullopt;
            const double root = std::sqrt(std::max(0.0, discriminant));
            const double xi = c.insta360_distortion[5];
            const double denominator = 1.0 + r2;
            const double plus = (xi + root) / denominator;
            const double minus = (xi - root) / denominator;
            const Eigen::Vector3d plus_ray(plus * q.x(), plus * q.y(), plus - xi);
            const Eigen::Vector3d minus_ray(minus * q.x(), minus * q.y(), minus - xi);
            const bool plus_valid = finite(plus_ray) && plus_ray.norm() > kEpsilon &&
                                    (plus_ray.z() + xi) > kEpsilon;
            const bool minus_valid = finite(minus_ray) && minus_ray.norm() > kEpsilon &&
                                     (minus_ray.z() + xi) > kEpsilon;
            if (!plus_valid && !minus_valid)
                return std::nullopt;
            if (branch == InverseBranch::RejectAmbiguous && plus_valid && minus_valid &&
                (plus_ray - minus_ray).norm() > 1e-8)
                return std::nullopt;
            const Eigen::Vector3d* selected = nullptr;
            if (branch == InverseBranch::PlusRoot) {
                if (plus_valid)
                    selected = &plus_ray;
            } else if (branch == InverseBranch::MinusRoot) {
                if (minus_valid)
                    selected = &minus_ray;
            } else if (plus_valid && !minus_valid) {
                selected = &plus_ray;
            } else if (minus_valid && !plus_valid) {
                selected = &minus_ray;
            }
            if (!selected)
                return std::nullopt;
            return selected->normalized();
        }

        // Forward q0 = (x, y) / (z + xi) on a unit ray. The two inverse
        // roots of that q0 are the line-sphere intersections from the Mei
        // centre (0, 0, -xi). Algebra: discriminant = (1 + xi z)^2 / (z+xi)^2,
        // so plus recovers the ray iff 1 + xi z >= 0 and minus iff
        // 1 + xi z <= 0. On the inner Newton disc the two sphere points are
        // separated by >> 1e-7 and the reconstruction residual is << 1e-7,
        // so the sign matches the 1e-7 round trip. nullopt means "call
        // unified_inverse": RejectAmbiguous with xi in (1, 1+kEpsilon],
        // where minus validity is a knife-edge on kEpsilon.
        std::optional<bool> unified_inner_sheet_accepts(double xi, double z,
                                                        InverseBranch branch) {
            if (!std::isfinite(xi) || !std::isfinite(z))
                return std::nullopt;
            const double sheet = 1.0 + xi * z;
            if (branch == InverseBranch::PlusRoot)
                return sheet >= 0.0;
            if (branch == InverseBranch::MinusRoot)
                return sheet <= 0.0;
            if (xi > 1.0 + kEpsilon)
                return false;
            if (xi <= 1.0 && xi > -1.0 + kEpsilon)
                return sheet >= 0.0;
            return std::nullopt;
        }

        std::optional<double> theta_inverse(const LensCalibration& c, double radius) {
            if (!(radius >= 0.0) || !std::isfinite(radius))
                return std::nullopt;
            if (radius <= kEpsilon)
                return 0.0;
            const double upper = theta_radius(c, c.theta_max);
            if (!(upper >= radius) || !std::isfinite(upper))
                return std::nullopt;
            // valid() guarantees strict monotonicity on [0, theta_max]; safeguarded Newton-bisection
            // converges to machine precision in ~4 iterations instead of 64 bisection steps.
            double lo = 0.0, hi = c.theta_max;
            double theta = std::clamp(radius * (c.theta_max / std::max(upper, kEpsilon)), lo, hi);
            const double tol = 1e-12 * std::max(1.0, radius);
            for (int j = 0; j < 24; ++j) {
                const double f = theta_radius(c, theta) - radius;
                if (f < 0.0)
                    lo = theta;
                else
                    hi = theta;
                if (std::abs(f) <= tol || (hi - lo) <= 1e-13)
                    break;
                const double df = theta_derivative(c, theta);
                const double next = (df > kEpsilon) ? (theta - f / df) : (0.5 * (lo + hi));
                theta = (next > lo && next < hi) ? next : (0.5 * (lo + hi));
            }
            if (!(theta_derivative(c, theta) > kEpsilon) ||
                std::abs(theta_radius(c, theta) - radius) > 1e-10 * std::max(1.0, radius))
                return std::nullopt;
            return theta;
        }

        struct Theta4DomainCacheEntry {
            bool occupied = false;
            std::array<double, 4> radial{};
            double theta_max = 0.0;
            bool valid = false;
            const char* reason = nullptr;
        };

        bool validate_theta4_domain(const LensCalibration& c, std::string* reason) {
            thread_local std::array<Theta4DomainCacheEntry, 2> cache{};
            thread_local unsigned next_slot = 0;
            for (const auto& entry : cache) {
                if (entry.occupied && entry.theta_max == c.theta_max &&
                    entry.radial == c.theta_polynomial)
                    return entry.valid ? true : fail(reason, entry.reason);
            }

            const char* failure = nullptr;
            double previous_radius = 0.0;
            for (int i = 0; i <= 1024; ++i) {
                const double theta = c.theta_max * static_cast<double>(i) / 1024.0;
                const double radius = theta_radius(c, theta);
                if (!std::isfinite(radius) || !(radius >= 0.0) ||
                    !(theta_derivative(c, theta) > kEpsilon) ||
                    (i > 0 && !(radius > previous_radius))) {
                    failure = "theta polynomial is non-injective in its declared domain";
                    break;
                }
                previous_radius = radius;
            }

            auto& entry = cache[next_slot];
            next_slot = (next_slot + 1) % cache.size();
            entry.occupied = true;
            entry.radial = c.theta_polynomial;
            entry.theta_max = c.theta_max;
            entry.valid = failure == nullptr;
            entry.reason = failure;
            return entry.valid ? true : fail(reason, entry.reason);
        }

        std::optional<double> theta_inverse5(const LensCalibration& c, double radius) {
            if (!(radius >= 0.0) || !std::isfinite(radius))
                return std::nullopt;
            if (radius <= kEpsilon)
                return 0.0;
            const double upper = theta_radius5(c, c.theta_max);
            if (!(upper >= radius) || !std::isfinite(upper))
                return std::nullopt;
            // valid() checks strict monotonicity on [0, theta_max]; safeguarded Newton-bisection
            // converges to machine precision in ~4 iterations instead of 64 bisection steps.
            double lo = 0.0, hi = c.theta_max;
            double theta = std::clamp(radius * (c.theta_max / std::max(upper, kEpsilon)), lo, hi);
            const double tol = 1e-12 * std::max(1.0, radius);
            for (int i = 0; i < 24; ++i) {
                const double f = theta_radius5(c, theta) - radius;
                if (f < 0.0)
                    lo = theta;
                else
                    hi = theta;
                if (std::abs(f) <= tol || (hi - lo) <= 1e-13)
                    break;
                const double df = theta_derivative5(c, theta);
                const double next = (df > kEpsilon) ? (theta - f / df) : (0.5 * (lo + hi));
                theta = (next > lo && next < hi) ? next : (0.5 * (lo + hi));
            }
            if (!(theta_derivative5(c, theta) > kEpsilon) ||
                std::abs(theta_radius5(c, theta) - radius) >
                    1e-10 * std::max(1.0, radius))
                return std::nullopt;
            return theta;
        }

        struct Theta5DomainCacheEntry {
            bool occupied = false;
            std::array<double, 5> radial{};
            std::array<double, 2> tangential{};
            double theta_max = 0.0;
            bool valid = false;
            const char* reason = nullptr;
        };

        // Domain validation is independent of K, dimensions, and provenance.
        // Keep only two exact-key entries per calling thread: tracking normally
        // alternates the two lenses, while exact key comparison makes every
        // coefficient/domain mutation a miss. NaNs are rejected before lookup
        // and therefore cannot hit a cached entry.
        bool validate_theta5_domain(const LensCalibration& c, std::string* reason) {
            thread_local std::array<Theta5DomainCacheEntry, 2> cache{};
            thread_local unsigned next_slot = 0;
            for (const auto& entry : cache) {
                if (entry.occupied && entry.theta_max == c.theta_max &&
                    entry.radial == c.theta_polynomial5 &&
                    entry.tangential == c.theta_tangential)
                    return entry.valid ? true : fail(reason, entry.reason);
            }

            const char* failure = nullptr;
            constexpr int samples = 1024;
            double previous_radius = 0.0;
            for (int i = 0; i <= samples; ++i) {
                const double theta = c.theta_max * static_cast<double>(i) / samples;
                const double radius = theta_radius5(c, theta);
                if (!std::isfinite(radius) || !(radius >= 0.0) ||
                    !(theta_derivative5(c, theta) > kEpsilon) ||
                    (i > 0 && !(radius > previous_radius))) {
                    failure = "five-term theta polynomial is non-injective in its declared domain";
                    break;
                }
                previous_radius = radius;
            }
            if (!failure) {
                // Brown coefficients are normalized-space coefficients. Reject
                // a declared calibration whose local map is singular at fixed
                // radial/azimuth samples. This numeric audit is not a proof of
                // global injectivity or a physical field-of-view calibration.
                const double radial_max = previous_radius;
                for (int radial_i = 0; radial_i <= 16 && !failure; ++radial_i) {
                    const double radius = radial_max * static_cast<double>(radial_i) / 16.0;
                    for (int angle_i = 0; angle_i < 16; ++angle_i) {
                        const double angle = 2.0 * kPi * static_cast<double>(angle_i) / 16.0;
                        const double x = radius * std::cos(angle), y = radius * std::sin(angle);
                        const double p1 = c.theta_tangential[0], p2 = c.theta_tangential[1];
                        const double a = 1.0 + 2.0 * p1 * y + 6.0 * p2 * x;
                        const double b = 2.0 * p1 * x + 2.0 * p2 * y;
                        const double d = 1.0 + 6.0 * p1 * y + 2.0 * p2 * x;
                        const double determinant = a * d - b * b;
                        if (!std::isfinite(determinant) || determinant <= 1e-10) {
                            failure = "theta tangential map is singular in its declared domain";
                            break;
                        }
                    }
                }
            }

            auto& entry = cache[next_slot];
            next_slot = (next_slot + 1) % cache.size();
            entry.occupied = true;
            entry.radial = c.theta_polynomial5;
            entry.tangential = c.theta_tangential;
            entry.theta_max = c.theta_max;
            entry.valid = failure == nullptr;
            entry.reason = failure;
            return failure ? fail(reason, failure) : true;
        }

        bool unified_newton_accepts_q0(const LensCalibration& c, Eigen::Vector2d q0) {
            const Eigen::Vector2d normalized = distort_unified(c, q0);
            const auto recovered = undistort_unified(c, normalized);
            return recovered && (*recovered - q0).norm() <= 1e-7;
        }

        // After ray.normalize(), |q0| cannot exceed this. Larger radii exist
        // only as folded Newton preimages and are unreachable from a unit ray.
        double unified_unit_q0_bound(double xi) {
            if (!std::isfinite(xi) || xi < 0.0)
                return std::numeric_limits<double>::quiet_NaN();
            const double z_lo = std::max(-1.0, std::nextafter(kEpsilon - xi, 1.0));
            if (!(z_lo <= 1.0) || !(z_lo + xi > kEpsilon))
                return std::numeric_limits<double>::quiet_NaN();
            auto q0sq = [xi](double z) {
                const double d = z + xi;
                return (1.0 - z * z) / (d * d);
            };
            double max_sq = q0sq(z_lo);
            max_sq = std::max(max_sq, q0sq(1.0));
            if (xi > 0.0) {
                const double z_crit = -1.0 / xi;
                if (z_crit >= z_lo && z_crit <= 1.0)
                    max_sq = std::max(max_sq, q0sq(z_crit));
            }
            if (!std::isfinite(max_sq) || max_sq < 0.0)
                return std::numeric_limits<double>::infinity();
            return std::sqrt(max_sq);
        }

        struct UnifiedNewtonDomainEntry {
            bool occupied = false;
            std::array<double, 6> coeffs{};
            double r_inner_sq = 0.0;
            double r_outer_sq = std::numeric_limits<double>::infinity();
            bool fallback = true;
            bool has_outer = false;
        };

        UnifiedNewtonDomainEntry compute_unified_newton_domain(const LensCalibration& c) {
            UnifiedNewtonDomainEntry out;
            out.coeffs = c.insta360_distortion;

            const double r_bound = unified_unit_q0_bound(c.insta360_distortion[5]);
            constexpr double kScanCap = 8.0;
            const bool bound_finite = std::isfinite(r_bound) && r_bound > 0.0;
            const double r_scan = bound_finite ? std::min(r_bound, kScanCap) : kScanCap;
            const bool outer_reliable = bound_finite && r_bound <= kScanCap;
            if (!(r_scan > 0.0) || !std::isfinite(r_scan))
                return out;

            constexpr int kAzimuths = 1024;
            constexpr int kBisectIters = 64;
            const int mono_samples =
                std::max(128, std::min(4096, static_cast<int>(r_scan / 0.005) + 1));

            std::array<double, kAzimuths> accept_lo{};
            std::array<double, kAzimuths> reject_hi{};
            bool any_reject = false;
            double min_lo = r_scan;
            double max_hi = 0.0;

            for (int i = 0; i < kAzimuths; ++i) {
                const double phi = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(kAzimuths);
                const double cphi = std::cos(phi);
                const double sphi = std::sin(phi);
                auto q_at = [&](double r) -> Eigen::Vector2d {
                    return {r * cphi, r * sphi};
                };

                if (!unified_newton_accepts_q0(c, q_at(0.0)))
                    return out;

                bool seen_reject = false;
                double last_accept = 0.0;
                double first_reject = r_scan;
                for (int s = 1; s <= mono_samples; ++s) {
                    const double r = r_scan * static_cast<double>(s) / static_cast<double>(mono_samples);
                    const bool ok = unified_newton_accepts_q0(c, q_at(r));
                    if (ok) {
                        if (seen_reject)
                            return out;
                        last_accept = r;
                    } else if (!seen_reject) {
                        seen_reject = true;
                        first_reject = r;
                    }
                }

                if (!seen_reject) {
                    accept_lo[i] = r_scan;
                    reject_hi[i] = r_scan;
                    continue;
                }

                any_reject = true;
                double lo = last_accept;
                double hi = first_reject;
                for (int it = 0; it < kBisectIters; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    if (unified_newton_accepts_q0(c, q_at(mid)))
                        lo = mid;
                    else
                        hi = mid;
                }
                accept_lo[i] = lo;
                reject_hi[i] = hi;
                min_lo = std::min(min_lo, lo);
                max_hi = std::max(max_hi, hi);
            }

            double max_adj = 0.0;
            for (int i = 0; i < kAzimuths; ++i) {
                const int j = (i + 1) % kAzimuths;
                max_adj = std::max(max_adj, std::abs(accept_lo[i] - accept_lo[j]));
            }

            // Adjacent-azimuth spacing is 2 pi / 1024. Tangential p1,p2 give a
            // two-lobe boundary, so the sampled adjacent step already bounds
            // the between-sample dip; 4x that step plus 1e-6 covers a sample
            // sitting between two local peaks plus 64-iteration bisection
            // leftover. The 1e-3 relative shrink keeps inner q0 off the
            // ill-conditioned Newton edge.
            const double abs_margin = 4.0 * max_adj + 1e-6;
            double r_inner = min_lo - abs_margin;
            if (r_inner > 0.0 && std::isfinite(r_inner))
                r_inner *= 1.0 - 1e-3;
            else
                r_inner = 0.0;

            double r_outer = std::numeric_limits<double>::infinity();
            bool has_outer = false;
            if (any_reject && outer_reliable) {
                r_outer = max_hi + abs_margin;
                has_outer = std::isfinite(r_outer) && r_outer > r_inner;
            }

            auto dir_at = [](int i, int n) {
                const double phi = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(n);
                return Eigen::Vector2d{std::cos(phi), std::sin(phi)};
            };

            auto verify = [&](double inner, double outer, bool check_outer) {
                constexpr int kVerify = 4096;
                if (inner > 0.0) {
                    for (int i = 0; i < kVerify; ++i) {
                        if (!unified_newton_accepts_q0(c, inner * dir_at(i, kVerify)))
                            return false;
                    }
                }
                if (check_outer && std::isfinite(outer)) {
                    const double r = std::min(outer, r_scan);
                    for (int i = 0; i < kVerify; ++i) {
                        if (unified_newton_accepts_q0(c, r * dir_at(i, kVerify)))
                            return false;
                    }
                }
                return true;
            };

            if (!verify(r_inner, r_outer, has_outer)) {
                r_inner *= 0.99;
                if (has_outer)
                    r_outer += abs_margin;
                if (!(r_inner > 0.0) || !verify(r_inner, r_outer, has_outer))
                    return out;
            }

            if (!(r_inner >= 0.0) || !std::isfinite(r_inner))
                return out;
            if (has_outer && !(r_outer >= r_inner))
                return out;

            out.r_inner_sq = r_inner * r_inner;
            out.r_outer_sq = has_outer ? r_outer * r_outer
                                       : std::numeric_limits<double>::infinity();
            out.fallback = false;
            out.has_outer = has_outer;
            return out;
        }

        const UnifiedNewtonDomainEntry& lookup_unified_newton_domain(const LensCalibration& c) {
            thread_local std::array<UnifiedNewtonDomainEntry, 2> cache{};
            thread_local unsigned next_slot = 0;

            for (double value : c.insta360_distortion) {
                if (!std::isfinite(value)) {
                    static const UnifiedNewtonDomainEntry kNanFallback{};
                    return kNanFallback;
                }
            }
            for (const auto& entry : cache) {
                if (entry.occupied && entry.coeffs == c.insta360_distortion)
                    return entry;
            }

            auto& entry = cache[next_slot];
            next_slot = (next_slot + 1) % cache.size();
            entry = compute_unified_newton_domain(c);
            entry.occupied = true;
            return entry;
        }

    } // namespace

    bool ImageAffine::valid(std::string* reason) const {
        if (!std::isfinite(scale_x) || !std::isfinite(scale_y) ||
            std::abs(scale_x) <= kEpsilon || std::abs(scale_y) <= kEpsilon)
            return fail(reason, "image affine scales must be finite and nonzero");
        if (!std::isfinite(offset_x) || !std::isfinite(offset_y))
            return fail(reason, "image affine offsets must be finite");
        if (output_width < 0 || output_height < 0 ||
            ((output_width == 0) != (output_height == 0)))
            return fail(reason, "image affine output dimensions are inconsistent");
        return true;
    }

    Eigen::Vector2d ImageAffine::forward(Eigen::Vector2d native) const {
        return {offset_x + scale_x * native.x(), offset_y + scale_y * native.y()};
    }

    Eigen::Vector2d ImageAffine::inverse(Eigen::Vector2d output) const {
        return {(output.x() - offset_x) / scale_x, (output.y() - offset_y) / scale_y};
    }

    bool LensCalibration::valid(std::string* reason) const {
        if (width <= 0 || height <= 0)
            return fail(reason, "lens dimensions must be positive");
        if (!camera_matrix.allFinite())
            return fail(reason, "camera matrix is non-finite");
        if (std::abs(camera_matrix(2, 0)) > 1e-12 || std::abs(camera_matrix(2, 1)) > 1e-12 ||
            std::abs(camera_matrix(2, 2) - 1.0) > 1e-12)
            return fail(reason, "camera matrix must have a normalized projective row");
        if (!(camera_matrix(0, 0) > 0.0) || !(camera_matrix(1, 1) > 0.0) ||
            !std::isfinite(camera_matrix(0, 0)) || !std::isfinite(camera_matrix(1, 1)))
            return fail(reason, "camera focal lengths must be finite and positive");
        if (!std::isfinite(camera_matrix.determinant()) ||
            std::abs(camera_matrix.determinant()) <= kEpsilon)
            return fail(reason, "camera matrix must be invertible");
        if (model != LensModel::Insta360Unified && model != LensModel::ThetaPolynomial4 &&
            model != LensModel::ThetaPolynomial5Tangential)
            return fail(reason, "unknown lens model");
        if (model == LensModel::Insta360Unified) {
            if (!std::isfinite(insta360_distortion[5]) || insta360_distortion[5] < 0.0)
                return fail(reason, "unified xi must be finite and nonnegative");
            for (double value : insta360_distortion)
                if (!std::isfinite(value))
                    return fail(reason, "unified coefficients are non-finite");
        } else if (model == LensModel::ThetaPolynomial4) {
            if (!(theta_max > 0.0) || theta_max > kPi || !std::isfinite(theta_max))
                return fail(reason, "theta polynomial theta_max must be in (0, pi]");
            for (double value : theta_polynomial)
                if (!std::isfinite(value))
                    return fail(reason, "theta coefficients are non-finite");
            if (!validate_theta4_domain(*this, reason))
                return false;
        } else {
            if (!(theta_max > 0.0) || theta_max > kPi || !std::isfinite(theta_max))
                return fail(reason, "theta polynomial theta_max must be in (0, pi]");
            for (double value : theta_polynomial5)
                if (!std::isfinite(value))
                    return fail(reason, "five-term theta coefficients are non-finite");
            for (double value : theta_tangential)
                if (!std::isfinite(value))
                    return fail(reason, "theta tangential coefficients are non-finite");

            if (!validate_theta5_domain(*this, reason))
                return false;
        }
        return true;
    }

    bool output_inside(const ImageAffine& image, Eigen::Vector2d pixel, double margin) {
        return image.output_width > 0 && image.output_height > 0 && finite(pixel) &&
               std::isfinite(margin) && margin >= 0.0 &&
               pixel.x() >= -margin && pixel.y() >= -margin &&
               pixel.x() <= static_cast<double>(image.output_width - 1) + margin &&
               pixel.y() <= static_cast<double>(image.output_height - 1) + margin;
    }

    namespace detail {
        std::optional<Eigen::Vector2d> project_assuming_valid(const LensCalibration& c, Eigen::Vector3d ray,
                                                              const ImageAffine& image, bool require_output_bounds,
                                                              InverseBranch branch) {
            if (!finite(ray) || !(ray.norm() > kEpsilon))
                return std::nullopt;
            ray.normalize();
            Eigen::Vector2d normalized;
            if (c.model == LensModel::Insta360Unified) {
                const double xi = c.insta360_distortion[5];
                const double denominator = ray.z() + xi;
                // A positive denominator admits negative-z rays, but does not
                // distinguish the two sphere branches when xi > 1.
                if (!(denominator > kEpsilon) || !std::isfinite(denominator))
                    return std::nullopt;
                const Eigen::Vector2d undistorted_target{ray.x() / denominator, ray.y() / denominator};
                normalized = distort_unified(c, undistorted_target);
                // The polynomial can fold at the edge of a very wide calibrated
                // lens. Do not emit a pixel that the declared inverse cannot recover;
                // this is also the finite-domain guard for ambiguous/unphysical
                // distortion branches.
                //
                // |q0| is two-to-one on the sphere when xi > 1, so a radius test
                // can skip Newton but cannot pick a sheet. The inner path uses
                // the closed-form sign of 1 + xi z instead of unified_inverse;
                // see unified_inner_sheet_accepts.
                const auto& domain = lookup_unified_newton_domain(c);
                const double q0_sq = undistorted_target.squaredNorm();
                if (!domain.fallback && q0_sq <= domain.r_inner_sq) {
                    const auto sheet_ok = unified_inner_sheet_accepts(xi, ray.z(), branch);
                    if (sheet_ok.has_value()) {
                        if (!*sheet_ok)
                            return std::nullopt;
                    } else {
                        const auto recovered_ray = unified_inverse(c, undistorted_target, branch);
                        if (!recovered_ray || (*recovered_ray - ray).norm() > 1e-7)
                            return std::nullopt;
                    }
                } else if (!domain.fallback && domain.has_outer && q0_sq >= domain.r_outer_sq) {
                    return std::nullopt;
                } else {
                    const auto recovered = undistort_unified(c, normalized);
                    if (!recovered || (*recovered - undistorted_target).norm() > 1e-7)
                        return std::nullopt;
                    const auto recovered_ray = unified_inverse(c, *recovered, branch);
                    if (!recovered_ray || (*recovered_ray - ray).norm() > 1e-7)
                        return std::nullopt;
                }
            } else if (c.model == LensModel::ThetaPolynomial4) {
                const double theta = std::acos(std::clamp(ray.z(), -1.0, 1.0));
                if (!(theta <= c.theta_max + 1e-12))
                    return std::nullopt;
                const double sin_theta = std::sin(theta);
                if (std::abs(sin_theta) <= kEpsilon) {
                    // The forward pole has a unique principal point. At the back
                    // pole azimuth is undefined and the polynomial can map it to an
                    // entire ring, so fail closed there.
                    if (theta <= kEpsilon)
                        normalized = Eigen::Vector2d::Zero();
                    else
                        return std::nullopt;
                } else {
                    const double rho = theta_radius(c, theta);
                    normalized = {rho * ray.x() / sin_theta, rho * ray.y() / sin_theta};
                }
            } else {
                const double theta = std::acos(std::clamp(ray.z(), -1.0, 1.0));
                if (!(theta <= c.theta_max + 1e-12))
                    return std::nullopt;
                const double sin_theta = std::sin(theta);
                if (std::abs(sin_theta) <= kEpsilon) {
                    if (theta <= kEpsilon)
                        normalized = Eigen::Vector2d::Zero();
                    else
                        return std::nullopt;
                } else {
                    const double rho = theta_radius5(c, theta);
                    const Eigen::Vector2d radial{rho * ray.x() / sin_theta,
                                                 rho * ray.y() / sin_theta};
                    normalized = distort_theta5(c, radial);
                    if (!finite(normalized))
                        return std::nullopt;
                }
            }
            const Eigen::Vector3d homogeneous = c.camera_matrix * Eigen::Vector3d(normalized.x(), normalized.y(), 1.0);
            if (!homogeneous.allFinite() || std::abs(homogeneous.z()) <= kEpsilon)
                return std::nullopt;
            Eigen::Vector2d pixel = image.forward(homogeneous.head<2>() / homogeneous.z());
            if (!finite(pixel))
                return std::nullopt;
            if (require_output_bounds) {
                // One millionth of an output pixel covers inverse-solver roundoff.
                // Physical image support is a separate mask, never enlarged here.
                constexpr double boundary_tolerance = 1e-6;
                if (!output_inside(image, pixel, boundary_tolerance))
                    return std::nullopt;
                pixel.x() = std::clamp(pixel.x(), 0., double(image.output_width - 1));
                pixel.y() = std::clamp(pixel.y(), 0., double(image.output_height - 1));
            }
            return pixel;
        }

        UnifiedNewtonDomain unified_newton_domain(const LensCalibration& calibration) {
            const auto& entry = lookup_unified_newton_domain(calibration);
            UnifiedNewtonDomain domain;
            domain.r_inner_sq = entry.r_inner_sq;
            domain.r_outer_sq = entry.r_outer_sq;
            domain.fallback = entry.fallback;
            domain.has_outer = entry.has_outer;
            return domain;
        }
    } // namespace detail

    std::optional<Eigen::Vector2d> project(const LensCalibration& c, Eigen::Vector3d ray,
                                           const ImageAffine& image, bool require_output_bounds,
                                           InverseBranch branch) {
        if (!c.valid() || !image.valid())
            return std::nullopt;
        return detail::project_assuming_valid(c, ray, image, require_output_bounds, branch);
    }

    std::optional<Eigen::Matrix<double, 2, 3>> unified_projection_jacobian(
        const LensCalibration& c, Eigen::Vector3d point, const ImageAffine& image) {
        if (c.model != LensModel::Insta360Unified || !finite(point))
            return std::nullopt;
        const double distance = point.norm();
        const double xi = c.insta360_distortion[5];
        const double denominator = point.z() + xi * distance;
        if (!(distance > kEpsilon) || !(denominator > kEpsilon * distance))
            return std::nullopt;
        const Eigen::Vector2d q = point.head<2>() / denominator;
        Eigen::Vector3d denominator_gradient = xi * point / distance;
        denominator_gradient.z() += 1.;
        Eigen::Matrix<double, 2, 3> normalized_jacobian = -q * denominator_gradient.transpose() / denominator;
        normalized_jacobian(0, 0) += 1. / denominator;
        normalized_jacobian(1, 1) += 1. / denominator;
        const Eigen::Vector2d distorted = distort_unified(c, q);
        const Eigen::Vector3d h = c.camera_matrix * Eigen::Vector3d(distorted.x(), distorted.y(), 1.);
        if (!h.allFinite() || std::abs(h.z()) <= kEpsilon)
            return std::nullopt;
        Eigen::Matrix2d pixel_jacobian;
        for (int row = 0; row < 2; ++row)
            pixel_jacobian.row(row) = (c.camera_matrix.row(row).head<2>() * h.z() -
                                       h[row] * c.camera_matrix.row(2).head<2>()) /
                                      (h.z() * h.z());
        pixel_jacobian.row(0) *= image.scale_x;
        pixel_jacobian.row(1) *= image.scale_y;
        const Eigen::Matrix<double, 2, 3> result = pixel_jacobian * unified_distortion_jacobian(c, q) * normalized_jacobian;
        return result.allFinite() ? std::optional<Eigen::Matrix<double, 2, 3>>(result) : std::nullopt;
    }

    std::optional<Eigen::Vector3d> unproject(const LensCalibration& c, Eigen::Vector2d pixel,
                                             const ImageAffine& image, InverseBranch branch) {
        if (!c.valid() || !image.valid() || !finite(pixel))
            return std::nullopt;
        const Eigen::Vector2d native = image.inverse(pixel);
        const Eigen::Vector3d homogeneous = c.camera_matrix.inverse() * Eigen::Vector3d(native.x(), native.y(), 1.0);
        if (!homogeneous.allFinite() || std::abs(homogeneous.z()) <= kEpsilon)
            return std::nullopt;
        const Eigen::Vector2d distorted = homogeneous.head<2>() / homogeneous.z();
        if (c.model == LensModel::Insta360Unified) {
            const auto undistorted = undistort_unified(c, distorted);
            return undistorted ? unified_inverse(c, *undistorted, branch) : std::nullopt;
        }
        Eigen::Vector2d radial = distorted;
        if (c.model == LensModel::ThetaPolynomial5Tangential) {
            const auto undistorted = undistort_theta5(c, distorted);
            if (!undistorted)
                return std::nullopt;
            radial = *undistorted;
        }
        const double radius = radial.norm();
        const auto theta = c.model == LensModel::ThetaPolynomial5Tangential
                               ? theta_inverse5(c, radius)
                               : theta_inverse(c, radius);
        if (!theta)
            return std::nullopt;
        if (radius <= kEpsilon)
            return Eigen::Vector3d(0.0, 0.0, 1.0);
        const double sin_theta = std::sin(*theta);
        if (std::abs(sin_theta) <= kEpsilon)
            return std::nullopt;
        return Eigen::Vector3d(radial.x() * sin_theta / radius,
                               radial.y() * sin_theta / radius,
                               std::cos(*theta))
            .normalized();
    }

} // namespace lfs::slam::rig
