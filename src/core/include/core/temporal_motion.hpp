/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/temporal_splat_row.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <glm/gtc/quaternion.hpp>

#ifdef __CUDACC__
#define LFS_TEMPORAL_INLINE __host__ __device__ inline
#else
#define LFS_TEMPORAL_INLINE inline
#endif

namespace lfs::core {
    inline constexpr float temporal_hidden_logit = -80.0f;

    struct TemporalTwist {
        glm::dvec3 angular{0.0};
        glm::dvec3 linear{0.0};
    };

    struct TemporalMotion {
        glm::dvec3 anchor{0.0};
        TemporalTwist base;
        std::array<TemporalTwist, 3> residuals;
        double center_seconds = 0.0;
        double log_duration = 0.0;
        bool is_static = false;
        bool axial_quartic = false;
    };

    struct TemporalSplatPose {
        glm::dvec3 mean;
        glm::dquat rotation;
        double visibility;
    };

    struct TemporalMotionGradient {
        glm::dvec3 mean{0.0};
        glm::dquat rotation{0.0, 0.0, 0.0, 0.0};
        TemporalMotion motion;
    };

    template <typename Scalar>
    [[nodiscard]] inline TemporalMotion decode_temporal_motion_row(const std::array<Scalar, temporal_row::row_width>& values) {
        const auto vector = [&](const size_t offset) {
            return glm::dvec3(values[offset], values[offset + 1], values[offset + 2]);
        };
        TemporalMotion motion;
        motion.center_seconds = values[0];
        motion.log_duration = values[1];
        motion.is_static = values[temporal_row::motion_tag] == 1;
        motion.axial_quartic = values[temporal_row::motion_tag] == axial_quartic_motion_tag;
        motion.anchor = vector(temporal_row::anchor);
        motion.base = {vector(temporal_row::base_twist),
                       vector(temporal_row::base_twist + temporal_row::linear_offset)};
        for (size_t i = 0; i < motion.residuals.size(); ++i) {
            const size_t offset = temporal_row::first_residual + i * temporal_row::twist_width;
            motion.residuals[i] = {vector(offset), vector(offset + temporal_row::linear_offset)};
        }
        return motion;
    }

    namespace detail {
        struct TemporalMotionSample {
            TemporalSplatPose pose;
            glm::dquat canonical_rotation;
            glm::dquat unnormalized_delta;
            glm::dquat delta;
            glm::dvec3 angular;
            glm::dvec3 linear;
            glm::dvec3 anchor;
            glm::dvec3 axial_linear;
            glm::dvec3 phi;
            glm::dvec3 rho;
            glm::dvec3 cross;
            glm::dvec3 double_cross;
            std::array<double, 3> weights;
            double elapsed;
            double duration;
            double theta_squared;
            double q_scale;
            double b;
            double c;
        };
    } // namespace detail

    // TRiGS, Yeom et al., arXiv:2604.00538. Times and durations are in seconds.
    // The rasterizer applies visibility to the activated opacity.
    [[nodiscard]] LFS_TEMPORAL_INLINE detail::TemporalMotionSample sample_temporal_motion(
        const glm::dvec3& mean, const glm::dquat& rotation,
        const TemporalMotion& motion, const double seconds) {
        const auto canonical_rotation = glm::length(rotation) < 1e-8
                                            ? glm::dquat(1.0, 0.0, 0.0, 0.0)
                                            : glm::normalize(rotation);
        if (motion.is_static) {
            detail::TemporalMotionSample sample{};
            sample.pose = {mean, canonical_rotation, 1.0};
            sample.canonical_rotation = canonical_rotation;
            return sample;
        }

        const double elapsed = seconds - motion.center_seconds;
        const double duration = std::exp(motion.log_duration);
        const double tau = std::clamp(0.5 + 0.25 * elapsed / std::max(duration, 1e-300), 0.0, 1.0);
        const double u = 1.0 - tau;
        const std::array weights{u * u, 2.0 * u * tau, tau * tau};
        auto [angular, linear] = motion.base;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            angular += weights[i] * motion.residuals[i].angular;
            linear += weights[i] * motion.residuals[i].linear;
        }

        auto anchor = motion.anchor;
        auto axial_linear = linear;
        const double angular_squared = glm::dot(angular, angular);
        if (angular_squared >= 1e-8) {
            anchor -= (glm::dot(anchor, angular) / angular_squared) * angular;
            axial_linear = (glm::dot(linear, angular) / angular_squared) * angular;
        }
        if (motion.axial_quartic) {
            const auto& g = motion.base.linear;
            const auto& tail = motion.residuals[0].linear;
            const double b0 = weights[0], b1 = weights[1], b2 = weights[2];
            const double dot = b0 * b0 * g.x + 2.0 * b0 * b1 * g.y +
                               (b1 * b1 + 2.0 * b0 * b2) * g.z +
                               2.0 * b1 * b2 * tail.x + b2 * b2 * tail.y;
            axial_linear = (dot / std::max(angular_squared, 1e-24)) * angular;
        }

        // Evaluate the rigid transform about the local anchor using the SE(3) exponential.
        const auto phi = glm::clamp(elapsed * angular, -1e4, 1e4);
        const auto rho = glm::clamp(elapsed * axial_linear, -1e4, 1e4);
        const double theta_squared = glm::dot(phi, phi);
        const double theta = std::sqrt(theta_squared);
        const bool small_angle = theta_squared < 1e-8;
        const double half = 0.5 * theta;
        const double q_scale = small_angle ? 0.5 - theta_squared / 48.0 : std::sin(half) / theta;
        const double b = small_angle ? 0.5 - theta_squared / 24.0 : (1.0 - std::cos(theta)) / theta_squared;
        const double c = small_angle ? 1.0 / 6.0 - theta_squared / 120.0
                                     : (theta - std::sin(theta)) / (theta_squared * theta);
        const auto unnormalized_delta = glm::dquat(small_angle ? 1.0 - theta_squared / 8.0 : std::cos(half), q_scale * phi);
        const auto delta = glm::normalize(unnormalized_delta);
        const auto cross = glm::cross(phi, rho);
        const auto double_cross = glm::cross(phi, cross);
        const auto translation = rho + b * cross + c * double_cross;
        const double standardized_time = elapsed / std::max(1e-6, duration);
        return {{anchor + delta * (mean - anchor) + translation, delta * canonical_rotation,
                 std::exp(-0.5 * standardized_time * standardized_time)},
                canonical_rotation,
                unnormalized_delta,
                delta,
                angular,
                linear,
                anchor,
                axial_linear,
                phi,
                rho,
                cross,
                double_cross,
                weights,
                elapsed,
                duration,
                theta_squared,
                q_scale,
                b,
                c};
    }

    [[nodiscard]] LFS_TEMPORAL_INLINE TemporalSplatPose evaluate_temporal_motion(
        const glm::dvec3& mean, const glm::dquat& rotation,
        const TemporalMotion& motion, const double seconds) {
        return sample_temporal_motion(mean, rotation, motion, seconds).pose;
    }

    // Apply the transpose of the local deformation Jacobian to rasterizer
    // gradients. The default TRiGS profile detaches the Bézier window.
    [[nodiscard]] LFS_TEMPORAL_INLINE TemporalMotionGradient backward_temporal_motion(
        const glm::dvec3& mean, const glm::dquat& rotation, const TemporalMotion& motion,
        const detail::TemporalMotionSample& sample, const TemporalSplatPose& grad,
        const bool grad_is_log_visibility = false) {
        const auto normalize_backward = [](const glm::dquat& raw, const glm::dquat& unit, const glm::dquat& upstream) {
            return (upstream - glm::dot(unit, upstream) * unit) / glm::length(raw);
        };
        TemporalMotionGradient result;
        const auto canonical_grad = motion.is_static ? grad.rotation : glm::conjugate(sample.delta) * grad.rotation;
        if (glm::length(rotation) >= 1e-8)
            result.rotation = normalize_backward(rotation, sample.canonical_rotation, canonical_grad);
        if (motion.is_static) {
            result.mean = grad.mean;
            return result;
        }

        // Differentiate the quaternion action using its two cross products.
        const auto centered = mean - sample.anchor;
        const auto q = sample.delta;
        const glm::dvec3 v(q.x, q.y, q.z);
        const auto rotated_cross = glm::cross(v, centered);
        const auto rotated_cross_grad = 2.0 * (q.w * grad.mean + glm::cross(grad.mean, v));
        result.mean = grad.mean + glm::cross(rotated_cross_grad, v);
        const auto anchor_grad = grad.mean - result.mean;
        const auto q_grad = grad.rotation * glm::conjugate(sample.canonical_rotation) +
                            glm::dquat(2.0 * glm::dot(grad.mean, rotated_cross),
                                       2.0 * glm::cross(rotated_cross, grad.mean) +
                                           glm::cross(centered, rotated_cross_grad));
        const auto delta_grad = normalize_backward(sample.unnormalized_delta, q, q_grad);

        // Differentiate the SE(3) exponential, including its low-angle branch.
        const auto cross_grad = sample.b * grad.mean + sample.c * glm::cross(grad.mean, sample.phi);
        const auto rho_grad = grad.mean + glm::cross(cross_grad, sample.phi);
        const glm::dvec3 delta_vector_grad(delta_grad.x, delta_grad.y, delta_grad.z);
        auto phi_grad = sample.q_scale * delta_vector_grad +
                        sample.c * glm::cross(sample.cross, grad.mean) + glm::cross(sample.rho, cross_grad);
        const double theta_sq = sample.theta_squared;
        double dq_w = -1.0 / 8.0;
        double dq_scale = -1.0 / 48.0;
        double db = -1.0 / 24.0;
        double dc = -1.0 / 120.0;
        if (theta_sq >= 1e-8) {
            const double theta = std::sqrt(theta_sq);
            dq_w = -0.25 * sample.q_scale;
            dq_scale = (0.5 * std::cos(0.5 * theta) - sample.q_scale) / (2.0 * theta_sq);
            db = (std::sin(theta) / theta - 2.0 * sample.b) / (2.0 * theta_sq);
            dc = (sample.b - 3.0 * sample.c) / (2.0 * theta_sq);
        }
        phi_grad += 2.0 * sample.phi * (dq_w * delta_grad.w + dq_scale * glm::dot(delta_vector_grad, sample.phi) + db * glm::dot(grad.mean, sample.cross) + dc * glm::dot(grad.mean, sample.double_cross));

        const auto unclamp_gradient = [](const glm::dvec3& value, glm::dvec3 gradient) {
            for (int axis = 0; axis < 3; ++axis) {
                if (value[axis] < -1e4 || value[axis] > 1e4)
                    gradient[axis] = 0.0;
            }
            return gradient;
        };
        phi_grad = unclamp_gradient(sample.elapsed * sample.angular, phi_grad);
        const auto axial_grad = unclamp_gradient(sample.elapsed * sample.axial_linear, rho_grad);
        double elapsed_grad = glm::dot(phi_grad, sample.angular) + glm::dot(axial_grad, sample.axial_linear);
        auto angular_grad = sample.elapsed * phi_grad;
        auto linear_grad = sample.elapsed * axial_grad;
        result.motion.anchor = anchor_grad;

        // Adjoint of x projected onto the rotation axis, holding no axis fixed.
        const double angular_squared = glm::dot(sample.angular, sample.angular);
        if (angular_squared >= 1e-8) {
            const auto project_backward = [&](const glm::dvec3& x, const glm::dvec3& g) {
                const double x_along = glm::dot(x, sample.angular) / angular_squared;
                const double g_along = glm::dot(g, sample.angular) / angular_squared;
                angular_grad += x_along * g + g_along * (x - 2.0 * x_along * sample.angular);
                return g_along * sample.angular;
            };
            result.motion.anchor += project_backward(motion.anchor, -anchor_grad);
            linear_grad = project_backward(sample.linear, linear_grad);
        }
        result.motion.base = {angular_grad, linear_grad};
        for (std::size_t i = 0; i < sample.weights.size(); ++i) {
            result.motion.residuals[i] = {sample.weights[i] * angular_grad, sample.weights[i] * linear_grad};
        }

        const double duration = std::max(1e-6, sample.duration);
        const double standardized_time = sample.elapsed / duration;
        const double visibility_grad =
            grad_is_log_visibility ? grad.visibility : grad.visibility * sample.pose.visibility;
        if (visibility_grad != 0.0) {
            elapsed_grad -= visibility_grad * standardized_time / duration;
            if (sample.duration >= 1e-6)
                result.motion.log_duration = visibility_grad * standardized_time * standardized_time;
        }
        result.motion.center_seconds = -elapsed_grad;
        return result;
    }
} // namespace lfs::core

#undef LFS_TEMPORAL_INLINE
