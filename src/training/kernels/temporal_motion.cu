/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/kernels/temporal_motion.hpp"

#include "core/cuda_error.hpp"
#include "training/kernels/adam_scalar.cuh"
#include <cuda_runtime.h>
#include <stdexcept>

namespace lfs::training {
    namespace {
        constexpr unsigned BLOCK_SIZE = 128;

        struct AdamCoefficients {
            double beta1, beta2, bias1, bias2, epsilon;
        };

        __global__ void temporal_adam_kernel(TemporalMotion* motion, TemporalMotion* gradient,
                                             TemporalMotion* first_moment, TemporalMotion* second_moment,
                                             std::size_t count, TemporalAdamRates rates,
                                             AdamCoefficients coefficients) {
            const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= count)
                return;
            auto& value = motion[row];
            auto& first = first_moment[row];
            auto& second = second_moment[row];
            auto& grad = gradient[row];
            const auto update = [](double& v, double& m, double& s, double& g, double lr, AdamCoefficients coeff) {
                kernels::adam_update_scalar(v, m, s, g, lr, coeff.beta1, coeff.beta2, coeff.bias1, coeff.bias2, coeff.epsilon);
                g = 0.0;
            };
            for (int axis = 0; axis < 3; ++axis) {
                update(value.anchor[axis], first.anchor[axis], second.anchor[axis], grad.anchor[axis], rates.anchor, coefficients);
                update(value.base.angular[axis], first.base.angular[axis], second.base.angular[axis],
                       grad.base.angular[axis], rates.base_angular, coefficients);
                update(value.base.linear[axis], first.base.linear[axis], second.base.linear[axis],
                       grad.base.linear[axis], rates.base_linear, coefficients);
                for (int term = 0; term < 3; ++term) {
                    update(value.residuals[term].angular[axis], first.residuals[term].angular[axis],
                           second.residuals[term].angular[axis], grad.residuals[term].angular[axis], rates.residual_angular, coefficients);
                    update(value.residuals[term].linear[axis], first.residuals[term].linear[axis],
                           second.residuals[term].linear[axis], grad.residuals[term].linear[axis], rates.residual_linear, coefficients);
                }
            }
            update(value.center_seconds, first.center_seconds, second.center_seconds, grad.center_seconds, rates.center, coefficients);
            update(value.log_duration, first.log_duration, second.log_duration, grad.log_duration, rates.duration, coefficients);
        }

        __device__ glm::dvec3 read_vec3(const float* value) {
            return {value[0], value[1], value[2]};
        }

        __device__ glm::dquat read_quat(const float* value) {
            return {value[0], value[1], value[2], value[3]};
        }

        __device__ double log_opacity(const double raw) {
            return raw >= 0.0 ? -log1p(exp(-raw)) : raw - log1p(exp(raw));
        }

        __device__ bool zero_quaternion(const glm::dquat q) {
            return q.w == 0.0 && q.x == 0.0 && q.y == 0.0 && q.z == 0.0;
        }

        template <bool ApplyClipOpacity>
        __global__ void deform_kernel(TemporalRasterRows<const float> canonical, const TemporalMotion* motion,
                                      std::size_t count, double seconds, TemporalRasterRows<float> deformed,
                                      double clip_opacity, double cutoff) {
            const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= count)
                return;
            const auto mean = read_vec3(canonical.means + row * 3);
            const auto original = read_quat(canonical.rotations + row * 4);
            const bool deleted = zero_quaternion(original);
            const auto pose = deleted ? TemporalSplatPose{mean, glm::dquat(1.0, 0.0, 0.0, 0.0), 0.0}
                                      : evaluate_temporal_motion(mean, original, motion[row], seconds);
            for (int axis = 0; axis < 3; ++axis)
                deformed.means[row * 3 + axis] = static_cast<float>(pose.mean[axis]);
            const auto q = pose.rotation;
            deformed.rotations[row * 4] = static_cast<float>(q.w);
            deformed.rotations[row * 4 + 1] = static_cast<float>(q.x);
            deformed.rotations[row * 4 + 2] = static_cast<float>(q.y);
            deformed.rotations[row * 4 + 3] = static_cast<float>(q.z);

            const double raw = canonical.logits[row];
            double visibility = pose.visibility;
            if constexpr (ApplyClipOpacity)
                visibility = clip_opacity * fmax(visibility - cutoff, 0.0) / (1.0 - cutoff);
            if (visibility == 0.0) {
                deformed.logits[row] = lfs::core::temporal_hidden_logit;
            } else if (visibility == 1.0) {
                deformed.logits[row] = static_cast<float>(raw);
            } else {
                const double log_alpha = log_opacity(raw) + log(visibility);
                deformed.logits[row] = static_cast<float>(log_alpha - log(-expm1(log_alpha)));
            }
        }

        __global__ void backward_kernel(TemporalRasterRows<const float> canonical, const TemporalMotion* motion,
                                        std::size_t count, double seconds, TemporalRasterRows<const float> deformed_grad,
                                        TemporalRasterRows<float> canonical_grad, TemporalMotion* motion_grad) {
            const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= count)
                return;
            const double grad_logit = deformed_grad.logits[row];
            const auto grad_mean = read_vec3(deformed_grad.means + row * 3);
            const auto grad_rotation = read_quat(deformed_grad.rotations + row * 4);
            if (grad_logit == 0.0 && grad_mean == glm::dvec3(0.0) && zero_quaternion(grad_rotation))
                return;
            const auto mean = read_vec3(canonical.means + row * 3);
            const auto q = read_quat(canonical.rotations + row * 4);
            if (zero_quaternion(q))
                return;
            const auto sample = sample_temporal_motion(mean, q, motion[row], seconds);
            const double visibility = sample.pose.visibility;
            double grad_log_visibility = 0.0;
            if (visibility > 0.0 && grad_logit != 0.0) {
                const double log_base_alpha = log_opacity(canonical.logits[row]);
                const double one_minus_base_alpha = -expm1(log_base_alpha);
                const double one_minus_alpha = -expm1(log_base_alpha + log(visibility));
                if (visibility == 1.0) {
                    canonical_grad.logits[row] += static_cast<float>(grad_logit);
                } else if (one_minus_alpha > 0.0) {
                    canonical_grad.logits[row] += static_cast<float>(grad_logit * (one_minus_base_alpha / one_minus_alpha));
                    if (!motion[row].is_static)
                        grad_log_visibility = grad_logit / one_minus_alpha;
                }
            }
            const auto gradient = backward_temporal_motion(
                mean, q, motion[row], sample,
                {grad_mean, grad_rotation, grad_log_visibility}, /*grad_is_log_visibility=*/true);
            for (int axis = 0; axis < 3; ++axis)
                canonical_grad.means[row * 3 + axis] += static_cast<float>(gradient.mean[axis]);
            canonical_grad.rotations[row * 4] += static_cast<float>(gradient.rotation.w);
            canonical_grad.rotations[row * 4 + 1] += static_cast<float>(gradient.rotation.x);
            canonical_grad.rotations[row * 4 + 2] += static_cast<float>(gradient.rotation.y);
            canonical_grad.rotations[row * 4 + 3] += static_cast<float>(gradient.rotation.z);

            auto& output = motion_grad[row];
            output.anchor += gradient.motion.anchor;
            output.base.angular += gradient.motion.base.angular;
            output.base.linear += gradient.motion.base.linear;
            for (int term = 0; term < 3; ++term) {
                output.residuals[term].angular += gradient.motion.residuals[term].angular;
                output.residuals[term].linear += gradient.motion.residuals[term].linear;
            }
            output.center_seconds += gradient.motion.center_seconds;
            output.log_duration += gradient.motion.log_duration;
        }
    } // namespace

    void deform_temporal_rows(TemporalRasterRows<const float> canonical, const TemporalMotion* motion,
                              const std::size_t count, const double seconds, TemporalRasterRows<float> deformed,
                              const cudaStream_t stream, const double clip_opacity, const double opacity_cutoff) {
        if (count == 0)
            return;
        const auto blocks = static_cast<unsigned>((count - 1) / BLOCK_SIZE + 1);
        if (clip_opacity == 1.0 && opacity_cutoff == 0.0)
            deform_kernel<false><<<blocks, BLOCK_SIZE, 0, stream>>>(canonical, motion, count, seconds, deformed, 1.0, 0.0);
        else
            deform_kernel<true><<<blocks, BLOCK_SIZE, 0, stream>>>(canonical, motion, count, seconds, deformed, clip_opacity, opacity_cutoff);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.temporal_motion.forward");
    }

    void backward_temporal_rows(TemporalRasterRows<const float> canonical, const TemporalMotion* motion,
                                const std::size_t count, const double seconds, TemporalRasterRows<const float> deformed_grad,
                                TemporalRasterRows<float> canonical_grad, TemporalMotion* motion_grad,
                                const cudaStream_t stream) {
        if (count == 0)
            return;
        const auto blocks = static_cast<unsigned>((count - 1) / BLOCK_SIZE + 1);
        backward_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(canonical, motion, count, seconds, deformed_grad,
                                                           canonical_grad, motion_grad);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.temporal_motion.backward");
    }
    void step_temporal_motion(TemporalMotion* motion, TemporalMotion* gradient,
                              TemporalMotion* first_moment, TemporalMotion* second_moment,
                              const std::size_t count, const TemporalAdamStep& step, cudaStream_t stream) {
        if (count == 0)
            return;
        if (step.step == 0 || !std::isfinite(step.scene_extent) || step.scene_extent <= 0.0)
            throw std::invalid_argument("Invalid temporal Adam step");
        // The trainer averages the views before a single Adam update.
        const TemporalAdamRates rates{
            step.rates.anchor * step.scene_extent,
            step.rates.base_angular,
            step.rates.base_linear * step.scene_extent,
            step.rates.residual_angular,
            step.rates.residual_linear * step.scene_extent,
            step.rates.center,
            step.rates.duration};
        constexpr double beta1 = 0.9;
        constexpr double beta2 = 0.999;
        const auto iteration = static_cast<double>(step.step);
        const AdamCoefficients coefficients{
            beta1, beta2, 1.0 - std::pow(beta1, iteration), 1.0 - std::pow(beta2, iteration), 1e-15};
        const auto blocks = static_cast<unsigned>((count - 1) / BLOCK_SIZE + 1);
        temporal_adam_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            motion, gradient, first_moment, second_moment, count, rates,
            coefficients);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.temporal_motion.adam");
    }
} // namespace lfs::training
