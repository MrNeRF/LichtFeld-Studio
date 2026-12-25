/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "camera_pose.hpp"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "kernel_stream.hpp"
#include "lfs/training/camera_pose_math.hpp"
#include "lfs/training/ops/pose.hpp"
#include "training/kernels/adam_scalar.cuh"

namespace lfs::training::kernels {
    namespace {
        __global__ void camera_pose_adam_step_kernel(
            const float* w2c0,
            float* offsets,
            float* adam_m,
            float* adam_v,
            float* steps,
            const float* draw_to_owner,
            const float* lens_to_owner,
            const float* draw_offset,
            const uint8_t* draw_lens_slot,
            float* shared_rho,
            float* shared_m,
            float* shared_v,
            float* shared_step,
            float* shared_trans,
            float* shared_trans_m,
            float* shared_trans_v,
            float* shared_trans_step,
            float* sec_trans,
            float* sec_trans_m,
            float* sec_trans_v,
            float* sec_trans_step,
            const float* grad_w2c,
            const float* grad_cam_position,
            float* w2c,
            float* cam_position,
            const CameraPoseAdamStep step) {
            const int row = step.row;
            const float* start = w2c0 + row * 16;
            float* off = offsets + row * 6;
            const bool rigid_coupled =
                (lens_to_owner != nullptr && draw_offset != nullptr && draw_lens_slot != nullptr);

            if (!rigid_coupled) {
                float grad[6];
                float owner_gradient[16];
                camera_pose::rotate_rows<false>(draw_to_owner + 9 * step.draw, grad_w2c, owner_gradient);
                camera_pose::offset_grad(start, off, owner_gradient, grad_cam_position, grad);

                bool finite = true;
                for (int k = 0; k < 6; ++k)
                    finite = finite && isfinite(grad[k]);
                if (finite) {
                    const float t = steps[row] + 1.0f;
                    const float bias1 = 1.0f - powf(step.beta1, t);
                    const float bias2 = 1.0f - powf(step.beta2, t);
                    for (int k = 0; k < 6; ++k) {
                        const int i = row * 6 + k;
                        const float lr = k < 3 ? step.lr_rotation : step.lr_translation;
                        adam_update_scalar(off[k], adam_m[i], adam_v[i], grad[k],
                                           lr, step.beta1, step.beta2, bias1, bias2, step.eps);
                    }
                    steps[row] = t;
                }
                float owner_pose[16];
                float owner_center[3];
                camera_pose::compose(start, off, owner_pose, owner_center);
                for (int i = 0; i < step.draw_count; ++i) {
                    camera_pose::rotate_rows<true>(draw_to_owner + 9 * (step.first_draw + i), owner_pose, w2c + 16 * i);
                    cam_position[3 * i + 0] = owner_center[0];
                    cam_position[3 * i + 1] = owner_center[1];
                    cam_position[3 * i + 2] = owner_center[2];
                }
                return;
            }

            // Only slot 1 learns calibration and per-frame translation. Fixed secondaries (slot 2)
            // use the measured transform, including its lever arm in the pose pullback.
            const uint8_t slot = draw_lens_slot[step.draw];
            const bool elastic = (slot == 1u);
            const bool use_rho = (elastic && shared_rho != nullptr);
            const float* F_draw = draw_to_owner + 9 * step.draw;
            const float* R_lens = lens_to_owner + 9 * step.draw;
            const float* o_draw = draw_offset + 3 * step.draw;
            float* sec_row = (sec_trans != nullptr) ? (sec_trans + row * 3) : nullptr;

            float o_eff[3] = {o_draw[0], o_draw[1], o_draw[2]};
            if (elastic) {
                if (shared_trans != nullptr) {
                    o_eff[0] += shared_trans[0];
                    o_eff[1] += shared_trans[1];
                    o_eff[2] += shared_trans[2];
                }
                if (sec_row != nullptr) {
                    o_eff[0] += sec_row[0];
                    o_eff[1] += sec_row[1];
                    o_eff[2] += sec_row[2];
                }
            }

            float cur_owner[16], cur_center[3];
            camera_pose::compose(start, off, cur_owner, cur_center);

            float g_lens[16];
            camera_pose::rotate_rows<false>(F_draw, grad_w2c, g_lens);

            // Compute shared inter-lens rotation gradient dL/d(rho) before mutating off or rho.
            float grad_rho[3] = {0.0f, 0.0f, 0.0f};
            bool update_rho = false;
            float rho_cur[3] = {0.0f, 0.0f, 0.0f};
            float S_rho[9];
            if (use_rho) {
                rho_cur[0] = shared_rho[0];
                rho_cur[1] = shared_rho[1];
                rho_cur[2] = shared_rho[2];
                camera_pose::exp_so3(rho_cur, S_rho); // S = exp([rho]x)
                if (step.lr_shared_rot > 0.0f && shared_m != nullptr && shared_v != nullptr &&
                    shared_step != nullptr) {
                    float shifted[16];
                    for (int k = 0; k < 16; ++k)
                        shifted[k] = cur_owner[k];
                    shifted[3] -= o_eff[0];
                    shifted[7] -= o_eff[1];
                    shifted[11] -= o_eff[2];
                    float lens0[16], lens_pose[16];
                    camera_pose::rotate_rows<true>(R_lens, shifted, lens0);
                    camera_pose::rotate_rows<true>(S_rho, lens0, lens_pose);
                    const float zero_gc[3] = {0.0f, 0.0f, 0.0f};
                    float pert[6];
                    camera_pose::perturbation_grad(lens_pose, g_lens, zero_gc, pert);
                    const float rho_off6[6] = {rho_cur[0], rho_cur[1], rho_cur[2], 0.0f, 0.0f, 0.0f};
                    float chained[6];
                    camera_pose::chain(rho_off6, pert, chained);
                    if (isfinite(chained[0]) && isfinite(chained[1]) && isfinite(chained[2])) {
                        grad_rho[0] = chained[0];
                        grad_rho[1] = chained[1];
                        grad_rho[2] = chained[2];
                        update_rho = true;
                    }
                }
            }

            float g_lens0[16];
            if (use_rho) {
                camera_pose::rotate_rows<false>(S_rho, g_lens, g_lens0);
            } else {
                for (int k = 0; k < 16; ++k)
                    g_lens0[k] = g_lens[k];
            }
            float owner_gradient[16];
            camera_pose::rotate_rows<false>(R_lens, g_lens0, owner_gradient);

            // Exact gradient w.r.t. o_eff in owner frame BEFORE adding lever-arm torque:
            // shifted[r,3] = b_owner[r] - o_eff[r], c_k = c_owner + W_owner^T o_eff
            // => dL/d(o_eff)[r] = -owner_gradient[r,3] + (W_owner * g_c)[r].
            float grad_oe[3] = {0.0f, 0.0f, 0.0f};
            bool grad_oe_finite = false;
            if (elastic) {
                for (int r = 0; r < 3; ++r) {
                    grad_oe[r] = -owner_gradient[r * 4 + 3] +
                                 cur_owner[r * 4 + 0] * grad_cam_position[0] +
                                 cur_owner[r * 4 + 1] * grad_cam_position[1] +
                                 cur_owner[r * 4 + 2] * grad_cam_position[2];
                }
                grad_oe_finite = isfinite(grad_oe[0]) && isfinite(grad_oe[1]) && isfinite(grad_oe[2]);
            }

            // Exact lever-arm torque term from dc_k/dW = (dW^T o_eff): g_W_owner += o_eff * g_ck^T.
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    owner_gradient[r * 4 + c] += o_eff[r] * grad_cam_position[c];
                }
            }

            float grad[6];
            camera_pose::offset_grad(start, off, owner_gradient, grad_cam_position, grad);
            bool finite = true;
            for (int k = 0; k < 6; ++k)
                finite = finite && isfinite(grad[k]);
            if (finite) {
                const float t = steps[row] + 1.0f;
                const float bias1 = 1.0f - powf(step.beta1, t);
                const float bias2 = 1.0f - powf(step.beta2, t);
                for (int k = 0; k < 6; ++k) {
                    const int i = row * 6 + k;
                    const float lr = k < 3 ? step.lr_rotation : step.lr_translation;
                    adam_update_scalar(off[k], adam_m[i], adam_v[i], grad[k],
                                       lr, step.beta1, step.beta2, bias1, bias2, step.eps);
                }
                steps[row] = t;
            }

            if (update_rho) {
                const float ts = shared_step[0] + 1.0f;
                const float b1 = 1.0f - powf(step.beta1, ts);
                const float b2 = 1.0f - powf(step.beta2, ts);
                for (int k = 0; k < 3; ++k) {
                    adam_update_scalar(shared_rho[k], shared_m[k], shared_v[k], grad_rho[k],
                                       step.lr_shared_rot, step.beta1, step.beta2, b1, b2, step.eps);
                }
                const float r2 = shared_rho[0] * shared_rho[0] + shared_rho[1] * shared_rho[1] +
                                 shared_rho[2] * shared_rho[2];
                const float r_lim = step.max_shared_rot;
                if (r_lim > 0.0f && r2 > r_lim * r_lim) {
                    const float sc = r_lim * rsqrtf(r2);
                    shared_rho[0] *= sc;
                    shared_rho[1] *= sc;
                    shared_rho[2] *= sc;
                }
                shared_step[0] = ts;
            }

            if (elastic && grad_oe_finite && step.lr_shared_trans > 0.0f && shared_trans != nullptr &&
                shared_trans_m != nullptr && shared_trans_v != nullptr && shared_trans_step != nullptr) {
                const float tst = shared_trans_step[0] + 1.0f;
                const float b1 = 1.0f - powf(step.beta1, tst);
                const float b2 = 1.0f - powf(step.beta2, tst);
                for (int k = 0; k < 3; ++k) {
                    adam_update_scalar(shared_trans[k], shared_trans_m[k], shared_trans_v[k], grad_oe[k],
                                       step.lr_shared_trans, step.beta1, step.beta2, b1, b2, step.eps);
                }
                const float t2 = shared_trans[0] * shared_trans[0] + shared_trans[1] * shared_trans[1] +
                                 shared_trans[2] * shared_trans[2];
                const float t_lim = step.max_shared_trans;
                if (t_lim > 0.0f && t2 > t_lim * t_lim) {
                    const float sc = t_lim * rsqrtf(t2);
                    shared_trans[0] *= sc;
                    shared_trans[1] *= sc;
                    shared_trans[2] *= sc;
                }
                shared_trans_step[0] = tst;
            }

            if (elastic && grad_oe_finite && step.lr_sec_trans > 0.0f && sec_row != nullptr &&
                sec_trans_m != nullptr && sec_trans_v != nullptr && sec_trans_step != nullptr) {
                const float ts2 = sec_trans_step[row] + 1.0f;
                const float b1 = 1.0f - powf(step.beta1, ts2);
                const float b2 = 1.0f - powf(step.beta2, ts2);
                const float decay = fmaxf(0.0f, 1.0f - step.sec_trans_spring);
                for (int k = 0; k < 3; ++k) {
                    const int i = row * 3 + k;
                    sec_row[k] *= decay;
                    adam_update_scalar(sec_row[k], sec_trans_m[i], sec_trans_v[i], grad_oe[k],
                                       step.lr_sec_trans, step.beta1, step.beta2, b1, b2, step.eps);
                }
                const float s2 = sec_row[0] * sec_row[0] + sec_row[1] * sec_row[1] + sec_row[2] * sec_row[2];
                const float s_lim = step.max_sec_trans;
                if (s_lim > 0.0f && s2 > s_lim * s_lim) {
                    const float sc = s_lim * rsqrtf(s2);
                    sec_row[0] *= sc;
                    sec_row[1] *= sc;
                    sec_row[2] *= sc;
                }
                sec_trans_step[row] = ts2;
            }

            float owner_pose[16], owner_center[3];
            camera_pose::compose(start, off, owner_pose, owner_center);
            for (int i = 0; i < step.draw_count; ++i) {
                const int d = step.first_draw + i;
                const bool elastic_draw = (draw_lens_slot[d] == 1u);
                float d_off[3] = {draw_offset[3 * d + 0], draw_offset[3 * d + 1], draw_offset[3 * d + 2]};
                if (elastic_draw) {
                    if (shared_trans != nullptr) {
                        d_off[0] += shared_trans[0];
                        d_off[1] += shared_trans[1];
                        d_off[2] += shared_trans[2];
                    }
                    if (sec_row != nullptr) {
                        d_off[0] += sec_row[0];
                        d_off[1] += sec_row[1];
                        d_off[2] += sec_row[2];
                    }
                }
                camera_pose::compose_rigid_draw(
                    owner_pose, owner_center,
                    draw_to_owner + 9 * d,
                    lens_to_owner + 9 * d,
                    d_off,
                    shared_rho,
                    elastic_draw,
                    w2c + 16 * i,
                    cam_position + 3 * i);
            }
        }
    } // namespace

    void launch_camera_pose_adam_step(
        const float* w2c0,
        float* offsets,
        float* adam_m,
        float* adam_v,
        float* steps,
        const float* draw_to_owner,
        const float* grad_w2c,
        const float* grad_cam_position,
        float* w2c,
        float* cam_position,
        const CameraPoseAdamStep& step,
        cudaStream_t stream,
        const float* lens_to_owner,
        const float* draw_offset,
        const uint8_t* draw_lens_slot,
        float* shared_rho,
        float* shared_m,
        float* shared_v,
        float* shared_step,
        float* shared_trans,
        float* shared_trans_m,
        float* shared_trans_v,
        float* shared_trans_step,
        float* sec_trans,
        float* sec_trans_m,
        float* sec_trans_v,
        float* sec_trans_step) {
        stream = resolve_stream(stream);
        camera_pose_adam_step_kernel<<<1, 1, 0, stream>>>(
            w2c0, offsets, adam_m, adam_v, steps, draw_to_owner,
            lens_to_owner, draw_offset, draw_lens_slot,
            shared_rho, shared_m, shared_v, shared_step,
            shared_trans, shared_trans_m, shared_trans_v, shared_trans_step,
            sec_trans, sec_trans_m, sec_trans_v, sec_trans_step,
            grad_w2c, grad_cam_position, w2c, cam_position, step);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.camera_pose.adam_step");
    }

} // namespace lfs::training::kernels

namespace lfs::training {
    namespace {
        void pose_step(gpu_ops::PoseTensors& t, gpu_ops::PoseRigTensors* const rig, gpu_ops::In g, gpu_ops::In c,
                       const kernels::CameraPoseAdamStep& step) {
            const size_t draws = static_cast<size_t>(std::max(step.draw_count, 1));
            LFS_ASSERT_MSG(t.poses.numel() >= 16 * draws && t.centre.numel() >= 3 * draws,
                           "pose step needs a pose and a centre for each draw");
            const auto stream = core::getCurrentCUDAStream();
            for (const auto* input : std::initializer_list<const core::Tensor*>{&t.start, &t.rotations, &t.offsets, &t.moment1, &t.moment2, &t.steps, &t.poses, &t.centre, &g, &c})
                input->sync_to_stream(stream);
            if (rig == nullptr) {
                kernels::launch_camera_pose_adam_step(t.start.ptr<float>(), t.offsets.ptr<float>(), t.moment1.ptr<float>(),
                                                      t.moment2.ptr<float>(), t.steps.ptr<float>(), t.rotations.ptr<float>(), g.ptr<float>(), c.ptr<float>(),
                                                      t.poses.ptr<float>(), t.centre.ptr<float>(), step, stream);
            } else {
                const std::initializer_list<core::Tensor*> state{
                    &rig->rotation, &rig->rotation_moment1, &rig->rotation_moment2, &rig->rotation_step,
                    &rig->translation, &rig->translation_moment1, &rig->translation_moment2, &rig->translation_step,
                    &rig->row_translation, &rig->row_translation_moment1, &rig->row_translation_moment2, &rig->row_translation_step};
                for (const auto* input : {&rig->lens_to_owner, &rig->draw_offset, &rig->draw_lens_slot})
                    input->sync_to_stream(stream);
                for (const auto* input : state)
                    input->sync_to_stream(stream);
                kernels::launch_camera_pose_adam_step(
                    t.start.ptr<float>(), t.offsets.ptr<float>(), t.moment1.ptr<float>(), t.moment2.ptr<float>(),
                    t.steps.ptr<float>(), t.rotations.ptr<float>(), g.ptr<float>(), c.ptr<float>(), t.poses.ptr<float>(),
                    t.centre.ptr<float>(), step, stream, rig->lens_to_owner.ptr<float>(), rig->draw_offset.ptr<float>(),
                    rig->draw_lens_slot.ptr<uint8_t>(), rig->rotation.ptr<float>(), rig->rotation_moment1.ptr<float>(),
                    rig->rotation_moment2.ptr<float>(), rig->rotation_step.ptr<float>(), rig->translation.ptr<float>(),
                    rig->translation_moment1.ptr<float>(), rig->translation_moment2.ptr<float>(),
                    rig->translation_step.ptr<float>(), rig->row_translation.ptr<float>(),
                    rig->row_translation_moment1.ptr<float>(), rig->row_translation_moment2.ptr<float>(),
                    rig->row_translation_step.ptr<float>());
                for (auto* output : state)
                    output->set_stream(stream);
            }
            for (auto* output : {&t.offsets, &t.moment1, &t.moment2, &t.steps, &t.poses, &t.centre})
                output->set_stream(stream);
        }

        kernels::CameraPoseAdamStep adam_step(const gpu_ops::PoseStep& p) {
            kernels::CameraPoseAdamStep step;
            step.row = p.row;
            step.draw = p.draw;
            step.first_draw = p.first_draw;
            step.draw_count = p.draw_count;
            step.lr_rotation = p.lr_rotation;
            step.lr_translation = p.lr_translation;
            return step;
        }
    } // namespace

    const gpu_ops::PoseOps& cuda_pose_ops() {
        static const gpu_ops::PoseOps ops{
            .step = [](gpu_ops::PoseTensors& t, gpu_ops::In g, gpu_ops::In c, const gpu_ops::PoseStep& p) { pose_step(t, nullptr, g, c, adam_step(p)); },
            .step_rig = [](gpu_ops::PoseTensors& t, gpu_ops::PoseRigTensors& rig, gpu_ops::In g, gpu_ops::In c,
                           const gpu_ops::PoseStep& p, const gpu_ops::PoseRigStep& r) {
                auto step = adam_step(p);
                step.lr_shared_rot = r.lr_rotation;
                step.max_shared_rot = r.max_rotation;
                step.lr_shared_trans = r.lr_translation;
                step.max_shared_trans = r.max_translation;
                step.lr_sec_trans = r.lr_row_translation;
                step.max_sec_trans = r.max_row_translation;
                step.sec_trans_spring = r.row_translation_decay;
                pose_step(t, &rig, g, c, step); },
        };
        return ops;
    }
} // namespace lfs::training
