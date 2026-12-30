/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "camera_pose.hpp"
#include "camera_pose_math.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "lfs/training/adam_scalar.cuh"

namespace lfs::training::kernels {
    namespace {
        // FP32 Adam second-moment overflow guard: g*g overflows FLT_MAX (~3.4e38) around |g| > 1.84e19,
        // and beta2 accumulation / bias correction can poison v to +Inf on extreme spike gradients.
        // Rejecting |g| > 1e12 (g*g > 1e24) prevents +Inf stall with wide headroom for real gradients.
        __device__ __forceinline__ bool grad_safe(const float g) {
            return isfinite(g) && fabsf(g) <= 1.0e12f;
        }

        __device__ void compose_rig_row(
            const float* start, const float* off, const float* draw_to_owner,
            const float* lens_to_owner, const float* draw_offset, const uint8_t* draw_lens_slot,
            const float* shared_rho, const float* shared_trans, const float* sec_row,
            float* w2c, float* cam_position, int first_draw, int draw_count) {
            float owner_pose[16], owner_center[3];
            camera_pose::compose(start, off, owner_pose, owner_center);
            for (int i = 0; i < draw_count; ++i) {
                const int d = first_draw + i;
                const uint8_t slot = draw_lens_slot[d];
                const bool uses_shared = (slot == 1u || slot == 3u);
                const bool uses_sec = (slot == 1u);
                float d_off[3] = {draw_offset[3 * d + 0], draw_offset[3 * d + 1], draw_offset[3 * d + 2]};
                if (uses_shared && shared_trans != nullptr) {
                    d_off[0] += shared_trans[0];
                    d_off[1] += shared_trans[1];
                    d_off[2] += shared_trans[2];
                }
                if (uses_sec && sec_row != nullptr) {
                    d_off[0] += sec_row[0];
                    d_off[1] += sec_row[1];
                    d_off[2] += sec_row[2];
                }
                camera_pose::compose_rigid_draw(
                    owner_pose, owner_center,
                    draw_to_owner + 9 * d,
                    lens_to_owner + 9 * d,
                    d_off,
                    shared_rho,
                    uses_shared,
                    w2c + 16 * i,
                    cam_position + 3 * i);
            }
        }

        __global__ void camera_pose_recompose_kernel(
            const float* start, const float* off, const float* draw_to_owner,
            const float* lens_to_owner, const float* draw_offset, const uint8_t* draw_lens_slot,
            const float* shared_rho, const float* shared_trans, const float* sec_row,
            float* w2c, float* cam_position, int first_draw, int draw_count) {
            compose_rig_row(start, off, draw_to_owner, lens_to_owner, draw_offset, draw_lens_slot,
                            shared_rho, shared_trans, sec_row, w2c, cam_position, first_draw, draw_count);
        }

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
            float* z_bound_tree,
            const int z_bound_tree_pow2,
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
                    finite = finite && grad_safe(grad[k]);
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

            // Distinct GPU lens slot policies:
            //   0: owner lens
            //   1: elastic secondary (shared calibration + bounded per-frame sec_trans)
            //   2: locked secondary (fixed measured transform, exact lever-arm pullback)
            //   3: rigid-shared-only secondary (global shared calibration, never reads sec_trans)
            const uint8_t slot = draw_lens_slot[step.draw];
            const bool uses_shared = (slot == 1u || slot == 3u);
            const bool uses_sec = (slot == 1u);
            const bool use_rho = (uses_shared && shared_rho != nullptr);
            const float* F_draw = draw_to_owner + 9 * step.draw;
            const float* R_lens = lens_to_owner + 9 * step.draw;
            const float* o_draw = draw_offset + 3 * step.draw;
            float* sec_row = (sec_trans != nullptr) ? (sec_trans + row * 3) : nullptr;

            float o_eff[3] = {o_draw[0], o_draw[1], o_draw[2]};
            if (uses_shared && shared_trans != nullptr) {
                o_eff[0] += shared_trans[0];
                o_eff[1] += shared_trans[1];
                o_eff[2] += shared_trans[2];
            }
            if (uses_sec && sec_row != nullptr) {
                o_eff[0] += sec_row[0];
                o_eff[1] += sec_row[1];
                o_eff[2] += sec_row[2];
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
                    if (grad_safe(chained[0]) && grad_safe(chained[1]) && grad_safe(chained[2])) {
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
            if (uses_shared) {
                for (int r = 0; r < 3; ++r) {
                    grad_oe[r] = -owner_gradient[r * 4 + 3] +
                                 cur_owner[r * 4 + 0] * grad_cam_position[0] +
                                 cur_owner[r * 4 + 1] * grad_cam_position[1] +
                                 cur_owner[r * 4 + 2] * grad_cam_position[2];
                }
                grad_oe_finite = grad_safe(grad_oe[0]) && grad_safe(grad_oe[1]) && grad_safe(grad_oe[2]);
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
                finite = finite && grad_safe(grad[k]);
            if (finite) {
                const float t = steps[row] + 1.0f;
                const float bias1 = 1.0f - powf(step.beta1, t);
                const float bias2 = 1.0f - powf(step.beta2, t);
                for (int k = 0; k < 6; ++k) {
                    const int i = row * 6 + k;
                    if (step.body_spring > 0.0f) {
                        off[k] *= fmaxf(0.0f, 1.0f - step.body_spring);
                    }
                    const float lr = k < 3 ? step.lr_rotation : step.lr_translation;
                    adam_update_scalar(off[k], adam_m[i], adam_v[i], grad[k],
                                       lr, step.beta1, step.beta2, bias1, bias2, step.eps);
                }
                if (step.max_body_rot > 0.0f) {
                    const float r2 = off[0] * off[0] + off[1] * off[1] + off[2] * off[2];
                    if (r2 > step.max_body_rot * step.max_body_rot) {
                        const float sc = step.max_body_rot * rsqrtf(r2);
                        off[0] *= sc;
                        off[1] *= sc;
                        off[2] *= sc;
                    }
                }
                if (step.max_body_trans > 0.0f) {
                    const float d2 = off[3] * off[3] + off[4] * off[4] + off[5] * off[5];
                    if (d2 > step.max_body_trans * step.max_body_trans) {
                        const float sc = step.max_body_trans * rsqrtf(d2);
                        off[3] *= sc;
                        off[4] *= sc;
                        off[5] *= sc;
                    }
                }
                steps[row] = t;
            }

            if (update_rho) {
                const float ts = shared_step[0] + 1.0f;
                const float b1 = 1.0f - powf(step.beta1, ts);
                const float b2 = 1.0f - powf(step.beta2, ts);
                for (int k = 0; k < 3; ++k) {
                    shared_rho[k] *= fmaxf(0.f, 1.f - step.shared_spring);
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

            if (uses_shared && grad_oe_finite && step.lr_shared_trans > 0.0f && shared_trans != nullptr &&
                shared_trans_m != nullptr && shared_trans_v != nullptr && shared_trans_step != nullptr) {
                const float tst = shared_trans_step[0] + 1.0f;
                const float b1 = 1.0f - powf(step.beta1, tst);
                const float b2 = 1.0f - powf(step.beta2, tst);
                for (int k = 0; k < 3; ++k) {
                    shared_trans[k] *= fmaxf(0.f, 1.f - step.shared_spring);
                    adam_update_scalar(shared_trans[k], shared_trans_m[k], shared_trans_v[k], grad_oe[k],
                                       step.lr_shared_trans, step.beta1, step.beta2, b1, b2, step.eps);
                }
                // Jointly project onto {||s|| <= max_shared_trans, s.z <= U_g} where U_g is the
                // exact group-wide upper bound min_i(-o_{i,z} - e_{i,z}) across all constrained rows.
                const float z_upper =
                    step.has_opposing_z_bound
                        ? ((z_bound_tree != nullptr && z_bound_tree_pow2 > 0) ? z_bound_tree[1] : step.shared_z_upper)
                        : 1e30f;
                camera_pose::project_ball_z(shared_trans, step.max_shared_trans, z_upper);
                if (z_upper < 1e29f && shared_trans[2] >= z_upper - 1e-7f && shared_trans_m[2] < 0.0f) {
                    // Adam subtracts lr * m / denom, so m < 0 pushes +Z against the active wall.
                    shared_trans_m[2] = 0.0f;
                }
                shared_trans_step[0] = tst;
            }

            if (uses_sec && grad_oe_finite && step.lr_sec_trans > 0.0f && sec_row != nullptr &&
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
                const float row_z_upper =
                    step.has_opposing_z_bound
                        ? (-o_draw[2] - (shared_trans != nullptr ? shared_trans[2] : 0.0f))
                        : 1e30f;
                camera_pose::project_ball_z(sec_row, step.max_sec_trans, row_z_upper);
                if (row_z_upper < 1e29f && sec_row[2] >= row_z_upper - 1e-7f && sec_trans_m[row * 3 + 2] < 0.0f) {
                    sec_trans_m[row * 3 + 2] = 0.0f;
                }
                if (step.has_opposing_z_bound && z_bound_tree != nullptr && z_bound_tree_pow2 > 0 &&
                    row < z_bound_tree_pow2) {
                    int idx = z_bound_tree_pow2 + row;
                    z_bound_tree[idx] = -o_draw[2] - sec_row[2];
                    for (idx >>= 1; idx >= 1; idx >>= 1) {
                        z_bound_tree[idx] = fminf(z_bound_tree[idx * 2], z_bound_tree[idx * 2 + 1]);
                    }
                }
                sec_trans_step[row] = ts2;
            }

            compose_rig_row(start, off, draw_to_owner, lens_to_owner, draw_offset, draw_lens_slot,
                            shared_rho, shared_trans, sec_row, w2c, cam_position, step.first_draw, step.draw_count);
        }
    } // namespace

    void launch_camera_pose_recompose(
        const float* w2c0, const float* offsets, const float* draw_to_owner,
        const float* lens_to_owner, const float* draw_offset, const uint8_t* draw_lens_slot,
        const float* shared_rho, const float* shared_trans, const float* sec_trans,
        float* w2c, float* cam_position, int row, int first_draw, int draw_count, cudaStream_t stream) {
        stream = resolve_stream(stream);
        camera_pose_recompose_kernel<<<1, 1, 0, stream>>>(
            w2c0 + 16 * row, offsets + 6 * row, draw_to_owner, lens_to_owner, draw_offset, draw_lens_slot,
            shared_rho, shared_trans, sec_trans + 3 * row, w2c, cam_position, first_draw, draw_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.camera_pose.recompose");
    }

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
        float* sec_trans_step,
        float* z_bound_tree,
        const int z_bound_tree_pow2) {
        stream = resolve_stream(stream);
        camera_pose_adam_step_kernel<<<1, 1, 0, stream>>>(
            w2c0, offsets, adam_m, adam_v, steps, draw_to_owner,
            lens_to_owner, draw_offset, draw_lens_slot,
            shared_rho, shared_m, shared_v, shared_step,
            shared_trans, shared_trans_m, shared_trans_v, shared_trans_step,
            sec_trans, sec_trans_m, sec_trans_v, sec_trans_step,
            z_bound_tree, z_bound_tree_pow2,
            grad_w2c, grad_cam_position, w2c, cam_position, step);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.camera_pose.adam_step");
    }

} // namespace lfs::training::kernels
