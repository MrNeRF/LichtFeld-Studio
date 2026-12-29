/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "helper_math.h"
#include "lfs/training/rolling_shutter_params.hpp"
#include "native_projection.cuh"
#include <type_traits>
#ifdef __CUDACC__
#include <glm/gtc/quaternion.hpp>
#endif

namespace fast_lfs::rasterization {

    struct alignas(16) RollingConstants {
        float4 q0;
        float4 q1;
        float4 t0;
        float4 t1;
        float4 omega;
        float4 dt;
    };
    static_assert(sizeof(RollingConstants) == 96);
    static_assert(alignof(RollingConstants) == 16);
    static_assert(std::is_trivially_copyable_v<RollingConstants>);
    static_assert(std::is_standard_layout_v<RollingConstants>);

    struct RollingFrame {
        RollingShutterParams params{};
        float4* samples = nullptr; // (camera centre, u) by compact work index
    };

    // A separate instantiation keeps the global kernels and their argument lists unchanged.
    struct RollingLens : NativeLens {
        RollingFrame frame;
    };

    inline RollingLens rolling_lens(NativeLens lens, RollingFrame frame) {
        // Reuse the analytic perspective Jacobian and Hessian with zero distortion.
        if (lens.kind == ProjectionKind::Pinhole)
            lens = NativeLens{.kind = ProjectionKind::DistortedPerspective, .domain_limit = 1.e8f};
        return {lens, frame};
    }

#ifdef __CUDACC__
    namespace rolling {
        using glm::mat3;
        using glm::vec2;
        using glm::vec3;

        __device__ inline vec3 vec(float3 v) { return {v.x, v.y, v.z}; }
        __device__ inline float3 xyz(vec3 v) { return make_float3(v.x, v.y, v.z); }
        __device__ inline mat3 rotation(const float* m) {
            return {{m[0], m[4], m[8]}, {m[1], m[5], m[9]}, {m[2], m[6], m[10]}};
        }
        __device__ inline vec3 translation(const float* m) { return {m[3], m[7], m[11]}; }

        struct Motion {
            glm::quat start, end;
            vec3 ts, te, omega, dt;

            __device__ Motion() = default;

            __device__ explicit Motion(const RollingConstants& c)
                : start(c.q0.w, c.q0.x, c.q0.y, c.q0.z),
                  end(c.q1.w, c.q1.x, c.q1.y, c.q1.z),
                  ts(c.t0.x, c.t0.y, c.t0.z),
                  te(c.t1.x, c.t1.y, c.t1.z),
                  omega(c.omega.x, c.omega.y, c.omega.z),
                  dt(c.dt.x, c.dt.y, c.dt.z) {}

            __device__ explicit Motion(const RollingShutterParams& rs)
                : start(glm::normalize(glm::quat_cast(rotation(rs.w2c_start)))),
                  end(glm::normalize(glm::quat_cast(rotation(rs.w2c_end)))),
                  ts(translation(rs.w2c_start)),
                  te(translation(rs.w2c_end)),
                  dt(te - ts) {
                // Short arc log(R_e R_s^T), in camera axes. R' = [omega]x R.
                auto q = end * glm::conjugate(start);
                if (q.w < 0.f)
                    q = -q;
                const vec3 v(q.x, q.y, q.z);
                const float r = glm::length(v);
                omega = (r > 1.e-7f ? 2.f * atan2f(r, q.w) / r : 2.f) * v;
            }
        };

        __device__ inline Motion load_motion(const RollingShutterParams& rs) {
            return rs.prepared ? Motion(*rs.prepared) : Motion(rs);
        }

        __global__ inline void prepare_rolling_constants_kernel(RollingShutterParams rs,
                                                                RollingConstants* __restrict__ dst) {
            if (threadIdx.x != 0)
                return;
            const Motion m(rs);
            const auto pack3 = [](const vec3 v) { return make_float4(v.x, v.y, v.z, 0.f); };
            dst->q0 = make_float4(m.start.x, m.start.y, m.start.z, m.start.w);
            dst->q1 = make_float4(m.end.x, m.end.y, m.end.z, m.end.w);
            dst->t0 = pack3(m.ts);
            dst->t1 = pack3(m.te);
            dst->omega = pack3(m.omega);
            dst->dt = pack3(m.dt);
        }

        struct Pose {
            mat3 R;
            vec3 t, C;

            __device__ float4 row(int i) const {
                return make_float4(R[0][i], R[1][i], R[2][i], t[i]);
            }
        };

        __device__ inline Pose pose_at_u(const Motion& motion, float u) {
            const mat3 R = glm::mat3_cast(glm::normalize(glm::slerp(motion.start, motion.end, u)));
            const vec3 t = (1.f - u) * motion.ts + u * motion.te;
            return {R, t, -(glm::transpose(R) * t)};
        }

        struct Projection {
            Pose pose;
            native::Projection<float> p;
            vec3 camera_point, velocity, omega;
            vec2 a, b;
            float inv_d, u;
            vec3 k0, k1; // rows of K = (I - a b^T)^-1 J_pi

            __device__ float3 world_row(vec3 k) const { return xyz(k * pose.R); }
        };

        // GUT samples floor(p)/(N-1) or (N-ceil(p))/(N-1) at p=i+0.5.
        // Extend those samples linearly between pixel centres for differentiable EWA.
        // Quantizing a splat centre would make du/dp zero almost everywhere.
        struct Scan {
            bool horizontal, reverse;
            int offset, size;

            __device__ explicit Scan(const RollingShutterParams& rs)
                : horizontal(rs.shutter_type == RollingShutterParams::LeftToRight ||
                             rs.shutter_type == RollingShutterParams::RightToLeft),
                  reverse(rs.shutter_type == RollingShutterParams::BottomToTop ||
                          rs.shutter_type == RollingShutterParams::RightToLeft),
                  offset(horizontal ? rs.offset_x : rs.offset_y),
                  size(horizontal ? rs.width : rs.height) {}

            __device__ float time(float x, float y) const {
                if (size <= 1)
                    return 0.5f;
                const float u = ((horizontal ? x : y) + offset - 0.5f) / (size - 1);
                return __saturatef(reverse ? 1.f - u : u);
            }

            __device__ vec2 slope(float u) const {
                vec2 b(0.f);
                if (size > 1 && u > 0.f && u < 1.f)
                    b[horizontal ? 0 : 1] = (reverse ? -1.f : 1.f) / (size - 1);
                return b;
            }
        };

        // Replay uses the retained root, including for the sparse path where cx,cy
        // are unavailable. The clamp derivative is determined by the retained u.
        template <bool Replay = false>
        __device__ inline Projection solve_rolling_shutter_projection(
            float3 mean, const RollingLens& lens, float fx, float fy, float cx, float cy, float u = 0.5f) {
            const auto& rs = lens.frame.params;
            const Motion motion = load_motion(rs);
            const Scan scan(rs);
            Projection s{};
            s.omega = motion.omega;
#pragma unroll 1
            for (int step = 0; step <= (Replay ? 0 : 3); ++step) {
                s.u = u;
                s.pose = pose_at_u(motion, u);
                const vec3 rx = s.pose.R * vec(mean);
                s.camera_point = rx + s.pose.t;
                const vec3& P = s.camera_point;
                auto& p = s.p;
                p = native::project<float>(lens, fx, fy, cx, cy, P.x, P.y, P.z);
                if (!p.valid)
                    return s;
                const vec3 j0(p.j[0], p.j[1], p.j[2]), j1(p.j[3], p.j[4], p.j[5]);
                s.velocity = glm::cross(motion.omega, rx) + motion.dt;
                s.a = {glm::dot(j0, s.velocity), glm::dot(j1, s.velocity)};
                const float target = Replay ? u : scan.time(p.mean_x, p.mean_y);
                s.b = scan.slope(step == 3 ? u : target);
                const float d = 1.f - glm::dot(s.a, s.b);
                if (!isfinite(d) || fabsf(d) < 1.e-4f) {
                    p.valid = false;
                    return s;
                }
                s.inv_d = 1.f / d;
                if (!Replay && step < 3) {
                    u = __saturatef(u + (target - u) * s.inv_d);
                    continue;
                }
                // Reject unresolved folds instead of emitting a spurious ellipse.
                if (fabsf(target - u) > 1.e-6f)
                    p.valid = false;
                const vec3 h = s.inv_d * (s.b.x * j0 + s.b.y * j1);
                s.k0 = j0 + s.a.x * h;
                s.k1 = j1 + s.a.y * h;
            }
            return s;
        }

        template <class Matrix>
        __device__ inline float3 facing_normal(const Matrix& r, float3 variance, float3 direction) {
            const float3 axis = variance.x <= variance.y && variance.x <= variance.z ? make_float3(r.m11, r.m21, r.m31)
                                : variance.y <= variance.z                           ? make_float3(r.m12, r.m22, r.m32)
                                                                                     : make_float3(r.m13, r.m23, r.m33);
            return (dot(axis, direction) > 0.f ? -1.f : 1.f) * axis;
        }

        struct Gradient {
            float3 mean;
            // Midpoint matrix rows followed by the independent midpoint camera centre.
            float camera[15];
        };

        // G0,G1 are the rows of dL/d(K R) from the existing EWA covariance VJP.
        // Its other output is dL/dSigma3 = (K R)^T dL/dSigma2 (K R).
        template <bool CameraGrad, class Plane>
        __device__ inline Gradient backward_rolling_shutter_projection(
            const RollingLens& lens, const Projection& s, const float4* mid, float3 mean,
            float fx, float fy, float2 guv, float depth, float3 G0, float3 G1,
            float3 color_mean, const Plane& plane, float3 gn, float3 normal) {
            const auto& p = s.p;
            const mat3 R = s.pose.R;
            const vec3 X = vec(mean);
            const vec3 j0(p.j[0], p.j[1], p.j[2]), j1(p.j[3], p.j[4], p.j[5]);
            // Differentiate (I - a b^T) K = J, including a = J velocity.
            const vec3 g0 = R * vec(G0), g1 = R * vec(G1);
            const vec3 v = s.inv_d * (s.a.x * g0 + s.a.y * g1);
            const vec3 q0 = g0 + s.b.x * v, q1 = g1 + s.b.y * v;
            const vec3 bk = s.b.x * s.k0 + s.b.y * s.k1;
            const float ga0 = glm::dot(q0, bk), ga1 = glm::dot(q1, bk);
            const vec3 gv = ga0 * j0 + ga1 * j1;
            const vec3 gj0 = q0 + ga0 * s.velocity + vec(plane.jac0);
            const vec3 gj1 = q1 + ga1 * s.velocity + vec(plane.jac1);
            const float gj[6] = {gj0.x, gj0.y, gj0.z, gj1.x, gj1.y, gj1.z};
            vec3 gp;
            native::project_vjp(lens, p, fx, fy, guv.x, guv.y, gj, depth, gp.x, gp.y, gp.z);
            gp += vec(plane.ray_grad);
            const vec3 gc = -vec(color_mean + plane.dL_dmean3d);
            const mat3 gr = glm::outerProduct(s.k0, vec(G0)) + glm::outerProduct(s.k1, vec(G1)) +
                            glm::outerProduct(vec(gn), vec(normal)) +
                            glm::transpose(mat3(vec(plane.dL_dW0), vec(plane.dL_dW1), vec(plane.dL_dW2)));
            const auto& rs = lens.frame.params;
            const vec3 dt = rs.prepared
                                ? vec3(rs.prepared->dt.x, rs.prepared->dt.y, rs.prepared->dt.z)
                                : (translation(rs.w2c_end) - translation(rs.w2c_start));
            const vec3 dc = (glm::cross(s.omega, s.pose.t) - dt) * R;
            float gu = glm::dot(gp, s.velocity) + glm::dot(gc, dc) +
                       glm::dot(gv, glm::cross(s.omega, s.velocity - dt));
#pragma unroll
            for (int i = 0; i < 3; ++i)
                gu += glm::dot(gr[i], glm::cross(s.omega, R[i]));
            // Implicit root u = scan(pi(P(u))). Include all upstream time paths.
            gp += gu * bk;
            const vec3 grx = gp - glm::cross(s.omega, gv);
            Gradient out{};
            out.mean = xyz(grx * R - gc);
            if constexpr (CameraGrad) {
                // Endpoints are A_s T_m, A_e T_m. SLERP commutes with right
                // rotation, but linear w2c translation uses D = lerp(B_s,B_e),
                // not B = slerp(B_s,B_e). Its velocity also depends on t_m.
                const auto* m = reinterpret_cast<const float*>(mid);
                const mat3 M = rotation(m), Mt = glm::transpose(M);
                const mat3 B = R * Mt, Bs = rotation(rs.w2c_start) * Mt, Be = rotation(rs.w2c_end) * Mt;
                const mat3 D = (1.f - s.u) * Bs + s.u * Be;
                // C(u) = C_m + M^T (t_m - B^T t(u)). Preserve the independent
                // cam_position adjoint used by the pose optimizer.
                const vec3 offset = translation(m) - s.pose.t * B;
                const mat3 gm = glm::transpose(B) * (gr + glm::outerProduct(grx, X)) +
                                glm::outerProduct(offset, gc);
                const vec3 gt = gp * D + gv * (Be - Bs) + M * gc - (B * (M * gc)) * D;
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    out.camera[4 * i] = gm[0][i];
                    out.camera[4 * i + 1] = gm[1][i];
                    out.camera[4 * i + 2] = gm[2][i];
                    out.camera[4 * i + 3] = gt[i];
                    out.camera[12 + i] = gc[i];
                }
            }
            return out;
        }
    } // namespace rolling
#endif
} // namespace fast_lfs::rasterization
