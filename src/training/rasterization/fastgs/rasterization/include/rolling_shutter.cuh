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
        float4 origin; // xyz = anchor near start camera centre, w = ||omega||
        float4 p0;     // R_start * origin + t_start
        float4 p1;     // R_end * origin + t_end
        float4 d1;     // axis x (R_start * origin)
        float4 d2;     // axis x d1
    };
    static_assert(sizeof(RollingConstants) == 176);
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
        __device__ inline glm::dmat3 d_rotation(const float* m) {
            return {{static_cast<double>(m[0]), static_cast<double>(m[4]), static_cast<double>(m[8])},
                    {static_cast<double>(m[1]), static_cast<double>(m[5]), static_cast<double>(m[9])},
                    {static_cast<double>(m[2]), static_cast<double>(m[6]), static_cast<double>(m[10])}};
        }
        __device__ inline glm::dvec3 d_translation(const float* m) {
            return {static_cast<double>(m[3]), static_cast<double>(m[7]), static_cast<double>(m[11])};
        }

        struct Motion {
            glm::quat start, end;
            vec3 ts, te, omega, dt;
            vec3 origin, p0, p1, d1, d2;
            float theta;

            __device__ Motion() = default;

            __device__ explicit Motion(const RollingConstants& c)
                : start(c.q0.w, c.q0.x, c.q0.y, c.q0.z),
                  end(c.q1.w, c.q1.x, c.q1.y, c.q1.z),
                  ts(c.t0.x, c.t0.y, c.t0.z),
                  te(c.t1.x, c.t1.y, c.t1.z),
                  omega(c.omega.x, c.omega.y, c.omega.z),
                  dt(c.dt.x, c.dt.y, c.dt.z),
                  origin(c.origin.x, c.origin.y, c.origin.z),
                  p0(c.p0.x, c.p0.y, c.p0.z),
                  p1(c.p1.x, c.p1.y, c.p1.z),
                  d1(c.d1.x, c.d1.y, c.d1.z),
                  d2(c.d2.x, c.d2.y, c.d2.z),
                  theta(c.origin.w) {}

            __device__ explicit Motion(const RollingShutterParams& rs) {
                const glm::dmat3 Rs_in = d_rotation(rs.w2c_start);
                const glm::dmat3 Re_in = d_rotation(rs.w2c_end);
                const glm::dvec3 ts_d = d_translation(rs.w2c_start);
                const glm::dvec3 te_d = d_translation(rs.w2c_end);
                const glm::dquat qs = glm::normalize(glm::quat_cast(Rs_in));
                glm::dquat qe = glm::normalize(glm::quat_cast(Re_in));
                if (glm::dot(qs, qe) < 0.0)
                    qe = -qe;
                start = glm::quat(static_cast<float>(qs.w), static_cast<float>(qs.x),
                                  static_cast<float>(qs.y), static_cast<float>(qs.z));
                end = glm::quat(static_cast<float>(qe.w), static_cast<float>(qe.x),
                                static_cast<float>(qe.y), static_cast<float>(qe.z));
                ts = vec3(static_cast<float>(ts_d.x), static_cast<float>(ts_d.y), static_cast<float>(ts_d.z));
                te = vec3(static_cast<float>(te_d.x), static_cast<float>(te_d.y), static_cast<float>(te_d.z));
                const glm::dvec3 dt_d = te_d - ts_d;
                dt = vec3(static_cast<float>(dt_d.x), static_cast<float>(dt_d.y), static_cast<float>(dt_d.z));
                // Short arc log(R_e R_s^T), in camera axes. R' = [omega]x R.
                glm::dquat dq = qe * glm::conjugate(qs);
                if (dq.w < 0.0)
                    dq = -dq;
                const glm::dvec3 v(dq.x, dq.y, dq.z);
                const double r = glm::length(v);
                const double th = r > 1.e-12 ? 2.0 * atan2(r, dq.w) : 2.0 * r;
                const glm::dvec3 omega_d = (r > 1.e-12 ? th / r : 2.0) * v;
                omega = vec3(static_cast<float>(omega_d.x), static_cast<float>(omega_d.y),
                             static_cast<float>(omega_d.z));
                theta = static_cast<float>(th);

                // Anchor relative camera-space evaluation near C_start so (X - origin) avoids
                // catastrophic float32 cancellation far from the world origin.
                const glm::dmat3 Rs = glm::mat3_cast(qs);
                const glm::dmat3 Re = glm::mat3_cast(qe);
                const glm::dvec3 cs_d = -(glm::transpose(Rs) * ts_d);
                origin = vec3(static_cast<float>(cs_d.x), static_cast<float>(cs_d.y),
                              static_cast<float>(cs_d.z));
                const glm::dvec3 O(static_cast<double>(origin.x), static_cast<double>(origin.y),
                                   static_cast<double>(origin.z));
                const glm::dvec3 rsO = Rs * O;
                const glm::dvec3 p0_d = rsO + ts_d;
                const glm::dvec3 p1_d = Re * O + te_d;
                p0 = vec3(static_cast<float>(p0_d.x), static_cast<float>(p0_d.y), static_cast<float>(p0_d.z));
                p1 = vec3(static_cast<float>(p1_d.x), static_cast<float>(p1_d.y), static_cast<float>(p1_d.z));
                if (th > 1.e-12) {
                    const glm::dvec3 axis = omega_d / th;
                    const glm::dvec3 d1_d = glm::cross(axis, rsO);
                    const glm::dvec3 d2_d = glm::cross(axis, d1_d);
                    d1 = vec3(static_cast<float>(d1_d.x), static_cast<float>(d1_d.y), static_cast<float>(d1_d.z));
                    d2 = vec3(static_cast<float>(d2_d.x), static_cast<float>(d2_d.y), static_cast<float>(d2_d.z));
                } else {
                    d1 = vec3(0.f);
                    d2 = vec3(0.f);
                }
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
            dst->origin = make_float4(m.origin.x, m.origin.y, m.origin.z, m.theta);
            dst->p0 = pack3(m.p0);
            dst->p1 = pack3(m.p1);
            dst->d1 = pack3(m.d1);
            dst->d2 = pack3(m.d2);
        }

        struct Pose {
            mat3 R;
            vec3 t, C;

            __device__ float4 row(int i) const {
                return make_float4(R[0][i], R[1][i], R[2][i], t[i]);
            }
        };

        __device__ inline void rodrigues_chord_coeffs(const float theta, const float u,
                                                      float& c1, float& c2, float& dc1, float& dc2) {
            if (theta <= 0.f) {
                c1 = c2 = dc1 = dc2 = 0.f;
                return;
            }
            if (theta < 0.1f) {
                const float th2 = theta * theta;
                const float th3 = th2 * theta;
                const float th4 = th2 * th2;
                const float th5 = th4 * theta;
                const float th6 = th4 * th2;
                const float th7 = th6 * theta;
                const float u2 = u * u;
                const float u3 = u2 * u;
                const float u4 = u2 * u2;
                const float u5 = u4 * u;
                const float u6 = u4 * u2;
                c1 = u * ((1.f - u2) * (th3 * (1.f / 6.f)) - (1.f - u4) * (th5 * (1.f / 120.f)) +
                          (1.f - u6) * (th7 * (1.f / 5040.f)));
                c2 = u * ((u - 1.f) * (th2 * 0.5f) - (u3 - 1.f) * (th4 * (1.f / 24.f)) +
                          (u5 - 1.f) * (th6 * (1.f / 720.f)));
                dc1 = (1.f - 3.f * u2) * (th3 * (1.f / 6.f)) - (1.f - 5.f * u4) * (th5 * (1.f / 120.f)) +
                      (1.f - 7.f * u6) * (th7 * (1.f / 5040.f));
                dc2 = (2.f * u - 1.f) * (th2 * 0.5f) - (4.f * u3 - 1.f) * (th4 * (1.f / 24.f)) +
                      (6.f * u5 - 1.f) * (th6 * (1.f / 720.f));
                return;
            }
            const double th_d = static_cast<double>(theta);
            const double u_d = static_cast<double>(u);
            const double uth_d = u_d * th_d;
            const double sin_th = sin(th_d);
            const double one_minus_cos_th = 1.0 - cos(th_d);
            const double sin_uth = sin(uth_d);
            const double cos_uth = cos(uth_d);
            c1 = static_cast<float>(sin_uth - u_d * sin_th);
            c2 = static_cast<float>((1.0 - cos_uth) - u_d * one_minus_cos_th);
            dc1 = static_cast<float>(th_d * cos_uth - sin_th);
            dc2 = static_cast<float>(th_d * sin_uth - one_minus_cos_th);
        }

        __device__ inline Pose pose_at_u(const Motion& motion, float u) {
            const mat3 R = glm::mat3_cast(glm::normalize(glm::slerp(motion.start, motion.end, u)));
            const vec3 t = (1.f - u) * motion.ts + u * motion.te;
            float c1, c2, dc1, dc2;
            rodrigues_chord_coeffs(motion.theta, u, c1, c2, dc1, dc2);
            const vec3 p_origin = (1.f - u) * motion.p0 + u * motion.p1 + c1 * motion.d1 + c2 * motion.d2;
            return {R, t, motion.origin - (glm::transpose(R) * p_origin)};
        }

        struct Projection {
            Pose pose;
            native::Projection<float> p;
            vec3 camera_point, velocity, omega, p_origin, v_origin;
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
            const vec3 dx = vec(mean) - motion.origin;
            const vec3 dp_origin = motion.p1 - motion.p0;
            Projection s{};
            s.omega = motion.omega;
#pragma unroll 1
            for (int step = 0; step <= (Replay ? 0 : 3); ++step) {
                s.u = u;
                const mat3 R = glm::mat3_cast(glm::normalize(glm::slerp(motion.start, motion.end, u)));
                const vec3 t = (1.f - u) * motion.ts + u * motion.te;
                float c1, c2, dc1, dc2;
                rodrigues_chord_coeffs(motion.theta, u, c1, c2, dc1, dc2);
                s.p_origin = (1.f - u) * motion.p0 + u * motion.p1 + c1 * motion.d1 + c2 * motion.d2;
                s.v_origin = dp_origin + dc1 * motion.d1 + dc2 * motion.d2;
                s.pose = {R, t, motion.origin - (glm::transpose(R) * s.p_origin)};
                const vec3 rdx = R * dx;
                s.camera_point = rdx + s.p_origin;
                const vec3& P = s.camera_point;
                auto& p = s.p;
                p = native::project<float>(lens, fx, fy, cx, cy, P.x, P.y, P.z);
                if (!p.valid)
                    return s;
                const vec3 j0(p.j[0], p.j[1], p.j[2]), j1(p.j[3], p.j[4], p.j[5]);
                s.velocity = glm::cross(motion.omega, rdx) + s.v_origin;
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
                if (fabsf(target - u) > 1.e-5f)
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
            const vec3 dc = (glm::cross(s.omega, s.p_origin) - s.v_origin) * R;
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
