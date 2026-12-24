#pragma once

#include "Common.h"
#include "core/cuda_safe_format.hpp"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <mutex>
#include <unordered_map>

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    ///////////////////////////////
    // Reduce
    ///////////////////////////////

    template <uint32_t DIM, class WarpT>
    inline __device__ void warpSum(float* val, WarpT& warp) {
#pragma unroll
        for (uint32_t i = 0; i < DIM; i++) {
            val[i] = cg::reduce(warp, val[i], cg::plus<float>());
        }
    }

    template <class WarpT>
    inline __device__ void warpSum(float& val, WarpT& warp) {
        val = cg::reduce(warp, val, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(vec4& val, WarpT& warp) {
        val.x = cg::reduce(warp, val.x, cg::plus<float>());
        val.y = cg::reduce(warp, val.y, cg::plus<float>());
        val.z = cg::reduce(warp, val.z, cg::plus<float>());
        val.w = cg::reduce(warp, val.w, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(vec3& val, WarpT& warp) {
        val.x = cg::reduce(warp, val.x, cg::plus<float>());
        val.y = cg::reduce(warp, val.y, cg::plus<float>());
        val.z = cg::reduce(warp, val.z, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(vec2& val, WarpT& warp) {
        val.x = cg::reduce(warp, val.x, cg::plus<float>());
        val.y = cg::reduce(warp, val.y, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(mat4& val, WarpT& warp) {
        warpSum(val[0], warp);
        warpSum(val[1], warp);
        warpSum(val[2], warp);
        warpSum(val[3], warp);
    }

    template <class WarpT>
    inline __device__ void warpSum(mat3& val, WarpT& warp) {
        warpSum(val[0], warp);
        warpSum(val[1], warp);
        warpSum(val[2], warp);
    }

    template <class WarpT>
    inline __device__ void warpSum(mat2& val, WarpT& warp) {
        warpSum(val[0], warp);
        warpSum(val[1], warp);
    }

    template <class WarpT>
    inline __device__ void warpMax(float& val, WarpT& warp) {
        val = cg::reduce(warp, val, cg::greater<float>());
    }

    inline __device__ float activated_opacity(const float raw) {
        return 1.0f / (1.0f + expf(-raw));
    }

    inline __device__ vec3 activated_scale(const vec3 raw) {
        return vec3(expf(raw.x), expf(raw.y), expf(raw.z));
    }

    inline __device__ float safe_hypot2(const float a, const float b) {
        const float aa = fabsf(a);
        const float bb = fabsf(b);
        const float hi = fmaxf(aa, bb);
        if (!(hi > 0.0f) || !isfinite(hi))
            return hi;
        const float r = fminf(aa, bb) / hi;
        return hi * sqrtf(1.0f + r * r);
    }

    // The mip filter's low-pass: every squared scale grows by the world variance sigma2 of the camera and splat.
    // Fast path avoids divisions/hypot on normal-range inputs; falls back to safe_hypot2 for extreme scales (e.g. 1e20).
    inline __device__ vec3 dilated_scale(const vec3 scale, const float sigma2) {
        if (!(sigma2 > 0.0f) || !isfinite(sigma2))
            return scale;
        if (sigma2 >= 1e-30f && sigma2 <= 1e30f &&
            scale.x >= 0.0f && scale.x <= 1e15f &&
            scale.y >= 0.0f && scale.y <= 1e15f &&
            scale.z >= 0.0f && scale.z <= 1e15f) {
            return vec3(
                sqrtf(scale.x * scale.x + sigma2),
                sqrtf(scale.y * scale.y + sigma2),
                sqrtf(scale.z * scale.z + sigma2));
        }
        const float sigma = sqrtf(sigma2);
        return vec3(
            safe_hypot2(scale.x, sigma),
            safe_hypot2(scale.y, sigma),
            safe_hypot2(scale.z, sigma));
    }

    // S^-1 * transpose(R) as nine row scalings: column c holds inv_s[r] * R[r][c].
    inline __device__ mat3 inverse_scale_rotation(const mat3& R, const vec3 scale) {
        const float ix = 1.0f / scale[0];
        const float iy = 1.0f / scale[1];
        const float iz = 1.0f / scale[2];
        return mat3(
            ix * R[0][0], iy * R[1][0], iz * R[2][0],
            ix * R[0][1], iy * R[1][1], iz * R[2][1],
            ix * R[0][2], iy * R[1][2], iz * R[2][2]);
    }

    inline __device__ bool all_finite(const vec3& v) {
        return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
    }

    inline __device__ int64_t chw_pix(const uint32_t channel,
                                      const int64_t pix_id,
                                      const uint32_t image_height,
                                      const uint32_t image_width) {
        return static_cast<int64_t>(channel) *
                   static_cast<int64_t>(image_height) *
                   static_cast<int64_t>(image_width) +
               pix_id;
    }

    ///////////////////////////////
    // Quaternion
    ///////////////////////////////

    // Exact power-of-two rescaling factor keeping |m * s| inside [2^-64, 2^+64] so
    // reciprocals never flush to zero under --use_fast_math (FTZ) or overflow fp32.
    inline __device__ float safe_rescale_factor(const float m) {
        return m > 0x1.0p+64f ? 0x1.0p-64f : (m < 0x1.0p-64f ? 0x1.0p+64f : 1.0f);
    }

    inline __device__ float decode_scaled_f32(const uint32_t u, const int shift_exp) {
        const uint32_t abs_u = u & 0x7fffffffu;
        if (abs_u == 0u)
            return 0.0f;
        const float sign = (u & 0x80000000u) ? -1.0f : 1.0f;
        const int raw_exp = static_cast<int>((abs_u >> 23) & 0xffu);
        const uint32_t mant = abs_u & 0x007fffffu;
        if (raw_exp == 0) {
            // Subnormal: (-1)^s * mant * 2^-149; shift into normal range before any FP32 op (FTZ-proof).
            return ldexpf(sign * __uint2float_rn(mant), shift_exp - 149);
        }
        return ldexpf(sign * __uint2float_rn(0x00800000u | mant), raw_exp - 150 + shift_exp);
    }

    // Exact FTZ-proof conversion of IEEE-754 float bits to double (avoids cvt.ftz.f64.f32 under --use_fast_math).
    inline __device__ double decode_exact_f64(const uint32_t u) {
        const uint32_t abs_u = u & 0x7fffffffu;
        if (abs_u == 0u)
            return 0.0;
        const double sign = (u & 0x80000000u) ? -1.0 : 1.0;
        const int raw_exp = static_cast<int>((abs_u >> 23) & 0xffu);
        const uint32_t mant = abs_u & 0x007fffffu;
        if (raw_exp == 0)
            return ldexp(sign * static_cast<double>(mant), -149);
        return ldexp(sign * static_cast<double>(0x00800000u | mant), raw_exp - 150);
    }

    // FTZ-proof rescaled quaternion normalization covering the full finite nonzero IEEE-754 float range,
    // including subnormals (e.g. 1e-40f) and extreme magnitudes (e.g. 1e38f), while rejecting NaN/Inf/zero.
    // Normal-range inputs take a direct rsqrtf fast path.
    inline __device__ bool normalize_quat_safe(
        const vec4 quat,
        vec4& out,
        int* out_q_exp = nullptr,
        float* out_inv_qu = nullptr) {
        if (out_q_exp == nullptr && out_inv_qu == nullptr) {
            const float q_sq = glm::dot(quat, quat);
            if (q_sq >= 0x1.0p-32f && q_sq <= 0x1.0p+32f) {
                const float inv_norm = rsqrtf(q_sq);
                out = quat * inv_norm;
                return true;
            }
        }
        const uint32_t u0 = __float_as_uint(quat[0]);
        const uint32_t u1 = __float_as_uint(quat[1]);
        const uint32_t u2 = __float_as_uint(quat[2]);
        const uint32_t u3 = __float_as_uint(quat[3]);
        const uint32_t a0 = u0 & 0x7fffffffu;
        const uint32_t a1 = u1 & 0x7fffffffu;
        const uint32_t a2 = u2 & 0x7fffffffu;
        const uint32_t a3 = u3 & 0x7fffffffu;
        if (a0 >= 0x7f800000u || a1 >= 0x7f800000u || a2 >= 0x7f800000u || a3 >= 0x7f800000u)
            return false;
        const uint32_t max_bits = max(max(a0, a1), max(a2, a3));
        if (max_bits == 0u)
            return false;
        const int max_exp = static_cast<int>((max_bits >> 23) & 0xffu);
        int q_exp = 0; // frexpf-equivalent exponent: max_i |quat[i]| * 2^(-q_exp) in [0.5, 1.0).
        if (max_exp > 0) {
            q_exp = max_exp - 126;
        } else {
            const uint32_t max_mant = max_bits & 0x007fffffu;
            q_exp = (31 - __clz(max_mant)) - 148;
        }
        const vec4 qu(
            decode_scaled_f32(u0, -q_exp),
            decode_scaled_f32(u1, -q_exp),
            decode_scaled_f32(u2, -q_exp),
            decode_scaled_f32(u3, -q_exp));
        const float inv_norm = rsqrtf(glm::dot(qu, qu));
        out = qu * inv_norm;
        if (!isfinite(out[0]) || !isfinite(out[1]) || !isfinite(out[2]) || !isfinite(out[3]))
            return false;
        if (out_q_exp != nullptr)
            *out_q_exp = q_exp;
        if (out_inv_qu != nullptr)
            *out_inv_qu = inv_norm;
        return true;
    }

    inline __device__ mat3 quat_to_rotmat_unit(const vec4 qn) {
        const float w = qn[0];
        const float x = qn[1];
        const float y = qn[2];
        const float z = qn[3];
        const float x2 = x * x, y2 = y * y, z2 = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float wx = w * x, wy = w * y, wz = w * z;
        return mat3(
            (1.f - 2.f * (y2 + z2)),
            (2.f * (xy + wz)),
            (2.f * (xz - wy)), // 1st col
            (2.f * (xy - wz)),
            (1.f - 2.f * (x2 + z2)),
            (2.f * (yz + wx)), // 2nd col
            (2.f * (xz + wy)),
            (2.f * (yz - wx)),
            (1.f - 2.f * (x2 + y2)) // 3rd col
        );
    }

    inline __device__ mat3 quat_to_rotmat(const vec4 quat) {
        vec4 qn;
        if (!normalize_quat_safe(quat, qn))
            return mat3(1.0f);
        return quat_to_rotmat_unit(qn);
    }

    // Overflow- and FTZ-safe VJP for R(quat) given pre-scaled v_R = uR * 2^vr_exp (entries of uR O(1)).
    // Combines the exponent of v_R with 1/|quat| before reconstructing fp32 dq so extreme anisotropic
    // inverse-scale products never overflow v_R before dividing by |quat|.
    inline __device__ void
    quat_to_rotmat_vjp_scaled(const vec4 quat, const mat3 uR, const int vr_exp, vec4& v_quat) {
        vec4 qn;
        int q_exp = 0;
        float inv_qu = 0.0f;
        if (!normalize_quat_safe(quat, qn, &q_exp, &inv_qu))
            return;
        const float w = qn[0], x = qn[1], y = qn[2], z = qn[3];

        const vec4 v_qn(
            2.f * (x * (uR[1][2] - uR[2][1]) + y * (uR[2][0] - uR[0][2]) +
                   z * (uR[0][1] - uR[1][0])),
            2.f *
                (-2.f * x * (uR[1][1] + uR[2][2]) + y * (uR[0][1] + uR[1][0]) +
                 z * (uR[0][2] + uR[2][0]) + w * (uR[1][2] - uR[2][1])),
            2.f * (x * (uR[0][1] + uR[1][0]) - 2.f * y * (uR[0][0] + uR[2][2]) +
                   z * (uR[1][2] + uR[2][1]) + w * (uR[2][0] - uR[0][2])),
            2.f * (x * (uR[0][2] + uR[2][0]) + y * (uR[1][2] + uR[2][1]) -
                   2.f * z * (uR[0][0] + uR[1][1]) + w * (uR[0][1] - uR[1][0])));

        const vec4 base = (v_qn - glm::dot(v_qn, qn) * qn) * inv_qu;
        const int net_exp = vr_exp - q_exp;
        const vec4 dq(
            ldexpf(base[0], net_exp),
            ldexpf(base[1], net_exp),
            ldexpf(base[2], net_exp),
            ldexpf(base[3], net_exp));
        if (isfinite(dq[0]) && isfinite(dq[1]) && isfinite(dq[2]) && isfinite(dq[3])) {
            v_quat += dq;
        }
    }

    inline __device__ void
    quat_to_rotmat_vjp(const vec4 quat, const mat3 v_R, vec4& v_quat) {
        const float vr_max = fmaxf(
            fmaxf(fmaxf(fabsf(v_R[0][0]), fabsf(v_R[0][1])), fabsf(v_R[0][2])),
            fmaxf(
                fmaxf(fmaxf(fabsf(v_R[1][0]), fabsf(v_R[1][1])), fabsf(v_R[1][2])),
                fmaxf(fmaxf(fabsf(v_R[2][0]), fabsf(v_R[2][1])), fabsf(v_R[2][2]))));
        if (!(vr_max > 0.0f) || !isfinite(vr_max))
            return;
        int vr_exp = 0;
        (void)frexpf(vr_max, &vr_exp);
        const mat3 uR(
            vec3(ldexpf(v_R[0][0], -vr_exp), ldexpf(v_R[0][1], -vr_exp), ldexpf(v_R[0][2], -vr_exp)),
            vec3(ldexpf(v_R[1][0], -vr_exp), ldexpf(v_R[1][1], -vr_exp), ldexpf(v_R[1][2], -vr_exp)),
            vec3(ldexpf(v_R[2][0], -vr_exp), ldexpf(v_R[2][1], -vr_exp), ldexpf(v_R[2][2], -vr_exp)));
        quat_to_rotmat_vjp_scaled(quat, uR, vr_exp, v_quat);
    }

    inline __device__ void quat_scale_to_preci_half_vjp(
        // fwd inputs
        const vec4 quat,
        const vec3 scale,
        // precompute
        const mat3 R,
        // grad outputs
        const mat3 v_M, // M is perci_half
        // grad inputs
        vec4& v_quat,
        vec3& v_scale) {
        float sx = 1.0f / scale[0], sy = 1.0f / scale[1], sz = 1.0f / scale[2];

        // M = R * S
        mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
        mat3 v_R = v_M * S;

        // grad for (quat, scale) from preci
        quat_to_rotmat_vjp(quat, v_R, v_quat);

        v_scale[0] +=
            -sx * sx *
            (R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2]);
        v_scale[1] +=
            -sy * sy *
            (R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2]);
        v_scale[2] +=
            -sz * sz *
            (R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2]);
    }

    // Cold out-of-line rescaled / FP64 quaternion VJP fallback for extreme scales,
    // near-overflow gradients, or subnormal quaternions. Kept __noinline__ and returning
    // by value so its FP64 footprint never penalizes registers or creates a caller stack frame.
    static __device__ __noinline__ vec4 quat_log_scale_to_preci_half_vjp_quat_only_slow(
        const vec4 quat,
        const vec3 scale,
        const mat3 v_M,
        const float vm_max) {
        vec4 v_quat(0.f, 0.f, 0.f, 0.f);
        if (!(scale[0] > 0.0f && isfinite(scale[0]) &&
              scale[1] > 0.0f && isfinite(scale[1]) &&
              scale[2] > 0.0f && isfinite(scale[2]))) {
            return v_quat;
        }
        int em = 0, es0 = 0, es1 = 0, es2 = 0;
        (void)frexpf(vm_max, &em);
        const float ms0 = frexpf(scale[0], &es0);
        const float ms1 = frexpf(scale[1], &es1);
        const float ms2 = frexpf(scale[2], &es2);
        const int e_min_s = min(es0, min(es1, es2));
        const int e_max_s = max(es0, max(es1, es2));
        const int vr_exp = em - e_min_s;
        if ((e_max_s - e_min_s) <= 32 && vr_exp <= 100) {
            auto scale_col = [&](const vec3& col, const float ms, const int es) -> vec3 {
                const float inv_ms = 1.0f / ms;
                const int shift = (e_min_s - es) - em;
                return vec3(
                    ldexpf(col[0], shift) * inv_ms,
                    ldexpf(col[1], shift) * inv_ms,
                    ldexpf(col[2], shift) * inv_ms);
            };
            const mat3 uR(
                scale_col(v_M[0], ms0, es0),
                scale_col(v_M[1], ms1, es1),
                scale_col(v_M[2], ms2, es2));
            quat_to_rotmat_vjp_scaled(quat, uR, vr_exp, v_quat);
        } else {
            // High-exponent-spread or near-overflow path: decode IEEE-754 quaternion bits directly
            // into double precision (FTZ-proof for subnormals) and evaluate the 9-entry linear VJP.
            const uint32_t u0 = __float_as_uint(quat[0]);
            const uint32_t u1 = __float_as_uint(quat[1]);
            const uint32_t u2 = __float_as_uint(quat[2]);
            const uint32_t u3 = __float_as_uint(quat[3]);
            if ((u0 & 0x7fffffffu) < 0x7f800000u && (u1 & 0x7fffffffu) < 0x7f800000u &&
                (u2 & 0x7fffffffu) < 0x7f800000u && (u3 & 0x7fffffffu) < 0x7f800000u) {
                const double qw = decode_exact_f64(u0);
                const double qx = decode_exact_f64(u1);
                const double qy = decode_exact_f64(u2);
                const double qz = decode_exact_f64(u3);
                const double q_norm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                if (q_norm > 0.0 && isfinite(q_norm)) {
                    const double inv_q = 1.0 / q_norm;
                    const double w = qw * inv_q, x = qx * inv_q, y = qy * inv_q, z = qz * inv_q;
                    const double inv_s0 = 1.0 / static_cast<double>(scale[0]);
                    const double inv_s1 = 1.0 / static_cast<double>(scale[1]);
                    const double inv_s2 = 1.0 / static_cast<double>(scale[2]);
                    const double r00 = static_cast<double>(v_M[0][0]) * inv_s0;
                    const double r01 = static_cast<double>(v_M[0][1]) * inv_s0;
                    const double r02 = static_cast<double>(v_M[0][2]) * inv_s0;
                    const double r10 = static_cast<double>(v_M[1][0]) * inv_s1;
                    const double r11 = static_cast<double>(v_M[1][1]) * inv_s1;
                    const double r12 = static_cast<double>(v_M[1][2]) * inv_s1;
                    const double r20 = static_cast<double>(v_M[2][0]) * inv_s2;
                    const double r21 = static_cast<double>(v_M[2][1]) * inv_s2;
                    const double r22 = static_cast<double>(v_M[2][2]) * inv_s2;

                    const double vq0 = 2.0 * (x * (r12 - r21) + y * (r20 - r02) + z * (r01 - r10));
                    const double vq1 = 2.0 * (-2.0 * x * (r11 + r22) + y * (r01 + r10) +
                                              z * (r02 + r20) + w * (r12 - r21));
                    const double vq2 = 2.0 * (x * (r01 + r10) - 2.0 * y * (r00 + r22) +
                                              z * (r12 + r21) + w * (r20 - r02));
                    const double vq3 = 2.0 * (x * (r02 + r20) + y * (r12 + r21) -
                                              2.0 * z * (r00 + r11) + w * (r01 - r10));
                    const double proj = vq0 * w + vq1 * x + vq2 * y + vq3 * z;
                    const float dq0 = static_cast<float>((vq0 - proj * w) * inv_q);
                    const float dq1 = static_cast<float>((vq1 - proj * x) * inv_q);
                    const float dq2 = static_cast<float>((vq2 - proj * y) * inv_q);
                    const float dq3 = static_cast<float>((vq3 - proj * z) * inv_q);
                    if (isfinite(dq0) && isfinite(dq1) && isfinite(dq2) && isfinite(dq3)) {
                        v_quat[0] += dq0;
                        v_quat[1] += dq1;
                        v_quat[2] += dq2;
                        v_quat[3] += dq3;
                    }
                }
            }
        }
        return v_quat;
    }

    // Quaternion half of the VJP for M^T = S * R^T. Linear in v_M, so it may run once on a sum
    // over pixels. Normal-range inputs run a direct FP32 path; extreme scales/magnitudes fall
    // back to the out-of-line rescaled/FP64 implementation.
    inline __device__ void quat_log_scale_to_preci_half_vjp_quat_only(
        const vec4 quat,
        const vec3 scale,
        const mat3 v_M,
        vec4& v_quat) {
        const float vm_max = fmaxf(
            fmaxf(fmaxf(fabsf(v_M[0][0]), fabsf(v_M[0][1])), fabsf(v_M[0][2])),
            fmaxf(
                fmaxf(fmaxf(fabsf(v_M[1][0]), fabsf(v_M[1][1])), fabsf(v_M[1][2])),
                fmaxf(fmaxf(fabsf(v_M[2][0]), fabsf(v_M[2][1])), fabsf(v_M[2][2]))));
        if (!(vm_max > 0.0f) || !isfinite(vm_max)) {
            return;
        }
        const float q_sq = glm::dot(quat, quat);
        if (scale[0] >= 1e-7f && scale[0] <= 1e7f &&
            scale[1] >= 1e-7f && scale[1] <= 1e7f &&
            scale[2] >= 1e-7f && scale[2] <= 1e7f &&
            vm_max >= 1e-18f && vm_max <= 1e18f &&
            q_sq >= 1e-12f && q_sq <= 1e12f) {
            const float inv_q = rsqrtf(q_sq);
            const float w = quat[0] * inv_q;
            const float x = quat[1] * inv_q;
            const float y = quat[2] * inv_q;
            const float z = quat[3] * inv_q;

            const float inv_s0 = 1.0f / scale[0];
            const float inv_s1 = 1.0f / scale[1];
            const float inv_s2 = 1.0f / scale[2];
            const float r00 = v_M[0][0] * inv_s0, r01 = v_M[0][1] * inv_s0, r02 = v_M[0][2] * inv_s0;
            const float r10 = v_M[1][0] * inv_s1, r11 = v_M[1][1] * inv_s1, r12 = v_M[1][2] * inv_s1;
            const float r20 = v_M[2][0] * inv_s2, r21 = v_M[2][1] * inv_s2, r22 = v_M[2][2] * inv_s2;

            const float vq0 = 2.f * (x * (r12 - r21) + y * (r20 - r02) + z * (r01 - r10));
            const float vq1 = 2.f * (-2.f * x * (r11 + r22) + y * (r01 + r10) +
                                     z * (r02 + r20) + w * (r12 - r21));
            const float vq2 = 2.f * (x * (r01 + r10) - 2.f * y * (r00 + r22) +
                                     z * (r12 + r21) + w * (r20 - r02));
            const float vq3 = 2.f * (x * (r02 + r20) + y * (r12 + r21) -
                                     2.f * z * (r00 + r11) + w * (r01 - r10));
            const float proj = vq0 * w + vq1 * x + vq2 * y + vq3 * z;
            const vec4 dq(
                (vq0 - proj * w) * inv_q,
                (vq1 - proj * x) * inv_q,
                (vq2 - proj * y) * inv_q,
                (vq3 - proj * z) * inv_q);
            if (isfinite(dq[0]) && isfinite(dq[1]) && isfinite(dq[2]) && isfinite(dq[3])) {
                v_quat += dq;
            }
            return;
        }
        v_quat += quat_log_scale_to_preci_half_vjp_quat_only_slow(quat, scale, v_M, vm_max);
    }

    // Direct log-scale VJP: avoids squaring 1/scale. Non-finite components are dropped.
    inline __device__ void accumulate_log_scale_vjp(
        const vec3 v_gro,
        const vec3 gro,
        const vec3 v_grd,
        const vec3 grd,
        vec3& v_log_scale) {
        const vec3 d_log = -(v_gro * gro + v_grd * grd);
        if (isfinite(d_log.x))
            v_log_scale.x += d_log.x;
        if (isfinite(d_log.y))
            v_log_scale.y += d_log.y;
        if (isfinite(d_log.z))
            v_log_scale.z += d_log.z;
    }

    inline __device__ void quat_log_scale_to_preci_half_vjp(
        const vec4 quat,
        const vec3 scale,
        const mat3 v_M,
        const vec3 v_gro,
        const vec3 gro,
        const vec3 v_grd,
        const vec3 grd,
        vec4& v_quat,
        vec3& v_log_scale) {
        quat_log_scale_to_preci_half_vjp_quat_only(quat, scale, v_M, v_quat);
        accumulate_log_scale_vjp(v_gro, gro, v_grd, grd, v_log_scale);
    }

    ///////////////////////////////
    // Misc
    ///////////////////////////////

    inline __device__ void
    inverse_vjp(const mat2 Minv, const mat2 v_Minv, mat2& v_M) {
        // P = M^-1
        // df/dM = -P * df/dP * P
        v_M += -Minv * v_Minv * Minv;
    }

    inline __device__ float
    add_blur(const float eps2d, mat2& covar, float& compensation) {
        float det_orig = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
        covar[0][0] += eps2d;
        covar[1][1] += eps2d;
        float det_blur = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
        compensation = sqrt(max(0.f, det_orig / det_blur));
        return det_blur;
    }

    inline __device__ vec3 safe_normalize(vec3 v) {
        const float m = fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z)));
        if (!(m > 0.0f) || !isfinite(m))
            return vec3(0.0f);
        const float s = safe_rescale_factor(m);
        const float inv_ms = 1.0f / (m * s);
        const vec3 u = (v * s) * inv_ms;
        const float l = glm::dot(u, u);
        return l > 0.0f ? (u * rsqrtf(l)) : vec3(0.0f);
    }

    inline __device__ vec3 safe_normalize_bw(const vec3& v, const vec3& d_out) {
        const float m = fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z)));
        if (!(m > 0.0f) || !isfinite(m))
            return d_out;
        const float s = safe_rescale_factor(m);
        const float inv_ms = 1.0f / (m * s);
        const vec3 u = (v * s) * inv_ms;
        const float l = glm::dot(u, u);
        if (!(l > 0.0f))
            return d_out;
        const float il = rsqrtf(l);
        const vec3 vn = u * il;
        const vec3 proj = d_out - vn * glm::dot(d_out, vn);
        return ((proj * il) * s) * inv_ms;
    }

    // Zero-MUFU normalization backward reusing (vn = v * inv_len, inv_len = rsqrt(dot(v, v)))
    // from the normal-range forward/backward evaluation.
    inline __device__ vec3 safe_normalize_bw_fast(
        const vec3& vn,
        const float inv_len,
        const vec3& d_out) {
        return (d_out - vn * glm::dot(d_out, vn)) * inv_len;
    }

    // Conservative 4-bit 8x8 quadrant overlap mask for a 16x16 CTA at [bx0, bx0+16) x [by0, by0+16)
    // using certified means2d +- radii. Bit (qy*2 + qx) corresponds to quadrant [bx0+qx*8, by0+qy*8].
    // Returns 0 when the splat misses the entire 16x16 CTA; returns 0x0f when metadata is absent.
    inline __device__ uint8_t compute_quad_mask_16x16(
        const float* __restrict__ means2d,
        const int32_t* __restrict__ radii,
        const int32_t g,
        const float bx0,
        const float by0) {
        if (means2d == nullptr || radii == nullptr) {
            return 0x0fu;
        }
        const size_t base = static_cast<size_t>(g) * 2u;
        const float mx = means2d[base];
        const float my = means2d[base + 1u];
        const int32_t rxi = radii[base];
        const int32_t ryi = radii[base + 1u];
        if (!isfinite(mx) || !isfinite(my) || rxi <= 0 || ryi <= 0) {
            return 0x0fu;
        }
        const float rx = static_cast<float>(rxi);
        const float ry = static_cast<float>(ryi);
        const float lo_x = mx - rx;
        const float hi_x = mx + rx;
        const float lo_y = my - ry;
        const float hi_y = my + ry;
        const bool left = (hi_x >= bx0) && (lo_x <= bx0 + 8.0f);
        const bool right = (hi_x >= bx0 + 8.0f) && (lo_x <= bx0 + 16.0f);
        const bool top = (hi_y >= by0) && (lo_y <= by0 + 8.0f);
        const bool bottom = (hi_y >= by0 + 8.0f) && (lo_y <= by0 + 16.0f);
        const uint8_t x_mask = (left ? 1u : 0u) | (right ? 2u : 0u);
        const uint8_t y_mask = (top ? 0x03u : 0u) | (bottom ? 0x0cu : 0u);
        return static_cast<uint8_t>((x_mask | (x_mask << 2)) & y_mask);
    }

    // Conservative 8-bit row-pair overlap mask for a 256-thread 16x16 CTA (warp w covers rows
    // [by0 + 2*w, by0 + 2*w + 2)). Returns 0 when the splat misses the CTA; 0xff if unguided.
    inline __device__ uint8_t compute_rowpair_mask_16x16(
        const float* __restrict__ means2d,
        const int32_t* __restrict__ radii,
        const int32_t g,
        const float bx0,
        const float by0,
        const float block_tile_f) {
        if (means2d == nullptr || radii == nullptr) {
            return 0xffu;
        }
        const size_t base = static_cast<size_t>(g) * 2u;
        const float mx = means2d[base];
        const float my = means2d[base + 1u];
        const int32_t rxi = radii[base];
        const int32_t ryi = radii[base + 1u];
        if (!isfinite(mx) || !isfinite(my) || rxi <= 0 || ryi <= 0) {
            return 0xffu;
        }
        const float rx = static_cast<float>(rxi);
        const float ry = static_cast<float>(ryi);
        if ((mx + rx) < bx0 || (mx - rx) > bx0 + block_tile_f ||
            (my + ry) < by0 || (my - ry) > by0 + block_tile_f) {
            return 0u;
        }
        if (block_tile_f != 16.0f) {
            return 0xffu;
        }
        const float lo_y = my - ry;
        const float hi_y = my + ry;
        uint8_t mask = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float wy0 = by0 + static_cast<float>(w * 2u);
            if (hi_y >= wy0 && lo_y <= wy0 + 2.0f) {
                mask |= static_cast<uint8_t>(1u << w);
            }
        }
        return mask;
    }

    inline __device__ float3 load_float3(const float* p) {
        return *reinterpret_cast<const float3*>(p);
    }

    inline __device__ float4 load_float4(const float* p) {
        return *reinterpret_cast<const float4*>(p);
    }

    // MaxDynamicSharedMemorySize is a ceiling: set it once per kernel
    // instantiation when a launch needs more than the last recorded size.
    // Instantiations share a function type, so the record is keyed by address.
    // Failure throws so the caller cannot silently skip rendering.
    template <typename Kernel>
    inline void set_kernel_max_dynamic_smem(Kernel kernel, const int smem, const char* what) {
        static std::mutex mutex;
        static std::unordered_map<Kernel, int> max_set_by_kernel;
        const std::lock_guard<std::mutex> lock(mutex);
        int& max_set = max_set_by_kernel[kernel];
        if (smem <= max_set) {
            return;
        }
        const auto err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        lfs::core::ensure_cuda_success(
            err,
            "cudaFuncSetAttribute(dynamic shared memory)",
            lfs::core::detail::format_cuda_safe("{} requested_bytes={}", what, smem),
            LFS_SOURCE_SITE_CURRENT());
        max_set = smem;
    }

} // namespace gsplat_lfs