// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "core/cuda/undistort/distortion_model.cuh"
#include "core/tensor_image.hpp"
#include <cfloat>

namespace lfs::training::parent {
    using core::UndistortParams;

    __host__ __device__ inline bool periodic(const UndistortParams& p) {
        return p.model_type == core::CameraModelType::EQUIRECTANGULAR;
    }

    __host__ __device__ inline float3 ray(const UndistortParams& p, float x, float y) {
        const float u = (x - p.dst_cx) / p.dst_fx, v = (y - p.dst_cy) / p.dst_fy;
        const auto* r = p.view_rotation;
        return {r[0] * u + r[1] * v + r[2], r[3] * u + r[4] * v + r[5], r[6] * u + r[7] * v + r[8]};
    }

    __host__ __device__ inline float project(const UndistortParams& p, float3 d, float2& pixel) {
        const auto* r = p.view_rotation;
        const float z = r[2] * d.x + r[5] * d.y + r[8] * d.z;
        if (z > 0 && z <= FLT_MAX) {
            pixel = {p.dst_cx + p.dst_fx * (r[0] * d.x + r[3] * d.y + r[6] * d.z) / z,
                     p.dst_cy + p.dst_fy * (r[1] * d.x + r[4] * d.y + r[7] * d.z) / z};
        } else {
            pixel = {FLT_MAX, FLT_MAX};
        }
        return z;
    }

    __host__ __device__ inline bool projection_in_chart(
        const UndistortParams& lens, const float z, const float2 pixel) {
        return z > 0 && z <= FLT_MAX &&
               pixel.x >= 0 && pixel.x < lens.dst_width &&
               pixel.y >= 0 && pixel.y < lens.dst_height;
    }

    // Round trips through two chart intrinsics perturb equal depths by a
    // few float ulps. Keep the first chart for such ties on both paths.
    __host__ __device__ inline bool dominates(float z, float previous) {
        return z > previous * (1.f + 8 * FLT_EPSILON);
    }

    __host__ __device__ inline float chart_support(const UndistortParams& lens, float2 pixel, float cosine) {
        const float margin = fminf(fminf(pixel.x, lens.dst_width - pixel.x),
                                   fminf(pixel.y, lens.dst_height - pixel.y));
        const float context = fminf(10.f, .04f * fminf(lens.dst_fx, lens.dst_fy));
        const float t = fminf(1.f, fmaxf(0.f, (margin - context) * .2f));
        const float z2 = cosine * cosine;
        const float z4 = z2 * z2;
        return t * t * (3 - 2 * t) * (z4 * z4);
    }

    // Reserve up to ten pixels of filter context. Fade in over the next
    // five and normalize across covering charts at the same direction.
    // For small charts without enough overlap use the dominant projection.
    __host__ __device__ inline float ownership(const UndistortParams* lenses, int count, int face, float3 direction) {
        // Normalize before exponentiation to avoid dependence on ray length.
        const float inv_norm = 1.f / sqrtf(direction.x * direction.x + direction.y * direction.y + direction.z * direction.z);
        int best = -1;
        float depth = 0, mass = 0, weight = 0;
        for (int j = 0; j < count; ++j) {
            const auto& p = lenses[j];
            float2 q;
            const float z = project(p, direction, q);
            if (!projection_in_chart(p, z, q))
                continue;
            if (dominates(z, depth)) {
                best = j;
                depth = z;
            }
            // Bias toward the maximum-depth chart used for evaluation.
            const float support = chart_support(p, q, z * inv_norm);
            mass += support;
            if (j == face)
                weight = support;
        }
        return mass > 0 ? weight / mass : float(best == face);
    }

    struct Jacobian {
        float xx, xy, yx, yy;
        __host__ __device__ float determinant() const { return xx * yy - xy * yx; }
    };

    // Derivative in the angular plane, including tangential and prism terms.
    __host__ __device__ inline Jacobian jacobian(const UndistortParams& p, float u, float v) {
        Jacobian j;
        core::detail::thin_prism_fisheye_jacobian(p.distortion, u, v, j.xx, j.xy, j.yx, j.yy);
        return j;
    }

    // Angular plane area per steradian is theta / sin(theta). The sensor
    // determinant converts that plane area to calibrated source pixels.
    __host__ __device__ inline float density(const UndistortParams& p, float3 d, float limit) {
        if (periodic(p))
            return 1.f;
        const float r = hypotf(d.x, d.y);
        const float theta = atan2f(r, d.z);
        if (!(theta < limit))
            return 0.f;
        const float scale = r > 0 ? theta / r : 0.f;
        const float det = jacobian(p, d.x * scale, d.y * scale).determinant();
        return fmaxf(0.f, det) * p.src_fx * p.src_fy * (r > 0 ? scale * hypotf(r, d.z) : 1.f);
    }

    // The lens unproject inverts at (u, v) and its Jacobian; true on the
    // unfolded branch. Forced inline so its callers keep the lens parameters
    // out of local memory.
    __host__ __device__ __forceinline__ bool lens_at(const UndistortParams& p, const bool perspective, const float u,
                                                     const float v, float& f, float& g, Jacobian& j) {
        if (perspective) {
            const bool unfolded = core::detail::opencv_lens(p.distortion, u, v, f, g, j.xx, j.xy, j.yy);
            j.yx = j.xy;
            return unfolded;
        }
        j = jacobian(p, u, v);
        core::detail::thin_prism_fisheye_from_theta_point(u, v, p.distortion, p.num_distortion, f, g);
        return j.determinant() > 0;
    }

    // Damped Newton on the positive-Jacobian branch. Accept only after
    // reprojection, including on the last iteration near a turning point.
    // A fisheye inverts its lens to the angular point, |(u, v)| = theta below
    // limit. A PINHOLE, its distortion packed k1..k6 p1 p2 as NativeLens, to
    // the perspective point (u, v) = (x / z, y / z), its radius below limit.
    // Either gives the unit ray.
    __host__ __device__ inline bool unproject(const UndistortParams& p, float x, float y, float limit, float3& d) {
        if (!(p.src_fx > 0 && p.src_fx <= FLT_MAX && p.src_fy > 0 && p.src_fy <= FLT_MAX))
            return false;
        const float a = (x - p.src_cx) / p.src_fx, b = (y - p.src_cy) / p.src_fy;
        if (!(a >= -FLT_MAX && a <= FLT_MAX && b >= -FLT_MAX && b <= FLT_MAX))
            return false;
        if (periodic(p)) {
            d = {sinf(a) * cosf(b), sinf(b), cosf(a) * cosf(b)};
            return true;
        }
        const bool perspective = p.model_type == core::CameraModelType::PINHOLE;
        const float scale = fminf(1.f, .9f * limit / fmaxf(hypotf(a, b), 1.e-8f));
        float u = a * scale, v = b * scale, f, g;
        Jacobian j;
        for (int i = 0; i < 12 && !lens_at(p, perspective, u, v, f, g, j); ++i) {
            u *= .5f;
            v *= .5f;
        }
        for (int i = 0; i < 32; ++i) {
            if (!lens_at(p, perspective, u, v, f, g, j))
                return false;
            const float det = j.determinant();
            f -= a;
            g -= b;
            const float error = f * f + g * g;
            if (error < 2.5e-13f) {
                if (perspective) {
                    const float n = 1.f / sqrtf(u * u + v * v + 1.f);
                    d = {u * n, v * n, n};
                    return u * u + v * v < limit * limit;
                }
                const float t = hypotf(u, v);
                const float s = t > 0 ? sinf(t) / t : 1.f;
                d = {s * u, s * v, cosf(t)};
                core::detail::project_fisheye_ray(d.x, d.y, d.z, p.model_type, p.distortion, p.num_distortion, f, g);
                return density(p, d, limit) > 0 && hypotf((f - a) * p.src_fx, (g - b) * p.src_fy) < .01f;
            }
            const float du = (j.yy * f - j.xy * g) / det, dv = (j.xx * g - j.yx * f) / det;
            float step = fminf(1.f, .5f / fmaxf(hypotf(du, dv), 1.e-8f));
            bool accepted = false;
            for (int k = 0; k < 16; ++k, step *= .5f) {
                const float m = u - step * du, n = v - step * dv;
                Jacobian jm;
                if (m * m + n * n >= limit * limit || !lens_at(p, perspective, m, n, f, g, jm))
                    continue;
                if ((f - a) * (f - a) + (g - b) * (g - b) < error) {
                    u = m;
                    v = n;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                return false;
        }
        return false;
    }
} // namespace lfs::training::parent
