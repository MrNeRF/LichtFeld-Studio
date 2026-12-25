/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/device/portability.cuh"

#include <cfloat>
#include <cmath>

// Per-pixel math of the dense prediction post-processing, shared by the CUDA kernels and the host pass
// that serves the backends without dedicated kernels.
namespace lfs::core::nn::dense_map {

    struct Vec3 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
    };

    LFS_HOST_DEVICE inline bool finite(const float value) {
        return fabsf(value) <= FLT_MAX;
    }

    struct DepthView {
        const float* depth = nullptr;
        const float* mask = nullptr; // optional; values below 0.5 are invalid
        int height = 0;
        int width = 0;
        float inv_fx = 0.0f;
        float inv_fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;

        LFS_HOST_DEVICE bool valid(const int x, const int y, float& z) const {
            if (x < 0 || y < 0 || x >= width || y >= height)
                return false;
            const long long index = static_cast<long long>(y) * width + x;
            const float value = depth[index];
            if (!finite(value) || !(value > 0.0f))
                return false;
            if (mask != nullptr && (!finite(mask[index]) || mask[index] < 0.5f))
                return false;
            z = value;
            return true;
        }

        LFS_HOST_DEVICE Vec3 unproject(const int x, const int y, const float z) const {
            return {(static_cast<float>(x) + 0.5f - cx) * inv_fx * z,
                    (static_cast<float>(y) + 0.5f - cy) * inv_fy * z, z};
        }
    };

    LFS_HOST_DEVICE inline Vec3 difference(const Vec3& a, const Vec3& b) {
        return {a.x - b.x, a.y - b.y, a.z - b.z};
    }

    // Edge-aware tangent along (dx, dy): the central difference when both neighbors lie on the surface, else the
    // one-sided difference toward the closer neighbor.
    LFS_HOST_DEVICE inline bool tangent(const DepthView& view, const int x, const int y, const int dx, const int dy,
                                        const Vec3& center, const float max_edge, const float fallback_edge,
                                        Vec3& out) {
        float z_before = 0.0f, z_after = 0.0f;
        const bool before = view.valid(x - dx, y - dy, z_before);
        const bool after = view.valid(x + dx, y + dy, z_after);
        const float step_before = before ? fabsf(z_before - center.z) : FLT_MAX;
        const float step_after = after ? fabsf(z_after - center.z) : FLT_MAX;
        if (before && after && step_before <= max_edge && step_after <= max_edge) {
            out = difference(view.unproject(x + dx, y + dy, z_after), view.unproject(x - dx, y - dy, z_before));
            return true;
        }
        if (before && step_before <= step_after && step_before <= fallback_edge) {
            out = difference(center, view.unproject(x - dx, y - dy, z_before));
            return true;
        }
        if (after && step_after <= fallback_edge) {
            out = difference(view.unproject(x + dx, y + dy, z_after), center);
            return true;
        }
        return false;
    }

    // Camera-facing OpenCV unit normal, or zero where the depth is invalid or discontinuous.
    LFS_HOST_DEVICE inline Vec3 normal_at(const DepthView& view, const int x, const int y,
                                          const float edge_rel_thresh) {
        float z = 0.0f;
        if (!view.valid(x, y, z))
            return {};
        const Vec3 center = view.unproject(x, y, z);
        const float max_edge = fmaxf(edge_rel_thresh, 1e-4f) * z;
        const float fallback_edge = 0.25f * z;
        Vec3 tx, ty;
        if (!tangent(view, x, y, 1, 0, center, max_edge, fallback_edge, tx) ||
            !tangent(view, x, y, 0, 1, center, max_edge, fallback_edge, ty))
            return {};
        // +X right, +Y down, +Z forward: cross(ty, tx) points toward -Z.
        Vec3 n{ty.y * tx.z - ty.z * tx.y, ty.z * tx.x - ty.x * tx.z, ty.x * tx.y - ty.y * tx.x};
        const float length_squared = n.x * n.x + n.y * n.y + n.z * n.z;
        if (!finite(length_squared) || length_squared < 1e-24f)
            return {};
#if defined(__CUDA_ARCH__)
        float scale = rsqrtf(length_squared);
#else
        float scale = 1.0f / sqrtf(length_squared);
#endif
        n = {n.x * scale, n.y * scale, n.z * scale};
        if (n.x * center.x + n.y * center.y + n.z * center.z > 0.0f)
            n = {-n.x, -n.y, -n.z};
        return n;
    }

    // Mask value attenuated from 1 to 0 as the largest relative step to a 4-neighbor goes from rel_lo to rel_hi.
    LFS_HOST_DEVICE inline float suppressed_mask_at(const float* depth, const float* mask, const int height,
                                                    const int width, const int x, const int y, const float rel_lo,
                                                    const float rel_hi) {
        const long long index = static_cast<long long>(y) * width + x;
        const float m = mask[index];
        const float center = depth[index];
        if (!finite(m) || m <= 0.0f || !finite(center) || !(center > 0.0f))
            return 0.0f;
        float max_rel = 0.0f;
        const auto check = [&](const long long neighbor) {
            const float z = depth[neighbor];
            if (finite(z) && z > 0.0f)
                max_rel = fmaxf(max_rel, fabsf(z - center) / fmaxf(fminf(center, z), 1e-6f));
        };
        if (x > 0)
            check(index - 1);
        if (x + 1 < width)
            check(index + 1);
        if (y > 0)
            check(index - width);
        if (y + 1 < height)
            check(index + width);
        if (!(max_rel > rel_lo))
            return m;
        return m * fmaxf(0.0f, (rel_hi - max_rel) / fmaxf(rel_hi - rel_lo, 1e-6f));
    }

    struct UpsampledRay {
        float tangent[2] = {0.0f, 0.0f};
        Vec3 ray{0.0f, 0.0f, 1.0f};
    };

    // One output pixel of the 3x3 convex upsampling of [2, lh, lw] tangent coordinates with
    // [9 * up * up, lh, lw] logits, mapped to the unit sphere by the exponential map at (0, 0, 1).
    LFS_HOST_DEVICE inline UpsampledRay convex_upsample_at(const float* tangent_low, const float* weight_logits,
                                                           const int lh, const int lw, const int up_factor,
                                                           const int ox, const int oy) {
        const int lx = ox / up_factor;
        const int ly = oy / up_factor;
        const int sub = (oy - ly * up_factor) * up_factor + (ox - lx * up_factor);
        const long long plane = static_cast<long long>(lh) * lw;
        const long long low_index = static_cast<long long>(ly) * lw + lx;

        float weights[9];
        float largest = -FLT_MAX;
        for (int k = 0; k < 9; ++k) {
            weights[k] = weight_logits[(static_cast<long long>(k) * up_factor * up_factor + sub) * plane + low_index];
            largest = fmaxf(largest, weights[k]);
        }
        float total = 0.0f;
        for (int k = 0; k < 9; ++k) {
            weights[k] = expf(weights[k] - largest);
            total += weights[k];
        }
        const float inverse_total = 1.0f / fmaxf(total, 1e-20f);

        UpsampledRay out;
        float t0 = 0.0f;
        float t1 = 0.0f;
        for (int k = 0; k < 9; ++k) {
            const int sy = ly + k / 3 - 1;
            const int sx = lx + k % 3 - 1;
            if (sy < 0 || sy >= lh || sx < 0 || sx >= lw)
                continue;
            const float weight = weights[k] * inverse_total;
            const long long source = static_cast<long long>(sy) * lw + sx;
            t0 += weight * tangent_low[source];
            t1 += weight * tangent_low[plane + source];
        }
        out.tangent[0] = t0;
        out.tangent[1] = t1;
        const float theta = hypotf(t0, t1);
        if (theta > 1.1920929e-7f) {
            const float scale = sinf(theta) / theta;
            out.ray = {scale * t0, scale * t1, cosf(theta)};
        } else {
            out.ray = {t0, t1, 1.0f};
        }
        return out;
    }

} // namespace lfs::core::nn::dense_map
