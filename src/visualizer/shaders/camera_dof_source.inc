/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

R"LFS_DOFSOURCE(
import lfs;

struct Params {
    [LfsParam(0.01, 100000, 5)] float focus_distance;
    [LfsParam(0, 100, 0.029)] float pupil_radius;
    [LfsParam(0.01, 8, 1)] float resolution_scale;
};

float3 rotate(float3 v, float4 q) {
    float3 t = 2.0 * cross(q.yzw, v);
    return v + q.x * t + cross(q.yzw, t);
}

float4 quaternion_product(float4 a, float4 b) {
    return float4(a.x * b.x - dot(a.yzw, b.yzw),
                  a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw));
}

float4 basis_quaternion(float3 x, float3 y, float3 z) {
    float trace = x.x + y.y + z.z;
    if (trace > 0.0) {
        float s = 2.0 * sqrt(1.0 + trace);
        return float4(0.25 * s, (y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s);
    }
    if (x.x > y.y && x.x > z.z) {
        float s = 2.0 * sqrt(1.0 + x.x - y.y - z.z);
        return float4((y.z - z.y) / s, 0.25 * s, (x.y + y.x) / s, (x.z + z.x) / s);
    }
    if (y.y > z.z) {
        float s = 2.0 * sqrt(1.0 + y.y - x.x - z.z);
        return float4((z.x - x.z) / s, (x.y + y.x) / s, 0.25 * s, (y.z + z.y) / s);
    }
    float s = 2.0 * sqrt(1.0 + z.z - x.x - y.y);
    return float4((x.y - y.x) / s, (x.z + z.x) / s, (y.z + z.y) / s, 0.25 * s);
}

void jacobi(inout float3x3 a, inout float3x3 axes, int p, int q, int k) {
    float apq = a[p][q];
    if (abs(apq) <= 1e-6 * max(a[p][p], a[q][q]))
        return;
    float tau = 0.5 * (a[q][q] - a[p][p]) / apq;
    float t = (tau < 0.0 ? -1.0 : 1.0) / (abs(tau) + sqrt(1.0 + tau * tau));
    float c = rsqrt(1.0 + t * t);
    float s = t * c;
    a[p][p] -= t * apq;
    a[q][q] += t * apq;
    a[p][q] = 0.0;
    a[q][p] = 0.0;
    float kp = a[k][p];
    float kq = a[k][q];
    a[k][p] = a[p][k] = c * kp - s * kq;
    a[k][q] = a[q][k] = s * kp + c * kq;
    float3 old = axes[p];
    axes[p] = c * old - s * axes[q];
    axes[q] = s * old + c * axes[q];
}

LfsElement effect(LfsElement e, LfsContext ctx, Params p) {
    float3 view = mul(ctx.worldToView, float4(e.position, 1.0)).xyz;
    float z = abs(view.z);
    if (z <= 0.0001 || p.pupil_radius <= 0.0)
        return e;

    // The normalized Gaussian minimizing squared error to a uniform
    // circular aperture has sigma = radius / sqrt(2 * log(4)).
    const float disk_sigma = 0.6005612;
    float sigma = disk_sigma * p.pupil_radius * abs(1.0 - z / p.focus_distance);
    // Keep the budget in output pixels when rendering a supersampled still.
    float radius_px = clamp(0.035 * float(ctx.imageSize.y) / p.resolution_scale, 8.0, 64.0) * p.resolution_scale;
    sigma = min(sigma, 0.5 * radius_px * z / max(ctx.cameraIntrinsics.y, 1.0));
    if (sigma <= 0.0)
        return e;

    float4 q = normalize(e.rotation);
    float3x3 transform = (float3x3)ctx.objectToWorld;
    float3 ax = mul(transform, rotate(float3(1, 0, 0), q));
    float3 ay = mul(transform, rotate(float3(0, 1, 0), q));
    float3 az = mul(transform, rotate(float3(0, 0, 1), q));
    float3 dx = cross(ay, az);
    float3 dy = cross(az, ax);
    float3 dz = cross(ax, ay);
    float det = dot(ax, dx);
    if (abs(det) <= 1e-6 * length(ax) * length(ay) * length(az) || det == 0.0)
        return e;

    float3 normal = ctx.worldToView[2].xyz;
    // The lens is in a plane normal to the optical axis, not the splat ray.
    float3 x = cross(dx, normal) * (sigma / det);
    float3 y = cross(dy, normal) * (sigma / det);
    float3 w = cross(dz, normal) * (sigma / det);
    float xy = dot(x, y), xz = dot(x, w), yz = dot(y, w);
    float3x3 covariance = float3x3(
        e.scale.x * e.scale.x + dot(x, x), xy, xz,
        xy, e.scale.y * e.scale.y + dot(y, y), yz,
        xz, yz, e.scale.z * e.scale.z + dot(w, w));
    float3x3 axes = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    [unroll]
    for (int i = 0; i < 3; ++i) {
        jacobi(covariance, axes, 0, 1, 2);
        jacobi(covariance, axes, 0, 2, 1);
        jacobi(covariance, axes, 1, 2, 0);
    }

    float3 vx = ctx.worldToView[0].xyz - (view.x / view.z) * normal;
    float3 vy = ctx.worldToView[1].xyz - (view.y / view.z) * normal;
    float3 u = float3(dot(vx, ax), dot(vx, ay), dot(vx, az)) * e.scale;
    float3 v = float3(dot(vy, ax), dot(vy, ay), dot(vy, az)) * e.scale;
    float3 bivector = cross(u, v);
    float area2 = dot(bivector, bivector);
    float variance = sigma * sigma;
    float new_area2 = area2 + variance * (dot(u, u) + dot(v, v) + variance);
    e.opacity *= sqrt(area2 / new_area2);
    e.scale = sqrt(max(float3(covariance[0][0], covariance[1][1], covariance[2][2]), 1e-20));
    e.rotation = normalize(quaternion_product(q, basis_quaternion(axes[0], axes[1], axes[2])));
    return e;
}
)LFS_DOFSOURCE"
