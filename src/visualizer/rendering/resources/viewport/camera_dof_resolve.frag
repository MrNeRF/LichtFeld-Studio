/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#version 450
#extension GL_GOOGLE_include_directive : require
#include "camera_optics.glsl"

layout(location = 0) out vec4 FragColor;

layout(set = 1, binding = 0) uniform sampler2D near_result;
layout(set = 1, binding = 1) uniform sampler2D far_layer;
layout(set = 1, binding = 2) uniform sampler2D far_result; // a: receiver radius, 0 = empty.
layout(set = 1, binding = 3) uniform sampler2D background; // All levels.
layout(set = 1, binding = 4) uniform sampler2D tiles;

// Upsamples the far result from texels with a similar radius. a: total weight.
vec4 far_light(vec2 position, float radius) {
    vec4 sum = vec4(0.0);
    ivec2 base = ivec2(floor(position - 0.5));
    for (int i = 0; i < 4; ++i) {
        ivec2 q = base + ivec2(i & 1, i >> 1);
        if (!inside(q, level_size(1)))
            continue;
        vec4 light = texelFetch(far_result, q, 0);
        if (light.a == 0.0)
            continue;
        vec2 bilinear = 1.0 - abs(position - 0.5 - vec2(q));
        float ratio = max(light.a, 0.1) / max(radius, 0.1);
        float weight = bilinear.x * bilinear.y * texelFetch(far_layer, q, 0).a *
                       (0.01 + square(square(min(ratio, 1.0 / ratio))));
        sum += weight * vec4(light.rgb, 1.0);
    }
    return sum;
}

// Extends the background behind a near surface. Coarser levels only fill what finer ones lack.
vec3 hole_fill(vec4 fill, vec2 position, float reach) {
    for (int level = 0;; ++level) {
        float texel = float(4 << level);
        bool last = 1.5 * texel >= reach || level == textureQueryLevels(background) - 1;
        int ring = last ? 1 : 0; // The last level reads 3x3 texels, so it always covers the reach.
        vec4 found = vec4(0.0);
        for (int y = -ring; y <= ring; ++y)
            for (int x = -ring; x <= ring; ++x)
                found += read_level(background, position / texel + vec2(x, y), level, level_size(level + 2));
        fill += (1.0 - fill.a) * found / (BACKGROUND_FULL * (last ? 9.0 : 1.0));
        if (last)
            return fill.rgb / max(fill.a, 1e-12);
    }
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) - pc.origin;
    int scale = int(pc.render_scale);
    vec4 center = texelFetch(scene_color, p, 0);
    float radius = signed_radius(p);
    vec2 tile = texelFetch(tiles, p / (16 * scale), 0).xy; // Largest and minus smallest near radius around p.
    // Up to this radius the kernels are exactly one pixel.
    if (abs(radius) <= (uses_rectangle() ? 0.25 : 0.5) && tile.x == 0.0) {
        FragColor = center;
        return;
    }

    vec2 position = (vec2(p) + 0.5) / pc.render_scale;
    float share = pyramid_share(radius);
    vec4 far = share > 0.0 ? far_light(0.5 * position, radius) : vec4(0.0);
    bool far_found = far.a > 1e-6;

    // Full-resolution taps for blur radii below 3.5 px. Near sources and far receivers
    // use the share that the pyramids left, so nothing counts twice.
    bool slight_near = tile.x > 0.0 && -tile.y < 3.5;
    bool slight_far = radius >= 0.0 && (share < 1.0 || !far_found);
    vec4 near = tile.x > 0.0 ? read_level(near_result, 0.5 * position, 0, level_size(1)) : vec4(0.0);
    bool hole = radius < 0.0 && near.a < 0.999;
    vec4 near_sum = vec4(0.0);
    vec4 far_sum = vec4(0.0); // For a hole, the background next to it.
    vec4 around = vec4(0.0); // The same background, weighted evenly.
    float near_radius = 0.0;
    int reach = uses_rectangle() || hole ? 4 : 3;
    for (int y = -reach; y <= reach && (slight_near || slight_far || hole); ++y) {
        for (int x = -reach; x <= reach; ++x) {
            ivec2 q = p + scale * ivec2(x, y);
            if (!inside(q, pc.extent))
                continue;
            float r = signed_radius(q);
            float near_weight = r < 0.0 && slight_near ? (1.0 - pyramid_share(-r)) * footprint(-r, ivec2(x, y), DISK_SLIGHT) : 0.0;
            float far_weight = 0.0;
            float behind = hole ? 1.0 - smoothstep(0.25, 0.75, r / radius) : 0.0; // Clearly farther than this pixel.
            if (hole) // The closest pixels continue a texture best.
                far_weight = exp(-0.5 * float(x * x + y * y)) * behind;
            else if (r >= 0.0 && slight_far)
                far_weight = footprint(min(min(r, radius), 3.5), ivec2(x, y), DISK_SLIGHT);
            if (near_weight + far_weight <= 0.0)
                continue;
            vec4 light = vec4(srgb_to_linear(texelFetch(scene_color, q, 0).rgb), 1.0);
            near_sum += near_weight * light;
            near_radius -= near_weight * r;
            far_sum += far_weight * light;
            around += behind * light;
        }
    }
    if (near_sum.a > 0.0) {
        near_sum /= retained_mass(near_radius / near_sum.a, p, pc.extent, scale, reach, DISK_SLIGHT);
        near = under(near, near_sum);
    }

    vec3 back = vec3(0.0);
    if (hole) {
        // A line that only the closest pixels show may end behind the surface. It needs more support than
        // an even area. Both limits fade the pixels out before they leave the loop.
        vec3 closest = far_sum.rgb / max(far_sum.a, 1e-12);
        vec3 even = around.rgb / max(around.a, 1e-12);
        vec3 change = abs(closest - even) / (max(closest, even) + 0.01);
        float support = mix(0.03, 0.4, smoothstep(0.3, 0.8, max(change.r, max(change.g, change.b))));
        back = hole_fill(far_sum / max(far_sum.a, support), position, 1.2 * tile.x);
    } else if (radius >= 0.0) {
        vec3 slight = far_sum.rgb / max(far_sum.a, 1e-12);
        back = far_found ? mix(slight, far.rgb / far.a, share) : slight;
    }
    FragColor = vec4(linear_to_srgb(near.rgb + (1.0 - near.a) * back), center.a);
}
