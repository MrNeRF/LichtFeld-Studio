/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#version 450
#extension GL_GOOGLE_include_directive : require
#include "camera_optics.glsl"

layout(location = 0) out vec4 FragColor;

layout(set = 1, binding = 0) uniform sampler2D near_result;
layout(set = 1, binding = 1) uniform sampler2D far_layer;
layout(set = 1, binding = 2) uniform sampler2D far_result; // All levels (stratified premultiplied far bands; L0 RGB+radius for rect).
layout(set = 1, binding = 3) uniform sampler2D background; // All levels.
layout(set = 1, binding = 4) uniform sampler2D tiles;

// Upsamples the rectangular aperture-cell far result from texels with a similar radius.
vec4 far_light_rect(vec2 position, float radius) {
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

// Front-to-back compositing across the CoC-stratified far pyramid (finer levels are nearer).
vec4 sample_far_pyramid(vec2 position, vec4 initial) {
    vec4 acc = initial;
    int levels = textureQueryLevels(far_result);
    for (int k = 0; k < levels && acc.a < 0.9999; ++k) {
        ivec2 sz = level_size(k + 1);
        vec2 pos = position / float(2 << k);
        vec4 layer = k == 0 ? read_level(far_result, pos, 0, sz)
                            : read_level_bspline(far_result, pos, k, sz);
        acc = under(acc, layer);
    }
    return acc;
}

// Extends the background behind a near surface using continuous fractional-mip 3x3 tent gathers
// so 16x16 tile-reach transitions never pop across mip levels. Returns premultiplied linear RGBA.
vec4 hole_fill(vec4 fill, vec2 position, float reach) {
    int last_available = textureQueryLevels(background) - 1;
    float max_lod = clamp(log2(max(reach, 6.0) / 6.0), 0.0, float(last_available));
    int last = int(ceil(max_lod));
    for (int level = 0; level <= last; ++level) {
        float texel = float(4 << level);
        ivec2 size = level_size(level + 2);
        vec2 coord = position / texel;
        vec4 found = vec4(0.0);
        for (int y = -1; y <= 1; ++y) {
            float wy = y == 0 ? 0.5 : 0.25;
            for (int x = -1; x <= 1; ++x) {
                float wx = x == 0 ? 0.5 : 0.25;
                found += (wx * wy) * read_level(background, coord + vec2(x, y), level, size);
            }
        }
        float gate = (level == last && last > 0) ? clamp(max_lod - float(level) + 1.0, 0.0, 1.0) : 1.0;
        fill += (gate * (1.0 - fill.a)) * (found / BACKGROUND_FULL);
    }
    return vec4(max(fill.rgb, vec3(0.0)), clamp(fill.a, 0.0, 1.0));
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) - pc.origin;
    int scale = int(pc.render_scale);
    bool rect = uses_rectangle();
    vec4 center = texelFetch(scene_color, p, 0);
    float radius = signed_radius(p);
    vec3 tile = texelFetch(tiles, p / (16 * scale), 0).xyz; // xy: near min/max, z: slight-far flag.
    // Up to this radius the kernels are exactly one pixel.
    if (abs(radius) <= (rect ? 0.25 : 0.5) && tile.x == 0.0) {
        FragColor = center;
        return;
    }

    vec2 position = (vec2(p) + 0.5) / pc.render_scale;
    float share = pyramid_share(radius);
    vec4 far_rect = rect && share > 0.0 ? far_light_rect(0.5 * position, radius) : vec4(0.0);
    bool far_rect_found = far_rect.a > 1e-6;

    // Full-resolution taps for blur radii below 3.5 px. Near sources and far sources
    // use the share that the pyramids left, so nothing counts twice.
    bool slight_near = tile.x > 0.0 && (-tile.y < 3.5 || (radius < 0.0 && -radius < 3.5));
    bool slight_far = rect ? (radius >= 0.0 && (share < 1.0 || !far_rect_found))
                           : (radius >= 0.0 && (radius < 3.5 || tile.z > 0.0));
    vec4 near = tile.x > 0.0 ? read_level_bspline(near_result, 0.5 * position, 0, level_size(1)) : vec4(0.0);
    bool maybe_hole = radius < 0.0 && near.a < 0.999;
    vec4 near_sum = vec4(0.0);
    vec4 far_sum = vec4(0.0); // For a hole, the background next to it; otherwise slight-far light.
    vec4 around = vec4(0.0);  // The same background around a hole, weighted evenly.
    float near_radius = 0.0;
    float far_slight_radius = 0.0;
    float far_pyramid_sum = 0.0;
    bool has_transparent_sample = center.a < 0.999;
    int reach = rect || maybe_hole ? 4 : 3;
    for (int y = -reach; y <= reach && (slight_near || slight_far || maybe_hole); ++y) {
        for (int x = -reach; x <= reach; ++x) {
            ivec2 q = p + scale * ivec2(x, y);
            if (!inside(q, pc.extent))
                continue;
            float r = signed_radius(q);
            float near_weight = r < 0.0 && slight_near ? (1.0 - pyramid_share(-r)) * footprint(-r, ivec2(x, y), DISK_SLIGHT) : 0.0;
            float far_weight = 0.0;
            float behind = maybe_hole ? 1.0 - smoothstep(0.25, 0.75, r / radius) : 0.0; // Clearly farther than this pixel.
            float eff_r = 0.0;
            if (maybe_hole) { // The closest pixels continue a texture best.
                far_weight = exp(-0.5 * float(x * x + y * y)) * behind;
            } else if (r >= 0.0 && slight_far) {
                eff_r = min(min(r, radius), 3.5);
                far_weight = (rect ? 1.0 : (1.0 - pyramid_share(r))) * footprint(eff_r, ivec2(x, y), DISK_SLIGHT);
            }
            if (near_weight + far_weight <= 0.0)
                continue;
            vec4 light = read_scene_premul_linear(q);
            if (light.a < 0.999)
                has_transparent_sample = true;
            near_sum += near_weight * light;
            near_radius -= (near_weight * light.a) * r;
            far_sum += far_weight * light;
            if (maybe_hole) {
                far_pyramid_sum += (far_weight * light.a) * pyramid_share(max(r, 0.0));
            } else if (r >= 0.0 && slight_far) {
                far_slight_radius += (far_weight * light.a) * eff_r;
            }
            around += behind * light;
        }
    }
    if (near_sum.a > 0.0) {
        near_sum /= retained_mass(near_radius / near_sum.a, p, pc.extent, scale, reach, DISK_SLIGHT);
        near = under(near, near_sum);
    }

    // Re-evaluate hole status after slight-near compositing so sharp or slight-near
    // surfaces that reach full coverage never enter hole_fill.
    bool hole = radius < 0.0 && near.a < 0.999;
    vec4 back_rgba = vec4(0.0);
    if (hole) {
        // A line that only the closest pixels show may end behind the surface. It needs more support than
        // an even area. Both limits fade the pixels out before they leave the loop.
        vec3 closest = far_sum.rgb / max(far_sum.a, 1e-12);
        vec3 even = around.rgb / max(around.a, 1e-12);
        vec3 change = abs(closest - even) / (max(closest, even) + 0.01);
        float support = mix(0.03, 0.4, smoothstep(0.3, 0.8, max(change.r, max(change.g, change.b))));
        vec4 filled = hole_fill(far_sum / max(far_sum.a, support), position, 1.2 * tile.x);
        if (!has_transparent_sample && filled.a > 1e-6)
            filled = vec4(filled.rgb / filled.a, 1.0);
        if (!rect) {
            // Continue blurred far bokeh behind out-of-focus foreground objects only when the
            // occluded background is actually in the far pyramid (never smearing distant sky over sharp walls).
            vec4 far_bg = sample_far_pyramid(position, vec4(0.0));
            vec4 far_bg_norm = (!has_transparent_sample && far_bg.a > 1e-6)
                                   ? vec4(far_bg.rgb / far_bg.a, 1.0)
                                   : vec4(far_bg.rgb, clamp(far_bg.a, 0.0, 1.0));
            float far_bg_blend = far_sum.a > 1e-4
                                     ? (far_pyramid_sum / far_sum.a) * smoothstep(0.1, 0.4, far_bg.a)
                                     : smoothstep(0.65, 0.95, far_bg.a);
            filled = mix(filled, far_bg_norm, far_bg_blend);

            // Suppress gather-divergence holes inside continuous solid near-field surfaces where
            // local background_weight is comparable to self-weight (not a real occlusion gap).
            int max_bg_lod = textureQueryLevels(background) - 1;
            float bg_lod = clamp(log2(max(-radius, 4.0) / 4.0), 0.0, float(max_bg_lod));
            int b0 = int(floor(bg_lod));
            int b1 = min(b0 + 1, max_bg_lod);
            float bg_a0 = read_level(background, position / float(4 << b0), b0, level_size(b0 + 2)).a;
            float bg_a1 = read_level(background, position / float(4 << b1), b1, level_size(b1 + 2)).a;
            float bg_share = mix(bg_a0, bg_a1, bg_lod - float(b0)) / BACKGROUND_FULL;
            float self_share = 1.0 / square(square(1.0 + max(-radius, 0.0)));
            float occ_conf = smoothstep(2.0, 8.0, bg_share / max(self_share, 1e-12));
            // Over a transparent backdrop, `near` is already composited as the foreground layer;
            // never back it with itself (which would double-composite alpha: a + (1-a)*a).
            // For opaque scenes, continue solid near-field surfaces to suppress gather-divergence holes.
            vec4 near_cont = (!has_transparent_sample && near.a > 1e-6)
                                 ? vec4(near.rgb / near.a, 1.0)
                                 : vec4(0.0);
            back_rgba = mix(near_cont, filled, occ_conf);
        } else {
            back_rgba = filled;
        }
    } else if (radius >= 0.0) {
        if (!rect) {
            if (far_sum.a > 0.0 && radius < 3.5)
                far_sum /= retained_mass(far_slight_radius / far_sum.a, p, pc.extent, scale, reach, DISK_SLIGHT);
            vec4 far_acc = sample_far_pyramid(position, far_sum);
            if (far_acc.a > 1e-6) {
                if (!has_transparent_sample || far_acc.a > 1.0)
                    back_rgba = vec4(far_acc.rgb / far_acc.a, 1.0);
                else
                    back_rgba = vec4(far_acc.rgb, clamp(far_acc.a, 0.0, 1.0));
            } else {
                back_rgba = read_scene_premul_linear(p);
            }
        } else {
            vec4 slight_rgba = far_sum.a > 1e-6
                                   ? ((!has_transparent_sample || far_sum.a > 1.0)
                                          ? vec4(far_sum.rgb / far_sum.a, 1.0)
                                          : vec4(far_sum.rgb, clamp(far_sum.a, 0.0, 1.0)))
                                   : vec4(0.0);
            vec4 rect_rgba = far_rect_found
                                 ? ((!has_transparent_sample || far_rect.a > 1.0)
                                        ? vec4(far_rect.rgb / far_rect.a, 1.0)
                                        : vec4(far_rect.rgb, clamp(far_rect.a, 0.0, 1.0)))
                                 : slight_rgba;
            back_rgba = far_rect_found ? mix(slight_rgba, rect_rgba, share) : slight_rgba;
        }
    }

    vec4 near_clamped = vec4(max(near.rgb, vec3(0.0)), clamp(near.a, 0.0, 1.0));
    vec4 back_clamped = vec4(max(back_rgba.rgb, vec3(0.0)), clamp(back_rgba.a, 0.0, 1.0));
    vec4 composed = under(near_clamped, back_clamped);
    float out_alpha = has_transparent_sample ? clamp(composed.a, 0.0, 1.0) : clamp(center.a, 0.0, 1.0);
    vec3 linear_straight = out_alpha > 1e-6 ? max(composed.rgb / out_alpha, vec3(0.0)) : vec3(0.0);
    if (!rect && (abs(radius) > 0.5 || near.a > 0.0)) {
        // Apply sub-LSB dither in sRGB space across dark bokeh tails (0..48/255) on both UNORM
        // and sRGB attachments so smooth fades into black never band, while keeping midtones untouched.
        vec3 srgb_out = linear_to_srgb_exact(linear_straight);
        float ign = fract(52.9829189 * fract(dot(vec2(p), vec2(0.06711056, 0.00583715))));
        vec3 dark_mask = smoothstep(vec3(0.0), vec3(0.5 / 255.0), srgb_out) *
                         (1.0 - smoothstep(vec3(24.0 / 255.0), vec3(48.0 / 255.0), srgb_out));
        srgb_out = clamp(srgb_out + (ign - 0.5) * (0.98 / 255.0) * dark_mask, 0.0, 1.0);
        vec3 out_rgb = (pc.flags & 4u) != 0u ? srgb_to_linear_exact(srgb_out) : srgb_out;
        FragColor = vec4(out_rgb * out_alpha, out_alpha);
    } else {
        FragColor = vec4(linear_to_srgb(linear_straight) * out_alpha, out_alpha);
    }
}
