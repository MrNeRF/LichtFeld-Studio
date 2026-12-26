/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#version 450
#extension GL_GOOGLE_include_directive : require
#define LFS_LOSS_INLINE
#define LFS_LOSS_VEC3 vec3
#define LFS_LOSS_ISFINITE(value) (!(isnan(value) || isinf(value)))
#include "../../../../rendering/rasterizer/vulkan/shader/src/slang/gt_loss_heatmap.inc"

layout(location = 0) in vec2 TexCoord;
layout(location = 0) out vec4 frag_color;
layout(set = 0, binding = 0) uniform sampler2D u_left;
layout(set = 0, binding = 1) uniform sampler2D u_right;

layout(push_constant) uniform Push {
    // x = split_position (0..1 in viewport space)
    // y = left_flip_y (0/1)
    // z = right_flip_y (0/1)
    // w = bit flags: loss visualization (1), exact texel sampling (2)
    vec4 split;

    // Viewport pixel rect (x, y, width, height) — letterboxed content extent.
    vec4 rect;

    // Panel x-range in viewport-uv space: (left_start, left_end, right_start, right_end).
    // When normalize_x_to_panel is true on either side, sampling uses (u - start) / (end - start).
    vec4 panel_norm;
    // Per-panel flags packed as (left normalize, right normalize, left filter, right filter).
    vec4 panel_flags;

    // Background RGB for letterboxed regions.
    vec4 background;

    // Divider visual constants: bar half-width, handle half-width, handle half-height,
    // corner radius (px).
    vec4 divider;
    // Grip line config: spacing, half-width, half-length, line count (rounded up).
    vec4 grip;

    // Per-panel valid-region UV: left scale, left clamp, right scale, right clamp.
    vec4 left_uv_scale_clamp;  // xy = scale, zw = clamp max
    vec4 right_uv_scale_clamp;
    // Per-panel mapping from full-content UVs into the clipped render target.
    vec4 left_texcoord_scale_offset;  // xy = scale, zw = offset
    vec4 right_texcoord_scale_offset;
} pc;

vec4 sample_panel(sampler2D tex, vec2 uv, float start, float end, float normalize, float flip_y,
                  float spatial_filter, vec2 uv_scale, vec2 uv_clamp_max,
                  vec2 texcoord_scale, vec2 texcoord_offset) {
    float u = uv.x;
    if (normalize > 0.5) {
        float span = max(end - start, 1e-6);
        u = (uv.x - start) / span;
    }
    float v = flip_y > 0.5 ? 1.0 - uv.y : uv.y;
    vec2 st = min((vec2(u, v) * texcoord_scale + texcoord_offset) * uv_scale, uv_clamp_max);
    vec4 center = texture(tex, st);
    if (spatial_filter < 0.5) {
        return center;
    }

    const float strength = 0.18;
    float c_a = center.a;
    if (c_a <= 1e-4) {
        return vec4(0.0);
    }
    vec2 texel = 1.0 / vec2(textureSize(tex, 0));
    vec4 left = texture(tex, clamp(st - vec2(texel.x, 0.0), vec2(0.0), uv_clamp_max));
    vec4 right = texture(tex, clamp(st + vec2(texel.x, 0.0), vec2(0.0), uv_clamp_max));
    vec4 up = texture(tex, clamp(st - vec2(0.0, texel.y), vec2(0.0), uv_clamp_max));
    vec4 down = texture(tex, clamp(st + vec2(0.0, texel.y), vec2(0.0), uv_clamp_max));

    vec3 c_rgb = center.rgb / c_a;
    float wl = left.a;
    float wr = right.a;
    float wu = up.a;
    float wd = down.a;
    vec3 cl = wl > 1e-4 ? left.rgb / wl : c_rgb;
    vec3 cr = wr > 1e-4 ? right.rgb / wr : c_rgb;
    vec3 cu = wu > 1e-4 ? up.rgb / wu : c_rgb;
    vec3 cd = wd > 1e-4 ? down.rgb / wd : c_rgb;

    float w_sum = wl + wr + wu + wd;
    float min_a = min(c_a, min(min(wl, wr), min(wu, wd)));
    float eff_strength = strength * smoothstep(0.0, 1.0, min_a);
    vec3 avg = w_sum > 1e-4 ? (cl * wl + cr * wr + cu * wu + cd * wd) / w_sum : c_rgb;
    vec3 sharpened = c_rgb + (c_rgb - avg) * (4.0 * eff_strength);

    vec3 neighborhood_min = c_rgb;
    vec3 neighborhood_max = c_rgb;
    if (wl > 1e-4) { neighborhood_min = min(neighborhood_min, cl); neighborhood_max = max(neighborhood_max, cl); }
    if (wr > 1e-4) { neighborhood_min = min(neighborhood_min, cr); neighborhood_max = max(neighborhood_max, cr); }
    if (wu > 1e-4) { neighborhood_min = min(neighborhood_min, cu); neighborhood_max = max(neighborhood_max, cu); }
    if (wd > 1e-4) { neighborhood_min = min(neighborhood_min, cd); neighborhood_max = max(neighborhood_max, cd); }

    vec3 final_rgb = clamp(sharpened, neighborhood_min, neighborhood_max);
    return vec4(final_rgb * c_a, c_a);
}

vec3 loss_heatmap(vec3 ground_truth, vec3 rendered) {
    vec3 difference = abs(ground_truth - rendered);
    float mean_absolute_error =
        (difference.r + difference.g + difference.b) / 3.0;
    float intensity = clamp(
        1.0 - exp(-8.0 * max(mean_absolute_error, 0.0)),
        0.0, 1.0);

    const vec3 black = vec3(0.0, 0.0, 0.0);
    const vec3 purple = vec3(0.22, 0.02, 0.47);
    const vec3 red = vec3(0.72, 0.12, 0.29);
    const vec3 yellow = vec3(0.99, 0.65, 0.04);
    const vec3 white = vec3(1.0, 1.0, 0.75);
    if (intensity < 0.25) {
        return mix(black, purple, intensity * 4.0);
    }
    if (intensity < 0.5) {
        return mix(purple, red, (intensity - 0.25) * 4.0);
    }
    if (intensity < 0.75) {
        return mix(red, yellow, (intensity - 0.5) * 4.0);
    }
    return mix(yellow, white, (intensity - 0.75) * 4.0);
}

vec4 fetch_panel_exact(sampler2D tex, ivec2 local_texel, float flip_y) {
    ivec2 size = textureSize(tex, 0);
    ivec2 texel = local_texel;
    if (flip_y > 0.5) {
        texel.y = int(pc.rect.w) - 1 - texel.y;
    }
    return texelFetch(tex, clamp(texel, ivec2(0), size - ivec2(1)), 0);
}

void main() {
    // Pixel-space coordinate (gl_FragCoord origin top-left in Vulkan).
    vec2 px = gl_FragCoord.xy;

    // Letterbox: outside content rect → background.
    if (px.x < pc.rect.x || px.x >= pc.rect.x + pc.rect.z ||
        px.y < pc.rect.y || px.y >= pc.rect.y + pc.rect.w) {
        frag_color = vec4(pc.background.rgb, 1.0);
        return;
    }

    // Pixel-center UV inside the content rect. Normalized texture coordinates
    // place the first and last pixel centers at 0.5 / extent and
    // (extent - 0.5) / extent; dividing by extent - 1 stretches clipped comparison
    // panels differently after their cached widths are refreshed.
    vec2 content_uv = vec2(
        (px.x - pc.rect.x) / max(pc.rect.z, 1.0),
        (px.y - pc.rect.y) / max(pc.rect.w, 1.0));

    if ((int(pc.split.w) & 1) != 0) {
        vec3 ground_truth = sample_panel(
            u_left, content_uv, pc.panel_norm.x, pc.panel_norm.y,
            pc.panel_flags.x, pc.split.y, pc.panel_flags.z,
            pc.left_uv_scale_clamp.xy, pc.left_uv_scale_clamp.zw,
            pc.left_texcoord_scale_offset.xy, pc.left_texcoord_scale_offset.zw).rgb;
        vec3 rendered = sample_panel(
            u_right, content_uv, pc.panel_norm.z, pc.panel_norm.w,
            pc.panel_flags.y, pc.split.z, pc.panel_flags.w,
            pc.right_uv_scale_clamp.xy, pc.right_uv_scale_clamp.zw,
            pc.right_texcoord_scale_offset.xy, pc.right_texcoord_scale_offset.zw).rgb;
        frag_color = vec4(loss_heatmap(ground_truth, rendered), 1.0);
        return;
    }

    float split_x = pc.rect.x + clamp(pc.split.x, 0.0, 1.0) * pc.rect.z;
    float divider_pixel = pc.rect.x + floor(pc.split.x * pc.rect.z + 0.5);
    bool use_left = px.x < divider_pixel;

    vec4 color;
    if ((int(pc.split.w) & 2) != 0) {
        ivec2 local_texel = ivec2(floor(px - pc.rect.xy));
        color = use_left
            ? fetch_panel_exact(u_left, local_texel, pc.split.y)
            : fetch_panel_exact(u_right, local_texel, pc.split.z);
    } else {
        color = use_left
            ? sample_panel(u_left, content_uv, pc.panel_norm.x, pc.panel_norm.y,
                           pc.panel_flags.x, pc.split.y, pc.panel_flags.z,
                           pc.left_uv_scale_clamp.xy, pc.left_uv_scale_clamp.zw,
                           pc.left_texcoord_scale_offset.xy, pc.left_texcoord_scale_offset.zw)
            : sample_panel(u_right, content_uv, pc.panel_norm.z, pc.panel_norm.w,
                           pc.panel_flags.y, pc.split.z, pc.panel_flags.w,
                           pc.right_uv_scale_clamp.xy, pc.right_uv_scale_clamp.zw,
                           pc.right_texcoord_scale_offset.xy, pc.right_texcoord_scale_offset.zw);
    }

    // Divider/handle/grip overlay. Mirrors compositeSplitImages CPU geometry
    // pixel-for-pixel: vertical bar + rounded handle + horizontal grip lines.
    float dist_from_split = abs(px.x - split_x);
    if (dist_from_split < pc.divider.x) {
        vec3 divider_color = vec3(0.29, 0.33, 0.42);
        vec3 out_color = divider_color;

        float center_y = pc.rect.y + pc.rect.w * 0.5;
        float dist_from_center = abs(px.y - center_y);
        float handle_w = min(pc.divider.y * 2.0, pc.rect.z) * 0.5;
        float handle_h = min(pc.divider.z * 2.0, pc.rect.w) * 0.5;

        if (dist_from_center < handle_h && dist_from_split < handle_w) {
            vec2 local = vec2(dist_from_split, dist_from_center);
            float corner_radius = min(pc.divider.w, min(handle_w, handle_h));
            vec2 corner_dist = local - (vec2(handle_w, handle_h) - vec2(corner_radius));
            if (corner_dist.x <= 0.0 || corner_dist.y <= 0.0 ||
                length(corner_dist) <= corner_radius) {
                out_color = divider_color * 0.8;

                float local_y = px.y - center_y;
                float spacing = pc.grip.x;
                float half_w = pc.grip.y;
                float half_l = pc.grip.z;
                int line_count = int(pc.grip.w);
                for (int i = -line_count; i <= line_count; ++i) {
                    float line_y = float(i) * spacing;
                    if (abs(local_y - line_y) < half_w &&
                        dist_from_split < half_l) {
                        out_color = vec3(0.9);
                        break;
                    }
                }
            }
        }
        frag_color = vec4(out_color, 1.0);
        return;
    }

    frag_color = vec4(color.rgb, (int(pc.split.w) & 4) != 0 ? color.a : 1.0);
}
