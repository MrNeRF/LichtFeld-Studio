/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#version 450

layout(location = 0) out vec4 FragColor;
layout(set = 0, binding = 0) uniform sampler2D scene_color;
layout(set = 0, binding = 1) uniform sampler2D framebuffer_depth;
layout(set = 0, binding = 2) uniform sampler2D splat_depth;

layout(push_constant) uniform Optics {
    ivec2 origin;
    ivec2 extent;
    vec4 depth_uv;
    vec4 optics; // inverse focus, pupil radius times focal length in pixels, near, far
    uint flags; // bit 0: linear splat depth available, bit 1: flip depth Y, bit 2: sRGB attachment
} pc;

ivec2 valid_pixel(ivec2 p) {
    return clamp(p, ivec2(0), pc.extent - 1);
}

float reciprocal_depth(ivec2 p) {
    p = valid_pixel(p);
    float d = texelFetch(framebuffer_depth, pc.origin + p, 0).r;
    float q = d < 1.0 ? mix(1.0 / pc.optics.z, 1.0 / pc.optics.w, d) : 0.0;
    if ((pc.flags & 1u) != 0u) {
        vec2 uv = (vec2(p) + 0.5) / vec2(pc.extent);
        if ((pc.flags & 2u) != 0u)
            uv.y = 1.0 - uv.y;
        float z = texture(splat_depth, min(uv * pc.depth_uv.xy, pc.depth_uv.zw)).r;
        if (z > 0.0 && z < 1e9)
            q = max(q, 1.0 / z);
    }
    return q;
}

vec3 to_light(vec3 c) {
    return (pc.flags & 4u) != 0u ? c : pow(max(c, vec3(0)), vec3(2.2));
}

vec3 to_display(vec3 c) {
    return (pc.flags & 4u) != 0u ? c : pow(max(c, vec3(0)), vec3(1.0 / 2.2));
}

float circle(float q, float limit) {
    return clamp(pc.optics.y * (pc.optics.x - q), -limit, limit);
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) - pc.origin;
    vec4 center = texelFetch(scene_color, p, 0);
    float limit = clamp(float(pc.extent.y) * 0.035, 8.0, 64.0);
    float q = reciprocal_depth(p);
    float coc = circle(q, limit);
    vec3 base = to_light(center.rgb);
    vec3 far_sum = base;
    float far_weight = 1.0;
    vec3 near_sum = vec3(0.0);
    float near_weight = 0.0;

    // Fixed disk samples remain stable when neither camera nor focus changes.
    // The local gather uses depth to keep sharp nearer colours out of far blur.
    // The wider gather lets foreground blur extend over a sharp background.
    const int taps = 24;
    const float golden_angle = 2.39996323;
    const mat2 rotate = mat2(cos(golden_angle), sin(golden_angle),
                             -sin(golden_angle), cos(golden_angle));
    vec2 direction = vec2(cos(0.5 * golden_angle), sin(0.5 * golden_angle));
    float near_limit = max(0.0, -circle(1.0 / pc.optics.z, limit));
    for (int i = 0; i < taps; ++i) {
        vec2 disk = sqrt((float(i) + 0.5) / float(taps)) * direction;
        direction = rotate * direction;
        if (abs(coc) > 0.5) {
            ivec2 sample_p = valid_pixel(p + ivec2(round(disk * abs(coc))));
            float sample_coc = circle(reciprocal_depth(sample_p), limit);
            float weight = 1.0 - smoothstep(0.0, 2.0, coc - sample_coc);
            far_sum += weight * to_light(texelFetch(scene_color, sample_p, 0).rgb);
            far_weight += weight;
        }

        if (near_limit <= 0.5)
            continue;
        vec2 offset = disk * near_limit;
        ivec2 source = valid_pixel(p + ivec2(round(offset)));
        float radius = -circle(reciprocal_depth(source), limit);
        float coverage = smoothstep(length(offset) - 0.75, length(offset) + 0.75, radius) *
                         smoothstep(0.5, 2.0, radius);
        if (coverage > 0.0) {
            float weight = coverage * min(4.0, near_limit * near_limit / max(radius * radius, 1.0));
            near_sum += weight * to_light(texelFetch(scene_color, source, 0).rgb);
            near_weight += weight;
        }
    }

    float amount = smoothstep(0.5, 2.0, abs(coc));
    vec3 result = mix(base, far_sum / far_weight, amount);
    if (near_weight > 0.0) {
        float alpha = clamp(near_weight / float(taps), 0.0, 1.0);
        result = mix(result, near_sum / near_weight, alpha);
    }
    FragColor = vec4(to_display(result), center.a);
}
