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
    uint flags; // bit 0: linear splat depth available, bit 1: flip depth Y, bit 2: sRGB attachment, bit 3: chromatic pass
    float render_scale;
    vec2 chromatic;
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

float signed_circle(float q) {
    return pc.optics.y * (pc.optics.x - q);
}

void accumulate_local(ivec2 p, float center_coc, float fraction,
                      inout vec3 sum, inout float weights) {
    float delta = signed_circle(reciprocal_depth(p)) - center_coc;
    // Far blur excludes nearer surfaces. Near blur also excludes farther
    // surfaces, whose colour would otherwise leak into the foreground rim.
    float separation = center_coc < 0.0 ? abs(delta) : -delta;
    float weight = fraction * (1.0 - smoothstep(0.5, 2.5, separation));
    if (weight > 0.0) {
        sum += weight * to_light(texelFetch(scene_color, valid_pixel(p), 0).rgb);
        weights += weight;
    }
}

float scene_channel_light(ivec2 p, int channel) {
    float value = texelFetch(scene_color, valid_pixel(p), 0)[channel];
    return (pc.flags & 4u) != 0u ? value : pow(max(value, 0.0), 2.2);
}

float scene_sample_channel(vec2 p, int channel) {
    ivec2 base = ivec2(floor(p));
    vec2 fraction = fract(p);
    float a = mix(scene_channel_light(base, channel),
                  scene_channel_light(base + ivec2(1, 0), channel), fraction.x);
    float b = mix(scene_channel_light(base + ivec2(0, 1), channel),
                  scene_channel_light(base + ivec2(1, 1), channel), fraction.x);
    float light = mix(a, b, fraction.y);
    return (pc.flags & 4u) != 0u ? light : pow(max(light, 0.0), 1.0 / 2.2);
}

vec3 lateral_chromatic_aberration(ivec2 pixel, vec3 color) {
    vec2 center = 0.5 * vec2(pc.extent);
    vec2 radial = vec2(pixel) + 0.5 - center;
    float r2 = dot(radial, radial) / dot(center, center);
    vec2 offset = radial * pc.chromatic.x * mix(1.0, r2, pc.chromatic.y);
    // Taper both channels by the same radial factor near the active image edge.
    vec2 room = center - 0.5 - abs(radial);
    vec2 width = 3.0 * abs(offset);
    vec2 fade = mix(vec2(1.0), smoothstep(vec2(0.0), max(width, vec2(1e-5)), room),
                    greaterThan(width, vec2(1e-5)));
    offset *= min(fade.x, fade.y);
    color.r = scene_sample_channel(vec2(pixel) + offset, 0);
    color.b = scene_sample_channel(vec2(pixel) - offset, 2);
    return color;
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) - pc.origin;
    vec4 center = texelFetch(scene_color, p, 0);
    if ((pc.flags & 8u) != 0u) {
        FragColor = vec4(lateral_chromatic_aberration(p, center.rgb), center.a);
        return;
    }
    // Express the optics and transition thresholds in final output pixels.
    float limit = clamp(float(pc.extent.y) / pc.render_scale * 0.035, 8.0, 64.0);
    float q = reciprocal_depth(p);
    float center_coc = signed_circle(q);
    float coc = clamp(center_coc, -limit, limit);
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
    // Keep the tap positions fixed through a focus pull. Each tap represents
    // an area of the search disk, so filter its edge over that footprint.
    float near_limit = min(pc.optics.y / pc.optics.z, limit);
    float footprint = max(0.75, near_limit / sqrt(float(taps)));
    for (int i = 0; i < taps; ++i) {
        vec2 disk = sqrt((float(i) + 0.5) / float(taps)) * direction;
        direction = rotate * direction;
        if (abs(coc) > 0.5) {
            // Interpolate along the dominant axis of each ray. Weight and
            // normalise each texel separately so interpolation cannot cross
            // a silhouette rejected by the depth test.
            vec2 offset = disk * (abs(coc) * pc.render_scale);
            bool horizontal = abs(disk.x) >= abs(disk.y);
            float axis = horizontal ? offset.x : offset.y;
            ivec2 step_axis = horizontal ? ivec2(1, 0) : ivec2(0, 1);
            ivec2 sample_p = p + (horizontal ? ivec2(int(floor(axis)), int(round(offset.y)))
                                             : ivec2(int(round(offset.x)), int(floor(axis))));
            float fraction = fract(axis);
            accumulate_local(sample_p, center_coc, 1.0 - fraction, far_sum, far_weight);
            accumulate_local(sample_p + step_axis, center_coc, fraction, far_sum, far_weight);
        }

        if (near_limit <= 0.5)
            continue;
        vec2 offset = disk * (near_limit * pc.render_scale);
        ivec2 source = valid_pixel(p + ivec2(round(offset)));
        float source_coc = signed_circle(reciprocal_depth(source));
        float radius = clamp(-source_coc, 0.0, limit);
        float distance_px = length(vec2(source - p)) / pc.render_scale;
        float coverage = smoothstep(distance_px - footprint, distance_px + footprint, radius) *
                         smoothstep(0.5, 2.0, radius) *
                         smoothstep(0.5, 2.5, center_coc - source_coc);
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
