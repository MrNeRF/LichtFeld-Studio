/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#version 450
#extension GL_GOOGLE_include_directive : require
#define LFS_CAMERA_ATMOSPHERE
#include "camera_optics.glsl"

layout(location = 0) out vec4 FragColor;

vec3 to_light(vec3 c) {
    return (pc.flags & 4u) != 0u ? c : pow(max(c, vec3(0)), vec3(2.2));
}

vec3 to_display(vec3 c) {
    return (pc.flags & 4u) != 0u ? c : pow(max(c, vec3(0)), vec3(1.0 / 2.2));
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

float bank_hash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.11369, 0.13787));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float bank_noise(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    vec4 a = vec4(bank_hash(cell), bank_hash(cell + vec3(0, 1, 0)),
                  bank_hash(cell + vec3(0, 0, 1)), bank_hash(cell + vec3(0, 1, 1)));
    vec4 b = vec4(bank_hash(cell + vec3(1, 0, 0)), bank_hash(cell + vec3(1, 1, 0)),
                  bank_hash(cell + vec3(1, 0, 1)), bank_hash(cell + vec3(1, 1, 1)));
    vec4 x = mix(a, b, f.x);
    return mix(mix(x.x, x.y, f.y), mix(x.z, x.w, f.y), f.z);
}

vec3 camera_atmosphere(ivec2 pixel, vec3 color) {
    bool ortho = is_orthographic();
    vec2 offset = (vec2(pixel) + 0.5 - 0.5 * vec2(pc.extent) - (ortho ? vec2(0.0) : pc.chromatic)) / pc.optics.y;
    vec3 eye_ray = ortho
                       ? normalize(vec3(-pc.chromatic.x, -pc.chromatic.y, -1.0))
                       : normalize(vec3(offset.x, -offset.y, -1.0));
    bool background;
    float view_z;
    if (ortho) {
        view_z = ortho_depth(pixel);
        background = view_z >= 1e9;
    } else {
        float q = reciprocal_depth(pixel);
        background = q <= 0.0;
        view_z = background ? 0.0 : 1.0 / q;
    }
    // A background ray spans the whole bank and reaches full opacity.
    float path = background ? 1.0
                            : max(view_z / abs(eye_ray.z) - pc.atmosphere.x, 0.0) * abs(pc.atmosphere.y);
    if (path <= 0.0)
        return color;

    float optical = path;
    float airlight = 1.0;
    if (pc.atmosphere_origin.w > 0.0) {
        vec3 axis = pc.camera_rotation.xyz;
        vec3 ray = eye_ray + 2.0 * cross(axis, cross(axis, eye_ray) + pc.camera_rotation.w * eye_ray);
        float frequency = 3.2 / pc.atmosphere.z;
        float start = pc.atmosphere.x * abs(pc.atmosphere.y);
        vec3 base_origin = pc.atmosphere_origin.xyz;
        if (ortho) {
            vec3 local_origin = vec3(offset.x + pc.chromatic.x * pc.optics.x,
                                     -offset.y + pc.chromatic.y * pc.optics.x, 0.0);
            vec3 world_offset = local_origin + 2.0 * cross(axis, cross(axis, local_origin) + pc.camera_rotation.w * local_origin);
            base_origin += world_offset * abs(pc.atmosphere.y);
        }
        vec3 origin = (base_origin + ray * start) * frequency;
        float span = min(path, 1.0);
        vec4 density;
        // A fixed density profile belongs to the camera ray, not to the hit.
        // Its integral increases continuously as the visible depth changes.
        for (int i = 0; i < 4; ++i) {
            float t = (float(i) + 0.5) * 0.25;
            vec3 p = origin + ray * (t * frequency);
            float footprint = (ortho ? abs(pc.atmosphere.y) : (start + t)) * frequency * pc.render_scale / pc.optics.y;
            float detail = pc.atmosphere.w * (1.0 - smoothstep(0.12, 0.45, footprint));
            float bank = bank_noise(p) + detail * 0.45 * (bank_noise(p * 2.07) - 0.5);
            bank = mix(smoothstep(0.22, 0.82, bank), 0.5, smoothstep(0.12, 0.65, footprint));
            density[i] = mix(1.0, 0.22 + 1.9 * bank, pc.atmosphere_origin.w);
        }
        // Integral of a cubic Bezier with positive density control points.
        vec4 integral = vec4(density.x, 1.5 * (density.y - density.x),
                             density.x - 2.0 * density.y + density.z,
                             0.25 * (density.w - density.x + 3.0 * (density.y - density.z)));
        optical = span * (integral.x + span * (integral.y + span * (integral.z + span * integral.w))) +
                  path - span;
        // Keep a subtle structure in airlight even behind an opaque bank.
        float cover = dot(density, vec4(0.22, 0.42, 0.26, 0.10));
        airlight -= 0.15 * pc.atmosphere_origin.w * (1.0 - smoothstep(0.4, 1.45, cover));
    }
    if (pc.atmosphere.y < 0.0)
        optical *= path;
    float opacity = background ? pc.air.a : pc.air.a * (1.0 - exp(-3.912023 * optical));
    return to_display(mix(to_light(color), pow(max(pc.air.rgb, vec3(0.0)), vec3(2.2)) * airlight, opacity));
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) - pc.origin;
    vec4 center = texelFetch(scene_color, p, 0);
    if ((pc.flags & 16u) != 0u) {
        FragColor = vec4(camera_atmosphere(p, center.rgb), center.a);
        return;
    }
    if ((pc.flags & 8u) != 0u) {
        FragColor = vec4(lateral_chromatic_aberration(p, center.rgb), center.a);
        return;
    }
}
