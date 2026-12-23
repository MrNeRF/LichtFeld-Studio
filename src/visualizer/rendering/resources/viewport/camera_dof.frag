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
    uint flags; // bit 0: linear splat depth available, bit 1: flip depth Y, bit 2: sRGB attachment, bit 3: chromatic pass, bit 4: atmosphere pass
    float render_scale;
    vec2 chromatic;
    vec4 air; // Display color and strength.
    vec4 atmosphere; // Clear distance, signed reciprocal range, bank scale, turbulence.
    vec4 camera_rotation;
    vec4 atmosphere_origin; // Camera position relative to the wind, in range units; variation.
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

// Depth of field averages light, so it uses the exact sRGB curve.
// Haze keeps the 2.2 curve that defines its look.
vec3 srgb_to_linear(vec3 c) {
    if ((pc.flags & 4u) != 0u)
        return c;
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec3 linear_to_srgb(vec3 c) {
    if ((pc.flags & 4u) != 0u)
        return c;
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

float signed_circle(float q) {
    return pc.optics.y * (pc.optics.x - q);
}

const int taps = 24;

float separation_weight(float separation, float center_coc, float sample_coc) {
    // When both surfaces are defocused toward the camera, their blur disks
    // overlap. Relax the depth test relative to the smaller disk's radius.
    // A sharp surface or a sample on the far side keeps the original test.
    float shared_radius = max(0.0, min(-center_coc, -sample_coc));
    float tolerance_scale = max(1.0, shared_radius);
    return smoothstep(0.5, 2.5, separation / tolerance_scale);
}

float local_blur_circle(ivec2 p, float coc, float limit) {
    if (coc >= -4.0)
        return coc;

    // The median depth can switch layers in one pixel. Smooth the local
    // kernel width over a few pixels only where both layers are blurred.
    // Keep the sample positions fixed during a focus pull.
    int span = max(1, int(round(4.0 * pc.render_scale)));
    const ivec2 axes[4] = ivec2[](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    float total = coc;
    float weights = 1.0;
    for (int i = 0; i < 4; ++i) {
        float sample_coc = clamp(signed_circle(reciprocal_depth(p + span * axes[i])), -limit, limit);
        float weight = smoothstep(4.0, 8.0, min(-coc, -sample_coc));
        total += weight * sample_coc;
        weights += weight;
    }
    return total / weights;
}

void accumulate_local(ivec2 p, float center_coc, float limit, float fraction,
                      inout vec3 sum, inout float weights) {
    // Compare the circles actually rendered, so surfaces with the same
    // capped blur do not form a sharp depth boundary.
    float sample_coc = clamp(signed_circle(reciprocal_depth(p)), -limit, limit);
    float delta = sample_coc - center_coc;
    // Far blur excludes nearer surfaces. Near blur also excludes farther
    // surfaces, whose colour would otherwise leak into the foreground rim.
    float separation = center_coc < 0.0 ? abs(delta) : -delta;
    float weight = fraction * (1.0 - separation_weight(separation, center_coc, sample_coc));
    if (weight > 0.0) {
        sum += weight * srgb_to_linear(texelFetch(scene_color, valid_pixel(p), 0).rgb);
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
    vec2 offset = (vec2(pixel) + 0.5 - 0.5 * vec2(pc.extent)) / pc.optics.y;
    vec3 eye_ray = normalize(vec3(offset.x, -offset.y, -1.0));
    float q = reciprocal_depth(pixel);
    // A background ray spans the whole bank and reaches full opacity.
    bool background = q <= 0.0;
    float path = background ? 1.0
                            : max(1.0 / (q * abs(eye_ray.z)) - pc.atmosphere.x, 0.0) * abs(pc.atmosphere.y);
    if (path <= 0.0)
        return color;

    float optical = path;
    float airlight = 1.0;
    if (pc.atmosphere_origin.w > 0.0) {
        vec3 axis = pc.camera_rotation.xyz;
        vec3 ray = eye_ray + 2.0 * cross(axis, cross(axis, eye_ray) + pc.camera_rotation.w * eye_ray);
        float frequency = 3.2 / pc.atmosphere.z;
        float start = pc.atmosphere.x * abs(pc.atmosphere.y);
        vec3 origin = (pc.atmosphere_origin.xyz + ray * start) * frequency;
        float span = min(path, 1.0);
        vec4 density;
        // A fixed density profile belongs to the camera ray, not to the hit.
        // Its integral increases continuously as the visible depth changes.
        for (int i = 0; i < 4; ++i) {
            float t = (float(i) + 0.5) * 0.25;
            vec3 p = origin + ray * (t * frequency);
            float footprint = (start + t) * frequency * pc.render_scale / pc.optics.y;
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
    // Express the optics and transition thresholds in final output pixels.
    float limit = clamp(float(pc.extent.y) / pc.render_scale * 0.035, 8.0, 64.0);
    float q = reciprocal_depth(p);
    float coc = clamp(signed_circle(q), -limit, limit);
    float local_coc = local_blur_circle(p, coc, limit);
    vec3 base = srgb_to_linear(center.rgb);
    vec3 far_sum = base;
    float far_weight = 1.0;
    vec3 near_sum = vec3(0.0);
    float near_weight = 0.0;

    // Fixed disk samples remain stable when neither camera nor focus changes.
    // The local gather uses depth to keep sharp nearer colours out of far blur.
    // The wider gather lets foreground blur extend over a sharp background.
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
            vec2 offset = disk * (abs(local_coc) * pc.render_scale);
            bool horizontal = abs(disk.x) >= abs(disk.y);
            float axis = horizontal ? offset.x : offset.y;
            ivec2 step_axis = horizontal ? ivec2(1, 0) : ivec2(0, 1);
            ivec2 sample_p = p + (horizontal ? ivec2(int(floor(axis)), int(round(offset.y)))
                                             : ivec2(int(round(offset.x)), int(floor(axis))));
            float fraction = fract(axis);
            accumulate_local(sample_p, local_coc, limit, 1.0 - fraction, far_sum, far_weight);
            accumulate_local(sample_p + step_axis, local_coc, limit, fraction, far_sum, far_weight);
        }

        if (near_limit <= 0.5)
            continue;
        vec2 offset = disk * (near_limit * pc.render_scale);
        ivec2 source = valid_pixel(p + ivec2(round(offset)));
        float source_coc = clamp(signed_circle(reciprocal_depth(source)), -limit, limit);
        float radius = max(-source_coc, 0.0);
        float distance_px = length(vec2(source - p)) / pc.render_scale;
        float coverage = smoothstep(distance_px - footprint, distance_px + footprint, radius) *
                         smoothstep(0.5, 2.0, radius) *
                         separation_weight(coc - source_coc, coc, source_coc);
        if (coverage > 0.0) {
            float weight = coverage * min(4.0, near_limit * near_limit / max(radius * radius, 1.0));
            near_sum += weight * srgb_to_linear(texelFetch(scene_color, source, 0).rgb);
            near_weight += weight;
        }
    }

    float amount = smoothstep(0.5, 2.0, abs(coc));
    vec3 result = mix(base, far_sum / far_weight, amount);
    if (near_weight > 0.0) {
        float alpha = clamp(near_weight / float(taps), 0.0, 1.0);
        result = mix(result, near_sum / near_weight, alpha);
    }
    FragColor = vec4(linear_to_srgb(result), center.a);
}
