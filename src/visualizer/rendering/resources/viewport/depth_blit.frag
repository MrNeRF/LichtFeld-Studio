/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#version 450

layout(location = 0) in vec2 TexCoord;
layout(location = 0) out vec4 FragColor;
layout(set = 0, binding = 0) uniform sampler2D u_depth;

layout(push_constant) uniform Push {
    vec4 params; // x = near, y = far, z = is_view_depth (1) vs ndc (0), w = flip_y
    vec2 uv_scale;
    vec2 uv_clamp_max;
    vec4 hover; // framebuffer center and radii
    vec4 hover_color;
    vec4 hover_viewport;
    float hover_view_depth;
    float orthographic; // 1 = orthographic view depth: signed, linear in NDC
} pc;

bool is_orthographic() {
    return pc.orthographic > 0.5;
}

// 1e9 and above marks an empty pixel. Orthographic view depth is signed: the eye
// setback renders geometry at and behind the eye plane.
bool valid_view_depth(float d) {
    if (isnan(d) || isinf(d) || d >= 1e9)
        return false;
    return is_orthographic() ? d > -1e9 : d > 0.0;
}

float view_depth_to_ndc(float z) {
    float n = pc.params.x;
    float f = pc.params.y;
    if (is_orthographic())
        return (z - n) / (f - n);
    return f / (f - n) * (1.0 - n / max(z, n));
}

float sample_depth(vec2 uv) {
    if (pc.params.w > 0.5) {
        uv.y = 1.0 - uv.y;
    }
    return texture(u_depth, min(uv * pc.uv_scale, pc.uv_clamp_max)).r;
}

void main() {
    if (all(greaterThan(pc.hover.zw, vec2(0.0)))) {
        // The scene quad can flip its UVs. Sample both positions in the depth viewport's space.
        vec2 viewport_origin = pc.hover_viewport.xy;
        vec2 inverse_extent = pc.hover_viewport.zw;
        float d = sample_depth((gl_FragCoord.xy - viewport_origin) * inverse_extent);
        if (!valid_view_depth(d))
            discard;
        // A superseded depth image or a mismatched panel must not paint an unrelated surface.
        float center_depth = sample_depth((pc.hover.xy - viewport_origin) * inverse_extent);
        float picked_depth = pc.hover_view_depth;
        // Signed orthographic depth passes through zero; floor its tolerance scale at one unit.
        float depth_scale = is_orthographic() ? max(abs(picked_depth), 1.0) : picked_depth;
        if (!valid_view_depth(center_depth) ||
            abs(center_depth - picked_depth) > 0.01 * depth_scale)
            discard;
        float radial = 1.0 - smoothstep(0.0, 1.0, length((gl_FragCoord.xy - pc.hover.xy) / pc.hover.zw));
        float relative_gap = abs(d - picked_depth) / depth_scale;
        float surface = 1.0 - smoothstep(0.01, 0.04, relative_gap);
        gl_FragDepth = gl_FragCoord.z;
        FragColor = vec4(pc.hover_color.rgb, pc.hover_color.a * radial * surface);
        return;
    }
    float d = sample_depth(TexCoord);
    FragColor = vec4(0.0);
    float ndc;
    if (pc.params.z > 0.5) {
        // View-space depth from tensor-backed render outputs: convert to NDC.
        if (!valid_view_depth(d)) {
            // sentinel: leave depth at far (no occlusion contribution)
            discard;
        }
        ndc = view_depth_to_ndc(d);
    } else {
        if (isnan(d) || isinf(d) || d >= 1.0) {
            discard;
        }
        ndc = d;
    }
    if (ndc < 0.0 || ndc >= 1.0) {
        discard;
    }
    gl_FragDepth = ndc;
}
