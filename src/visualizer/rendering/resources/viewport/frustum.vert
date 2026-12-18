#version 450
#extension GL_GOOGLE_include_directive : require
#define LFS_EQUIRECT_GLSL
#include "../../../../rendering/rasterizer/vulkan/shader/src/slang/equirect_projection.inc"

// Generates thick lens-accurate camera wireframe quads for each camera instance
// (pinhole pyramid, orthographic prism, fisheye spherical dome, equirectangular sphere).

layout(location = 0) out vec2 ScreenPos;
layout(location = 1) out vec2 P0;
layout(location = 2) out vec2 P1;
layout(location = 3) out vec4 Color;
layout(location = 4) out vec4 Params;
layout(location = 5) out vec2 ViewDepth;

struct FrustumInstance {
    mat4 model;
    vec4 color;
    // x: shape (0 = pinhole, 1 = ortho, 2 = fisheye, 3 = equirectangular)
    // y: theta_x (fisheye) or half_width
    // z: theta_y (fisheye) or half_height
    // w: radius (fisheye dome / equirectangular sphere)
    vec4 lens_params;
};

layout(std430, set = 1, binding = 0) readonly buffer FrustumInstances {
    FrustumInstance items[];
} frustums;

layout(push_constant) uniform FrustumPush {
    vec4 viewport_rect;
    // x: depth available, y: flip-y depth UV, z: line thickness, w: projection mode.
    vec4 params;
    // Valid-region UV for padded splat depth (consumed by shape_overlay.frag).
    vec4 uv_region;
    // Zero for linear depth; otherwise clip-z/clip-w projection coefficients.
    vec4 ndc_to_view_coeffs;
    mat4 view;
    vec4 viewport_panel;
    vec4 projection;
} pc;

const float kPi = 3.14159265359;
const float kTwoPi = 6.28318530718;
const float kFisheyeMaxHalfAngle = 2.18166156;

// Visualizer cameras look along -Z; the scene transform converts optical +Z.
const vec3 PINHOLE_PTS[10] = vec3[10](
    vec3(-0.5, -0.5, -1.0),
    vec3( 0.5, -0.5, -1.0),
    vec3( 0.5,  0.5, -1.0),
    vec3(-0.5,  0.5, -1.0),
    vec3( 0.0,  0.0,  0.0),
    vec3( 0.0,  0.0, -1.7),
    vec3(-0.09, 0.0, -1.4), vec3(0.09, 0.0, -1.4),
    vec3(0.0, -0.09, -1.4), vec3(0.0, 0.09, -1.4));

const ivec2 PINHOLE_EDGES[13] = ivec2[13](
    ivec2(0, 1), ivec2(1, 2), ivec2(2, 3), ivec2(3, 0),
    ivec2(0, 4), ivec2(1, 4), ivec2(2, 4), ivec2(3, 4),
    ivec2(4, 5), ivec2(5, 6), ivec2(5, 7), ivec2(5, 8), ivec2(5, 9));

const vec3 ORTHO_PTS[14] = vec3[14](
    vec3(-0.5, -0.5, -1.0),
    vec3( 0.5, -0.5, -1.0),
    vec3( 0.5,  0.5, -1.0),
    vec3(-0.5,  0.5, -1.0),
    vec3(-0.5, -0.5,  0.0),
    vec3( 0.5, -0.5,  0.0),
    vec3( 0.5,  0.5,  0.0),
    vec3(-0.5,  0.5,  0.0),
    vec3( 0.0,  0.0,  0.0),
    vec3( 0.0,  0.0, -1.6),
    vec3(-0.09, 0.0, -1.35), vec3(0.09, 0.0, -1.35),
    vec3(0.0, -0.09, -1.35), vec3(0.0, 0.09, -1.35));

const ivec2 ORTHO_EDGES[17] = ivec2[17](
    ivec2(0, 1), ivec2(1, 2), ivec2(2, 3), ivec2(3, 0),
    ivec2(4, 5), ivec2(5, 6), ivec2(6, 7), ivec2(7, 4),
    ivec2(0, 4), ivec2(1, 5), ivec2(2, 6), ivec2(3, 7),
    ivec2(8, 9), ivec2(9, 10), ivec2(9, 11), ivec2(9, 12), ivec2(9, 13));

const vec2 QUAD[6] = vec2[6](
    vec2(0.0,  1.0), vec2(1.0,  1.0), vec2(1.0, -1.0),
    vec2(0.0,  1.0), vec2(1.0, -1.0), vec2(0.0, -1.0));

vec3 fisheyeDomePoint(float radial_fraction, float phi, float theta_x, float theta_y, float radius) {
    float c = cos(phi);
    float s = sin(phi);
    float tx = max(theta_x, 1e-4);
    float ty = max(theta_y, 1e-4);
    float inv_r = length(vec2(c / tx, s / ty));
    float theta_rim = clamp(1.0 / max(inv_r, 1e-4), 0.05, kFisheyeMaxHalfAngle);
    float theta = radial_fraction * theta_rim;
    float st = sin(theta);
    return vec3(radius * st * c, radius * st * s, -radius * cos(theta));
}

bool lensEdgeLocal(vec4 lens_params, uint edge, out vec3 a, out vec3 b, out bool is_arrow) {
    uint shape = uint(lens_params.x + 0.5);
    is_arrow = false;

    if (shape == 0u) {
        if (edge >= 13u) {
            return false;
        }
        ivec2 e = PINHOLE_EDGES[edge];
        a = PINHOLE_PTS[e.x];
        b = PINHOLE_PTS[e.y];
        is_arrow = edge >= 8u;
        return true;
    }

    if (shape == 1u) {
        if (edge >= 17u) {
            return false;
        }
        ivec2 e = ORTHO_EDGES[edge];
        a = ORTHO_PTS[e.x];
        b = ORTHO_PTS[e.y];
        is_arrow = edge >= 12u;
        return true;
    }

    if (shape == 2u) {
        const uint kRingSegs = 24u;
        const uint kMeridianSegs = 5u;
        float tx = max(lens_params.y, 0.15);
        float ty = max(lens_params.z, 0.15);
        float r = lens_params.w > 0.0 ? lens_params.w : 0.75;

        if (edge < kRingSegs) {
            float phi0 = float(edge) * (kTwoPi / float(kRingSegs));
            float phi1 = float(edge + 1u) * (kTwoPi / float(kRingSegs));
            a = fisheyeDomePoint(1.0, phi0, tx, ty, r);
            b = fisheyeDomePoint(1.0, phi1, tx, ty, r);
            return true;
        }
        uint idx = edge - kRingSegs;
        if (idx < kRingSegs) {
            float phi0 = float(idx) * (kTwoPi / float(kRingSegs));
            float phi1 = float(idx + 1u) * (kTwoPi / float(kRingSegs));
            a = fisheyeDomePoint(0.55, phi0, tx, ty, r);
            b = fisheyeDomePoint(0.55, phi1, tx, ty, r);
            return true;
        }
        idx -= kRingSegs;
        if (idx < 4u * kMeridianSegs) {
            uint m = idx / kMeridianSegs;
            uint seg = idx % kMeridianSegs;
            float phi = float(m) * (0.5 * kPi);
            float s0 = float(seg) / float(kMeridianSegs);
            float s1 = float(seg + 1u) / float(kMeridianSegs);
            a = fisheyeDomePoint(s0, phi, tx, ty, r);
            b = fisheyeDomePoint(s1, phi, tx, ty, r);
            return true;
        }
        idx -= 4u * kMeridianSegs;
        if (idx < 4u) {
            float phi = (float(idx) + 0.5) * (0.5 * kPi);
            a = vec3(0.0);
            b = fisheyeDomePoint(1.0, phi, tx, ty, r);
            return true;
        }
        idx -= 4u;
        if (idx < 5u) {
            is_arrow = true;
            vec3 tail = vec3(0.0, 0.0, -r);
            vec3 tip = vec3(0.0, 0.0, -r * 1.55);
            float wing_z = -r * 1.32;
            float wing_w = r * 0.10;
            if (idx == 0u) {
                a = tail;
                b = tip;
            } else if (idx == 1u) {
                a = tip;
                b = vec3(-wing_w, 0.0, wing_z);
            } else if (idx == 2u) {
                a = tip;
                b = vec3(wing_w, 0.0, wing_z);
            } else if (idx == 3u) {
                a = tip;
                b = vec3(0.0, -wing_w, wing_z);
            } else {
                a = tip;
                b = vec3(0.0, wing_w, wing_z);
            }
            return true;
        }
        return false;
    }

    if (shape == 3u) {
        const uint kRingSegs = 24u;
        const uint kLatSegs = 16u;
        float r = lens_params.w > 0.0 ? lens_params.w : 0.55;

        if (edge < kRingSegs) {
            float phi0 = float(edge) * (kTwoPi / float(kRingSegs));
            float phi1 = float(edge + 1u) * (kTwoPi / float(kRingSegs));
            a = vec3(r * sin(phi0), 0.0, -r * cos(phi0));
            b = vec3(r * sin(phi1), 0.0, -r * cos(phi1));
            return true;
        }
        uint idx = edge - kRingSegs;
        if (idx < kRingSegs) {
            float phi0 = float(idx) * (kTwoPi / float(kRingSegs));
            float phi1 = float(idx + 1u) * (kTwoPi / float(kRingSegs));
            a = vec3(0.0, r * sin(phi0), -r * cos(phi0));
            b = vec3(0.0, r * sin(phi1), -r * cos(phi1));
            return true;
        }
        idx -= kRingSegs;
        if (idx < kRingSegs) {
            float phi0 = float(idx) * (kTwoPi / float(kRingSegs));
            float phi1 = float(idx + 1u) * (kTwoPi / float(kRingSegs));
            a = vec3(r * cos(phi0), r * sin(phi0), 0.0);
            b = vec3(r * cos(phi1), r * sin(phi1), 0.0);
            return true;
        }
        idx -= kRingSegs;
        if (idx < kLatSegs * 2u) {
            float sign_y = idx < kLatSegs ? 1.0 : -1.0;
            uint seg = idx % kLatSegs;
            float phi0 = float(seg) * (kTwoPi / float(kLatSegs));
            float phi1 = float(seg + 1u) * (kTwoPi / float(kLatSegs));
            float ring_r = r * 0.70710678;
            float ring_y = sign_y * r * 0.70710678;
            a = vec3(ring_r * sin(phi0), ring_y, -ring_r * cos(phi0));
            b = vec3(ring_r * sin(phi1), ring_y, -ring_r * cos(phi1));
            return true;
        }
        idx -= kLatSegs * 2u;
        if (idx < 5u) {
            is_arrow = true;
            vec3 tail = vec3(0.0, 0.0, -r);
            vec3 tip = vec3(0.0, 0.0, -r * 1.55);
            float wing_z = -r * 1.32;
            float wing_w = r * 0.12;
            if (idx == 0u) {
                a = tail;
                b = tip;
            } else if (idx == 1u) {
                a = tip;
                b = vec3(-wing_w, 0.0, wing_z);
            } else if (idx == 2u) {
                a = tip;
                b = vec3(wing_w, 0.0, wing_z);
            } else if (idx == 3u) {
                a = tip;
                b = vec3(0.0, -wing_w, wing_z);
            } else {
                a = tip;
                b = vec3(0.0, wing_w, wing_z);
            }
            return true;
        }
        return false;
    }

    return false;
}

void emitDegenerate() {
    ScreenPos = vec2(0.0);
    P0 = vec2(0.0);
    P1 = vec2(0.0);
    Color = vec4(0.0);
    Params = vec4(0.0, 1.0, 0.0, 1.0);
    ViewDepth = vec2(0.0);
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
}

bool segmentOutsidePanel(vec2 a, vec2 b, vec2 panel_pos, vec2 panel_size, float extent) {
    vec2 panel_min = panel_pos - vec2(extent);
    vec2 panel_max = panel_pos + panel_size + vec2(extent);
    vec2 seg_min = min(a, b);
    vec2 seg_max = max(a, b);
    return seg_max.x < panel_min.x || seg_max.y < panel_min.y ||
           seg_min.x > panel_max.x || seg_min.y > panel_max.y;
}

bool projectEquirect(vec3 view, vec2 panel_pos, vec2 panel_size, out vec2 screen, out float depth) {
    depth = length(view);
    if (depth <= 1e-6) {
        return false;
    }
    vec2 uv = lfs_equirect_uv(view / depth);
    vec2 ndc = 2.0 * uv - 1.0;
    screen = panel_pos + (ndc * 0.5 + 0.5) * panel_size;
    return true;
}

void main() {
    uint edge = uint(gl_VertexIndex) / 6u;
    uint corner = uint(gl_VertexIndex) % 6u;
    FrustumInstance inst = frustums.items[gl_InstanceIndex];

    vec3 local_a;
    vec3 local_b;
    bool is_arrow = false;
    if (!lensEdgeLocal(inst.lens_params, edge, local_a, local_b, is_arrow)) {
        emitDegenerate();
        return;
    }

    vec4 world_a = inst.model * vec4(local_a, 1.0);
    vec4 world_b = inst.model * vec4(local_b, 1.0);
    vec3 view_a = (pc.view * world_a).xyz;
    vec3 view_b = (pc.view * world_b).xyz;

    vec2 panel_pos = pc.viewport_panel.xy;
    vec2 panel_size = max(pc.viewport_panel.zw, vec2(1.0));
    vec2 render_size = max(pc.projection.xy, vec2(1.0));
    float cx = render_size.x * 0.5;
    float cy = render_size.y * 0.5;
    vec2 scale = panel_size / render_size;
    bool equirectangular = pc.params.w > 1.5;
    bool ortho = pc.params.w > 0.5 && pc.params.w < 1.5;

    // Orthographic projection has no singularity at the eye plane: geometry
    // behind the eye still projects, so only perspective clips against it.
    if (!equirectangular && !ortho) {
        const float kMinViewZ = -1e-4;
        bool a_behind = view_a.z >= kMinViewZ;
        bool b_behind = view_b.z >= kMinViewZ;
        if (a_behind && b_behind) {
            emitDegenerate();
            return;
        }
        if (a_behind) {
            float t = (kMinViewZ - view_a.z) / (view_b.z - view_a.z);
            view_a = mix(view_a, view_b, clamp(t, 0.0, 1.0));
            view_a.z = kMinViewZ;
        } else if (b_behind) {
            float t = (kMinViewZ - view_b.z) / (view_a.z - view_b.z);
            view_b = mix(view_b, view_a, clamp(t, 0.0, 1.0));
            view_b.z = kMinViewZ;
        }
    }

    vec2 screen_a;
    vec2 screen_b;
    float depth_a = 0.0;
    float depth_b = 0.0;
    if (equirectangular) {
        if (!projectEquirect(view_a, panel_pos, panel_size, screen_a, depth_a) ||
            !projectEquirect(view_b, panel_pos, panel_size, screen_b, depth_b)) {
            emitDegenerate();
            return;
        }
        float normalized_ax = (screen_a.x - panel_pos.x) / panel_size.x;
        float normalized_bx = (screen_b.x - panel_pos.x) / panel_size.x;
        if (abs(normalized_ax - normalized_bx) > 0.5) {
            emitDegenerate();
            return;
        }
    } else if (ortho) {
        float ortho_scale = max(pc.projection.z, 1.0e-6);
        screen_a = panel_pos + vec2(cx + view_a.x * ortho_scale, cy - view_a.y * ortho_scale) * scale;
        screen_b = panel_pos + vec2(cx + view_b.x * ortho_scale, cy - view_b.y * ortho_scale) * scale;
        // Signed view depth; shape_overlay.frag reads the same projection mode.
        depth_a = -view_a.z;
        depth_b = -view_b.z;
    } else {
        float perspective_depth_a = max(-view_a.z, 1.0e-6);
        float perspective_depth_b = max(-view_b.z, 1.0e-6);
        screen_a = panel_pos + vec2(cx + view_a.x * pc.projection.z / perspective_depth_a,
                                    cy - view_a.y * pc.projection.w / perspective_depth_a) * scale;
        screen_b = panel_pos + vec2(cx + view_b.x * pc.projection.z / perspective_depth_b,
                                    cy - view_b.y * pc.projection.w / perspective_depth_b) * scale;
        depth_a = max(-view_a.z, 0.0);
        depth_b = max(-view_b.z, 0.0);
    }

    float thickness = max(pc.params.z, 1.0);
    float extent = thickness * 0.5 + 2.0;
    if (segmentOutsidePanel(screen_a, screen_b, panel_pos, panel_size, extent)) {
        emitDegenerate();
        return;
    }
    vec2 delta = screen_b - screen_a;
    float len = length(delta);
    vec2 dir = (len > 1e-4) ? (delta / len) : vec2(1.0, 0.0);
    vec2 nrm = vec2(-dir.y, dir.x);

    float end_sel = QUAD[corner].x;
    float side = QUAD[corner].y;
    vec2 base = (end_sel < 0.5) ? (screen_a - dir * extent)
                                : (screen_b + dir * extent);
    vec2 screen = base + nrm * (side * extent);

    ScreenPos = screen;
    P0 = screen_a;
    P1 = screen_b;
    Color = is_arrow ? vec4(0.15, 0.8, 1.0, inst.color.a) : inst.color;
    Params = vec4(0.0, thickness, 0.0, 1.0);
    ViewDepth = vec2((end_sel < 0.5) ? depth_a : depth_b, 1.0);

    vec2 ndc = vec2((screen.x - panel_pos.x) / panel_size.x,
                    (screen.y - panel_pos.y) / panel_size.y) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
