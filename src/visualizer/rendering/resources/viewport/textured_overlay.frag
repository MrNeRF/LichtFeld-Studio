#version 450
layout(set = 0, binding = 0) uniform sampler2D overlayTexture;
layout(set = 1, binding = 0) uniform sampler2D u_splat_depth;
layout(location = 0) in vec2 TexCoord;
layout(location = 1) in vec2 ViewDepth; // x = view_depth, y = depth_test (> 0.5 enables occlusion)
layout(location = 0) out vec4 FragColor;
layout(push_constant) uniform TexturedOverlayPush {
    vec4 tint_opacity;
    vec4 effects;
    // x,y: viewport origin in framebuffer pixels.
    // z,w: viewport size in framebuffer pixels.
    vec4 viewport_rect;
    // x: depth_available (1.0 = sample splat depth, 0.0 = skip occlusion),
    // y: flip-y for depth UV (1.0 = flip),
    // z: unused,
    // w: projection mode (1.0 = orthographic: view depth is signed).
    vec4 depth_params;
    // Valid-region UV for padded splat depth: xy = scale, zw = clamp max.
    vec4 uv_region;
    // Zero for linear depth; otherwise clip-z/clip-w projection coefficients.
    vec4 ndc_to_view_coeffs;
} u;

// Depth values at or above this bound represent background.
const float kMaxValidDepth = 1.0e9;
const float kBackgroundDepth = kMaxValidDepth;

// Orthographic view depth is signed: the eye setback renders geometry at and
// behind the eye plane. Perspective depth is positive.
bool validSurfaceDepth(float depth, bool orthographic) {
    return depth < kMaxValidDepth && (orthographic ? depth > -kMaxValidDepth : depth > 0.0);
}

void main() {
    // Hard depth occlusion against the splat surface so the frustum thumbnail
    // hides behind dense splats. (The wireframe in shape_overlay soft-fades
    // instead, to keep the outline readable through the scene.) ViewDepth.y
    // explicitly enables depth testing so UI overlays skip occlusion while
    // world-space quads at genuine orthographic ViewDepth.x == 0.0 are tested.
    bool orthographic = abs(u.depth_params.w - 1.0) < 0.5;
    bool has_view_depth = ViewDepth.y > 0.5 && (orthographic || ViewDepth.x > 0.0);
    if (u.depth_params.x > 0.5 && has_view_depth) {
        vec2 vp = max(u.viewport_rect.zw, vec2(1.0));
        vec2 uv = (gl_FragCoord.xy - u.viewport_rect.xy) / vp;
        if (u.depth_params.y > 0.5) {
            uv.y = 1.0 - uv.y;
        }
        uv = min(uv * u.uv_region.xy, u.uv_region.zw);
        float splat_depth = texture(u_splat_depth, uv).r;
        if (abs(u.ndc_to_view_coeffs.z) + abs(u.ndc_to_view_coeffs.w) > 0.0) {
            // Hardware clear depth is background, not a surface one unit away.
            if (splat_depth >= 1.0) {
                splat_depth = kBackgroundDepth;
            } else {
                vec4 p = u.ndc_to_view_coeffs;
                splat_depth = (p.y - splat_depth * p.w) / (p.x - splat_depth * p.z);
            }
        }
        if (validSurfaceDepth(splat_depth, orthographic) && ViewDepth.x > splat_depth + 0.01) {
            discard;
        }
    }

    vec4 sampled = texture(overlayTexture, TexCoord);
    vec3 rgb = mix(sampled.rgb, u.tint_opacity.rgb, clamp(u.effects.x, 0.0, 1.0));
    rgb = mix(rgb, vec3(0.5), clamp(u.effects.y, 0.0, 1.0));
    FragColor = vec4(rgb, sampled.a * clamp(u.tint_opacity.a, 0.0, 1.0));
}
