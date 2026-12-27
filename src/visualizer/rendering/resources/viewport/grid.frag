#version 450
layout(location = 0) in vec3 rayOrigin;
layout(location = 1) in vec3 rayDir;
layout(location = 0) out vec4 FragColor;
struct GridUniform {
    mat4 view_projection;
    vec4 view_position_plane;
    vec4 opacity_ortho;
    vec4 pivot_radius;
    vec4 camera_forward;
    vec4 ray_origin;
    vec4 ray_origin_x;
    vec4 ray_origin_y;
    vec4 ray_dir;
    vec4 ray_dir_x;
    vec4 ray_dir_y;
};
layout(std430, set = 0, binding = 0) readonly buffer GridUniforms {
    GridUniform grids[];
} grid_buffer;
layout(set = 1, binding = 0) uniform sampler2D u_scene_depth;
layout(push_constant) uniform GridPush {
    ivec4 index_pad;
    vec4 viewport_rect;
    vec4 depth_params;
    vec4 uv_region;
    vec4 ndc_to_view_coeffs;
} push;

const vec4 planes[3] = vec4[3](
    vec4(1.0, 0.0, 0.0, 0.0),
    vec4(0.0, 1.0, 0.0, 0.0),
    vec4(0.0, 0.0, 1.0, 0.0)
);

// Axis colours match the navigation gizmo.
const vec3 kAxisColors[3] = vec3[3](
    vec3(0.89, 0.15, 0.21),
    vec3(0.54, 0.86, 0.20),
    vec3(0.17, 0.48, 0.87)
);

const int axis0[3] = int[3](1, 0, 0);
const int axis1[3] = int[3](2, 2, 1);

const vec3 kLineColor = vec3(0.58, 0.64, 0.74);
const float kMinorAlpha = 0.32;
const float kMajorAlpha = 0.7;
const float kAxisAlpha = 1.0;
// Lines closer than this many pixels are not drawn; each decade fades in above it.
const float kMinSpacingPx = 8.0;

bool intersectPlane(inout float t, vec3 pos, vec3 dir, vec4 plane, bool orthographic) {
    float d = dot(dir, plane.xyz);
    if (abs(d) < 1e-06) {
        return false;
    }

    float n = -(dot(pos, plane.xyz) + plane.w) / d;
    // Perspective rays only hit planes in front of the eye. Orthographic views
    // render geometry at and behind the eye plane, so signed t is valid there.
    if (!orthographic && n < 0.0) {
        return false;
    }

    t = n;
    return true;
}

// Coverage of lines `widthPx` wide every `spacing` world units, filtered over the pixel footprint
// along each plane axis: lines thinner than a pixel keep their average brightness instead of
// breaking up, and lines closer than two pixels fade to their average coverage instead of moire.
float lineCoverage(vec2 pos, vec2 worldPerPx, float spacing, float widthPx) {
    vec2 footprint = worldPerPx / spacing;
    vec2 target = min(widthPx * footprint, vec2(1.0));
    vec2 drawn = clamp(target, footprint, vec2(0.5));
    vec2 edge = footprint * 1.5;
    vec2 dist = abs(fract(pos / spacing + 0.5) - 0.5) * 2.0;
    vec2 cov = (1.0 - smoothstep(drawn - edge, drawn + edge, dist)) * clamp(target / drawn, 0.0, 1.0);
    cov = mix(cov, target, clamp(footprint * 2.0 - 1.0, 0.0, 1.0));
    return mix(cov.x, 1.0, cov.y);
}

// The same filter for the single line through the origin along each plane axis.
vec2 axisCoverage(vec2 pos, vec2 worldPerPx, float widthPx) {
    vec2 distPx = abs(pos) / worldPerPx;
    float drawn = max(widthPx, 1.0);
    return (1.0 - smoothstep(vec2(drawn * 0.5 - 0.75), vec2(drawn * 0.5 + 0.75), distPx)) * min(widthPx, 1.0);
}

// x = log10(spacing / kMinSpacingPx): a decade fades in as a minor level, then becomes major.
float levelAlpha(float x) {
    return mix(kMinorAlpha * smoothstep(0.0, 1.0, x), kMajorAlpha, smoothstep(1.0, 2.0, x));
}

vec4 over(vec4 src, vec4 dst) {
    float a = src.a + dst.a * (1.0 - src.a);
    vec3 rgb = (src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / max(a, 1e-6);
    return vec4(rgb, a);
}

float calcDepth(vec3 p) {
    GridUniform u = grid_buffer.grids[push.index_pad.x];
    vec4 v = u.view_projection * vec4(p, 1.0);
    return v.z / v.w;
}

bool validSceneViewDepth(float d, bool orthographic) {
    if (isnan(d) || isinf(d) || d >= 1.0e9) {
        return false;
    }
    return orthographic ? d > -1.0e9 : d > 0.0;
}

void main() {
    GridUniform u = grid_buffer.grids[push.index_pad.x];
    int plane = clamp(int(u.view_position_plane.w), 0, 2);
    bool orthographic = u.opacity_ortho.y > 0.5;
    vec3 p = rayOrigin;
    vec3 v = normalize(rayDir);
    // A perspective camera on the grid plane projects the same axis over the whole
    // image. Camera navigation often reaches this exact pose (the first SLAM frame).
    // Orthographic ray origins vary across the image, so the eye position says
    // nothing there: that view degenerates only when its rays run along the plane.
    bool degenerate = orthographic
                          ? abs(dot(v, planes[plane].xyz)) < 1e-5
                          : abs(dot(u.view_position_plane.xyz, planes[plane].xyz)) < 1e-5;
    if (degenerate) {
        discard;
    }

    float t;
    if (!intersectPlane(t, p, v, planes[plane], orthographic)) {
        discard;
    }

    vec3 worldPos = p + v * t;
    vec2 pos = plane == 0 ? worldPos.yz : (plane == 1 ? worldPos.xz : worldPos.xy);
    vec2 ddx = dFdx(pos);
    vec2 ddy = dFdy(pos);
    vec2 worldPerPx = max(vec2(length(vec2(ddx.x, ddy.x)), length(vec2(ddx.y, ddy.y))), vec2(1e-20));

    // Soft horizon: fade out where the view ray grazes the plane. Orthographic rays are all
    // parallel, so there is no horizon and the floor fade alone bounds the grid.
    float horizon = orthographic ? 1.0 : smoothstep(0.0, 0.18, abs(dot(v, planes[plane].xyz)));
    float fade = horizon * clamp(u.opacity_ortho.x, 0.0, 1.0);
    // The grid is a floor under the orbit pivot that dissolves outward.
    vec3 pivot = u.pivot_radius.xyz;
    vec3 pivotOnPlane = pivot - planes[plane].xyz * dot(pivot, planes[plane].xyz);
    float radius = max(u.pivot_radius.w, 1e-6);
    float radial = 1.0 - smoothstep(0.1 * radius, radius, length(worldPos - pivotOnPlane));

    float lod = log2(max(worldPerPx.x, worldPerPx.y) * kMinSpacingPx) * 0.30103;
    float firstLevel = floor(lod) + 1.0;
    float gridAlpha = 0.0;
    for (int k = 0; k < 3; ++k) {
        float level = firstLevel + float(k);
        gridAlpha = max(gridAlpha, lineCoverage(pos, worldPerPx, pow(10.0, level), 1.0) * levelAlpha(level - lod));
    }

    // Axes reach further out than the grid lines.
    float axisRadial = sqrt(radial);
    vec2 axisCov = axisCoverage(pos, worldPerPx, 2.0);
    vec4 color = vec4(kLineColor, gridAlpha * radial);
    color = over(vec4(kAxisColors[axis0[plane]], axisCov.y * kAxisAlpha * axisRadial), color);
    color = over(vec4(kAxisColors[axis1[plane]], axisCov.x * kAxisAlpha * axisRadial), color);
    color.a *= fade;
    if (color.a < 1.0 / 255.0) {
        discard;
    }
    float depth = calcDepth(worldPos);
    if (depth < 0.0 || depth > 1.0) {
        discard;
    }
    // Depth-test against Gaussian splat / point-cloud depth even when no opaque meshes
    // populate the hardware depth attachment. Hardware depth testing remains active for meshes.
    if (push.depth_params.x > 0.5) {
        vec2 vp = max(push.viewport_rect.zw, vec2(1.0));
        vec2 uv = (gl_FragCoord.xy - push.viewport_rect.xy) / vp;
        if (push.depth_params.y > 0.5) {
            uv.y = 1.0 - uv.y;
        }
        uv = min(max(uv, vec2(0.0)) * push.uv_region.xy, push.uv_region.zw);
        float sceneDepth = texture(u_scene_depth, uv).r;
        bool depthIsNdc = push.depth_params.z > 0.5;
        bool depthOrtho = push.depth_params.w > 0.5;
        bool hasNdcToView = abs(push.ndc_to_view_coeffs.z) + abs(push.ndc_to_view_coeffs.w) > 0.0;
        if (depthIsNdc && !hasNdcToView) {
            if (!isnan(sceneDepth) && !isinf(sceneDepth) &&
                sceneDepth >= 0.0 && sceneDepth < 1.0 &&
                depth >= sceneDepth) {
                discard;
            }
        } else {
            if (hasNdcToView) {
                if (isnan(sceneDepth) || isinf(sceneDepth) || sceneDepth < 0.0 || sceneDepth >= 1.0) {
                    sceneDepth = 1.0e9;
                } else {
                    vec4 c = push.ndc_to_view_coeffs;
                    float denom = c.x - sceneDepth * c.z;
                    sceneDepth = abs(denom) > 1e-12 ? (c.y - sceneDepth * c.w) / denom : 1.0e9;
                }
            }
            // rayOrigin lies on the eye plane (cam_pos in perspective, perpendicular offset in ortho),
            // so t * dot(v, camera_forward) matches view-space depth without far-origin cancellation.
            float gridViewDepth = t * dot(v, u.camera_forward.xyz);
            if (validSceneViewDepth(sceneDepth, depthOrtho) && gridViewDepth >= sceneDepth) {
                discard;
            }
        }
    }
    FragColor = color;
    gl_FragDepth = depth;
}
