#version 450
#extension GL_GOOGLE_include_directive : require
#define LFS_EQUIRECT_GLSL
#include "../../../../rendering/rasterizer/vulkan/shader/src/slang/equirect_projection.inc"
layout(location = 0) in vec2 TexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D u_environment;
layout(set = 0, binding = 1) uniform SkyboxShUniform {
    vec4 coeffs[16]; // xyz = RGB SH coeff k, w = unused
    ivec4 meta;      // x = degree (0..3)
} u_skybox;

layout(push_constant) uniform EnvPush {
    mat4 cam_to_world;       // upper-left mat3 = camera rotation; w col unused
    vec4 intrinsics;         // focal_x, focal_y, cx, cy (top-origin)
    vec4 viewport_exposure;  // viewport.xy, exposure, rotation_radians
    vec4 flags;              // x = is_equirectangular_view, y = is_skybox_sh, z = is_orthographic_view,
                             // w = skysphere texture bound (y set) or 8-bit display-referred map (y unset)
    vec4 rect_origin_size;   // framebuffer rect offset.xy, extent.xy (top-origin, immune to quad_flip_y)
} push;

vec3 rotate_y(vec3 v, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 eval_skybox_sh(vec3 d) {
    int deg = clamp(u_skybox.meta.x, 0, 3);
    vec3 rgb = vec3(0.5) + u_skybox.coeffs[0].rgb * 0.28209479177387814;
    if (deg >= 1) {
        const float C1 = 0.4886025119029199;
        rgb += u_skybox.coeffs[1].rgb * (-C1 * d.y);
        rgb += u_skybox.coeffs[2].rgb * (C1 * d.z);
        rgb += u_skybox.coeffs[3].rgb * (-C1 * d.x);
    }
    if (deg >= 2) {
        float xx = d.x * d.x;
        float yy = d.y * d.y;
        float zz = d.z * d.z;
        float xy = d.x * d.y;
        float yz = d.y * d.z;
        float xz = d.x * d.z;
        rgb += u_skybox.coeffs[4].rgb * (1.0925484305920792 * xy);
        rgb += u_skybox.coeffs[5].rgb * (-1.0925484305920792 * yz);
        rgb += u_skybox.coeffs[6].rgb * (0.31539156525252005 * (2.0 * zz - xx - yy));
        rgb += u_skybox.coeffs[7].rgb * (-1.0925484305920792 * xz);
        rgb += u_skybox.coeffs[8].rgb * (0.5462742152960396 * (xx - yy));
        if (deg >= 3) {
            rgb += u_skybox.coeffs[9].rgb * (-0.5900435899266435 * d.y * (3.0 * xx - yy));
            rgb += u_skybox.coeffs[10].rgb * (2.890611442640554 * xy * d.z);
            rgb += u_skybox.coeffs[11].rgb * (-0.4570457994644658 * d.y * (4.0 * zz - xx - yy));
            rgb += u_skybox.coeffs[12].rgb * (0.3731763325901154 * d.z * (2.0 * zz - 3.0 * xx - 3.0 * yy));
            rgb += u_skybox.coeffs[13].rgb * (-0.4570457994644658 * d.x * (4.0 * zz - xx - yy));
            rgb += u_skybox.coeffs[14].rgb * (1.445305721320277 * d.z * (xx - yy));
            rgb += u_skybox.coeffs[15].rgb * (-0.5900435899266435 * d.x * (xx - 3.0 * yy));
        }
    }
    return max(rgb, vec3(0.0));
}

vec3 ray_direction_local() {
    // Derive top-origin screen UV directly from gl_FragCoord + viewport rect so the
    // environment pass never inherits scene_image_flip_y from the shared screen quad.
    vec2 screen_uv = (gl_FragCoord.xy - push.rect_origin_size.xy) / max(push.rect_origin_size.zw, vec2(1.0));
    bool equirect = push.flags.x > 0.5;
    if (equirect) {
        return lfs_equirect_direction(screen_uv);
    }
    if (push.flags.z > 0.5) {
        return normalize(vec3(-push.intrinsics.x, -push.intrinsics.y, -1.0));
    }
    vec2 viewport = push.viewport_exposure.xy;
    vec2 pixel = screen_uv * viewport;
    vec2 centered = vec2(
        (pixel.x - push.intrinsics.z) / max(push.intrinsics.x, 1e-6),
        (push.intrinsics.w - pixel.y) / max(push.intrinsics.y, 1e-6));
    return normalize(vec3(centered, -1.0));
}

vec2 environment_uv(vec3 dir) {
    return lfs_equirect_uv(dir);
}

void main() {
    vec3 local_dir = ray_direction_local();
    mat3 rot = mat3(push.cam_to_world);
    vec3 world_dir = normalize(rot * local_dir);
    world_dir = normalize(rotate_y(world_dir, push.viewport_exposure.w));

    vec3 color;
    if (push.flags.y > 0.5) {
        if (push.flags.w > 0.5) {
            vec2 uv = environment_uv(world_dir);
            uv.x = fract(uv.x);
            uv.y = clamp(uv.y, 0.0, 1.0);
            color = textureLod(u_environment, uv, 0.0).rgb;
        } else {
            color = eval_skybox_sh(world_dir);
        }
        color = max(color * exp2(push.viewport_exposure.z), vec3(0.0));
    } else {
        vec2 uv = environment_uv(world_dir);
        uv.x = fract(uv.x);
        uv.y = clamp(uv.y, 0.0, 1.0);
        color = textureLod(u_environment, uv, 0.0).rgb;
        color *= exp2(push.viewport_exposure.z);
        if (push.flags.w > 0.5) {
            color = clamp(color, 0.0, 1.0); // 8-bit maps already hold display colors
        } else {
            color = aces_tonemap(color);
            color = pow(color, vec3(1.0 / 2.2));
        }
    }
    outColor = vec4(color, 1.0);
}
