/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#version 450
layout(set = 0, binding = 0) uniform sampler2D sceneTexture;
layout(location = 0) in vec2 TexCoord;
layout(location = 0) out vec4 FragColor;

layout(push_constant) uniform ScenePush {
    vec2 uv_scale;
    vec2 uv_clamp_max;
} pc;

vec4 sampleScene(vec2 uv) {
    return texture(sceneTexture, clamp(uv, vec2(0.0), pc.uv_clamp_max));
}

void main() {
    const float strength = 0.18;
    vec2 uv = min(TexCoord * pc.uv_scale, pc.uv_clamp_max);
    vec2 texel = 1.0 / vec2(textureSize(sceneTexture, 0));
    vec4 center = sampleScene(uv);
    float c_a = center.a;
    if (c_a <= 1e-4) {
        FragColor = vec4(0.0);
        return;
    }
    vec4 left = sampleScene(uv - vec2(texel.x, 0.0));
    vec4 right = sampleScene(uv + vec2(texel.x, 0.0));
    vec4 up = sampleScene(uv - vec2(0.0, texel.y));
    vec4 down = sampleScene(uv + vec2(0.0, texel.y));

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
    FragColor = vec4(final_rgb * c_a, c_a);
}
