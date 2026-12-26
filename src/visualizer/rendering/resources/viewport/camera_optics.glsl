/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Lens inputs shared by haze (camera_dof.frag, which defines LFS_CAMERA_ATMOSPHERE)
// and depth of field (camera_dof.comp, camera_dof_resolve.frag).
//
// Push constants, one 128-byte range. Byte offsets:
//   0 origin, 8 extent, 16 depth_uv, 32 optics, 48 flags, 52 render_scale, 56 chromatic
//   haze:           64 air, 80 atmosphere, 96 camera_rotation, 112 atmosphere_origin
//   depth of field: 64 radius_limit, 68 pass_arg, 72 half_extent, rest unused

layout(set = 0, binding = 0) uniform sampler2D scene_color;
layout(set = 0, binding = 1) uniform sampler2D framebuffer_depth;
layout(set = 0, binding = 2) uniform sampler2D splat_depth;

layout(push_constant) uniform Optics {
    ivec2 origin;
    ivec2 extent; // Target pixels.
    vec4 depth_uv;
    vec4 optics; // perspective: inverse focus, pupil*fy, near, far; orthographic: focus, slope*ortho_scale (haze: ortho_scale), near, far
    uint flags; // bit 0: linear splat depth available, bit 1: flip depth Y, bit 2: sRGB attachment, bit 3: chromatic pass, bit 4: atmosphere pass, bit 5: orthographic projection
    float render_scale; // Target pixels per output pixel. A whole number for depth of field.
    vec2 chromatic; // Haze reads principal-point offset (perspective) or oblique shear (orthographic) here.
#ifdef LFS_CAMERA_ATMOSPHERE
    vec4 air; // Display color and strength.
    vec4 atmosphere; // Clear distance, signed reciprocal range, bank scale, turbulence.
    vec4 camera_rotation;
    vec4 atmosphere_origin; // Camera position relative to the wind, in range units; variation.
#else
    float radius_limit; // Largest blur radius, output pixels.
    int pass_arg; // Mip level, or the dilate axis.
    vec2 half_extent; // Aperture cell of this render, in pupil radii. 0 = the whole disk.
#endif
} pc;

ivec2 valid_pixel(ivec2 p) {
    return clamp(p, ivec2(0), pc.extent - 1);
}

bool is_orthographic() {
    return (pc.flags & 32u) != 0u;
}

float ortho_depth(ivec2 p) {
    p = valid_pixel(p);
    float d = texelFetch(framebuffer_depth, pc.origin + p, 0).r;
    float z = d < 1.0 ? mix(pc.optics.z, pc.optics.w, d) : 1e30;
    if ((pc.flags & 1u) != 0u) {
        vec2 uv = (vec2(p) + 0.5) / vec2(pc.extent);
        if ((pc.flags & 2u) != 0u)
            uv.y = 1.0 - uv.y;
        float s = texture(splat_depth, min(uv * pc.depth_uv.xy, pc.depth_uv.zw)).r;
        if (s > -1e9 && s < 1e9)
            z = min(z, s);
    }
    return z;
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
        // Negative view depth encodes semi-transparent 3DGS fringe depth (ignored by
        // perspective mesh occlusion/picking). Only use it where no opaque mesh wrote depth.
        if (z > 0.0 && z < 1e9)
            q = max(q, 1.0 / z);
        else if (z < 0.0 && z > -1e9 && d >= 1.0)
            q = -1.0 / z;
    }
    return q;
}

#ifndef LFS_CAMERA_ATMOSPHERE

// Depth of field averages light, so it uses the exact sRGB curve.
// Haze keeps the 2.2 curve that defines its look.
vec3 srgb_to_linear_exact(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec3 linear_to_srgb_exact(vec3 c) {
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

vec3 srgb_to_linear(vec3 c) {
    if ((pc.flags & 4u) != 0u)
        return c;
    return srgb_to_linear_exact(c);
}

vec3 linear_to_srgb(vec3 c) {
    if ((pc.flags & 4u) != 0u)
        return c;
    return linear_to_srgb_exact(c);
}

// Reads scene_color as premultiplied linear radiance + coverage alpha.
// For opaque viewports (alpha == 1.0) this equals vec4(srgb_to_linear(c.rgb), 1.0).
// For transparent premultiplied viewports (alpha < 1.0) it unpremultiplies display RGB
// before exact sRGB->linear decoding and re-multiplies by coverage so radiance, coverage,
// and blur radius filter consistently through every DoF pyramid and resolve stage.
vec4 read_scene_premul_linear(ivec2 pixel) {
    vec4 c = texelFetch(scene_color, pixel, 0);
    float a = clamp(c.a, 0.0, 1.0);
    if (a <= 1e-4)
        return vec4(0.0);
    if ((pc.flags & 4u) != 0u)
        return vec4(max(c.rgb, vec3(0.0)), a);
    vec3 straight = a < 0.9999 ? clamp(c.rgb / a, vec3(0.0), vec3(1.0)) : c.rgb;
    return vec4(srgb_to_linear_exact(straight) * a, a);
}

const float TINY = 6.103515625e-5; // Smallest normal half float. Less counts as empty.

float square(float x) {
    return x * x;
}

bool inside(ivec2 p, ivec2 size) {
    return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, size));
}

// Size of the grid whose texels cover 2^level output pixels.
ivec2 level_size(int level) {
    return (pc.extent / int(pc.render_scale) + (1 << level) - 1) >> level;
}

// Bilinear read at a position in texels. The padding beyond the used size gets weight 0.
vec4 read_level(sampler2D image, vec2 position, int lod, ivec2 size) {
    return textureLod(image, clamp(position, vec2(0.5), vec2(size) - 0.5) / vec2(textureSize(image, lod)), float(lod));
}

// 4-tap non-negative cubic B-spline upsample in texel coordinates of `lod`.
// Strictly C2-continuous (no Mach bands), exact partition of unity, zero padding leak.
vec4 read_level_bspline(sampler2D image, vec2 position, int lod, ivec2 size) {
    vec2 tc = position - 0.5;
    vec2 base = floor(tc);
    vec2 f = tc - base;
    vec2 omf = 1.0 - f;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 w0 = (omf * omf * omf) * (1.0 / 6.0);
    vec2 w1 = (3.0 * f3 - 6.0 * f2 + 4.0) * (1.0 / 6.0);
    vec2 w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * (1.0 / 6.0);
    vec2 w3 = f3 * (1.0 / 6.0);
    vec2 s0 = w0 + w1;
    vec2 s1 = w2 + w3;
    vec2 lo = vec2(0.5);
    vec2 hi = vec2(size) - 0.5;
    vec2 inv_tex = 1.0 / vec2(textureSize(image, lod));
    vec2 p0 = clamp(base - 0.5 + w1 / s0, lo, hi) * inv_tex;
    vec2 p1 = clamp(base + 1.5 + w3 / s1, lo, hi) * inv_tex;
    float fl = float(lod);
    vec4 row0 = s0.x * textureLod(image, vec2(p0.x, p0.y), fl) +
                s1.x * textureLod(image, vec2(p1.x, p0.y), fl);
    vec4 row1 = s0.x * textureLod(image, vec2(p0.x, p1.y), fl) +
                s1.x * textureLod(image, vec2(p1.x, p1.y), fl);
    return s0.y * row0 + s1.y * row1;
}

// Signed blur radius in output pixels: negative in front of the focus plane.
// The only place that converts from target pixels.
float signed_radius(ivec2 p) {
    float cell = max(pc.half_extent.x, pc.half_extent.y);
    if (is_orthographic()) {
        float z = ortho_depth(p);
        if (z >= 1e9)
            return pc.radius_limit;
        float radius = pc.optics.y * (z - pc.optics.x) / pc.render_scale;
        return clamp(cell > 0.0 ? cell * radius : radius, -pc.radius_limit, pc.radius_limit);
    }
    float radius = pc.optics.y * (pc.optics.x - reciprocal_depth(p)) / pc.render_scale;
    return clamp(cell > 0.0 ? cell * radius : radius, -pc.radius_limit, pc.radius_limit);
}

// Share of a surface that the pyramids blur. The full-resolution loop blurs the rest.
float pyramid_share(float radius) {
    float share = smoothstep(2.5, 3.5, radius);
    return share < 1.0 / 1024.0 ? 0.0 : share;
}

// The far layer filters radii as inverse squares. A thin object then keeps its own blur before a farther surface.
float far_moment(float radius) {
    return square(pc.radius_limit / radius);
}

// Weight in the background layer. A near surface counts less the nearer it is, without a step at the
// focus plane, so it only shows where nothing farther is in reach. The scale suits half floats.
const float BACKGROUND_FULL = 32768.0;
float background_weight(float signed_r) {
    return BACKGROUND_FULL / square(square(1.0 + max(-signed_r, 0.0)));
}

struct DiskKernel {
    float shrink; // Squared texels that the pyramid and upsampling have already blurred.
    int first; // Entries of this kernel in DISK_MASS.
    int count;
};
const DiskKernel DISK_SLIGHT = DiskKernel(0.0, 0, 25); // Full-resolution, q <= 3.5.
const DiskKernel DISK_NEAR_FINE = DiskKernel(2.0, 0, 57); // Tent + B-spline at L0 (var 2.083).
const DiskKernel DISK_NEAR_COARSE = DiskKernel(2.5, 0, 57); // Tent + B-spline at L>=1 (tuned for L1/L2 accuracy).
const DiskKernel DISK_FAR_FINE = DiskKernel(0.5, 0, 41); // Box + bilinear at L0 (var 0.42).
const DiskKernel DISK_FAR_COARSE = DiskKernel(1.0, 0, 41); // Box + B-spline at L>=1 (var 1.00).

// Sum of flat anti-aliased disk_node() over x^2 + y^2 < 64 for q = 4/8, 5/8, ..., 60/8.
// Entries 0..24 match x^2 + y^2 < 16 (DISK_SLIGHT); entries 0..40 match x^2 + y^2 < 36 (DISK_FAR_*).
const float DISK_MASS[57] = float[](
    1.0, 1.5, 2.0, 2.5, 3.3431458, 4.3431458, 5.3431458, 6.3431458,
    7.3431458, 8.3431458, 9.4546019, 11.454602, 13.111456, 14.611456, 16.111456, 17.797748,
    19.797748, 21.797748, 24.38807, 26.38807, 28.38807, 30.54366, 33.54366, 36.357369,
    38.857369, 41.372524, 44.200182, 47.200182, 50.423094, 54.267505, 57.267505, 60.267505,
    63.267505, 67.460194, 71.430756, 74.930756, 79.126525, 82.626525, 86.499108, 90.851493,
    95.851493, 99.981549, 103.98155, 108.38511, 113.24143, 118.24143, 123.20322, 128.35083,
    132.85083, 137.66012, 142.9713, 149.32686, 154.55186, 159.62567, 165.2913, 170.8093,
    176.8093);

float disk_node(float q, float d) {
    return clamp(q - d + 0.5, 0.0, 1.0);
}

// Radius in eighths of a texel. Exactly 4 up to half a texel, where the disk is one pixel.
float disk_position(float radius, DiskKernel kernel) {
    return 8.0 * max(sqrt(max(radius * radius - kernel.shrink, 0.0)), 0.5);
}

int disk_entry(float position, DiskKernel kernel) {
    return clamp(int(position), 4, kernel.count + 2);
}

// Mixing two normalised nodes, not their masses, keeps the sum over all taps at 1 for every radius.
float disk(float radius, float d, DiskKernel kernel) {
    float x = disk_position(radius, kernel);
    int i = disk_entry(x, kernel);
    float f = clamp(x - float(i), 0.0, 1.0);
    return mix(disk_node(float(i) / 8.0, d) / DISK_MASS[kernel.first + i - 4],
               disk_node(float(i + 1) / 8.0, d) / DISK_MASS[kernel.first + i - 3], f);
}

bool uses_rectangle() {
    return pc.half_extent.x > 0.0;
}

// Integral beyond x >= 0 of a box of half width e blurred by a box of half width g.
float box_tail(float x, float e, float g) {
    float wide = max(e, g);
    float narrow = min(e, g);
    if (x <= wide - narrow)
        return 0.5 - 0.5 * x / wide;
    return square(max(wide + narrow - x, 0.0)) / (8.0 * wide * narrow);
}

// Weight of the tap k texels away along one axis, for half extent e. All taps sum to 1.
// The full-resolution loop also softens the edge, which hides the gaps between aperture samples.
float box_axis(float e, int k, bool soft) {
    float d = abs(float(k));
    if (!soft)
        return clamp(e + 0.5 - d, 0.0, 1.0) / max(2.0 * e, e + 0.5);
    if (e <= 0.25)
        return k == 0 ? 1.0 : 0.0;
    float g = min(min(max(e, 3.0 * e - 2.0), max(3.0 - e, 1.5)), max(4.5 - e, 1.0));
    return k == 0 ? 1.0 - 2.0 * box_tail(0.5, e, g) : box_tail(d - 0.5, e, g) - box_tail(d + 0.5, e, g);
}

vec2 box_axes(float radius, ivec2 offset, DiskKernel kernel) {
    vec2 e = radius * pc.half_extent / max(pc.half_extent.x, pc.half_extent.y);
    bool soft = kernel == DISK_SLIGHT;
    return vec2(box_axis(e.x, offset.x, soft), box_axis(e.y, offset.y, soft));
}

// Light that a source of this radius spreads to a tap. Radius and offset in tap spacings.
float footprint(float radius, ivec2 offset, DiskKernel kernel) {
    if (!uses_rectangle())
        return disk(radius, length(vec2(offset)), kernel);
    vec2 axes = box_axes(radius, offset, kernel);
    return axes.x * axes.y;
}

// Part of the footprint inside the frame. Dividing by it assumes the scene continues outside.
float retained_mass(float radius, ivec2 p, ivec2 size, int spacing, int reach, DiskKernel kernel) {
    if (all(greaterThanEqual(p, ivec2(reach * spacing))) && all(lessThan(p, size - reach * spacing)))
        return 1.0;
    if (uses_rectangle()) {
        vec2 axes = vec2(0.0);
        for (int k = -reach; k <= reach; ++k) {
            ivec2 tap = p + k * spacing;
            axes += box_axes(radius, ivec2(k), kernel) *
                    vec2(greaterThanEqual(tap, ivec2(0))) * vec2(lessThan(tap, size));
        }
        return axes.x * axes.y;
    }
    float mass = 0.0;
    for (int y = -reach; y <= reach; ++y)
        for (int x = -reach; x <= reach; ++x)
            if (inside(p + spacing * ivec2(x, y), size))
                mass += disk(radius, length(vec2(x, y)), kernel);
    return mass;
}

// The back layer only gets the coverage that the front layer leaves, so alpha never exceeds 1.
vec4 under(vec4 front, vec4 back) {
    return front + back * min(1.0, max(1.0 - front.a, 0.0) / max(back.a, 1e-6));
}

#endif
