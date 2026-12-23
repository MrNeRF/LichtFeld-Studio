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
        if (z > 0.0 && z < 1e9)
            q = max(q, 1.0 / z);
    }
    return q;
}

#ifndef LFS_CAMERA_ATMOSPHERE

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
    float shrink; // Squared texels that the pyramid has already blurred.
    float lift; // Raises the rim, which bilinear reads soften.
    int first; // Entries of this kernel in DISK_MASS.
    int count;
};
const DiskKernel DISK_SLIGHT = DiskKernel(0.0, 0.0, 0, 25);
const DiskKernel DISK_FINE = DiskKernel(2.0, 6.0, 25, 57);
const DiskKernel DISK_COARSE = DiskKernel(3.0, 6.0, 82, 57);

// Sum of disk_node() over all taps for q = 4/8, 5/8, ...
const float DISK_MASS[139] = float[](
    // DISK_SLIGHT
    1.0, 1.5, 2.0, 2.5, 3.3431458, 4.343146, 5.343146, 6.343146, 7.343146, 8.343145, 9.454602, 11.454602, 13.111456,
    14.611456, 16.111456, 17.797749, 19.797749, 21.797749, 24.388071, 26.388071, 28.388071, 30.54366, 33.54366,
    36.35737, 38.85737,
    // DISK_FINE
    1.0, 2.0249264, 2.9137418, 3.6766734, 5.134007, 6.698456, 8.031402, 9.191653, 10.228558, 11.599075, 13.023285,
    16.038815, 18.204336, 19.919485, 21.471312, 23.249792, 25.443819, 27.68422, 30.786142, 32.99301, 35.057896,
    37.263195, 40.63535, 43.603207, 46.06817, 48.578068, 51.56775, 54.739468, 58.11325, 62.236317, 65.23134, 68.16473,
    71.051315, 75.47551, 79.61414, 83.12241, 87.45612, 90.921555, 94.79922, 99.21079, 104.343, 108.47528, 112.45435,
    116.8726, 121.823105, 126.892136, 131.88742, 137.07408, 141.5057, 146.298, 151.6536, 158.1648, 163.39574, 168.4345,
    174.1189, 179.62874, 185.64673,
    // DISK_COARSE
    1.0, 1.7609527, 2.472761, 3.1346998, 4.350505, 5.723579, 6.9821296, 8.145862, 9.234039, 10.546952, 11.943084,
    14.739652, 16.853165, 18.600925, 20.224188, 22.06086, 24.289034, 26.554081, 29.63202, 31.872469, 33.992577,
    36.251675, 39.628124, 42.631172, 45.153496, 47.712883, 50.729458, 53.925728, 57.32506, 61.45995, 64.49308,
    67.46747, 70.39614, 74.83174, 78.986404, 82.52174, 86.87177, 90.36436, 94.264946, 98.69476, 103.83991, 107.99197,
    111.990974, 116.42615, 121.388664, 126.470375, 131.47942, 136.67888, 141.12741, 145.9335, 151.29971, 157.81665,
    163.05885, 168.10986, 173.804, 179.32407, 185.35094);

float disk_node(float q, float d, DiskKernel kernel) {
    return clamp(q - d + 0.5, 0.0, 1.0) * (1.0 + kernel.lift * d * d / square(max(q * q + kernel.shrink, 1.0)));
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
    return mix(disk_node(float(i) / 8.0, d, kernel) / DISK_MASS[kernel.first + i - 4],
               disk_node(float(i + 1) / 8.0, d, kernel) / DISK_MASS[kernel.first + i - 3], x - float(i));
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
