// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
static const uint LFS_LOCAL_SIZE_X = 256;
static const uint LFS_PUSH_CONSTANT_SIZE = 56;
struct UndistortParams {
    float src_fx, src_fy, src_cx, src_cy, dst_fx, dst_fy, dst_cx, dst_cy;
    int src_width, src_height, dst_width, dst_height, model_type;
    float distortion[12];
    int num_distortion;
    // undistort_radial_branch() on the host: rays from branch_maximum on fold back.
    float branch_bound, branch_maximum;
    int view;
    float view_rotation[9];
};
struct WarpPush {
#ifdef LFS_WARP_GPU_PROGRAM
    Ptr<uint8_t, Access.Read> input;
    Ptr<float, Access.ReadWrite> output;
    Ptr<int, Access.ReadWrite> validity;
    Ptr<UndistortParams, Access.Read> camera;
#else
    // The existing Vulkan finalizer consumes scalar device addresses. Metal's
    // module reflection needs typed pointers; both layouts remain 56 bytes.
    uint64_t input, output, validity, camera;
#endif
    int width, height, channels, mode, inverse, reserved;
};
[[vk::push_constant]] ConstantBuffer<WarpPush> pc;
float hypot(float x, float y) { return sqrt(x * x + y * y); }
static const float PIXEL_CENTER_OFFSET = 0.5f;
static const float NEWTON_EPSILON = 1e-6f;
static const int MAX_NEWTON_ITERATIONS = 20;
static const float INVERSE_RESIDUAL_PIXELS = 5.0e-4f;
// Float32 Newton stalls near 6e-4 px at 8k image scales; accepting up to 1e-2 px keeps
// those pixels valid while the geometric error stays far below sampling resolution.
static const float INVERSE_ACCEPT_PIXELS = 1.0e-2f;
static const float INVERSE_JACOBIAN_STEP = 1.0e-4f;
static const float INVERSE_MAX_STEP = 2.0f;
static const float COLMAP_MIN_SCALE = 0.2f;
static const float COLMAP_MAX_SCALE = 2.0f;
static const int AREA_QUADRATURE = 8;
static const int MAX_ADAPTIVE_QUADRATURE = 64;
static const float MIN_SIGNED_WEIGHT_RATIO = 1.0e-4f;
static const float EVALUATION_MIN_COVERAGE = 0.999f;

#include "distortion_model.slangh"

float2 source_position(float pixel_x, float pixel_y, UndistortParams p) {
    const float nx = (pixel_x - p.dst_cx) / p.dst_fx;
    const float ny = (pixel_y - p.dst_cy) / p.dst_fy;
    float dx, dy;
    if (p.view != 0) {
        const float3 ray = float3(
            p.view_rotation[0] * nx + p.view_rotation[1] * ny + p.view_rotation[2],
            p.view_rotation[3] * nx + p.view_rotation[4] * ny + p.view_rotation[5],
            p.view_rotation[6] * nx + p.view_rotation[7] * ny + p.view_rotation[8]);
        if (p.model_type == 3) {
            dx = atan2(ray.x, ray.z);
            dy = atan2(ray.y, length(ray.xz));
        } else {
            const float radius = length(ray.xy);
            const float scale = radius > 0 ? atan2(radius, ray.z) / radius : 0;
            thin_prism_fisheye_from_theta_point(ray.x * scale, ray.y * scale, p.distortion,
                p.model_type == 2 ? min(p.num_distortion, 4) : p.num_distortion, dx, dy);
        }
    } else {
        apply_distortion(nx, ny, p.model_type, p.distortion, p.num_distortion, dx, dy);
    }
    return float2(dx * p.src_fx + p.src_cx - 0.5f, dy * p.src_fy + p.src_cy - 0.5f);
}

// Moves a tap that leaves a panorama over the pole or the seam back onto it. Crossing a pole turns half the
// width, which in an odd-width panorama ends between two columns: `halfway` asks for the mean of x and x + 1.
bool remap_tap(inout int x, inout int y, out bool halfway, int width, int height, bool panorama) {
    halfway = false;
    if (x >= 0 && x < width && y >= 0 && y < height)
        return true;
    if (!panorama)
        return false;
    while (y < 0 || y >= height) {
        y = y < 0 ? -1 - y : height - 1 - (y - height);
        if ((uint(width) & 1u) != 0u) {
            if (halfway)
                ++x;
            halfway = !halfway;
        }
        x += width / 2;
    }
    // Wrap the Lanczos halo using nonnegative operands on both sides of the seam.
    if (x < 0)
        x = width - 1 - int(uint(-(x + 1)) % uint(width));
    else if (x >= width)
        x = int(uint(x) % uint(width));
    return true;
}

// Mode bits 0..7 select the operation; bit 8 identifies RGB8 storage.
// Keep WarpPush at 56 bytes on Vulkan and Metal. Vulkan byte storage uses
// aligned word reads so it does not require optional shaderInt8 arithmetic.
#ifdef LFS_WARP_GPU_PROGRAM
typedef Ptr<uint8_t, Access.Read> ImageSource;
#else
#include "byte_read.slangh"
typedef uint64_t ImageSource;
#endif
#ifndef LFS_WARP_GPU_PROGRAM
[SpecializationConstant] const uint warpMode = 0;
[SpecializationConstant] const uint warpInverse = 0;
[SpecializationConstant] const uint warpChannels = 3;
[SpecializationConstant] const uint warpModel = 0;
#define WARP_MODE int(warpMode)
#define WARP_INVERSE int(warpInverse)
#define WARP_CHANNELS int(warpChannels)
#else
#define WARP_MODE pc.mode
#define WARP_INVERSE pc.inverse
#define WARP_CHANNELS pc.channels
#endif
float read_image_sample(ImageSource source, int index) {
    if ((WARP_MODE & 256) != 0) {
#ifdef LFS_WARP_GPU_PROGRAM
        return float(uint(source[index])) / 255.0f;
#else
        return float(loadByte(source, uint64_t(index))) / 255.0f;
#endif
    }
    return ((Ptr<float, Access.Read>)source)[index];
}
ImageSource offset_image_source(ImageSource source, int elements) {
    return source + elements * ((WARP_MODE & 256) != 0 ? 1u : 4u);
}

// The forward resampling of core/device/lens_sampling.hpp, which the CPU, CUDA and HIP paths compile.
// One texel of a plane. A pole crossing of an odd-width panorama lands between two columns.
float load_tap(ImageSource plane, const int x, const int y, const bool halfway, const int width, const int stride) {
    const float value = read_image_sample(plane, y * stride + x);
    return halfway ? 0.5f * (value + read_image_sample(plane, y * stride + int(uint(x + 1) % uint(width)))) : value;
}

// Rounds down to a pixel index. Coordinates past the int range land outside the image on their own side.
bool floor_coordinate_to_int(const float value, const int extent, out int result) {
    result = 0;
    if (!isfinite(value))
        return false;
    const float rounded_down = floor(value);
    if (rounded_down <= -2147483648.0f)
        result = -2;
    else if (rounded_down >= 2147483648.0f)
        result = extent + 1;
    else
        result = int(rounded_down);
    return true;
}

float bilinear_sample_renormalized(
    ImageSource src,
    const int width, const int height,
    const float sx, const float sy,
    const bool positive_only, const bool panorama) {
    int x0, y0;
    if (!floor_coordinate_to_int(sx, width, x0) || !floor_coordinate_to_int(sy, height, y0))
        return 0.0f;
    const float fx = sx - float(x0);
    const float fy = sy - float(y0);
    float value = 0.0f;
    float weight_sum = 0.0f;
    for (int dy = 0; dy < 2; ++dy) {
        const float wy = dy == 0 ? 1.0f - fy : fy;
        for (int dx = 0; dx < 2; ++dx) {
            int x = x0 + dx;
            int y = y0 + dy;
            bool halfway;
            if (!remap_tap(x, y, halfway, width, height, panorama))
                continue;
            const float sample = load_tap(src, x, y, halfway, width, width);
            if (!isfinite(sample) || (positive_only && sample <= 0.0f))
                continue;
            const float wx = dx == 0 ? 1.0f - fx : fx;
            const float weight = wx * wy;
            value += sample * weight;
            weight_sum += weight;
        }
    }
    if (weight_sum > 1.0e-8f)
        return value / weight_sum;
    if (positive_only)
        return 0.0f;
    int nearest_x, nearest_y;
    if (!floor_coordinate_to_int(sx + 0.5f, width, nearest_x) ||
        !floor_coordinate_to_int(sy + 0.5f, height, nearest_y))
        return 0.0f;
    bool halfway;
    if (!remap_tap(nearest_x, nearest_y, halfway, width, height, panorama)) {
        nearest_x = min(max(nearest_x, 0), width - 1);
        nearest_y = min(max(nearest_y, 0), height - 1);
    }
    return load_tap(src, nearest_x, nearest_y, halfway, width, width);
}

// Lanczos-3 weights of the taps floor - 2 .. floor + 3 at the fraction `frac` past the floor.
void lanczos3_weights(const float frac, out float w[6]) {
    if (frac < 1.0e-6f || frac >= 1.0f - 1.0e-6f) {
        const int center = frac < 0.5f ? 2 : 3;
        for (int i = 0; i < 6; ++i)
            w[i] = i == center ? 1.0f : 0.0f;
        return;
    }
    static const float PI_OVER_3 = 1.04719755119659774615f;
    static const float SQRT3_OVER_2 = 0.86602540378443864676f;
    static const float THREE_OVER_PI2 = 0.30396355092701331433f;

    // The kernel is even, so the weights at frac are those at 1 - frac in reverse. Evaluating the smaller
    // fraction keeps the sines clear of cancellation next to the upper tap, which a border sample that
    // renormalizes over the small remaining weights would amplify.
    const bool mirrored = frac > 0.5f;
    const float f = mirrored ? 1.0f - frac : frac;

    // sin(pi*(f-k)) = (-1)^k * sin(pi*f), and sin(pi*f) = 3*s - 4*s^3 for s = sin(pi/3*f). The angle stays
    // below pi/6, where these series are exact in float; shader sines may only be good to 2^-11.
    const float angle = PI_OVER_3 * f;
    const float a2 = angle * angle;
    const float s = angle * (1.0f + a2 * (-1.0f / 6.0f + a2 * (1.0f / 120.0f + a2 * (-1.0f / 5040.0f + a2 / 362880.0f))));
    const float c = 1.0f + a2 * (-0.5f + a2 * (1.0f / 24.0f + a2 * (-1.0f / 720.0f + a2 / 40320.0f)));
    const float s_pi = s * (3.0f - 4.0f * s * s);
    const float scale = THREE_OVER_PI2 * s_pi;

    const float n0 = scale * (SQRT3_OVER_2 * c - 0.5f * s);
    const float n1 = scale * (-(SQRT3_OVER_2 * c + 0.5f * s));
    const float n2 = scale * s;

    const float d0 = f + 2.0f;
    const float d1 = f + 1.0f;
    const float d2 = f;
    const float d3 = f - 1.0f;
    const float d4 = f - 2.0f;
    const float d5 = f - 3.0f;

    const float w0 = n0 / (d0 * d0);
    const float w1 = n1 / (d1 * d1);
    const float w2 = n2 / (d2 * d2);
    const float w3 = n0 / (d3 * d3);
    const float w4 = n1 / (d4 * d4);
    const float w5 = n2 / (d5 * d5);
    w[0] = mirrored ? w5 : w0;
    w[1] = mirrored ? w4 : w1;
    w[2] = mirrored ? w3 : w2;
    w[3] = mirrored ? w2 : w3;
    w[4] = mirrored ? w1 : w4;
    w[5] = mirrored ? w0 : w5;
}

bool lanczos3_sample(
    ImageSource src,
    const int width, const int height, const int channels,
    const float sx, const float sy,
    out float values[4], out float absolute_inside, out float absolute_full, const bool panorama) {
    values = {0.0f, 0.0f, 0.0f, 0.0f};
    absolute_inside = 0.0f;
    absolute_full = 0.0f;
    int base_x, base_y;
    if (!floor_coordinate_to_int(sx, width, base_x) || !floor_coordinate_to_int(sy, height, base_y))
        return false;
    float weights_x[6];
    float weights_y[6];
    lanczos3_weights(sx - float(base_x), weights_x);
    lanczos3_weights(sy - float(base_y), weights_y);

    const int plane = width * height;
    if (base_x >= 2 && base_x + 3 < width && base_y >= 2 && base_y + 3 < height) {
        float sum_wx = 0.0f;
        float sum_wy = 0.0f;
        float abs_wx = 0.0f;
        float abs_wy = 0.0f;
        for (int i = 0; i < 6; ++i) {
            sum_wx += weights_x[i];
            sum_wy += weights_y[i];
            abs_wx += abs(weights_x[i]);
            abs_wy += abs(weights_y[i]);
        }
        const float signed_total = sum_wx * sum_wy;
        const float absolute_total = abs_wx * abs_wy;
        if (abs(signed_total) > MIN_SIGNED_WEIGHT_RATIO * absolute_total) {
            absolute_inside = absolute_total;
            absolute_full = absolute_total;
            const float inverse_wx = 1.0f / sum_wx;
            const float inverse_wy = 1.0f / sum_wy;
            for (int j = 0; j < 6; ++j) {
                const int row = (base_y - 2 + j) * width + base_x - 2;
                const float weight_y = weights_y[j] * inverse_wy;
                for (int channel = 0; channel < channels; ++channel) {
                    float row_sum = 0.0f;
                    for (int i = 0; i < 6; ++i)
                        row_sum = mad(weights_x[i] * inverse_wx, read_image_sample(src, channel * plane + row + i), row_sum);
                    values[channel] = mad(weight_y, row_sum, values[channel]);
                }
            }
            return true;
        }
    }

    float weighted[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float signed_inside = 0.0f;
    for (int j = 0; j < 6; ++j) {
        for (int i = 0; i < 6; ++i) {
            int x = base_x + i - 2;
            int y = base_y + j - 2;
            const float weight = weights_x[i] * weights_y[j];
            absolute_full += abs(weight);
            bool halfway;
            if (!remap_tap(x, y, halfway, width, height, panorama))
                continue;
            signed_inside += weight;
            absolute_inside += abs(weight);
            for (int channel = 0; channel < channels; ++channel)
                weighted[channel] += load_tap(offset_image_source(src, channel * plane), x, y, halfway, width, width) * weight;
        }
    }

    if (abs(signed_inside) > MIN_SIGNED_WEIGHT_RATIO * absolute_inside) {
        for (int channel = 0; channel < channels; ++channel)
            values[channel] = weighted[channel] / signed_inside;
        return true;
    }

    for (int channel = 0; channel < channels; ++channel) {
        values[channel] = bilinear_sample_renormalized(
            offset_image_source(src, channel * plane), width, height, sx, sy, false, panorama);
    }
    return false;
}

int quadrature_count_for_span(const float span) {
    if (!isfinite(span) || span <= 1.15f)
        return 2; // 2-point Gauss-Legendre (exact to degree 3)
    if (span <= 2.25f)
        return 3; // 3-point Gauss-Legendre (exact to degree 5)
    if (span >= float(MAX_ADAPTIVE_QUADRATURE))
        return MAX_ADAPTIVE_QUADRATURE;
    return max(4, int(ceil(span)));
}

void quadrature_node(const int q, const int index, out float position, out float weight) {
    if (q == 2) {
        static const float GL2_OFFSET = 0.28867513459481288225f; // 1 / (2 * sqrt(3))
        position = index == 0 ? 0.5f - GL2_OFFSET : 0.5f + GL2_OFFSET;
        weight = 0.5f;
        return;
    }
    if (q == 3) {
        static const float GL3_OFFSET = 0.38729833462074168852f; // sqrt(3/5) / 2
        position = index == 0 ? 0.5f - GL3_OFFSET : (index == 1 ? 0.5f : 0.5f + GL3_OFFSET);
        weight = index == 1 ? 8.0f / 18.0f : 5.0f / 18.0f;
        return;
    }
    const float inverse_q = 1.0f / float(q);
    position = (float(index) + 0.5f) * inverse_q;
    weight = inverse_q;
}

bool is_panorama(const UndistortParams params) {
    return params.view != 0 && params.model_type == 3;
}

// Source pixels one destination pixel covers along each of its axes.
float2 pixel_source_span(const int ox, const int oy, const UndistortParams params, const bool panorama) {
    const float fx = float(ox);
    const float fy = float(oy);
    float2 along_x = source_position(fx + 1.0f, fy + 0.5f, params) - source_position(fx, fy + 0.5f, params);
    float2 along_y = source_position(fx + 0.5f, fy + 1.0f, params) - source_position(fx + 0.5f, fy, params);
    if (panorama) {
        const float src_w = float(params.src_width);
        const float half_w = 0.5f * src_w;
        if (along_x.x > half_w)
            along_x.x -= src_w;
        else if (along_x.x < -half_w)
            along_x.x += src_w;
        if (along_y.x > half_w)
            along_y.x -= src_w;
        else if (along_y.x < -half_w)
            along_y.x += src_w;
    }
    float2 span = float2(length(along_x), length(along_y));
    if (panorama) {
        // Near a panorama pole a face pixel spans 1 / cos(latitude) columns even if
        // edge midpoints straddle the pole; keep the exact latitude floor on longitude.
        const float nx = (fx + 0.5f - params.dst_cx) / params.dst_fx;
        const float ny = (fy + 0.5f - params.dst_cy) / params.dst_fy;
        const float x = params.view_rotation[0] * nx + params.view_rotation[1] * ny + params.view_rotation[2];
        const float y = params.view_rotation[3] * nx + params.view_rotation[4] * ny + params.view_rotation[5];
        const float z = params.view_rotation[6] * nx + params.view_rotation[7] * ny + params.view_rotation[8];
        const float cos_latitude = length(float2(x, z)) / sqrt(x * x + y * y + z * z);
        const float columns = max(params.src_fx / params.dst_fx, params.src_fy / params.dst_fy) /
                              max(cos_latitude, 1.0f / float(MAX_ADAPTIVE_QUADRATURE));
        span.x = max(span.x, columns);
        if (cos_latitude < 0.25f)
            span.y = max(span.y, columns);
    }
    return span;
}

bool valid_normal(const float3 normal) {
    return isfinite(normal.x) && isfinite(normal.y) && isfinite(normal.z) && dot(normal, normal) >= 0.25f;
}

// Normalizes a mean of unit normals, or clears it where the normals it averages cancel.
bool normalize_normal(inout float3 normal) {
    const float norm_sq = dot(normal, normal);
    if (!isfinite(norm_sq) || norm_sq < 0.25f) {
        normal = float3(0.0f);
        return false;
    }
    normal *= 1.0f / sqrt(norm_sq);
    return true;
}

float3 load_normal_tap(ImageSource src, const int plane, const int x, const int y, const bool halfway, const int width) {
    return float3(load_tap(src, x, y, halfway, width, width),
                  load_tap(offset_image_source(src, plane), x, y, halfway, width, width),
                  load_tap(offset_image_source(src, 2 * plane), x, y, halfway, width, width));
}

bool sample_valid_normal(ImageSource src, const int width, const int height,
                         const float sx, const float sy, const bool panorama, out float3 normal) {
    normal = float3(0.0f);
    const int plane = width * height;
    // Nearest texel must be valid (mirrors the prior resize to prevent neutral-sky bleed).
    int nearest_x, nearest_y;
    if (!floor_coordinate_to_int(sx + 0.5f, width, nearest_x) ||
        !floor_coordinate_to_int(sy + 0.5f, height, nearest_y))
        return false;
    bool nearest_halfway;
    if (!remap_tap(nearest_x, nearest_y, nearest_halfway, width, height, panorama) ||
        !valid_normal(load_normal_tap(src, plane, nearest_x, nearest_y, nearest_halfway, width)))
        return false;

    int x0, y0;
    if (!floor_coordinate_to_int(sx, width, x0) || !floor_coordinate_to_int(sy, height, y0))
        return false;
    const float fx = sx - float(x0);
    const float fy = sy - float(y0);
    float weight_sum = 0.0f;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int x = x0 + dx;
            int y = y0 + dy;
            bool halfway;
            if (!remap_tap(x, y, halfway, width, height, panorama))
                continue;
            const float3 texel = load_normal_tap(src, plane, x, y, halfway, width);
            if (!valid_normal(texel))
                continue;
            const float weight = (dx == 0 ? 1.0f - fx : fx) * (dy == 0 ? 1.0f - fy : fy);
            normal += texel * weight;
            weight_sum += weight;
        }
    }
    if (weight_sum <= 1.0e-8f)
        return false;
    normal *= 1.0f / weight_sum;
    return normalize_normal(normal);
}

// Area samples of one pixel and what they add up to.
static const int AREA_NONNEGATIVE = 0, AREA_DEPTH = 1, AREA_NORMAL = 2;
struct AreaAccumulator {
    float result[4];
    int valid_samples;
};

bool accumulate_bilinear(ImageSource src, const int width, const int height, const int channels,
                         const float sx, const float sy, const bool panorama, inout AreaAccumulator sum) {
    int x0, y0;
    if (!floor_coordinate_to_int(sx, width, x0) || !floor_coordinate_to_int(sy, height, y0))
        return false;
    const bool interior = x0 >= 0 && x0 < width - 1 && y0 >= 0 && y0 < height - 1;
    const float fx = sx - float(x0);
    const float fy = sy - float(y0);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;
    for (int channel = 0; channel < channels; ++channel) {
        const ImageSource plane = offset_image_source(src, channel * width * height);
        if (interior) {
            const int row = y0 * width + x0;
            const float s00 = read_image_sample(plane, row);
            const float s10 = read_image_sample(plane, row + 1);
            const float s01 = read_image_sample(plane, row + width);
            const float s11 = read_image_sample(plane, row + width + 1);
            if (isfinite(s00) && isfinite(s10) && isfinite(s01) && isfinite(s11)) {
                sum.result[channel] += mad(w00, s00, mad(w10, s10, mad(w01, s01, w11 * s11)));
                continue;
            }
        }
        sum.result[channel] += bilinear_sample_renormalized(plane, width, height, sx, sy, false, panorama);
    }
    return true;
}

void accumulate_area_sample(ImageSource src, const int width, const int height, const int channels, const int mode,
                            const float sx, const float sy, const bool panorama, inout AreaAccumulator sum) {
    if (mode == AREA_DEPTH) {
        const float sample = bilinear_sample_renormalized(src, width, height, sx, sy, true, panorama);
        if (sample > 0.0f && isfinite(sample)) {
            sum.result[0] += sample;
            ++sum.valid_samples;
        }
    } else if (mode == AREA_NORMAL) {
        float3 normal;
        if (sample_valid_normal(src, width, height, sx, sy, panorama, normal)) {
            for (int axis = 0; axis < 3; ++axis)
                sum.result[axis] += normal[axis];
            ++sum.valid_samples;
        }
    } else if (accumulate_bilinear(src, width, height, channels, sx, sy, panorama, sum)) {
        ++sum.valid_samples;
    }
}

// Writes the area mean, or zero where no sample was valid. A normal needs half of its samples.
void store_area_pixel(Ptr<float, Access.ReadWrite> dst, const int output_index, const int output_plane,
                      const int channels, const int mode, const int total_samples, const bool converged,
                      AreaAccumulator sum) {
    if (!converged || sum.valid_samples <= 0 ||
        (mode == AREA_NORMAL && 2 * sum.valid_samples < total_samples)) {
        for (int channel = 0; channel < channels; ++channel)
            dst[channel * output_plane + output_index] = 0.0f;
        return;
    }
    for (int channel = 0; channel < channels; ++channel)
        sum.result[channel] /= float(sum.valid_samples);
    if (mode == AREA_NORMAL) {
        float3 normal = float3(sum.result[0], sum.result[1], sum.result[2]);
        normalize_normal(normal);
        for (int axis = 0; axis < 3; ++axis)
            sum.result[axis] = normal[axis];
    }
    for (int channel = 0; channel < channels; ++channel)
        dst[channel * output_plane + output_index] = sum.result[channel];
}

void undistort_image_kernel(
    ImageSource src,
    Ptr<float, Access.ReadWrite> dst,
    const int channels,
    const int ox, const int oy,
    const UndistortParams params) {
    if (ox >= params.dst_width || oy >= params.dst_height)
        return;
    const bool panorama = is_panorama(params);
    const float2 span = pixel_source_span(ox, oy, params, panorama);
    const int qx_count = quadrature_count_for_span(span.x);
    const int qy_count = quadrature_count_for_span(span.y);

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int qy = 0; qy < qy_count; ++qy) {
        float offset_y, weight_y;
        quadrature_node(qy_count, qy, offset_y, weight_y);
        // Sum each row separately to bound rounding at polar pixels
        // with thousands of quadrature nodes.
        float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int qx = 0; qx < qx_count; ++qx) {
            float offset_x, weight_x;
            quadrature_node(qx_count, qx, offset_x, weight_x);
            const float2 source = source_position(float(ox) + offset_x, float(oy) + offset_y, params);
            float sample[4];
            float absolute_inside, absolute_full;
            lanczos3_sample(src, params.src_width, params.src_height, channels,
                            source.x, source.y, sample, absolute_inside, absolute_full, panorama);
            for (int channel = 0; channel < channels; ++channel)
                row[channel] = mad(sample[channel], weight_x, row[channel]);
        }
        for (int channel = 0; channel < channels; ++channel)
            result[channel] = mad(row[channel], weight_y, result[channel]);
    }

    const int output_index = oy * params.dst_width + ox;
    const int output_plane = params.dst_width * params.dst_height;
    for (int channel = 0; channel < channels; ++channel)
        dst[channel * output_plane + output_index] = result[channel];
}

void radial_mapping(const float r, const UndistortParams params,
                    out float value, out float derivative, out float denominator) {
    const bool fisheye = params.model_type != 0;
    const float s = r * r;
    const float k1 = params.num_distortion > 0 ? params.distortion[0] : 0.0f;
    const float k2 = params.num_distortion > 1 ? params.distortion[1] : 0.0f;
    const float k3 = params.num_distortion > 2 ? params.distortion[2] : 0.0f;
    const float k4 = fisheye && params.num_distortion > 3 ? params.distortion[3] : 0.0f;
    const float numerator = 1.0f + s * (k1 + s * (k2 + s * (k3 + s * k4)));
    const float dn = k1 + s * (2.0f * k2 + s * (3.0f * k3 + s * 4.0f * k4));
    const bool rational = !fisheye && params.num_distortion >= 6;
    denominator = rational ? 1.0f + s * (params.distortion[3] + s * (params.distortion[4] + s * params.distortion[5])) : 1.0f;
    const float dd = rational ? params.distortion[3] + s * (2.0f * params.distortion[4] + s * 3.0f * params.distortion[5]) : 0.0f;
    const float radial = numerator / denominator;
    value = r * radial;
    derivative = radial + 2.0f * s * (dn - radial * dd) / denominator;
}

void inverse_forward(const float x, const float y, const UndistortParams params, const bool prism,
                     out float dx, out float dy) {
    if (prism)
        thin_prism_fisheye_from_theta_point(x, y, params.distortion, params.num_distortion, dx, dy);
    else
        apply_distortion(x, y, params.model_type, params.distortion, params.num_distortion, dx, dy);
}

// The branch-aware inverse of undistort.cu. Rays past the first turning point of the radial map,
// or past the horizon, have no inverse; the host computes that branch once per warp.
bool inverse_distortion(
    const float xd, const float yd, const UndistortParams params,
    out float ux, out float uy) {
    ux = xd;
    uy = yd;
    const float infinity = asfloat(0x7f800000u);
    const bool fisheye = params.model_type != 0;
    const bool prism = params.model_type == 4;
    const int offset = params.num_distortion >= 6 ? 6 : 3;
    bool coupled = !fisheye &&
                   ((params.num_distortion > offset && params.distortion[offset] != 0.0f) ||
                    (params.num_distortion > offset + 1 && params.distortion[offset + 1] != 0.0f));
    if (prism) {
        for (int i = 4; i < params.num_distortion; ++i)
            coupled = coupled || params.distortion[i] != 0.0f;
    }
    const float bound = params.branch_bound;
    const float maximum = params.branch_maximum;
    const float rd = sqrt(xd * xd + yd * yd);
    if (!isfinite(rd) || (!coupled && rd >= maximum))
        return false;
    if (rd < 1e-8f)
        return true;
    const float px = params.src_fx * xd;
    const float py = params.src_fy * yd;
    const float pixel_scale = sqrt(px * px + py * py) / rd;
    float lo = 0.0f;
    float hi = bound;
    if (!isfinite(hi)) {
        hi = max(1.0f, 2.0f * rd);
        for (int i = 0; i < 32; ++i) {
            float value, derivative, denominator;
            radial_mapping(hi, params, value, derivative, denominator);
            if (value >= rd)
                break;
            hi *= 2.0f;
        }
    }
    float r = isfinite(maximum) ? rd * (bound / maximum) : rd;
    r = min(r, hi);
    if (rd >= maximum) {
        // nextafter(bound, 0): a finite fold bound is positive.
        r = asfloat(asuint(bound) - 1u);
    } else {
        float previous_error_px = infinity;
        for (int i = 0; i < 40; ++i) {
            float value, derivative, denominator;
            radial_mapping(r, params, value, derivative, denominator);
            const float residual = value - rd;
            const float error_px = abs(residual) * pixel_scale;
            if (error_px <= INVERSE_RESIDUAL_PIXELS ||
                (error_px <= INVERSE_ACCEPT_PIXELS && error_px >= previous_error_px))
                break;
            previous_error_px = error_px;
            if (residual < 0.0f)
                lo = r;
            else
                hi = r;
            const float next = r - residual / derivative;
            r = next > lo && next < hi ? next : 0.5f * (lo + hi);
        }
    }
    if (!coupled) {
        float value, derivative, denominator;
        radial_mapping(r, params, value, derivative, denominator);
        if (!(r < bound) || !isfinite(value) ||
            abs(value - rd) * pixel_scale > INVERSE_ACCEPT_PIXELS)
            return false;
        const float scale = (fisheye ? tan(r) : r) / rd;
        ux = xd * scale;
        uy = yd * scale;
        return isfinite(ux) && isfinite(uy);
    }
    ux = xd * r / rd;
    uy = yd * r / rd;

    // Coupled roots must converge in pixels inside the first radial branch with det J > 0.
    // Prism refinement stays in theta coordinates so a horizon seed does not overflow tan(theta).
    float previous_error_px = infinity;
    for (int iter = 0; iter <= MAX_NEWTON_ITERATIONS; ++iter) {
        float eval_x, eval_y;
        inverse_forward(ux, uy, params, prism, eval_x, eval_y);
        const float rx = eval_x - xd;
        const float ry = eval_y - yd;
        const float error_px = hypot(rx * params.src_fx, ry * params.src_fy);
        if (!isfinite(error_px))
            return false;
        float xp_x, xp_y, xm_x, xm_y;
        float yp_x, yp_y, ym_x, ym_y;
        inverse_forward(ux + INVERSE_JACOBIAN_STEP, uy, params, prism, xp_x, xp_y);
        inverse_forward(ux - INVERSE_JACOBIAN_STEP, uy, params, prism, xm_x, xm_y);
        inverse_forward(ux, uy + INVERSE_JACOBIAN_STEP, params, prism, yp_x, yp_y);
        inverse_forward(ux, uy - INVERSE_JACOBIAN_STEP, params, prism, ym_x, ym_y);
        const float inverse_step = 0.5f / INVERSE_JACOBIAN_STEP;
        const float j00 = (xp_x - xm_x) * inverse_step;
        const float j10 = (xp_y - xm_y) * inverse_step;
        const float j01 = (yp_x - ym_x) * inverse_step;
        const float j11 = (yp_y - ym_y) * inverse_step;
        const float det = j00 * j11 - j01 * j10;
        if (!isfinite(det) || abs(det) < NEWTON_EPSILON)
            return false;
        const bool stalled = error_px <= INVERSE_ACCEPT_PIXELS && error_px >= previous_error_px;
        if (error_px <= INVERSE_RESIDUAL_PIXELS || stalled || iter == MAX_NEWTON_ITERATIONS) {
            const float radius = hypot(ux, uy);
            if (error_px > INVERSE_ACCEPT_PIXELS || det <= 0.0f || !(radius < bound))
                return false;
            if (prism && radius > 1e-8f) {
                const float scale = tan(radius) / radius;
                ux *= scale;
                uy *= scale;
            }
            return isfinite(ux) && isfinite(uy);
        }
        previous_error_px = error_px;
        float step_x = (j11 * rx - j01 * ry) / det;
        float step_y = (-j10 * rx + j00 * ry) / det;
        if (!isfinite(step_x) || !isfinite(step_y))
            return false;
        const float step_length = max(abs(step_x), abs(step_y));
        if (step_length > INVERSE_MAX_STEP) {
            step_x *= INVERSE_MAX_STEP / step_length;
            step_y *= INVERSE_MAX_STEP / step_length;
        }
        ux -= step_x;
        uy -= step_y;
    }
    return false;
}

void distort_image_to_source_kernel(
    ImageSource src,
    Ptr<float, Access.ReadWrite> dst,
    Ptr<int, Access.ReadWrite> validity,
    const int channels,
    const int ox, const int oy,
    const UndistortParams params) {
    if (ox >= params.src_width || oy >= params.src_height)
        return;

    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float absolute_inside_sum = 0.0f;
    float absolute_full_sum = 0.0f;
    bool converged = true;
    for (int qy = 0; qy < AREA_QUADRATURE && converged; ++qy) {
        for (int qx = 0; qx < AREA_QUADRATURE; ++qx) {
            const float pixel_x = float(ox) +
                                  (float(qx) + 0.5f) / AREA_QUADRATURE;
            const float pixel_y = float(oy) +
                                  (float(qy) + 0.5f) / AREA_QUADRATURE;
            const float xd = (pixel_x - params.src_cx) / params.src_fx;
            const float yd = (pixel_y - params.src_cy) / params.src_fy;
            float ux, uy;
            if (!inverse_distortion(xd, yd, params, ux, uy)) {
                converged = false;
                break;
            }
            const float sx = ux * params.dst_fx + params.dst_cx - PIXEL_CENTER_OFFSET;
            const float sy = uy * params.dst_fy + params.dst_cy - PIXEL_CENTER_OFFSET;
            if (!isfinite(sx) || !isfinite(sy)) {
                converged = false;
                break;
            }
            float sample[4];
            float absolute_inside, absolute_full;
            if (!lanczos3_sample(
                    src, params.dst_width, params.dst_height, channels,
                    sx, sy, sample, absolute_inside, absolute_full, false)) {
                converged = false;
                break;
            }
            absolute_inside_sum += absolute_inside;
            absolute_full_sum += absolute_full;
            for (int channel = 0; channel < channels; ++channel)
                result[channel] += sample[channel];
        }
    }

    const int output_index = oy * params.src_width + ox;
    const int output_plane = params.src_width * params.src_height;
    const float coverage = absolute_full_sum > 0.0f
                               ? absolute_inside_sum / absolute_full_sum
                               : 0.0f;
    if (!converged || coverage < EVALUATION_MIN_COVERAGE) {
        validity[output_index] = 0;
        for (int channel = 0; channel < channels; ++channel)
            dst[channel * output_plane + output_index] = 0.0f;
        return;
    }

    validity[output_index] = 1;
    static const float inverse_samples = 1.0f / (AREA_QUADRATURE * AREA_QUADRATURE);
    for (int channel = 0; channel < channels; ++channel)
        dst[channel * output_plane + output_index] = result[channel] * inverse_samples;
}

void undistort_area_kernel(
    ImageSource src,
    Ptr<float, Access.ReadWrite> dst,
    const int channels,
    const int mode,
    const int ox, const int oy,
    const UndistortParams params) {
    if (ox >= params.dst_width || oy >= params.dst_height)
        return;
    const bool panorama = is_panorama(params);
    const float2 span = pixel_source_span(ox, oy, params, panorama);
    const int qx_count = quadrature_count_for_span(span.x);
    const int qy_count = quadrature_count_for_span(span.y);
    const float inverse_qx = 1.0f / float(qx_count);
    const float inverse_qy = 1.0f / float(qy_count);

    AreaAccumulator sum = {{0.0f, 0.0f, 0.0f, 0.0f}, 0};
    for (int qy = 0; qy < qy_count; ++qy) {
        const float pixel_y = float(oy) + (float(qy) + 0.5f) * inverse_qy;
        for (int qx = 0; qx < qx_count; ++qx) {
            const float pixel_x = float(ox) + (float(qx) + 0.5f) * inverse_qx;
            const float2 source = source_position(pixel_x, pixel_y, params);
            accumulate_area_sample(src, params.src_width, params.src_height, channels, mode,
                                   source.x, source.y, panorama, sum);
        }
    }
    store_area_pixel(dst, oy * params.dst_width + ox, params.dst_width * params.dst_height,
                     channels, mode, qx_count * qy_count, true, sum);
}

void distort_area_to_source_kernel(
    ImageSource src,
    Ptr<float, Access.ReadWrite> dst,
    const int channels,
    const int mode,
    const int ox, const int oy,
    const UndistortParams params) {
    if (ox >= params.src_width || oy >= params.src_height)
        return;

    AreaAccumulator sum = {{0.0f, 0.0f, 0.0f, 0.0f}, 0};
    bool converged = true;
    for (int qy = 0; qy < AREA_QUADRATURE && converged; ++qy) {
        for (int qx = 0; qx < AREA_QUADRATURE; ++qx) {
            const float pixel_x = float(ox) +
                                  (float(qx) + 0.5f) / AREA_QUADRATURE;
            const float pixel_y = float(oy) +
                                  (float(qy) + 0.5f) / AREA_QUADRATURE;
            const float xd = (pixel_x - params.src_cx) / params.src_fx;
            const float yd = (pixel_y - params.src_cy) / params.src_fy;
            float ux, uy;
            if (!inverse_distortion(xd, yd, params, ux, uy)) {
                converged = false;
                break;
            }
            const float sx = ux * params.dst_fx + params.dst_cx - PIXEL_CENTER_OFFSET;
            const float sy = uy * params.dst_fy + params.dst_cy - PIXEL_CENTER_OFFSET;
            accumulate_area_sample(src, params.dst_width, params.dst_height, channels, mode, sx, sy, false, sum);
        }
    }
    store_area_pixel(dst, oy * params.src_width + ox, params.src_width * params.src_height,
                     channels, mode, AREA_QUADRATURE * AREA_QUADRATURE, converged, sum);
}

#ifdef LFS_WARP_GPU_PROGRAM
#define main imageWarp
#endif
[numthreads(256, 1, 1)] void main(uint3 tid : SV_DispatchThreadID, uint3 groups : SV_GroupID) {
    UndistortParams params = ((Ptr<UndistortParams, Access.Read>)pc.camera)[0];
#ifndef LFS_WARP_GPU_PROGRAM
    params.model_type = int(warpModel);
#endif
    ImageSource src = (ImageSource)pc.input;
    Ptr<float, Access.ReadWrite> dst = (Ptr<float, Access.ReadWrite>)pc.output;
    const uint count = uint(pc.width * pc.height);
    const uint stride = min(65535u, (count + 255u) / 256u) * 256u;
    for (uint index = tid.x; index < count; index += stride) {
        int x = int(index) % pc.width, y = int(index) / pc.width;
        if ((WARP_MODE & 255) == 4) {
            float ux, uy;
            const bool valid = inverse_distortion((float(x) + 0.5 - params.src_cx) / params.src_fx,
                                                  (float(y) + 0.5 - params.src_cy) / params.src_fy, params, ux, uy);
            dst[2 * index] = valid ? ux : asfloat(0x7fc00000u);
            dst[2 * index + 1] = valid ? uy : asfloat(0x7fc00000u);
        } else if ((WARP_MODE & 255) == 0) {
            if (WARP_INVERSE != 0)
                distort_image_to_source_kernel(src, dst, (Ptr<int, Access.ReadWrite>)pc.validity, WARP_CHANNELS, x, y, params);
            else
                undistort_image_kernel(src, dst, WARP_CHANNELS, x, y, params);
        } else {
            if (WARP_INVERSE != 0)
                distort_area_to_source_kernel(src, dst, WARP_CHANNELS, (WARP_MODE & 255) - 1, x, y, params);
            else
                undistort_area_kernel(src, dst, WARP_CHANNELS, (WARP_MODE & 255) - 1, x, y, params);
        }
    }
}
