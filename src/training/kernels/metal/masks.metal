// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

// MaskOps kernels: port of mask_preprocess.cu. Masks are Float32, or UInt8/Bool
// when mask_bytes is set. Reductions end in loss_reduce_final.

struct MaskParams {
    device const float* alpha;
    device const uchar* mask;
    device const float* roi; // optional
    device float* out;       // weight, or grad_alpha
    device float* partials;
    uint count;
    uint mask_bytes;
    uint has_roi;
    uint mode;        // MaskPhotoMode / MaskOpacityMode: 0 BinaryGt0, 1 SegmentAndIgnore
    float power;
    float grad_scale;
    float keep_min;    // kMaskKeepMin
    float segment_min; // kMaskSegmentMin
};

// UInt8 band masks are normalized by 1/255; Float32 masks already are.
static float mask_normalized(constant MaskParams& p, const uint i) {
    return p.mask_bytes != 0 ? float(p.mask[i]) / 255.0f : ((device const float*)p.mask)[i];
}

// UInt8/Bool: nonzero is 1; Float32 passes through.
static float mask_as_float(constant MaskParams& p, const uint i) {
    return p.mask_bytes != 0 ? (p.mask[i] != 0 ? 1.0f : 0.0f) : ((device const float*)p.mask)[i];
}

kernel void mask_photometric_weight(constant MaskParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    float w = p.mode == 1 ? (mask_normalized(p, i) > p.keep_min ? 1.0f : 0.0f) : mask_as_float(p, i);
    if (p.has_roi != 0)
        w *= p.roi[i];
    p.out[i] = w;
}

kernel void mask_opacity_penalty(constant MaskParams& p [[buffer(0)]],
                                 uint rank [[thread_index_in_threadgroup]],
                                 uint width [[threads_per_threadgroup]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint groups [[threadgroups_per_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[32];
    float sum = 0.0f;
    for (uint i = group * width + rank; i < p.count; i += groups * width) {
        float bg;
        if (p.mode == 1) {
            const float v = mask_normalized(p, i);
            bg = v >= p.segment_min && v <= p.keep_min ? 1.0f : 0.0f;
        } else {
            bg = 1.0f - mask_as_float(p, i);
        }
        float penalty = bg <= 0.0f ? 0.0f : (bg >= 1.0f && p.power > 0.0f ? 1.0f : pow(bg, p.power));
        if (p.has_roi != 0)
            penalty *= p.roi[i];
        p.out[i] = penalty * p.grad_scale;
        sum += p.alpha[i] * penalty;
    }
    sum = loss_group_sum(sum, scratch, rank, simd_lane, simd_group, simd_groups);
    if (rank == 0)
        p.partials[group] = sum;
}

kernel void mask_alpha_consistency(constant MaskParams& p [[buffer(0)]],
                                   uint rank [[thread_index_in_threadgroup]],
                                   uint width [[threads_per_threadgroup]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint groups [[threadgroups_per_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[32];
    float sum = 0.0f;
    for (uint i = group * width + rank; i < p.count; i += groups * width) {
        const float diff = p.alpha[i] - mask_as_float(p, i);
        const float sign = diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f);
        const float roi = p.has_roi != 0 ? p.roi[i] : 1.0f;
        p.out[i] = sign * roi * p.grad_scale;
        sum += fabs(diff) * roi;
    }
    sum = loss_group_sum(sum, scratch, rank, simd_lane, simd_group, simd_groups);
    if (rank == 0)
        p.partials[group] = sum;
}

kernel void mask_zero_unweighted(constant MaskParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    const float w = p.mode == 1 ? (mask_normalized(p, i) > p.keep_min ? 1.0f : 0.0f) : mask_as_float(p, i);
    if (w <= 0.0f)
        p.out[i] = 0.0f;
}

// Fast math may fold isfinite; test the exponent bits instead.
static bool mask_isfinite(const float v) { return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u; }

// erode_ignore_halo: the ignore band grown by a square of the radius, first along the rows into temp, then along
// the columns, where the weight passes through to the output.
struct MaskErodeParams {
    device const uchar* mask;
    device const float* weight;
    device float* temp;
    device float* out;
    uint width;
    uint height;
    uint radius;
    uint mask_bytes;
    uint mode;         // MaskPhotoMode
    float segment_min; // kMaskSegmentMin
};

static bool mask_ignored(constant MaskErodeParams& p, const uint i) {
    if (p.mask_bytes != 0)
        return p.mode == 1 ? p.mask[i] < 128 : p.mask[i] == 0;
    const float value = ((device const float*)p.mask)[i];
    return !mask_isfinite(value) || value < (p.mode == 1 ? p.segment_min : 0.5f);
}

kernel void mask_erode_halo_rows(constant MaskErodeParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.width * p.height)
        return;
    const uint x = i % p.width;
    const uint row = i - x;
    const uint last = x + min(p.radius, p.width - 1 - x);
    bool kept = true;
    for (uint sx = x - min(p.radius, x); sx <= last && kept; ++sx)
        kept = !mask_ignored(p, row + sx);
    p.temp[i] = kept ? 1.0f : 0.0f;
}

kernel void mask_erode_halo_columns(constant MaskErodeParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.width * p.height)
        return;
    const uint x = i % p.width;
    const uint y = i / p.width;
    const uint last = y + min(p.radius, p.height - 1 - y);
    bool kept = true;
    for (uint sy = y - min(p.radius, y); sy <= last && kept; ++sy)
        kept = p.temp[sy * p.width + x] > 0.0f;
    p.out[i] = kept ? p.weight[i] : 0.0f;
}

// censored_clipping_weight / _hinge. The band limits match mask_preprocess.cu.
constant constexpr float kCensorLo0 = 6.0f / 255.0f;
constant constexpr float kCensorLo1 = 14.0f / 255.0f;
constant constexpr float kCensorHi0 = 246.0f / 255.0f;
constant constexpr float kCensorHi1 = 252.0f / 255.0f;
constant constexpr float kCensorUnclippedLo = 14.5f / 255.0f;
constant constexpr float kCensorShadowScale = 0.12f;
constant constexpr float kCensorHighlightScale = 0.15f;

struct MaskImageParams {
    device const uchar* image;     // [3,count] uchar or float
    device const uchar* base;      // optional [count] uchar or float
    device const uchar* corrected; // [3,count] half or float; hinge only
    device float* out;             // weight [count], or grad_corrected [3,count]
    device float* partials;        // hinge only
    uint count;
    uint image_bytes;
    uint base_bytes;
    uint corrected_half;
    float grad_scale;
    uint unused;
};

static float mask_image_unit(device const uchar* image, const uint bytes, const uint i) {
    return bytes != 0 ? float(image[i]) * (1.0f / 255.0f) : ((device const float*)image)[i];
}

static float mask_smoothstep(const float edge0, const float edge1, const float x) {
    const float t = clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static float mask_image_base(constant MaskImageParams& p, const uint i) {
    if (!p.base)
        return 1.0f;
    return p.base_bytes != 0 ? (p.base[i] != 0 ? 1.0f : 0.0f) : ((device const float*)p.base)[i];
}

kernel void mask_censored_clipping_weight(constant MaskImageParams& p [[buffer(0)]],
                                          uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    const float m = mask_image_base(p, i);
    if (m == 0.0f) {
        p.out[i] = 0.0f;
        return;
    }
    const float r = mask_image_unit(p.image, p.image_bytes, i);
    if (r >= kCensorUnclippedLo && r <= kCensorHi0) {
        p.out[i] = m;
        return;
    }
    const float g = mask_image_unit(p.image, p.image_bytes, p.count + i);
    const float b = mask_image_unit(p.image, p.image_bytes, 2 * p.count + i);
    p.out[i] = m * mask_smoothstep(kCensorLo0, kCensorLo1, max(r, max(g, b))) *
               (1.0f - mask_smoothstep(kCensorHi0, kCensorHi1, min(r, min(g, b))));
}

kernel void mask_censored_clipping_hinge(constant MaskImageParams& p [[buffer(0)]],
                                         uint rank [[thread_index_in_threadgroup]],
                                         uint width [[threads_per_threadgroup]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint groups [[threadgroups_per_grid]],
                                         uint simd_lane [[thread_index_in_simdgroup]],
                                         uint simd_group [[simdgroup_index_in_threadgroup]],
                                         uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[32];
    float sum = 0.0f;
    for (uint i = group * width + rank; i < p.count; i += groups * width) {
        const float m = mask_image_base(p, i);
        if (m <= 0.0f)
            continue;
        const float r = mask_image_unit(p.image, p.image_bytes, i);
        if (r >= kCensorUnclippedLo && r <= kCensorHi0)
            continue;
        const float3 target = float3(r, mask_image_unit(p.image, p.image_bytes, p.count + i),
                                     mask_image_unit(p.image, p.image_bytes, 2 * p.count + i));
        const float shadow = m * kCensorShadowScale *
                             (1.0f - mask_smoothstep(kCensorLo0, kCensorLo1, max(target.x, max(target.y, target.z))));
        const float highlight = m * kCensorHighlightScale *
                                mask_smoothstep(kCensorHi0, kCensorHi1, min(target.x, min(target.y, target.z)));
        for (uint c = 0; c < 3; ++c) {
            const uint index = c * p.count + i;
            const float value = p.corrected_half != 0 ? float(((device const half*)p.corrected)[index])
                                                      : ((device const float*)p.corrected)[index];
            if (shadow > 0.0f && value > target[c]) {
                sum += shadow * (value - target[c]);
                p.out[index] += p.grad_scale * shadow;
            }
            if (highlight > 0.0f && value < target[c]) {
                sum += highlight * (target[c] - value);
                p.out[index] -= p.grad_scale * highlight;
            }
        }
    }
    sum = loss_group_sum(sum, scratch, rank, simd_lane, simd_group, simd_groups);
    if (rank == 0)
        p.partials[group] = sum;
}

// solid_color_transmittance_penalty: port of grad_alpha.cu.
struct MaskTransmittanceParams {
    device const uchar* image; // [3,count] uchar or float
    device const float* alpha;
    device const float* support; // optional
    device float* out;
    uint count;
    uint image_bytes;
    uint accumulate;
    float weight;
    float background[3];
    uint unused;
};

kernel void mask_solid_color_transmittance(constant MaskTransmittanceParams& p [[buffer(0)]],
                                           uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    float delta = 0.0f;
    const float transmittance = 1.0f - p.alpha[i];
    if (mask_isfinite(p.alpha[i]) && transmittance > 0.05f) {
        const float support = p.support ? p.support[i] : 1.0f;
        if (support > 0.0f && mask_isfinite(support)) {
            const float3 difference = float3(fabs(mask_image_unit(p.image, p.image_bytes, i) - p.background[0]),
                                             fabs(mask_image_unit(p.image, p.image_bytes, p.count + i) - p.background[1]),
                                             fabs(mask_image_unit(p.image, p.image_bytes, 2 * p.count + i) - p.background[2]));
            if (all(difference < 0.14f)) {
                const float similar = clamp((0.14f - max(difference.x, max(difference.y, difference.z))) * (1.0f / 0.06f), 0.0f, 1.0f);
                const float open = clamp((transmittance - 0.05f) * (1.0f / 0.15f), 0.0f, 1.0f);
                delta = -p.weight * support * (similar * similar * (3.0f - 2.0f * similar)) *
                        (open * open * (3.0f - 2.0f * open));
            }
        }
    }
    p.out[i] = p.accumulate != 0 ? p.out[i] + delta : delta;
}
