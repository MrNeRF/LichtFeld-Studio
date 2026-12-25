// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

// MrnfOps kernels: ports of mrnf_kernels.cu, plus the curand Philox stream
// and the radix select of densification_kernels.cu that Refine and Mcmc use.

// The library builds with fast math, which assumes finite values, so NaN and
// infinity tests read the bits.
static bool mrnf_is_nan(const float v) { return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u; }
static bool mrnf_is_inf(const float v) { return (as_type<uint>(v) & 0x7fffffffu) == 0x7f800000u; }
static bool mrnf_is_finite(const float v) { return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u; }
// v > 0 without NaNs: +0 < bits <= +inf.
static bool mrnf_is_positive(const float v) { return as_type<uint>(v) - 1u < 0x7f800000u; }

// curandStatePhilox4_32_10_t after curand_init(seed, subsequence, 0): the
// first output block of Philox4x32-10 at counter (0, 0, subsequence).
static uint4 mrnf_philox_block(const ulong seed, const ulong subsequence) {
    uint4 c = uint4(0u, 0u, uint(subsequence), uint(subsequence >> 32));
    uint2 k = uint2(uint(seed), uint(seed >> 32));
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k.x += 0x9E3779B9u;
            k.y += 0xBB67AE85u;
        }
        const uint hi0 = mulhi(0xD2511F53u, c.x);
        const uint lo0 = 0xD2511F53u * c.x;
        const uint hi1 = mulhi(0xCD9E8D57u, c.z);
        const uint lo1 = 0xCD9E8D57u * c.z;
        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    }
    return c;
}

// curand_uniform on the stream's first word: (0, 1].
static float mrnf_curand_uniform(const uint x) {
    return fma(float(x), 2.3283064e-10f, 2.3283064e-10f / 2.0f);
}

// curand_normal4: Box-Muller on the words (x, y) and (z, w).
static float4 mrnf_curand_normal4(const uint4 x) {
    constexpr float kInv2Pi = 2.3283064e-10f * 6.2831855f;
    const float u0 = mrnf_curand_uniform(x.x);
    const float v0 = fma(float(x.y), kInv2Pi, kInv2Pi / 2.0f);
    const float u1 = mrnf_curand_uniform(x.z);
    const float v1 = fma(float(x.w), kInv2Pi, kInv2Pi / 2.0f);
    const float s0 = sqrt(-2.0f * log(u0));
    const float s1 = sqrt(-2.0f * log(u1));
    return float4(sin(v0) * s0, cos(v0) * s0, sin(v1) * s1, cos(v1) * s1);
}

static bool mrnf_flag(device const uchar* mask, const uint count, const uint i) {
    return mask != nullptr && i < count && mask[i] != 0;
}

static float mrnf_sigmoid(const float x) { return 1.0f / (1.0f + exp(-x)); }

// Radix select: the element sorted[rank] of cub::DeviceRadixSort's float
// order, in three passes of 11/11/10 bits. Selection s keeps its state
// (total, rank, prefix, value bits) at workspace[4 s] and its histogram at
// workspace[4 selections + 2048 s]; element i is values[offsets[s] + i * stride].
constant constexpr uint kMrnfSelectBins = 2048;
constant constexpr uint kMrnfSelectMedian = 0xffffffffu;

struct MrnfSelectParams {
    device const float* values;
    device uint* workspace;
    uint count;
    uint stride;
    uint positive_only;
    uint pass;
    uint selections;
    uint offsets[8];
    uint ranks[8];
};

static uint mrnf_select_shift(const uint pass) { return pass == 0 ? 21u : (pass == 1 ? 10u : 0u); }
static uint mrnf_select_bits(const uint pass) { return pass == 2 ? 10u : 11u; }

static uint mrnf_select_key(const float v) {
    const uint bits = as_type<uint>(v);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

kernel void mrnf_select_histogram(constant MrnfSelectParams& p [[buffer(0)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint2 groups [[threadgroups_per_grid]],
                                 uint lane [[thread_index_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[kMrnfSelectBins];
    for (uint b = lane; b < kMrnfSelectBins; b += kThreadgroupWidth)
        atomic_store_explicit(&bins[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s = group.y;
    device atomic_uint* state = (device atomic_uint*)(p.workspace + 4 * s);
    device atomic_uint* hist = (device atomic_uint*)(p.workspace + 4 * p.selections + kMrnfSelectBins * s);
    const uint shift = mrnf_select_shift(p.pass);
    const uint digit_mask = (1u << mrnf_select_bits(p.pass)) - 1u;
    const uint fixed_shift = shift + mrnf_select_bits(p.pass);
    const uint fixed = p.pass == 0 ? 0u : atomic_load_explicit(&state[2], memory_order_relaxed) >> fixed_shift;
    uint counted = 0u;
    const uint grid_stride = groups.x * kThreadgroupWidth;
    for (uint i = group.x * kThreadgroupWidth + lane; i < p.count; i += grid_stride) {
        const float v = p.values[p.offsets[s] + ulong(i) * p.stride];
        if (p.positive_only != 0 && !mrnf_is_positive(v))
            continue;
        const uint key = mrnf_select_key(v);
        if (p.pass > 0 && (key >> fixed_shift) != fixed)
            continue;
        ++counted;
        atomic_fetch_add_explicit(&bins[(key >> shift) & digit_mask], 1u, memory_order_relaxed);
    }
    if (p.pass == 0 && p.positive_only != 0) {
        counted = simd_sum(counted);
        if (simd_lane == 0 && counted != 0u)
            atomic_fetch_add_explicit(&state[0], counted, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = lane; b < kMrnfSelectBins; b += kThreadgroupWidth) {
        const uint c = atomic_load_explicit(&bins[b], memory_order_relaxed);
        if (c != 0u)
            atomic_fetch_add_explicit(&hist[b], c, memory_order_relaxed);
    }
}

// One thread per selection walks the digit histogram.
// One threadgroup of kMrnfPickThreads per selection: a prefix scan over the
// digit histogram finds the bin that holds the remaining rank, as the serial
// walk it replaces did, then the histogram is cleared for the next pass.
constant constexpr uint kMrnfPickThreads = 256u;

kernel void mrnf_select_pick(constant MrnfSelectParams& p [[buffer(0)]], uint s [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint warp_sums[kMrnfPickThreads / 32u];
    threadgroup uint picked[2];
    device uint* state = p.workspace + 4 * s;
    device uint* hist = p.workspace + 4 * p.selections + kMrnfSelectBins * s;
    if (p.pass == 0 && t == 0u) {
        if (p.positive_only == 0)
            state[0] = p.count;
        state[1] = p.ranks[s] == kMrnfSelectMedian ? state[0] / 2u : p.ranks[s];
        state[2] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint bins = 1u << mrnf_select_bits(p.pass);
    const uint per_thread = bins / kMrnfPickThreads;
    const uint first = t * per_thread;
    uint sum = 0u;
    for (uint i = 0u; i < per_thread; ++i)
        sum += hist[first + i];
    const uint inclusive = simd_prefix_inclusive_sum(sum);
    if (lane == 31u)
        warp_sums[warp] = inclusive;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0u;
    uint total = 0u;
    for (uint w = 0u; w < kMrnfPickThreads / 32u; ++w) {
        before += w < warp ? warp_sums[w] : 0u;
        total += warp_sums[w];
    }
    const uint rank = state[1];
    uint below = before + inclusive - sum;
    if (rank >= below && rank < below + sum) {
        for (uint i = 0u; i < per_thread; ++i) {
            const uint c = hist[first + i];
            if (rank < below + c) {
                picked[0] = first + i;
                picked[1] = below;
                break;
            }
            below += c;
        }
    } else if (t == 0u && rank >= total) {
        picked[0] = bins - 1u;
        picked[1] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint b = t; b < kMrnfSelectBins; b += kMrnfPickThreads)
        hist[b] = 0u;
    if (t == 0u) {
        state[2] |= picked[0] << mrnf_select_shift(p.pass);
        state[1] -= picked[1];
        if (p.pass == 2) {
            const uint key = state[2];
            state[3] = state[0] == 0u ? 0u : ((key & 0x80000000u) != 0u ? (key & 0x7fffffffu) : ~key);
        }
    }
}

struct MrnfNoiseParams {
    device float* means;
    device const float* raw_opacity;
    device const float* visibility;
    device const uchar* frozen;
    ulong seed;
    uint frozen_count;
    uint count;
    float lr_mean;
    float noise_weight;
    float median_scale;
};

kernel void mrnf_noise(constant MrnfNoiseParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count || mrnf_flag(p.frozen, p.frozen_count, i) || p.visibility[i] <= 0.0f)
        return;
    const float inv_opacity = fmax(1.0f - mrnf_sigmoid(p.raw_opacity[i]), 0.0f);
    float weight = inv_opacity > 0.0f ? pow(inv_opacity, 150.0f) : 0.0f;
    weight *= p.lr_mean * p.noise_weight;
    if (weight < 1e-12f)
        return;
    const float4 n = mrnf_curand_normal4(mrnf_philox_block(p.seed, i));
    const float noise[3] = {n.x, n.y, n.z};
    for (uint d = 0; d < 3; ++d)
        p.means[i * 3 + d] += fmin(fmax(noise[d] * weight, -p.median_scale), p.median_scale);
}

// The decayed opacity in logits, CUDA's d_logit(d_sigmoid(x) - delta), in safe math with precise exp and log:
// near opacity 1 the logit turns one ulp of the sigmoid into about 1e-5.
#pragma METAL fp math_mode(safe)
static float mrnf_decayed_logit(const float raw, const float delta) {
    float p = 1.0f / (1.0f + precise::exp(-raw)) - delta;
    if (mrnf_is_nan(p))
        return p;
    p = fmin(fmax(p, 1e-12f), as_type<float>(0x3f7fffffu));
    return precise::log(p / (1.0f - p));
}
#pragma METAL fp math_mode(fast)

struct MrnfDecayParams {
    device float* raw_opacity;
    device float* log_scales;
    device const uchar* frozen;
    uint frozen_count;
    uint count;
    float opacity_decay;
    float scale_decay;
    float train_t;
    device const float* rendered_count;
    // Optional [N] keep-covered factors.
    device const float* reach;
};

kernel void mrnf_decay(constant MrnfDecayParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count || mrnf_flag(p.frozen, p.frozen_count, i))
        return;
    float opacity_decay = p.opacity_decay;
    float scale_decay = p.scale_decay;

    // Both decays scale by the row's reach (1 without one); reach 1 gives exactly the plain decay.
    float reach = 1.0f;
    if (p.reach != nullptr)
        reach = mrnf_is_nan(p.reach[i]) ? 0.0f : fmin(fmax(p.reach[i], 0.0f), 1.0f);
    const float t_shrink = (1.0f - p.train_t) * reach;
    const float opacity_delta = opacity_decay * t_shrink;
    const float raw = p.raw_opacity[i];
    if ((p.rendered_count == nullptr || p.rendered_count[i] > 0.0f) &&
        (opacity_delta != 0.0f || mrnf_is_inf(raw)))
        p.raw_opacity[i] = mrnf_decayed_logit(raw, opacity_delta);
    if (!(reach > 0.0f))
        return; // no reach: the scale stays as it is
    const float factor = 1.0f - scale_decay * t_shrink;
    for (uint d = 0; d < 3; ++d) {
        const float scale = exp(p.log_scales[i * 3 + d]) * factor;
        p.log_scales[i * 3 + d] = log(fmax(scale, 1e-12f));
    }
}

struct MrnfFoldParams {
    device float* weight_max;
    device float* densification;
    uint count;
};

kernel void mrnf_fold_error(constant MrnfFoldParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    p.weight_max[i] = fmax(p.weight_max[i], p.densification[p.count + i]);
    p.densification[p.count + i] = 0.0f;
}

struct MrnfGumbelParams {
    device const float* weights;
    device const long* sources;
    device float* keys;
    ulong seed;
    uint count;
};

// Keys for every weight, or for the positive weights listed in sources.
kernel void mrnf_gumbel_keys(constant MrnfGumbelParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    const uint row = p.sources != nullptr ? uint(p.sources[i]) : i;
    const float w = p.weights[row];
    if (p.sources == nullptr && !(w > 0.0f)) {
        p.keys[i] = -1e30f;
        return;
    }
    // A row draws the same noise whether or not the zero weights were compacted away.
    float u = mrnf_curand_uniform(mrnf_philox_block(p.seed, row).x);
    u = fmin(fmax(u, 1e-10f), 1.0f - 1e-7f);
    p.keys[i] = -log(-log(u)) + log(w);
}

struct MrnfGatherIndicesParams {
    device const long* order;
    device const long* sources;
    device long* output;
    uint count;
};

// output[i] = sources[order[i]], either table absent meaning the identity.
kernel void mrnf_gather_indices(constant MrnfGatherIndicesParams& p [[buffer(0)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    const long position = p.order != nullptr ? p.order[i] : long(i);
    p.output[i] = p.sources != nullptr ? p.sources[position] : position;
}

struct MrnfPruneBoundsParams {
    device const float* means;
    device const float* scale_max;
    device uchar* mask;
    float3 center;
    uint count;
    float maximum;
    float log_maximum;
};

kernel void mrnf_prune_bounds(constant MrnfPruneBoundsParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    const float dx = fabs(p.means[i * 3] - p.center.x);
    const float dy = fabs(p.means[i * 3 + 1] - p.center.y);
    const float dz = fabs(p.means[i * 3 + 2] - p.center.z);
    const bool far = !mrnf_is_nan(dx) && !mrnf_is_nan(dy) && !mrnf_is_nan(dz) && fmax(dx, fmax(dy, dz)) > p.maximum;
    p.mask[i] = (p.mask[i] != 0 || p.scale_max[i] > p.log_maximum || far) ? 1 : 0;
}

struct MrnfParentWeightsParams {
    device const float* opacity;
    device const float* visibility;
    device const uchar* active;
    device const uchar* trainable;
    device const float* edge;
    device float* weights;
    uint count;
};

kernel void mrnf_replace_parent_weights(constant MrnfParentWeightsParams& p [[buffer(0)]],
                                        uint i [[thread_position_in_grid]]) {
    if (i >= p.count)
        return;
    float weight = p.opacity[i] * (p.visibility[i] > 0.0f ? 1.0f : 0.0f);
    if (p.active != nullptr)
        weight *= p.active[i] != 0 ? 1.0f : 0.0f;
    if (p.trainable != nullptr)
        weight *= p.trainable[i] != 0 ? 1.0f : 0.0f;
    if (p.edge != nullptr)
        weight *= p.edge[i];
    p.weights[i] = weight;
}
