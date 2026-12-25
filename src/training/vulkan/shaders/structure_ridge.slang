/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// The ridge response of all four scales in one pass over 32x8 pixel tiles, as fused_ridge_all_scales_kernel of
// thin_structure.cu computes it: the luminance of a tile and its border goes to group memory once, and each scale
// filters it there. structure.slang keeps the banded version for devices with less group memory.
[SpecializationConstant] const uint variant = 0; // Bits of structure_vulkan.cpp.
static const bool kMasked = (variant & 1u) != 0, kImageBytes = (variant & 2u) != 0, kMaskBytes = (variant & 4u) != 0;
static const bool kKeepOpaque = (variant & 8u) != 0; // MaskPhotoMode past BinaryGt0.
struct Params {
    uint64_t image, mask, output;
    int width, height;
    uint first_tile, tiles_x;
};
[[vk::binding(0, 0)]] ConstantBuffer<Params, Std430DataLayout> parameters;

static const int kTileWidth = 32, kTileHeight = 8, kMaxRadius = 10;
static const int kLumaWidth = kTileWidth + 2 * kMaxRadius, kLumaHeight = kTileHeight + 2 * kMaxRadius;
static const uint kInvalid = 0xff800000u;
// A Gaussian of sigma 0.8, 1.2, 1.8 and 2.5 and its first and second derivatives, as make_ridge_filters() builds
// them: sampled at -radius..radius and normalized by the sum of the Gaussian.
static const float kSmooth[4][21] = {
    {0.00044074337f, 0.021910314f, 0.22831072f, 0.49867645f, 0.22831072f, 0.021910314f, 0.00044074337f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {5.6469315e-05f, 0.0012852357f, 0.014606954f, 0.08289783f, 0.23492715f, 0.33245274f, 0.23492715f, 0.08289783f, 0.014606954f, 0.0012852357f, 5.6469315e-05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.00011524744f, 0.0008568427f, 0.004678745f, 0.0187636f, 0.055266432f, 0.119554296f, 0.18994482f, 0.22164004f, 0.18994482f, 0.119554296f, 0.055266432f, 0.0187636f, 0.004678745f, 0.0008568427f, 0.00011524744f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {5.3533353e-05f, 0.00024476656f, 0.0009536578f, 0.0031662553f, 0.008958024f, 0.021596896f, 0.04436938f, 0.07767626f, 0.11587936f, 0.14731154f, 0.15958068f, 0.14731154f, 0.11587936f, 0.07767626f, 0.04436938f, 0.021596896f, 0.008958024f, 0.0031662553f, 0.0009536578f, 0.00024476656f, 5.3533353e-05f},
};
static const float kFirst[4][21] = {
    {-0.0020659845f, -0.06846973f, -0.3567355f, 0.0f, 0.3567355f, 0.06846973f, 0.0020659845f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {-0.00019607402f, -0.0035700991f, -0.030431153f, -0.11513586f, -0.16314386f, 0.0f, 0.16314386f, 0.11513586f, 0.030431153f, 0.0035700991f, 0.00019607402f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {-0.0002489914f, -0.0015867457f, -0.0072202855f, -0.023164937f, -0.05117262f, -0.07379895f, -0.058624946f, 0.0f, 0.058624946f, 0.07379895f, 0.05117262f, 0.023164937f, 0.0072202855f, 0.0015867457f, 0.0002489914f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {-8.5653366e-05f, -0.00035246383f, -0.0012206819f, -0.003546206f, -0.008599702f, -0.017277516f, -0.028396403f, -0.0372846f, -0.037081394f, -0.023569845f, 0.0f, 0.023569845f, 0.037081394f, 0.0372846f, 0.028396403f, 0.017277516f, 0.008599702f, 0.003546206f, 0.0012206819f, 0.00035246383f, 8.5653366e-05f},
};
static const float kSecond[4][21] = {
    {0.008995641f, 0.17973305f, 0.20066372f, -0.77918196f, 0.20066372f, 0.17973305f, 0.008995641f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.0006415977f, 0.009024417f, 0.05325452f, 0.10234299f, -0.04984951f, -0.23086995f, -0.04984951f, 0.10234299f, 0.05325452f, 0.009024417f, 0.0006415977f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.00050237414f, 0.0026739603f, 0.009698358f, 0.022807455f, 0.030324517f, 0.008655433f, -0.040530827f, -0.06840742f, -0.040530827f, 0.008655433f, 0.030324517f, 0.022807455f, 0.009698358f, 0.0026739603f, 0.00050237414f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {0.00012848005f, 0.00046838526f, 0.0014098877f, 0.0034651498f, 0.006822431f, 0.010366511f, 0.011074598f, 0.0054684086f, -0.006674651f, -0.01979867f, -0.025532909f, -0.01979867f, -0.006674651f, 0.0054684086f, 0.011074598f, 0.010366511f, 0.006822431f, 0.0034651498f, 0.0014098877f, 0.00046838526f, 0.00012848005f},
};
static const float kSigmaSquared[4] = {0.64f, 1.44f, 3.24f, 6.25f};

groupshared float luma[kLumaHeight * kLumaWidth];
groupshared float smooth[kLumaHeight * kTileWidth], first[kLumaHeight * kTileWidth], second[kLumaHeight * kTileWidth];
groupshared uint any_valid;

int reflect_index(int i, int n) {
    // Mirrored before the remainder, which Vulkan leaves undefined for negative operands.
    i = (i < 0 ? -1 - i : i) % (2 * n);
    return i < n ? i : 2 * n - 1 - i;
}
float channel(Params p, int i) {
    return kImageBytes ? float(uint(((Ptr<uint8_t, Access.Read>)p.image)[i])) : ((Ptr<float, Access.Read>)p.image)[i];
}
float luminance(Params p, int i) {
    const int n = p.width * p.height;
    const float value = fma(0.0722f, channel(p, 2 * n + i), fma(0.2126f, channel(p, i), 0.7152f * channel(p, n + i)));
    return kImageBytes ? value * (1.0f / 255.0f) : value;
}
bool keeps(Params p, int i) {
    if (kMaskBytes) {
        const uint value = uint(((Ptr<uint8_t, Access.Read>)p.mask)[i]);
        return kKeepOpaque ? value > 250u : value != 0u;
    }
    const float value = ((Ptr<float, Access.Read>)p.mask)[i];
    return kKeepOpaque ? value > (250.5f / 255.0f) : value > 0.0f;
}

void filter_rows<let Scale : int, let R : int>(int tx, int ty) {
    for (int row = ty; row < kTileHeight + 2 * R; row += kTileHeight) {
        const int y = kMaxRadius - R + row, base = y * kLumaWidth + tx + kMaxRadius - R;
        float g = 0.0f, d1 = 0.0f, d2 = 0.0f;
        bool valid = true;
        [ForceUnroll]
        for (int j = 0; j <= 2 * R; ++j) {
            const float v = luma[base + j];
            if (kMasked)
                valid = valid && asuint(v) != kInvalid;
            g = fma(v, kSmooth[Scale][j], g);
            d1 = fma(v, kFirst[Scale][j], d1);
            d2 = fma(v, kSecond[Scale][j], d2);
        }
        const int target = y * kTileWidth + tx;
        smooth[target] = kMasked && !valid ? asfloat(kInvalid) : g;
        first[target] = d1;
        second[target] = d2;
    }
}
float response<let Scale : int, let R : int>(int tx, int ty) {
    float hxx = 0.0f, hxy = 0.0f, hyy = 0.0f;
    bool valid = true;
    [ForceUnroll]
    for (int j = 0; j <= 2 * R; ++j) {
        const int source = (ty + kMaxRadius - R + j) * kTileWidth + tx;
        const float s = smooth[source];
        if (kMasked)
            valid = valid && asuint(s) != kInvalid;
        hxx = fma(second[source], kSmooth[Scale][j], hxx);
        hxy = fma(first[source], kFirst[Scale][j], hxy);
        hyy = fma(s, kSecond[Scale][j], hyy);
    }
    if (kMasked && !valid)
        return 0.0f;
    const float sigma_squared = kSigmaSquared[Scale];
    hxy *= sigma_squared;
    hyy *= sigma_squared;
    const float difference = fma(hxx, sigma_squared, -hyy), trace = fma(hxx, sigma_squared, hyy);
    const float root = sqrt(max(fma(difference, difference, (4.0f * hxy) * hxy), 0.0f));
    const float a = abs(0.5f * (trace + root)), b = abs(0.5f * (trace - root));
    const float hi = max(a, b), lo = min(a, b);
    return (hi * (hi - lo)) * rcp(hi + lo + 1e-6f);
}

[numthreads(256, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    const Params p = parameters;
    const uint tile = p.first_tile + gid.x;
    const int tile_x = int(tile % p.tiles_x) * kTileWidth, tile_y = int(tile / p.tiles_x) * kTileHeight;
    const int tx = int(lane) % kTileWidth, ty = int(lane) / kTileWidth;
    const int x = tile_x + tx, y = tile_y + ty;
    const bool inside = x < p.width && y < p.height;
    if (kMasked) {
        if (lane == 0)
            any_valid = 0;
        GroupMemoryBarrierWithGroupSync();
    }
    bool valid = false;
    for (int k = int(lane); k < kLumaHeight * kLumaWidth; k += 256) {
        const int row = reflect_index(tile_y + k / kLumaWidth - kMaxRadius, p.height);
        const int source = row * p.width + reflect_index(tile_x + k % kLumaWidth - kMaxRadius, p.width);
        const bool keep = !kMasked || keeps(p, source);
        luma[k] = keep ? luminance(p, source) : asfloat(kInvalid);
        valid = valid || keep;
    }
    if (kMasked && valid)
        InterlockedOr(any_valid, 1u);
    GroupMemoryBarrierWithGroupSync();
    float best = 0.0f;
    if (!kMasked || any_valid != 0) {
        filter_rows<0, 3>(tx, ty);
        GroupMemoryBarrierWithGroupSync();
        best = max(best, response<0, 3>(tx, ty));
        GroupMemoryBarrierWithGroupSync();
        filter_rows<1, 5>(tx, ty);
        GroupMemoryBarrierWithGroupSync();
        best = max(best, response<1, 5>(tx, ty));
        GroupMemoryBarrierWithGroupSync();
        filter_rows<2, 7>(tx, ty);
        GroupMemoryBarrierWithGroupSync();
        best = max(best, response<2, 7>(tx, ty));
        GroupMemoryBarrierWithGroupSync();
        filter_rows<3, 10>(tx, ty);
        GroupMemoryBarrierWithGroupSync();
        best = max(best, response<3, 10>(tx, ty));
    }
    if (inside)
        ((Ptr<float, Access.ReadWrite>)p.output)[y * p.width + x] = best;
}
