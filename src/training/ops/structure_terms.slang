// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// Structure losses with a per-pixel measure and on Haar detail (gradient_residual.cu, thin_structure.cu):
//   measured_weight:                     the photometric weight of a structure map, times the measure;
//   residual_forward, reduce, residual_backward: Charbonnier loss on the Sobel gradient of the luminance residual;
//   haar_from_image, haar_from_level, haar_forward, reduce, haar_backward: local energy of the Haar detail bands;
//   contrast_deficit:                    where the render has less local contrast than the photo.
#include "../../core/include/core/gpu_address.slangh"
struct Parameters {
    Ptr<float, Access.Read> image;
    Ptr<float, Access.Read> target;
    Ptr<uint8_t, Access.Read> targetBytes;
    Ptr<float, Access.Read> mask;
    Ptr<uint8_t, Access.Read> maskBytes;
    Ptr<float, Access.Read> measure;
    Ptr<float, Access.Read> extraGradient;
    Ptr<float, Access.Read> sourceP; // four planes: average, then the horizontal, vertical and diagonal detail
    Ptr<float, Access.Read> sourceT;
    Ptr<float, Access.Read> sourceM;
    Ptr<float, Access.ReadWrite> gradient;
    Ptr<float, Access.ReadWrite> partial; // the groups' loss sums, then at 1024 their weight sums
    Ptr<float, Access.ReadWrite> totals;  // loss scale, weight sum
    Ptr<float, Access.ReadWrite> loss;
    Ptr<float, Access.ReadWrite> outputP;
    Ptr<float, Access.ReadWrite> outputT;
    Ptr<float, Access.ReadWrite> outputM;
    Ptr<float, Access.ReadWrite> average; // gradient of a level's average plane
    int width, height;           // of the level the pass runs on
    int fineWidth, fineHeight;   // of the level or image twice as large
    uint groups, accumulate;     // accumulate: add to loss
    float weight, terms;         // terms: gradient components averaged per pixel; or the structure gain
    uint validPadding, padding;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

static const int kTileX = 32, kTileY = 8;
static const float kEpsilon = 0.001f;
static const float kHaarEnergyEpsilon = 0.002f;
static const float kHaarExcessRatio = 0.75f;
static const float kSigmaEpsilon = 0.005f;
static const uint kMaxGroups = 1024;

groupshared float tileA[432], tileB[432], tileC[432];
groupshared float ringA[340], ringB[340];
groupshared float2 sums[256];

bool bound<T>(Ptr<T, Access.Read> pointer) { return (uint64_t)pointer != 0; }
bool boundOut(Ptr<float, Access.ReadWrite> pointer) { return (uint64_t)pointer != 0; }
float load(Ptr<float, Access.Read> data, int64_t i) { return elementAt(data, uint64_t(i))[0]; }
void store(Ptr<float, Access.ReadWrite> data, int64_t i, float value) { elementAt(data, uint64_t(i))[0] = value; }
void add(Ptr<float, Access.ReadWrite> data, int64_t i, float value) {
    const Ptr<float, Access.ReadWrite> at = elementAt(data, uint64_t(i));
    at[0] = at[0] + value;
}
float targetValue(int64_t i) {
    return bound(p.targetBytes) ? float(uint(elementAt(p.targetBytes, uint64_t(i))[0])) * (1.0f / 255.0f) : load(p.target, i);
}
bool hasMask() { return bound(p.mask) || bound(p.maskBytes); }
float maskValue(int64_t i) {
    if (bound(p.maskBytes))
        return uint(elementAt(p.maskBytes, uint64_t(i))[0]) != 0u ? 1.0f : 0.0f;
    return bound(p.mask) ? load(p.mask, i) : 1.0f;
}
float luma(float r, float g, float b) { return 0.2126f * r + 0.7152f * g + 0.0722f * b; }
float imageLuma(int64_t n, int64_t i) { return luma(load(p.image, i), load(p.image, n + i), load(p.image, 2 * n + i)); }
float targetLuma(int64_t n, int64_t i) { return luma(targetValue(i), targetValue(n + i), targetValue(2 * n + i)); }
bool inside(int x, int y) { return x >= 0 && x < p.width && y >= 0 && y < p.height; }
bool interior(int x, int y) { return x > 0 && x < p.width - 1 && y > 0 && y < p.height - 1; }
float charbonnier(float x) { return sqrt(fma(x, x, kEpsilon * kEpsilon)); }

// Sum over the group, in the same order on every device; valid in lane 0.
float2 groupSum(float2 value, uint lane) {
    sums[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128; stride > 0; stride /= 2) {
        if (lane < stride)
            sums[lane] += sums[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    return sums[0];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void measured_weight(uint3 thread : SV_DispatchThreadID) {
    const int64_t i = int64_t(thread.x);
    if (i >= int64_t(p.width) * p.height)
        return;
    const int x = int(i % p.width), y = int(i / p.width);
    const bool counted = p.validPadding == 0 || p.width <= 10 || p.height <= 10 ||
                         (x >= 5 && x < p.width - 5 && y >= 5 && y < p.height - 5);
    const float measure = bound(p.measure) ? load(p.measure, i) : 1.0f;
    store(p.outputM, i, counted ? maskValue(i) * (1.0f + p.terms * min(load(p.image, i), 4.0f)) * measure : 0.0f);
}

// The tile's residual and weights with a halo; HALO 1 fills 34x10 cells, HALO 2 36x12.
void loadResiduals<let HALO : int>(int x0, int y0, uint lane) {
    const int columns = kTileX + 2 * HALO, rows = kTileY + 2 * HALO;
    const int64_t n = int64_t(p.width) * p.height;
    for (int k = int(lane); k < rows * columns; k += 256) {
        const int x = x0 + k % columns - HALO, y = y0 + k / columns - HALO;
        float residual = 0.0f, weight = 0.0f;
        if (inside(x, y)) {
            const int64_t i = int64_t(y) * p.width + x;
            residual = luma(load(p.image, i) - targetValue(i), load(p.image, n + i) - targetValue(n + i),
                            load(p.image, 2 * n + i) - targetValue(2 * n + i));
            weight = maskValue(i);
        }
        tileA[k] = residual;
        tileB[k] = weight;
    }
    GroupMemoryBarrierWithGroupSync();
}
// Whether every weight of the 3x3 window around `cell` is above zero.
bool windowKept(int cell, int columns) {
    bool kept = true;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            kept = kept && tileB[cell + dy * columns + dx] > 0.0f;
    return kept;
}
float2 sobel(int cell, int columns) {
    const float a = tileA[cell - columns - 1], b = tileA[cell - columns], c = tileA[cell - columns + 1];
    const float d = tileA[cell - 1], e = tileA[cell + 1];
    const float f = tileA[cell + columns - 1], g = tileA[cell + columns], h = tileA[cell + columns + 1];
    return 0.125f * float2((c - a) + 2.0f * (e - d) + (h - f), (f - a) + 2.0f * (g - b) + (h - c));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void residual_forward(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    const int tilesX = (p.width + kTileX - 1) / kTileX, tilesY = (p.height + kTileY - 1) / kTileY;
    float2 sum = float2(0.0f);
    for (int tile = int(group.x); tile < tilesX * tilesY; tile += int(p.groups)) {
        const int x0 = tile % tilesX * kTileX, y0 = tile / tilesX * kTileY;
        loadResiduals<1>(x0, y0, lane);
        const int x = x0 + int(lane % kTileX), y = y0 + int(lane / kTileX);
        if (x < p.width && y < p.height) {
            const int columns = kTileX + 2, cell = (int(lane / kTileX) + 1) * columns + int(lane % kTileX) + 1;
            const bool valid = interior(x, y) && windowKept(cell, columns);
            const float2 slope = valid ? sobel(cell, columns) : float2(0.0f);
            const float measure = bound(p.measure) ? load(p.measure, int64_t(y) * p.width + x) : 1.0f;
            const float m = valid ? tileB[cell] * measure : 0.0f;
            sum.x += m * (charbonnier(slope.x) + charbonnier(slope.y) - 2.0f * kEpsilon);
            sum.y += bound(p.measure) ? 1.0f : m;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    sum = groupSum(sum, lane);
    if (lane == 0) {
        store(p.partial, group.x, sum.x);
        store(p.partial, kMaxGroups + group.x, sum.y);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce(uint lane : SV_GroupIndex) {
    float2 sum = float2(0.0f);
    for (uint i = lane; i < p.groups; i += 256)
        sum += float2(elementAt(p.partial, uint64_t(i))[0], elementAt(p.partial, uint64_t(kMaxGroups + i))[0]);
    sum = groupSum(sum, lane);
    if (lane != 0)
        return;
    const float scale = sum.y > 0.0f ? p.weight / (p.terms * sum.y) : 0.0f;
    store(p.totals, 0, scale);
    store(p.totals, 1, sum.y);
    const float before = p.accumulate != 0 ? p.loss[0] : 0.0f;
    store(p.loss, 0, before + sum.x * scale);
}

// Recomputes the forward coefficients of the tile and its one-pixel ring from a two-pixel halo.
[shader("compute")]
[numthreads(32, 8, 1)]
void residual_backward(uint3 group : SV_GroupID, uint3 t : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    const int x0 = int(group.x) * kTileX, y0 = int(group.y) * kTileY;
    loadResiduals<2>(x0, y0, lane);
    for (int k = int(lane); k < 340; k += 256) {
        const int lx = k % 34, ly = k / 34, x = x0 + lx - 1, y = y0 + ly - 1;
        const int cell = (ly + 1) * 36 + lx + 1;
        float2 coefficient = float2(0.0f);
        if (interior(x, y) && windowKept(cell, 36)) {
            const float2 slope = sobel(cell, 36);
            const float m = tileB[cell] * (bound(p.measure) ? load(p.measure, int64_t(y) * p.width + x) : 1.0f);
            coefficient = float2(m * slope.x / charbonnier(slope.x), m * slope.y / charbonnier(slope.y));
        }
        ringA[k] = coefficient.x;
        ringB[k] = coefficient.y;
    }
    GroupMemoryBarrierWithGroupSync();
    const int x = x0 + int(t.x), y = y0 + int(t.y);
    if (x >= p.width || y >= p.height)
        return;
    const int c = (int(t.y) + 1) * 34 + int(t.x) + 1;
    const float vx = (ringA[c + 33] - ringA[c + 35]) + 2.0f * (ringA[c - 1] - ringA[c + 1]) + (ringA[c - 35] - ringA[c - 33]);
    const float vy = (ringB[c - 35] - ringB[c + 33]) + 2.0f * (ringB[c - 34] - ringB[c + 34]) + (ringB[c - 33] - ringB[c + 35]);
    const float value = 0.125f * (vx + vy) * p.totals[0];
    const int64_t n = int64_t(p.width) * p.height, i = int64_t(y) * p.width + x;
    const float3 change = float3(0.2126f, 0.7152f, 0.0722f) * value;
    for (int channel = 0; channel < 3; ++channel)
        add(p.gradient, channel * n + i,
            bound(p.extraGradient) ? load(p.extraGradient, channel * n + i) + change[channel] : change[channel]);
}

// a b over c d: average, horizontal, vertical and diagonal detail.
float4 haar(float4 v) {
    return 0.25f * float4(v.x + v.y + v.z + v.w, v.x - v.y + v.z - v.w, v.x + v.y - v.z - v.w, v.x - v.y - v.z + v.w);
}
void storeBands(Ptr<float, Access.ReadWrite> output, int64_t n, int64_t i, float4 bands) {
    for (int band = 0; band < 4; ++band)
        store(output, band * n + i, bands[band]);
}
float pixelWeight(int64_t i) { return maskValue(i) * (bound(p.measure) ? max(0.0f, load(p.measure, i)) : 1.0f); }

[shader("compute")]
[numthreads(16, 16, 1)]
void haar_from_image(uint3 thread : SV_DispatchThreadID) {
    const int x = int(thread.x), y = int(thread.y);
    if (x >= p.width || y >= p.height)
        return;
    const int64_t n = int64_t(p.width) * p.height, i = int64_t(y) * p.width + x;
    const int64_t fine = int64_t(p.fineWidth) * p.fineHeight, a = int64_t(2 * y) * p.fineWidth + 2 * x, c = a + p.fineWidth;
    storeBands(p.outputP, n, i, haar(float4(imageLuma(fine, a), imageLuma(fine, a + 1), imageLuma(fine, c), imageLuma(fine, c + 1))));
    storeBands(p.outputT, n, i, haar(float4(targetLuma(fine, a), targetLuma(fine, a + 1), targetLuma(fine, c), targetLuma(fine, c + 1))));
    if (boundOut(p.outputM))
        store(p.outputM, i, min(min(pixelWeight(a), pixelWeight(a + 1)), min(pixelWeight(c), pixelWeight(c + 1))));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void haar_from_level(uint3 thread : SV_DispatchThreadID) {
    const int x = int(thread.x), y = int(thread.y);
    if (x >= p.width || y >= p.height)
        return;
    const int64_t n = int64_t(p.width) * p.height, i = int64_t(y) * p.width + x;
    const int64_t a = int64_t(2 * y) * p.fineWidth + 2 * x, c = a + p.fineWidth;
    storeBands(p.outputP, n, i, haar(float4(load(p.sourceP, a), load(p.sourceP, a + 1), load(p.sourceP, c), load(p.sourceP, c + 1))));
    storeBands(p.outputT, n, i, haar(float4(load(p.sourceT, a), load(p.sourceT, a + 1), load(p.sourceT, c), load(p.sourceT, c + 1))));
    if (boundOut(p.outputM))
        store(p.outputM, i, min(min(load(p.sourceM, a), load(p.sourceM, a + 1)), min(load(p.sourceM, c), load(p.sourceM, c + 1))));
}

// One detail band of the tile with a halo into tileA (render) and tileC (photo); band 0 loads the weights instead.
void loadBand<let HALO : int>(int band, int x0, int y0, uint lane) {
    const int columns = kTileX + 2 * HALO, rows = kTileY + 2 * HALO;
    const int64_t plane = int64_t(band) * p.width * p.height;
    for (int k = int(lane); k < rows * columns; k += 256) {
        const int x = x0 + k % columns - HALO, y = y0 + k / columns - HALO;
        const bool present = inside(x, y);
        const int64_t i = present ? int64_t(y) * p.width + x : 0;
        if (band == 0) {
            tileB[k] = !present ? 0.0f : bound(p.sourceM) ? load(p.sourceM, i)
                                                          : 1.0f;
        } else {
            tileA[k] = present ? load(p.sourceP, plane + i) : 0.0f;
            tileC[k] = present ? load(p.sourceT, plane + i) : 0.0f;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}
// Local energies of render and photo around `cell`.
float2 bandEnergy(int cell, int columns) {
    float2 sum = float2(0.0f);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const float2 value = float2(tileA[cell + dy * columns + dx], tileC[cell + dy * columns + dx]);
            sum += value * value;
        }
    return sqrt(sum * (1.0f / 9.0f) + kHaarEnergyEpsilon * kHaarEnergyEpsilon);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void haar_forward(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    const int tilesX = (p.width + kTileX - 1) / kTileX, tilesY = (p.height + kTileY - 1) / kTileY;
    const int cell = (int(lane / kTileX) + 1) * 34 + int(lane % kTileX) + 1;
    float2 sum = float2(0.0f);
    for (int tile = int(group.x); tile < tilesX * tilesY; tile += int(p.groups)) {
        const int x0 = tile % tilesX * kTileX, y0 = tile / tilesX * kTileY;
        loadBand<1>(0, x0, y0, lane);
        const bool valid = interior(x0 + int(lane % kTileX), y0 + int(lane / kTileX)) && windowKept(cell, 34);
        const float m = tileB[cell];
        float loss = 0.0f;
        for (int band = 1; band <= 3; ++band) {
            loadBand<1>(band, x0, y0, lane);
            if (valid) {
                const float2 energy = bandEnergy(cell, 34);
                const float difference = energy.x - energy.y;
                loss += (difference < 0.0f ? 1.0f : kHaarExcessRatio) * (charbonnier(difference) - kEpsilon);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (valid)
            sum += float2(m * loss, m);
    }
    sum = groupSum(sum, lane);
    if (lane == 0) {
        store(p.partial, group.x, sum.x);
        store(p.partial, kMaxGroups + group.x, sum.y);
    }
}

// The gradient of the four planes, taken back through the transform: into `average` of the finer level, or into the
// image's gradient with the coarser level's `average` added.
[shader("compute")]
[numthreads(32, 8, 1)]
void haar_backward(uint3 group : SV_GroupID, uint3 t : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    const int x0 = int(group.x) * kTileX, y0 = int(group.y) * kTileY;
    loadBand<2>(0, x0, y0, lane);
    for (int k = int(lane); k < 340; k += 256) {
        const int lx = k % 34, ly = k / 34, cell = (ly + 1) * 36 + lx + 1;
        ringB[k] = interior(x0 + lx - 1, y0 + ly - 1) && windowKept(cell, 36) ? tileB[cell] : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();
    const float scale = p.totals[0];
    float detail[3] = {0.0f, 0.0f, 0.0f};
    for (int band = 1; band <= 3; ++band) {
        loadBand<2>(band, x0, y0, lane);
        for (int k = int(lane); k < 340; k += 256) {
            const float m = ringB[k];
            float coefficient = 0.0f;
            if (m > 0.0f) {
                const float2 energy = bandEnergy((k / 34 + 1) * 36 + k % 34 + 1, 36);
                const float difference = energy.x - energy.y;
                const float slope = (difference < 0.0f ? 1.0f : kHaarExcessRatio) * (difference / charbonnier(difference));
                coefficient = (m * slope * (1.0f / 9.0f)) / energy.x;
            }
            ringA[k] = coefficient;
        }
        GroupMemoryBarrierWithGroupSync();
        const int c = (int(t.y) + 1) * 34 + int(t.x) + 1;
        float sum = 0.0f;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                sum += ringA[c + dy * 34 + dx];
        detail[band - 1] = scale * (tileA[(int(t.y) + 2) * 36 + int(t.x) + 2] * sum);
        GroupMemoryBarrierWithGroupSync();
    }
    const int x = x0 + int(t.x), y = y0 + int(t.y);
    if (x >= p.width || y >= p.height)
        return;
    const bool image = boundOut(p.gradient);
    const float coarse = image && boundOut(p.average) ? elementAt(p.average, uint64_t(int64_t(y) * p.width + x))[0] : 0.0f;
    const float4 changes = haar(float4(coarse, detail[0], detail[1], detail[2]));
    const int64_t a = int64_t(2 * y) * p.fineWidth + 2 * x, fine = int64_t(p.fineWidth) * p.fineHeight;
    const int64_t at[4] = {a, a + 1, a + p.fineWidth, a + p.fineWidth + 1};
    for (int k = 0; k < 4; ++k) {
        if (!image) {
            store(p.average, at[k], changes[k]);
            continue;
        }
        add(p.gradient, at[k], 0.2126f * changes[k]);
        add(p.gradient, fine + at[k], 0.7152f * changes[k]);
        add(p.gradient, 2 * fine + at[k], 0.0722f * changes[k]);
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void contrast_deficit(uint3 group : SV_GroupID, uint3 t : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    const int x0 = int(group.x) * 16, y0 = int(group.y) * 16;
    const int64_t n = int64_t(p.width) * p.height;
    for (int k = int(lane); k < 400; k += 256) {
        const int x = x0 + k % 20 - 2, y = y0 + k / 20 - 2;
        const int64_t i = inside(x, y) ? int64_t(y) * p.width + x : 0;
        const bool kept = inside(x, y) && maskValue(i) > 0.0f;
        tileA[k] = kept ? imageLuma(n, i) : 0.0f;
        tileB[k] = kept ? 1.0f : 0.0f;
        tileC[k] = kept ? targetLuma(n, i) : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();
    const int x = x0 + int(t.x), y = y0 + int(t.y);
    if (x < 2 || x >= p.width - 2 || y < 2 || y >= p.height - 2)
        return;
    float2 sum = float2(0.0f), squares = float2(0.0f);
    bool valid = true;
    for (int dy = 0; dy <= 4; ++dy)
        for (int dx = 0; dx <= 4; ++dx) {
            const int cell = (int(t.y) + dy) * 20 + int(t.x) + dx;
            const float2 value = float2(tileA[cell], tileC[cell]);
            valid = valid && tileB[cell] > 0.0f;
            sum += value;
            squares = fma(value, value, squares);
        }
    if (!valid)
        return;
    const float2 mean = sum * (1.0f / 25.0f);
    const float2 sigma = sqrt(max(float2(0.0f), squares * (1.0f / 25.0f) - mean * mean) + kSigmaEpsilon * kSigmaEpsilon);
    const int64_t i = int64_t(y) * p.width + x;
    add(p.outputM, i, p.weight * maskValue(i) * max(0.0f, sigma.y - sigma.x));
}
