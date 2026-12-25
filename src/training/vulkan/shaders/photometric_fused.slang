/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// The SSIM losses over 16x16 tiles, one module per PHOTO_PASS:
//   1 moments:  window moments of every path, the maps, the loss per tile and the partial derivatives as fp16;
//   0 gradient: the adjoint window filter of those partials plus the L1 term;
//   2 single:   the unmasked L1+SSIM loss (PhotoPath::Fused) in one pass, without stored partials.
#ifndef PHOTO_PASS
#define PHOTO_PASS 1
#endif
[SpecializationConstant] const uint operation = 0;
struct Params {
    uint64_t corrected, raw, target, mask, error, partials;
    uint64_t ssim, cs, grad, gradRaw, sums, normalizer;
    uint count, channels, height, width, batch, stage, path, targetByte;
    uint maskByte, validPadding, partialStride, flags;
    float weight, denominator;
};
[[vk::binding(0, 0)]] ConstantBuffer<Params, Std430DataLayout> parameters;
static const uint kErrorContrast = 1, kErrorSquare = 2;
static const float weights[6] = {0.26601171493530273f, 0.21300552785396576f,
                                 0.10936068743467331f, 0.036000773310661316f, 0.0075987582094967365f, 0.001028380123898387f};
static const float kC1 = 0.01f * 0.01f;
static const float kC2 = 0.03f * 0.03f;
// Stabilizer of the contrast-structure densification map relative to C2.
static const float kContrastC2 = kC2 * 0.25f;
// The masked raw mean partial is stored divided by this: centre over window mass can overflow a half.
static const float kRawMeanScale = 16.0f;
static const uint path = operation >> 3u;
static const bool masked = path >= 4;
static const bool channelMaps = path == 1;
bool isDecoupled() { return path == 3 || path == 5; }

float readFloat(uint64_t address, uint i) { return ((Ptr<float, Access.Read>)address)[i]; }
void writeFloat(uint64_t address, uint i, float v) { ((Ptr<float, Access.ReadWrite>)address)[i] = v; }
float targetAt(Params p, uint i) {
    return p.targetByte != 0 ? float(((Ptr<uint8_t, Access.Read>)p.target)[i]) * (1.0f / 255.0f) : readFloat(p.target, i);
}
float maskAt(Params p, uint i) {
    if (!masked)
        return 1.0f;
    return p.maskByte != 0 ? (((Ptr<uint8_t, Access.Read>)p.mask)[i] != 0 ? 1.0f : 0.0f) : readFloat(p.mask, i);
}
bool insideImage(Params p, int x, int y) { return x >= 0 && y >= 0 && x < int(p.width) && y < int(p.height); }
// Pixels the unmasked loss counts: the valid padding crops each axis on its own.
bool counted(Params p, int x, int y) {
    if (masked || p.validPadding == 0)
        return true;
    return (p.width <= 10 || (x >= 5 && x < int(p.width) - 5)) && (p.height <= 10 || (y >= 5 && y < int(p.height) - 5));
}
float lossChain(Params p) {
    if (masked)
        return 1.0f / readFloat(p.normalizer, 0);
    const uint width = p.validPadding != 0 && p.width > 10 ? p.width - 10 : p.width;
    const uint height = p.validPadding != 0 && p.height > 10 ? p.height - 10 : p.height;
    return 1.0f / float(p.batch * p.channels * width * height);
}
// The densification error, from the means over the channels.
void writeError(Params p, uint pixel, float similarity, float contrast) {
    if (p.error != 0) {
        const float error = max(1.0f - ((p.flags & kErrorContrast) != 0 ? contrast : similarity), 0.0f);
        writeFloat(p.error, pixel, (p.flags & kErrorSquare) != 0 ? error * error : error);
    }
}
void writeMaps(Params p, uint at, float similarity, float contrast) {
    if (p.ssim != 0)
        writeFloat(p.ssim, at, similarity);
    if (p.cs != 0)
        writeFloat(p.cs, at, contrast);
    if (!channelMaps)
        writeError(p, at, similarity, contrast);
}

#if PHOTO_PASS == 2
// One group per strip of four tiles, top to bottom, so each tile below the first reuses the rows its predecessor has
// filtered. The inputs reach two halos around a tile (36x36), its partials one halo (26x26); both live in rings of
// rows. The gradient needs no stored partials.
static const uint kTall = 4, kRing = 36, kRingPitch = 37, kSpan = 26, kSpanPitch = 80, kHalf = 13, kHalfPitch = 27;
groupshared float predictedRing[kRing * kRingPitch];
groupshared float targetRing[kRing * kRingPitch];
groupshared float partialsRing[kSpan * kSpanPitch];
groupshared float2 mapTile[256];  // (similarity, contrast) of the tile
groupshared float2 mapCarry[80];  // of the next tile's first five rows
groupshared float work[kHalf * kHalfPitch * 5];

uint ringRow(uint row, uint offset, uint size) {
    const uint slot = row + offset;
    return slot >= size ? slot - size : slot;
}

void stripPass(Params p, uint group, uint lane, uint groupCount) {
    const uint columns = (p.width + 15) / 16, tileRows = (p.height + 15) / 16;
    const uint stripRows = (tileRows + kTall - 1) / kTall;
    const uint strips = stripRows * columns * p.batch, pixels = p.width * p.height;
    const uint tx = lane % 16, ty = lane / 16;
    const float chain = lossChain(p), partialScale = -p.weight * chain, inverseChannels = 1.0f / float(p.channels);
    for (uint strip = group; strip < strips; strip += groupCount) {
        const uint image = strip / (stripRows * columns), within = strip % (stripRows * columns);
        const uint firstTile = within / columns * kTall, tiles = min(kTall, tileRows - firstTile);
        const int x0 = int(within % columns * 16), px = x0 + int(tx);
        float similaritySum[kTall] = {0, 0, 0, 0}, contrastSum[kTall] = {0, 0, 0, 0}, differenceSum[kTall] = {0, 0, 0, 0};
        for (uint c = 0; c < p.channels; ++c) {
            const uint base = (image * p.channels + c) * pixels;
            for (uint tile = 0; tile < tiles; ++tile) {
                const int y0 = int((firstTile + tile) * 16), py = y0 + int(ty);
                const bool inside = px < int(p.width) && py < int(p.height);
                const uint offset = tile * 16 % kRing, spanOffset = tile * 16 % kSpan;
                const uint firstRow = tile == 0 ? 0 : kRing - 16;
                for (uint j = lane; j < (kRing - firstRow) * kRing; j += 256) {
                    const uint row = firstRow + j / kRing, column = j % kRing;
                    const int x = x0 + int(column) - 10, y = y0 + int(row) - 10;
                    float a = 0.0f, t = 0.0f;
                    if (insideImage(p, x, y)) {
                        const uint i = base + uint(y) * p.width + uint(x);
                        a = readFloat(p.corrected, i);
                        t = targetAt(p, i);
                    }
                    const uint cell = ringRow(row, offset, kRing) * kRingPitch + column;
                    predictedRing[cell] = a;
                    targetRing[cell] = t;
                }
                GroupMemoryBarrierWithGroupSync();
                const uint centre = ringRow(ty + 10, offset, kRing) * kRingPitch + tx + 10;
                const float a = predictedRing[centre], t = targetRing[centre];
                if (inside)
                    differenceSum[tile] += abs(a - t);
                float2 map = float2(0.0f);
                if (tile > 0) {
                    if (ty < 5)
                        map = mapCarry[lane];
                    GroupMemoryBarrierWithGroupSync();
                }

                // The first tile filters all 26 rows (10, then 16), the others their 16 new ones.
                for (uint part = tile == 0 ? 0 : 1; part < 2; ++part) {
                    const uint partRow = part == 0 ? 0 : 10, partRows = part == 0 ? 10 : 16;
                    for (uint side = 0; side < 2; ++side) {
                        for (uint j = lane; j < (partRows + 10) * kHalf; j += 256) {
                            const uint row = j / kHalf, column = j % kHalf;
                            const uint at = ringRow(partRow + row, offset, kRing) * kRingPitch + side * kHalf + column + 5;
                            float sums[5] = {0, 0, 0, 0, 0};
                            [loop] for (uint d = 1; d <= 5; ++d) {
                                const float al = predictedRing[at - d], ar = predictedRing[at + d];
                                const float tl = targetRing[at - d], tr = targetRing[at + d];
                                sums[0] = fma(al + ar, weights[d], sums[0]);
                                sums[1] = fma(fma(al, al, ar * ar), weights[d], sums[1]);
                                sums[2] = fma(tl + tr, weights[d], sums[2]);
                                sums[3] = fma(fma(tl, tl, tr * tr), weights[d], sums[3]);
                                sums[4] = fma(fma(al, tl, ar * tr), weights[d], sums[4]);
                            }
                            const float ac = predictedRing[at], tc = targetRing[at];
                            const uint cell = (column * kHalfPitch + row) * 5;
                            work[cell] = fma(ac, weights[0], sums[0]);
                            work[cell + 1] = fma(ac * ac, weights[0], sums[1]);
                            work[cell + 2] = fma(tc, weights[0], sums[2]);
                            work[cell + 3] = fma(tc * tc, weights[0], sums[3]);
                            work[cell + 4] = fma(ac * tc, weights[0], sums[4]);
                        }
                        GroupMemoryBarrierWithGroupSync();
                        if (lane < partRows * kHalf) {
                            const uint column = lane % kHalf, row = partRow + lane / kHalf, q = side * kHalf + column;
                            const uint cell = (column * kHalfPitch + lane / kHalf + 5) * 5;
                            float m[5];
                            [unroll] for (uint f = 0; f < 5; ++f) {
                                float sum = 0.0f;
                                [loop] for (uint d = 1; d <= 5; ++d)
                                    sum = fma(work[cell - d * 5 + f] + work[cell + d * 5 + f], weights[d], sum);
                                m[f] = fma(work[cell + f], weights[0], sum);
                            }
                            const float mu = m[0], mt = m[2];
                            const float variance = fma(-mu, mu, m[1]) + fma(-mt, mt, m[3]), covariance = fma(-mu, mt, m[4]);
                            const float A = fma(mu, mu, mt * mt) + kC1, B = variance + kC2;
                            const float C = fma(2 * mu, mt, kC1), D = fma(2.0f, covariance, kC2);
                            const float invAB = 1.0f / (A * B), invAAB = 1.0f / (A * A * B), invABB = 1.0f / (A * B * B);
                            if (q >= 5 && q < 21 && row >= 5) {
                                const float2 value = float2((C * D) * invAB,
                                                            fma(2.0f, covariance, kContrastC2) / (variance + kContrastC2));
                                if (row < 21)
                                    mapTile[(row - 5) * 16 + q - 5] = value;
                                else
                                    mapCarry[(row - 21) * 16 + q - 5] = value;
                            }
                            const int x = x0 + int(q) - 5, y = y0 + int(row) - 5;
                            float3 partial = float3(0.0f);
                            if (p.weight > 0.0f && insideImage(p, x, y) && counted(p, x, y))
                                partial = partialScale * float3((mt * 2 * D) * invAB - (mt * 2 * C) * invAB -
                                                                    (mu * 2 * C * D) * invAAB + (mu * 2 * C * D) * invABB,
                                                                (-C * D) * invABB, (2 * C) * invAB);
                            const uint out = ringRow(row, spanOffset, kSpan) * kSpanPitch + q * 3;
                            partialsRing[out] = partial.x;
                            partialsRing[out + 1] = partial.y;
                            partialsRing[out + 2] = partial.z;
                        }
                        GroupMemoryBarrierWithGroupSync();
                    }
                }
                if (tile == 0 || ty >= 5)
                    map = mapTile[lane];
                if (inside) {
                    similaritySum[tile] += map.x;
                    contrastSum[tile] += map.y;
                }

                for (uint j = lane; j < kSpan * 16; j += 256) {
                    const uint at = ringRow(j / 16, spanOffset, kSpan) * kSpanPitch + (j % 16 + 5) * 3;
                    [unroll] for (uint f = 0; f < 3; ++f) {
                        float sum = 0.0f;
                        [loop] for (uint d = 1; d <= 5; ++d)
                            sum = fma(partialsRing[at - d * 3 + f] + partialsRing[at + d * 3 + f], weights[d], sum);
                        work[j * 3 + f] = fma(partialsRing[at + f], weights[0], sum);
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                if (inside) {
                    const uint cell = (lane + 80) * 3;
                    float m[3];
                    [unroll] for (uint f = 0; f < 3; ++f) {
                        float sum = 0.0f;
                        [loop] for (uint d = 1; d <= 5; ++d)
                            sum = fma(work[cell - d * 48 + f] + work[cell + d * 48 + f], weights[d], sum);
                        m[f] = fma(work[cell + f], weights[0], sum);
                    }
                    const float l1 = counted(p, px, py) ? (1.0f - p.weight) * sign(a - t) * chain : 0.0f;
                    writeFloat(p.grad, base + uint(py) * p.width + uint(px), l1 + fma(t, m[2], fma(2 * a, m[1], m[0])));
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
        float loss = 0.0f;
        for (uint tile = 0; tile < tiles; ++tile) {
            const int py = int((firstTile + tile) * 16 + ty);
            if (px >= int(p.width) || py >= int(p.height))
                continue;
            const float similarity = similaritySum[tile] * inverseChannels;
            writeMaps(p, image * pixels + uint(py) * p.width + uint(px), similarity, contrastSum[tile] * inverseChannels);
            if (counted(p, px, py))
                loss += (1.0f - p.weight) * differenceSum[tile] + p.weight * (float(p.channels) - similaritySum[tile]);
        }
        work[lane] = loss;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 128; stride > 0; stride /= 2) {
            if (lane < stride)
                work[lane] += work[lane + stride];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0)
            writeFloat(p.sums, strip, work[0]);
        GroupMemoryBarrierWithGroupSync();
    }
}
#else

float moment(Params p, uint base, int x, int y, uint field) {
    if (!insideImage(p, x, y))
        return 0;
    const uint i = base + uint(y) * p.width + uint(x);
    if (field == 2)
        return targetAt(p, i);
    return readFloat(isDecoupled() && field == 1 ? p.raw : p.corrected, i);
}
void storePartial(Params p, uint i, uint field, float value) {
    ((Ptr<uint16_t, Access.ReadWrite>)p.partials)[field * p.partialStride + i] = uint16_t(f32tof16(value));
}
float partial(Params p, uint base, int x, int y, uint field, float chain) {
    if (!insideImage(p, x, y) || !counted(p, x, y))
        return 0;
    const uint i = base + uint(y) * p.width + uint(x);
    float value = f16tof32(((Ptr<uint16_t, Access.Read>)p.partials)[field * p.partialStride + i]);
    if (masked && isDecoupled() && field == 1)
        value *= kRawMeanScale;
    const float weight = isDecoupled() && field > 0 ? 1.0f : p.weight;
    return -weight * value * chain;
}
// Match CUDA's weighted pair: round the right product and the pair before
// adding it to the running sum. Explicit fma/precise preserve those boundaries.
float accumulateWeightedPair(float sum, float left, float right, float wl, float wr) {
    precise float rightProduct = right * wr;
    precise float result = sum + fma(left, wl, rightProduct);
    return result;
}
// The similarity of one window, its contrast term, and the partials when the caller wants a gradient.
float finishMoments(Params p, uint i, float m[7], float invMass, float derivativeWeight, out float contrast) {
    float a = m[0], r = m[1], t = m[3];
    float A, variance, covariance;
    if (masked) {
        a *= invMass;
        r *= invMass;
        t *= invMass;
        // CUDA rounds mean products, then fuses normalization with subtraction, also where the mass is one.
        // Rounding normalized second moments first loses precision near flat windows.
        precise float aa = a * a, rr = r * r, tt = t * t, rt = r * t;
        precise float luminanceDenominator = (aa + tt) + kC1;
        A = luminanceDenominator;
        variance = fma(m[2], invMass, -rr) + fma(m[4], invMass, -tt);
        covariance = fma(m[5], invMass, -rt);
    } else {
        A = fma(a, a, t * t) + kC1;
        // The decoupled kernel of CUDA reuses the rounded target square of the luminance term here. Near flat
        // windows the contrast term shows that rounding.
        precise float tt = t * t;
        precise float targetVariance = m[4] - tt;
        variance = fma(-r, r, m[2]) + (isDecoupled() ? targetVariance : fma(-t, t, m[4]));
        covariance = fma(-r, t, m[5]);
    }
    const float B = variance + kC2;
    const float C = fma(2 * a, t, kC1), D = fma(2.0f, covariance, kC2);
    contrast = channelMaps ? D / B : fma(2.0f, covariance, kContrastC2) / (variance + kContrastC2);
    if (isDecoupled()) {
        const float lum = C / A, cs = D / B;
        if (p.partials != 0) {
            storePartial(p, i, 0, cs * (2 * (t * A - a * C) / (A * A)) * derivativeWeight);
            const float dv = p.weight * (-(lum * D) / (B * B));
            const float dc = p.weight * ((2 * lum) / B);
            storePartial(p, i, 1, (dv * (-2 * r) + dc * (-t)) * (masked ? derivativeWeight * (1.0f / kRawMeanScale) : derivativeWeight));
            storePartial(p, i, 2, dv * derivativeWeight);
            storePartial(p, i, 3, dc * derivativeWeight);
        }
        return lum * cs;
    }
    const float invAB = 1.0f / (A * B), invAAB = 1.0f / (A * A * B), invABB = 1.0f / (A * B * B);
    if (p.partials != 0) {
        if (masked) {
            const float dmu = (t * 2 * D) / (A * B) - (t * 2 * C) / (A * B) -
                              (a * 2 * C * D) / (A * A * B) + (a * 2 * C * D) / (A * B * B);
            storePartial(p, i, 0, dmu * derivativeWeight);
            storePartial(p, i, 1, ((-C * D) / (A * B * B)) * derivativeWeight);
            storePartial(p, i, 2, ((2 * C) / (A * B)) * derivativeWeight);
        } else {
            storePartial(p, i, 0, (t * 2 * D) * invAB - (t * 2 * C) * invAB - (a * 2 * C * D) * invAAB + (a * 2 * C * D) * invABB);
            storePartial(p, i, 1, (-C * D) * invABB);
            storePartial(p, i, 2, (2 * C) * invAB);
        }
    }
    return (C * D) * invAB;
}
void finishGradient(Params p, uint i, int x, int y, float m[4], float chain) {
    const float a = readFloat(p.corrected, i), t = targetAt(p, i);
    const float centerWeight = maskAt(p, uint(y) * p.width + uint(x));
    const float l1 = counted(p, x, y) ? (1 - p.weight) * sign(a - t) * chain * centerWeight : 0.0f;
    writeFloat(p.grad, i, l1 + centerWeight * (isDecoupled() ? m[0] : fma(t, m[2], fma(2 * a, m[1], m[0]))));
    if (isDecoupled())
        writeFloat(p.gradRaw, i, centerWeight * fma(t, m[3], fma(2 * readFloat(p.raw, i), m[2], m[1])));
}
// Both separable passes stay in one workgroup. Match CUDA's weighted moment
// rounding and retain half-rounded partials and zero padding at image edges.
// The horizontal pass writes 16 columns across 26 halo rows (416 entries).
// Specialize scratch fields to avoid reserving masked/decoupled workspace
// for paths that never access it.
#if PHOTO_PASS == 1
static const bool moments = true;
static const uint tileFields = (operation >> 3u) >= 4 ? 7 : 6;
static const uint inputFields = (operation >> 3u) >= 4 ? 4 : 3;
groupshared float2 sumTree[256];
#else
static const bool moments = false;
static const uint tileFields = ((operation >> 3u) == 3 || (operation >> 3u) == 5) ? 4 : 3;
static const uint inputFields = 4;
groupshared float2 sumTree[1];
#endif
groupshared float verticalTile[tileFields][416];
groupshared float fusedInput[inputFields][676];
// One past the last tile with a window weight other than one, and with a weighted pixel.
groupshared uint weightedTileEnd, keptTileEnd;

void fusedFilter(Params p, uint group, uint lane, uint groupCount) {
    const uint columns = (p.width + 15) / 16, rows = (p.height + 15) / 16;
    const uint tiles = columns * rows * p.batch, pixels = p.width * p.height;
    const float inverseChannels = 1.0f / float(p.channels);
    const uint fields = moments ? (masked ? 7 : 6) : (isDecoupled() ? 4 : 3);
    if (lane == 0) {
        weightedTileEnd = 0;
        keptTileEnd = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    const float chain = moments ? 0.0f : lossChain(p);
    for (uint tile = group; tile < tiles; tile += groupCount) {
        const uint image = tile / (columns * rows);
        const int ox = int((tile % columns) * 16), oy = int(((tile / columns) % rows) * 16);
        const int x = ox + int(lane % 16), y = oy + int(lane / 16);
        const bool inside = x < int(p.width) && y < int(p.height);
        const uint pixel = inside ? uint(y) * p.width + uint(x) : 0;
        const float centre = inside ? maskAt(p, pixel) : 0.0f;
        bool weighted = false;
        if (masked) {
            bool partialSupport = false;
            if (moments) {
                const uint anchorX = min(uint(ox + 8), p.width - 1), anchorY = min(uint(oy + 8), p.height - 1);
                const float invMaskScale = 1.0f / max(1.0f, maskAt(p, anchorY * p.width + anchorX));
                for (uint j = lane; j < 676; j += 256) {
                    const int wx = ox + int(j % 26) - 5, wy = oy + int(j / 26) - 5;
                    const float weight = (insideImage(p, wx, wy) ? maskAt(p, uint(wy) * p.width + uint(wx)) : 1.0f) * invMaskScale;
                    fusedInput[3][j] = weight;
                    partialSupport = partialSupport || weight != 1.0f;
                }
            }
            if (WaveActiveAnyTrue(partialSupport) && WaveIsFirstLane())
                InterlockedMax(weightedTileEnd, tile + 1);
            if (WaveActiveAnyTrue(centre != 0.0f) && WaveIsFirstLane())
                InterlockedMax(keptTileEnd, tile + 1);
            GroupMemoryBarrierWithGroupSync();
            // A tile whose whole window has mask one keeps the unmasked rounding and mass one.
            weighted = weightedTileEnd == tile + 1;
            // An ignored tile adds no loss, and no gradient crosses into it.
            if (keptTileEnd != tile + 1) {
                if (inside) {
                    for (uint c = 0; c < p.channels; ++c) {
                        const uint i = (image * p.channels + c) * pixels + pixel;
                        if (!moments) {
                            writeFloat(p.grad, i, 0.0f);
                            if (isDecoupled())
                                writeFloat(p.gradRaw, i, 0.0f);
                        } else {
                            if (p.partials != 0)
                                for (uint f = 0; f < (isDecoupled() ? 4 : 3); ++f)
                                    storePartial(p, i, f, 0.0f);
                            if (p.stage == 7)
                                writeFloat(p.ssim, i, 1.0f);
                        }
                    }
                    if (moments && p.stage != 7)
                        writeMaps(p, image * pixels + pixel, 1.0f, 1.0f);
                }
                if (moments && p.sums != 0 && lane == 0) {
                    writeFloat(p.sums, tile, 0.0f);
                    writeFloat(p.sums, tiles + tile, 0.0f);
                }
                GroupMemoryBarrierWithGroupSync();
                continue;
            }
        }
        float similaritySum = 0.0f, contrastSum = 0.0f, loss = 0.0f;
        for (uint channel = 0; channel < p.channels; ++channel) {
            const uint base = (image * p.channels + channel) * pixels;
            for (uint j = lane; j < 676; j += 256) {
                const int sx = ox + int(j % 26) - 5, sy = oy + int(j / 26) - 5;
                if (moments) {
                    fusedInput[0][j] = moment(p, base, sx, sy, 0);
                    fusedInput[1][j] = isDecoupled() ? moment(p, base, sx, sy, 1) : fusedInput[0][j];
                    fusedInput[2][j] = moment(p, base, sx, sy, 2);
                } else {
                    [loop] for (uint f = 0; f < fields; ++f) fusedInput[f][j] = partial(p, base, sx, sy, f, chain);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint j = lane; j < 416; j += 256) {
                const uint center = (j / 16) * 26 + (j % 16) + 5;
                float sums[7] = {0, 0, 0, 0, 0, 0, 0};
                if (weighted)
                    sums[6] = fusedInput[3][center] * weights[0];
                [loop] for (uint d = 1; d <= 5; ++d) {
                    if (moments) {
                        const float al = fusedInput[0][center - d], ar = fusedInput[0][center + d];
                        const float rl = fusedInput[1][center - d], rr = fusedInput[1][center + d];
                        const float tl = fusedInput[2][center - d], tr = fusedInput[2][center + d];
                        if (weighted) {
                            const float ml = fusedInput[3][center - d], mr = fusedInput[3][center + d];
                            const float wl = ml * weights[d], wr = mr * weights[d];
                            sums[6] = fma(ml + mr, weights[d], sums[6]);
                            sums[0] = accumulateWeightedPair(sums[0], al, ar, wl, wr);
                            sums[1] = accumulateWeightedPair(sums[1], rl, rr, wl, wr);
                            sums[2] = accumulateWeightedPair(sums[2], rl * rl, rr * rr, wl, wr);
                            sums[3] = accumulateWeightedPair(sums[3], tl, tr, wl, wr);
                            sums[4] = accumulateWeightedPair(sums[4], tl * tl, tr * tr, wl, wr);
                            sums[5] = accumulateWeightedPair(sums[5], rl * tl, rr * tr, wl, wr);
                        } else {
                            sums[0] = fma(al + ar, weights[d], sums[0]);
                            sums[1] = fma(rl + rr, weights[d], sums[1]);
                            sums[2] = fma(fma(rl, rl, rr * rr), weights[d], sums[2]);
                            sums[3] = fma(tl + tr, weights[d], sums[3]);
                            sums[4] = fma(fma(tl, tl, tr * tr), weights[d], sums[4]);
                            sums[5] = fma(fma(rl, tl, rr * tr), weights[d], sums[5]);
                        }
                    } else {
                        [loop] for (uint f = 0; f < fields; ++f) sums[f] = fma(fusedInput[f][center - d] + fusedInput[f][center + d], weights[d], sums[f]);
                    }
                }
                if (moments) {
                    const float a = fusedInput[0][center], r = fusedInput[1][center], t = fusedInput[2][center];
                    const float mc = masked ? fusedInput[3][center] : 1.0f;
                    // CUDA weights the center coefficient before multiplying a moment.
                    const float wc = weighted ? mc * weights[0] : weights[0];
                    const float v[7] = {a, r, r * r, t, t * t, r * t, mc};
                    [loop] for (uint f = 0; f < fields; ++f)
                        verticalTile[f][j] = f == 6 ? sums[f] : fma(v[f], wc, sums[f]);
                } else {
                    [loop] for (uint f = 0; f < fields; ++f) verticalTile[f][j] = fma(fusedInput[f][center], weights[0], sums[f]);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (inside) {
                const uint center = lane + 80;
                float m[7] = {0, 0, 0, 0, 0, 0, 0};
                [loop] for (uint f = 0; f < fields; ++f) {
                    if (moments && !isDecoupled() && f == 1) {
                        m[1] = m[0];
                        continue;
                    }
                    float sum = weighted && f == 6 ? verticalTile[f][center] * weights[0] : 0;
                    [loop] for (uint d = 1; d <= 5; ++d) sum = fma(verticalTile[f][center - d * 16] + verticalTile[f][center + d * 16], weights[d], sum);
                    m[f] = weighted && f == 6 ? sum : fma(verticalTile[f][center], weights[0], sum);
                }
                const uint i = base + pixel;
                if (moments) {
                    const float invMass = weighted ? (m[6] >= 1.0e-30f ? 1.0f / m[6] : 0.0f) : 1.0f;
                    const float centerWeight = masked ? fusedInput[3][lane / 16 * 26 + lane % 16 + 135] : 1.0f;
                    float contrast;
                    const float similarity = finishMoments(p, i, m, invMass, centerWeight * invMass, contrast);
                    similaritySum += similarity;
                    contrastSum += contrast;
                    if (channelMaps)
                        writeMaps(p, i, similarity, contrast);
                    if (p.stage == 7)
                        writeFloat(p.ssim, i, centre > 0.0f ? similarity : 1.0f);
                    const uint middle = (lane / 16 + 5) * 26 + lane % 16 + 5;
                    loss += (1 - p.weight) * abs(fusedInput[0][middle] - fusedInput[2][middle]) + p.weight * (1 - similarity);
                } else {
                    float dm[4];
                    [loop] for (uint f = 0; f < 4; ++f) dm[f] = m[f];
                    finishGradient(p, i, x, y, dm, chain);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (!moments || p.stage == 7)
            continue;
        if (inside) {
            const bool kept = !masked || centre > 0.0f;
            const uint at = image * pixels + pixel;
            const float similarity = kept ? similaritySum * inverseChannels : 1.0f, contrast = kept ? contrastSum * inverseChannels : 1.0f;
            if (channelMaps)
                writeError(p, at, similarity, contrast);
            else
                writeMaps(p, at, similarity, contrast);
        }
        // The loss and, once for the images that share it, the mask, summed over the tile.
        sumTree[lane] = inside && counted(p, x, y) ? float2(loss * (masked ? centre : 1.0f), image == 0 ? centre : 0.0f) : float2(0.0f);
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 128; stride > 0; stride /= 2) {
            if (lane < stride)
                sumTree[lane] += sumTree[lane + stride];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0) {
            writeFloat(p.sums, tile, sumTree[0].x);
            if (masked)
                writeFloat(p.sums, tiles + tile, sumTree[0].y);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 groups = spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
    Params p = parameters;
#if PHOTO_PASS == 2
    stripPass(p, gid.x, lane, groups.x);
#else
    fusedFilter(p, gid.x, lane, groups.x);
#endif
}
