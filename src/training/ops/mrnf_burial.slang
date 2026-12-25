// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// MRNF growth need and retirement with the ground support envelope (mrnf_growth_kernels.cu, mrnf_retire_kernels.cu,
// support_envelope.cuh). An absent input is a null pointer; without `settings` nothing is buried.
#include "../../core/include/core/gpu_address.slangh"

// The envelope and the limits of one call, floats throughout: the block has no room for them beside the pointers.
struct Settings {
    float nx, ny; // grid cells, whole numbers
    float nX, nY, nZ, e1X, e1Y, e1Z, e2X, e2Y, e2Z;
    float u0, v0, inverseCell;
    float giantLogSizeFloor, rayMinDepth, rayMinPlungeTan;
    float faintOpacityCutoff;                                        // growth
    float minProjectedViews, maxReach, maxWindowErrorPerView;        // evidence, here and below
    float minDepth, deepLocalMinDepth;
    float local, rayCrossing, rayIgnoresWindowError, rankAfterDead, keptOnly; // 0 or 1
};
struct Parameters {
    Ptr<float, Access.ReadWrite> error;          // fold_need, need_partials [rows]
    Ptr<uint, Access.ReadWrite> partials;        // need_partials, need_scale: 4 words per group
    Ptr<float, Access.ReadWrite> scale;          // need_scale, fold_need: the mean error, 0 without a positive error
    Ptr<float, Access.Read> peak;                // retire, here and below [rows]
    Ptr<float, Access.Read> renders;
    Ptr<float, Access.Read> rawOpacity;          // also growth
    Ptr<uint8_t, Access.Read> prune;
    Ptr<uint8_t, Access.Read> freeRows;          // also need_partials
    Ptr<uint8_t, Access.Read> frozen;            // [frozenRows]
    Ptr<float, Access.Read> coveredFactor;
    Ptr<uint8_t, Access.ReadWrite> eligible;
    Ptr<float, Access.ReadWrite> key;
    Ptr<Settings, Access.Read> settings;
    Ptr<float, Access.Read> grid;                // [nx, ny]
    Ptr<float, Access.Read> means;               // [rows, 3]
    Ptr<float, Access.Read> logScales;           // [rows, 3]
    Ptr<float, Access.Read> rayDepth;            // [rows, 6]
    Ptr<float, Access.Read> renderedCount;
    Ptr<float, Access.Read> windowError;
    Ptr<float, Access.Read> opportunityError;
    Ptr<float, Access.Read> opportunityViews;
    Ptr<uint, Access.ReadWrite> counts;          // [5]
    Ptr<uint8_t, Access.ReadWrite> category;
    uint rows, frozenRows, groups;
    float x, y, z;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

static const float kSmallestNormal = 1.17549435e-38f;
// Splats at least this opaque rank by their reach alone; fainter ones by peak / floor.
static const float kReachOpacityFloor = 0.35f;

float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
bool flag(Ptr<uint8_t, Access.Read> flags, uint row) { return uint64_t(flags) != 0 && uint(elementAt(flags, row)[0]) != 0u; }

bool envelopeActive(Settings s) { return uint64_t(p.grid) != 0 && s.nx > 0.0f && s.ny > 0.0f && s.inverseCell > 0.0f; }
float cutoff(Settings s, int iu, int iv) { return elementAt(p.grid, uint64_t(iu) * uint64_t(s.ny) + uint64_t(iv))[0]; }

// The splat (u, v, h) lies more than `depth` below its cell's cutoff while the camera at height `observer` lies above.
bool buriedLocally(Settings s, float3 splat, float observer, float depth) {
    if (!envelopeActive(s))
        return false;
    const float fu = floor((splat.x - s.u0) * s.inverseCell), fv = floor((splat.y - s.v0) * s.inverseCell);
    // Also false for NaN.
    if (!(fu >= 0.0f && fu < s.nx && fv >= 0.0f && fv < s.ny))
        return false;
    const float cut = cutoff(s, int(fu), int(fv));
    return isfinite(cut) && observer > cut && cut - splat.z > depth;
}

// The descending ray from the camera to the splat passes from above a cell's cutoff to below it inside the cell and
// ends more than `depth` below that cutoff. A walk over the grid cells on the way.
bool crossesGround(Settings s, float3 camera, float3 splat, float depth, float plungeTan) {
    if (!envelopeActive(s))
        return false;
    const float dh = splat.z - camera.z;
    if (!(dh < -1e-6f))
        return false;
    if (plungeTan > 0.0f) {
        const float du = splat.x - camera.x, dv = splat.y - camera.y;
        if (!(dh * dh > (plungeTan * plungeTan) * (du * du + dv * dv)))
            return false;
    }
    const float2 origin = float2(s.u0, s.v0), size = float2(s.nx, s.ny);
    const float2 g0 = (camera.xy - origin) * s.inverseCell, g1 = (splat.xy - origin) * s.inverseCell;
    const float2 d = g1 - g0;
    float tMin = 0.0f, tMax = 1.0f;
    for (int a = 0; a < 2; ++a) {
        if (abs(d[a]) < 1e-8f) {
            if (g0[a] < 0.0f || g0[a] >= size[a])
                return false;
        } else {
            const float inverse = 1.0f / d[a];
            const float t0 = (0.0f - g0[a]) * inverse, t1 = (size[a] - g0[a]) * inverse;
            tMin = max(tMin, min(t0, t1));
            tMax = min(tMax, max(t0, t1));
        }
    }
    if (!(tMin < tMax))
        return false;
    int2 cell, step;
    float2 tDelta, tNext;
    for (int a = 0; a < 2; ++a) {
        cell[a] = int(clamp(floor(fma(tMin, d[a], g0[a])), 0.0f, size[a] - 1.0f));
        step[a] = d[a] > 1e-8f ? 1 : (d[a] < -1e-8f ? -1 : 0);
        tDelta[a] = step[a] != 0 ? abs(1.0f / d[a]) : 1e30f;
        tNext[a] = step[a] == 0 ? 1e30f : (float(step[a] > 0 ? cell[a] + 1 : cell[a]) - g0[a]) / d[a];
        tNext[a] = max(tNext[a], tMin);
    }
    const int2 cells = int2(size);
    const int steps = cells.x + cells.y + 4;
    float t = tMin;
    for (int i = 0; i < steps && t < tMax; ++i) {
        const float exit = min(tMax, min(tNext.x, tNext.y));
        if (exit > t) {
            const float cut = cutoff(s, cell.x, cell.y);
            if (isfinite(cut) && camera.z > cut && fma(t, dh, camera.z) >= cut && fma(exit, dh, camera.z) < cut &&
                cut - splat.z > depth)
                return true;
        }
        const int a = tNext.x <= tNext.y ? 0 : 1;
        t = tNext[a];
        tNext[a] += tDelta[a];
        cell[a] += step[a];
        if (cell[a] < 0 || cell[a] >= cells[a])
            break;
    }
    return false;
}

float largestLogScale(uint row) {
    const float3 s = loadFloat3(p.logScales, row);
    return max(max(s.x, s.y), s.z);
}
// (along e1, along e2, height) of a point.
float3 onEnvelope(Settings s, float3 v) {
    return float3(v.x * s.e1X + v.y * s.e1Y + v.z * s.e1Z, v.x * s.e2X + v.y * s.e2Y + v.z * s.e2Z,
                  v.x * s.nX + v.y * s.nY + v.z * s.nZ);
}
// The camera position of the row's ray-depth state, if it was observed.
bool observerOf(uint row, out float3 observer) {
    observer = float3(0.0f);
    if (uint64_t(p.rayDepth) == 0)
        return false;
    const Ptr<float, Access.Read> state = rowAt(p.rayDepth, row, 6u);
    observer = float3(state[0], state[1], state[2]);
    return state[5] >= 0.0f && all(isfinite(observer));
}

float needWeight(float error, float scale, uint row) {
    if (!(error > 0.0f))
        return 0.0f;
    const float x = min(error / scale, p.y);
    const float weight = pow(x, p.z);
    if (uint64_t(p.settings) == 0 || uint64_t(p.grid) == 0 || uint64_t(p.rayDepth) == 0)
        return weight;
    const Settings s = p.settings[0];
    float3 observer;
    if (!(largestLogScale(row) >= s.giantLogSizeFloor) || !observerOf(row, observer))
        return weight;
    const float3 mean = loadFloat3(p.means, row);
    if (!all(isfinite(mean)))
        return weight;
    const float3 a = onEnvelope(s, observer), m = onEnvelope(s, mean);
    if (!buriedLocally(s, m, a.z, 0.0f) && !crossesGround(s, a, m, s.rayMinDepth, s.rayMinPlungeTan))
        return weight;
    return sigmoid(elementAt(p.rawOpacity, row)[0]) < s.faintOpacityCutoff ? 0.0f : min(weight, x);
}

groupshared float2 sums[256];
groupshared uint2 tallies[256];

// a + b with b's rounding error kept: value in x, error in y.
float2 addPair(float2 a, float2 b) {
    const float s = a.x + b.x;
    const float v = s - a.x;
    const float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;
    const float hi = s + e;
    return float2(hi, e - (hi - s));
}
void reduceGroup(uint lane) {
    GroupMemoryBarrierWithGroupSync();
    for (uint offset = 128u; offset > 0u; offset >>= 1) {
        if (lane < offset) {
            sums[lane] = addPair(sums[lane], sums[lane + offset]);
            tallies[lane] += tallies[lane + offset];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// Error sum and count of the rows `freeRows` does not mark, and the number of positive errors, per group.
[shader("compute")][numthreads(256, 1, 1)]
void need_partials(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    float2 sum = float2(0.0f);
    uint2 tally = uint2(0u);
    const uint64_t stride = uint64_t(p.groups) * 256u;
    for (uint64_t i = uint64_t(group.x) * 256u + lane; i < p.rows; i += stride) {
        const float error = elementAt(p.error, i)[0];
        if (!flag(p.freeRows, uint(i))) {
            sum = addPair(sum, float2(error, 0.0f));
            ++tally.x;
        }
        if (error > 0.0f)
            ++tally.y;
    }
    sums[lane] = sum;
    tallies[lane] = tally;
    reduceGroup(lane);
    if (lane == 0u) {
        const Ptr<uint, Access.ReadWrite> result = rowAt(p.partials, group.x, 4u);
        result[0] = asuint(sums[0].x);
        result[1] = asuint(sums[0].y);
        result[2] = tallies[0].x;
        result[3] = tallies[0].y;
    }
}

[shader("compute")][numthreads(256, 1, 1)]
void need_scale(uint lane : SV_GroupIndex) {
    float2 sum = float2(0.0f);
    uint2 tally = uint2(0u);
    for (uint i = lane; i < p.groups; i += 256u) {
        const Ptr<uint, Access.ReadWrite> partial = rowAt(p.partials, i, 4u);
        sum = addPair(sum, float2(asfloat(partial[0]), asfloat(partial[1])));
        tally += uint2(partial[2], partial[3]);
    }
    sums[lane] = sum;
    tallies[lane] = tally;
    reduceGroup(lane);
    if (lane == 0u)
        p.scale[0] = tallies[0].y == 0u ? 0.0f : max(sums[0].x / float(max(tallies[0].x, 1u)), kSmallestNormal);
}

// NEED: (error / scale clamped at y) to the power z, 0 without error. The scale is x or, where bound, `scale`, whose
// 0 says that no error is positive and leaves everything as it is.
[shader("compute")][numthreads(256, 1, 1)]
void fold_need(uint3 id : SV_DispatchThreadID) {
    const uint i = id.x;
    if (i >= p.rows)
        return;
    const float scale = uint64_t(p.scale) != 0 ? p.scale[0] : p.x;
    if (scale == 0.0f)
        return;
    const Ptr<float, Access.ReadWrite> error = elementAt(p.error, i);
    error[0] = needWeight(error[0], scale, i);
}

float reachOf(float peak, float rawOpacity, float floor) {
    const float opacity = max(sigmoid(rawOpacity), floor);
    return peak >= opacity ? 1.0f : clamp(peak / opacity, 0.0f, 1.0f);
}
void tally(uint index) {
    if (uint64_t(p.counts) != 0)
        InterlockedAdd(p.counts[index], 1u);
}

// 0: not buried or not proven, 1: buried under its own cell, 2: the camera's ray crosses the ground.
uint burialOf(Settings s, uint row, float peak, float renders, float rawOpacity) {
    const float projected = uint64_t(p.renderedCount) != 0 ? elementAt(p.renderedCount, row)[0] : renders;
    if (!(renders >= p.x && projected >= s.minProjectedViews) || !(largestLogScale(row) >= s.giantLogSizeFloor))
        return 0u;
    if (uint64_t(p.opportunityError) != 0 && uint64_t(p.opportunityViews) != 0 &&
        elementAt(p.opportunityError, row)[0] > elementAt(p.opportunityViews, row)[0])
        return 0u;
    const float reach = reachOf(peak, rawOpacity, 1e-6f);
    const bool inactive = reach < s.maxReach && (s.maxReach > 0.03f || peak < p.z);
    bool quiet = s.maxWindowErrorPerView < 0.0f;
    if (!quiet && uint64_t(p.windowError) != 0) {
        const float error = elementAt(p.windowError, row)[0];
        quiet = isfinite(error) && (s.maxWindowErrorPerView == 0.0f
                                        ? error == 0.0f
                                        : error <= s.maxWindowErrorPerView * max(1.0f, projected));
    }
    const bool mayIgnoreError = s.deepLocalMinDepth > 0.0f || s.rayIgnoresWindowError != 0.0f;
    // Without counts to fill, rows that cannot qualify skip the envelope.
    if (uint64_t(p.counts) == 0 && (!inactive || (!quiet && !mayIgnoreError)))
        return 0u;
    float3 observer;
    if (!observerOf(row, observer)) {
        if (inactive && (quiet || mayIgnoreError))
            tally(2u);
        return 0u;
    }
    const float3 mean = loadFloat3(p.means, row);
    if (!all(isfinite(mean)))
        return 0u;
    const float3 a = onEnvelope(s, observer), m = onEnvelope(s, mean);
    const bool localBurial = s.local != 0.0f && buriedLocally(s, m, a.z, s.minDepth);
    const bool deepBurial = localBurial && s.deepLocalMinDepth > 0.0f && buriedLocally(s, m, a.z, s.deepLocalMinDepth);
    const bool crossing = !localBurial && s.rayCrossing != 0.0f &&
                          crossesGround(s, a, m, s.rayMinDepth > 0.0f ? s.rayMinDepth : s.minDepth, s.rayMinPlungeTan);
    if (!localBurial && !crossing)
        return 0u;
    if (!inactive) {
        tally(3u);
        return 0u;
    }
    if (!quiet && !deepBurial && !(crossing && s.rayIgnoresWindowError != 0.0f)) {
        tally(4u);
        return 0u;
    }
    tally(localBurial ? 0u : 1u);
    return localBurial ? 1u : 2u;
}

// Which rows may retire and their key. x: grace, y: keep-covered reach, z: peak of a dead row.
[shader("compute")][numthreads(256, 1, 1)]
void retire_candidates(uint3 id : SV_DispatchThreadID) {
    const uint i = id.x;
    if (i >= p.rows)
        return;
    const bool frozen = i < p.frozenRows && flag(p.frozen, i);
    uint buried = 0u;
    bool eligible = false;
    float key = 1.0f;
    if (!flag(p.prune, i) && !flag(p.freeRows, i) && !frozen) {
        const float peak = elementAt(p.peak, i)[0], renders = elementAt(p.renders, i)[0];
        const float rawOpacity = elementAt(p.rawOpacity, i)[0];
        bool kept = uint64_t(p.coveredFactor) != 0 && elementAt(p.coveredFactor, i)[0] < p.y;
        bool afterDead = false;
        if (uint64_t(p.settings) != 0 && uint64_t(p.grid) != 0) {
            const Settings s = p.settings[0];
            if ((kept || s.keptOnly == 0.0f) && (s.local != 0.0f || s.rayCrossing != 0.0f))
                buried = burialOf(s, i, peak, renders, rawOpacity);
            afterDead = buried != 0u && s.rankAfterDead != 0.0f;
            kept = kept && buried == 0u;
        }
        eligible = renders >= p.x && !kept;
        // Dead rows land in [-1, -1 + z), buried rows on request in [-0.50, -0.01], the others at their reach.
        const float reach = reachOf(peak, rawOpacity, kReachOpacityFloor);
        key = peak < p.z ? peak - 1.0f : (afterDead ? -0.50f + 0.49f * reach : reach);
    }
    elementAt(p.eligible, i)[0] = uint8_t(eligible ? 1u : 0u);
    elementAt(p.key, i)[0] = key;
    if (uint64_t(p.category) != 0)
        elementAt(p.category, i)[0] = uint8_t(buried);
}
