// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// What MRNF does to every splat, or to the splats a view reached, after a training step (mrnf_growth_kernels.cu,
// mcmc_kernels.cu). An absent input is a null pointer.
#include "../../core/include/core/gpu_address.slangh"
struct Parameters {
    Ptr<uint, Access.Read> visible;               // rows to visit; null: rows 0 .. count - 1
    Ptr<float, Access.ReadWrite> refineWeight;    // [rows]
    Ptr<float, Access.ReadWrite> info;            // densification rows, [4, rows] or [2, rows]
    Ptr<float, Access.ReadWrite> coverageViews;   // [rows]
    Ptr<uint8_t, Access.Read> frozen;             // [frozenRows]
    Ptr<float, Access.ReadWrite> stepPeak;        // [rows], read and cleared
    Ptr<float, Access.ReadWrite> peak;            // [rows]
    Ptr<float, Access.ReadWrite> renders;         // [rows]
    Ptr<float, Access.ReadWrite> error;           // opportunities, ranks, edge scores, error maxima [rows]
    Ptr<float, Access.ReadWrite> mass;            // opportunities, edge score sums [rows]
    Ptr<float, Access.ReadWrite> views;           // [rows]
    Ptr<float, Access.ReadWrite> windowError;     // [rows]
    Ptr<float, Access.Read> windowMass;           // [rows]
    Ptr<float, Access.Read> windowViews;          // [rows]
    uint count, rows, frozenRows;
    float x, y;
    uint padding;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

// Exponent applied to each view's per-splat error sum before it enters the window.
static const float kViewErrorPower = 0.2f;

bool frozenAt(uint row) { return uint64_t(p.frozen) != 0 && row < p.frozenRows && uint(elementAt(p.frozen, row)[0]) != 0u; }

// The row this thread visits, or false past the end.
bool rowOf(uint index, out uint row) {
    row = index;
    if (index >= p.count)
        return false;
    if (uint64_t(p.visible) != 0)
        row = elementAt(p.visible, index)[0];
    return row < p.rows;
}

// Folds one view's coverage, error and blend peak into the window and clears them, writing only what changes. Every
// value is read before the first clear.
[shader("compute")][numthreads(256, 1, 1)]
void fold_step_stats(uint3 id : SV_DispatchThreadID) {
    uint row;
    if (!rowOf(id.x, row))
        return;
    const uint64_t n = p.rows;
    const bool frozen = frozenAt(row);
    if (uint64_t(p.info) != 0 && uint64_t(p.refineWeight) != 0) {
        const Ptr<float, Access.ReadWrite> coverageAt = elementAt(p.info, row), errorAt = elementAt(p.info, n + row);
        const Ptr<float, Access.ReadWrite> sumAt = elementAt(p.info, 2 * n + row), viewsAt = elementAt(p.info, 3 * n + row);
        const Ptr<float, Access.ReadWrite> weightAt = elementAt(p.refineWeight, row);
        const float coverage = coverageAt[0], error = errorAt[0];
        if (uint64_t(p.coverageViews) != 0 && coverage > 0.0f)
            elementAt(p.coverageViews, row)[0] += 1.0f;
        if (error > 0.0f) {
            const float compressed = pow(error, kViewErrorPower);
            if (!frozen)
                weightAt[0] += compressed;
            if (compressed > 0.0f)
                viewsAt[0] += 1.0f;
        }
        if (frozen) {
            if (weightAt[0] != 0.0f)
                weightAt[0] = 0.0f;
            if (sumAt[0] != 0.0f)
                sumAt[0] = 0.0f;
        } else if (coverage != 0.0f) {
            sumAt[0] += coverage;
        }
        if (coverage != 0.0f)
            coverageAt[0] = 0.0f;
        if (error != 0.0f)
            errorAt[0] = 0.0f;
    }
    if (uint64_t(p.stepPeak) != 0) {
        const Ptr<float, Access.ReadWrite> stepAt = elementAt(p.stepPeak, row);
        const float step = stepAt[0];
        if (step > 0.0f) {
            elementAt(p.renders, row)[0] += 1.0f;
            const float scaled = step * p.x;
            const Ptr<float, Access.ReadWrite> peakAt = elementAt(p.peak, row);
            if (scaled > peakAt[0])
                peakAt[0] = scaled;
        }
        if (step != 0.0f)
            stepAt[0] = 0.0f;
    }
}

// Limits the old sample count where the window saw the row; an absent window carries the estimate as it is.
[shader("compute")][numthreads(256, 1, 1)]
void update_opportunities(uint3 id : SV_DispatchThreadID) {
    const uint i = id.x;
    if (i >= p.count)
        return;
    const Ptr<float, Access.ReadWrite> error = elementAt(p.error, i), views = elementAt(p.views, i);
    const Ptr<float, Access.ReadWrite> window = elementAt(p.windowError, i);
    const float seen = elementAt(p.windowViews, i)[0];
    if (seen > 0.0f) {
        const float keep = p.x / max(p.x, views[0]);
        const Ptr<float, Access.ReadWrite> mass = elementAt(p.mass, i);
        error[0] = keep * error[0] + window[0];
        mass[0] = keep * mass[0] + elementAt(p.windowMass, i)[0];
        views[0] = keep * views[0] + seen;
    }
    window[0] = error[0] / max(1.0f, views[0]);
}

// x: coverage power, y: peak power.
[shader("compute")][numthreads(256, 1, 1)]
void peak_salience_rank(uint3 id : SV_DispatchThreadID) {
    const uint i = id.x;
    if (i >= p.count)
        return;
    const Ptr<float, Access.ReadWrite> ranked = elementAt(p.error, i);
    const float coverage = max(ranked[0], 0.0f);
    float score = p.x == 1.0f ? coverage : (p.x == 0.5f ? sqrt(coverage) : pow(coverage + 1e-12f, p.x));
    if (uint64_t(p.peak) != 0 && p.y > 0.0f) {
        const float peak = max(elementAt(p.peak, i)[0], 1e-6f);
        score *= p.y == 1.0f ? peak : pow(peak, p.y);
    }
    ranked[0] = score;
}

// error: one view's edge scores, cleared; mass: their sum; x: the denominator.
[shader("compute")][numthreads(256, 1, 1)]
void accumulate_edge_scores(uint3 id : SV_DispatchThreadID) {
    const uint i = id.x;
    if (i >= p.count)
        return;
    const Ptr<float, Access.ReadWrite> score = elementAt(p.error, i);
    const float value = score[0];
    if (value == 0.0f)
        return;
    if (p.x > 0.0f && isfinite(value) && !frozenAt(i))
        elementAt(p.mass, i)[0] += value / p.x;
    score[0] = 0.0f;
}

// error: the running maxima; info: this view's weights (row 0) and errors (row 1), both cleared.
[shader("compute")][numthreads(256, 1, 1)]
void max_error(uint3 id : SV_DispatchThreadID) {
    uint row;
    if (!rowOf(id.x, row))
        return;
    const Ptr<float, Access.ReadWrite> weightAt = elementAt(p.info, row), errorAt = elementAt(p.info, uint64_t(p.rows) + row);
    const Ptr<float, Access.ReadWrite> maximum = elementAt(p.error, row);
    const float error = errorAt[0];
    if (frozenAt(row)) {
        if (maximum[0] != 0.0f)
            maximum[0] = 0.0f;
    } else if (error > maximum[0]) {
        maximum[0] = error;
    }
    if (error != 0.0f)
        errorAt[0] = 0.0f;
    if (weightAt[0] != 0.0f)
        weightAt[0] = 0.0f;
}
