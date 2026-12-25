// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// Keeps a minimum of splats on every cell of LiDAR-supported surface when victims are retired
// (launch_filter_victims_by_cell_coverage in mrnf_retire_kernels.cu). A hash table holds the cells of the
// candidates; an entry is a candidate's index + 1, whose position names the cell, so 32-bit atomics are enough.
// Where a cell cannot spare all of its candidates, the first ones in candidate order go.
#include "../../core/include/core/gpu_address.slangh"
struct Parameters {
    Ptr<float, Access.Read> means;           // [rows, 3]
    Ptr<float, Access.Read> logScales;       // [rows, 3]
    Ptr<float, Access.Read> rawOpacity;      // [rows]
    Ptr<uint8_t, Access.Read> support;       // [rows]
    Ptr<uint8_t, Access.Read> freeRows;      // optional [rows]
    Ptr<uint8_t, Access.Read> pruned;        // optional [rows]
    Ptr<int64_t, Access.Read> candidates;    // [count]
    Ptr<uint, Access.ReadWrite> table;       // [tableMask + 1]
    Ptr<uint, Access.ReadWrite> splats;      // [tableMask + 1]: splats in the cell
    Ptr<uint, Access.ReadWrite> areas;       // [tableMask + 1, 2]: their area in square millimetres, low word first
    Ptr<float, Access.ReadWrite> slots;      // [count]: a candidate's table entry, tableMask + 1 when already decided
    Ptr<int64_t, Access.Read> order;         // [count]: candidates by ascending slot, `slots` sorted alike
    Ptr<uint8_t, Access.ReadWrite> accepted; // [count]
    uint rows, count, tableMask, minimumSplats;
    float inverseCell;
    uint minimumAreaLow, minimumAreaHigh, padding;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

static const float kMinimumOpacity = 0.15f;
static const uint kProbes = 128u;

float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
bool flag(Ptr<uint8_t, Access.Read> flags, uint64_t row) { return uint64_t(flags) != 0 && uint(elementAt(flags, row)[0]) != 0u; }

uint64_t cellCoordinate(float v) {
    const float limit = 1048575.0f;
    return uint64_t(uint(int(clamp(floor(v * p.inverseCell), -limit, limit)) + (1 << 20)) & 0x1fffffu);
}
uint64_t cellKey(float3 mean) {
    return (cellCoordinate(mean.x) << 42) | (cellCoordinate(mean.y) << 21) | cellCoordinate(mean.z);
}
uint firstSlot(uint64_t key) {
    uint64_t x = key | (uint64_t(1) << 63);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return uint(x) & p.tableMask;
}

// A solid splat on supported surface: the only kind the cells count and protect.
bool covers(uint64_t row, out float3 mean) {
    mean = float3(0.0f);
    if (!flag(p.support, row) || !(sigmoid(elementAt(p.rawOpacity, row)[0]) >= kMinimumOpacity))
        return false;
    mean = loadFloat3(p.means, row);
    return all(isfinite(mean));
}

uint areaOf(uint64_t row) {
    const float3 s = clamp(loadFloat3(p.logScales, row), -12.0f, 3.0f);
    // The product of the two largest scales.
    const float area = 3.14159265358979323846f * exp(s.x + s.y + s.z - min(s.x, min(s.y, s.z))) *
                       min(1.0f, sigmoid(elementAt(p.rawOpacity, row)[0]) * 2.0f);
    return uint(clamp(area * 1.0e6f, 1.0f, 1.0e8f));
}

bool holds(uint entry, uint64_t key) {
    return cellKey(loadFloat3(p.means, uint64_t(elementAt(p.candidates, uint64_t(entry - 1u))[0]))) == key;
}

// The table entry of a cell, tableMask + 1 when it has none.
uint find(uint64_t key) {
    uint slot = firstSlot(key);
    for (uint probe = 0u; probe < kProbes; ++probe) {
        const uint entry = elementAt(p.table, slot)[0];
        if (entry == 0u)
            break;
        if (holds(entry, key))
            return slot;
        slot = (slot + 1u) & p.tableMask;
    }
    return p.tableMask + 1u;
}

[shader("compute")][numthreads(256, 1, 1)]
void insert_cells(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.count)
        return;
    const int64_t row = elementAt(p.candidates, id.x)[0];
    float3 mean;
    if (row < 0 || uint64_t(row) >= p.rows || !covers(uint64_t(row), mean))
        return;
    const uint64_t key = cellKey(mean);
    uint slot = firstSlot(key);
    for (uint probe = 0u; probe < kProbes; ++probe) {
        uint entry;
        InterlockedCompareExchange(elementAt(p.table, slot)[0], 0u, id.x + 1u, entry);
        if (entry == 0u || holds(entry, key))
            return;
        slot = (slot + 1u) & p.tableMask;
    }
}

[shader("compute")][numthreads(256, 1, 1)]
void accumulate_cells(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.rows || flag(p.freeRows, id.x) || flag(p.pruned, id.x))
        return;
    float3 mean;
    if (!covers(id.x, mean))
        return;
    const uint slot = find(cellKey(mean));
    if (slot > p.tableMask)
        return;
    const uint area = areaOf(id.x);
    InterlockedAdd(elementAt(p.splats, slot)[0], 1u);
    const Ptr<uint, Access.ReadWrite> sum = rowAt(p.areas, slot, 2u);
    uint before;
    InterlockedAdd(sum[0], area, before);
    if (before + area < before)
        InterlockedAdd(sum[1], 1u);
}

// Decides the candidates no cell protects and those that found no room in the table, which stay.
[shader("compute")][numthreads(256, 1, 1)]
void locate_candidates(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.count)
        return;
    const int64_t row = elementAt(p.candidates, id.x)[0];
    uint slot = p.tableMask + 1u;
    uint accepted = 0u;
    if (row >= 0 && uint64_t(row) < p.rows) {
        float3 mean;
        if (covers(uint64_t(row), mean))
            slot = find(cellKey(mean));
        else
            accepted = 1u;
    }
    elementAt(p.slots, id.x)[0] = float(slot);
    elementAt(p.accepted, id.x)[0] = uint8_t(accepted);
}

// The first thread of every cell walks its candidates.
[shader("compute")][numthreads(64, 1, 1)]
void spend_cells(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.count)
        return;
    const float cell = elementAt(p.slots, id.x)[0];
    if (cell > float(p.tableMask) || (id.x > 0u && elementAt(p.slots, id.x - 1u)[0] == cell))
        return;
    const uint slot = uint(cell);
    uint splats = elementAt(p.splats, slot)[0];
    const Ptr<uint, Access.ReadWrite> sum = rowAt(p.areas, slot, 2u);
    uint64_t area = (uint64_t(sum[1]) << 32) | uint64_t(sum[0]);
    const uint64_t minimum = (uint64_t(p.minimumAreaHigh) << 32) | uint64_t(p.minimumAreaLow);
    for (uint i = id.x; i < p.count && elementAt(p.slots, i)[0] == cell; ++i) {
        const uint64_t candidate = uint64_t(elementAt(p.order, i)[0]);
        const uint64_t own = areaOf(uint64_t(elementAt(p.candidates, candidate)[0]));
        const bool spare = splats > p.minimumSplats && area >= own + minimum;
        if (spare) {
            --splats;
            area -= own;
        }
        elementAt(p.accepted, candidate)[0] = uint8_t(spare ? 1u : 0u);
    }
}
