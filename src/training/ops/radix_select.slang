// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// The value at given ascending ranks of up to three columns, found byte by byte with histograms instead of a sort
// (percentile_bounds_hist_kernel and radix_histogram_kernel in mrnf_kernels.cu). Per query and pass: 256 bins, then
// the bin that holds the rank.
#include "../../core/include/core/gpu_address.slangh"
struct Parameters {
    Ptr<float, Access.Read> values;          // [rows, columns]
    Ptr<uint8_t, Access.Read> include;       // optional [rows]
    Ptr<uint, Access.ReadWrite> state;       // per query: the bits found so far, the rank left among equal ones
    Ptr<uint, Access.ReadWrite> histogram;   // [queries, 256], zero between passes
    uint rows, columns, queriesPerColumn, shift, groups;
    uint excludedFirst;                      // rows outside `include` rank below all others instead of not at all
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;
static const uint kBins = 256u, kMaximumQueries = 6u;
groupshared uint bins[kMaximumQueries * kBins];

// Bits that order like the float.
uint orderable(float value) {
    const uint bits = asuint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

[shader("compute")][numthreads(256, 1, 1)]
void count_bins(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    const uint queries = p.columns * p.queriesPerColumn;
    for (uint q = 0u; q < queries; ++q)
        bins[q * kBins + lane] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint prefixes[kMaximumQueries];
    for (uint q = 0u; q < queries; ++q)
        prefixes[q] = p.state[2u * q];
    const uint decided = p.shift == 24u ? 0u : 0xffffffffu << (p.shift + 8u);
    const uint64_t stride = uint64_t(p.groups) * 256u;
    for (uint64_t row = uint64_t(group.x) * 256u + lane; row < p.rows; row += stride) {
        const bool included = uint64_t(p.include) == 0 || uint(elementAt(p.include, row)[0]) != 0u;
        if (!included && p.excludedFirst == 0u)
            continue;
        const Ptr<float, Access.Read> values = rowAt(p.values, row, p.columns);
        for (uint column = 0u; column < p.columns; ++column) {
            const uint key = included ? orderable(values[column]) : 0u;
            for (uint i = 0u; i < p.queriesPerColumn; ++i) {
                const uint q = column * p.queriesPerColumn + i;
                if (((key ^ prefixes[q]) & decided) == 0u)
                    InterlockedAdd(bins[q * kBins + ((key >> p.shift) & 255u)], 1u);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint q = 0u; q < queries; ++q) {
        const uint found = bins[q * kBins + lane];
        if (found != 0u)
            InterlockedAdd(p.histogram[q * kBins + lane], found);
    }
}

[shader("compute")][numthreads(6, 1, 1)]
void pick_bin(uint lane : SV_GroupIndex) {
    if (lane >= p.columns * p.queriesPerColumn)
        return;
    const Ptr<uint, Access.ReadWrite> histogram = rowAt(p.histogram, lane, kBins), state = rowAt(p.state, lane, 2u);
    const uint rank = state[1];
    uint below = 0u;
    uint chosen = 0u;
    uint nextRank = 0u;
    bool found = false;
    // Keep the scan loop read-only so SPIRV-Cross on MoltenVK cannot forward
    // PhysicalStorageBuffer loads past the histogram clear.
    for (uint bin = 0u; bin < kBins; ++bin) {
        const uint count = histogram[bin];
        if (!found && below + count > rank) {
            chosen = bin;
            nextRank = rank - below;
            found = true;
        }
        below += count;
    }
    if (found) {
        state[0] |= chosen << p.shift;
        state[1] = nextRank;
    }
    for (uint bin = 0u; bin < kBins; ++bin)
        histogram[bin] = 0u;
}
