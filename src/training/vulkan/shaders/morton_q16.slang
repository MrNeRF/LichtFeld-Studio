/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// Reorders the Q16 SH values in groups of cells: the bounds of the new blocks (0), a group encoded in the new order
// into scratch (1), and the group put back (2). gathered_u16_block_bounds_kernel and
// encode_u16_gathered_cell_range_kernel in sh_value_quant_kernels.cu.
#include "../../../core/include/core/gpu_address.slangh"
#include "../../../core/include/core/rounded_math.slangh"
#include "q16_code.slangh"

[SpecializationConstant] const uint phase = 0;

struct Parameters {
    uint64_t codes, bounds, permutation, newBounds, scratch;
    uint rows, cells, first, last;
};
static const uint kRows = 32;  // of a tile, which holds a cell of all its rows side by side
static const uint kBlock = 256; // rows that share their bounds

groupshared float lows[kBlock], highs[kBlock];

struct SourceRow {
    uint64_t address;
    float2 bounds;
    bool valid;

    static SourceRow of(Parameters p, uint row) {
        SourceRow source;
        const int64_t from = ((Ptr<int64_t, Access.Read>)p.permutation)[row];
        source.valid = from >= 0 && from < int64_t(p.rows);
        const uint old = source.valid ? uint(from) : 0;
        source.address = p.codes + (uint64_t(old / kRows) * (p.cells * kRows) + old % kRows) * 2;
        source.bounds = ((Ptr<float2, Access.Read>)p.bounds)[old / kBlock];
        return source;
    }
    float value(uint cell) {
        return valid ? q16Value(uint(((Ptr<uint16_t, Access.Read>)address)[cell * kRows]), bounds.x, bounds.y) : 0;
    }
};

[numthreads(256, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex, uniform Parameters p) {
    const uint3 groups = spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups : uint3); };
    if (phase == 0) {
        for (uint block = gid.x; block < (p.rows + kBlock - 1) / kBlock; block += groups.x) {
            const uint row = block * kBlock + lane;
            float lo = 1e30f, hi = -1e30f;
            if (row < p.rows) {
                const SourceRow source = SourceRow::of(p, row);
                for (uint cell = 0; cell < p.cells; ++cell) {
                    const float value = source.value(cell);
                    lo = minNumber(lo, value);
                    hi = maxNumber(hi, value);
                }
            }
            lows[lane] = lo;
            highs[lane] = hi;
            GroupMemoryBarrierWithGroupSync();
            for (uint stride = kBlock / 2; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    lows[lane] = minNumber(lows[lane], lows[lane + stride]);
                    highs[lane] = maxNumber(highs[lane], highs[lane + stride]);
                }
                GroupMemoryBarrierWithGroupSync();
            }
            if (lane == 0)
                ((Ptr<float2, Access.ReadWrite>)p.newBounds)[block] = lows[0] > highs[0] ? float2(0) : float2(lows[0], highs[0]);
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }
    const uint tiles = (p.rows + kRows - 1) / kRows, width = p.last - p.first;
    if (phase == 1) {
        for (uint row = gid.x * 256 + lane; row < tiles * kRows; row += groups.x * 256) {
            const uint64_t to = p.scratch + (uint64_t(row / kRows) * (width * kRows) + row % kRows) * 2;
            const bool used = row < p.rows; // the last tile is filled up with zeros
            const SourceRow source = SourceRow::of(p, min(row, p.rows - 1));
            const float2 bounds = ((Ptr<float2, Access.Read>)p.newBounds)[min(row, p.rows - 1) / kBlock];
            for (uint cell = 0; cell < width; ++cell)
                ((Ptr<uint16_t, Access.ReadWrite>)to)[cell * kRows] =
                    uint16_t(used ? q16Code(source.value(p.first + cell), bounds.x, bounds.y) : 0);
        }
        return;
    }
    // Two codes to a word.
    const uint words = width * kRows / 2;
    for (uint64_t i = uint64_t(gid.x) * 256 + lane; i < uint64_t(tiles) * words; i += uint64_t(groups.x) * 256) {
        const uint64_t to = (i / words) * (p.cells * kRows / 2) + p.first * (kRows / 2) + i % words;
        elementAt<uint>(p.codes, to)[0] = elementAt<uint>(p.scratch, i)[0];
    }
}
