#include "../../../core/include/core/rounded_math.slangh"
#include "../../../core/include/core/gpu_address.slangh"

#include "sh_codec.slangh"
#include "q16_code.slangh"

[SpecializationConstant] const uint operation = 0;

groupshared float lows[256];
groupshared float highs[256];
groupshared uint marks[256];

// Turns marks into its running sums, each including its own lane.
void prefixMarks(uint lane) {
    GroupMemoryBarrierWithGroupSync();
    for (uint offset = 1; offset < 256; offset <<= 1) {
        const uint before = lane >= offset ? marks[lane - offset] : 0;
        GroupMemoryBarrierWithGroupSync();
        marks[lane] += before;
        GroupMemoryBarrierWithGroupSync();
    }
}

struct ReencodeParams {
    uint64_t codes, bounds, canonical, destinations;
    uint64_t uniqueBlocks, offsets, runCount, canonicalOrder;
    uint sortedCount, primitives, decodeRows, rest;
    uint reserved0, reserved1, reserved2, reserved3;
};
// SH rows are addressed from their 64-bit start (shRowAddress) with a small index (shRowIndex).

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex, uniform Parameters p) {
    uint3 groups = spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
    if (operation == 12) {
        ReencodeParams rp = *((Ptr<ReencodeParams, Access.Read>)p.source);
        uint runCount = uint(((Ptr<int, Access.Read>)rp.runCount)[0]);
        for (uint run = gid.x; run < runCount; run += groups.x) {
            uint block = uint(((Ptr<int, Access.Read>)rp.uniqueBlocks)[run]);
            uint start = uint(((Ptr<int, Access.Read>)rp.offsets)[run]);
            uint end = run + 1 < runCount
                           ? uint(((Ptr<int, Access.Read>)rp.offsets)[run + 1])
                           : rp.sortedCount;
            float2 oldBounds = ((Ptr<float2, Access.Read>)rp.bounds)[block];
            uint row = block * 256 + lane;
            uint canonicalRow = 0xffffffffu;
            // The last matching destination wins, including duplicate rows.
            for (uint sorted = start; sorted < end; ++sorted) {
                if (((Ptr<int64_t, Access.Read>)rp.destinations)[sorted] == int64_t(row))
                    canonicalRow = rp.canonicalOrder != 0
                                       ? uint(((Ptr<int64_t, Access.Read>)rp.canonicalOrder)[sorted])
                                       : sorted;
            }
            float values[45];
            float lo = 1e30f, hi = -1e30f;
            const uint64_t codeRow = shRowAddress(rp.codes, 3, rp.rest, row);
            const uint64_t canonicalAddress = shRowAddress(rp.canonical, 0, rp.rest, canonicalRow);
            if (row < rp.primitives) {
                for (uint cell = 0; cell < rp.rest * 3; ++cell) {
                    float value = 0.0f;
                    if (canonicalRow != 0xffffffffu)
                        value = ((Ptr<float, Access.Read>)canonicalAddress)[cell];
                    else if (row < rp.decodeRows) {
                        uint code = ((Ptr<uint16_t, Access.Read>)codeRow)[shRowIndex(3, cell)];
                        value = fma(oldBounds.y - oldBounds.x, float(code) * (1.0f / 65535.0f), oldBounds.x);
                    }
                    values[cell] = value;
                    lo = minNumber(lo, value);
                    hi = maxNumber(hi, value);
                }
            }
            lows[lane] = lo;
            highs[lane] = hi;
            GroupMemoryBarrierWithGroupSync();
            for (uint stride = 128; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    lows[lane] = minNumber(lows[lane], lows[lane + stride]);
                    highs[lane] = maxNumber(highs[lane], highs[lane + stride]);
                }
                GroupMemoryBarrierWithGroupSync();
            }
            lo = lows[0]; hi = highs[0];
            if (lo > hi) { lo = 0.0f; hi = 0.0f; }
            if (lane == 0)
                ((Ptr<float2, Access.ReadWrite>)rp.bounds)[block] = float2(lo, hi);
            if (row < rp.primitives)
                for (uint cell = 0; cell < rp.rest * 3; ++cell)
                    ((Ptr<uint16_t, Access.ReadWrite>)codeRow)[shRowIndex(3, cell)] =
                        uint16_t(q16Code(values[cell], lo, hi));
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }
    if (operation == 0) { // fp32 float4 swizzle -> Q16 values
        uint row = gid.x * 256 + lane;
        float values[45];
        float lo = 1e30f, hi = -1e30f;
        if (row < p.count) {
            [unroll] for (uint c = 0; c < destinationRest * 3; ++c) {
                float v = readCell(p, row, c);
                values[c] = v;
                lo = minNumber(lo, v);
                hi = maxNumber(hi, v);
            }
        }
        lows[lane] = lo; highs[lane] = hi;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (lane < stride) { lows[lane] = minNumber(lows[lane], lows[lane + stride]); highs[lane] = maxNumber(highs[lane], highs[lane + stride]); }
            GroupMemoryBarrierWithGroupSync();
        }
        lo = lows[0]; hi = highs[0];
        if (lo > hi) { lo = 0; hi = 0; }
        if (lane == 0) { ((Ptr<float, Access.ReadWrite>)p.destinationBounds)[gid.x * 2] = lo; ((Ptr<float, Access.ReadWrite>)p.destinationBounds)[gid.x * 2 + 1] = hi; }
        if (row < ((p.count + 31) / 32) * 32) {
            const uint64_t address = shRowAddress(p.destination, 3, destinationRest, row);
            [unroll] for (uint c = 0; c < destinationRest * 3; ++c) {
                uint code = row < p.count ? q16Code(values[c], lo, hi) : 0;
                ((Ptr<uint16_t, Access.ReadWrite>)address)[shRowIndex(3, c)] = uint16_t(code);
            }
        }
        return;
    }
    if (operation == 1) { // Q16 -> fp32 float4 swizzle
        uint width = ((sourceRest * 3 + 3) / 4) * 4;
        uint64_t total = uint64_t((p.count + 31) / 32) * 32 * width;
        for (uint64_t i = uint64_t(gid.x) * 256 + lane; i < total; i += uint64_t(groups.x) * 256) {
            uint row = uint((i / (width * 32)) * 32 + (i / 4) % 32);
            uint c = uint(((i / 128) % (width / 4)) * 4 + i % 4);
            float v = c < sourceRest * 3 ? readCell(p, row, c) : 0.0f;
            elementAt<float>(p.destination, i)[0] = v;
        }
        return;
    }
    if (operation == 2) { // block id = float32(row / 256), -1 for a negative row, as CUDA's and Metal's kernels have it
        // The division is in integers. A row converted to float first rounds once it passes 2^24, and the rows
        // within half the float spacing below a 256-row boundary land in the next block: the last row of a block
        // from 16.8M rows, the last two from 33.6M, the last four from 67.1M. The re-encode then never sees their new
        // values.
        for (uint i = gid.x * 256 + lane; i < p.count; i += groups.x * 256) {
            const int64_t row = ((Ptr<int64_t, Access.Read>)p.source)[i];
            ((Ptr<float, Access.ReadWrite>)p.destination)[i] = row < 0 ? -1.0f : float(row / 256);
        }
        return;
    }
    // Runs of equal sorted block ids, in chunks of 256 ids: the runs starting in each chunk (stage 0), those before
    // each chunk (stage 1, one group), then every run's block and first position (stage 2).
    if (operation == 3) {
        Ptr<float, Access.Read> input = (Ptr<float, Access.Read>)p.source;
        Ptr<uint, Access.ReadWrite> chunkRuns = (Ptr<uint, Access.ReadWrite>)p.indices;
        const uint stage = p.padding, chunks = (p.count + 255) / 256;
        if (stage == 1) {
            const uint span = (chunks + 255) / 256, first = lane * span, last = min(first + span, chunks);
            uint own = 0;
            for (uint chunk = first; chunk < last; ++chunk)
                own += chunkRuns[chunk];
            marks[lane] = own;
            prefixMarks(lane);
            uint before = marks[lane] - own;
            if (lane == 255)
                ((Ptr<int, Access.ReadWrite>)p.sourceBounds)[0] = int(marks[lane]);
            for (uint chunk = first; chunk < last; ++chunk) {
                // Materialize via this lane's dead groupshared slot before overwriting chunkRuns[chunk]
                // so SPIRV-Cross on MoltenVK cannot forward the PhysicalStorageBuffer load past the store.
                marks[lane] = before + chunkRuns[chunk];
                chunkRuns[chunk] = before;
                before = marks[lane];
            }
            return;
        }
        for (uint chunk = gid.x; chunk < chunks; chunk += groups.x) {
            const uint i = chunk * 256 + lane;
            const bool starts = i < p.count && (i == 0 || input[i] != input[i - 1]);
            marks[lane] = starts ? 1 : 0;
            prefixMarks(lane);
            if (stage == 0) {
                if (lane == 255)
                    chunkRuns[chunk] = marks[lane];
            } else if (starts) {
                const uint run = chunkRuns[chunk] + marks[lane] - 1;
                ((Ptr<int, Access.ReadWrite>)p.destination)[run] = int(input[i]);
                ((Ptr<int, Access.ReadWrite>)p.destinationBounds)[run] = int(i);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }
    if (operation == 4) { // decode canonical scalar range
        uint64_t first = p.sourceOffset;
        uint64_t count = p.destinationOffset;
        uint destinationRestCount = p.destinationRows;
        uint layoutRestCount = p.sourceRows;
        for (uint i = gid.x * 256 + lane; i < count; i += groups.x * 256) {
            uint64_t canonical = first + i;
            uint row = uint(canonical / (uint64_t(destinationRestCount) * 3));
            uint cell = uint(canonical % (uint64_t(destinationRestCount) * 3));
            float value = 0.0f;
            if (row < p.count && cell < layoutRestCount * 3) {
                if (sourceFormat == 3) {
                    Parameters source = p;
                    source.sourceRows = p.count;
                    value = readCell(source, row, cell);
                }
                else {
                    const uint64_t address = shRowAddress(p.source, sourceFormat, layoutRestCount, row);
                    const uint index = shRowIndex(sourceFormat, cell);
                    value = sourceFormat == 2 ? f16tof32(((Ptr<uint16_t, Access.Read>)address)[index])
                                              : ((Ptr<float, Access.Read>)address)[index];
                }
            }
            elementAt<float>(p.destination, i)[0] = value;
        }
        return;
    }
    if (operation == 5) { // zero selected fp32 swizzled rows
        uint rest = sourceRest;
        for (uint i = gid.x * 256 + lane; i < p.count; i += groups.x * 256) {
            uint row = uint(((Ptr<int, Access.Read>)p.indices)[i]);
            const uint64_t address = shRowAddress(p.destination, 1, rest, row);
            [unroll] for (uint c = 0; c < ((rest * 3 + 3) / 4) * 4; ++c)
                ((Ptr<float, Access.ReadWrite>)address)[shRowIndex(1, c)] = 0.0f;
        }
        return;
    }
    if (operation == 6) { // gather swizzled float or byte rows
        uint srcRest = sourceRest, dstRest = destinationRest;
        uint srcWidth = sourceFormat == 0 ? srcRest * 3 : ((srcRest * 3 + 3) / 4) * 4;
        uint dstWidth = destinationFormat == 0 ? dstRest * 3 : ((dstRest * 3 + 3) / 4) * 4;
        uint64_t logical = uint64_t(p.count) * dstWidth;
        for (uint64_t i = uint64_t(gid.x) * 256 + lane; i < logical; i += uint64_t(groups.x) * 256) {
            uint outRow = uint(i / dstWidth), c = uint(i % dstWidth);
            uint srcRow = uint(indexAt(p, outRow));
            uint dstRow = p.destinationOffset + outRow;
            const uint64_t srcAddress = shRowAddress(p.source, sourceFormat, srcRest, srcRow);
            const uint64_t dstAddress = shRowAddress(p.destination, destinationFormat, dstRest, dstRow);
            const uint srcIndex = shRowIndex(sourceFormat, c), dstIndex = shRowIndex(destinationFormat, c);
            if (sourceFormat == 4) {
                ((Ptr<uint8_t, Access.ReadWrite>)dstAddress)[dstIndex] = c < srcWidth
                    ? ((Ptr<uint8_t, Access.Read>)srcAddress)[srcIndex] : uint8_t(0);
            } else {
                ((Ptr<float, Access.ReadWrite>)dstAddress)[dstIndex] = c < srcWidth
                    ? ((Ptr<float, Access.Read>)srcAddress)[srcIndex] : 0.0f;
            }
        }
        return;
    }
    if (operation == 7 || operation == 8 || operation == 9) { // canonical gather / append / scatter
        uint srcRest = sourceRest, dstRest = destinationRest;
        uint width = operation == 7 ? dstRest*3 : ((dstRest*3+3)/4)*4;
        uint64_t total = uint64_t(p.count) * width;
        for (uint64_t i = uint64_t(gid.x) * 256 + lane; i < total; i += uint64_t(groups.x) * 256) {
            uint row = uint(i / width);
            uint cell = uint(i % width);
            uint srcRow = operation == 7 ? uint(((Ptr<int64_t, Access.Read>)p.indices)[row]) : row;
            uint dstRow = operation == 7 ? row : operation == 8 ? p.destinationOffset + row : uint(((Ptr<int, Access.Read>)p.indices)[row]);
            if (operation == 7) {
                const uint64_t source = shRowAddress(p.source, 1, srcRest, srcRow);
                elementAt<float>(p.destination, i)[0] = cell < srcRest * 3
                    ? ((Ptr<float, Access.Read>)source)[shRowIndex(1, cell)] : 0.0f;
            } else {
                const uint64_t source = shRowAddress(p.source, 0, srcRest, row);
                const uint64_t destination = shRowAddress(p.destination, 1, dstRest, dstRow);
                ((Ptr<float, Access.ReadWrite>)destination)[shRowIndex(1, cell)] = cell < srcRest * 3
                    ? ((Ptr<float, Access.Read>)source)[cell] : 0.0f;
            }
        }
        return;
    }
    if (operation == 10) { // exact byte fill
        Ptr<uint8_t, Access.ReadWrite> dst = (Ptr<uint8_t, Access.ReadWrite>)p.destination;
        uint value = p.sourceOffset & 255u;
        for (uint i = gid.x * 256 + lane; i < p.count; i += groups.x * 256) dst[i] = uint8_t(value);
        return;
    }
    if (operation == 11) { // copy a logical part into the arena view
        Ptr<uint8_t, Access.Read> src = (Ptr<uint8_t, Access.Read>)p.source;
        Ptr<uint8_t, Access.ReadWrite> dst = (Ptr<uint8_t, Access.ReadWrite>)p.destination;
        for (uint i = gid.x * 256 + lane; i < p.count; i += groups.x * 256)
            dst[p.destinationOffset + i] = src[i];
        return;
    }
}
