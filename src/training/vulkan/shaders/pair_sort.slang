#ifndef PAIR_SORT_SUBGROUP_MATCH
#define PAIR_SORT_SUBGROUP_MATCH 1
#endif

#ifndef PAIR_SORT_BALLOT_MATCH
#define PAIR_SORT_BALLOT_MATCH 0
#endif

#if PAIR_SORT_BALLOT_MATCH
// Partition equal 8-bit digits using core subgroup ballots, including a
// separate validity mask so the sentinel 256 never matches digit zero.
uint4 ballotMatch(uint digit) {
    uint4 matches = WaveActiveBallot(digit < 256u);
    [unroll] for (uint bit = 0; bit < 8; ++bit) {
        bool set = (digit & (1u << bit)) != 0;
        uint4 ones = WaveActiveBallot(set);
        matches &= set ? ones : ~ones;
    }
    return matches;
}
#define PAIR_SORT_MATCH(value) ballotMatch(value)
#else
#define PAIR_SORT_MATCH(value) WaveMatch(value)
#endif

#include "../../../core/include/core/gpu_address.slangh"

static const uint kWorkers = PAIR_SORT_SUBGROUP_MATCH != 0 ? 128 : 32;
static const uint kItemsPerWorker = PAIR_SORT_SUBGROUP_MATCH != 0 ? 16 : 64;
static const uint kPartitionWidth = kWorkers * kItemsPerWorker;
static const uint kDigitCount = 256;
static const uint kMaxSubgroups = PAIR_SORT_SUBGROUP_MATCH != 0 ? 4 : 16;

[SpecializationConstant] const uint kStage = 0;
[SpecializationConstant] const uint kKeyWidth = 32; // bits of a stored key: 16, 32 or 64

struct SortParameters {
    uint64_t sourceKeys;
    uint64_t destinationKeys;
    uint64_t sourceValues;
    uint64_t destinationValues;
    uint64_t partitionCounts;
    uint64_t digitOffsets;
    uint elementCount;
    uint partitionCount;
    uint bitOffset;
    uint reserved;
    uint significantBits;
    uint passCount;
    uint passIndex;
    uint64_t control;
};

groupshared uint localCounts[kDigitCount];
groupshared uint roundPrefix[kDigitCount];
groupshared uint subgroupCounts[kMaxSubgroups * kDigitCount];
groupshared uint subgroupTotals[kMaxSubgroups];
groupshared uint chunkCarry;
#if PAIR_SORT_SUBGROUP_MATCH
// Only the scatter needs room for a partition, and only 64-bit keys have a high word.
static const uint kSortedWidth = kStage == 3u ? kPartitionWidth : 1u;
groupshared uint sortedKeys[kSortedWidth];
groupshared uint sortedHighKeys[kKeyWidth == 64u ? kSortedWidth : 1u];
groupshared uint sortedValues[kSortedWidth];
groupshared uint2 digitTotals[4];
void subgroupBarrier() {
    const uint scope = 3, semantics = 264;
    spirv_asm { OpControlBarrier $scope $scope $semantics; };
}
#endif
#if PAIR_SORT_SUBGROUP_MATCH == 0
groupshared uint laneDigits[kWorkers];
#endif

uint loadDigitAt(uint2 key, SortParameters parameters, uint bitOffset) {
    const uint shift = bitOffset & 31u;
    const uint lowerWord = bitOffset < 32u ? key.x : key.y;
    uint word = lowerWord >> shift;
    if (bitOffset < 32u && shift != 0u)
        word |= key.y << (32u - shift);
    const uint remaining = parameters.significantBits - bitOffset;
    const uint mask = remaining < 8u ? (1u << remaining) - 1u : 255u;
    return word & mask;
}

uint loadDigit(uint2 key, SortParameters parameters) {
    return loadDigitAt(key, parameters, parameters.bitOffset);
}

uint2 loadKey(SortParameters parameters, uint index) {
    if (kKeyWidth == 16u)
        return uint2(elementAt<uint16_t>(parameters.sourceKeys, index)[0], 0u);
    if (kKeyWidth == 32u) {
        Ptr<uint, Access.Read> keys = (Ptr<uint, Access.Read>)parameters.sourceKeys;
        return uint2(keys[index], 0u);
    }
    Ptr<uint2, Access.Read> keys = (Ptr<uint2, Access.Read>)parameters.sourceKeys;
    return keys[index];
}

void storeKey(SortParameters parameters, uint index, uint2 key) {
    if (kKeyWidth == 16u) {
        elementAt<uint16_t>(parameters.destinationKeys, index)[0] = uint16_t(key.x);
        return;
    }
    if (kKeyWidth == 32u) {
        Ptr<uint, Access.ReadWrite> keys = (Ptr<uint, Access.ReadWrite>)parameters.destinationKeys;
        keys[index] = key.x;
        return;
    }
    Ptr<uint2, Access.ReadWrite> keys = (Ptr<uint2, Access.ReadWrite>)parameters.destinationKeys;
    keys[index] = key;
}

[numthreads(kWorkers, 1, 1)] void main(uint3 dispatchThreadId : SV_DispatchThreadID,
                                       uint3 groupId : SV_GroupID,
                                       uint3 groupThreadId : SV_GroupThreadID,
                                       uniform SortParameters parameters) {
    // Some drivers speculate physical loads across the optional-control test.
    // The direct path still needs a valid read address; its source payload is
    // nonempty and read-only throughout this dispatch.
    const uint64_t controlAddress = parameters.control != 0
        ? parameters.control : parameters.sourceValues;
    const uint controlCount = ((Ptr<uint, Access.Read>)controlAddress)[0];
    parameters.elementCount = parameters.control != 0 ? controlCount : parameters.elementCount;
    parameters.partitionCount = parameters.control != 0
        ? (parameters.elementCount + kPartitionWidth - 1) / kPartitionWidth : parameters.partitionCount;
    Ptr<uint, Access.Read> valuesIn = (Ptr<uint, Access.Read>)parameters.sourceValues;
    Ptr<uint, Access.ReadWrite> valuesOut = (Ptr<uint, Access.ReadWrite>)parameters.destinationValues;
    Ptr<uint, Access.ReadWrite> counts = (Ptr<uint, Access.ReadWrite>)parameters.partitionCounts;
    Ptr<uint, Access.ReadWrite> offsets = (Ptr<uint, Access.ReadWrite>)parameters.digitOffsets;
    const uint lane = groupThreadId.x;

    if (kStage == 0u) {
        const uint first = groupId.x * kPartitionWidth;

            for (uint digit = lane; digit < kDigitCount; digit += kWorkers)
                localCounts[digit] = 0u;
            GroupMemoryBarrierWithGroupSync();
            [unroll] for (uint item = 0u; item < kItemsPerWorker; ++item) {
                const uint index = first + item * kWorkers + lane;
                if (index < parameters.elementCount)
                    InterlockedAdd(localCounts[loadDigit(loadKey(parameters, index), parameters)], 1u);
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint digit = lane; digit < kDigitCount; digit += kWorkers)
                counts[(parameters.passIndex * kDigitCount + digit) * parameters.partitionCount +
                       groupId.x] = localCounts[digit];
        return;
    }

    if (kStage == 1u) {
        const uint digit = groupId.x;
        const uint row = (parameters.passIndex * kDigitCount + digit) * parameters.partitionCount;
        const uint subgroup = lane / WaveGetLaneCount();
        const uint subgroupLane = WaveGetLaneIndex();
        uint carry = 0u;
        for (uint first = 0u; first < parameters.partitionCount; first += kWorkers) {
            const uint partition = first + lane;
            const uint amount = partition < parameters.partitionCount ? counts[row + partition] : 0u;
            const uint subgroupSum = WaveActiveSum(amount);
            if (subgroupLane == 0u)
                subgroupTotals[subgroup] = subgroupSum;
            GroupMemoryBarrierWithGroupSync();
            uint subgroupPrefix = 0u;
            for (uint previous = 0u; previous < subgroup; ++previous)
                subgroupPrefix += subgroupTotals[previous];
            if (partition < parameters.partitionCount)
                counts[row + partition] = carry + subgroupPrefix + WavePrefixSum(amount);
            GroupMemoryBarrierWithGroupSync();
            if (lane == 0u) {
                uint chunkTotal = 0u;
                for (uint previous = 0u; previous < kMaxSubgroups; ++previous) {
                    // A 32-worker group still has one active subgroup on wave64.
                    if (previous < (kWorkers + WaveGetLaneCount() - 1u) / WaveGetLaneCount())
                        chunkTotal += subgroupTotals[previous];
                }
                chunkCarry = carry + chunkTotal;
            }
            GroupMemoryBarrierWithGroupSync();
            carry = chunkCarry;
        }
        if (lane == 0u)
            offsets[parameters.passIndex * kDigitCount + digit] = carry;
        return;
    }

    if (kStage == 2u) {
        const uint subgroupWidth = WaveGetLaneCount();
        const uint subgroup = lane / subgroupWidth;
        const uint subgroupLane = WaveGetLaneIndex();
        const uint subgroupCount = (kWorkers + subgroupWidth - 1u) / subgroupWidth;
        uint carry = 0u;
        for (uint first = 0u; first < kDigitCount; first += kWorkers) {
            const uint index = parameters.passIndex * kDigitCount + first + lane;
            const uint amount = offsets[index];
            const uint prefix = WavePrefixSum(amount);
            const uint total = WaveActiveSum(amount);
            if (subgroupLane == 0u)
                subgroupTotals[subgroup] = total;
            GroupMemoryBarrierWithGroupSync();
            uint earlier = 0u;
            for (uint previous = 0u; previous < subgroup; ++previous)
                earlier += subgroupTotals[previous];
            offsets[index] = carry + earlier + prefix;
            for (uint previous = 0u; previous < subgroupCount; ++previous)
                carry += subgroupTotals[previous];
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }

    if (kStage == 3u) {
#if PAIR_SORT_SUBGROUP_MATCH
        // Each subgroup owns a contiguous input segment, preserving producer order.
        // Rank locally before exchanging subgroup prefixes and coalescing the scatter.
        const uint partition = groupId.x;
        const uint subgroup = lane / 32, subgroupLane = lane % 32;
        for (uint slot = lane; slot < 4 * kDigitCount; slot += kWorkers)
            subgroupCounts[slot] = 0;
        GroupMemoryBarrierWithGroupSync();
        // Rank and digit of the lane's keys. The leader of equal digits counts them and hands its count to the others.
        uint2 keys[kItemsPerWorker];
        uint ranks[kItemsPerWorker];
        const uint source = partition * kPartitionWidth + subgroup * 32 * kItemsPerWorker + subgroupLane;
        [unroll] for (uint item = 0; item < kItemsPerWorker; ++item) {
            const uint index = source + item * 32;
            const bool valid = index < parameters.elementCount;
            keys[item] = valid ? loadKey(parameters, index) : uint2(0);
            const uint digit = valid ? loadDigit(keys[item], parameters) : 0;
            const uint4 matches = PAIR_SORT_MATCH(valid ? digit : 256);
            const uint leader = firstbitlow(matches.x);
            uint counted = 0;
            if (valid && leader == subgroupLane) {
                counted = subgroupCounts[subgroup * kDigitCount + digit];
                subgroupCounts[subgroup * kDigitCount + digit] = counted + countbits(matches.x);
            }
            ranks[item] = (WaveReadLaneAt(counted, leader) + countbits(matches.x & ((1u << subgroupLane) - 1u))) | digit << 16;
            subgroupBarrier();
        }
        GroupMemoryBarrierWithGroupSync();
        // Prefix sums over the digits: of this partition's keys, and of all keys, which `offsets` holds the totals of.
        uint2 carry = uint2(0);
        for (uint chunk = 0; chunk < kDigitCount; chunk += kWorkers) {
            const uint digit = chunk + lane, slot = parameters.passIndex * kDigitCount + digit;
            uint local = 0;
            for (uint wave = 0; wave < 4; ++wave) {
                const uint count = subgroupCounts[wave * kDigitCount + digit];
                subgroupCounts[wave * kDigitCount + digit] = local;
                local += count;
            }
            const uint2 amount = uint2(local, offsets[slot]);
            uint2 prefix = carry + WavePrefixSum(amount);
            const uint2 sum = WaveActiveSum(amount);
            if (subgroupLane == 0)
                digitTotals[subgroup] = sum;
            GroupMemoryBarrierWithGroupSync();
            for (uint previous = 0; previous < 4; ++previous) {
                carry += digitTotals[previous];
                if (previous < subgroup)
                    prefix += digitTotals[previous];
            }
            for (uint wave = 0; wave < 4; ++wave)
                subgroupCounts[wave * kDigitCount + digit] += prefix.x;
            // Where a digit's keys go, less their place in the sorted partition.
            roundPrefix[digit] = prefix.y + counts[slot * parameters.partitionCount + partition] - prefix.x;
            GroupMemoryBarrierWithGroupSync();
        }
        [unroll] for (uint item = 0; item < kItemsPerWorker; ++item) {
            const uint index = source + item * 32;
            if (index < parameters.elementCount) {
                const uint rank = subgroupCounts[subgroup * kDigitCount + (ranks[item] >> 16)] + (ranks[item] & 0xffffu);
                sortedKeys[rank] = keys[item].x;
                if (kKeyWidth == 64u)
                    sortedHighKeys[rank] = keys[item].y;
                sortedValues[rank] = valuesIn[index];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        const uint validCount = min(kPartitionWidth, parameters.elementCount - partition * kPartitionWidth);
        for (uint localIndex = lane; localIndex < validCount; localIndex += kWorkers) {
            const uint2 key = uint2(sortedKeys[localIndex], kKeyWidth == 64u ? sortedHighKeys[localIndex] : 0u);
            const uint outIndex = roundPrefix[loadDigit(key, parameters)] + localIndex;
            storeKey(parameters, outIndex, key);
            valuesOut[outIndex] = sortedValues[localIndex];
        }
#else

        const uint partition = groupId.x;
        const uint subgroup = lane / WaveGetLaneCount();
        const uint subgroupLane = WaveGetLaneIndex();
        for (uint digit = lane; digit < kDigitCount; digit += kWorkers)
            roundPrefix[digit] = 0u;
        GroupMemoryBarrierWithGroupSync();
        for (uint item = 0u; item < kItemsPerWorker; ++item) {
            const uint index = partition * kPartitionWidth + item * kWorkers + lane;
            const bool valid = index < parameters.elementCount;
            const uint2 key = valid ? loadKey(parameters, index) : uint2(0u, 0u);
            const uint digit = valid ? loadDigit(key, parameters) : kDigitCount;
            laneDigits[lane] = digit;
            GroupMemoryBarrierWithGroupSync();
            uint localRank = 0u;
            for (uint previous = 0u; previous < lane; ++previous)
                localRank += laneDigits[previous] == digit ? 1u : 0u;
            if (valid) {
                const uint row = (parameters.passIndex * kDigitCount + digit) * parameters.partitionCount;
                const uint outIndex = offsets[parameters.passIndex * kDigitCount + digit] +
                                      counts[row + partition] + roundPrefix[digit] + localRank;
                storeKey(parameters, outIndex, key);
                valuesOut[outIndex] = valuesIn[index];
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint digitIndex = lane; digitIndex < kDigitCount; digitIndex += kWorkers) {
                uint amount = 0u;
                for (uint current = 0u; current < kWorkers; ++current)
                    amount += laneDigits[current] == digitIndex ? 1u : 0u;
                roundPrefix[digitIndex] += amount;
            }
            GroupMemoryBarrierWithGroupSync();
        }
#endif
    }
}
