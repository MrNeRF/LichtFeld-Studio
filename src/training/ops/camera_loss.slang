// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// The losses of one training view (camera_loss_heatmap.cu): the 20-byte record of CameraLossUpdate in
// training_image.hpp. An absent loss is a null pointer.
#include "../../core/include/core/gpu_address.slangh"
struct Parameters {
    Ptr<float, Access.Read> totalLoss;
    Ptr<float, Access.Read> imageLoss;
    Ptr<float, Access.Read> maskPenalty;
    Ptr<uint, Access.ReadWrite> records;
    uint slot;  // update
    uint count; // reset
    float ema, fast, slow;
    uint padding;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;
static const uint kLatest = 0, kEma = 1, kFast = 2, kSlow = 3, kVisits = 4, kWords = 5;

float follow(float average, float alpha, float loss) { return average + alpha * (loss - average); }

[shader("compute")][numthreads(1, 1, 1)]
void update() {
    const Ptr<uint, Access.ReadWrite> record = rowAt(p.records, uint64_t(p.slot), kWords);
    const float total = p.totalLoss[0];
    const float ema = asfloat(record[kEma]);
    record[kLatest] = asuint(total);
    record[kEma] = asuint(ema >= 0.0f ? follow(ema, p.ema, total) : total);
    if (uint64_t(p.imageLoss) == 0)
        return;
    const float loss = uint64_t(p.maskPenalty) != 0 ? p.imageLoss[0] - p.maskPenalty[0] : p.imageLoss[0];
    if (!(isfinite(loss) && loss >= 0.0f))
        return;
    const uint visits = record[kVisits];
    record[kFast] = asuint(visits > 0u ? follow(asfloat(record[kFast]), p.fast, loss) : loss);
    record[kSlow] = asuint(visits > 0u ? follow(asfloat(record[kSlow]), p.slow, loss) : loss);
    record[kVisits] = visits + 1u;
}

// A visit count of 0 marks a trend as unused.
[shader("compute")][numthreads(256, 1, 1)]
void reset_trends(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.count)
        return;
    const Ptr<uint, Access.ReadWrite> record = rowAt(p.records, uint64_t(id.x), kWords);
    record[kFast] = 0u;
    record[kSlow] = 0u;
    record[kVisits] = 0u;
}
