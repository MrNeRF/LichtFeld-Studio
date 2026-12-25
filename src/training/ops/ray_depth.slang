// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "../../core/include/core/gpu_address.slangh"
#include "../vulkan/shaders/ray_depth_row.slangh"
struct Parameters {
    Ptr<float, Access.ReadWrite> state, means, scales;
    Ptr<float, Access.Read> rotations, gradient, camera;
    Ptr<float, Access.ReadWrite> proposals;
    Ptr<uint8_t, Access.Read> frozen, crop, far;
    uint count, frozenCount, cropCount, farCount;
    float lr, meanLr, farLimit, frozenScale, cropScale, medianExtent;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;
float3 viewPosition() { return float3(p.camera[0], p.camera[1], p.camera[2]); }

[shader("compute")]
[numthreads(256,1,1)]
void propose(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= p.count) return;
    const float3 scales = loadFloat3(p.scales, i);
    float mask = 1;
    if (i < p.frozenCount && p.frozen[i] != 0) mask *= p.frozenScale;
    if (i < p.cropCount && p.crop[i] != 0) mask *= p.cropScale;
    float bound = (10.0 / 3.0) * mask * p.meanLr;
    if (i < p.farCount && p.far[i] != 0 && p.medianExtent > 0)
        bound *= clamp(exp((scales.x + scales.y + scales.z) / 3) / p.medianExtent, 1., 300.);
    p.proposals[i] = rayDepthProposal(rowAt(p.state, i, 6u), loadFloat3(p.means, i), scales, uint64_t(rowAt(p.rotations, i, 4u)),
                                      loadFloat3(p.gradient, i), viewPosition(), mask, bound, p.lr);
}

[shader("compute")]
[numthreads(256,1,1)]
void commit(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= p.count) return;
    rayDepthCommit(rowAt(p.state, i, 6u), rowAt(p.means, i, 3u), rowAt(p.scales, i, 3u), p.proposals[i], viewPosition(), p.farLimit);
}
