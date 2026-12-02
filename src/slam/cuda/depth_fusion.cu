/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "depth_fusion.cuh"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <core/memory_pressure.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <vector>

namespace lfs::slam {
    SurfacePolicy surfacePolicyFromString(std::string_view value) {
        if (value == "complete")
            return SurfacePolicy::Complete;
        if (value == "balanced")
            return SurfacePolicy::Balanced;
        if (value == "clean")
            return SurfacePolicy::Clean;
        throw std::invalid_argument("surface_policy must be complete, balanced, or clean");
    }
    const char* surfacePolicyName(SurfacePolicy policy) {
        switch (policy) {
        case SurfacePolicy::Complete: return "complete";
        case SurfacePolicy::Balanced: return "balanced";
        case SurfacePolicy::Clean: return "clean";
        }
        return "complete";
    }
    namespace {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        constexpr unsigned initial_capacity = 1u << 18;
        constexpr size_t kHashSlotBytes = sizeof(uint64_t) + 10 * sizeof(float);
        constexpr size_t kMaxConsensusDisplacementSamples = 1u << 20;
        constexpr size_t kMaxBatchViews = 8;
        constexpr size_t kMaxBatchWorstCasePixels = 1'000'000;
        constexpr size_t kResidentViewByteBudget = 256ull << 20;
        constexpr int kMaxRebuildRetries = 6;
        constexpr unsigned long long empty_key = ~0ull;
        constexpr float kSingleSupportWeight = .5f;
        constexpr unsigned kDroppedSingleSupport = 4;
        constexpr unsigned kDroppedThreePercent = 5;
        constexpr unsigned kAnchorDeposit = 6;
        constexpr float kDegenerateNormalRelative = 1e-4f;
        struct View {
            const float* depth;
            const float* normal;
            const unsigned char* rgb;
            const float* confidence;
            int width, height;
            float fx, fy, cx, cy;
            float rotation[9], center[3];
            int neighbors[8], count;
            int physical_image;
            int candidate_images;
        };
        struct ViewCamera {
            float rotation[9], center[3], fx, fy, cx, cy;
            int width, height;
        };
        struct Contribution {
            float3 world, normal;
            float weight;
            float displacement;
            unsigned char rgb[3], valid, support_count, evaluated, dropped_single_support, dropped_three_percent, anchor;
        };
        struct FusionChecks {
            SurfacePolicy surface_policy;
        };
        __host__ __device__ bool has_surface_guards(SurfacePolicy policy) { return policy != SurfacePolicy::Complete; }
        __host__ __device__ bool has_anchors(SurfacePolicy policy) { return policy != SurfacePolicy::Complete; }
        __host__ __device__ float surface_band(SurfacePolicy policy) {
            return policy == SurfacePolicy::Clean ? .03f : policy == SurfacePolicy::Balanced ? .045f
                                                                                             : .06f;
        }
        __host__ __device__ bool drops_single_support(SurfacePolicy policy, int neighbor_count) {
            return (policy == SurfacePolicy::Clean && neighbor_count >= 2) ||
                   (policy == SurfacePolicy::Balanced && neighbor_count >= 3);
        }
        void check(cudaError_t error) {
            if (error != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(error));
        }
        __device__ float3 add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
        __device__ float3 sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
        __device__ float3 mul(float3 a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
        __device__ float3 cross(float3 a, float3 b) {
            return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
        }
        __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        __device__ float3 read3(const float* p) { return make_float3(p[0], p[1], p[2]); }
        __device__ float3 rotate(const View& v, float3 p) {
            const auto* r = v.rotation;
            return make_float3(r[0] * p.x + r[3] * p.y + r[6] * p.z, r[1] * p.x + r[4] * p.y + r[7] * p.z, r[2] * p.x + r[5] * p.y + r[8] * p.z);
        }
        __device__ float3 inverse_rotate(const View& v, float3 p) {
            const auto* r = v.rotation;
            return make_float3(r[0] * p.x + r[1] * p.y + r[2] * p.z, r[3] * p.x + r[4] * p.y + r[5] * p.z, r[6] * p.x + r[7] * p.y + r[8] * p.z);
        }
        __device__ void record_consensus_displacement(float* consensus_displacements,
                                                      unsigned long long* displacement_count,
                                                      size_t displacement_capacity,
                                                      unsigned displacement_stride,
                                                      float displacement) {
            const auto index = atomicAdd(displacement_count, 1ull);
            if (displacement_stride <= 1u) {
                if (index < displacement_capacity)
                    consensus_displacements[index] = displacement;
            } else if ((index % displacement_stride) == 0) {
                const auto slot = index / displacement_stride;
                if (slot < displacement_capacity)
                    consensus_displacements[slot] = displacement;
            }
        }
        __global__ void fuse_kernel(const View* views, int source_index, float inverse_voxel, unsigned capacity, unsigned long long* keys, float* values, int* counts,
                                    unsigned long long* supported_counts, unsigned long long* support_histogram,
                                    float* consensus_displacements, unsigned long long* displacement_count,
                                    size_t displacement_capacity, unsigned displacement_stride, FusionChecks checks,
                                    const Contribution* reuse, Contribution* capture) {
            const View v = views[0];
            const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2 + 2;
            const int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2 + 2;
            if (x >= v.width - 2 || y >= v.height - 2)
                return;
            const int row = ((y - 2) / 2) * ((v.width - 3) / 2) + (x - 2) / 2;
            float3 world, normal;
            float weight;
            bool single_support = false;
            unsigned char rgb[3];
            if (reuse) {
                const auto saved = reuse[row];
                if (saved.evaluated) {
                    atomicAdd(support_histogram + min(static_cast<unsigned>(saved.support_count), 2u), 1);
                    if (saved.valid) {
                        record_consensus_displacement(consensus_displacements, displacement_count,
                                                      displacement_capacity, displacement_stride, saved.displacement);
                    }
                    if (has_surface_guards(checks.surface_policy)) {
                        if (saved.dropped_single_support)
                            atomicAdd(support_histogram + kDroppedSingleSupport, 1ull);
                        if (saved.dropped_three_percent)
                            atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (saved.anchor)
                            atomicAdd(support_histogram + kAnchorDeposit, 1ull);
                    }
                }
                if (!saved.valid)
                    return;
                world = saved.world;
                normal = saved.normal;
                weight = saved.weight;
                single_support = saved.support_count == 1 && v.candidate_images >= 2;
                for (int channel = 0; channel < 3; ++channel)
                    rgb[channel] = saved.rgb[channel];
            } else {
                if (capture) {
                    capture[row].valid = 0;
                    capture[row].support_count = 0;
                    capture[row].displacement = 0;
                    capture[row].evaluated = 0;
                    capture[row].dropped_single_support = 0;
                    capture[row].dropped_three_percent = 0;
                    capture[row].anchor = 0;
                }
                const int pixel = y * v.width + x;
                const float z = v.depth[pixel];
                if (!(z > 0))
                    return;
                const float z_l1 = v.depth[pixel - 1], z_r1 = v.depth[pixel + 1];
                const float z_u1 = v.depth[pixel - v.width], z_d1 = v.depth[pixel + v.width];
                const float z_l2 = v.depth[pixel - 2], z_r2 = v.depth[pixel + 2];
                const float z_u2 = v.depth[pixel - 2 * v.width], z_d2 = v.depth[pixel + 2 * v.width];
                const float z_ul2 = v.depth[pixel - 2 * v.width - 2], z_ur2 = v.depth[pixel - 2 * v.width + 2];
                const float z_dl2 = v.depth[pixel + 2 * v.width - 2], z_dr2 = v.depth[pixel + 2 * v.width + 2];
                const float jump2 = .055f * z;
                if (!(z_l1 > 0) || !(z_r1 > 0) || !(z_u1 > 0) || !(z_d1 > 0) ||
                    !(z_l2 > 0) || !(z_r2 > 0) || !(z_u2 > 0) || !(z_d2 > 0) ||
                    !(z_ul2 > 0) || !(z_ur2 > 0) || !(z_dl2 > 0) || !(z_dr2 > 0) ||
                    fabsf(z_l1 - z) > jump2 || fabsf(z_r1 - z) > jump2 ||
                    fabsf(z_u1 - z) > jump2 || fabsf(z_d1 - z) > jump2 ||
                    fabsf(z_l2 - z) > jump2 || fabsf(z_r2 - z) > jump2 ||
                    fabsf(z_u2 - z) > jump2 || fabsf(z_d2 - z) > jump2 ||
                    fabsf(z_ul2 - z) > .07f * z || fabsf(z_ur2 - z) > .07f * z ||
                    fabsf(z_dl2 - z) > .07f * z || fabsf(z_dr2 - z) > .07f * z)
                    return;
                if (x >= 3 && x < v.width - 3 && y >= 3 && y < v.height - 3) {
                    const float z_l3 = v.depth[pixel - 3], z_r3 = v.depth[pixel + 3];
                    const float z_u3 = v.depth[pixel - 3 * v.width], z_d3 = v.depth[pixel + 3 * v.width];
                    const float jump3 = .09f * z;
                    if (!(z_l3 > 0) || !(z_r3 > 0) || !(z_u3 > 0) || !(z_d3 > 0) ||
                        fabsf(z_l3 - z) > jump3 || fabsf(z_r3 - z) > jump3 ||
                        fabsf(z_u3 - z) > jump3 || fabsf(z_d3 - z) > jump3)
                        return;
                }
                const float3 pc = make_float3((x - v.cx) * z / v.fx, (y - v.cy) * z / v.fy, z);
                normal = read3(v.normal + 3 * pixel);
                const float len2 = dot(normal, normal);
                if (!isfinite(len2) || len2 < .25f)
                    return;
                normal = mul(normal, rsqrtf(len2));
                if (dot(normal, pc) > 0)
                    normal = mul(normal, -1);
                weight = -dot(normal, pc) * rsqrtf(dot(pc, pc));
                if (weight < .24f)
                    return;
                if (capture)
                    capture[row].evaluated = 1;
                normal = rotate(v, normal);
                world = add(rotate(v, pc), read3(v.center));
                int support_count = 0, supporting_images[8], refined_support = -1;
                float supporting_z[8];
                float min_supporter_parallax_cos = 1.f;
                bool disagreement_rejected = false;
                const float3 from_source = sub(world, read3(v.center));
                const float from_source_len2 = dot(from_source, from_source);
                for (int k = 0; k < v.count; ++k) {
                    const View other = views[v.neighbors[k]];
                    const float3 q = inverse_rotate(other, sub(world, read3(other.center)));
                    if (!(q.z > 0))
                        continue;
                    const int u = __float2int_rn(other.fx * q.x / q.z + other.cx), w = __float2int_rn(other.fy * q.y / q.z + other.cy);
                    if (u < 2 || w < 2 || u >= other.width - 2 || w >= other.height - 2)
                        continue;
                    const int op = w * other.width + u;
                    const float d = other.depth[op];
                    if (!(d > 0) ||
                        !(other.depth[op - 1] > 0) || !(other.depth[op + 1] > 0) ||
                        !(other.depth[op - other.width] > 0) || !(other.depth[op + other.width] > 0) ||
                        fabsf(other.depth[op - 1] - d) > .06f * d || fabsf(other.depth[op + 1] - d) > .06f * d ||
                        fabsf(other.depth[op - other.width] - d) > .06f * d || fabsf(other.depth[op + other.width] - d) > .06f * d)
                        continue;
                    bool duplicate = other.physical_image == v.physical_image;
                    for (int n = 0; n < support_count; ++n)
                        duplicate |= supporting_images[n] == other.physical_image;
                    if (duplicate)
                        continue;
                    // Require genuine parallax between viewpoints so consecutive correlated
                    // monocular depth predictions (or distant sky planes) cannot self-confirm.
                    float parallax_cos = 1.f;
                    if (has_surface_guards(checks.surface_policy)) {
                        const float3 from_other = sub(world, read3(other.center));
                        const float denom = from_source_len2 * dot(from_other, from_other);
                        if (!(denom > 1e-12f) || !isfinite(denom))
                            continue;
                        parallax_cos = dot(from_source, from_other) * rsqrtf(denom);
                        if (!isfinite(parallax_cos) || parallax_cos > 0.9993908f) // cos(2.0 deg)
                            continue;
                    }
                    if (d > q.z * 1.15f) {
                        if (has_surface_guards(checks.surface_policy))
                            disagreement_rejected = true;
                        continue;
                    }
                    if (q.z > d * 1.06f || d > q.z * 1.06f)
                        continue;
                    float3 n2 = read3(other.normal + 3 * op);
                    const float n2_length = dot(n2, n2);
                    if (!isfinite(n2_length) || n2_length < 1e-12f)
                        continue;
                    n2 = rotate(other, mul(n2, rsqrtf(n2_length)));
                    if (fabsf(dot(normal, n2)) <= .8f)
                        continue;
                    const float3 measured = make_float3((u - other.cx) * d / other.fx, (w - other.cy) * d / other.fy, d);
                    const float3 back = inverse_rotate(v, sub(add(rotate(other, measured), read3(other.center)), read3(v.center)));
                    const float3 ray = make_float3((x - v.cx) / v.fx, (y - v.cy) / v.fy, 1.f);
                    const float parameter = dot(back, ray) / dot(ray, ray);
                    if (!(parameter > 0) || !isfinite(parameter))
                        continue;
                    if (has_surface_guards(checks.surface_policy) &&
                        fabsf(parameter - z) / z > surface_band(checks.surface_policy)) {
                        disagreement_rejected = true;
                        continue;
                    }
                    supporting_images[support_count] = other.physical_image;
                    supporting_z[support_count++] = parameter;
                    if (parallax_cos < min_supporter_parallax_cos)
                        min_supporter_parallax_cos = parallax_cos;
                    if (has_anchors(checks.surface_policy) && other.confidence && other.confidence[op] == 1.f && refined_support < 0)
                        refined_support = support_count - 1;
                }
                const auto bucket = static_cast<unsigned>(support_count >= 2 ? 2 : support_count);
                atomicAdd(support_histogram + bucket, 1ull);
                if (capture)
                    capture[row].support_count = static_cast<unsigned char>(support_count);
                if (support_count == 0) {
                    if (has_surface_guards(checks.surface_policy) && disagreement_rejected) {
                        atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (capture)
                            capture[row].dropped_three_percent = 1;
                    }
                    return;
                }
                float consensus[9];
                consensus[0] = z;
                for (int i = 0; i < support_count; ++i)
                    consensus[i + 1] = supporting_z[i];
                const int size = support_count + 1;
                for (int i = 1; i < size; ++i) {
                    const float value = consensus[i];
                    int j = i;
                    while (j > 0 && consensus[j - 1] > value) {
                        consensus[j] = consensus[j - 1];
                        --j;
                    }
                    consensus[j] = value;
                }
                const float consensus_z = size % 2 ? consensus[size / 2] : (consensus[size / 2 - 1] + consensus[size / 2]) * .5f;
                const float displacement = fabsf(consensus_z - z) / z;
                const float displacement_limit = surface_band(checks.surface_policy);
                if (!(consensus_z > 0) || !isfinite(consensus_z) || !isfinite(displacement) || displacement > displacement_limit) {
                    if (has_surface_guards(checks.surface_policy)) {
                        atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (capture)
                            capture[row].dropped_three_percent = 1;
                    }
                    return;
                }
                const bool source_refined = has_anchors(checks.surface_policy) && v.confidence && v.confidence[pixel] == 1.f;
                const bool anchor = source_refined || refined_support >= 0;
                const float deposit_z = source_refined ? z : refined_support >= 0 ? supporting_z[refined_support]
                                                                                  : consensus_z;
                const float3 deposit_pc = mul(make_float3((x - v.cx) / v.fx, (y - v.cy) / v.fy, 1.f), deposit_z);
                world = add(rotate(v, deposit_pc), read3(v.center));
                single_support = support_count == 1 && v.candidate_images >= 2;
                const bool weak_single_support =
                    disagreement_rejected ||
                    (!anchor && has_surface_guards(checks.surface_policy) && min_supporter_parallax_cos > 0.9986295f); // cos(3.0 deg)
                if (drops_single_support(checks.surface_policy, v.candidate_images) && single_support &&
                    weak_single_support) {
                    atomicAdd(support_histogram + kDroppedSingleSupport, 1ull);
                    if (capture)
                        capture[row].dropped_single_support = 1;
                    return;
                }
                if (single_support)
                    weight *= kSingleSupportWeight;
                if (has_anchors(checks.surface_policy) && anchor) {
                    atomicAdd(support_histogram + kAnchorDeposit, 1ull);
                    if (capture)
                        capture[row].anchor = 1;
                }
                record_consensus_displacement(consensus_displacements, displacement_count,
                                              displacement_capacity, displacement_stride, displacement);
                if (capture)
                    capture[row].displacement = displacement;
                for (int channel = 0; channel < 3; ++channel)
                    rgb[channel] = v.rgb[3 * pixel + channel];
                if (v.confidence)
                    weight *= .25f + .75f * fminf(1.f, fmaxf(0.f, v.confidence[pixel]));
                if (capture) {
                    auto& saved = capture[row];
                    saved.world = world;
                    saved.normal = normal;
                    saved.weight = weight;
                    for (int channel = 0; channel < 3; ++channel)
                        saved.rgb[channel] = rgb[channel];
                    saved.valid = 1;
                }
            }
            const int a = __float2int_rd(world.x * inverse_voxel),
                      b = __float2int_rd(world.y * inverse_voxel),
                      c = __float2int_rd(world.z * inverse_voxel);
            constexpr int bias = 1 << 20;
            if (a <= -bias || a >= bias || b <= -bias || b >= bias || c <= -bias || c >= bias) {
                atomicAdd(counts + 1, 1);
                return;
            }
            const unsigned long long key = (static_cast<unsigned long long>(a + bias) << 42) |
                                           (static_cast<unsigned long long>(b + bias) << 21) | static_cast<unsigned long long>(c + bias);
            unsigned slot = ((key ^ (key >> 33)) * 0xff51afd7ed558ccdull >> 32) & (capacity - 1);
            for (int probe = 0; probe < 128; ++probe, slot = (slot + 1) & (capacity - 1)) {
                const auto old = atomicCAS(keys + slot, empty_key, key);
                if (old != empty_key && old != key)
                    continue;
                if (old == empty_key)
                    atomicAdd(counts + 2, 1);
                if (single_support)
                    atomicAdd(support_histogram + 3, 1ull);
                float* out = values + size_t(slot) * 10;
                atomicAdd(out, weight * world.x);
                atomicAdd(out + 1, weight * world.y);
                atomicAdd(out + 2, weight * world.z);
                for (int i = 0; i < 3; ++i)
                    atomicAdd(out + 3 + i, weight * rgb[i] / 255.f);
                atomicAdd(out + 6, weight * normal.x);
                atomicAdd(out + 7, weight * normal.y);
                atomicAdd(out + 8, weight * normal.z);
                atomicAdd(out + 9, weight);
                const unsigned active = __activemask();
                const unsigned reached = __ballot_sync(active, true);
                if (((threadIdx.y * blockDim.x + threadIdx.x) & 31) == (__ffs(reached) - 1))
                    atomicAdd(supported_counts + source_index, static_cast<unsigned long long>(__popc(reached)));
                return;
            }
            atomicAdd(counts + 1, 1);
        }
        __global__ void gather_kernel(const float* values, const ViewCamera* views, int n_views, unsigned capacity,
                                      int* count, int* degenerate, float* points, float* colors, float* normals) {
            const unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
            if (slot >= capacity)
                return;
            const float* v = values + size_t(slot) * 10;
            const float n2 = v[6] * v[6] + v[7] * v[7] + v[8] * v[8];
            if (!(v[9] > 0))
                return;
            const float nlen_min = kDegenerateNormalRelative * v[9];
            if (!(n2 > nlen_min * nlen_min)) {
                if (degenerate)
                    atomicAdd(degenerate, 1);
                return;
            }
            const int index = atomicAdd(count, 1);
            if (!points)
                return;
            for (int i = 0; i < 3; ++i) {
                points[3 * index + i] = v[i] / v[9];
                colors[3 * index + i] = v[3 + i] / v[9];
            }
            const float inv_n = rsqrtf(n2);
            float nx = v[6] * inv_n, ny = v[7] * inv_n, nz = v[8] * inv_n;
            const float3 X = make_float3(v[0] / v[9], v[1] / v[9], v[2] / v[9]);
            float best_off = 1e30f;
            float3 best_C{};
            bool found = false;
            for (int i = 0; i < n_views; ++i) {
                const ViewCamera cam = views[i];
                const float3 q = make_float3(cam.rotation[0] * (X.x - cam.center[0]) + cam.rotation[1] * (X.y - cam.center[1]) + cam.rotation[2] * (X.z - cam.center[2]),
                                             cam.rotation[3] * (X.x - cam.center[0]) + cam.rotation[4] * (X.y - cam.center[1]) + cam.rotation[5] * (X.z - cam.center[2]),
                                             cam.rotation[6] * (X.x - cam.center[0]) + cam.rotation[7] * (X.y - cam.center[1]) + cam.rotation[8] * (X.z - cam.center[2]));
                if (!(q.z > 1e-6f))
                    continue;
                const float u = cam.fx * q.x / q.z + cam.cx, w = cam.fy * q.y / q.z + cam.cy;
                if (u < 0 || w < 0 || u > float(cam.width - 1) || w > float(cam.height - 1))
                    continue;
                const float off = q.x * q.x + q.y * q.y;
                if (!found || off < best_off) {
                    best_off = off;
                    best_C = make_float3(cam.center[0], cam.center[1], cam.center[2]);
                    found = true;
                }
            }
            if (!found) {
                float best_d = 1e30f;
                for (int i = 0; i < n_views; ++i) {
                    const float dx = views[i].center[0] - X.x, dy = views[i].center[1] - X.y, dz = views[i].center[2] - X.z;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d) {
                        best_d = d2;
                        best_C = make_float3(views[i].center[0], views[i].center[1], views[i].center[2]);
                        found = true;
                    }
                }
            }
            if (found && nx * (best_C.x - X.x) + ny * (best_C.y - X.y) + nz * (best_C.z - X.z) <= 0.f) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }
            normals[3 * index] = nx;
            normals[3 * index + 1] = ny;
            normals[3 * index + 2] = nz;
        }
        __global__ void rehash_kernel(const unsigned long long* old_keys, const float* old_values, unsigned old_capacity,
                                      unsigned long long* keys, float* values, unsigned capacity, int* failures) {
            const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= old_capacity)
                return;
            const auto key = old_keys[index];
            if (key == empty_key)
                return;
            unsigned slot = ((key ^ (key >> 33)) * 0xff51afd7ed558ccdull >> 32) & (capacity - 1);
            for (int probe = 0; probe < 128; ++probe, slot = (slot + 1) & (capacity - 1)) {
                if (atomicCAS(keys + slot, empty_key, key) != empty_key)
                    continue;
                for (int c = 0; c < 10; ++c)
                    values[size_t(slot) * 10 + c] = old_values[size_t(index) * 10 + c];
                return;
            }
            atomicAdd(failures, 1);
        }
        void launch_gather(const float* values, const ViewCamera* views, int n_views, unsigned capacity, int* count,
                           int* degenerate, float* points, float* colors, float* normals, cudaStream_t stream) {
            gather_kernel<<<(capacity + 255) / 256, 256, 0, stream>>>(values, views, n_views, capacity, count, degenerate,
                                                                      points, colors, normals);
            check(cudaGetLastError());
        }
        void fill_host(std::vector<View>& host, std::span<const DepthFusionInput> input, float scene_span) {
            host.assign(input.size(), View{});
            std::map<std::pair<double, unsigned>, int> physical_images;
            int next_physical_image = 0;
            const float min_baseline = (std::isfinite(scene_span) && scene_span > 0) ? scene_span * 0.002f : 1e-6f;
            for (size_t i = 0; i < input.size(); ++i) {
                const auto& v = input[i];
                auto& h = host[i];
                const size_t pixels = size_t(std::max(0, v.width)) * size_t(std::max(0, v.height));
                if (!pixels || (!v.materialize_rgb && (v.rgb.dtype() != DataType::UInt8 || v.rgb.numel() != pixels * 3)) ||
                    (!v.materialize_depth_normal && (v.depth.dtype() != DataType::Float32 || v.normal.dtype() != DataType::Float32 ||
                                                     v.depth.numel() != pixels || v.normal.numel() != pixels * 3)))
                    throw std::runtime_error("Invalid depth fusion Tensor layout");
                h.depth = v.materialize_depth_normal ? nullptr : v.depth.ptr<float>();
                h.normal = v.materialize_depth_normal ? nullptr : v.normal.ptr<float>();
                h.rgb = v.rgb.is_valid() ? v.rgb.ptr<uint8_t>() : nullptr;
                if (v.confidence.is_valid() &&
                    (v.confidence.device() != Device::CPU || v.confidence.dtype() != DataType::Float32 ||
                     !v.confidence.is_contiguous() || v.confidence.numel() != pixels))
                    throw std::runtime_error("Invalid depth fusion confidence Tensor layout");
                h.confidence = v.confidence.is_valid() ? v.confidence.ptr<float>() : nullptr;
                h.width = v.width;
                h.height = v.height;
                h.fx = v.fx;
                h.fy = v.fy;
                h.cx = v.cx;
                h.cy = v.cy;
                if (std::isfinite(v.timestamp)) {
                    const auto [entry, inserted] = physical_images.emplace(std::make_pair(v.timestamp, v.lens_index), next_physical_image);
                    if (inserted)
                        ++next_physical_image;
                    h.physical_image = entry->second;
                } else {
                    h.physical_image = next_physical_image++;
                }
                for (int a = 0; a < 3; ++a) {
                    h.center[a] = v.center[a];
                    for (int b = 0; b < 3; ++b)
                        h.rotation[3 * a + b] = v.rotation[a][b];
                }
                if (v.neighbor_count >= 0) {
                    h.count = std::min(v.neighbor_count, 8);
                    for (int n = 0; n < h.count; ++n) {
                        const int j = v.neighbor_indices[n];
                        if (j < 0 || size_t(j) >= input.size() || size_t(j) == i)
                            throw std::runtime_error("Invalid depth fusion neighbor index");
                        h.neighbors[n] = j;
                    }
                    continue;
                }
                for (size_t j = i > 4 ? i - 4 : 0; j < std::min(input.size(), i + 5); ++j)
                    if (j != i && glm::length(v.center - input[j].center) > min_baseline && h.count < 8)
                        h.neighbors[h.count++] = int(j);
            }
            for (auto& view : host) {
                std::set<int> physical_candidates;
                for (int n = 0; n < view.count; ++n) {
                    const auto image = host[view.neighbors[n]].physical_image;
                    if (image != view.physical_image)
                        physical_candidates.insert(image);
                }
                view.candidate_images = int(physical_candidates.size());
            }
        }

        constexpr float kInitialResolutionDiv = 700.f;
        cudaStream_t current_stream() { return core::getCurrentCUDAStream(); }
        void home_cuda(Tensor& tensor, cudaStream_t stream) {
            if (tensor.is_valid() && tensor.device() == Device::CUDA && tensor.stream() != stream)
                tensor.set_stream(stream);
        }
    } // namespace

    struct DepthFusionContributionCache {
        struct Dependency {
            std::shared_ptr<const void> identity;
            std::array<uint64_t, 22> fields{};
            bool operator==(const Dependency&) const = default;
        };
        struct Entry {
            std::vector<Dependency> dependencies;
            Tensor contributions;
            bool ready = false;
        };
        static constexpr size_t budget = 128 * 1024 * 1024;
        static constexpr size_t maximum_entries = 256;
        std::map<uint32_t, std::shared_ptr<Entry>> entries;
        size_t bytes = 0;
        void clear() {
            entries.clear();
            bytes = 0;
        }
        static std::vector<Dependency> dependencies(std::span<const DepthFusionInput> views,
                                                    const std::vector<View>& host, size_t index, bool require_identity = true) {
            std::vector<Dependency> result;
            std::vector<size_t> indices{index};
            for (int n = 0; n < host[index].count; ++n)
                indices.push_back(size_t(host[index].neighbors[n]));
            for (const auto i : indices) {
                const auto& input = views[i];
                if (require_identity && !input.contribution_identity)
                    return {};
                Dependency dependency;
                dependency.identity = input.contribution_identity;
                size_t field = 0;
                dependency.fields[field++] = uint64_t(input.width);
                dependency.fields[field++] = uint64_t(input.height);
                for (const auto value : {input.fx, input.fy, input.cx, input.cy})
                    dependency.fields[field++] = std::bit_cast<uint32_t>(value);
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        dependency.fields[field++] = std::bit_cast<uint32_t>(input.rotation[a][b]);
                for (int a = 0; a < 3; ++a)
                    dependency.fields[field++] = std::bit_cast<uint32_t>(input.center[a]);
                dependency.fields[field++] = input.keyframe_id;
                dependency.fields[field++] = std::bit_cast<uint64_t>(input.timestamp);
                dependency.fields[field++] = input.lens_index;
                dependency.fields[field++] = input.input_revision;
                result.push_back(std::move(dependency));
            }
            return result;
        }
        void retain_current(std::span<const DepthFusionInput> views) {
            std::set<uint32_t> ids;
            for (const auto& view : views)
                ids.insert(view.keyframe_id);
            for (auto it = entries.begin(); it != entries.end();) {
                if (!ids.contains(it->first)) {
                    bytes -= it->second->contributions.bytes();
                    it = entries.erase(it);
                } else
                    ++it;
            }
        }
        std::pair<std::shared_ptr<Entry>, bool> acquire(std::span<const DepthFusionInput> views,
                                                        const std::vector<View>& host, size_t index) {
            auto signature = dependencies(views, host, index);
            if (signature.empty())
                return {};
            const auto& view = views[index];
            if (auto it = entries.find(view.keyframe_id); it != entries.end()) {
                if (it->second->ready && it->second->dependencies == signature)
                    return {it->second, true};
                bytes -= it->second->contributions.bytes();
                entries.erase(it);
            }
            const size_t columns = size_t(std::max(0, (view.width - 3) / 2));
            const size_t rows = size_t(std::max(0, (view.height - 3) / 2));
            if (!columns || !rows || columns > budget / sizeof(Contribution) / rows)
                return {};
            const size_t needed = columns * rows * sizeof(Contribution);
            if (needed > budget - bytes || entries.size() >= maximum_entries)
                return {};
            size_t available = 0, total = 0;
            check(cudaMemGetInfo(&available, &total));
            if (needed > available / 10)
                return {};
            auto entry = std::make_shared<Entry>();
            entry->dependencies = std::move(signature);
            entry->contributions = Tensor::empty({needed}, Device::CUDA, DataType::UInt8);
            home_cuda(entry->contributions, current_stream());
            entries.emplace(view.keyframe_id, entry);
            bytes += needed;
            return {std::move(entry), false};
        }
    };

    namespace {
        constexpr int kConsolidationCellBias = 1 << 20;
        __host__ __device__ unsigned long long consolidation_cell_key(int x, int y, int z) {
            return (static_cast<unsigned long long>(x + kConsolidationCellBias) << 42) |
                   (static_cast<unsigned long long>(y + kConsolidationCellBias) << 21) |
                   static_cast<unsigned long long>(z + kConsolidationCellBias);
        }
        __device__ float3 normalize_consolidation(float3 v) {
            const float n2 = dot(v, v);
            return n2 > 1e-20f && isfinite(n2) ? mul(v, rsqrtf(n2)) : make_float3(0, 0, 0);
        }
        __global__ void consolidation_bounds_kernel(const float* points, size_t count, float* bounds) {
            __shared__ float mins[3][256], maxs[3][256];
            const unsigned lane = threadIdx.x;
            const size_t i = size_t(blockIdx.x) * blockDim.x + lane;
            for (int axis = 0; axis < 3; ++axis) {
                const float value = i < count ? points[3 * i + axis] : 0.f;
                mins[axis][lane] = i < count && isfinite(value) ? value : 1e30f;
                maxs[axis][lane] = i < count && isfinite(value) ? value : -1e30f;
            }
            __syncthreads();
            for (unsigned step = 128; step; step >>= 1) {
                if (lane < step)
                    for (int axis = 0; axis < 3; ++axis) {
                        mins[axis][lane] = fminf(mins[axis][lane], mins[axis][lane + step]);
                        maxs[axis][lane] = fmaxf(maxs[axis][lane], maxs[axis][lane + step]);
                    }
                __syncthreads();
            }
            if (lane == 0)
                for (int axis = 0; axis < 3; ++axis) {
                    bounds[6 * blockIdx.x + axis] = mins[axis][0];
                    bounds[6 * blockIdx.x + 3 + axis] = maxs[axis][0];
                }
        }
        __global__ void consolidation_camera_keys_kernel(const float* cameras, int camera_count, float3 origin,
                                                         float cell_side, int64_t* keys, int* indices) {
            const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= camera_count)
                return;
            const float3 c = make_float3(cameras[3 * i], cameras[3 * i + 1], cameras[3 * i + 2]);
            const int x = int(floorf((c.x - origin.x) / cell_side));
            const int y = int(floorf((c.y - origin.y) / cell_side));
            const int z = int(floorf((c.z - origin.z) / cell_side));
            keys[i] = static_cast<int64_t>(consolidation_cell_key(x, y, z));
            indices[i] = i;
        }
        __device__ int consolidation_cell_lookup(unsigned long long key, const int64_t* unique_keys, int count) {
            int low = 0, high = count;
            while (low < high) {
                const int mid = low + (high - low) / 2;
                if (static_cast<unsigned long long>(unique_keys[mid]) < key)
                    low = mid + 1;
                else
                    high = mid;
            }
            return low < count && static_cast<unsigned long long>(unique_keys[low]) == key ? low : -1;
        }
        __device__ float consolidation_interval_distance(float value, float low, float high) {
            return value < low ? low - value : value > high ? value - high
                                                            : 0.f;
        }
        __device__ float sqr(float value) { return value * value; }
        __global__ void consolidation_nearest_camera_kernel(const float* points, size_t count,
                                                            const int64_t* unique_keys, const int* starts,
                                                            const int* sorted_indices, int unique_count,
                                                            int nx, int ny, int nz, float3 origin, float cell_side,
                                                            const float* cameras, int camera_count, float* ranges,
                                                            int* camera_ids) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            int cx = max(0, min(nx - 1, int(floorf((p.x - origin.x) / cell_side))));
            int cy = max(0, min(ny - 1, int(floorf((p.y - origin.y) / cell_side))));
            int cz = max(0, min(nz - 1, int(floorf((p.z - origin.z) / cell_side))));
            float best = 1e30f;
            int best_id = -1;
            const int max_shell = max(nx, max(ny, nz));
            for (int shell = 0; shell <= max_shell; ++shell) {
                for (int z = max(0, cz - shell); z <= min(nz - 1, cz + shell); ++z)
                    for (int y = max(0, cy - shell); y <= min(ny - 1, cy + shell); ++y)
                        for (int x = max(0, cx - shell); x <= min(nx - 1, cx + shell); ++x) {
                            if (max(abs(x - cx), max(abs(y - cy), abs(z - cz))) != shell)
                                continue;
                            const int cell = consolidation_cell_lookup(consolidation_cell_key(x, y, z), unique_keys, unique_count);
                            if (cell < 0)
                                continue;
                            for (int at = starts[cell]; at < starts[cell + 1]; ++at) {
                                const int candidate = sorted_indices[at];
                                const float3 d = sub(make_float3(cameras[3 * candidate], cameras[3 * candidate + 1], cameras[3 * candidate + 2]), p);
                                const float distance = dot(d, d);
                                if (distance < best || (distance == best && candidate < best_id)) {
                                    best = distance;
                                    best_id = candidate;
                                }
                            }
                        }
                if (best_id >= 0) {
                    const float grid_x = consolidation_interval_distance(p.x, origin.x, origin.x + nx * cell_side);
                    const float grid_y = consolidation_interval_distance(p.y, origin.y, origin.y + ny * cell_side);
                    const float grid_z = consolidation_interval_distance(p.z, origin.z, origin.z + nz * cell_side);
                    float lower_bound = 1e30f;
                    const int x_low = cx - shell - 1, x_high = cx + shell + 1;
                    const int y_low = cy - shell - 1, y_high = cy + shell + 1;
                    const int z_low = cz - shell - 1, z_high = cz + shell + 1;
                    if (x_low >= 0)
                        lower_bound = fminf(lower_bound,
                                            sqr(consolidation_interval_distance(p.x, origin.x + x_low * cell_side,
                                                                                origin.x + (x_low + 1) * cell_side)) +
                                                grid_y * grid_y + grid_z * grid_z);
                    if (x_high < nx)
                        lower_bound = fminf(lower_bound,
                                            sqr(consolidation_interval_distance(p.x, origin.x + x_high * cell_side,
                                                                                origin.x + (x_high + 1) * cell_side)) +
                                                grid_y * grid_y + grid_z * grid_z);
                    if (y_low >= 0)
                        lower_bound = fminf(lower_bound,
                                            grid_x * grid_x + sqr(consolidation_interval_distance(p.y, origin.y + y_low * cell_side, origin.y + (y_low + 1) * cell_side)) + grid_z * grid_z);
                    if (y_high < ny)
                        lower_bound = fminf(lower_bound,
                                            grid_x * grid_x + sqr(consolidation_interval_distance(p.y, origin.y + y_high * cell_side, origin.y + (y_high + 1) * cell_side)) + grid_z * grid_z);
                    if (z_low >= 0)
                        lower_bound = fminf(lower_bound,
                                            grid_x * grid_x + grid_y * grid_y + sqr(consolidation_interval_distance(p.z, origin.z + z_low * cell_side, origin.z + (z_low + 1) * cell_side)));
                    if (z_high < nz)
                        lower_bound = fminf(lower_bound,
                                            grid_x * grid_x + grid_y * grid_y + sqr(consolidation_interval_distance(p.z, origin.z + z_high * cell_side, origin.z + (z_high + 1) * cell_side)));
                    // These six slabs cover every cell outside the visited cube.
                    if (lower_bound > best)
                        break;
                }
            }
            // Cameras outside the bounded hash, or a malformed empty hash, use a
            // safe exact fallback. This is rare for a valid tracked session.
            if (best_id < 0)
                for (int candidate = 0; candidate < camera_count; ++candidate) {
                    const float3 d = sub(make_float3(cameras[3 * candidate], cameras[3 * candidate + 1], cameras[3 * candidate + 2]), p);
                    const float distance = dot(d, d);
                    if (distance < best || (distance == best && candidate < best_id)) {
                        best = distance;
                        best_id = candidate;
                    }
                }
            ranges[i] = sqrtf(best);
            camera_ids[i] = best_id;
        }
        __global__ void consolidation_radius_kernel(const float* ranges, size_t count, float radius_fraction,
                                                    float cell_side, float* radii) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                radii[i] = fminf(radius_fraction * ranges[i], cell_side);
        }
        __global__ void consolidation_keys_kernel(const float* points, size_t count, float3 origin, float cell_side,
                                                  int64_t* keys, int* indices) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const int x = int(floorf((points[3 * i] - origin.x) / cell_side));
            const int y = int(floorf((points[3 * i + 1] - origin.y) / cell_side));
            const int z = int(floorf((points[3 * i + 2] - origin.z) / cell_side));
            keys[i] = static_cast<int64_t>(consolidation_cell_key(x, y, z));
            indices[i] = int(i);
        }
        __device__ bool consolidation_neighbour(const float* points, const float* normals, int id, float3 p, float3 n,
                                                float radius_squared, float3& q, float3& qn, float& t) {
            q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
            const float3 d = sub(q, p);
            if (dot(d, d) > radius_squared)
                return false;
            qn = normalize_consolidation(make_float3(normals[3 * id], normals[3 * id + 1], normals[3 * id + 2]));
            if (dot(qn, qn) < .5f || dot(n, qn) <= .8f)
                return false;
            t = dot(d, n);
            return isfinite(t);
        }
        __device__ int consolidation_group(float t, float c1, float c2) {
            return fabsf(t - c1) <= fabsf(t - c2) ? 0 : 1;
        }
        template <bool Covariance>
        __device__ void consolidation_accumulate(const float* points, const float* normals, const int64_t* unique_keys,
                                                 const int* starts, const int* sorted_indices, int unique_count,
                                                 float3 p, float3 n, float3 origin, float cell_side, float radius,
                                                 float3 mean, float3 previous_normal, float c1, float c2, int keep_group,
                                                 bool robust, float robust_scale, unsigned cell_bound, float3& sum,
                                                 float& weight_sum, float cov[6]) {
            const float radius_squared = radius * radius, sigma_squared = fmaxf(.25f * radius_squared, 1e-20f);
            const int cx = int(floorf((p.x - origin.x) / cell_side));
            const int cy = int(floorf((p.y - origin.y) / cell_side));
            const int cz = int(floorf((p.z - origin.z) / cell_side));
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            float3 q, qn;
                            float t;
                            if (!consolidation_neighbour(points, normals, id, p, n, radius_squared, q, qn, t))
                                continue;
                            if (keep_group >= 0 && consolidation_group(t, c1, c2) != keep_group)
                                continue;
                            const float3 q_minus_p = sub(q, p);
                            float weight = expf(-.5f * dot(q_minus_p, q_minus_p) / sigma_squared);
                            if (robust) {
                                const float residual = dot(sub(q, mean), previous_normal);
                                const float scaled = residual / robust_scale;
                                weight *= 1.f / (1.f + scaled * scaled);
                            }
                            if (!(weight > 0) || !isfinite(weight))
                                continue;
                            sum = add(sum, mul(q, weight));
                            weight_sum += weight;
                            if constexpr (Covariance) {
                                const float3 d = sub(q, mean);
                                cov[0] += weight * d.x * d.x;
                                cov[1] += weight * d.x * d.y;
                                cov[2] += weight * d.x * d.z;
                                cov[3] += weight * d.y * d.y;
                                cov[4] += weight * d.y * d.z;
                                cov[5] += weight * d.z * d.z;
                            }
                        }
                    }
        }
        __device__ float3 consolidation_smallest_eigen(const float cov[6]) {
            float a[3][3] = {{cov[0], cov[1], cov[2]}, {cov[1], cov[3], cov[4]}, {cov[2], cov[4], cov[5]}};
            float v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            for (int iteration = 0; iteration < 12; ++iteration) {
                int p = 0, q = 1;
                if (fabsf(a[0][2]) > fabsf(a[p][q])) {
                    p = 0;
                    q = 2;
                }
                if (fabsf(a[1][2]) > fabsf(a[p][q])) {
                    p = 1;
                    q = 2;
                }
                if (fabsf(a[p][q]) < 1e-8f)
                    break;
                const float angle = .5f * atan2f(2.f * a[p][q], a[q][q] - a[p][p]);
                const float c = cosf(angle), s = sinf(angle);
                for (int k = 0; k < 3; ++k) {
                    const float apk = a[p][k], aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 3; ++k) {
                    const float akp = a[k][p], akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                    const float vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
            int column = 0;
            if (a[1][1] < a[column][column])
                column = 1;
            if (a[2][2] < a[column][column])
                column = 2;
            return normalize_consolidation(make_float3(v[0][column], v[1][column], v[2][column]));
        }
        __global__ void consolidation_kernel(const float* points, const float* normals, size_t count,
                                             const float* ranges, const float* radii, const int64_t* unique_keys,
                                             const int* starts, const int* sorted_indices, int unique_count,
                                             float3 origin, float cell_side, float separation_fraction,
                                             unsigned cell_bound, float min_resultant, float scale_radius_fraction,
                                             float scale_range_fraction, bool detect_bimodal,
                                             float* output_points, float* output_normals,
                                             uint8_t* moved, uint8_t* coherent, uint8_t* bimodal, float* displacement) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 input_normal = make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
            const float3 n0 = normalize_consolidation(input_normal);
            output_points[3 * i] = p.x;
            output_points[3 * i + 1] = p.y;
            output_points[3 * i + 2] = p.z;
            output_normals[3 * i] = input_normal.x;
            output_normals[3 * i + 1] = input_normal.y;
            output_normals[3 * i + 2] = input_normal.z;
            moved[i] = coherent[i] = bimodal[i] = 0;
            displacement[i] = 0;
            if (dot(n0, n0) < .5f || !(radii[i] > 0) || !isfinite(ranges[i]))
                return;
            const int cx = int(floorf((p.x - origin.x) / cell_side));
            const int cy = int(floorf((p.y - origin.y) / cell_side));
            const int cz = int(floorf((p.z - origin.z) / cell_side));
            const float radius_squared = radii[i] * radii[i];
            float3 normal_sum = make_float3(0, 0, 0);
            float normal_count = 0;
            float t_min = 1e30f, t_max = -1e30f;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            float3 q, qn;
                            float t;
                            if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                continue;
                            normal_sum = add(normal_sum, qn);
                            normal_count += 1;
                            t_min = fminf(t_min, t);
                            t_max = fmaxf(t_max, t);
                        }
                    }
            const float resultant = normal_count > 0 ? sqrtf(dot(normal_sum, normal_sum)) / normal_count : 0;
            if (normal_count < 8 || resultant < min_resultant)
                return;
            coherent[i] = 1;
            float c1 = t_min, c2 = t_max;
            int keep_group = -1;
            if (detect_bimodal) {
                for (int iteration = 0; iteration < 3; ++iteration) {
                    float sums[2] = {0, 0}, counts[2] = {0, 0};
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                                if (cell < 0)
                                    continue;
                                const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                                for (int j = 0; j < selected; ++j) {
                                    const int offset = available > selected ? (j * available) / selected : j, id = sorted_indices[begin + offset];
                                    float3 q, qn;
                                    float t;
                                    if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                        continue;
                                    const int group = consolidation_group(t, c1, c2);
                                    sums[group] += t;
                                    counts[group] += 1;
                                }
                            }
                    if (counts[0] > 0)
                        c1 = sums[0] / counts[0];
                    if (counts[1] > 0)
                        c2 = sums[1] / counts[1];
                }
                float count0 = 0, count1 = 0;
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                            if (cell < 0)
                                continue;
                            const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                            for (int j = 0; j < selected; ++j) {
                                const int offset = available > selected ? (j * available) / selected : j, id = sorted_indices[begin + offset];
                                float3 q, qn;
                                float t;
                                if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                    continue;
                                if (consolidation_group(t, c1, c2) == 0)
                                    count0 += 1;
                                else
                                    count1 += 1;
                            }
                        }
                if (fabsf(c1 - c2) > separation_fraction * ranges[i] && count0 >= .15f * normal_count && count1 >= .15f * normal_count) {
                    bimodal[i] = 1;
                    keep_group = fabsf(c1) <= fabsf(c2) ? 0 : 1;
                }
            }
            float3 mean_sum = make_float3(0, 0, 0);
            float mean_weight = 0, unused_covariance[6]{};
            consolidation_accumulate<false>(points, normals, unique_keys, starts, sorted_indices, unique_count, p, n0, origin, cell_side,
                                            radii[i], make_float3(0, 0, 0), make_float3(0, 0, 0), c1, c2, keep_group, false, 1, cell_bound,
                                            mean_sum, mean_weight, unused_covariance);
            if (!(mean_weight > 0) || !isfinite(mean_weight))
                return;
            const float3 mean = mul(mean_sum, 1.f / mean_weight);
            float3 unused_sum = make_float3(0, 0, 0);
            float covariance_weight = 0, covariance[6]{};
            consolidation_accumulate<true>(points, normals, unique_keys, starts, sorted_indices, unique_count, p, n0, origin, cell_side,
                                           radii[i], mean, make_float3(0, 0, 0), c1, c2, keep_group, false, 1, cell_bound,
                                           unused_sum, covariance_weight, covariance);
            float3 fitted = consolidation_smallest_eigen(covariance);
            if (dot(fitted, fitted) < .5f)
                return;
            float3 fit_mean = mean;
            for (int round = 0; round < 3; ++round) {
                const float scale = fmaxf(scale_radius_fraction * radii[i], scale_range_fraction * ranges[i]);
                float3 robust_sum = make_float3(0, 0, 0);
                float robust_weight = 0, unused_robust_covariance[6]{};
                consolidation_accumulate<false>(points, normals, unique_keys, starts, sorted_indices, unique_count, p, n0, origin, cell_side,
                                                radii[i], fit_mean, fitted, c1, c2, keep_group, true, scale, cell_bound,
                                                robust_sum, robust_weight, unused_robust_covariance);
                if (!(robust_weight > 0) || !isfinite(robust_weight))
                    return;
                fit_mean = mul(robust_sum, 1.f / robust_weight);
                float3 unused_final_sum = make_float3(0, 0, 0);
                float final_weight = 0, robust_covariance[6]{};
                consolidation_accumulate<true>(points, normals, unique_keys, starts, sorted_indices, unique_count, p, n0, origin, cell_side,
                                               radii[i], fit_mean, fitted, c1, c2, keep_group, true, scale, cell_bound,
                                               unused_final_sum, final_weight, robust_covariance);
                fitted = consolidation_smallest_eigen(robust_covariance);
                if (dot(fitted, n0) < 0)
                    fitted = mul(fitted, -1.f);
            }
            const float delta = dot(sub(fit_mean, p), fitted);
            if (!isfinite(delta) || !isfinite(fitted.x) || !isfinite(fitted.y) || !isfinite(fitted.z))
                return;
            output_points[3 * i] = p.x + delta * fitted.x;
            output_points[3 * i + 1] = p.y + delta * fitted.y;
            output_points[3 * i + 2] = p.z + delta * fitted.z;
            output_normals[3 * i] = fitted.x;
            output_normals[3 * i + 1] = fitted.y;
            output_normals[3 * i + 2] = fitted.z;
            displacement[i] = fabsf(delta);
            moved[i] = 1;
        }
        __global__ void consolidation_planar_sharpen_kernel(const float* points, const float* normals, size_t count,
                                                            const float* ranges, const float* radii,
                                                            const int64_t* unique_keys, const int* starts,
                                                            const int* sorted_indices, int unique_count,
                                                            float3 origin, float cell_side, unsigned cell_bound,
                                                            float min_resultant, float scale_radius_fraction,
                                                            float scale_range_fraction, const uint8_t* coherent,
                                                            const uint8_t* bimodal, float* output_points,
                                                            float* output_normals, uint8_t* moved,
                                                            float* displacement) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 input_normal = make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
            output_points[3 * i] = p.x;
            output_points[3 * i + 1] = p.y;
            output_points[3 * i + 2] = p.z;
            output_normals[3 * i] = input_normal.x;
            output_normals[3 * i + 1] = input_normal.y;
            output_normals[3 * i + 2] = input_normal.z;
            if (!coherent[i] || bimodal[i])
                return;
            const float3 n0 = normalize_consolidation(input_normal);
            if (dot(n0, n0) < .5f || !(radii[i] > 0) || !isfinite(ranges[i]))
                return;
            const int cx = int(floorf((p.x - origin.x) / cell_side));
            const int cy = int(floorf((p.y - origin.y) / cell_side));
            const int cz = int(floorf((p.z - origin.z) / cell_side));
            const float radius_squared = radii[i] * radii[i];
            const float sigma_squared = fmaxf(.25f * radius_squared, 1e-20f);
            float3 normal_sum = make_float3(0, 0, 0);
            float3 mean_sum = make_float3(0, 0, 0);
            float mean_weight = 0;
            float normal_count = 0;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            float3 q, qn;
                            float t;
                            if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                continue;
                            normal_sum = add(normal_sum, qn);
                            normal_count += 1;
                            const float3 q_minus_p = sub(q, p);
                            const float weight = expf(-.5f * dot(q_minus_p, q_minus_p) / sigma_squared);
                            if (weight > 0 && isfinite(weight)) {
                                mean_sum = add(mean_sum, mul(q, weight));
                                mean_weight += weight;
                            }
                        }
                    }
            const float resultant = normal_count > 0 ? sqrtf(dot(normal_sum, normal_sum)) / normal_count : 0;
            if (normal_count < 8 || resultant < min_resultant || !(mean_weight > 0) || !isfinite(mean_weight))
                return;
            float3 fit_mean = mul(mean_sum, 1.f / mean_weight);
            float3 fitted = normalize_consolidation(normal_sum);
            if (dot(fitted, fitted) < .5f)
                return;
            if (dot(fitted, n0) < 0)
                fitted = mul(fitted, -1.f);
            const float scale = fmaxf(scale_radius_fraction * radii[i], scale_range_fraction * ranges[i]);
            for (int round = 0; round < 3; ++round) {
                float3 robust_sum = make_float3(0, 0, 0);
                float robust_weight = 0, unused_cov[6]{};
                consolidation_accumulate<false>(points, normals, unique_keys, starts, sorted_indices, unique_count,
                                                p, n0, origin, cell_side, radii[i], fit_mean, fitted, 0, 0, -1, true,
                                                scale, cell_bound, robust_sum, robust_weight, unused_cov);
                if (!(robust_weight > 0) || !isfinite(robust_weight))
                    return;
                fit_mean = mul(robust_sum, 1.f / robust_weight);
                float3 unused_sum = make_float3(0, 0, 0);
                float final_weight = 0, robust_cov[6]{};
                consolidation_accumulate<true>(points, normals, unique_keys, starts, sorted_indices, unique_count,
                                               p, n0, origin, cell_side, radii[i], fit_mean, fitted, 0, 0, -1, true,
                                               scale, cell_bound, unused_sum, final_weight, robust_cov);
                fitted = consolidation_smallest_eigen(robust_cov);
                if (dot(fitted, fitted) < .5f)
                    return;
                if (dot(fitted, n0) < 0)
                    fitted = mul(fitted, -1.f);
            }
            const float delta = dot(sub(fit_mean, p), fitted);
            if (!isfinite(delta) || fabsf(delta) > radii[i] ||
                !isfinite(fitted.x) || !isfinite(fitted.y) || !isfinite(fitted.z))
                return;
            output_points[3 * i] = p.x + delta * fitted.x;
            output_points[3 * i + 1] = p.y + delta * fitted.y;
            output_points[3 * i + 2] = p.z + delta * fitted.z;
            output_normals[3 * i] = fitted.x;
            output_normals[3 * i + 1] = fitted.y;
            output_normals[3 * i + 2] = fitted.z;
            displacement[i] += fabsf(delta);
            moved[i] = 1;
        }
        constexpr int kConsolidationCountBins = 1024;
        __device__ void consolidation_tangent_basis(float3 n, float3& u, float3& v) {
            const float3 ref = fabsf(n.y) > .9f ? make_float3(1.f, 0.f, 0.f) : make_float3(0.f, 1.f, 0.f);
            u = normalize_consolidation(cross(n, ref));
            v = normalize_consolidation(cross(n, u));
        }
        __global__ void consolidation_mark_kernel(const float* points, const float* normals, size_t count, const float* ranges,
                                                  const float* radii, const int64_t* unique_keys, const int* starts,
                                                  const int* sorted_indices, int unique_count, float3 origin, float cell_side,
                                                  float separation_fraction, unsigned cell_bound, float minor_share_limit,
                                                  float overlap_limit, int* neighbor_counts, uint8_t* minor_drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            neighbor_counts[i] = 0;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 n0 = normalize_consolidation(make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]));
            if (dot(n0, n0) < .5f || !(radii[i] > 0) || !isfinite(ranges[i]))
                return;
            const int cx = int(floorf((p.x - origin.x) / cell_side));
            const int cy = int(floorf((p.y - origin.y) / cell_side));
            const int cz = int(floorf((p.z - origin.z) / cell_side));
            const float radius_squared = radii[i] * radii[i];
            int spatial_count = 0;
            float3 normal_sum = make_float3(0, 0, 0);
            float normal_count = 0;
            float t_min = 1e30f, t_max = -1e30f;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            const float3 q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
                            const float3 d = sub(q, p);
                            if (dot(d, d) <= radius_squared)
                                spatial_count += 1;
                        }
                    }
            neighbor_counts[i] = spatial_count;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            float3 q, qn;
                            float t;
                            if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                continue;
                            normal_sum = add(normal_sum, qn);
                            normal_count += 1;
                            t_min = fminf(t_min, t);
                            t_max = fmaxf(t_max, t);
                        }
                    }
            const float resultant = normal_count > 0 ? sqrtf(dot(normal_sum, normal_sum)) / normal_count : 0;
            if (normal_count < 8 || resultant < .9f)
                return;
            float c1 = t_min, c2 = t_max;
            for (int iteration = 0; iteration < 3; ++iteration) {
                float sums[2] = {0, 0}, counts[2] = {0, 0};
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                            if (cell < 0)
                                continue;
                            const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                            for (int j = 0; j < selected; ++j) {
                                const int offset = available > selected ? (j * available) / selected : j;
                                const int id = sorted_indices[begin + offset];
                                float3 q, qn;
                                float t;
                                if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                    continue;
                                const int group = consolidation_group(t, c1, c2);
                                sums[group] += t;
                                counts[group] += 1;
                            }
                        }
                if (counts[0] > 0)
                    c1 = sums[0] / counts[0];
                if (counts[1] > 0)
                    c2 = sums[1] / counts[1];
            }
            float count0 = 0, count1 = 0;
            float3 nsum0 = make_float3(0, 0, 0), nsum1 = make_float3(0, 0, 0);
            float u_min = 1e30f, v_min = 1e30f, u_max = -1e30f, v_max = -1e30f;
            float3 u, v;
            consolidation_tangent_basis(n0, u, v);
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            float3 q, qn;
                            float t;
                            if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                continue;
                            if (consolidation_group(t, c1, c2) == 0) {
                                count0 += 1;
                                nsum0 = add(nsum0, qn);
                            } else {
                                count1 += 1;
                                nsum1 = add(nsum1, qn);
                            }
                            const float3 d = sub(q, p);
                            const float tu = dot(d, u), tv = dot(d, v);
                            u_min = fminf(u_min, tu);
                            u_max = fmaxf(u_max, tu);
                            v_min = fminf(v_min, tv);
                            v_max = fmaxf(v_max, tv);
                        }
                    }
            if (!(fabsf(c1 - c2) > separation_fraction * ranges[i] && count0 >= .15f * normal_count && count1 >= .15f * normal_count))
                return;
            const float minor_share = fminf(count0, count1) / fmaxf(count0 + count1, 1.f);
            if (!(minor_share < minor_share_limit))
                return;
            const float3 nmode0 = normalize_consolidation(nsum0), nmode1 = normalize_consolidation(nsum1);
            if (dot(nmode0, nmode1) < .9f)
                return;
            const float span_u = fmaxf(u_max - u_min, 1e-6f), span_v = fmaxf(v_max - v_min, 1e-6f);
            unsigned occ0 = 0, occ1 = 0;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            float3 q, qn;
                            float t;
                            if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                continue;
                            const float3 d = sub(q, p);
                            int bu = int(floorf((dot(d, u) - u_min) / span_u * 4.f));
                            int bv = int(floorf((dot(d, v) - v_min) / span_v * 4.f));
                            bu = max(0, min(3, bu));
                            bv = max(0, min(3, bv));
                            const unsigned bit = 1u << (bu * 4 + bv);
                            if (consolidation_group(t, c1, c2) == 0)
                                occ0 |= bit;
                            else
                                occ1 |= bit;
                        }
                    }
            const int shared = __popc(occ0 & occ1), nocc0 = __popc(occ0), nocc1 = __popc(occ1);
            const float overlap = float(shared) / float(max(1, min(nocc0, nocc1)));
            if (overlap < overlap_limit)
                return;
            const int minor_group = count0 <= count1 ? 0 : 1;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            float3 q, qn;
                            float t;
                            if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                                continue;
                            if (consolidation_group(t, c1, c2) == minor_group)
                                minor_drop[id] = 1;
                        }
                    }
            if (consolidation_group(0.f, c1, c2) == minor_group)
                minor_drop[i] = 1;
        }
        __global__ void consolidation_count_histogram_kernel(const int* counts, size_t count, uint32_t* hist) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            int bin = counts[i];
            if (bin < 0)
                bin = 0;
            if (bin >= kConsolidationCountBins)
                bin = kConsolidationCountBins - 1;
            atomicAdd(hist + bin, 1u);
        }
        __global__ void consolidation_free_space_kernel(const float* points, const float* normals, size_t count,
                                                        const float* ranges, const float* radii, const int* neighbor_counts,
                                                        const int* camera_ids, const float* cameras, const int64_t* unique_keys,
                                                        const int* starts, const int* sorted_indices, int unique_count,
                                                        float3 origin, float cell_side, unsigned cell_bound, int sparse_threshold,
                                                        unsigned ray_steps, float scene_span, uint8_t* free_drop, uint32_t* candidate_count) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            free_drop[i] = 0;
            if (neighbor_counts[i] > sparse_threshold || camera_ids[i] < 0 || !(radii[i] > 0) || !isfinite(ranges[i]))
                return;
            atomicAdd(candidate_count, 1u);
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 n0 = normalize_consolidation(make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]));
            if (dot(n0, n0) < .5f)
                return;
            const int cid = camera_ids[i];
            const float3 camera = make_float3(cameras[3 * cid], cameras[3 * cid + 1], cameras[3 * cid + 2]);
            const float3 ray = normalize_consolidation(sub(p, camera));
            if (dot(ray, ray) < .5f)
                return;
            const float cam_dist = ranges[i];
            const float margin = fmaxf(.5f * radii[i], .02f * ranges[i]);
            const float max_d2 = 2.25f * radii[i] * radii[i];
            const int cx = int(floorf((p.x - origin.x) / cell_side));
            const int cy = int(floorf((p.y - origin.y) / cell_side));
            const int cz = int(floorf((p.z - origin.z) / cell_side));
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            if (id == int(i) || neighbor_counts[id] <= sparse_threshold)
                                continue;
                            const float3 q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
                            const float3 delta = sub(q, p);
                            if (dot(delta, delta) > max_d2)
                                continue;
                            const float3 qn = normalize_consolidation(make_float3(normals[3 * id], normals[3 * id + 1], normals[3 * id + 2]));
                            if (dot(qn, qn) < .5f || dot(n0, qn) <= .8f)
                                continue;
                            const float3 rel = sub(q, camera);
                            const float depth = dot(rel, ray);
                            const float3 perp = sub(rel, mul(ray, depth));
                            if (depth > cam_dist + margin && sqrtf(dot(perp, perp)) <= margin) {
                                free_drop[i] = 1;
                                return;
                            }
                        }
                    }
            (void)ray_steps;
            (void)scene_span;
        }
        __global__ void consolidation_keep_kernel(const uint8_t* minor, const uint8_t* free_space, const uint8_t* see_through,
                                                  const uint8_t* tube, size_t count, int* keep) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                keep[i] = (minor[i] | free_space[i] | see_through[i] | tube[i]) ? 0 : 1;
        }
        struct CarveCamera {
            float rotation[9], center[3], fx, fy, cx, cy;
            int width, height;
        };
        __device__ float3 carve_world_to_camera(const CarveCamera& v, float3 p) {
            const auto* r = v.rotation;
            return make_float3(r[0] * p.x + r[1] * p.y + r[2] * p.z, r[3] * p.x + r[4] * p.y + r[5] * p.z,
                               r[6] * p.x + r[7] * p.y + r[8] * p.z);
        }
        __global__ void carving_subsample_kernel(const float* points, const float* normals, const int* camera_ids, size_t count,
                                                 int stride, float* out_points, float* out_normals, int* out_ids) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t src = i * size_t(stride);
            if (src >= count)
                return;
            for (int a = 0; a < 3; ++a) {
                out_points[3 * i + a] = points[3 * src + a];
                out_normals[3 * i + a] = normals[3 * src + a];
            }
            out_ids[i] = camera_ids[src];
        }
        __device__ bool carve_depth_edge(const float* depth, int width, int height, int x, int y, float z, int window,
                                         float relative) {
            const int pixel = y * width + x;
            const float limit = relative * z;
            return window < 1 || x < window || y < window || x >= width - window || y >= height - window ||
                   fabsf(depth[pixel - window] - z) > limit || fabsf(depth[pixel + window] - z) > limit ||
                   fabsf(depth[pixel - window * width] - z) > limit || fabsf(depth[pixel + window * width] - z) > limit;
        }
        __global__ void carving_visibility_kernel(const float* points, const float* normals, const float* ranges, size_t count,
                                                  const CarveCamera* cameras, const unsigned long long* depth_ptrs, int n_cameras,
                                                  float max_range_multiple, float median_range, float support_band,
                                                  float see_through_margin, float grazing_cosine, int depth_edge_px,
                                                  float depth_edge_relative, int incidence_margin, uint32_t* through_margin,
                                                  uint32_t* support) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 n = normalize_consolidation(make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]));
            const float nearest = ranges[i];
            const float max_dist = fmaxf(max_range_multiple * nearest, 2.f * median_range);
            const float max_dist2 = max_dist * max_dist;
            unsigned margin = 0, agree = 0;
            for (int v = 0; v < n_cameras; ++v) {
                const CarveCamera cam = cameras[v];
                const float3 delta = sub(p, make_float3(cam.center[0], cam.center[1], cam.center[2]));
                if (dot(delta, delta) > max_dist2)
                    continue;
                const float3 pc = carve_world_to_camera(cam, delta);
                if (!(pc.z > 0) || !isfinite(pc.z))
                    continue;
                const float u = cam.fx * pc.x / pc.z + cam.cx;
                const float vv = cam.fy * pc.y / pc.z + cam.cy;
                const int x = int(floorf(u + .5f)), y = int(floorf(vv + .5f));
                if (x < 2 || y < 2 || x >= cam.width - 2 || y >= cam.height - 2)
                    continue;
                const float* depth = reinterpret_cast<const float*>(depth_ptrs[v]);
                const float z_view = depth[y * cam.width + x];
                if (!(z_view > 0) || !isfinite(z_view) ||
                    carve_depth_edge(depth, cam.width, cam.height, x, y, z_view, 2, depth_edge_relative))
                    continue;
                const float band = support_band * pc.z;
                const float base_margin = see_through_margin * pc.z;
                if (fabsf(z_view - pc.z) <= band) {
                    ++agree;
                    continue;
                }
                if (!(z_view > pc.z + base_margin))
                    continue;
                const float3 ray = normalize_consolidation(delta);
                const float cosine = fabsf(dot(n, ray));
                if (grazing_cosine > 0 && cosine < grazing_cosine)
                    continue;
                if (carve_depth_edge(depth, cam.width, cam.height, x, y, z_view, depth_edge_px, depth_edge_relative))
                    continue;
                const float factor =
                    incidence_margin ? 1.f / fmaxf(cosine, fmaxf(grazing_cosine, 1e-3f)) : 1.f;
                if (z_view > pc.z + base_margin * factor)
                    ++margin;
            }
            if (margin)
                atomicAdd(through_margin + i, margin);
            if (agree)
                atomicAdd(support + i, agree);
        }
        __global__ void carving_dense_kernel(const float* points, const float* normals, const float* radii, size_t count,
                                             const int64_t* unique_keys, const int* starts, const int* sorted_indices,
                                             int unique_count, float3 origin, float cell_side, unsigned cell_bound,
                                             int dense_neighbors, float dense_dot, uint8_t* dense, uint32_t* dense_count,
                                             int count_cap) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            if (dense)
                dense[i] = 0;
            if (dense_count)
                dense_count[i] = 0;
            const int limit = dense_count && count_cap > 0 ? count_cap : dense_neighbors;
            if (limit <= 0 || !(radii[i] > 0))
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 n0 = normalize_consolidation(make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]));
            if (dot(n0, n0) < .5f)
                return;
            const int cx = int(floorf((p.x - origin.x) / cell_side));
            const int cy = int(floorf((p.y - origin.y) / cell_side));
            const int cz = int(floorf((p.z - origin.z) / cell_side));
            const float radius_squared = radii[i] * radii[i];
            int coherent = 0;
            for (int dz = -1; dz <= 1 && coherent < limit; ++dz)
                for (int dy = -1; dy <= 1 && coherent < limit; ++dy)
                    for (int dx = -1; dx <= 1 && coherent < limit; ++dx) {
                        const int cell =
                            consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz), unique_keys, unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = starts[cell], available = starts[cell + 1] - begin, selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected && coherent < limit; ++j) {
                            const int offset = available > selected ? (j * available) / selected : j;
                            const int id = sorted_indices[begin + offset];
                            if (id == int(i))
                                continue;
                            const float3 q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
                            const float3 d = sub(q, p);
                            if (dot(d, d) > radius_squared)
                                continue;
                            const float3 qn =
                                normalize_consolidation(make_float3(normals[3 * id], normals[3 * id + 1], normals[3 * id + 2]));
                            if (dot(qn, qn) < .5f || fabsf(dot(n0, qn)) < dense_dot)
                                continue;
                            ++coherent;
                        }
                    }
            if (dense)
                dense[i] = dense_neighbors > 0 && coherent >= dense_neighbors ? 1 : 0;
        }
        __global__ void carving_apply_dense_kernel(const uint8_t* drop_margin, const uint8_t* dense, size_t count, uint8_t* drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                drop[i] = (drop_margin[i] && !dense[i]) ? 1 : 0;
        }
        __global__ void carving_decide_kernel(const uint32_t* see_through, const uint32_t* support, size_t count, int min_see_through,
                                              float ratio, uint8_t* drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const unsigned through = see_through[i], agree = support[i];
            drop[i] = (through >= unsigned(min_see_through) && float(through) >= ratio * float(agree)) ? 1 : 0;
        }
        __global__ void carving_tube_kernel(const float* points, size_t count, const float* cameras, int camera_count, float radius,
                                            float max_segment, uint8_t* drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            drop[i] = 0;
            if (!(radius > 0) || camera_count <= 0)
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float radius2 = radius * radius;
            const float max_segment2 = max_segment > 0 ? max_segment * max_segment : 0;
            for (int s = 0; s < camera_count; ++s) {
                const float3 a = make_float3(cameras[3 * s], cameras[3 * s + 1], cameras[3 * s + 2]);
                const float3 d = sub(p, a);
                if (dot(d, d) <= radius2) {
                    drop[i] = 1;
                    return;
                }
            }
            if (camera_count == 1)
                return;
            for (int s = 0; s < camera_count - 1; ++s) {
                const float3 a = make_float3(cameras[3 * s], cameras[3 * s + 1], cameras[3 * s + 2]);
                const float3 b = make_float3(cameras[3 * s + 3], cameras[3 * s + 4], cameras[3 * s + 5]);
                const float3 ab = sub(b, a);
                const float ab2 = dot(ab, ab);
                if (!(ab2 > 0) || (max_segment2 > 0 && ab2 > max_segment2))
                    continue;
                const float3 ap = sub(p, a);
                const float t = fminf(1.f, fmaxf(0.f, dot(ap, ab) / ab2));
                const float3 d = sub(ap, mul(ab, t));
                if (dot(d, d) <= radius2) {
                    drop[i] = 1;
                    return;
                }
            }
        }
        __global__ void consolidation_compact_kernel(const float* points, const float* normals, const float* colors,
                                                     const float* ranges, const float* radii, const int* keep, const int* offsets,
                                                     size_t count, float* out_points, float* out_normals, float* out_colors,
                                                     float* out_ranges, float* out_radii) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count || keep[i] == 0)
                return;
            const int j = offsets[i];
            for (int a = 0; a < 3; ++a) {
                out_points[3 * j + a] = points[3 * i + a];
                out_normals[3 * j + a] = normals[3 * i + a];
                out_colors[3 * j + a] = colors[3 * i + a];
            }
            out_ranges[j] = ranges[i];
            out_radii[j] = radii[i];
        }

        struct CarvingGeometry {
            float height = 0;
            bool height_valid = false;
            float clearance = 0;
            glm::vec3 up{0, 0, 0};
            const char* up_source = "none";
        };

        CarvingGeometry estimate_carving_geometry(std::span<const glm::vec3> cameras, const float* points, const float* normals,
                                                  const int* camera_ids, size_t samples, float median_range, float scene_span,
                                                  glm::vec3 up_hint) {
            CarvingGeometry out;
            const float lo = scene_span * .02f, hi = scene_span * .25f;
            auto clamp_height = [&](float value) {
                if (!std::isfinite(value) || value <= 0)
                    value = 2.f * median_range;
                return std::clamp(value, lo, hi);
            };
            const bool hint_valid = std::isfinite(up_hint.x) && std::isfinite(up_hint.y) && std::isfinite(up_hint.z) &&
                                    glm::length(up_hint) > 1e-6f;
            Eigen::Vector3f up = Eigen::Vector3f::Zero();
            if (hint_valid) {
                up = Eigen::Vector3f(up_hint.x, up_hint.y, up_hint.z).normalized();
                out.up_source = "gravity";
            } else if (cameras.size() >= 3) {
                Eigen::Vector3f mean = Eigen::Vector3f::Zero();
                for (const auto& camera : cameras)
                    mean += Eigen::Vector3f(camera.x, camera.y, camera.z);
                mean /= float(cameras.size());
                Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
                for (const auto& camera : cameras) {
                    const Eigen::Vector3f delta = Eigen::Vector3f(camera.x, camera.y, camera.z) - mean;
                    covariance += delta * delta.transpose();
                }
                covariance /= float(std::max<size_t>(1, cameras.size() - 1));
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
                if (solver.info() != Eigen::Success) {
                    out.height = clamp_height(2.f * median_range);
                    return out;
                }
                up = solver.eigenvectors().col(0);
                out.up_source = "pca";
            } else {
                out.height = clamp_height(2.f * median_range);
                return out;
            }
            if (samples < 50 || !points || !normals || !camera_ids) {
                out.up = glm::vec3(up.x(), up.y(), up.z());
                out.height = clamp_height(2.f * median_range);
                return out;
            }
            if (!hint_valid) {
                size_t below_positive = 0, below_negative = 0;
                const float side = .05f * median_range;
                for (size_t i = 0; i < samples; ++i) {
                    const Eigen::Vector3f normal(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
                    const float length = normal.norm();
                    if (!(length > 1e-6f) || std::abs(normal.dot(up) / length) <= .94f)
                        continue;
                    const int camera_id = camera_ids[i];
                    if (camera_id < 0 || size_t(camera_id) >= cameras.size())
                        continue;
                    const auto& camera = cameras[size_t(camera_id)];
                    const Eigen::Vector3f point(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
                    const float rel = (point - Eigen::Vector3f(camera.x, camera.y, camera.z)).dot(up);
                    if (rel >= -side)
                        continue;
                    if (normal.dot(up) > 0)
                        ++below_positive;
                    else
                        ++below_negative;
                }
                if (below_negative > below_positive)
                    up = -up;
            }
            out.up = glm::vec3(up.x(), up.y(), up.z());
            std::vector<float> positive, negative, all;
            positive.reserve(samples / 4);
            negative.reserve(samples / 4);
            all.reserve(samples / 8);
            const float side = .05f * median_range;
            for (size_t i = 0; i < samples; ++i) {
                const Eigen::Vector3f normal(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
                const float length = normal.norm();
                if (!(length > 1e-6f) || std::abs(normal.dot(up) / length) <= .94f)
                    continue;
                const int camera_id = camera_ids[i];
                if (camera_id < 0 || size_t(camera_id) >= cameras.size())
                    continue;
                const auto& camera = cameras[size_t(camera_id)];
                const Eigen::Vector3f point(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
                const float rel = (point - Eigen::Vector3f(camera.x, camera.y, camera.z)).dot(up);
                all.push_back(rel);
                if (rel > side)
                    positive.push_back(rel);
                else if (rel < -side)
                    negative.push_back(rel);
            }
            auto median = [](std::vector<float> values) {
                if (values.empty())
                    return 0.f;
                const size_t middle = values.size() / 2;
                std::nth_element(values.begin(), values.begin() + middle, values.end());
                return values[middle];
            };
            float height = 0;
            out.height_valid = positive.size() >= 50 && negative.size() >= 50 &&
                               std::min(positive.size(), negative.size()) * 10 >=
                                   std::max(positive.size(), negative.size());
            if (out.height_valid)
                height = std::abs(median(positive) - median(negative));
            else if (all.size() >= 50) {
                std::sort(all.begin(), all.end());
                height = std::abs(all[size_t(.95 * double(all.size() - 1))] - all[size_t(.05 * double(all.size() - 1))]);
            } else
                height = 2.f * median_range;
            if (height > 4.f * median_range)
                height = 2.f * median_range;
            out.height = clamp_height(height);

            std::vector<std::vector<float>> facing(cameras.size());
            for (size_t i = 0; i < samples; ++i) {
                const int camera_id = camera_ids[i];
                if (camera_id < 0 || size_t(camera_id) >= cameras.size())
                    continue;
                const Eigen::Vector3f normal(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
                const float nlen = normal.norm();
                if (!(nlen > 1e-6f))
                    continue;
                const auto& camera = cameras[size_t(camera_id)];
                const Eigen::Vector3f delta = Eigen::Vector3f(points[3 * i], points[3 * i + 1], points[3 * i + 2]) -
                                              Eigen::Vector3f(camera.x, camera.y, camera.z);
                const float dist = delta.norm();
                if (!(dist > 1e-6f))
                    continue;
                if (std::abs(normal.dot(delta) / (nlen * dist)) < .3f)
                    continue;
                facing[size_t(camera_id)].push_back(dist);
            }
            std::vector<float> per_camera;
            per_camera.reserve(cameras.size());
            for (auto& dists : facing) {
                if (dists.size() < 8)
                    continue;
                const size_t index = std::min(dists.size() - 1, size_t(.05 * double(dists.size() - 1)));
                std::nth_element(dists.begin(), dists.begin() + index, dists.end());
                per_camera.push_back(dists[index]);
            }
            if (!per_camera.empty())
                out.clearance = median(std::move(per_camera));
            return out;
        }

        Tensor carve_cpu_depth(const DepthFusionInput& view) {
            const size_t pixels = size_t(std::max(0, view.width)) * size_t(std::max(0, view.height));
            if (!pixels)
                return {};
            Tensor depth = view.depth;
            if (view.materialize_depth_normal) {
                auto decoded = view.materialize_depth_normal();
                depth = std::move(decoded.first);
            }
            if (!depth.is_valid() || depth.dtype() != DataType::Float32 || depth.numel() != pixels)
                return {};
            if (depth.device() != Device::CPU)
                depth = depth.to(Device::CPU);
            if (!depth.is_contiguous())
                depth = depth.contiguous();
            return depth;
        }
    } // namespace

    void consolidateDepthSurface(DepthFusionResult& result, std::span<const glm::vec3> camera_centers,
                                 float scene_span, std::stop_token stop,
                                 const SurfaceConsolidationParameters& parameters,
                                 std::span<const DepthFusionInput> views) {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        const size_t count = result.points.is_valid() ? result.points.shape()[0] : 0;
        assert(result.points.is_valid() && result.normals.is_valid() && result.colors.is_valid());
        assert(result.points.device() == Device::CUDA && result.normals.device() == Device::CUDA &&
               result.colors.device() == Device::CUDA);
        assert(result.points.dtype() == DataType::Float32 && result.normals.dtype() == DataType::Float32 && result.colors.dtype() == DataType::Float32);
        assert(result.points.ndim() == 2 && result.normals.ndim() == 2 && result.colors.ndim() == 2);
        assert(result.points.shape()[1] == 3 && result.normals.shape()[1] == 3 && result.colors.shape()[1] == 3);
        assert(result.normals.shape()[0] == count && result.colors.shape()[0] == count && count > 0);
        const bool invalid_carving =
            parameters.remove_outliers &&
            ((parameters.carve_visibility &&
              (parameters.carve_min_see_through < 1 || !(parameters.carve_see_through_ratio >= 1.f) ||
               !(parameters.carve_see_through_margin > 0) || !(parameters.carve_support_band > 0) ||
               !(parameters.carve_support_band_safety > 0) || !(parameters.carve_max_range_multiple > 0) ||
               !(parameters.carve_grazing_cosine >= 0 && parameters.carve_grazing_cosine <= 1.f) ||
               parameters.carve_depth_edge_px < 2 || !(parameters.carve_depth_edge_relative > 0) ||
               parameters.carve_dense_neighbors < 0 ||
               !(parameters.carve_dense_normal_dot > 0 && parameters.carve_dense_normal_dot <= 1.f))) ||
             parameters.tube_height_fraction < 0);
        const bool invalid_removal = parameters.remove_outliers &&
                                     (!(parameters.minor_mode_share > 0 && parameters.minor_mode_share < .5f) ||
                                      !(parameters.minor_mode_overlap > 0 && parameters.minor_mode_overlap <= 1.f) ||
                                      !(parameters.sparse_neighbor_percentile > 0 && parameters.sparse_neighbor_percentile < .5f) ||
                                      parameters.sparse_neighbor_cap < 1 || invalid_carving);
        if (camera_centers.empty() || !(parameters.radius_fraction > 0) || !(parameters.separation_fraction > 0) ||
            !(parameters.cell_percentile > 0 && parameters.cell_percentile < 1) || parameters.cell_point_bound < 8 ||
            !std::isfinite(scene_span) || scene_span <= 0 || invalid_removal)
            throw std::invalid_argument("Invalid surface consolidation settings");
        if (stop.stop_requested())
            return;
        const auto started = std::chrono::steady_clock::now();
        const auto stream = current_stream();
        home_cuda(result.points, stream);
        home_cuda(result.normals, stream);
        home_cuda(result.colors, stream);

        const size_t block_size = 256;
        size_t block_count = (count + block_size - 1) / block_size;
        auto bounds_gpu = Tensor::empty({block_count, 6}, Device::CUDA);
        home_cuda(bounds_gpu, stream);
        consolidation_bounds_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(result.points.ptr<float>(), count, bounds_gpu.ptr<float>());
        check(cudaGetLastError());
        const auto bounds_cpu = bounds_gpu.to(Device::CPU).contiguous();
        const auto* bound_values = bounds_cpu.ptr<float>();
        glm::vec3 lower(std::numeric_limits<float>::infinity()), upper(-std::numeric_limits<float>::infinity());
        for (size_t block = 0; block < block_count; ++block)
            for (int axis = 0; axis < 3; ++axis) {
                lower[axis] = std::min(lower[axis], bound_values[6 * block + axis]);
                upper[axis] = std::max(upper[axis], bound_values[6 * block + 3 + axis]);
            }
        glm::vec3 camera_lower(std::numeric_limits<float>::infinity()), camera_upper(-std::numeric_limits<float>::infinity());
        for (const auto& camera : camera_centers) {
            camera_lower = glm::min(camera_lower, camera);
            camera_upper = glm::max(camera_upper, camera);
        }
        const glm::vec3 hash_lower = glm::min(lower, camera_lower), hash_upper = glm::max(upper, camera_upper);
        const glm::vec3 extent = hash_upper - hash_lower;
        const float largest_extent = std::max({extent.x, extent.y, extent.z, scene_span * .01f});
        // The camera hash is deliberately tiny. The expanding cell search is
        // exact: its lower bound proves when every unvisited cell is farther than
        // the current candidate, and an empty hash falls back to a full scan.
        const float camera_cell_side = largest_extent / 8.f;
        const int nx = std::clamp(int(std::ceil(extent.x / camera_cell_side)) + 1, 1, 9);
        const int ny = std::clamp(int(std::ceil(extent.y / camera_cell_side)) + 1, 1, 9);
        const int nz = std::clamp(int(std::ceil(extent.z / camera_cell_side)) + 1, 1, 9);
        const float3 origin = make_float3(hash_lower.x, hash_lower.y, hash_lower.z);
        std::vector<float> camera_values(camera_centers.size() * 3);
        for (size_t i = 0; i < camera_centers.size(); ++i) {
            camera_values[3 * i] = camera_centers[i].x;
            camera_values[3 * i + 1] = camera_centers[i].y;
            camera_values[3 * i + 2] = camera_centers[i].z;
        }
        auto camera_cpu = Tensor::from_vector(camera_values, {camera_centers.size(), size_t(3)}, Device::CPU);
        auto cameras = camera_cpu.to(Device::CUDA, stream);
        home_cuda(cameras, stream);
        const int camera_count = int(camera_centers.size());
        auto camera_keys = Tensor::empty({camera_centers.size()}, Device::CUDA, DataType::Int64);
        auto camera_indices = Tensor::empty({camera_centers.size()}, Device::CUDA, DataType::Int32);
        home_cuda(camera_keys, stream);
        home_cuda(camera_indices, stream);
        const size_t camera_blocks = (camera_centers.size() + block_size - 1) / block_size;
        consolidation_camera_keys_kernel<<<unsigned(camera_blocks), unsigned(block_size), 0, stream>>>(
            cameras.ptr<float>(), camera_count, origin, camera_cell_side, camera_keys.ptr<int64_t>(), camera_indices.ptr<int>());
        check(cudaGetLastError());
        auto policy = thrust::cuda::par.on(stream);
        auto camera_key_begin = thrust::device_pointer_cast(camera_keys.ptr<int64_t>());
        auto camera_index_begin = thrust::device_pointer_cast(camera_indices.ptr<int>());
        thrust::sequence(policy, camera_index_begin, camera_index_begin + camera_centers.size());
        thrust::stable_sort_by_key(policy, camera_key_begin, camera_key_begin + camera_centers.size(), camera_index_begin);
        auto camera_unique = Tensor::empty({camera_centers.size()}, Device::CUDA, DataType::Int64);
        home_cuda(camera_unique, stream);
        check(cudaMemcpyAsync(camera_unique.data_ptr(), camera_keys.data_ptr(), camera_keys.bytes(), cudaMemcpyDeviceToDevice, stream));
        auto camera_unique_begin = thrust::device_pointer_cast(camera_unique.ptr<int64_t>());
        const auto camera_unique_end = thrust::unique(policy, camera_unique_begin, camera_unique_begin + camera_centers.size());
        const int camera_unique_count = int(camera_unique_end - camera_unique_begin);
        auto camera_starts = Tensor::empty({size_t(camera_unique_count) + 1}, Device::CUDA, DataType::Int32);
        home_cuda(camera_starts, stream);
        thrust::lower_bound(policy, camera_key_begin, camera_key_begin + camera_centers.size(), camera_unique_begin,
                            camera_unique_begin + camera_unique_count, thrust::device_pointer_cast(camera_starts.ptr<int>()));
        check(cudaMemcpyAsync(camera_starts.ptr<int>() + camera_unique_count, &camera_count, sizeof(camera_count),
                              cudaMemcpyHostToDevice, stream));
        auto ranges = Tensor::empty({count}, Device::CUDA);
        auto camera_ids = Tensor::empty({count}, Device::CUDA, DataType::Int32);
        home_cuda(ranges, stream);
        home_cuda(camera_ids, stream);
        consolidation_nearest_camera_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
            result.points.ptr<float>(), count, camera_unique.ptr<int64_t>(), camera_starts.ptr<int>(), camera_indices.ptr<int>(),
            camera_unique_count, nx, ny, nz, origin, camera_cell_side, cameras.ptr<float>(), camera_count, ranges.ptr<float>(),
            camera_ids.ptr<int>());
        check(cudaGetLastError());
        const auto ranges_cpu_tensor = ranges.to(Device::CPU).contiguous();
        std::vector<float> range_values(ranges_cpu_tensor.ptr<float>(), ranges_cpu_tensor.ptr<float>() + count);
        const std::vector<float> original_ranges = range_values;
        auto percentile = [&](double q) {
            const size_t index = std::min(count - 1, size_t(q * double(count - 1)));
            std::nth_element(range_values.begin(), range_values.begin() + index, range_values.end());
            return range_values[index];
        };
        const float median_range = percentile(.5);
        const float percentile_range = percentile(parameters.cell_percentile);
        const float cell_side = std::max(parameters.radius_fraction * percentile_range, scene_span * 1e-5f);
        auto radii = Tensor::empty({count}, Device::CUDA);
        home_cuda(radii, stream);
        consolidation_radius_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
            ranges.ptr<float>(), count, parameters.radius_fraction, cell_side, radii.ptr<float>());
        check(cudaGetLastError());

        Tensor sorted_keys, sorted_indices, unique_keys, starts;
        int unique_count = 0;
        size_t extra_bytes = bounds_gpu.bytes() + camera_cpu.bytes() + cameras.bytes() + camera_keys.bytes() +
                             camera_indices.bytes() + camera_unique.bytes() + camera_starts.bytes() + ranges.bytes() +
                             radii.bytes() + camera_ids.bytes();
        auto rebuild_point_hash = [&](size_t n) {
            block_count = (n + block_size - 1) / block_size;
            sorted_keys = Tensor::empty({n}, Device::CUDA, DataType::Int64);
            sorted_indices = Tensor::empty({n}, Device::CUDA, DataType::Int32);
            home_cuda(sorted_keys, stream);
            home_cuda(sorted_indices, stream);
            consolidation_keys_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                result.points.ptr<float>(), n, origin, cell_side, sorted_keys.ptr<int64_t>(), sorted_indices.ptr<int>());
            check(cudaGetLastError());
            auto key_begin = thrust::device_pointer_cast(sorted_keys.ptr<int64_t>());
            auto index_begin = thrust::device_pointer_cast(sorted_indices.ptr<int>());
            thrust::sequence(policy, index_begin, index_begin + n);
            thrust::stable_sort_by_key(policy, key_begin, key_begin + n, index_begin);
            unique_keys = Tensor::empty({n}, Device::CUDA, DataType::Int64);
            home_cuda(unique_keys, stream);
            check(cudaMemcpyAsync(unique_keys.data_ptr(), sorted_keys.data_ptr(), sorted_keys.bytes(), cudaMemcpyDeviceToDevice, stream));
            auto unique_begin = thrust::device_pointer_cast(unique_keys.ptr<int64_t>());
            const auto unique_end = thrust::unique(policy, unique_begin, unique_begin + n);
            unique_count = int(unique_end - unique_begin);
            starts = Tensor::empty({size_t(unique_count) + 1}, Device::CUDA, DataType::Int32);
            home_cuda(starts, stream);
            thrust::lower_bound(policy, key_begin, key_begin + n, unique_begin, unique_begin + unique_count,
                                thrust::device_pointer_cast(starts.ptr<int>()));
            const int count_as_int = int(n);
            check(cudaMemcpyAsync(starts.ptr<int>() + unique_count, &count_as_int, sizeof(count_as_int), cudaMemcpyHostToDevice, stream));
            extra_bytes += sorted_keys.bytes() + sorted_indices.bytes() + unique_keys.bytes() + starts.bytes();
        };
        rebuild_point_hash(count);

        size_t working_count = count;
        size_t minor_removed = 0, free_removed = 0, free_candidates = 0;
        size_t see_removed = 0, tube_removed = 0, carving_views = 0, carving_peak_extra = 0;
        double carving_seconds = 0, carving_tube_radius = 0, carving_height = 0, carving_clearance = 0;
        bool carving_height_valid = false;
        const char* carving_up_source = "none";
        const char* carving_tube_radius_source = "none";
        if (parameters.remove_outliers) {
            if (stop.stop_requested())
                return;
            auto neighbor_counts = Tensor::zeros({count}, Device::CUDA, DataType::Int32);
            auto minor_drop = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
            home_cuda(neighbor_counts, stream);
            home_cuda(minor_drop, stream);
            extra_bytes += neighbor_counts.bytes() + minor_drop.bytes();
            consolidation_mark_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                result.points.ptr<float>(), result.normals.ptr<float>(), count, ranges.ptr<float>(), radii.ptr<float>(),
                unique_keys.ptr<int64_t>(), starts.ptr<int>(), sorted_indices.ptr<int>(), unique_count, origin, cell_side,
                parameters.separation_fraction, parameters.cell_point_bound, parameters.minor_mode_share,
                parameters.minor_mode_overlap, neighbor_counts.ptr<int>(), minor_drop.ptr<uint8_t>());
            check(cudaGetLastError());
            auto histogram = Tensor::zeros({size_t(kConsolidationCountBins)}, Device::CUDA, DataType::UInt32);
            home_cuda(histogram, stream);
            extra_bytes += histogram.bytes();
            consolidation_count_histogram_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                neighbor_counts.ptr<int>(), count, histogram.ptr<uint32_t>());
            check(cudaGetLastError());
            const auto histogram_cpu = histogram.to(Device::CPU).contiguous();
            const auto* bins = histogram_cpu.ptr<uint32_t>();
            const size_t sparse_target = std::max<size_t>(1, size_t(parameters.sparse_neighbor_percentile * double(count)));
            size_t cumulative = 0;
            int sparse_threshold = 0;
            for (int bin = 0; bin < kConsolidationCountBins; ++bin) {
                cumulative += bins[bin];
                sparse_threshold = bin;
                if (cumulative >= sparse_target)
                    break;
            }
            if (parameters.sparse_neighbor_cap > 0)
                sparse_threshold = min(sparse_threshold, parameters.sparse_neighbor_cap);
            auto free_drop = Tensor::empty({count}, Device::CUDA, DataType::UInt8);
            auto candidate_counter = Tensor::zeros({1}, Device::CUDA, DataType::UInt32);
            home_cuda(free_drop, stream);
            home_cuda(candidate_counter, stream);
            extra_bytes += free_drop.bytes() + candidate_counter.bytes();
            consolidation_free_space_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                result.points.ptr<float>(), result.normals.ptr<float>(), count, ranges.ptr<float>(), radii.ptr<float>(),
                neighbor_counts.ptr<int>(), camera_ids.ptr<int>(), cameras.ptr<float>(), unique_keys.ptr<int64_t>(),
                starts.ptr<int>(), sorted_indices.ptr<int>(), unique_count, origin, cell_side, parameters.cell_point_bound,
                sparse_threshold, parameters.free_space_ray_steps, scene_span, free_drop.ptr<uint8_t>(),
                candidate_counter.ptr<uint32_t>());
            check(cudaGetLastError());
            auto see_drop = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
            auto tube_drop = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
            home_cuda(see_drop, stream);
            home_cuda(tube_drop, stream);
            extra_bytes += see_drop.bytes() + tube_drop.bytes();
            const auto carve_started = std::chrono::steady_clock::now();
            size_t carving_extra = see_drop.bytes() + tube_drop.bytes();
            const bool run_carving = parameters.carve_visibility || parameters.tube_height_fraction > 0;
            if (run_carving) {
                const int stride = int(std::max<size_t>(1, count / 250000));
                const size_t samples = (count + size_t(stride) - 1) / size_t(stride);
                auto sample_points = Tensor::empty({samples, 3}, Device::CUDA);
                auto sample_normals = Tensor::empty({samples, 3}, Device::CUDA);
                auto sample_ids = Tensor::empty({samples}, Device::CUDA, DataType::Int32);
                home_cuda(sample_points, stream);
                home_cuda(sample_normals, stream);
                home_cuda(sample_ids, stream);
                const size_t sample_blocks = (samples + block_size - 1) / block_size;
                carving_subsample_kernel<<<unsigned(sample_blocks), unsigned(block_size), 0, stream>>>(
                    result.points.ptr<float>(), result.normals.ptr<float>(), camera_ids.ptr<int>(), count, stride,
                    sample_points.ptr<float>(), sample_normals.ptr<float>(), sample_ids.ptr<int>());
                check(cudaGetLastError());
                const auto sample_points_cpu = sample_points.to(Device::CPU).contiguous();
                const auto sample_normals_cpu = sample_normals.to(Device::CPU).contiguous();
                const auto sample_ids_cpu = sample_ids.to(Device::CPU).contiguous();
                carving_extra += sample_points.bytes() + sample_normals.bytes() + sample_ids.bytes();
                extra_bytes += sample_points.bytes() + sample_normals.bytes() + sample_ids.bytes();
                const auto geometry = estimate_carving_geometry(
                    camera_centers, sample_points_cpu.ptr<float>(), sample_normals_cpu.ptr<float>(), sample_ids_cpu.ptr<int>(),
                    samples, median_range, scene_span, parameters.up_hint);
                carving_up_source = geometry.up_source;
                carving_height = double(geometry.height);
                carving_height_valid = geometry.height_valid;
                carving_clearance = double(geometry.clearance);
                if (parameters.tube_height_fraction > 0) {
                    const double height_radius = double(parameters.tube_height_fraction) * carving_height;
                    if (geometry.height_valid && height_radius > 0) {
                        carving_tube_radius = height_radius;
                        carving_tube_radius_source = "height";
                        if (geometry.clearance > 0 && double(geometry.clearance) < carving_tube_radius) {
                            carving_tube_radius = double(geometry.clearance);
                            carving_tube_radius_source = "clearance";
                        }
                    } else if (geometry.clearance > 0) {
                        carving_tube_radius = .4 * double(geometry.clearance);
                        carving_tube_radius_source = "clearance";
                    }
                }
                if (carving_tube_radius > 0) {
                    const float max_segment = geometry.height_valid ? 1.5f * float(carving_height) : 0.f;
                    carving_tube_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                        result.points.ptr<float>(), count, cameras.ptr<float>(), camera_count, float(carving_tube_radius),
                        max_segment, tube_drop.ptr<uint8_t>());
                    check(cudaGetLastError());
                }
            }
            Tensor through_margin, support_count, dense;
            if (parameters.carve_visibility && !views.empty()) {
                through_margin = Tensor::zeros({count}, Device::CUDA, DataType::UInt32);
                support_count = Tensor::zeros({count}, Device::CUDA, DataType::UInt32);
                for (auto* tensor : {&through_margin, &support_count})
                    home_cuda(*tensor, stream);
                extra_bytes += through_margin.bytes() + support_count.bytes();
                carving_extra += through_margin.bytes() + support_count.bytes();
                const float margin = std::max(parameters.carve_see_through_margin,
                                              parameters.carve_support_band * parameters.carve_support_band_safety);
                constexpr size_t depth_budget = 512ull << 20;
                size_t begin = 0;
                while (begin < views.size() && !stop.stop_requested()) {
                    size_t batch_bytes = 0;
                    std::vector<Tensor> gpu_depths;
                    std::vector<CarveCamera> batch_cameras;
                    std::vector<unsigned long long> depth_ptrs;
                    std::vector<Tensor> cpu_keep;
                    while (begin + gpu_depths.size() < views.size()) {
                        const auto& view = views[begin + gpu_depths.size()];
                        const size_t pixels = size_t(std::max(0, view.width)) * size_t(std::max(0, view.height));
                        const size_t view_bytes = pixels * sizeof(float);
                        if (pixels == 0) {
                            cpu_keep.emplace_back();
                            gpu_depths.emplace_back();
                            continue;
                        }
                        if (!gpu_depths.empty() && batch_bytes + view_bytes > depth_budget)
                            break;
                        Tensor cpu_depth = carve_cpu_depth(view);
                        if (!cpu_depth.is_valid()) {
                            cpu_keep.emplace_back();
                            gpu_depths.emplace_back();
                            continue;
                        }
                        cpu_keep.push_back(cpu_depth);
                        Tensor gpu_depth = cpu_depth.to(Device::CUDA, stream);
                        home_cuda(gpu_depth, stream);
                        CarveCamera camera{};
                        for (int a = 0; a < 3; ++a) {
                            camera.center[a] = view.center[a];
                            for (int b = 0; b < 3; ++b)
                                camera.rotation[3 * a + b] = view.rotation[a][b];
                        }
                        camera.fx = view.fx;
                        camera.fy = view.fy;
                        camera.cx = view.cx;
                        camera.cy = view.cy;
                        camera.width = view.width;
                        camera.height = view.height;
                        depth_ptrs.push_back(reinterpret_cast<unsigned long long>(gpu_depth.ptr<float>()));
                        batch_cameras.push_back(camera);
                        gpu_depths.push_back(std::move(gpu_depth));
                        batch_bytes += view_bytes;
                    }
                    const size_t consumed = gpu_depths.size();
                    if (consumed == 0)
                        break;
                    begin += consumed;
                    if (batch_cameras.empty())
                        continue;
                    carving_views += batch_cameras.size();
                    auto camera_cpu = Tensor::empty({batch_cameras.size() * sizeof(CarveCamera)}, Device::CPU, DataType::UInt8);
                    std::memcpy(camera_cpu.ptr<uint8_t>(), batch_cameras.data(), batch_cameras.size() * sizeof(CarveCamera));
                    auto camera_gpu = camera_cpu.to(Device::CUDA, stream);
                    home_cuda(camera_gpu, stream);
                    auto ptr_cpu = Tensor::empty({depth_ptrs.size()}, Device::CPU, DataType::Int64);
                    std::memcpy(ptr_cpu.ptr<int64_t>(), depth_ptrs.data(), depth_ptrs.size() * sizeof(unsigned long long));
                    auto ptr_gpu = ptr_cpu.to(Device::CUDA, stream);
                    home_cuda(ptr_gpu, stream);
                    extra_bytes += camera_cpu.bytes() + camera_gpu.bytes() + ptr_cpu.bytes() + ptr_gpu.bytes() + batch_bytes;
                    carving_extra =
                        std::max(carving_extra, see_drop.bytes() + tube_drop.bytes() + through_margin.bytes() +
                                                    support_count.bytes() + camera_gpu.bytes() + ptr_gpu.bytes() + batch_bytes);
                    carving_visibility_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                        result.points.ptr<float>(), result.normals.ptr<float>(), ranges.ptr<float>(), count,
                        reinterpret_cast<const CarveCamera*>(camera_gpu.data_ptr()),
                        reinterpret_cast<const unsigned long long*>(ptr_gpu.ptr<int64_t>()), int(batch_cameras.size()),
                        parameters.carve_max_range_multiple, median_range, parameters.carve_support_band, margin,
                        parameters.carve_grazing_cosine, parameters.carve_depth_edge_px, parameters.carve_depth_edge_relative,
                        parameters.carve_incidence_margin ? 1 : 0, through_margin.ptr<uint32_t>(), support_count.ptr<uint32_t>());
                    check(cudaGetLastError());
                    check(cudaStreamSynchronize(stream));
                }
                if (!stop.stop_requested()) {
                    auto drop_margin = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
                    home_cuda(drop_margin, stream);
                    extra_bytes += drop_margin.bytes();
                    carving_extra += drop_margin.bytes();
                    carving_decide_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                        through_margin.ptr<uint32_t>(), support_count.ptr<uint32_t>(), count, parameters.carve_min_see_through,
                        parameters.carve_see_through_ratio, drop_margin.ptr<uint8_t>());
                    check(cudaGetLastError());
                    if (parameters.carve_dense_neighbors > 0) {
                        dense = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
                        home_cuda(dense, stream);
                        extra_bytes += dense.bytes();
                        carving_extra += dense.bytes();
                        carving_dense_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                            result.points.ptr<float>(), result.normals.ptr<float>(), radii.ptr<float>(), count,
                            unique_keys.ptr<int64_t>(), starts.ptr<int>(), sorted_indices.ptr<int>(), unique_count, origin,
                            cell_side, parameters.cell_point_bound, parameters.carve_dense_neighbors,
                            parameters.carve_dense_normal_dot, dense.ptr<uint8_t>(), nullptr, 0);
                        check(cudaGetLastError());
                        carving_apply_dense_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                            drop_margin.ptr<uint8_t>(), dense.ptr<uint8_t>(), count, see_drop.ptr<uint8_t>());
                        check(cudaGetLastError());
                    } else {
                        check(cudaMemcpyAsync(see_drop.data_ptr(), drop_margin.data_ptr(), see_drop.bytes(),
                                              cudaMemcpyDeviceToDevice, stream));
                    }
                    check(cudaStreamSynchronize(stream));
                }
            }
            carving_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - carve_started).count();
            carving_peak_extra = carving_extra;
            auto keep = Tensor::empty({count}, Device::CUDA, DataType::Int32);
            home_cuda(keep, stream);
            extra_bytes += keep.bytes();
            consolidation_keep_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                minor_drop.ptr<uint8_t>(), free_drop.ptr<uint8_t>(), see_drop.ptr<uint8_t>(), tube_drop.ptr<uint8_t>(), count,
                keep.ptr<int>());
            check(cudaGetLastError());
            auto offsets = Tensor::empty({count}, Device::CUDA, DataType::Int32);
            home_cuda(offsets, stream);
            extra_bytes += offsets.bytes();
            thrust::exclusive_scan(policy, thrust::device_pointer_cast(keep.ptr<int>()),
                                   thrust::device_pointer_cast(keep.ptr<int>()) + count,
                                   thrust::device_pointer_cast(offsets.ptr<int>()));
            int last_keep = 0, last_offset = 0;
            check(cudaMemcpyAsync(&last_keep, keep.ptr<int>() + (count - 1), sizeof(last_keep), cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(&last_offset, offsets.ptr<int>() + (count - 1), sizeof(last_offset), cudaMemcpyDeviceToHost, stream));
            unsigned candidates = 0;
            check(cudaMemcpyAsync(&candidates, candidate_counter.ptr<uint32_t>(), sizeof(candidates),
                                  cudaMemcpyDeviceToHost, stream));
            minor_removed = size_t(thrust::count(policy, thrust::device_pointer_cast(minor_drop.ptr<uint8_t>()),
                                                 thrust::device_pointer_cast(minor_drop.ptr<uint8_t>()) + count, uint8_t(1)));
            free_removed = size_t(thrust::count(policy, thrust::device_pointer_cast(free_drop.ptr<uint8_t>()),
                                                thrust::device_pointer_cast(free_drop.ptr<uint8_t>()) + count, uint8_t(1)));
            see_removed = size_t(thrust::count(policy, thrust::device_pointer_cast(see_drop.ptr<uint8_t>()),
                                               thrust::device_pointer_cast(see_drop.ptr<uint8_t>()) + count, uint8_t(1)));
            tube_removed = size_t(thrust::count(policy, thrust::device_pointer_cast(tube_drop.ptr<uint8_t>()),
                                                thrust::device_pointer_cast(tube_drop.ptr<uint8_t>()) + count, uint8_t(1)));
            check(cudaStreamSynchronize(stream));
            free_candidates = size_t(candidates);
            working_count = size_t(last_offset + last_keep);
            if (working_count == 0)
                throw std::runtime_error("Surface consolidation removed every point");
            if (working_count != count) {
                auto compact_points = Tensor::empty({working_count, 3}, Device::CUDA);
                auto compact_normals = Tensor::empty({working_count, 3}, Device::CUDA);
                auto compact_colors = Tensor::empty({working_count, 3}, Device::CUDA);
                auto compact_ranges = Tensor::empty({working_count}, Device::CUDA);
                auto compact_radii = Tensor::empty({working_count}, Device::CUDA);
                for (auto* tensor : {&compact_points, &compact_normals, &compact_colors, &compact_ranges, &compact_radii})
                    home_cuda(*tensor, stream);
                extra_bytes += compact_points.bytes() + compact_normals.bytes() + compact_colors.bytes() + compact_ranges.bytes() +
                               compact_radii.bytes();
                consolidation_compact_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                    result.points.ptr<float>(), result.normals.ptr<float>(), result.colors.ptr<float>(), ranges.ptr<float>(),
                    radii.ptr<float>(), keep.ptr<int>(), offsets.ptr<int>(), count, compact_points.ptr<float>(),
                    compact_normals.ptr<float>(), compact_colors.ptr<float>(), compact_ranges.ptr<float>(), compact_radii.ptr<float>());
                check(cudaGetLastError());
                check(cudaStreamSynchronize(stream));
                result.points = std::move(compact_points);
                result.normals = std::move(compact_normals);
                result.colors = std::move(compact_colors);
                ranges = std::move(compact_ranges);
                radii = std::move(compact_radii);
                home_cuda(result.points, stream);
                home_cuda(result.normals, stream);
                home_cuda(result.colors, stream);
                home_cuda(ranges, stream);
                home_cuda(radii, stream);
                assert(result.points.ndim() == 2 && result.normals.ndim() == 2 && result.colors.ndim() == 2);
                assert(result.points.shape()[0] == working_count && result.normals.shape()[0] == working_count &&
                       result.colors.shape()[0] == working_count);
                assert(result.points.shape()[1] == 3 && result.normals.shape()[1] == 3 && result.colors.shape()[1] == 3);
                rebuild_point_hash(working_count);
            }
        }
        if (stop.stop_requested())
            return;

        auto output_points = Tensor::empty({working_count, 3}, Device::CUDA);
        auto output_normals = Tensor::empty({working_count, 3}, Device::CUDA);
        auto moved = Tensor::empty({working_count}, Device::CUDA, DataType::UInt8);
        auto coherent = Tensor::empty({working_count}, Device::CUDA, DataType::UInt8);
        auto bimodal = Tensor::empty({working_count}, Device::CUDA, DataType::UInt8);
        auto displacement = Tensor::empty({working_count}, Device::CUDA);
        for (auto* tensor : {&output_points, &output_normals, &moved, &coherent, &bimodal, &displacement})
            home_cuda(*tensor, stream);
        extra_bytes += output_points.bytes() + output_normals.bytes() + moved.bytes() + coherent.bytes() + bimodal.bytes() +
                       displacement.bytes();
        const size_t working_blocks = (working_count + block_size - 1) / block_size;
        consolidation_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
            result.points.ptr<float>(), result.normals.ptr<float>(), working_count, ranges.ptr<float>(), radii.ptr<float>(),
            unique_keys.ptr<int64_t>(), starts.ptr<int>(), sorted_indices.ptr<int>(), unique_count, origin, cell_side,
            parameters.separation_fraction, parameters.cell_point_bound, .9f, .08f, .008f, true,
            output_points.ptr<float>(), output_normals.ptr<float>(),
            moved.ptr<uint8_t>(), coherent.ptr<uint8_t>(), bimodal.ptr<uint8_t>(), displacement.ptr<float>());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        // Second bimodal-safe planar-sharpening pass for high-coherence flat walls/floors (resultant >= 0.94):
        // collapses multi-view depth scatter into razor-thin near-2D surfels without touching edges/clutter/bimodal sheets.
        if (!stop.stop_requested()) {
            const bool reuse_compacted = working_count != count;
            Tensor pass2_points, pass2_normals;
            float* dst_points = nullptr;
            float* dst_normals = nullptr;
            if (reuse_compacted) {
                dst_points = result.points.ptr<float>();
                dst_normals = result.normals.ptr<float>();
            } else {
                pass2_points = Tensor::empty({working_count, 3}, Device::CUDA);
                pass2_normals = Tensor::empty({working_count, 3}, Device::CUDA);
                home_cuda(pass2_points, stream);
                home_cuda(pass2_normals, stream);
                extra_bytes += pass2_points.bytes() + pass2_normals.bytes();
                dst_points = pass2_points.ptr<float>();
                dst_normals = pass2_normals.ptr<float>();
            }
            consolidation_planar_sharpen_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
                output_points.ptr<float>(), output_normals.ptr<float>(), working_count, ranges.ptr<float>(),
                radii.ptr<float>(), unique_keys.ptr<int64_t>(), starts.ptr<int>(), sorted_indices.ptr<int>(),
                unique_count, origin, cell_side, parameters.cell_point_bound, .94f, .035f, .0035f,
                coherent.ptr<uint8_t>(), bimodal.ptr<uint8_t>(), dst_points, dst_normals,
                moved.ptr<uint8_t>(), displacement.ptr<float>());
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            if (reuse_compacted) {
                std::swap(output_points, result.points);
                std::swap(output_normals, result.normals);
            } else {
                output_points = std::move(pass2_points);
                output_normals = std::move(pass2_normals);
            }
        }
        const auto moved_cpu = moved.to(Device::CPU).contiguous();
        const auto coherent_cpu = coherent.to(Device::CPU).contiguous();
        const auto bimodal_cpu = bimodal.to(Device::CPU).contiguous();
        const auto* moved_values = moved_cpu.ptr<uint8_t>();
        const auto* coherent_values = coherent_cpu.ptr<uint8_t>();
        const auto* bimodal_values = bimodal_cpu.ptr<uint8_t>();
        SurfaceConsolidationDiagnostics diagnostics;
        diagnostics.enabled = true;
        diagnostics.points = working_count;
        diagnostics.minor_mode_removed = minor_removed;
        diagnostics.free_space_removed = free_removed;
        diagnostics.free_space_candidates = free_candidates;
        diagnostics.carving_see_through_removed = see_removed;
        diagnostics.carving_tube_removed = tube_removed;
        diagnostics.carving_seconds = carving_seconds;
        diagnostics.carving_peak_extra_bytes = carving_peak_extra;
        diagnostics.carving_tube_radius = carving_tube_radius;
        diagnostics.carving_height = carving_height;
        diagnostics.carving_height_valid = carving_height_valid;
        diagnostics.carving_clearance = carving_clearance;
        diagnostics.carving_views = carving_views;
        diagnostics.carving_up_source = carving_up_source;
        diagnostics.carving_tube_radius_source = carving_tube_radius_source;
        diagnostics.median_radius = double(parameters.radius_fraction * median_range);
        diagnostics.radius_percentile = double(percentile_range * parameters.radius_fraction);
        diagnostics.cell_side = cell_side;
        diagnostics.peak_extra_bytes = extra_bytes;
        for (size_t i = 0; i < working_count; ++i) {
            diagnostics.points_moved += moved_values[i] != 0;
            diagnostics.coherent_points += coherent_values[i] != 0;
            diagnostics.bimodal_points += bimodal_values[i] != 0;
        }
        for (size_t i = 0; i < count; ++i)
            diagnostics.clamped_radii += parameters.radius_fraction * original_ranges[i] > cell_side;
        diagnostics.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        result.points = std::move(output_points);
        result.normals = std::move(output_normals);
        result.output_count = int(working_count);
        assert(result.points.shape()[0] == result.normals.shape()[0] && result.points.shape()[0] == result.colors.shape()[0]);
        assert(result.points.shape()[1] == 3 && result.normals.shape()[1] == 3 && result.colors.shape()[1] == 3);
        result.surface_consolidation = diagnostics;
    }

    DepthFusionAccumulator DepthFusionAccumulator::forkForUpdate() const {
        DepthFusionAccumulator result;
        result.voxel_size_ = voxel_size_;
        result.scene_span_ = scene_span_;
        result.consistency_ = consistency_;
        result.hash_memory_budget_bytes_ = hash_memory_budget_bytes_;
        if (contribution_cache_) {
            result.contribution_cache_ = std::make_shared<DepthFusionContributionCache>(*contribution_cache_);
            for (auto& [id, entry] : result.contribution_cache_->entries)
                entry = std::make_shared<DepthFusionContributionCache::Entry>(*entry);
        }
        return result;
    }
    size_t DepthFusionAccumulator::cachedContributionBytes() const {
        return contribution_cache_ ? contribution_cache_->bytes : 0;
    }
    DepthFusionAccumulator::DepthFusionAccumulator(const DepthFusionConsistency& consistency)
        : consistency_(consistency) {}
    void DepthFusionAccumulator::releaseHashStorage() {
        keys_ = {};
        values_ = {};
        counts_ = {};
        view_cameras_ = {};
        n_view_cameras_ = 0;
        capacity_ = 0;
        ready_ = false;
        last_count_[0] = last_count_[1] = last_count_[2] = 0;
        last_degenerate_normals_ = 0;
    }
    void DepthFusionAccumulator::clearContributionCache() {
        if (contribution_cache_)
            contribution_cache_->clear();
    }
    void DepthFusionAccumulator::clear() {
        releaseHashStorage();
        contribution_cache_.reset();
        reused_source_views_ = 0;
        recomputed_source_views_ = 0;
        last_supported_pixels_.clear();
        supported_pixels_by_keyframe_.clear();
        voxel_size_ = 0;
        scene_span_ = 0;
        fused_views_ = 0;
        map_version = 0;
        last_failure_ = FailureReason::None;
        last_failed_capacity_ = 0;
        allocation_attempts_ = 0;
        beginStepDiagnostics();
    }
    DepthFusionAccumulator::ReserveOutcome DepthFusionAccumulator::reserve_voxels(
        size_t needed, size_t occupied, bool allow_tight_fit, bool& reclaimed,
        const std::function<void()>& reclaim_caches) {
        if (capacity_ && needed <= capacity_ / 2) {
            last_failure_ = FailureReason::None;
            last_failed_capacity_ = 0;
            return ReserveOutcome::Ready;
        }
        const auto stream = current_stream();
        // If the hash currently holds no entries (e.g., right after reset), drop
        // the old buffers before allocating so peak VRAM does not hold both copies.
        if (capacity_ && occupied == 0) {
            check(cudaStreamSynchronize(stream));
            keys_ = {};
            values_ = {};
            capacity_ = 0;
        }
        constexpr size_t kMaxAddressableCapacity = size_t{1} << 30;
        size_t next = capacity_ ? capacity_ : initial_capacity;
        bool hit_addressable_limit = false;
        while (needed > next / 2) {
            if (next >= kMaxAddressableCapacity) {
                hit_addressable_limit = true;
                break;
            }
            next *= 2;
        }
        if (hit_addressable_limit && capacity_ >= kMaxAddressableCapacity) {
            if (allow_tight_fit && occupied <= (capacity_ / 8) * 5) {
                last_failure_ = FailureReason::None;
                last_failed_capacity_ = 0;
                return ReserveOutcome::Ready;
            }
            last_failure_ = FailureReason::AddressableLimitExceeded;
            last_failed_capacity_ = kMaxAddressableCapacity;
            return ReserveOutcome::AddressableLimitExceeded;
        }
        const auto try_reclaim = [&]() {
            if (reclaimed)
                return;
            reclaimed = true;
            check(cudaStreamSynchronize(stream));
            if (reclaim_caches)
                reclaim_caches();
            if (contribution_cache_)
                contribution_cache_->clear();
            core::Tensor::trim_memory_pool();
        };
        const auto fits_budget = [&](size_t target_capacity) -> bool {
            if (target_capacity > std::numeric_limits<size_t>::max() / kHashSlotBytes)
                return false;
            const size_t new_bytes = target_capacity * kHashSlotBytes;
            if (hash_memory_budget_bytes_ > 0) {
                if (capacity_ > std::numeric_limits<size_t>::max() - target_capacity)
                    return false;
                const size_t peak_slots = capacity_ + target_capacity;
                if (peak_slots > std::numeric_limits<size_t>::max() / kHashSlotBytes ||
                    peak_slots * kHashSlotBytes > hash_memory_budget_bytes_)
                    return false;
            }
            size_t available = 0, total = 0;
            check(cudaMemGetInfo(&available, &total));
            return new_bytes <= available - available / 10;
        };
        const size_t min_grow_capacity = capacity_ ? capacity_ * 2 : initial_capacity;
        const auto can_stay_in_current = [&](int attempt) -> bool {
            return allow_tight_fit && attempt == 0 && capacity_ > 0 && occupied <= (capacity_ / 8) * 5;
        };
        for (int attempt = 0;; ++attempt) {
            if (!fits_budget(next)) {
                try_reclaim();
                if (!fits_budget(next)) {
                    if (allow_tight_fit && attempt == 0) {
                        while (next > min_grow_capacity && !fits_budget(next))
                            next /= 2;
                    }
                    if (!fits_budget(next)) {
                        if (can_stay_in_current(attempt)) {
                            last_failure_ = FailureReason::None;
                            last_failed_capacity_ = 0;
                            return ReserveOutcome::Ready;
                        }
                        last_failure_ = FailureReason::InsufficientMemory;
                        last_failed_capacity_ = next;
                        return ReserveOutcome::InsufficientMemory;
                    }
                }
            }
            Tensor new_keys, new_values;
            bool allocated = false;
            while (!allocated) {
                try {
                    new_keys = Tensor::empty({next}, Device::CUDA, DataType::Int64);
                    new_values = Tensor::empty({next, 10}, Device::CUDA);
                    allocated = true;
                } catch (const core::MemoryAllocationError&) {
                    new_keys = {};
                    new_values = {};
                    (void)cudaGetLastError();
                    if (!reclaimed) {
                        try_reclaim();
                        continue;
                    }
                    if (allow_tight_fit && attempt == 0 && next > min_grow_capacity) {
                        next /= 2;
                        continue;
                    }
                    if (can_stay_in_current(attempt)) {
                        last_failure_ = FailureReason::None;
                        last_failed_capacity_ = 0;
                        return ReserveOutcome::Ready;
                    }
                    last_failure_ = FailureReason::InsufficientMemory;
                    last_failed_capacity_ = next;
                    return ReserveOutcome::InsufficientMemory;
                }
            }
            home_cuda(new_keys, stream);
            home_cuda(new_values, stream);
            check(cudaMemsetAsync(new_keys.data_ptr(), 255, new_keys.bytes(), stream));
            check(cudaMemsetAsync(new_values.data_ptr(), 0, new_values.bytes(), stream));
            ++allocation_attempts_;
            int failed = 0;
            if (capacity_) {
                auto errors = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                home_cuda(errors, stream);
                core::prepare_inputs_for_stream({&keys_, &values_}, stream);
                rehash_kernel<<<(capacity_ + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const unsigned long long*>(keys_.ptr<int64_t>()), values_.ptr<float>(), unsigned(capacity_),
                    reinterpret_cast<unsigned long long*>(new_keys.ptr<int64_t>()), new_values.ptr<float>(), unsigned(next), errors.ptr<int>());
                check(cudaGetLastError());
                check(cudaMemcpyAsync(&failed, errors.data_ptr(), sizeof(failed), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
            }
            if (!failed) {
                keys_ = std::move(new_keys);
                values_ = std::move(new_values);
                capacity_ = next;
                last_failure_ = FailureReason::None;
                last_failed_capacity_ = 0;
                return ReserveOutcome::Ready;
            }
            if (next >= kMaxAddressableCapacity) {
                last_failure_ = FailureReason::AddressableLimitExceeded;
                last_failed_capacity_ = next;
                return ReserveOutcome::AddressableLimitExceeded;
            }
            next *= 2;
        }
    }
    bool DepthFusionAccumulator::prepare(float scene_span) {
        if (!std::isfinite(scene_span) || scene_span <= 0)
            throw std::runtime_error("Invalid depth fusion views");
        const auto stream = current_stream();
        if (!counts_.is_valid()) {
            counts_ = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
            home_cuda(counts_, stream);
        }
        scene_span_ = scene_span;
        if (!(voxel_size_ > 0))
            voxel_size_ = scene_span / kInitialResolutionDiv;
        ready_ = true;
        return true;
    }
    bool DepthFusionAccumulator::fuse_range(std::span<const DepthFusionInput> views, size_t begin, size_t count,
                                            std::stop_token stop, const std::function<void(size_t)>& progress, bool reset_hash) {
        if (count == 0)
            return true;
        if (begin > views.size() || count > views.size() - begin)
            throw std::runtime_error("Depth fusion range exceeds view list");
        last_failure_ = FailureReason::None;
        last_failed_capacity_ = 0;
        std::vector<View> host;
        fill_host(host, views, scene_span_);
        const FusionChecks checks{consistency_.surface_policy};
        const auto stream = current_stream();
        core::prepare_inputs_for_stream({&counts_}, stream);
        home_cuda(counts_, stream);
        auto supported = Tensor::zeros({host.size()}, Device::CUDA, DataType::Int64);
        home_cuda(supported, stream);
        auto support_histogram = Tensor::zeros({7}, Device::CUDA, DataType::Int64);
        home_cuda(support_histogram, stream);
        size_t raw_displacement_capacity = 0;
        for (size_t i = begin; i < begin + count; ++i)
            raw_displacement_capacity += size_t(std::max(0, (views[i].width - 3) / 2)) *
                                         size_t(std::max(0, (views[i].height - 3) / 2));
        const unsigned displacement_stride =
            raw_displacement_capacity > kMaxConsensusDisplacementSamples
                ? static_cast<unsigned>((raw_displacement_capacity + kMaxConsensusDisplacementSamples - 1) /
                                        kMaxConsensusDisplacementSamples)
                : 1u;
        const size_t displacement_capacity =
            displacement_stride <= 1u
                ? raw_displacement_capacity
                : std::min<size_t>(kMaxConsensusDisplacementSamples,
                                   (raw_displacement_capacity + displacement_stride - 1) / displacement_stride);
        auto consensus_displacements = Tensor::empty({std::max<size_t>(size_t{1}, displacement_capacity)}, Device::CUDA);
        auto displacement_count = Tensor::zeros({1}, Device::CUDA, DataType::Int64);
        home_cuda(consensus_displacements, stream);
        home_cuda(displacement_count, stream);
        last_supported_pixels_.clear();
        if (reset_hash)
            beginStepDiagnostics();
        reused_source_views_ = 0;
        recomputed_source_views_ = 0;
        n_view_cameras_ = int(host.size());
        auto cpu_cameras = Tensor::empty({host.size() * sizeof(ViewCamera)}, Device::CPU, DataType::UInt8);
        auto* cameras_host = reinterpret_cast<ViewCamera*>(cpu_cameras.data_ptr());
        for (size_t i = 0; i < host.size(); ++i) {
            std::memcpy(cameras_host[i].rotation, host[i].rotation, sizeof(cameras_host[i].rotation));
            std::memcpy(cameras_host[i].center, host[i].center, sizeof(cameras_host[i].center));
            cameras_host[i].fx = host[i].fx;
            cameras_host[i].fy = host[i].fy;
            cameras_host[i].cx = host[i].cx;
            cameras_host[i].cy = host[i].cy;
            cameras_host[i].width = host[i].width;
            cameras_host[i].height = host[i].height;
        }
        view_cameras_ = cpu_cameras.to(Device::CUDA, stream);
        home_cuda(view_cameras_, stream);
        if (reset_hash) {
            if (capacity_) {
                check(cudaMemsetAsync(keys_.data_ptr(), 255, keys_.bytes(), stream));
                check(cudaMemsetAsync(values_.data_ptr(), 0, values_.bytes(), stream));
            }
            check(cudaMemsetAsync(counts_.data_ptr(), 0, counts_.bytes(), stream));
            last_count_[0] = last_count_[1] = last_count_[2] = 0;
            last_degenerate_normals_ = 0;
        } else
            check(cudaMemsetAsync(counts_.ptr<int>() + 1, 0, sizeof(int), stream));
        // Predictions remain on the CPU. Only a small set of source views and
        // their verification neighbors is resident during streaming fusion.
        struct Resident {
            Tensor depth, normal, rgb, confidence;
            size_t bytes = 0;
            size_t used = 0;
        };
        std::map<size_t, Resident> resident;
        size_t resident_bytes = 0;
        size_t clock = 0;
        const auto reclaim_caches = [&]() {
            resident.clear();
            resident_bytes = 0;
        };
        const auto view_sample_pixels = [&](size_t i) -> size_t {
            return size_t(std::max(0, (views[i].width - 3) / 2)) *
                   size_t(std::max(0, (views[i].height - 3) / 2));
        };
        for (size_t batch = begin; batch < begin + count;) {
            if (stop.stop_requested()) {
                check(cudaStreamSynchronize(stream));
                return false;
            }
            size_t end = batch;
            size_t possible = 0;
            while (end < begin + count && (end - batch) < kMaxBatchViews) {
                const size_t view_pixels = view_sample_pixels(end);
                if (end > batch && possible + view_pixels > kMaxBatchWorstCasePixels)
                    break;
                possible += view_pixels;
                ++end;
            }
            const size_t occupied = size_t(std::max(0, last_count_[2]));
            bool reclaimed_for_batch = false;
            for (;;) {
                const bool single_view = (end - batch) <= 1;
                const auto outcome =
                    reserve_voxels(occupied + possible, occupied, single_view, reclaimed_for_batch, reclaim_caches);
                if (outcome == ReserveOutcome::Ready)
                    break;
                if (outcome == ReserveOutcome::InsufficientMemory && !single_view) {
                    end = batch + (end - batch) / 2;
                    possible = 0;
                    for (size_t i = batch; i < end; ++i)
                        possible += view_sample_pixels(i);
                    continue;
                }
                return false;
            }
            std::vector<std::pair<Tensor, Tensor>> transfers;
            std::vector<std::shared_ptr<DepthFusionContributionCache::Entry>> captured_entries;
            struct TransferCompletion {
                cudaStream_t stream;
                bool pending = false;
                ~TransferCompletion() {
                    if (pending)
                        (void)cudaStreamSynchronize(stream);
                }
            } completion{stream};
            for (size_t index = batch; index < end; ++index) {
                std::shared_ptr<DepthFusionContributionCache::Entry> entry;
                bool reuse = false;
                if (contribution_cache_)
                    std::tie(entry, reuse) = contribution_cache_->acquire(views, host, index);
                if (reuse)
                    ++reused_source_views_;
                else
                    ++recomputed_source_views_;
                std::vector<size_t> indices{index};
                if (!reuse)
                    for (int n = 0; n < host[index].count; ++n)
                        indices.push_back(size_t(host[index].neighbors[n]));
                const std::set<size_t> required(indices.begin(), indices.end());
                std::vector<View> compact;
                for (size_t i : indices) {
                    if (reuse) {
                        compact.push_back(host[i]);
                        continue;
                    }
                    auto it = resident.find(i);
                    if (it == resident.end()) {
                        const size_t pixels = size_t(std::max(0, views[i].width)) * size_t(std::max(0, views[i].height));
                        const size_t incoming_bytes =
                            pixels * (sizeof(float) * 4 + 3 + (views[i].confidence.is_valid() ? sizeof(float) : 0));
                        while (resident.size() >= 32 || resident_bytes + incoming_bytes > kResidentViewByteBudget) {
                            auto oldest = resident.end();
                            for (auto candidate = resident.begin(); candidate != resident.end(); ++candidate)
                                if (!required.contains(candidate->first) &&
                                    (oldest == resident.end() || candidate->second.used < oldest->second.used))
                                    oldest = candidate;
                            if (oldest == resident.end())
                                break;
                            resident_bytes -= oldest->second.bytes;
                            resident.erase(oldest);
                        }
                        Resident r;
                        Tensor depth = views[i].depth, normal = views[i].normal;
                        if (views[i].materialize_depth_normal) {
                            auto decoded = views[i].materialize_depth_normal();
                            depth = std::move(decoded.first);
                            normal = std::move(decoded.second);
                            if (!depth.is_valid() || !normal.is_valid() || depth.device() != Device::CPU || normal.device() != Device::CPU ||
                                depth.dtype() != DataType::Float32 || normal.dtype() != DataType::Float32 ||
                                depth.numel() != pixels || normal.numel() != pixels * 3 || !depth.is_contiguous() || !normal.is_contiguous())
                                throw std::runtime_error("Invalid materialized native depth fusion payload");
                            transfers.emplace_back(depth, normal);
                        }
                        completion.pending = true;
                        r.depth = depth.to(Device::CUDA, stream);
                        r.normal = normal.to(Device::CUDA, stream);
                        Tensor rgb = views[i].rgb;
                        if (views[i].materialize_rgb) {
                            rgb = views[i].materialize_rgb();
                            if (!rgb.is_valid() || rgb.device() != Device::CPU || rgb.dtype() != DataType::UInt8 ||
                                !rgb.is_contiguous() || rgb.ndim() != 3 || rgb.shape()[0] != size_t(views[i].height) ||
                                rgb.shape()[1] != size_t(views[i].width) || rgb.shape()[2] != 3)
                                throw std::runtime_error("Invalid materialized RGB fusion payload");
                            transfers.emplace_back(rgb, Tensor{});
                        }
                        r.rgb = rgb.to(Device::CUDA, stream);
                        if (views[i].confidence.is_valid())
                            r.confidence = views[i].confidence.to(Device::CUDA, stream);
                        home_cuda(r.depth, stream);
                        home_cuda(r.normal, stream);
                        home_cuda(r.rgb, stream);
                        home_cuda(r.confidence, stream);
                        r.bytes = r.depth.bytes() + r.normal.bytes() + r.rgb.bytes() +
                                  (r.confidence.is_valid() ? r.confidence.bytes() : 0);
                        resident_bytes += r.bytes;
                        it = resident.emplace(i, std::move(r)).first;
                    }
                    auto& r = it->second;
                    r.used = ++clock;
                    if (r.confidence.is_valid())
                        core::prepare_inputs_for_stream({&r.depth, &r.normal, &r.rgb, &r.confidence}, stream);
                    else
                        core::prepare_inputs_for_stream({&r.depth, &r.normal, &r.rgb}, stream);
                    auto v = host[i];
                    v.depth = r.depth.ptr<float>();
                    v.normal = r.normal.ptr<float>();
                    v.rgb = r.rgb.ptr<uint8_t>();
                    v.confidence = r.confidence.is_valid() ? r.confidence.ptr<float>() : nullptr;
                    compact.push_back(v);
                }
                if (!reuse)
                    for (int n = 0; n < compact[0].count; ++n)
                        compact[0].neighbors[n] = n + 1;
                if (entry) {
                    core::prepare_inputs_for_stream({&entry->contributions}, stream);
                    home_cuda(entry->contributions, stream);
                    captured_entries.push_back(entry);
                }
                const auto* reusable = entry && reuse ? reinterpret_cast<const Contribution*>(entry->contributions.ptr<uint8_t>()) : nullptr;
                auto* capture = entry && !reuse ? reinterpret_cast<Contribution*>(entry->contributions.ptr<uint8_t>()) : nullptr;
                auto cpu = Tensor::empty({compact.size() * sizeof(View)}, Device::CPU, DataType::UInt8);
                std::memcpy(cpu.data_ptr(), compact.data(), cpu.bytes());
                transfers.emplace_back(std::move(cpu), Tensor{});
                completion.pending = true;
                auto& metadata = transfers.back();
                metadata.second = metadata.first.to(Device::CUDA, stream);
                auto& gpu = metadata.second;
                home_cuda(gpu, stream);
                const dim3 block(16, 8), grid((views[index].width + 31) / 32, (views[index].height + 15) / 16);
                fuse_kernel<<<grid, block, 0, stream>>>(reinterpret_cast<const View*>(gpu.ptr<uint8_t>()), int(index), 1 / voxel_size_, unsigned(capacity_),
                                                        reinterpret_cast<unsigned long long*>(keys_.ptr<int64_t>()), values_.ptr<float>(), counts_.ptr<int>(),
                                                        reinterpret_cast<unsigned long long*>(supported.ptr<int64_t>()),
                                                        reinterpret_cast<unsigned long long*>(support_histogram.ptr<int64_t>()), consensus_displacements.ptr<float>(),
                                                        reinterpret_cast<unsigned long long*>(displacement_count.ptr<int64_t>()), displacement_capacity, displacement_stride, checks, reusable, capture);
                check(cudaGetLastError());
            }
            check(cudaMemcpyAsync(last_count_, counts_.data_ptr(), sizeof(last_count_), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            completion.pending = false;
            for (auto& entry : captured_entries)
                entry->ready = true;
            if (last_count_[1]) {
                last_failure_ = FailureReason::HashOverflow;
                return false;
            }
            batch = end;
            if (progress)
                progress(end);
        }
        if (stop.stop_requested())
            return false;
        check(cudaMemsetAsync(counts_.ptr<int>(), 0, sizeof(int), stream));
        auto degenerate = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        home_cuda(degenerate, stream);
        launch_gather(values_.ptr<float>(),
                      reinterpret_cast<const ViewCamera*>(view_cameras_.ptr<uint8_t>()), n_view_cameras_,
                      unsigned(capacity_), counts_.ptr<int>(), degenerate.ptr<int>(), nullptr, nullptr, nullptr, stream);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(last_count_, counts_.data_ptr(), sizeof(last_count_), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(&last_degenerate_normals_, degenerate.data_ptr(), sizeof(last_degenerate_normals_), cudaMemcpyDeviceToHost, stream));
        std::vector<uint64_t> supported_host(host.size());
        check(cudaMemcpyAsync(supported_host.data(), supported.data_ptr(), supported.bytes(), cudaMemcpyDeviceToHost, stream));
        std::array<uint64_t, 7> support_histogram_host{};
        check(cudaMemcpyAsync(support_histogram_host.data(), support_histogram.data_ptr(), support_histogram.bytes(), cudaMemcpyDeviceToHost, stream));
        uint64_t displacement_count_host = 0;
        check(cudaMemcpyAsync(&displacement_count_host, displacement_count.data_ptr(), sizeof(displacement_count_host), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (size_t i = begin; i < begin + count; ++i)
            last_supported_pixels_.emplace_back(views[i].keyframe_id, supported_host[i]);
        last_pixels_with_zero_support_ += support_histogram_host[0];
        last_pixels_with_one_support_ += support_histogram_host[1];
        last_pixels_with_two_or_more_supports_ += support_histogram_host[2];
        last_single_support_deposited_ += support_histogram_host[3];
        last_pixels_dropped_single_support_ += support_histogram_host[kDroppedSingleSupport];
        last_pixels_dropped_three_percent_ += support_histogram_host[kDroppedThreePercent];
        last_anchor_deposits_ += support_histogram_host[kAnchorDeposit];
        if (displacement_count_host) {
            const size_t recorded =
                displacement_stride <= 1u
                    ? std::min<size_t>(displacement_count_host, displacement_capacity)
                    : std::min<size_t>((displacement_count_host + displacement_stride - 1) / displacement_stride,
                                       displacement_capacity);
            if (recorded > 0) {
                auto host_displacements = consensus_displacements.to(Device::CPU).contiguous();
                auto& values = step_consensus_displacements_;
                const float* src = host_displacements.ptr<float>();
                if (values.size() < kMaxConsensusDisplacementSamples) {
                    const size_t room = kMaxConsensusDisplacementSamples - values.size();
                    if (recorded <= room) {
                        values.insert(values.end(), src, src + recorded);
                    } else {
                        const size_t step = (recorded + room - 1) / room;
                        for (size_t i = 0; i < recorded && values.size() < kMaxConsensusDisplacementSamples; i += step)
                            values.push_back(src[i]);
                    }
                }
                if (!values.empty()) {
                    const auto percentile = [&](double q) {
                        const size_t index = std::min(values.size() - 1, size_t(q * double(values.size() - 1)));
                        std::nth_element(values.begin(), values.begin() + index, values.end());
                        return double(values[index]);
                    };
                    last_consensus_displacement_median_ = percentile(.5);
                    last_consensus_displacement_p95_ = percentile(.95);
                }
            }
        }
        return true;
    }
    DepthFusionResult DepthFusionAccumulator::rebuild(std::span<const DepthFusionInput> views, float scene_span,
                                                      std::stop_token stop, const std::function<void(size_t)>& progress) {
        const auto began = std::chrono::steady_clock::now();
        if (views.size() < 2 || !std::isfinite(scene_span) || scene_span <= 0)
            throw std::runtime_error("Invalid depth fusion views");
        DepthFusionAccumulator candidate;
        const float base_voxel = scene_span / kInitialResolutionDiv;
        if (!(voxel_size_ > 0) || (scene_span_ > 0 && scene_span < scene_span_ * 0.5f))
            candidate.voxel_size_ = base_voxel;
        else
            candidate.voxel_size_ = std::max(voxel_size_, base_voxel);
        candidate.consistency_ = consistency_;
        candidate.hash_memory_budget_bytes_ = hash_memory_budget_bytes_;
        candidate.map_version = map_version;
        if (!contribution_cache_ && std::any_of(views.begin(), views.end(),
                                                [](const auto& view) { return bool(view.contribution_identity); }))
            contribution_cache_ = std::make_shared<DepthFusionContributionCache>();
        candidate.contribution_cache_ = std::move(contribution_cache_);
        struct RestoreCache {
            std::shared_ptr<DepthFusionContributionCache>& candidate;
            std::shared_ptr<DepthFusionContributionCache>& original;
            ~RestoreCache() {
                if (!original)
                    original = std::move(candidate);
            }
        } restore_cache{candidate.contribution_cache_, contribution_cache_};
        if (candidate.contribution_cache_ && candidate.contribution_cache_.use_count() != 1)
            candidate.contribution_cache_ = std::make_shared<DepthFusionContributionCache>(*candidate.contribution_cache_);
        if (candidate.contribution_cache_)
            candidate.contribution_cache_->retain_current(views);
        candidate.prepare(scene_span);
        bool fused_ok = candidate.fuse_range(views, 0, views.size(), stop, progress, true);
        for (int retry = 0; !fused_ok && retry < kMaxRebuildRetries && !stop.stop_requested(); ++retry) {
            const auto failure = candidate.last_failure_;
            if (failure == FailureReason::InsufficientMemory &&
                candidate.capacity_ == 0 &&
                candidate.last_failed_capacity_ <= initial_capacity)
                break;
            candidate.releaseHashStorage();
            if (failure == FailureReason::InsufficientMemory) {
                candidate.clearContributionCache();
                core::Tensor::trim_memory_pool();
            }
            candidate.voxel_size_ = std::max(candidate.voxel_size_ * 1.5f, scene_span / 2500.0f);
            candidate.prepare(scene_span);
            fused_ok = candidate.fuse_range(views, 0, views.size(), stop, progress, true);
        }
        if (!fused_ok) {
            if (stop.stop_requested())
                return {};
            if (candidate.last_failure_ == FailureReason::InsufficientMemory)
                throw std::runtime_error("Insufficient GPU memory to grow the depth hash; previous surface retained");
            if (candidate.last_failure_ == FailureReason::AddressableLimitExceeded)
                throw std::runtime_error("Depth hash exceeds addressable allocation size");
            throw std::runtime_error("Depth hash insertion failed; previous surface retained");
        }
        if (candidate.last_count_[0] == 0)
            throw std::runtime_error("No surfaces passed depth and normal consistency checks");
        candidate.supported_pixels_by_keyframe_ = candidate.last_supported_pixels_;
        std::sort(candidate.supported_pixels_by_keyframe_.begin(), candidate.supported_pixels_by_keyframe_.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        candidate.fused_views_ = views.size();
        auto result = candidate.gather(stop);
        if (result.points.is_valid()) {
            if (stop.stop_requested())
                return {};
            *this = std::move(candidate);
        }
        result.rebuilt = true;
        result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return result;
    }
    bool DepthFusionAccumulator::integrate(std::span<const DepthFusionInput> views, size_t add_begin, size_t add_count,
                                           float scene_span, std::stop_token stop, const std::function<void(size_t)>& progress) {
        if (add_count == 0)
            return true;
        if (!ready_)
            prepare(scene_span);
        else
            scene_span_ = scene_span;
        allocation_attempts_ = 0;
        try {
            if (!fuse_range(views, add_begin, add_count, stop, progress, false)) {
                clear();
                return false;
            }
        } catch (...) {
            clear();
            throw;
        }
        for (const auto& sample : last_supported_pixels_) {
            auto it = std::lower_bound(supported_pixels_by_keyframe_.begin(), supported_pixels_by_keyframe_.end(), sample,
                                       [](const auto& a, const auto& b) { return a.first < b.first; });
            if (it != supported_pixels_by_keyframe_.end() && it->first == sample.first)
                it->second += sample.second;
            else
                supported_pixels_by_keyframe_.insert(it, sample);
        }
        fused_views_ += add_count;
        return true;
    }
    void DepthFusionAccumulator::beginStepDiagnostics() {
        last_pixels_with_zero_support_ = last_pixels_with_one_support_ = last_pixels_with_two_or_more_supports_ = last_single_support_deposited_ = 0;
        last_pixels_dropped_single_support_ = last_pixels_dropped_three_percent_ = last_anchor_deposits_ = 0;
        last_consensus_displacement_median_ = last_consensus_displacement_p95_ = 0;
        step_consensus_displacements_.clear();
    }
    DepthFusionResult DepthFusionAccumulator::gather(std::stop_token stop) {
        DepthFusionResult result;
        result.voxel_size = voxel_size_;
        result.fusion_voxel_size = voxel_size_;
        result.scene_span = scene_span_;
        result.hash_capacity = capacity_;
        result.fused_views = fused_views_;
        result.reused_source_views = reused_source_views_;
        result.recomputed_source_views = recomputed_source_views_;
        if (contribution_cache_) {
            result.cached_source_views = contribution_cache_->entries.size();
            result.cached_contribution_bytes = contribution_cache_->bytes;
        }
        result.overflow_voxels = last_count_[1];
        result.degenerate_normals = last_degenerate_normals_;
        result.allocation_attempts = allocation_attempts_;
        result.output_count = last_count_[0];
        result.supported_pixels_by_keyframe = supported_pixels_by_keyframe_;
        result.pixels_with_zero_support = last_pixels_with_zero_support_;
        result.pixels_with_one_support = last_pixels_with_one_support_;
        result.pixels_with_two_or_more_supports = last_pixels_with_two_or_more_supports_;
        result.consensus_displacement_median = last_consensus_displacement_median_;
        result.consensus_displacement_p95 = last_consensus_displacement_p95_;
        result.single_support_deposited = last_single_support_deposited_;
        result.pixels_dropped_single_support = last_pixels_dropped_single_support_;
        result.pixels_dropped_three_percent = last_pixels_dropped_three_percent_;
        result.anchor_deposits = last_anchor_deposits_;
        if (!ready_ || last_count_[0] <= 0 || stop.stop_requested())
            return result;
        result.points = Tensor::empty({size_t(last_count_[0]), 3}, Device::CUDA);
        result.colors = Tensor::empty({size_t(last_count_[0]), 3}, Device::CUDA);
        result.normals = Tensor::empty({size_t(last_count_[0]), 3}, Device::CUDA);
        const auto stream = current_stream();
        core::prepare_inputs_for_stream({&values_, &keys_, &counts_, &view_cameras_}, stream);
        home_cuda(values_, stream);
        home_cuda(keys_, stream);
        home_cuda(counts_, stream);
        home_cuda(view_cameras_, stream);
        home_cuda(result.points, stream);
        home_cuda(result.colors, stream);
        home_cuda(result.normals, stream);
        check(cudaMemsetAsync(counts_.ptr<int>(), 0, sizeof(int), stream));
        auto degenerate = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        home_cuda(degenerate, stream);
        launch_gather(values_.ptr<float>(),
                      reinterpret_cast<const ViewCamera*>(view_cameras_.ptr<uint8_t>()), n_view_cameras_,
                      unsigned(capacity_), counts_.ptr<int>(), degenerate.ptr<int>(), result.points.ptr<float>(),
                      result.colors.ptr<float>(), result.normals.ptr<float>(), stream);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(&last_degenerate_normals_, degenerate.data_ptr(), sizeof(last_degenerate_normals_), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        result.degenerate_normals = last_degenerate_normals_;
        return result;
    }
} // namespace lfs::slam
