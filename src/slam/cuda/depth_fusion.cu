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
#include <core/logger.hpp>
#include <core/memory_pressure.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <cstdint>
#include <cstring>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/system_error.h>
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
        constexpr float kWideParallaxCos = 0.9659258f; // 15 degrees
        struct View {
            const float* depth;
            const float* normal;
            const unsigned char* rgb;
            const float* confidence;
            const unsigned char* sky_mask;
            int width, height;
            float fx, fy, cx, cy;
            float median_depth;
            float rotation[9], center[3];
            int neighbors[8], count;
            int physical_image;
            int candidate_images;
            bool monocular;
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
            float3 up_dir;
            int have_up;
        };
        __host__ __device__ bool has_surface_guards(SurfacePolicy policy) { return policy != SurfacePolicy::Complete; }
        __host__ __device__ bool has_anchors(SurfacePolicy policy) { return policy != SurfacePolicy::Complete; }
        __host__ __device__ float surface_band(SurfacePolicy policy) {
            return policy == SurfacePolicy::Clean ? .03f : policy == SurfacePolicy::Balanced ? .045f
                                                                                             : .06f;
        }
        // True when the view measured nothing near depth z around a pixel, tolerating the pixel or two of pose
        // error that lets a ray slip past a thin pole.
        __device__ bool sees_past(const View& view, const int pixel, const float z) {
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    const int np = pixel + dy * view.width + dx;
                    if (view.confidence && view.confidence[np] < -0.5f)
                        return false;
                    const float d = view.depth[np];
                    if (d > 0 && d < z * 1.15f)
                        return false;
                }
            return true;
        }
        __host__ __device__ bool drops_single_support(SurfacePolicy policy, int neighbor_count) {
            return (policy == SurfacePolicy::Clean && neighbor_count >= 2) ||
                   (policy == SurfacePolicy::Balanced && neighbor_count >= 3);
        }
        void check(cudaError_t error) {
            if (error == cudaSuccess)
                return;
            if (error == cudaErrorMemoryAllocation) {
                throw core::MemoryAllocationError(core::AllocationFailure{
                    .domain = core::MemoryDomain::CudaDevice,
                    .operation = "slam_depth_fusion",
                    .native_error = static_cast<long long>(error),
                });
            }
            throw std::runtime_error(cudaGetErrorString(error));
        }
        bool is_allocation_exception(const std::exception& error) noexcept {
            if (dynamic_cast<const core::MemoryAllocationError*>(&error) != nullptr ||
                dynamic_cast<const std::bad_alloc*>(&error) != nullptr)
                return true;
            if (const auto* se = dynamic_cast<const thrust::system::system_error*>(&error);
                se != nullptr && se->code().value() == static_cast<int>(cudaErrorMemoryAllocation))
                return true;
            return false;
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
        __device__ bool carve_confirmed_sky(const uint8_t* sky_mask, int width, int height, int x, int y, int pad) {
            if (!sky_mask || pad < 1 || x < pad || y < pad || x >= width - pad || y >= height - pad)
                return false;
            const int half = pad > 1 ? (pad / 2) : 1;
            const int row = y * width + x;
            if (!sky_mask[row])
                return false;
            if (!sky_mask[row - half] || !sky_mask[row + half] ||
                !sky_mask[row - half * width] || !sky_mask[row + half * width])
                return false;
            return sky_mask[row - pad] && sky_mask[row + pad] &&
                   sky_mask[row - pad * width] && sky_mask[row + pad * width] &&
                   sky_mask[(y - pad) * width + (x - pad)] &&
                   sky_mask[(y - pad) * width + (x + pad)] &&
                   sky_mask[(y + pad) * width + (x - pad)] &&
                   sky_mask[(y + pad) * width + (x + pad)];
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
                const bool coarse_grid = v.width <= 720 && v.height <= 720;
                const float jump1 = .055f * z;
                const float jump2 = (coarse_grid ? .095f : .055f) * z;
                const float jump2_diag = (coarse_grid ? .115f : .07f) * z;
                if (!(z_l1 > 0) || !(z_r1 > 0) || !(z_u1 > 0) || !(z_d1 > 0) ||
                    !(z_l2 > 0) || !(z_r2 > 0) || !(z_u2 > 0) || !(z_d2 > 0) ||
                    !(z_ul2 > 0) || !(z_ur2 > 0) || !(z_dl2 > 0) || !(z_dr2 > 0) ||
                    fabsf(z_l1 - z) > jump1 || fabsf(z_r1 - z) > jump1 ||
                    fabsf(z_u1 - z) > jump1 || fabsf(z_d1 - z) > jump1 ||
                    fabsf(z_l2 - z) > jump2 || fabsf(z_r2 - z) > jump2 ||
                    fabsf(z_u2 - z) > jump2 || fabsf(z_d2 - z) > jump2 ||
                    fabsf(z_ul2 - z) > jump2_diag || fabsf(z_ur2 - z) > jump2_diag ||
                    fabsf(z_dl2 - z) > jump2_diag || fabsf(z_dr2 - z) > jump2_diag)
                    return;
                if (!coarse_grid && x >= 3 && x < v.width - 3 && y >= 3 && y < v.height - 3) {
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
                const float view_scale = (v.median_depth > 1e-4f && isfinite(v.median_depth)) ? v.median_depth : 1.f;
                const float min_far_z = 1.5f * view_scale;
                const float min_far_baseline = 0.06f * view_scale;
                const float min_far_baseline2 = min_far_baseline * min_far_baseline;
                const bool far_pixel = z >= min_far_z;
                normal = rotate(v, normal);
                const bool is_ground =
                    checks.have_up != 0 && fabsf(dot(normal, checks.up_dir)) >= 0.85f;
                // Horizontal ground/road planes are legitimately observed at grazing angles (~8.6 deg),
                // whereas non-ground surfaces at grazing view angle (< ~15-19 deg) are almost always
                // Monocular depth-bleeding cones stretched radially off foliage, poles, and wall silhouettes.
                const float min_grazing_weight =
                    checks.have_up != 0 ? (is_ground ? 0.15f : (far_pixel ? 0.28f : 0.24f)) : 0.22f;
                if (weight < min_grazing_weight)
                    return;
                // Tighten depth cliff rejection for far non-ground edges (kills radial foliage/sky ramps)
                // while scaling the 2-px tolerance on <=720px working grids so angular slope matching stays invariant.
                if (far_pixel && !is_ground) {
                    const float far_jump1 = (coarse_grid ? 0.048f : 0.032f) * z;
                    const float far_jump2 = (coarse_grid ? 0.085f : 0.032f) * z;
                    if (fabsf(z_l1 - z) > far_jump1 || fabsf(z_r1 - z) > far_jump1 ||
                        fabsf(z_u1 - z) > far_jump1 || fabsf(z_d1 - z) > far_jump1 ||
                        fabsf(z_l2 - z) > far_jump2 || fabsf(z_r2 - z) > far_jump2 ||
                        fabsf(z_u2 - z) > far_jump2 || fabsf(z_d2 - z) > far_jump2)
                        return;
                }
                if (capture)
                    capture[row].evaluated = 1;
                world = add(rotate(v, pc), read3(v.center));
                int support_count = 0, high_parallax_supports = 0, supporting_images[8], refined_support = -1;
                int see_through_count = 0, see_through_images[8];
                int photo_contra_count = 0, photo_contra_images[8];
                bool fill_blocked = false;
                bool weak_evidence = false;
                float supporting_z[8];
                float min_supporter_parallax_cos = 1.f;
                bool disagreement_rejected = false;
                bool wide_view_sees_past = false;
                const float3 from_source = sub(world, read3(v.center));
                const float from_source_len2 = dot(from_source, from_source);
                const bool source_has_conf = has_anchors(checks.surface_policy) && v.confidence != nullptr;
                const bool source_refined = source_has_conf && v.confidence[pixel] == 1.f;
                const bool source_mvs_contradicted = source_has_conf && v.confidence[pixel] < -0.5f;
                const int src_r = v.rgb[3 * pixel + 0];
                const int src_g = v.rgb[3 * pixel + 1];
                const int src_b = v.rgb[3 * pixel + 2];
                const float src_luma = 0.299f * float(src_r) + 0.587f * float(src_g) + 0.114f * float(src_b);
                const float src_sum = float(src_r + src_g + src_b) + 24.f;
                const float src_cr = float(src_r) / src_sum;
                const float src_cg = float(src_g) / src_sum;
                const float src_cb = float(src_b) / src_sum;
                // When photometric MVS ran (v.confidence != nullptr) but rejected a high-contrast pixel
                // (e.g. background surfaces smeared onto thin spoked structures), demand strict multi-view color
                // and depth agreement with zero see-through while leaving textureless surfaces intact.
                bool textured_unrefined = false;
                if (source_has_conf && !source_refined) {
                    const auto px_luma = [&](int p) {
                        return 0.299f * float(v.rgb[3 * p + 0]) + 0.587f * float(v.rgb[3 * p + 1]) +
                               0.114f * float(v.rgb[3 * p + 2]);
                    };
                    const float ll = px_luma(pixel - 1), lr = px_luma(pixel + 1);
                    const float lu = px_luma(pixel - v.width), ld = px_luma(pixel + v.width);
                    const float lmin = fminf(src_luma, fminf(fminf(ll, lr), fminf(lu, ld)));
                    const float lmax = fmaxf(src_luma, fmaxf(fmaxf(ll, lr), fmaxf(lu, ld)));
                    textured_unrefined = (lmax - lmin) >= 18.f;
                }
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
                    if (!(d > 0)) {
                        if (has_surface_guards(checks.surface_policy) &&
                            other.physical_image != v.physical_image &&
                            carve_confirmed_sky(other.sky_mask, other.width, other.height, u, w, 3)) {
                            fill_blocked = true;
                            disagreement_rejected = true;
                            bool dup_st = false;
                            for (int s = 0; s < see_through_count; ++s)
                                dup_st |= see_through_images[s] == other.physical_image;
                            if (!dup_st && see_through_count < 8)
                                see_through_images[see_through_count++] = other.physical_image;
                        }
                        continue;
                    }
                    if (!(other.depth[op - 1] > 0) || !(other.depth[op + 1] > 0) ||
                        !(other.depth[op - other.width] > 0) || !(other.depth[op + other.width] > 0) ||
                        fabsf(other.depth[op - 1] - d) > .06f * d || fabsf(other.depth[op + 1] - d) > .06f * d ||
                        fabsf(other.depth[op - other.width] - d) > .06f * d || fabsf(other.depth[op + other.width] - d) > .06f * d)
                        continue;
                    bool duplicate = other.physical_image == v.physical_image;
                    for (int n = 0; n < support_count; ++n)
                        duplicate |= supporting_images[n] == other.physical_image;
                    if (duplicate)
                        continue;
                    // Only a visible, informative check can veto fill. A
                    // nearer surface occludes this sample. A farther one is
                    // evidence of free space even at negligible parallax.
                    const bool visibility_fill = v.monocular && checks.surface_policy == SurfacePolicy::Balanced;
                    if (!visibility_fill)
                        fill_blocked = true;
                    else if (q.z > d * 1.08f)
                        continue;
                    else if (d > q.z * 1.08f)
                        fill_blocked = true;
                    // Best color match over a 3x3 window around (u, w) in the neighbor image so +-1 px
                    // pose/grid jitter on thin tubes, tires, and curbs never causes false rejections, while
                    // genuinely hallucinated background-colored foreground blobs still fail cleanly.
                    float chrom_diff = 1e9f;
                    float luma_ratio = 1e9f;
                    float luma_abs = 1e9f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int np = (w + dy) * other.width + (u + dx);
                            const int nr = other.rgb[3 * np + 0];
                            const int ng = other.rgb[3 * np + 1];
                            const int nb = other.rgb[3 * np + 2];
                            const float nl = 0.299f * float(nr) + 0.587f * float(ng) + 0.114f * float(nb);
                            const float nsum = float(nr + ng + nb) + 24.f;
                            const float cd = fabsf(src_cr - float(nr) / nsum) +
                                             fabsf(src_cg - float(ng) / nsum) +
                                             fabsf(src_cb - float(nb) / nsum);
                            const float lr = fmaxf((src_luma + 16.f) / (nl + 16.f),
                                                   (nl + 16.f) / (src_luma + 16.f));
                            const float la = fabsf(src_luma - nl);
                            if (cd < chrom_diff)
                                chrom_diff = cd;
                            if (lr < luma_ratio)
                                luma_ratio = lr;
                            if (la < luma_abs)
                                luma_abs = la;
                        }
                    }
                    // Require genuine parallax for near/mid surfaces so adjacent correlated frames cannot
                    // self-confirm, while permitting multi-view far-field background surfaces down to 0.40 deg
                    // when backed by a wide camera baseline and exposure-tolerant chromaticity agreement.
                    float parallax_cos = 1.f;
                    bool low_parallax_far = false;
                    const float3 from_other = sub(world, read3(other.center));
                    const float from_other_len2 = dot(from_other, from_other);
                    if (has_surface_guards(checks.surface_policy)) {
                        const float denom = from_source_len2 * from_other_len2;
                        if (!(denom > 1e-12f) || !isfinite(denom))
                            continue;
                        parallax_cos = dot(from_source, from_other) * rsqrtf(denom);
                        if (!isfinite(parallax_cos))
                            continue;
                        const bool low_baseline = parallax_cos > 0.9999756f ||
                                                  (parallax_cos > 0.9996573f &&
                                                   (!far_pixel || dot(sub(from_source, from_other), sub(from_source, from_other)) < min_far_baseline2));
                        if (low_baseline) {
                            weak_evidence = true;
                            if (d > q.z * 1.05f || chrom_diff > 0.26f || (luma_ratio > 2.f && luma_abs > 55.f))
                                fill_blocked = true;
                            continue;
                        }
                        fill_blocked = true;
                        if (parallax_cos > 0.9996573f) { // < 1.5 deg parallax -> far-field mode
                            if (chrom_diff > 0.22f || luma_ratio > 1.85f)
                                continue;
                            low_parallax_far = true;
                        }
                    }
                    const float see_through_ratio = far_pixel ? 1.10f : 1.08f;
                    if (d > q.z * see_through_ratio) {
                        const bool other_contradicted =
                            has_anchors(checks.surface_policy) && other.confidence && other.confidence[op] < -0.5f;
                        if (has_surface_guards(checks.surface_policy) && !other_contradicted) {
                            if (d > q.z * 1.15f) {
                                disagreement_rejected = true;
                                wide_view_sees_past |= parallax_cos < kWideParallaxCos && sees_past(other, op, q.z);
                            }
                            if (from_other_len2 > 1e-12f) {
                                const float ray_cos = fabsf(dot(normal, from_other) * rsqrtf(from_other_len2));
                                if (ray_cos >= 0.30f) {
                                    bool dup_st = false;
                                    for (int s = 0; s < see_through_count; ++s)
                                        dup_st |= see_through_images[s] == other.physical_image;
                                    if (!dup_st && see_through_count < 8)
                                        see_through_images[see_through_count++] = other.physical_image;
                                }
                            }
                        }
                        continue;
                    }
                    const float max_depth_ratio =
                        low_parallax_far ? 1.05f : (source_refined ? 1.06f : 1.08f);
                    if (q.z > d * max_depth_ratio || d > q.z * max_depth_ratio)
                        continue;
                    if (has_surface_guards(checks.surface_policy)) {
                        const float max_chrom = source_refined ? 0.28f : (textured_unrefined ? 0.14f : 0.22f);
                        const float max_luma = source_refined ? 2.20f : (textured_unrefined ? 1.45f : 1.80f);
                        if (chrom_diff > max_chrom || luma_ratio > max_luma) {
                            if (chrom_diff > 0.26f || (luma_ratio > 2.00f && luma_abs > 55.f)) {
                                bool dup_pc = false;
                                for (int pc_i = 0; pc_i < photo_contra_count; ++pc_i)
                                    dup_pc |= photo_contra_images[pc_i] == other.physical_image;
                                if (!dup_pc && photo_contra_count < 8)
                                    photo_contra_images[photo_contra_count++] = other.physical_image;
                            }
                            continue;
                        }
                    }
                    float3 n2 = read3(other.normal + 3 * op);
                    const float n2_length = dot(n2, n2);
                    if (!isfinite(n2_length) || n2_length < 1e-12f)
                        continue;
                    n2 = rotate(other, mul(n2, rsqrtf(n2_length)));
                    if (fabsf(dot(normal, n2)) <= (low_parallax_far ? .68f : .80f))
                        continue;
                    const float3 measured = make_float3((u - other.cx) * d / other.fx, (w - other.cy) * d / other.fy, d);
                    const float3 back = inverse_rotate(v, sub(add(rotate(other, measured), read3(other.center)), read3(v.center)));
                    const float3 ray = make_float3((x - v.cx) / v.fx, (y - v.cy) / v.fy, 1.f);
                    const float parameter = dot(back, ray) / dot(ray, ray);
                    if (!(parameter > 0) || !isfinite(parameter))
                        continue;
                    const bool other_refined = has_anchors(checks.surface_policy) && other.confidence && other.confidence[op] == 1.f;
                    const float eff_band = (source_refined || other_refined)
                                               ? fminf(surface_band(checks.surface_policy), .030f)
                                               : (textured_unrefined
                                                      ? fminf(surface_band(checks.surface_policy), .028f)
                                                      : fminf(surface_band(checks.surface_policy), .040f));
                    if (has_surface_guards(checks.surface_policy) &&
                        fabsf(parameter - z) / z > eff_band) {
                        disagreement_rejected = true;
                        continue;
                    }
                    supporting_images[support_count] = other.physical_image;
                    supporting_z[support_count++] = parameter;
                    if (!low_parallax_far)
                        ++high_parallax_supports;
                    if (parallax_cos < min_supporter_parallax_cos)
                        min_supporter_parallax_cos = parallax_cos;
                    if (other_refined && refined_support < 0)
                        refined_support = support_count - 1;
                }
                const auto bucket = static_cast<unsigned>(support_count >= 2 ? 2 : support_count);
                atomicAdd(support_histogram + bucket, 1ull);
                if (capture)
                    capture[row].support_count = static_cast<unsigned char>(support_count);
                if (support_count == 0) {
                    const bool allow_uncontradicted_single_view =
                        checks.surface_policy == SurfacePolicy::Balanced &&
                        !fill_blocked && !textured_unrefined &&
                        !disagreement_rejected && !source_mvs_contradicted &&
                        see_through_count == 0 && photo_contra_count == 0 &&
                        weight >= 0.35f && z <= 2.5f * view_scale;
                    if (!allow_uncontradicted_single_view) {
                        if (has_surface_guards(checks.surface_policy) && disagreement_rejected) {
                            atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                            if (capture)
                                capture[row].dropped_three_percent = 1;
                        }
                        return;
                    }
                    // Low-weight uncontradicted single-view fill: preserves complete geometry in
                    // single-view corners/upper walls while letting multi-view/MVS anchors dominate
                    // every overlapping voxel by ~10x-20x.
                    weight *= weak_evidence ? 0.10f : 0.15f;
                    weight /= (z / view_scale + .25f);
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
                } else {
                    // A single far supporter also needs an independent photometric
                    // refinement and must pass the angular and visibility checks.
                    const bool verified_far_pair =
                        v.monocular && checks.surface_policy == SurfacePolicy::Balanced &&
                        (source_refined || refined_support >= 0) && !source_mvs_contradicted &&
                        !disagreement_rejected && !see_through_count && !photo_contra_count &&
                        min_supporter_parallax_cos <= 0.9997807f;
                    if (has_surface_guards(checks.surface_policy) && high_parallax_supports == 0 &&
                        support_count < 2 && !verified_far_pair) {
                        atomicAdd(support_histogram + kDroppedSingleSupport, 1ull);
                        if (capture)
                            capture[row].dropped_single_support = 1;
                        return;
                    }
                    if (source_mvs_contradicted && !is_ground && refined_support < 0) {
                        atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (capture)
                            capture[row].dropped_three_percent = 1;
                        return;
                    }
                    if (textured_unrefined && refined_support < 0 &&
                        (support_count < 2 || see_through_count > 0 || photo_contra_count > 0)) {
                        atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (capture)
                            capture[row].dropped_three_percent = 1;
                        return;
                    }
                    if (has_surface_guards(checks.surface_policy) && !source_refined && refined_support < 0 &&
                        photo_contra_count >= 2 && photo_contra_count >= support_count) {
                        atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (capture)
                            capture[row].dropped_three_percent = 1;
                        return;
                    }
                    // Reject floating/doubled ghost pixels seen cleanly through by a strict majority of distinct neighbors.
                    const bool ghost_see_through =
                        (source_refined || far_pixel)
                            ? (see_through_count >= 3 && see_through_count > support_count)
                            : (see_through_count >= 2 && see_through_count > support_count);
                    if (has_surface_guards(checks.surface_policy) && ghost_see_through) {
                        atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (capture)
                            capture[row].dropped_three_percent = 1;
                        return;
                    }
                    // Hands, sticks and other things carried with the camera agree between adjacent views only.
                    if (!v.monocular && wide_view_sees_past && min_supporter_parallax_cos >= kWideParallaxCos) {
                        atomicAdd(support_histogram + kDroppedThreePercent, 1ull);
                        if (capture)
                            capture[row].dropped_three_percent = 1;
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
                    const bool anchor = source_refined || refined_support >= 0;
                    const float deposit_z = support_count >= 2
                                                ? (source_refined ? .5f * (z + consensus_z) : consensus_z)
                                                : (source_refined ? z : refined_support >= 0 ? supporting_z[refined_support]
                                                                                             : consensus_z);
                    const float3 deposit_pc = mul(make_float3((x - v.cx) / v.fx, (y - v.cy) / v.fy, 1.f), deposit_z);
                    world = add(rotate(v, deposit_pc), read3(v.center));
                    single_support = support_count == 1 && v.candidate_images >= 2;
                    const bool weak_single_support =
                        disagreement_rejected ||
                        (!anchor && has_surface_guards(checks.surface_policy) &&
                         min_supporter_parallax_cos > (see_through_count == 0 && photo_contra_count == 0 ? 0.9997807f : 0.9990482f));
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
                        weight *= source_refined ? 3.0f : 2.0f;
                        atomicAdd(support_histogram + kAnchorDeposit, 1ull);
                        if (capture)
                            capture[row].anchor = 1;
                    } else if (textured_unrefined) {
                        weight *= 0.25f;
                    }
                    // Favor closer, higher-precision camera observations relative to view_scale
                    // when blending shared voxels (invariant to global scene_span).
                    weight /= (deposit_z / view_scale + .25f);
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
                h.sky_mask = nullptr;
                h.monocular = v.monocular;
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

        float compute_view_median_depth(const Tensor& depth) {
            if (!depth.is_valid() || depth.dtype() != DataType::Float32 || depth.numel() == 0)
                return 1.f;
            const Tensor cpu = (depth.device() == Device::CPU && depth.is_contiguous())
                                   ? depth
                                   : depth.to(Device::CPU).contiguous();
            const float* ptr = cpu.ptr<float>();
            const size_t n = cpu.numel();
            const size_t stride = std::max<size_t>(1, n / 2048);
            std::vector<float> samples;
            samples.reserve(std::min<size_t>(n, 2048));
            for (size_t i = 0; i < n; i += stride) {
                const float z = ptr[i];
                if (std::isfinite(z) && z > 1e-4f)
                    samples.push_back(z);
            }
            if (samples.empty())
                return 1.f;
            const size_t mid = samples.size() / 2;
            std::nth_element(samples.begin(), samples.begin() + mid, samples.end());
            return samples[mid];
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
            std::array<uint64_t, 23> fields{};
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
                dependency.fields[field++] = input.monocular;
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
        __global__ void mark_sorted_key_boundaries_kernel(const int64_t* keys, size_t count, int* boundaries) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i > count)
                return;
            if (i == count) {
                boundaries[i] = 0;
                return;
            }
            boundaries[i] = (i == 0 || keys[i] != keys[i - 1]) ? 1 : 0;
        }
        __global__ void scatter_unique_cells_kernel(const int64_t* keys, const int* offsets, size_t count,
                                                    int64_t* unique_keys, int* starts) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count || offsets[i + 1] == offsets[i])
                return;
            const int dst = offsets[i];
            unique_keys[dst] = keys[i];
            starts[dst] = int(i);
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
        __device__ bool consolidation_cylinder_neighbour(const float* points, const float* normals, int id, float3 p, float3 n,
                                                         float tan_radius_squared, float normal_radius, float min_normal_dot,
                                                         float3& q, float3& qn, float& t, float& tan_sq) {
            q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
            const float3 d = sub(q, p);
            const float d2 = dot(d, d);
            t = dot(d, n);
            if (!isfinite(t) || fabsf(t) > normal_radius)
                return false;
            tan_sq = d2 - t * t;
            if (!isfinite(tan_sq) || tan_sq > tan_radius_squared)
                return false;
            qn = normalize_consolidation(make_float3(normals[3 * id], normals[3 * id + 1], normals[3 * id + 2]));
            if (dot(qn, qn) < .5f || dot(n, qn) <= min_normal_dot)
                return false;
            return true;
        }
        struct ConsolidationHashView {
            const int64_t* unique_keys = nullptr;
            const int* starts = nullptr;
            const int* sorted_indices = nullptr;
            int unique_count = 0;
            float cell_side = 0.f;
        };
        constexpr int kMaxConsolidationHashLevels = 4;
        struct ConsolidationHashPyramid {
            ConsolidationHashView levels[kMaxConsolidationHashLevels]{};
            int count = 0;
        };
        struct CylinderCellQuery {
            ConsolidationHashView hash;
            int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
            float tan_radius = 0.f;
            float normal_radius = 0.f;
        };
        __device__ ConsolidationHashView consolidation_select_sphere_hash(
            const ConsolidationHashPyramid& pyramid, float radius) {
            int chosen = pyramid.count - 1;
            for (int lvl = 0; lvl < pyramid.count; ++lvl) {
                if (pyramid.levels[lvl].unique_count > 0 && radius <= pyramid.levels[lvl].cell_side) {
                    chosen = lvl;
                    break;
                }
            }
            return pyramid.levels[chosen];
        }
        __device__ CylinderCellQuery consolidation_select_cylinder_query(
            const ConsolidationHashPyramid& pyramid,
            float3 p, float3 n0, float3 origin, float desired_tan_r, float desired_norm_r) {
            CylinderCellQuery q{};
            const float norm_r = fmaxf(desired_norm_r, desired_tan_r);
            int chosen = pyramid.count - 1;
            for (int lvl = 0; lvl < pyramid.count; ++lvl) {
                const float cs = pyramid.levels[lvl].cell_side;
                if (pyramid.levels[lvl].unique_count > 0 && cs > 0.f &&
                    desired_tan_r <= cs * 1.15f && norm_r <= cs * 2.75f) {
                    chosen = lvl;
                    break;
                }
            }
            q.hash = pyramid.levels[chosen];
            const float cs = q.hash.cell_side;
            q.tan_radius = fminf(desired_tan_r, cs * 1.15f);
            q.normal_radius = fminf(norm_r, cs * 2.75f);
            const float hx = q.tan_radius * sqrtf(fmaxf(0.f, 1.f - n0.x * n0.x)) + q.normal_radius * fabsf(n0.x);
            const float hy = q.tan_radius * sqrtf(fmaxf(0.f, 1.f - n0.y * n0.y)) + q.normal_radius * fabsf(n0.y);
            const float hz = q.tan_radius * sqrtf(fmaxf(0.f, 1.f - n0.z * n0.z)) + q.normal_radius * fabsf(n0.z);
            const int cx = int(floorf((p.x - origin.x) / cs));
            const int cy = int(floorf((p.y - origin.y) / cs));
            const int cz = int(floorf((p.z - origin.z) / cs));
            constexpr int max_rad = 3;
            q.x0 = max(cx - max_rad, int(floorf((p.x - hx - origin.x) / cs)));
            q.x1 = min(cx + max_rad, int(floorf((p.x + hx - origin.x) / cs)));
            q.y0 = max(cy - max_rad, int(floorf((p.y - hy - origin.y) / cs)));
            q.y1 = min(cy + max_rad, int(floorf((p.y + hy - origin.y) / cs)));
            q.z0 = max(cz - max_rad, int(floorf((p.z - hz - origin.z) / cs)));
            q.z1 = min(cz + max_rad, int(floorf((p.z + hz - origin.z) / cs)));
            return q;
        }
        __device__ bool consolidation_cell_intersects_cylinder(int gx, int gy, int gz, float3 p, float3 n0,
                                                               float3 origin, float cell_side,
                                                               float tan_radius, float normal_radius) {
            const float3 center = make_float3(origin.x + (float(gx) + .5f) * cell_side,
                                              origin.y + (float(gy) + .5f) * cell_side,
                                              origin.z + (float(gz) + .5f) * cell_side);
            const float3 d = sub(center, p);
            const float half_n = 0.5f * cell_side * (fabsf(n0.x) + fabsf(n0.y) + fabsf(n0.z));
            const float t = dot(d, n0);
            if (fabsf(t) > normal_radius + half_n)
                return false;
            const float half_diag = 0.8660254f * cell_side;
            const float tan_sq = fmaxf(0.f, dot(d, d) - t * t);
            const float tan_lim = tan_radius + half_diag;
            return tan_sq <= tan_lim * tan_lim;
        }
        __device__ void consolidation_tangent_basis(float3 n, float3& u, float3& v) {
            const float3 ref = fabsf(n.y) > .9f ? make_float3(1.f, 0.f, 0.f) : make_float3(0.f, 1.f, 0.f);
            u = normalize_consolidation(cross(n, ref));
            v = normalize_consolidation(cross(n, u));
        }
        __device__ bool consolidation_colors_match(float3 rgb0, float count0, float3 rgb1, float count1,
                                                   float max_l1, float max_chroma_l1) {
            const float inv0 = 1.f / fmaxf(count0, 1.f);
            const float inv1 = 1.f / fmaxf(count1, 1.f);
            const float r0 = rgb0.x * inv0, g0 = rgb0.y * inv0, b0 = rgb0.z * inv0;
            const float r1 = rgb1.x * inv1, g1 = rgb1.y * inv1, b1 = rgb1.z * inv1;
            const float l1 = fabsf(r0 - r1) + fabsf(g0 - g1) + fabsf(b0 - b1);
            const float s0 = r0 + g0 + b0 + 0.15f;
            const float s1 = r1 + g1 + b1 + 0.15f;
            const float chroma_l1 = fabsf(r0 / s0 - r1 / s1) + fabsf(g0 / s0 - g1 / s1) + fabsf(b0 / s0 - b1 / s1);
            if (l1 < max_l1 && chroma_l1 < max_chroma_l1)
                return true;
            // Exposure/shadow/dual-lens gain shift on the same material preserves chromaticity
            // while shifting luminance moderately; still rejects dark-vs-light distinct occluders.
            return l1 < 1.65f * max_l1 && chroma_l1 < 0.65f * max_chroma_l1;
        }
        // Rotation-invariant 1D Fisher overlap along the centroid-difference axis in the tangent plane:
        // disjoint steps/kerbs at any orientation yield D / (sigma0 + sigma1) >= 1.60, whereas
        // stacked or partially-overlapping duplicate sheets yield <= 0.85.
        __device__ bool consolidation_tangent_overlap_fisher(float count0, float u0, float v0, float uu0, float uv0, float vv0,
                                                             float count1, float u1, float v1, float uu1, float uv1, float vv1,
                                                             unsigned qocc0, unsigned qocc1, float min_overlap, float max_fisher) {
            const int shared_q = __popc(qocc0 & qocc1);
            const int nocc0 = __popc(qocc0), nocc1 = __popc(qocc1);
            const float overlap_q = float(shared_q) / float(max(1, min(nocc0, nocc1)));
            if (nocc0 < 2 || nocc1 < 2 || shared_q < 2 || overlap_q < min_overlap)
                return false;
            const float inv0 = 1.f / fmaxf(count0, 1.f);
            const float inv1 = 1.f / fmaxf(count1, 1.f);
            const float mu0 = u0 * inv0, mv0 = v0 * inv0;
            const float mu1 = u1 * inv1, mv1 = v1 * inv1;
            const float du = mu1 - mu0, dv = mv1 - mv0;
            const float c00_0 = uu0 * inv0 - mu0 * mu0;
            const float c01_0 = uv0 * inv0 - mu0 * mv0;
            const float c11_0 = vv0 * inv0 - mv0 * mv0;
            const float c00_1 = uu1 * inv1 - mu1 * mu1;
            const float c01_1 = uv1 * inv1 - mu1 * mv1;
            const float c11_1 = vv1 * inv1 - mv1 * mv1;
            // Reject small distinct foreground objects (e.g. a small box top or wall fixture
            // sitting on a much larger background slab) whose 2D tangent spread is far narrower.
            const float tr0 = fmaxf(0.f, c00_0 + c11_0);
            const float tr1 = fmaxf(0.f, c00_1 + c11_1);
            if (fminf(tr0, tr1) < .25f * fmaxf(tr0, tr1))
                return false;
            const float dist = hypotf(du, dv);
            if (dist <= 1e-6f)
                return true;
            const float ex = du / dist, ey = dv / dist;
            const float var0 = fmaxf(0.f, c00_0 * ex * ex + 2.f * c01_0 * ex * ey + c11_0 * ey * ey);
            const float var1 = fmaxf(0.f, c00_1 * ex * ex + 2.f * c01_1 * ex * ey + c11_1 * ey * ey);
            return dist <= max_fisher * (sqrtf(var0) + sqrtf(var1));
        }
        template <typename Fn>
        __device__ void consolidation_visit_cylinder_cells(const CylinderCellQuery& query, float3 p, float3 n0,
                                                           float3 origin, unsigned cell_bound, bool test_intersect,
                                                           Fn&& fn) {
            for (int gz = query.z0; gz <= query.z1; ++gz)
                for (int gy = query.y0; gy <= query.y1; ++gy)
                    for (int gx = query.x0; gx <= query.x1; ++gx) {
                        if (test_intersect &&
                            !consolidation_cell_intersects_cylinder(gx, gy, gz, p, n0, origin, query.hash.cell_side,
                                                                    query.tan_radius, query.normal_radius))
                            continue;
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(gx, gy, gz),
                                                                   query.hash.unique_keys, query.hash.unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = query.hash.starts[cell];
                        const int available = query.hash.starts[cell + 1] - begin;
                        const int selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset =
                                available > selected
                                    ? int((static_cast<uint64_t>(j) * static_cast<uint64_t>(available)) /
                                          static_cast<uint64_t>(selected))
                                    : j;
                            fn(query.hash.sorted_indices[begin + offset]);
                        }
                    }
        }
        template <typename Fn>
        __device__ void consolidation_visit_sphere_cells(const ConsolidationHashView& h, float3 p, float3 origin,
                                                         float radius, unsigned cell_bound, Fn&& fn) {
            const int cx = int(floorf((p.x - origin.x) / h.cell_side));
            const int cy = int(floorf((p.y - origin.y) / h.cell_side));
            const int cz = int(floorf((p.z - origin.z) / h.cell_side));
            const int sr = min(3, max(1, int(ceilf(radius / fmaxf(h.cell_side, 1e-12f)))));
            for (int dz = -sr; dz <= sr; ++dz)
                for (int dy = -sr; dy <= sr; ++dy)
                    for (int dx = -sr; dx <= sr; ++dx) {
                        const int cell = consolidation_cell_lookup(consolidation_cell_key(cx + dx, cy + dy, cz + dz),
                                                                   h.unique_keys, h.unique_count);
                        if (cell < 0)
                            continue;
                        const int begin = h.starts[cell];
                        const int available = h.starts[cell + 1] - begin;
                        const int selected = min(available, int(cell_bound));
                        for (int j = 0; j < selected; ++j) {
                            const int offset =
                                available > selected
                                    ? int((static_cast<uint64_t>(j) * static_cast<uint64_t>(available)) /
                                          static_cast<uint64_t>(selected))
                                    : j;
                            if (!fn(h.sorted_indices[begin + offset]))
                                return;
                        }
                    }
        }
        __device__ int consolidation_group(float t, float c1, float c2) {
            return fabsf(t - c1) <= fabsf(t - c2) ? 0 : 1;
        }
        template <bool Covariance>
        __device__ void consolidation_accumulate(const float* points, const float* normals,
                                                 const CylinderCellQuery& query,
                                                 float3 p, float3 n, float3 origin,
                                                 float3 mean, float3 previous_normal, float c1,
                                                 float c2, int keep_group, bool tangent_only_weight,
                                                 bool robust, float robust_scale,
                                                 unsigned cell_bound, float3& sum, float& weight_sum, float cov[6]) {
            const float radius_squared = query.tan_radius * query.tan_radius;
            const float sigma_squared = fmaxf(.25f * radius_squared, 1e-20f);
            const bool use_cylinder = query.normal_radius > query.tan_radius;
            consolidation_visit_cylinder_cells(query, p, n, origin, cell_bound, use_cylinder, [&](int id) {
                float3 q, qn;
                float t = 0.f, tan_sq = 0.f;
                if (use_cylinder) {
                    if (!consolidation_cylinder_neighbour(points, normals, id, p, n, radius_squared,
                                                          query.normal_radius, .8f, q, qn, t, tan_sq))
                        return;
                } else {
                    if (!consolidation_neighbour(points, normals, id, p, n, radius_squared, q, qn, t))
                        return;
                    const float3 d = sub(q, p);
                    tan_sq = fmaxf(0.f, dot(d, d) - t * t);
                }
                if (keep_group >= 0 && consolidation_group(t, c1, c2) != keep_group)
                    return;
                // Only weight spatially by tangent distance when explicitly merging two overlapping
                // same-color drifted copies of one surface; unimodal points keep full 3D weighting
                // so steps, kerbs, and small same-color features are never pulled into neighboring planes.
                const float spatial_d2 = (use_cylinder && tangent_only_weight) ? tan_sq : (tan_sq + t * t);
                float weight = expf(-.5f * spatial_d2 / sigma_squared);
                if (robust) {
                    const float residual = dot(sub(q, mean), previous_normal);
                    const float scaled = residual / robust_scale;
                    weight *= 1.f / (1.f + scaled * scaled);
                }
                if (!(weight > 0) || !isfinite(weight))
                    return;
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
            });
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
        __global__ void consolidation_kernel(const float* points, const float* normals, const float* colors, size_t count,
                                             const float* ranges, const float* radii,
                                             ConsolidationHashPyramid pyramid,
                                             float3 origin, float normal_radius_fraction, float separation_fraction,
                                             unsigned cell_bound, float min_resultant, float scale_radius_fraction,
                                             float scale_range_fraction, bool detect_bimodal, bool accumulate_stats,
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
            coherent[i] = 0;
            bimodal[i] = 0;
            if (!accumulate_stats) {
                moved[i] = 0;
                displacement[i] = 0;
            }
            if (dot(n0, n0) < .5f || !(radii[i] > 0) || !isfinite(ranges[i]))
                return;
            const float desired_norm_r = fmaxf(radii[i], fmaxf(normal_radius_fraction, separation_fraction * 1.15f) * ranges[i]);
            const CylinderCellQuery query = consolidation_select_cylinder_query(
                pyramid, p, n0, origin, radii[i], desired_norm_r);
            const float radius_squared = query.tan_radius * query.tan_radius;
            float3 normal_sum = make_float3(0, 0, 0);
            float normal_count = 0;
            float t_min = 1e30f, t_max = -1e30f;
            float t_sum = 0.f, t_sq_sum = 0.f;
            consolidation_visit_cylinder_cells(query, p, n0, origin, cell_bound, true, [&](int id) {
                float3 q, qn;
                float t, tan_sq;
                if (!consolidation_cylinder_neighbour(points, normals, id, p, n0, radius_squared,
                                                      query.normal_radius, .8f, q, qn, t, tan_sq))
                    return;
                normal_sum = add(normal_sum, qn);
                normal_count += 1;
                t_min = fminf(t_min, t);
                t_max = fmaxf(t_max, t);
                t_sum += t;
                t_sq_sum += t * t;
            });
            const float resultant = normal_count > 0 ? sqrtf(dot(normal_sum, normal_sum)) / normal_count : 0;
            if (normal_count < 8 || resultant < min_resultant)
                return;
            coherent[i] = 1;
            const float t_mean = t_sum / normal_count;
            const float t_std = sqrtf(fmaxf(0.f, t_sq_sum / normal_count - t_mean * t_mean));
            float c1 = t_std > 1e-6f ? (t_mean - t_std) : t_min;
            float c2 = t_std > 1e-6f ? (t_mean + t_std) : t_max;
            int keep_group = -1;
            bool merge_same_color = false;
            float sep = 0.f;
            if (detect_bimodal && (t_max - t_min) > separation_fraction * ranges[i]) {
                for (int iteration = 0; iteration < 3; ++iteration) {
                    float sums[2] = {0, 0}, counts[2] = {0, 0};
                    consolidation_visit_cylinder_cells(query, p, n0, origin, cell_bound, true, [&](int id) {
                        float3 q, qn;
                        float t, tan_sq;
                        if (!consolidation_cylinder_neighbour(points, normals, id, p, n0, radius_squared,
                                                              query.normal_radius, .8f, q, qn, t, tan_sq))
                            return;
                        const int group = consolidation_group(t, c1, c2);
                        sums[group] += t;
                        counts[group] += 1;
                    });
                    if (counts[0] > 0)
                        c1 = sums[0] / counts[0];
                    if (counts[1] > 0)
                        c2 = sums[1] / counts[1];
                }
                float count0 = 0, count1 = 0;
                float var0 = 0, var1 = 0;
                float u_sum0 = 0, v_sum0 = 0, uu_sum0 = 0, uv_sum0 = 0, vv_sum0 = 0;
                float u_sum1 = 0, v_sum1 = 0, uu_sum1 = 0, uv_sum1 = 0, vv_sum1 = 0;
                float3 nsum0 = make_float3(0, 0, 0), nsum1 = make_float3(0, 0, 0);
                float3 rgb0 = make_float3(0, 0, 0), rgb1 = make_float3(0, 0, 0);
                unsigned qocc0 = 0, qocc1 = 0;
                float3 tu, tv;
                consolidation_tangent_basis(n0, tu, tv);
                const float inv_tan_span = 1.f / fmaxf(2.f * query.tan_radius, 1e-6f);
                consolidation_visit_cylinder_cells(query, p, n0, origin, cell_bound, true, [&](int id) {
                    float3 q, qn;
                    float t, tan_sq;
                    if (!consolidation_cylinder_neighbour(points, normals, id, p, n0, radius_squared,
                                                          query.normal_radius, .8f, q, qn, t, tan_sq))
                        return;
                    const int grp = consolidation_group(t, c1, c2);
                    const float dt = grp == 0 ? (t - c1) : (t - c2);
                    const float3 d = sub(q, p);
                    const float du = dot(d, tu);
                    const float dv = dot(d, tv);
                    const int bu = max(0, min(2, int(floorf((du + query.tan_radius) * inv_tan_span * 3.f))));
                    const int bv = max(0, min(2, int(floorf((dv + query.tan_radius) * inv_tan_span * 3.f))));
                    const unsigned qbit = 1u << (bu * 3 + bv);
                    if (grp == 0) {
                        count0 += 1;
                        var0 += dt * dt;
                        u_sum0 += du;
                        v_sum0 += dv;
                        uu_sum0 += du * du;
                        uv_sum0 += du * dv;
                        vv_sum0 += dv * dv;
                        nsum0 = add(nsum0, qn);
                        qocc0 |= qbit;
                        if (colors)
                            rgb0 = add(rgb0, make_float3(colors[3 * id], colors[3 * id + 1], colors[3 * id + 2]));
                    } else {
                        count1 += 1;
                        var1 += dt * dt;
                        u_sum1 += du;
                        v_sum1 += dv;
                        uu_sum1 += du * du;
                        uv_sum1 += du * dv;
                        vv_sum1 += dv * dv;
                        nsum1 = add(nsum1, qn);
                        qocc1 |= qbit;
                        if (colors)
                            rgb1 = add(rgb1, make_float3(colors[3 * id], colors[3 * id + 1], colors[3 * id + 2]));
                    }
                });
                sep = fabsf(c1 - c2);
                if (sep > separation_fraction * ranges[i] && count0 >= .15f * normal_count && count1 >= .15f * normal_count) {
                    const float std0 = sqrtf(var0 / fmaxf(count0, 1.f));
                    const float std1 = sqrtf(var1 / fmaxf(count1, 1.f));
                    const float3 nm0 = normalize_consolidation(nsum0), nm1 = normalize_consolidation(nsum1);
                    // Overlapping same-color parallel sheets (whether already sharp or still noisy/thick)
                    // must merge onto their shared consensus plane; gating merge on (std0 + std1) < 0.72 * sep
                    // would drop noisy double walls into mode-seeking spherical projection and sharpen them into
                    // two crisp parallel sheets.
                    if (colors && dot(nm0, nm1) >= .85f &&
                        consolidation_colors_match(rgb0, count0, rgb1, count1, .45f, .18f) &&
                        sep <= normal_radius_fraction * ranges[i] &&
                        consolidation_tangent_overlap_fisher(count0, u_sum0, v_sum0, uu_sum0, uv_sum0, vv_sum0,
                                                             count1, u_sum1, v_sum1, uu_sum1, uv_sum1, vv_sum1,
                                                             qocc0, qocc1, .45f, 1.15f)) {
                        merge_same_color = true;
                        keep_group = -1;
                    } else if ((std0 + std1) < .72f * sep) {
                        // Only split/lock onto the closer mode when the two modes are genuinely separated
                        // (distinct-color occluders or disjoint step kerbs), never on a single noisy wall.
                        bimodal[i] = 1;
                        keep_group = fabsf(c1) <= fabsf(c2) ? 0 : 1;
                    }
                }
            }
            // Non-merge unimodal points use a spherical query so out-of-plane steps/features
            // beyond tan_radius never bias local plane projection.
            const CylinderCellQuery fit_query =
                (merge_same_color || keep_group >= 0)
                    ? query
                    : consolidation_select_cylinder_query(pyramid, p, n0, origin, radii[i], radii[i]);
            float3 mean_sum = make_float3(0, 0, 0);
            float mean_weight = 0, unused_covariance[6]{};
            consolidation_accumulate<false>(points, normals, fit_query, p, n0, origin,
                                            make_float3(0, 0, 0), make_float3(0, 0, 0), c1, c2, keep_group,
                                            merge_same_color, false, 1, cell_bound,
                                            mean_sum, mean_weight, unused_covariance);
            if (!(mean_weight > 0) || !isfinite(mean_weight))
                return;
            const float3 mean = mul(mean_sum, 1.f / mean_weight);
            // Initialize plane normal from the coherent neighbor normal average (not raw covariance
            // smallest eigenvector, which flips 90 deg sideways when parallel sheets have Var(t) >= Var(tan)).
            float3 avg_normal = normalize_consolidation(normal_sum);
            if (dot(avg_normal, avg_normal) < .5f)
                return;
            if (dot(avg_normal, n0) < 0)
                avg_normal = mul(avg_normal, -1.f);
            float3 fitted = avg_normal;
            float3 fit_mean = mean;
            for (int round = 0; round < 3; ++round) {
                const float base_scale = fmaxf(scale_radius_fraction * fit_query.tan_radius, scale_range_fraction * ranges[i]);
                // When merging verified overlapping duplicate sheets, keep the Cauchy scale well above sep
                // (2.0 * sep) so IRLS is strictly non-mode-seeking and collapses both sheets onto their
                // shared consensus plane instead of pulling each sheet back onto itself.
                const float scale = merge_same_color ? fmaxf(base_scale, 2.0f * sep) : base_scale;
                float3 robust_sum = make_float3(0, 0, 0);
                float robust_weight = 0, robust_covariance[6]{};
                if (merge_same_color) {
                    // When collapsing two parallel sheets (possibly slightly offset in tangent space),
                    // combined two-sheet PCA tilts the smallest eigenvector diagonally through both
                    // sheets, shrinking dot(fit_mean - p, fitted) toward zero. Project along the
                    // coherent neighbor normal average (avg_normal) instead; planar sharpening refines
                    // the single-sheet PCA normal after collapse.
                    consolidation_accumulate<false>(points, normals, fit_query, p, n0, origin,
                                                    fit_mean, avg_normal, c1, c2, keep_group, true,
                                                    true, scale, cell_bound,
                                                    robust_sum, robust_weight, robust_covariance);
                    if (!(robust_weight > 0) || !isfinite(robust_weight))
                        return;
                    fit_mean = mul(robust_sum, 1.f / robust_weight);
                    fitted = avg_normal;
                } else {
                    // Exact single-pass IRLS: accumulate weighted sum and covariance about fit_mean,
                    // then shift covariance to next_mean via the parallel-axis theorem.
                    consolidation_accumulate<true>(points, normals, fit_query, p, n0, origin,
                                                   fit_mean, fitted, c1, c2, keep_group, false,
                                                   true, scale, cell_bound,
                                                   robust_sum, robust_weight, robust_covariance);
                    if (!(robust_weight > 0) || !isfinite(robust_weight))
                        return;
                    const float3 next_mean = mul(robust_sum, 1.f / robust_weight);
                    const float3 dm = sub(next_mean, fit_mean);
                    robust_covariance[0] -= robust_weight * dm.x * dm.x;
                    robust_covariance[1] -= robust_weight * dm.x * dm.y;
                    robust_covariance[2] -= robust_weight * dm.x * dm.z;
                    robust_covariance[3] -= robust_weight * dm.y * dm.y;
                    robust_covariance[4] -= robust_weight * dm.y * dm.z;
                    robust_covariance[5] -= robust_weight * dm.z * dm.z;
                    fit_mean = next_mean;
                    float3 cand_fitted = consolidation_smallest_eigen(robust_covariance);
                    if (dot(cand_fitted, cand_fitted) >= .5f && fabsf(dot(cand_fitted, avg_normal)) >= .85f) {
                        if (dot(cand_fitted, n0) < 0)
                            cand_fitted = mul(cand_fitted, -1.f);
                        fitted = cand_fitted;
                    } else {
                        fitted = avg_normal;
                    }
                }
            }
            const float delta = dot(sub(fit_mean, p), fitted);
            const float max_delta = merge_same_color ? query.normal_radius : fit_query.tan_radius;
            if (!isfinite(delta) || fabsf(delta) > max_delta ||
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
        __global__ void consolidation_planar_sharpen_kernel(const float* points, const float* normals, size_t count,
                                                            const float* ranges, const float* radii,
                                                            ConsolidationHashPyramid pyramid,
                                                            float3 origin, unsigned cell_bound,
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
            const CylinderCellQuery query = consolidation_select_cylinder_query(
                pyramid, p, n0, origin, radii[i], radii[i]);
            const float radius_squared = query.tan_radius * query.tan_radius;
            const float sigma_squared = fmaxf(.25f * radius_squared, 1e-20f);
            float3 normal_sum = make_float3(0, 0, 0);
            float3 mean_sum = make_float3(0, 0, 0);
            float mean_weight = 0;
            float normal_count = 0;
            consolidation_visit_cylinder_cells(query, p, n0, origin, cell_bound, false, [&](int id) {
                float3 q, qn;
                float t;
                if (!consolidation_neighbour(points, normals, id, p, n0, radius_squared, q, qn, t))
                    return;
                normal_sum = add(normal_sum, qn);
                normal_count += 1;
                const float3 q_minus_p = sub(q, p);
                const float weight = expf(-.5f * dot(q_minus_p, q_minus_p) / sigma_squared);
                if (weight > 0 && isfinite(weight)) {
                    mean_sum = add(mean_sum, mul(q, weight));
                    mean_weight += weight;
                }
            });
            const float resultant = normal_count > 0 ? sqrtf(dot(normal_sum, normal_sum)) / normal_count : 0;
            if (normal_count < 8 || resultant < min_resultant || !(mean_weight > 0) || !isfinite(mean_weight))
                return;
            float3 fit_mean = mul(mean_sum, 1.f / mean_weight);
            float3 avg_normal = normalize_consolidation(normal_sum);
            if (dot(avg_normal, avg_normal) < .5f)
                return;
            if (dot(avg_normal, n0) < 0)
                avg_normal = mul(avg_normal, -1.f);
            float3 fitted = avg_normal;
            const float scale = fmaxf(scale_radius_fraction * query.tan_radius, scale_range_fraction * ranges[i]);
            for (int round = 0; round < 3; ++round) {
                float3 robust_sum = make_float3(0, 0, 0);
                float robust_weight = 0, unused_cov[6]{};
                consolidation_accumulate<false>(points, normals, query,
                                                p, n0, origin, fit_mean, fitted, 0, 0, -1, false, true,
                                                scale, cell_bound, robust_sum, robust_weight, unused_cov);
                if (!(robust_weight > 0) || !isfinite(robust_weight))
                    return;
                fit_mean = mul(robust_sum, 1.f / robust_weight);
                float3 unused_sum = make_float3(0, 0, 0);
                float final_weight = 0, robust_cov[6]{};
                consolidation_accumulate<true>(points, normals, query,
                                               p, n0, origin, fit_mean, fitted, 0, 0, -1, false, true,
                                               scale, cell_bound, unused_sum, final_weight, robust_cov);
                float3 cand_fitted = consolidation_smallest_eigen(robust_cov);
                if (dot(cand_fitted, cand_fitted) >= .5f && fabsf(dot(cand_fitted, avg_normal)) >= .85f) {
                    if (dot(cand_fitted, n0) < 0)
                        cand_fitted = mul(cand_fitted, -1.f);
                    fitted = cand_fitted;
                } else {
                    fitted = avg_normal;
                }
            }
            const float delta = dot(sub(fit_mean, p), fitted);
            if (!isfinite(delta) || fabsf(delta) > query.tan_radius ||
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
        __global__ void consolidation_mark_kernel(const float* points, const float* normals, const float* colors, size_t count,
                                                  const float* ranges, const float* radii,
                                                  ConsolidationHashPyramid pyramid,
                                                  float3 origin, float normal_radius_fraction, float separation_fraction,
                                                  unsigned cell_bound, float minor_share_limit, float overlap_limit,
                                                  const uint32_t* through_margin, const uint32_t* support_counts,
                                                  const float* support_weights, int* neighbor_counts, uint8_t* minor_drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            if (neighbor_counts)
                neighbor_counts[i] = 0;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 n0 = normalize_consolidation(make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]));
            if (dot(n0, n0) < .5f || !(radii[i] > 0) || !isfinite(ranges[i]))
                return;
            const float desired_norm_r = fmaxf(normal_radius_fraction * ranges[i], radii[i]);
            const CylinderCellQuery query = consolidation_select_cylinder_query(
                pyramid, p, n0, origin, radii[i], desired_norm_r);
            const float radius_squared = query.tan_radius * query.tan_radius;
            int spatial_count = 0;
            float3 normal_sum = make_float3(0, 0, 0);
            float normal_count = 0;
            float t_min = 1e30f, t_max = -1e30f;
            float t_sum = 0.f, t_sq_sum = 0.f;
            consolidation_visit_cylinder_cells(query, p, n0, origin, cell_bound, true, [&](int id) {
                const float3 q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
                const float3 d = sub(q, p);
                if (dot(d, d) <= radius_squared)
                    spatial_count += 1;
                float3 q2, qn;
                float t, tan_sq;
                if (!consolidation_cylinder_neighbour(points, normals, id, p, n0, radius_squared,
                                                      query.normal_radius, .88f, q2, qn, t, tan_sq))
                    return;
                normal_sum = add(normal_sum, qn);
                normal_count += 1;
                t_min = fminf(t_min, t);
                t_max = fmaxf(t_max, t);
                t_sum += t;
                t_sq_sum += t * t;
            });
            if (neighbor_counts)
                neighbor_counts[i] = spatial_count;
            const float resultant = normal_count > 0 ? sqrtf(dot(normal_sum, normal_sum)) / normal_count : 0;
            if (normal_count < 8 || resultant < .9f || (t_max - t_min) < separation_fraction * ranges[i])
                return;
            const float t_mean = t_sum / normal_count;
            const float t_std = sqrtf(fmaxf(0.f, t_sq_sum / normal_count - t_mean * t_mean));
            float c1 = t_std > 1e-6f ? (t_mean - t_std) : t_min;
            float c2 = t_std > 1e-6f ? (t_mean + t_std) : t_max;
            for (int iteration = 0; iteration < 4; ++iteration) {
                float sums[2] = {0, 0}, counts[2] = {0, 0};
                consolidation_visit_cylinder_cells(query, p, n0, origin, cell_bound, true, [&](int id) {
                    float3 q, qn;
                    float t, tan_sq;
                    if (!consolidation_cylinder_neighbour(points, normals, id, p, n0, radius_squared,
                                                          query.normal_radius, .88f, q, qn, t, tan_sq))
                        return;
                    const int group = consolidation_group(t, c1, c2);
                    sums[group] += t;
                    counts[group] += 1;
                });
                if (counts[0] > 0)
                    c1 = sums[0] / counts[0];
                if (counts[1] > 0)
                    c2 = sums[1] / counts[1];
            }
            const float sep = fabsf(c1 - c2);
            if (!(sep >= separation_fraction * ranges[i]))
                return;
            float count0 = 0, count1 = 0;
            float var0 = 0, var1 = 0;
            float u_sum0 = 0, v_sum0 = 0, uu_sum0 = 0, uv_sum0 = 0, vv_sum0 = 0;
            float u_sum1 = 0, v_sum1 = 0, uu_sum1 = 0, uv_sum1 = 0, vv_sum1 = 0;
            float through0 = 0, through1 = 0, sup0 = 0, sup1 = 0, sw0 = 0, sw1 = 0;
            float3 nsum0 = make_float3(0, 0, 0), nsum1 = make_float3(0, 0, 0);
            float3 rgb0 = make_float3(0, 0, 0), rgb1 = make_float3(0, 0, 0);
            unsigned qocc0 = 0, qocc1 = 0;
            float3 u, v;
            consolidation_tangent_basis(n0, u, v);
            const float inv_tan_span = 1.f / fmaxf(2.f * query.tan_radius, 1e-6f);
            consolidation_visit_cylinder_cells(query, p, n0, origin, cell_bound, true, [&](int id) {
                float3 q, qn;
                float t, tan_sq;
                if (!consolidation_cylinder_neighbour(points, normals, id, p, n0, radius_squared,
                                                      query.normal_radius, .88f, q, qn, t, tan_sq))
                    return;
                const int grp = consolidation_group(t, c1, c2);
                const float dt = grp == 0 ? (t - c1) : (t - c2);
                const float3 d = sub(q, p);
                const float du = dot(d, u);
                const float dv = dot(d, v);
                const int bu = max(0, min(2, int(floorf((du + query.tan_radius) * inv_tan_span * 3.f))));
                const int bv = max(0, min(2, int(floorf((dv + query.tan_radius) * inv_tan_span * 3.f))));
                const unsigned qbit = 1u << (bu * 3 + bv);
                if (grp == 0) {
                    count0 += 1;
                    var0 += dt * dt;
                    u_sum0 += du;
                    v_sum0 += dv;
                    uu_sum0 += du * du;
                    uv_sum0 += du * dv;
                    vv_sum0 += dv * dv;
                    nsum0 = add(nsum0, qn);
                    qocc0 |= qbit;
                    if (colors)
                        rgb0 = add(rgb0, make_float3(colors[3 * id], colors[3 * id + 1], colors[3 * id + 2]));
                    if (through_margin)
                        through0 += float(through_margin[id]);
                    if (support_counts)
                        sup0 += float(support_counts[id]);
                    if (support_weights)
                        sw0 += support_weights[id];
                } else {
                    count1 += 1;
                    var1 += dt * dt;
                    u_sum1 += du;
                    v_sum1 += dv;
                    uu_sum1 += du * du;
                    uv_sum1 += du * dv;
                    vv_sum1 += dv * dv;
                    nsum1 = add(nsum1, qn);
                    qocc1 |= qbit;
                    if (colors)
                        rgb1 = add(rgb1, make_float3(colors[3 * id], colors[3 * id + 1], colors[3 * id + 2]));
                    if (through_margin)
                        through1 += float(through_margin[id]);
                    if (support_counts)
                        sup1 += float(support_counts[id]);
                    if (support_weights)
                        sw1 += support_weights[id];
                }
            });
            if (!(count0 >= 4.f && count1 >= 4.f && count0 >= .12f * normal_count && count1 >= .12f * normal_count))
                return;
            // Require two genuinely separated sheets rather than a uniformly thick foliage/bush cloud.
            const float std0 = sqrtf(var0 / fmaxf(count0, 1.f));
            const float std1 = sqrtf(var1 / fmaxf(count1, 1.f));
            if ((std0 + std1) >= .72f * sep)
                return;
            const float3 nmode0 = normalize_consolidation(nsum0), nmode1 = normalize_consolidation(nsum1);
            if (dot(nmode0, nmode1) < .88f)
                return;
            if (!consolidation_tangent_overlap_fisher(count0, u_sum0, v_sum0, uu_sum0, uv_sum0, vv_sum0,
                                                      count1, u_sum1, v_sum1, uu_sum1, uv_sum1, vv_sum1,
                                                      qocc0, qocc1, overlap_limit, 1.20f))
                return;
            const bool same_color_sheets =
                colors && consolidation_colors_match(rgb0, count0, rgb1, count1, .45f, .18f);
            int drop_group = -1;
            if (through_margin && support_counts) {
                const float mean_th0 = through0 / fmaxf(count0, 1.f);
                const float mean_th1 = through1 / fmaxf(count1, 1.f);
                const float tr0 = through0 / fmaxf(through0 + sup0, 1.f);
                const float tr1 = through1 / fmaxf(through1 + sup1, 1.f);
                if (mean_th0 >= .40f && tr0 > tr1 + .06f)
                    drop_group = 0;
                else if (mean_th1 >= .40f && tr1 > tr0 + .06f)
                    drop_group = 1;
            }
            if (drop_group < 0 && support_weights && support_counts) {
                const float msw0 = sw0 / fmaxf(count0, 1.f);
                const float msw1 = sw1 / fmaxf(count1, 1.f);
                if (sup1 > 0.f && msw1 > 1.25f * msw0)
                    drop_group = 0;
                else if (sup0 > 0.f && msw0 > 1.25f * msw1)
                    drop_group = 1;
            }
            if (drop_group < 0) {
                const float minor_share = fminf(count0, count1) / fmaxf(count0 + count1, 1.f);
                if (same_color_sheets || !colors) {
                    if (minor_share < minor_share_limit)
                        drop_group = count0 <= count1 ? 0 : 1;
                } else if (minor_share < fminf(minor_share_limit, .18f) &&
                           consolidation_tangent_overlap_fisher(count0, u_sum0, v_sum0, uu_sum0, uv_sum0, vv_sum0,
                                                                count1, u_sum1, v_sum1, uu_sum1, uv_sum1, vv_sum1,
                                                                qocc0, qocc1, fmaxf(overlap_limit, .75f), .90f)) {
                    // Distinct-color sheets without visibility/support contradiction represent real
                    // foreground occluders (signs, railings, posts); only cull tiny nested specks.
                    drop_group = count0 <= count1 ? 0 : 1;
                }
            }
            if (drop_group < 0 && same_color_sheets) {
                // Same signed normal, co-centered overlap, sharp separation, and matching chromaticity:
                // drop the strictly weaker-supported drifted copy; balanced 40/60..50/50 sheets
                // survive intact and merge cleanly onto their consensus plane in consolidation_kernel.
                if (support_weights && support_counts) {
                    const float msw0 = sw0 / fmaxf(count0, 1.f);
                    const float msw1 = sw1 / fmaxf(count1, 1.f);
                    if (sup1 > 0.f && msw1 > 1.08f * msw0)
                        drop_group = 0;
                    else if (sup0 > 0.f && msw0 > 1.08f * msw1)
                        drop_group = 1;
                }
                if (drop_group < 0 && support_counts) {
                    const float msup0 = sup0 / fmaxf(count0, 1.f);
                    const float msup1 = sup1 / fmaxf(count1, 1.f);
                    if (msup1 > 1.12f * msup0)
                        drop_group = 0;
                    else if (msup0 > 1.12f * msup1)
                        drop_group = 1;
                }
            }
            // Self-only deterministic drop: eliminates cross-thread races / symmetric double-deletion.
            if (drop_group >= 0 && consolidation_group(0.f, c1, c2) == drop_group)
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
                                                        const int* camera_ids, const float* cameras,
                                                        ConsolidationHashPyramid pyramid,
                                                        float3 origin, unsigned cell_bound, int sparse_threshold,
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
            const float search_radius = 1.5f * radii[i];
            const float max_d2 = search_radius * search_radius;
            const ConsolidationHashView h = consolidation_select_sphere_hash(pyramid, search_radius);
            consolidation_visit_sphere_cells(h, p, origin, search_radius, cell_bound, [&](int id) -> bool {
                if (id == int(i) || neighbor_counts[id] <= sparse_threshold)
                    return true;
                const float3 q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
                const float3 delta = sub(q, p);
                if (dot(delta, delta) > max_d2)
                    return true;
                const float3 qn = normalize_consolidation(make_float3(normals[3 * id], normals[3 * id + 1], normals[3 * id + 2]));
                if (dot(qn, qn) < .5f || dot(n0, qn) <= .8f)
                    return true;
                const float3 rel = sub(q, camera);
                const float depth = dot(rel, ray);
                const float3 perp = sub(rel, mul(ray, depth));
                if (depth > cam_dist + margin && sqrtf(dot(perp, perp)) <= margin) {
                    free_drop[i] = 1;
                    return false;
                }
                return true;
            });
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
            int physical_image;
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
        __global__ void carving_visibility_kernel(const float* points, const float* normals, const float* colors,
                                                  const float* ranges, size_t count,
                                                  const CarveCamera* cameras, const unsigned long long* depth_ptrs,
                                                  const unsigned long long* rgb_ptrs, const unsigned long long* mask_ptrs,
                                                  const unsigned long long* conf_ptrs,
                                                  int n_cameras,
                                                  float max_range_multiple, float median_range, float support_band,
                                                  float see_through_margin, float grazing_cosine, int depth_edge_px,
                                                  float depth_edge_relative, int incidence_margin, uint32_t* through_margin,
                                                  uint32_t* sky_through, uint32_t* support, float* support_weight,
                                                  uint32_t* photo_agree, uint32_t* photo_contra) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float3 n = normalize_consolidation(make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]));
            const float nearest = ranges[i];
            const float max_dist = fmaxf(max_range_multiple * nearest, 2.f * median_range);
            const float max_dist2 = max_dist * max_dist;
            const bool have_pt_color = colors != nullptr && rgb_ptrs != nullptr && photo_agree != nullptr && photo_contra != nullptr;
            float pr = 0.f, pg = 0.f, pb = 0.f, p_luma = 0.f, p_cr = 0.f, p_cg = 0.f, p_cb = 0.f;
            if (have_pt_color) {
                pr = fminf(255.f, fmaxf(0.f, colors[3 * i + 0] * 255.f));
                pg = fminf(255.f, fmaxf(0.f, colors[3 * i + 1] * 255.f));
                pb = fminf(255.f, fmaxf(0.f, colors[3 * i + 2] * 255.f));
                p_luma = 0.299f * pr + 0.587f * pg + 0.114f * pb;
                const float p_sum = pr + pg + pb + 24.f;
                p_cr = pr / p_sum;
                p_cg = pg / p_sum;
                p_cb = pb / p_sum;
            }
            unsigned margin = 0, sky_margin = 0, agree = 0, p_ok = 0, p_bad = 0;
            float w_agree = 0.f;
            const int sky_pad = max(3, depth_edge_px);
            int v = 0;
            while (v < n_cameras) {
                const int phys = cameras[v].physical_image;
                int group_end = v + 1;
                while (group_end < n_cameras && cameras[group_end].physical_image == phys)
                    ++group_end;

                bool phys_agreed = false;
                float phys_w = 0.f;
                bool phys_p_ok = false;
                bool phys_p_bad = false;
                bool phys_margin = false;
                bool phys_sky_margin = false;

                for (int gv = v; gv < group_end; ++gv) {
                    const CarveCamera cam = cameras[gv];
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
                    const int px = y * cam.width + x;
                    const float* depth = reinterpret_cast<const float*>(depth_ptrs[gv]);
                    const float z_view = depth[px];
                    if (!(z_view > 0) || !isfinite(z_view)) {
                        if (mask_ptrs != nullptr) {
                            const uint8_t* mask_img = reinterpret_cast<const uint8_t*>(mask_ptrs[gv]);
                            if (carve_confirmed_sky(mask_img, cam.width, cam.height, x, y, sky_pad)) {
                                phys_margin = true;
                                phys_sky_margin = true;
                            }
                        }
                        continue;
                    }
                    if (conf_ptrs != nullptr) {
                        const float* conf_img = reinterpret_cast<const float*>(conf_ptrs[gv]);
                        if (conf_img != nullptr && conf_img[px] < -0.5f)
                            continue;
                    }
                    if (carve_depth_edge(depth, cam.width, cam.height, x, y, z_view, 2, depth_edge_relative))
                        continue;
                    const float band = support_band * pc.z;
                    const float base_margin = see_through_margin * pc.z;
                    const float3 ray = normalize_consolidation(delta);
                    const float cosine = fabsf(dot(n, ray));
                    if (fabsf(z_view - pc.z) <= band) {
                        phys_agreed = true;
                        const float cand_w = fmaxf(.15f, cosine) / fmaxf(pc.z, 1e-4f);
                        if (cand_w > phys_w)
                            phys_w = cand_w;
                        if (have_pt_color && cosine >= 0.25f) {
                            const uint8_t* rgb_img = reinterpret_cast<const uint8_t*>(rgb_ptrs[gv]);
                            if (rgb_img != nullptr) {
                                float min_cd = 1e9f, min_lr = 1e9f, min_la = 1e9f;
                                for (int dy = -1; dy <= 1; ++dy) {
                                    for (int dx = -1; dx <= 1; ++dx) {
                                        const int idx = (y + dy) * cam.width + (x + dx);
                                        const float vr = float(rgb_img[3 * idx + 0]);
                                        const float vg = float(rgb_img[3 * idx + 1]);
                                        const float vb = float(rgb_img[3 * idx + 2]);
                                        const float vl = 0.299f * vr + 0.587f * vg + 0.114f * vb;
                                        const float vsum = vr + vg + vb + 24.f;
                                        const float cd = fabsf(p_cr - vr / vsum) +
                                                         fabsf(p_cg - vg / vsum) +
                                                         fabsf(p_cb - vb / vsum);
                                        const float lr = fmaxf((p_luma + 16.f) / (vl + 16.f),
                                                               (vl + 16.f) / (p_luma + 16.f));
                                        const float la = fabsf(p_luma - vl);
                                        if (cd < min_cd)
                                            min_cd = cd;
                                        if (lr < min_lr)
                                            min_lr = lr;
                                        if (la < min_la)
                                            min_la = la;
                                    }
                                }
                                if (min_cd <= 0.18f && min_lr <= 1.70f)
                                    phys_p_ok = true;
                                else if (min_cd > 0.28f || (min_lr > 2.20f && min_la > 60.f))
                                    phys_p_bad = true;
                            }
                        }
                        continue;
                    }
                    if (!(z_view > pc.z + base_margin))
                        continue;
                    // Oblique rays looking cleanly deep behind a fake foreground disc (e.g. across
                    // open spoked wheel gaps or past radial foliage veils) are valid free-space evidence down
                    // to 0.16 cosine when z_view exceeds pc.z by >18% away from depth silhouettes.
                    const bool deep_clear_through = z_view > pc.z * 1.18f;
                    const float eff_grazing = deep_clear_through ? fminf(grazing_cosine, 0.16f) : grazing_cosine;
                    if (eff_grazing > 0 && cosine < eff_grazing)
                        continue;
                    if (carve_depth_edge(depth, cam.width, cam.height, x, y, z_view, depth_edge_px, depth_edge_relative))
                        continue;
                    const float factor =
                        incidence_margin ? (deep_clear_through ? 1.f : 1.f / fmaxf(cosine, fmaxf(grazing_cosine, 1e-3f))) : 1.f;
                    if (z_view > pc.z + base_margin * factor)
                        phys_margin = true;
                }

                if (phys_agreed) {
                    ++agree;
                    if (support_weight)
                        w_agree += phys_w;
                    if (phys_p_ok)
                        ++p_ok;
                    else if (phys_p_bad)
                        ++p_bad;
                } else if (phys_margin) {
                    ++margin;
                    if (phys_sky_margin)
                        ++sky_margin;
                }
                v = group_end;
            }
            if (margin)
                atomicAdd(through_margin + i, margin);
            if (sky_margin && sky_through)
                atomicAdd(sky_through + i, sky_margin);
            if (agree)
                atomicAdd(support + i, agree);
            if (support_weight && w_agree > 0.f)
                atomicAdd(support_weight + i, w_agree);
            if (p_ok && photo_agree)
                atomicAdd(photo_agree + i, p_ok);
            if (p_bad && photo_contra)
                atomicAdd(photo_contra + i, p_bad);
        }
        __global__ void carving_dense_kernel(const float* points, const float* normals, const float* radii, size_t count,
                                             ConsolidationHashPyramid pyramid,
                                             float3 origin, unsigned cell_bound,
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
            const ConsolidationHashView h = consolidation_select_sphere_hash(pyramid, radii[i]);
            const float radius_squared = radii[i] * radii[i];
            int coherent = 0;
            consolidation_visit_sphere_cells(h, p, origin, radii[i], cell_bound, [&](int id) -> bool {
                if (id == int(i))
                    return true;
                const float3 q = make_float3(points[3 * id], points[3 * id + 1], points[3 * id + 2]);
                const float3 d = sub(q, p);
                if (dot(d, d) > radius_squared)
                    return true;
                const float3 qn =
                    normalize_consolidation(make_float3(normals[3 * id], normals[3 * id + 1], normals[3 * id + 2]));
                if (dot(qn, qn) < .5f || fabsf(dot(n0, qn)) < dense_dot)
                    return true;
                return ++coherent < limit;
            });
            if (dense)
                dense[i] = dense_neighbors > 0 && coherent >= dense_neighbors ? 1 : 0;
        }
        __global__ void carving_apply_dense_kernel(const uint8_t* drop_margin, const uint8_t* dense,
                                                   const uint32_t* see_through, const uint32_t* sky_through,
                                                   const uint32_t* support,
                                                   const uint32_t* photo_agree, const uint32_t* photo_contra,
                                                   size_t count, int dense_override_see_through,
                                                   float dense_override_ratio, int sky_min_see_through,
                                                   float sky_see_through_ratio, int photo_min_contra,
                                                   float photo_contra_ratio, uint8_t* drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            if (photo_contra && photo_agree && photo_min_contra > 0) {
                const unsigned pc = photo_contra[i];
                const unsigned pa = photo_agree[i];
                if (pc >= unsigned(photo_min_contra) &&
                    float(pc) >= photo_contra_ratio * fmaxf(float(pa), 1.f)) {
                    drop[i] = 1;
                    return;
                }
            }
            const unsigned through = see_through[i];
            const unsigned agree = support[i];
            if (sky_through && sky_min_see_through > 0) {
                const unsigned st = sky_through[i];
                if (st >= unsigned(sky_min_see_through) &&
                    float(st) >= sky_see_through_ratio * fmaxf(float(agree), 1.f)) {
                    drop[i] = 1;
                    return;
                }
            }
            if (!dense || !dense[i]) {
                drop[i] = drop_margin[i] ? 1 : 0;
                return;
            }
            const bool strong_ghost =
                dense_override_see_through > 0 &&
                through >= unsigned(dense_override_see_through) &&
                float(through) >= dense_override_ratio * fmaxf(float(agree), 1.f);
            drop[i] = strong_ghost ? 1 : 0;
        }
        __global__ void carving_decide_kernel(const uint32_t* see_through, const uint32_t* support, size_t count, int min_see_through,
                                              float ratio, uint8_t* drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const unsigned through = see_through[i], agree = support[i];
            drop[i] = (through >= unsigned(min_see_through) && float(through) >= ratio * float(agree)) ? 1 : 0;
        }
        __global__ void carving_tube_kernel(const float* points, size_t count, const float* cameras,
                                            const float* camera_radii, int camera_count,
                                            float max_segment, const uint32_t* support_count,
                                            const uint32_t* through_margin, uint8_t* drop) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            drop[i] = 0;
            if (camera_count <= 0)
                return;
            // Never carve solid multi-view-verified ground/wall surfaces that have zero see-through.
            if (support_count && through_margin && support_count[i] >= 3u && through_margin[i] == 0u)
                return;
            const float3 p = make_float3(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
            const float max_segment2 = max_segment > 0 ? max_segment * max_segment : 0;
            for (int s = 0; s < camera_count; ++s) {
                const float r = camera_radii[s];
                if (!(r > 0))
                    continue;
                const float3 a = make_float3(cameras[3 * s], cameras[3 * s + 1], cameras[3 * s + 2]);
                const float3 d = sub(p, a);
                if (dot(d, d) <= r * r) {
                    drop[i] = 1;
                    return;
                }
            }
            if (camera_count == 1)
                return;
            for (int s = 0; s < camera_count - 1; ++s) {
                const float r = fminf(camera_radii[s], camera_radii[s + 1]);
                if (!(r > 0))
                    continue;
                const float3 a = make_float3(cameras[3 * s], cameras[3 * s + 1], cameras[3 * s + 2]);
                const float3 b = make_float3(cameras[3 * s + 3], cameras[3 * s + 4], cameras[3 * s + 5]);
                const float3 ab = sub(b, a);
                const float ab2 = dot(ab, ab);
                if (!(ab2 > 0) || (max_segment2 > 0 && ab2 > max_segment2))
                    continue;
                const float3 ap = sub(p, a);
                const float t = fminf(1.f, fmaxf(0.f, dot(ap, ab) / ab2));
                const float3 d = sub(ap, mul(ab, t));
                if (dot(d, d) <= r * r) {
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
        __global__ void consolidation_keep_minor_kernel(const uint8_t* minor, size_t count, int* keep) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                keep[i] = minor[i] ? 0 : 1;
        }
        __global__ void consolidation_compact_stats_kernel(const uint8_t* moved, const float* displacement,
                                                           const int* keep, const int* offsets, size_t count,
                                                           uint8_t* out_moved, float* out_displacement) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count || keep[i] == 0)
                return;
            const int j = offsets[i];
            out_moved[j] = moved[i];
            out_displacement[j] = displacement[i];
        }

        struct CarvingGeometry {
            float height = 0;
            bool height_valid = false;
            float clearance = 0;
            float low_clearance = 0;
            std::vector<float> per_camera_p20;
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
            out.per_camera_p20.assign(cameras.size(), 0.f);
            for (size_t c = 0; c < facing.size(); ++c) {
                auto& dists = facing[c];
                if (dists.size() < 8)
                    continue;
                const size_t p20_idx = std::min(dists.size() - 1, size_t(.20 * double(dists.size() - 1)));
                std::nth_element(dists.begin(), dists.begin() + p20_idx, dists.end());
                out.per_camera_p20[c] = dists[p20_idx];
                const size_t index = std::min(dists.size() - 1, size_t(.05 * double(dists.size() - 1)));
                std::nth_element(dists.begin(), dists.begin() + index, dists.end());
                per_camera.push_back(dists[index]);
            }
            if (!per_camera.empty()) {
                const size_t low_index =
                    std::min(per_camera.size() - 1, size_t(.10 * double(per_camera.size() - 1)));
                std::nth_element(per_camera.begin(), per_camera.begin() + low_index, per_camera.end());
                out.low_clearance = per_camera[low_index];
                out.clearance = median(std::move(per_camera));
            }
            return out;
        }

        Tensor carve_cpu_depth(const DepthFusionInput& view) {
            const size_t pixels = size_t(std::max(0, view.width)) * size_t(std::max(0, view.height));
            if (!pixels)
                return {};
            Tensor depth = view.depth;
            if (view.materialize_depth) {
                depth = view.materialize_depth();
            } else if (view.materialize_depth_normal) {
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

        Tensor carve_cpu_rgb(const DepthFusionInput& view) {
            const size_t pixels = size_t(std::max(0, view.width)) * size_t(std::max(0, view.height));
            if (!pixels)
                return {};
            Tensor rgb = view.rgb;
            if (!rgb.is_valid() && view.materialize_rgb)
                rgb = view.materialize_rgb();
            if (!rgb.is_valid() || rgb.dtype() != DataType::UInt8 || rgb.numel() != pixels * 3)
                return {};
            if (rgb.device() != Device::CPU)
                rgb = rgb.to(Device::CPU);
            if (!rgb.is_contiguous())
                rgb = rgb.contiguous();
            return rgb;
        }

        Tensor carve_cpu_sky_mask(const DepthFusionInput& view) {
            const size_t pixels = size_t(std::max(0, view.width)) * size_t(std::max(0, view.height));
            if (!pixels || !view.materialize_sky_mask)
                return {};
            Tensor mask = view.materialize_sky_mask();
            if (!mask.is_valid() || mask.numel() != pixels)
                return {};
            if (mask.device() != Device::CPU)
                mask = mask.to(Device::CPU);
            if (!mask.is_contiguous())
                mask = mask.contiguous();
            auto binary = Tensor::empty_unpinned({size_t(view.height), size_t(view.width)}, DataType::UInt8);
            uint8_t* dst = binary.ptr<uint8_t>();
            size_t sky_pixels = 0;
            if (mask.dtype() == DataType::UInt8) {
                const uint8_t* src = mask.ptr<uint8_t>();
                uint8_t max_val = 0;
                for (size_t i = 0; i < pixels; ++i)
                    max_val = std::max(max_val, src[i]);
                if (max_val == 0)
                    return {};
                const uint8_t threshold = max_val <= 1u ? uint8_t{1} : uint8_t{242};
                for (size_t i = 0; i < pixels; ++i) {
                    const uint8_t is_sky = src[i] >= threshold ? uint8_t{1} : uint8_t{0};
                    dst[i] = is_sky;
                    sky_pixels += is_sky;
                }
            } else if (mask.dtype() == DataType::Float32) {
                const float* src = mask.ptr<float>();
                for (size_t i = 0; i < pixels; ++i) {
                    const float v = src[i];
                    const uint8_t is_sky = (std::isfinite(v) && v >= 0.95f) ? uint8_t{1} : uint8_t{0};
                    dst[i] = is_sky;
                    sky_pixels += is_sky;
                }
            } else {
                return {};
            }
            return sky_pixels > 0 ? binary : Tensor{};
        }

#include "tsdf_surface.inl"
    } // namespace

    bool reconstructTsdfSurface(DepthFusionResult& result, std::span<const DepthFusionInput> views,
                                const float scene_span, std::stop_token stop) {
        const auto stream = current_stream();
        if (result.points.is_valid())
            home_cuda(result.points, stream);
        if (result.normals.is_valid())
            home_cuda(result.normals, stream);
        if (result.colors.is_valid())
            home_cuda(result.colors, stream);
        return build_tsdf_surface(result, views, scene_span, stream, stop);
    }

    void consolidateDepthSurface(DepthFusionResult& result, std::span<const glm::vec3> camera_centers,
                                 float scene_span, std::stop_token stop,
                                 const SurfaceConsolidationParameters& parameters,
                                 std::span<const DepthFusionInput> views) {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        size_t count = result.points.is_valid() ? result.points.shape()[0] : 0;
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
               !(parameters.carve_dense_normal_dot > 0 && parameters.carve_dense_normal_dot <= 1.f) ||
               parameters.carve_dense_override_see_through < 0 ||
               (parameters.carve_dense_override_see_through > 0 &&
                !(parameters.carve_dense_override_ratio >= 1.f)) ||
               parameters.carve_sky_min_see_through < 0 ||
               (parameters.carve_sky_min_see_through > 0 &&
                !(parameters.carve_sky_see_through_ratio > 0.f && std::isfinite(parameters.carve_sky_see_through_ratio))))) ||
             parameters.tube_height_fraction < 0);
        const bool invalid_removal = parameters.remove_outliers &&
                                     (!(parameters.minor_mode_share > 0 && parameters.minor_mode_share < .5f) ||
                                      !(parameters.minor_mode_overlap > 0 && parameters.minor_mode_overlap <= 1.f) ||
                                      !(parameters.sparse_neighbor_percentile > 0 && parameters.sparse_neighbor_percentile < .5f) ||
                                      parameters.sparse_neighbor_cap < 1 || invalid_carving);
        if (camera_centers.empty() || !(parameters.radius_fraction > 0) ||
            !(parameters.normal_radius_fraction > 0) || !(parameters.separation_fraction > 0) ||
            !(parameters.cell_percentile > 0 && parameters.cell_percentile < 1) || parameters.cell_point_bound < 8 ||
            !std::isfinite(scene_span) || scene_span <= 0 || invalid_removal)
            throw std::invalid_argument("Invalid surface consolidation settings");
        if (stop.stop_requested())
            return;
        const auto started = std::chrono::steady_clock::now();
        const auto stream = current_stream();
        std::array<size_t, 4> tsdf_level_points{};
        if (parameters.remove_outliers && views.size() >= 2 &&
            reconstructTsdfSurface(result, views, scene_span, stop)) {
            tsdf_level_points = result.surface_consolidation.tsdf_level_points;
            count = result.points.shape()[0];
            if (count == 0) {
                result.surface_consolidation.seconds = std::chrono::duration<double>(
                                                           std::chrono::steady_clock::now() - started)
                                                           .count();
                return;
            }
        }
        if (stop.stop_requested())
            return;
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
        const float p20_range = percentile(.20);
        const float median_range = percentile(.5);
        const float percentile_range = percentile(parameters.cell_percentile);
        const float far_p95_range = percentile(.95);
        // Geometric spatial hash pyramid (2.6x step from foreground p20 to far background):
        // keeps cylinder lookup boxes compact (3x3x3..4x4x4) and memory bounded across scales.
        const float base_range = std::max(p20_range, 0.45f * median_range);
        const float cell_side_base = std::max(parameters.radius_fraction * base_range, scene_span * 1e-5f);
        const float target_max_tan =
            parameters.radius_fraction * std::min(std::max({percentile_range, far_p95_range, 2.5f * median_range}), 8.0f * median_range);
        std::vector<float> pyramid_cell_sides;
        pyramid_cell_sides.reserve(kMaxConsolidationHashLevels);
        pyramid_cell_sides.push_back(cell_side_base);
        while (int(pyramid_cell_sides.size()) < kMaxConsolidationHashLevels &&
               pyramid_cell_sides.back() * 1.15f < target_max_tan) {
            pyramid_cell_sides.push_back(pyramid_cell_sides.back() * 2.6f);
        }
        const float cell_side_top = pyramid_cell_sides.back();
        const float max_supported_tan_radius = cell_side_top * 1.15f;
        auto radii = Tensor::empty({count}, Device::CUDA);
        home_cuda(radii, stream);
        consolidation_radius_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
            ranges.ptr<float>(), count, parameters.radius_fraction, max_supported_tan_radius, radii.ptr<float>());
        check(cudaGetLastError());

        struct PointHashLevel {
            Tensor sorted_indices, unique_keys, starts;
            int unique_count = 0;
            float cell_side = 0.f;
            size_t bytes() const {
                return (sorted_indices.is_valid() ? sorted_indices.bytes() : 0) +
                       (unique_keys.is_valid() ? unique_keys.bytes() : 0) +
                       (starts.is_valid() ? starts.bytes() : 0);
            }
            ConsolidationHashView view() const {
                return ConsolidationHashView{
                    unique_keys.is_valid() ? unique_keys.ptr<int64_t>() : nullptr,
                    starts.is_valid() ? starts.ptr<int>() : nullptr,
                    sorted_indices.is_valid() ? sorted_indices.ptr<int>() : nullptr,
                    unique_count,
                    cell_side,
                };
            }
        };
        std::array<PointHashLevel, kMaxConsolidationHashLevels> hash_levels;
        int hash_level_count = int(pyramid_cell_sides.size());
        auto make_pyramid = [&]() -> ConsolidationHashPyramid {
            ConsolidationHashPyramid p{};
            p.count = hash_level_count;
            for (int lvl = 0; lvl < hash_level_count; ++lvl)
                p.levels[lvl] = hash_levels[lvl].view();
            return p;
        };
        size_t live_extra_bytes = bounds_gpu.bytes() + camera_cpu.bytes() + cameras.bytes() + camera_keys.bytes() +
                                  camera_indices.bytes() + camera_unique.bytes() + camera_starts.bytes() + ranges.bytes() +
                                  radii.bytes() + camera_ids.bytes();
        size_t peak_extra_bytes = live_extra_bytes;
        auto note_live = [&](size_t delta) {
            live_extra_bytes += delta;
            peak_extra_bytes = std::max(peak_extra_bytes, live_extra_bytes);
        };
        auto note_free = [&](size_t delta) {
            live_extra_bytes = live_extra_bytes > delta ? (live_extra_bytes - delta) : 0;
        };
        // Release camera-hash scratch buffers now that ranges and camera_ids are populated.
        note_free(bounds_gpu.bytes() + camera_cpu.bytes() + camera_keys.bytes() + camera_indices.bytes() +
                  camera_unique.bytes() + camera_starts.bytes());
        bounds_gpu = {};
        camera_cpu = {};
        camera_keys = {};
        camera_indices = {};
        camera_unique = {};
        camera_starts = {};

        auto rebuild_point_hash = [&](const float* pts_ptr, size_t n) {
            block_count = (n + block_size - 1) / block_size;
            for (int lvl = 0; lvl < hash_level_count; ++lvl) {
                note_free(hash_levels[lvl].bytes());
                hash_levels[lvl] = {};
            }
            // Reuse a single pair of scratch buffers across all pyramid levels and
            // build unique_keys + starts in one coalesced boundary scan.
            auto sort_keys_scratch = Tensor::empty({n}, Device::CUDA, DataType::Int64);
            auto boundary_offsets_scratch = Tensor::empty({n + 1}, Device::CUDA, DataType::Int32);
            home_cuda(sort_keys_scratch, stream);
            home_cuda(boundary_offsets_scratch, stream);
            const size_t scratch_bytes = sort_keys_scratch.bytes() + boundary_offsets_scratch.bytes();
            note_live(scratch_bytes);
            const size_t n_blocks = (n + block_size - 1) / block_size;
            const size_t boundary_blocks = (n + 1 + block_size - 1) / block_size;
            for (int lvl = 0; lvl < hash_level_count; ++lvl) {
                auto& level = hash_levels[lvl];
                const float cs = pyramid_cell_sides[lvl];
                level.cell_side = cs;
                level.sorted_indices = Tensor::empty({n}, Device::CUDA, DataType::Int32);
                home_cuda(level.sorted_indices, stream);
                consolidation_keys_kernel<<<unsigned(n_blocks), unsigned(block_size), 0, stream>>>(
                    pts_ptr, n, origin, cs, sort_keys_scratch.ptr<int64_t>(), level.sorted_indices.ptr<int>());
                check(cudaGetLastError());
                auto key_begin = thrust::device_pointer_cast(sort_keys_scratch.ptr<int64_t>());
                auto index_begin = thrust::device_pointer_cast(level.sorted_indices.ptr<int>());
                thrust::stable_sort_by_key(policy, key_begin, key_begin + n, index_begin);
                mark_sorted_key_boundaries_kernel<<<unsigned(boundary_blocks), unsigned(block_size), 0, stream>>>(
                    sort_keys_scratch.ptr<int64_t>(), n, boundary_offsets_scratch.ptr<int>());
                check(cudaGetLastError());
                auto off_begin = thrust::device_pointer_cast(boundary_offsets_scratch.ptr<int>());
                thrust::exclusive_scan(policy, off_begin, off_begin + n + 1, off_begin);
                int unique_count = 0;
                check(cudaMemcpyAsync(&unique_count, boundary_offsets_scratch.ptr<int>() + n, sizeof(unique_count),
                                      cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                level.unique_count = unique_count;
                level.unique_keys = Tensor::empty({size_t(std::max(1, level.unique_count))}, Device::CUDA, DataType::Int64);
                level.starts = Tensor::empty({size_t(level.unique_count) + 1}, Device::CUDA, DataType::Int32);
                home_cuda(level.unique_keys, stream);
                home_cuda(level.starts, stream);
                if (level.unique_count > 0) {
                    scatter_unique_cells_kernel<<<unsigned(n_blocks), unsigned(block_size), 0, stream>>>(
                        sort_keys_scratch.ptr<int64_t>(), boundary_offsets_scratch.ptr<int>(), n,
                        level.unique_keys.ptr<int64_t>(), level.starts.ptr<int>());
                    check(cudaGetLastError());
                }
                const int count_as_int = int(n);
                check(cudaMemcpyAsync(level.starts.ptr<int>() + level.unique_count, &count_as_int, sizeof(count_as_int),
                                      cudaMemcpyHostToDevice, stream));
                note_live(level.bytes());
            }
            check(cudaStreamSynchronize(stream));
            note_free(scratch_bytes);
        };
        rebuild_point_hash(result.points.ptr<float>(), count);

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
            const size_t remove_scope_base = live_extra_bytes;
            auto see_drop = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
            auto tube_drop = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
            home_cuda(see_drop, stream);
            home_cuda(tube_drop, stream);
            note_live(see_drop.bytes() + tube_drop.bytes());
            const auto carve_started = std::chrono::steady_clock::now();
            size_t carving_extra = see_drop.bytes() + tube_drop.bytes();
            const bool run_carving = parameters.carve_visibility || parameters.tube_height_fraction > 0;
            CarvingGeometry geometry;
            float tube_max_segment = 0.f;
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
                const size_t sample_bytes = sample_points.bytes() + sample_normals.bytes() + sample_ids.bytes();
                carving_extra = std::max(carving_extra, see_drop.bytes() + tube_drop.bytes() + sample_bytes);
                note_live(sample_bytes);
                sample_points = {};
                sample_normals = {};
                sample_ids = {};
                note_free(sample_bytes);
                geometry = estimate_carving_geometry(
                    camera_centers, sample_points_cpu.ptr<float>(), sample_normals_cpu.ptr<float>(), sample_ids_cpu.ptr<int>(),
                    samples, median_range, scene_span, parameters.up_hint);
                carving_up_source = geometry.up_source;
                carving_height = double(geometry.height);
                carving_height_valid = geometry.height_valid;
                carving_clearance = double(geometry.clearance);
                if (parameters.tube_height_fraction > 0) {
                    const double height_radius = double(parameters.tube_height_fraction) * carving_height;
                    const double safe_clearance =
                        geometry.low_clearance > 0 ? double(geometry.low_clearance) : double(geometry.clearance);
                    const double clearance_cap = safe_clearance > 0 ? .4 * safe_clearance : 0.;
                    if (geometry.height_valid && height_radius > 0) {
                        carving_tube_radius = height_radius;
                        carving_tube_radius_source = "height";
                        if (clearance_cap > 0 && clearance_cap < carving_tube_radius) {
                            carving_tube_radius = clearance_cap;
                            carving_tube_radius_source = "clearance";
                        }
                    } else if (clearance_cap > 0) {
                        carving_tube_radius = clearance_cap;
                        carving_tube_radius_source = "clearance";
                    }
                }
                if (carving_tube_radius > 0) {
                    float step_cap = 4.f * float(carving_tube_radius);
                    if (camera_centers.size() >= 2) {
                        std::vector<float> steps;
                        steps.reserve(camera_centers.size() - 1);
                        for (size_t s = 0; s + 1 < camera_centers.size(); ++s) {
                            const float step = glm::length(camera_centers[s + 1] - camera_centers[s]);
                            if (std::isfinite(step) && step > 1e-6f)
                                steps.push_back(step);
                        }
                        if (!steps.empty()) {
                            const size_t mid = steps.size() / 2;
                            std::nth_element(steps.begin(), steps.begin() + mid, steps.end());
                            step_cap = std::max(step_cap, 4.f * steps[mid]);
                        }
                    }
                    tube_max_segment =
                        geometry.height_valid ? std::min(1.5f * float(carving_height), step_cap) : step_cap;
                }
            }
            Tensor through_margin, sky_through, support_count, support_weight, photo_agree, photo_contra, dense;
            if (parameters.carve_visibility && !views.empty()) {
                const bool use_photo_carve = parameters.carve_photometric && result.colors.is_valid();
                const bool use_sky_carve =
                    parameters.carve_sky_min_see_through > 0 &&
                    std::any_of(views.begin(), views.end(), [](const DepthFusionInput& v) { return bool(v.materialize_sky_mask); });
                const bool use_conf_carve = std::any_of(views.begin(), views.end(), [](const DepthFusionInput& v) {
                    return v.confidence.is_valid() && v.confidence.dtype() == DataType::Float32;
                });
                const size_t per_point_bytes =
                    count * (sizeof(uint32_t) * (2u + (use_photo_carve ? 2u : 0u) + (use_sky_carve ? 1u : 0u)) +
                             sizeof(float) + 2u);
                size_t depth_budget = 512ull << 20;
                bool carve_vram_ok = true;
                size_t free_vram = 0, total_vram = 0;
                if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 0) {
                    const size_t safety_reserve = std::max<size_t>(96ull << 20, free_vram / 5);
                    if (free_vram <= per_point_bytes + safety_reserve + (16ull << 20)) {
                        core::Tensor::trim_memory_pool();
                        (void)cudaMemGetInfo(&free_vram, &total_vram);
                    }
                    if (free_vram <= per_point_bytes + safety_reserve + (16ull << 20)) {
                        LOG_WARN("Visibility carving skipped: insufficient free VRAM (%.1f MiB for %.1f MiB state)",
                                 double(free_vram) / double(1ull << 20),
                                 double(per_point_bytes) / double(1ull << 20));
                        carve_vram_ok = false;
                    } else {
                        const size_t avail = free_vram - per_point_bytes - safety_reserve;
                        depth_budget = std::clamp<size_t>(avail / 2, 16ull << 20, 512ull << 20);
                    }
                }
                if (carve_vram_ok) {
                    try {
                        through_margin = Tensor::zeros({count}, Device::CUDA, DataType::UInt32);
                        support_count = Tensor::zeros({count}, Device::CUDA, DataType::UInt32);
                        support_weight = Tensor::zeros({count}, Device::CUDA, DataType::Float32);
                        if (use_photo_carve) {
                            photo_agree = Tensor::zeros({count}, Device::CUDA, DataType::UInt32);
                            photo_contra = Tensor::zeros({count}, Device::CUDA, DataType::UInt32);
                            home_cuda(photo_agree, stream);
                            home_cuda(photo_contra, stream);
                        }
                        if (use_sky_carve) {
                            sky_through = Tensor::zeros({count}, Device::CUDA, DataType::UInt32);
                            home_cuda(sky_through, stream);
                        }
                        for (auto* tensor : {&through_margin, &support_count, &support_weight})
                            home_cuda(*tensor, stream);
                        const size_t photo_bytes = use_photo_carve ? (photo_agree.bytes() + photo_contra.bytes()) : 0;
                        const size_t sky_bytes = use_sky_carve ? sky_through.bytes() : 0;
                        note_live(through_margin.bytes() + sky_bytes + support_count.bytes() + support_weight.bytes() + photo_bytes);
                        carving_extra = std::max(carving_extra, see_drop.bytes() + tube_drop.bytes() + through_margin.bytes() +
                                                                    sky_bytes + support_count.bytes() + support_weight.bytes() + photo_bytes);
                        std::vector<int> carve_phys_ids(views.size(), 0);
                        std::map<std::pair<double, int>, int> carve_phys_map;
                        int next_carve_phys = 0;
                        for (size_t vi = 0; vi < views.size(); ++vi) {
                            const auto& v = views[vi];
                            if (std::isfinite(v.timestamp)) {
                                const auto [entry, inserted] =
                                    carve_phys_map.emplace(std::make_pair(v.timestamp, v.lens_index), next_carve_phys);
                                if (inserted)
                                    ++next_carve_phys;
                                carve_phys_ids[vi] = entry->second;
                            } else {
                                carve_phys_ids[vi] = next_carve_phys++;
                            }
                        }
                        std::vector<size_t> carve_order(views.size());
                        std::iota(carve_order.begin(), carve_order.end(), size_t{0});
                        std::stable_sort(carve_order.begin(), carve_order.end(),
                                         [&](const size_t a, const size_t b) { return carve_phys_ids[a] < carve_phys_ids[b]; });
                        const float margin = std::max(parameters.carve_see_through_margin,
                                                      parameters.carve_support_band * parameters.carve_support_band_safety);
                        size_t begin = 0;
                        while (begin < carve_order.size() && !stop.stop_requested()) {
                            size_t batch_bytes = 0;
                            std::vector<Tensor> gpu_depths;
                            std::vector<Tensor> gpu_rgbs;
                            std::vector<Tensor> gpu_masks;
                            std::vector<Tensor> gpu_confs;
                            std::vector<CarveCamera> batch_cameras;
                            std::vector<unsigned long long> depth_ptrs;
                            std::vector<unsigned long long> rgb_ptrs;
                            std::vector<unsigned long long> mask_ptrs;
                            std::vector<unsigned long long> conf_ptrs;
                            std::vector<Tensor> cpu_keep;
                            size_t end = begin;
                            while (end < carve_order.size()) {
                                const int phys = carve_phys_ids[carve_order[end]];
                                size_t group_end = end + 1;
                                while (group_end < carve_order.size() && carve_phys_ids[carve_order[group_end]] == phys)
                                    ++group_end;
                                size_t group_bytes = 0;
                                for (size_t gi = end; gi < group_end; ++gi) {
                                    const auto& gv = views[carve_order[gi]];
                                    const size_t pixels = size_t(std::max(0, gv.width)) * size_t(std::max(0, gv.height));
                                    group_bytes += pixels * (sizeof(float) + (use_photo_carve ? 3u : 0u) +
                                                             (use_sky_carve ? 1u : 0u) + (use_conf_carve ? sizeof(float) : 0u));
                                }
                                if (end > begin && batch_bytes + group_bytes > depth_budget)
                                    break;
                                for (size_t gi = end; gi < group_end; ++gi) {
                                    const size_t vi = carve_order[gi];
                                    const auto& view = views[vi];
                                    const size_t pixels = size_t(std::max(0, view.width)) * size_t(std::max(0, view.height));
                                    if (pixels == 0)
                                        continue;
                                    Tensor cpu_depth = carve_cpu_depth(view);
                                    if (!cpu_depth.is_valid())
                                        continue;
                                    cpu_keep.push_back(cpu_depth);
                                    Tensor gpu_depth = cpu_depth.to(Device::CUDA, stream);
                                    home_cuda(gpu_depth, stream);
                                    unsigned long long rgb_addr = 0;
                                    if (use_photo_carve) {
                                        Tensor cpu_rgb = carve_cpu_rgb(view);
                                        if (cpu_rgb.is_valid()) {
                                            cpu_keep.push_back(cpu_rgb);
                                            Tensor gpu_rgb = cpu_rgb.to(Device::CUDA, stream);
                                            home_cuda(gpu_rgb, stream);
                                            rgb_addr = reinterpret_cast<unsigned long long>(gpu_rgb.ptr<uint8_t>());
                                            gpu_rgbs.push_back(std::move(gpu_rgb));
                                        }
                                    }
                                    unsigned long long mask_addr = 0;
                                    if (use_sky_carve) {
                                        Tensor cpu_mask = carve_cpu_sky_mask(view);
                                        if (cpu_mask.is_valid()) {
                                            cpu_keep.push_back(cpu_mask);
                                            Tensor gpu_mask = cpu_mask.to(Device::CUDA, stream);
                                            home_cuda(gpu_mask, stream);
                                            mask_addr = reinterpret_cast<unsigned long long>(gpu_mask.ptr<uint8_t>());
                                            gpu_masks.push_back(std::move(gpu_mask));
                                        }
                                    }
                                    unsigned long long conf_addr = 0;
                                    if (use_conf_carve && view.confidence.is_valid() &&
                                        view.confidence.dtype() == DataType::Float32 &&
                                        view.confidence.numel() == pixels) {
                                        Tensor cpu_conf = view.confidence.device() == Device::CPU
                                                              ? view.confidence.contiguous()
                                                              : view.confidence.cpu().contiguous();
                                        cpu_keep.push_back(cpu_conf);
                                        Tensor gpu_conf = cpu_conf.to(Device::CUDA, stream);
                                        home_cuda(gpu_conf, stream);
                                        conf_addr = reinterpret_cast<unsigned long long>(gpu_conf.ptr<float>());
                                        gpu_confs.push_back(std::move(gpu_conf));
                                    }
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
                                    camera.physical_image = carve_phys_ids[vi];
                                    depth_ptrs.push_back(reinterpret_cast<unsigned long long>(gpu_depth.ptr<float>()));
                                    rgb_ptrs.push_back(rgb_addr);
                                    mask_ptrs.push_back(mask_addr);
                                    conf_ptrs.push_back(conf_addr);
                                    batch_cameras.push_back(camera);
                                    gpu_depths.push_back(std::move(gpu_depth));
                                }
                                batch_bytes += group_bytes;
                                end = group_end;
                            }
                            begin = end;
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
                            Tensor rgb_ptr_cpu, rgb_ptr_gpu;
                            if (use_photo_carve) {
                                rgb_ptr_cpu = Tensor::empty({rgb_ptrs.size()}, Device::CPU, DataType::Int64);
                                std::memcpy(rgb_ptr_cpu.ptr<int64_t>(), rgb_ptrs.data(), rgb_ptrs.size() * sizeof(unsigned long long));
                                rgb_ptr_gpu = rgb_ptr_cpu.to(Device::CUDA, stream);
                                home_cuda(rgb_ptr_gpu, stream);
                            }
                            Tensor mask_ptr_cpu, mask_ptr_gpu;
                            if (use_sky_carve) {
                                mask_ptr_cpu = Tensor::empty({mask_ptrs.size()}, Device::CPU, DataType::Int64);
                                std::memcpy(mask_ptr_cpu.ptr<int64_t>(), mask_ptrs.data(), mask_ptrs.size() * sizeof(unsigned long long));
                                mask_ptr_gpu = mask_ptr_cpu.to(Device::CUDA, stream);
                                home_cuda(mask_ptr_gpu, stream);
                            }
                            Tensor conf_ptr_cpu, conf_ptr_gpu;
                            if (use_conf_carve) {
                                conf_ptr_cpu = Tensor::empty({conf_ptrs.size()}, Device::CPU, DataType::Int64);
                                std::memcpy(conf_ptr_cpu.ptr<int64_t>(), conf_ptrs.data(), conf_ptrs.size() * sizeof(unsigned long long));
                                conf_ptr_gpu = conf_ptr_cpu.to(Device::CUDA, stream);
                                home_cuda(conf_ptr_gpu, stream);
                            }
                            const size_t batch_live = camera_cpu.bytes() + camera_gpu.bytes() + ptr_cpu.bytes() + ptr_gpu.bytes() +
                                                      (use_photo_carve ? (rgb_ptr_cpu.bytes() + rgb_ptr_gpu.bytes()) : 0) +
                                                      (use_sky_carve ? (mask_ptr_cpu.bytes() + mask_ptr_gpu.bytes()) : 0) +
                                                      (use_conf_carve ? (conf_ptr_cpu.bytes() + conf_ptr_gpu.bytes()) : 0) + batch_bytes;
                            note_live(batch_live);
                            carving_extra =
                                std::max(carving_extra, see_drop.bytes() + tube_drop.bytes() + through_margin.bytes() + sky_bytes +
                                                            support_count.bytes() + support_weight.bytes() + photo_bytes +
                                                            camera_gpu.bytes() + ptr_gpu.bytes() + batch_bytes);
                            carving_visibility_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                                result.points.ptr<float>(), result.normals.ptr<float>(),
                                use_photo_carve ? result.colors.ptr<float>() : nullptr,
                                ranges.ptr<float>(), count,
                                reinterpret_cast<const CarveCamera*>(camera_gpu.data_ptr()),
                                reinterpret_cast<const unsigned long long*>(ptr_gpu.ptr<int64_t>()),
                                use_photo_carve ? reinterpret_cast<const unsigned long long*>(rgb_ptr_gpu.ptr<int64_t>()) : nullptr,
                                use_sky_carve ? reinterpret_cast<const unsigned long long*>(mask_ptr_gpu.ptr<int64_t>()) : nullptr,
                                use_conf_carve ? reinterpret_cast<const unsigned long long*>(conf_ptr_gpu.ptr<int64_t>()) : nullptr,
                                int(batch_cameras.size()),
                                parameters.carve_max_range_multiple, median_range, parameters.carve_support_band, margin,
                                parameters.carve_grazing_cosine, parameters.carve_depth_edge_px, parameters.carve_depth_edge_relative,
                                parameters.carve_incidence_margin ? 1 : 0, through_margin.ptr<uint32_t>(),
                                use_sky_carve ? sky_through.ptr<uint32_t>() : nullptr,
                                support_count.ptr<uint32_t>(), support_weight.ptr<float>(),
                                use_photo_carve ? photo_agree.ptr<uint32_t>() : nullptr,
                                use_photo_carve ? photo_contra.ptr<uint32_t>() : nullptr);
                            check(cudaGetLastError());
                            check(cudaStreamSynchronize(stream));
                            note_free(batch_live);
                        }
                        if (!stop.stop_requested()) {
                            auto drop_margin = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
                            home_cuda(drop_margin, stream);
                            note_live(drop_margin.bytes());
                            carving_extra = std::max(carving_extra, see_drop.bytes() + tube_drop.bytes() + through_margin.bytes() +
                                                                        sky_bytes + support_count.bytes() + support_weight.bytes() + photo_bytes + drop_margin.bytes());
                            carving_decide_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                                through_margin.ptr<uint32_t>(), support_count.ptr<uint32_t>(), count, parameters.carve_min_see_through,
                                parameters.carve_see_through_ratio, drop_margin.ptr<uint8_t>());
                            check(cudaGetLastError());
                            if (parameters.carve_dense_neighbors > 0) {
                                dense = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
                                home_cuda(dense, stream);
                                note_live(dense.bytes());
                                carving_extra = std::max(carving_extra, see_drop.bytes() + tube_drop.bytes() + through_margin.bytes() +
                                                                            sky_bytes + support_count.bytes() + support_weight.bytes() + photo_bytes +
                                                                            drop_margin.bytes() + dense.bytes());
                                carving_dense_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                                    result.points.ptr<float>(), result.normals.ptr<float>(), radii.ptr<float>(), count,
                                    make_pyramid(), origin,
                                    parameters.cell_point_bound, parameters.carve_dense_neighbors,
                                    parameters.carve_dense_normal_dot, dense.ptr<uint8_t>(), nullptr, 0);
                                check(cudaGetLastError());
                                carving_apply_dense_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                                    drop_margin.ptr<uint8_t>(), dense.ptr<uint8_t>(), through_margin.ptr<uint32_t>(),
                                    use_sky_carve ? sky_through.ptr<uint32_t>() : nullptr,
                                    support_count.ptr<uint32_t>(),
                                    use_photo_carve ? photo_agree.ptr<uint32_t>() : nullptr,
                                    use_photo_carve ? photo_contra.ptr<uint32_t>() : nullptr,
                                    count, parameters.carve_dense_override_see_through,
                                    parameters.carve_dense_override_ratio, parameters.carve_sky_min_see_through,
                                    parameters.carve_sky_see_through_ratio, parameters.carve_photo_min_contra,
                                    parameters.carve_photo_contra_ratio, see_drop.ptr<uint8_t>());
                                check(cudaGetLastError());
                                note_free(dense.bytes());
                                dense = {};
                            } else if (use_photo_carve || use_sky_carve) {
                                carving_apply_dense_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                                    drop_margin.ptr<uint8_t>(), nullptr, through_margin.ptr<uint32_t>(),
                                    use_sky_carve ? sky_through.ptr<uint32_t>() : nullptr,
                                    support_count.ptr<uint32_t>(),
                                    use_photo_carve ? photo_agree.ptr<uint32_t>() : nullptr,
                                    use_photo_carve ? photo_contra.ptr<uint32_t>() : nullptr,
                                    count, parameters.carve_dense_override_see_through,
                                    parameters.carve_dense_override_ratio, parameters.carve_sky_min_see_through,
                                    parameters.carve_sky_see_through_ratio, parameters.carve_photo_min_contra,
                                    parameters.carve_photo_contra_ratio, see_drop.ptr<uint8_t>());
                                check(cudaGetLastError());
                            } else {
                                check(cudaMemcpyAsync(see_drop.data_ptr(), drop_margin.data_ptr(), see_drop.bytes(),
                                                      cudaMemcpyDeviceToDevice, stream));
                            }
                            check(cudaStreamSynchronize(stream));
                            note_free(drop_margin.bytes());
                        }
                        if (use_sky_carve) {
                            note_free(sky_bytes);
                            sky_through = {};
                        }
                        if (use_photo_carve) {
                            note_free(photo_bytes);
                            photo_agree = {};
                            photo_contra = {};
                        }
                    } catch (const std::exception& error) {
                        if (!is_allocation_exception(error))
                            throw;
                        (void)cudaGetLastError();
                        through_margin = {};
                        sky_through = {};
                        support_count = {};
                        support_weight = {};
                        photo_agree = {};
                        photo_contra = {};
                        dense = {};
                        (void)cudaMemsetAsync(see_drop.data_ptr(), 0, see_drop.bytes(), stream);
                        core::Tensor::trim_memory_pool();
                        LOG_WARN("Visibility carving skipped after allocation failure (%s); retaining surface",
                                 error.what());
                    }
                }
            }
            if (carving_tube_radius > 0 && !stop.stop_requested()) {
                std::vector<float> per_cam_radii(static_cast<size_t>(camera_count),
                                                 static_cast<float>(carving_tube_radius));
                for (size_t c = 0; c < size_t(camera_count) && c < geometry.per_camera_p20.size(); ++c) {
                    if (geometry.per_camera_p20[c] > 0.f)
                        per_cam_radii[c] = std::min(per_cam_radii[c], 0.40f * geometry.per_camera_p20[c]);
                }
                auto cam_radii_cpu = Tensor::from_vector(per_cam_radii, {size_t(camera_count)}, Device::CPU);
                auto cam_radii_gpu = cam_radii_cpu.to(Device::CUDA, stream);
                home_cuda(cam_radii_gpu, stream);
                carving_tube_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                    result.points.ptr<float>(), count, cameras.ptr<float>(), cam_radii_gpu.ptr<float>(),
                    camera_count, tube_max_segment,
                    support_count.is_valid() ? support_count.ptr<uint32_t>() : nullptr,
                    through_margin.is_valid() ? through_margin.ptr<uint32_t>() : nullptr,
                    tube_drop.ptr<uint8_t>());
                check(cudaGetLastError());
                check(cudaStreamSynchronize(stream));
            }
            carving_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - carve_started).count();
            carving_peak_extra = carving_extra;
            auto neighbor_counts = Tensor::zeros({count}, Device::CUDA, DataType::Int32);
            auto minor_drop = Tensor::zeros({count}, Device::CUDA, DataType::UInt8);
            home_cuda(neighbor_counts, stream);
            home_cuda(minor_drop, stream);
            note_live(neighbor_counts.bytes() + minor_drop.bytes());
            consolidation_mark_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                result.points.ptr<float>(), result.normals.ptr<float>(), result.colors.ptr<float>(), count,
                ranges.ptr<float>(), radii.ptr<float>(), make_pyramid(), origin,
                parameters.normal_radius_fraction, parameters.separation_fraction, parameters.cell_point_bound,
                parameters.minor_mode_share, parameters.minor_mode_overlap,
                through_margin.is_valid() ? through_margin.ptr<uint32_t>() : nullptr,
                support_count.is_valid() ? support_count.ptr<uint32_t>() : nullptr,
                support_weight.is_valid() ? support_weight.ptr<float>() : nullptr,
                neighbor_counts.ptr<int>(), minor_drop.ptr<uint8_t>());
            check(cudaGetLastError());
            // Release carving visibility maps once minor_drop has been computed.
            if (through_margin.is_valid()) {
                note_free(through_margin.bytes() + support_count.bytes() + support_weight.bytes());
                through_margin = {};
                support_count = {};
                support_weight = {};
            }
            auto histogram = Tensor::zeros({size_t(kConsolidationCountBins)}, Device::CUDA, DataType::UInt32);
            home_cuda(histogram, stream);
            note_live(histogram.bytes());
            consolidation_count_histogram_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                neighbor_counts.ptr<int>(), count, histogram.ptr<uint32_t>());
            check(cudaGetLastError());
            const auto histogram_cpu = histogram.to(Device::CPU).contiguous();
            note_free(histogram.bytes());
            histogram = {};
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
            note_live(free_drop.bytes() + candidate_counter.bytes());
            consolidation_free_space_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                result.points.ptr<float>(), result.normals.ptr<float>(), count, ranges.ptr<float>(), radii.ptr<float>(),
                neighbor_counts.ptr<int>(), camera_ids.ptr<int>(), cameras.ptr<float>(),
                make_pyramid(), origin, parameters.cell_point_bound,
                sparse_threshold, parameters.free_space_ray_steps, scene_span, free_drop.ptr<uint8_t>(),
                candidate_counter.ptr<uint32_t>());
            check(cudaGetLastError());
            auto keep = Tensor::empty({count}, Device::CUDA, DataType::Int32);
            home_cuda(keep, stream);
            note_live(keep.bytes());
            consolidation_keep_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                minor_drop.ptr<uint8_t>(), free_drop.ptr<uint8_t>(), see_drop.ptr<uint8_t>(), tube_drop.ptr<uint8_t>(), count,
                keep.ptr<int>());
            check(cudaGetLastError());
            auto offsets = Tensor::empty({count}, Device::CUDA, DataType::Int32);
            home_cuda(offsets, stream);
            note_live(offsets.bytes());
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
            // Release mask/count temporaries before allocating compacted buffers.
            see_drop = {};
            tube_drop = {};
            neighbor_counts = {};
            minor_drop = {};
            free_drop = {};
            candidate_counter = {};
            live_extra_bytes = remove_scope_base + keep.bytes() + offsets.bytes();
            if (working_count != count) {
                auto compact_points = Tensor::empty({working_count, 3}, Device::CUDA);
                auto compact_normals = Tensor::empty({working_count, 3}, Device::CUDA);
                auto compact_colors = Tensor::empty({working_count, 3}, Device::CUDA);
                auto compact_ranges = Tensor::empty({working_count}, Device::CUDA);
                auto compact_radii = Tensor::empty({working_count}, Device::CUDA);
                for (auto* tensor : {&compact_points, &compact_normals, &compact_colors, &compact_ranges, &compact_radii})
                    home_cuda(*tensor, stream);
                const size_t compact_bytes = compact_points.bytes() + compact_normals.bytes() + compact_colors.bytes() +
                                             compact_ranges.bytes() + compact_radii.bytes();
                note_live(compact_bytes);
                consolidation_compact_kernel<<<unsigned(block_count), unsigned(block_size), 0, stream>>>(
                    result.points.ptr<float>(), result.normals.ptr<float>(), result.colors.ptr<float>(), ranges.ptr<float>(),
                    radii.ptr<float>(), keep.ptr<int>(), offsets.ptr<int>(), count, compact_points.ptr<float>(),
                    compact_normals.ptr<float>(), compact_colors.ptr<float>(), compact_ranges.ptr<float>(), compact_radii.ptr<float>());
                check(cudaGetLastError());
                check(cudaStreamSynchronize(stream));
                const size_t old_rr_bytes = ranges.bytes() + radii.bytes();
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
                keep = {};
                offsets = {};
                // Subtract old ranges/radii and replaced points/normals/colors + keep/offsets.
                live_extra_bytes = (remove_scope_base > old_rr_bytes ? remove_scope_base - old_rr_bytes : 0) +
                                   ranges.bytes() + radii.bytes();
                assert(result.points.ndim() == 2 && result.normals.ndim() == 2 && result.colors.ndim() == 2);
                assert(result.points.shape()[0] == working_count && result.normals.shape()[0] == working_count &&
                       result.colors.shape()[0] == working_count);
                assert(result.points.shape()[1] == 3 && result.normals.shape()[1] == 3 && result.colors.shape()[1] == 3);
                rebuild_point_hash(result.points.ptr<float>(), working_count);
            } else {
                live_extra_bytes = remove_scope_base;
            }
        }
        if (stop.stop_requested())
            return;

        // Release camera buffers no longer needed for projection passes.
        note_free(cameras.bytes() + camera_ids.bytes());
        cameras = {};
        camera_ids = {};

        auto output_points = Tensor::empty({working_count, 3}, Device::CUDA);
        auto output_normals = Tensor::empty({working_count, 3}, Device::CUDA);
        auto moved = Tensor::empty({working_count}, Device::CUDA, DataType::UInt8);
        auto coherent = Tensor::empty({working_count}, Device::CUDA, DataType::UInt8);
        auto bimodal = Tensor::empty({working_count}, Device::CUDA, DataType::UInt8);
        auto displacement = Tensor::empty({working_count}, Device::CUDA);
        for (auto* tensor : {&output_points, &output_normals, &moved, &coherent, &bimodal, &displacement})
            home_cuda(*tensor, stream);
        note_live(output_points.bytes() + output_normals.bytes() + moved.bytes() + coherent.bytes() + bimodal.bytes() +
                  displacement.bytes());
        size_t working_blocks = (working_count + block_size - 1) / block_size;
        const float projection_bimodal_sep = parameters.separation_fraction;
        consolidation_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
            result.points.ptr<float>(), result.normals.ptr<float>(), result.colors.ptr<float>(), working_count,
            ranges.ptr<float>(), radii.ptr<float>(), make_pyramid(), origin,
            parameters.normal_radius_fraction, projection_bimodal_sep, parameters.cell_point_bound,
            .9f, .09f, .012f, true, false,
            output_points.ptr<float>(), output_normals.ptr<float>(),
            moved.ptr<uint8_t>(), coherent.ptr<uint8_t>(), bimodal.ptr<uint8_t>(), displacement.ptr<float>());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        // Second cylindrical consolidation pass on the freshly-moved points:
        // first eliminate minor-mode ghost sheets that only became sharply resolved after Pass 1
        // smoothed noisy raw normals and tightened individual sheets, then finish collapsing any
        // remaining stacked same-color slabs into a single thin consensus sheet while keeping
        // distinct-color occluders and steps separated.
        Tensor scratch_points, scratch_normals;
        bool reuse_compacted = working_count != count;
        if (!stop.stop_requested()) {
            rebuild_point_hash(output_points.ptr<float>(), working_count);
            if (parameters.remove_outliers) {
                auto minor_drop2 = Tensor::zeros({working_count}, Device::CUDA, DataType::UInt8);
                home_cuda(minor_drop2, stream);
                note_live(minor_drop2.bytes());
                consolidation_mark_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
                    output_points.ptr<float>(), output_normals.ptr<float>(), result.colors.ptr<float>(), working_count,
                    ranges.ptr<float>(), radii.ptr<float>(), make_pyramid(), origin,
                    parameters.normal_radius_fraction, parameters.separation_fraction, parameters.cell_point_bound,
                    parameters.minor_mode_share, parameters.minor_mode_overlap,
                    nullptr, nullptr, nullptr, nullptr, minor_drop2.ptr<uint8_t>());
                check(cudaGetLastError());
                const size_t minor_removed2 = size_t(thrust::count(
                    policy, thrust::device_pointer_cast(minor_drop2.ptr<uint8_t>()),
                    thrust::device_pointer_cast(minor_drop2.ptr<uint8_t>()) + working_count, uint8_t(1)));
                if (minor_removed2 > 0 && minor_removed2 < working_count) {
                    const size_t post_count = working_count - minor_removed2;
                    auto keep2 = Tensor::empty({working_count}, Device::CUDA, DataType::Int32);
                    auto offsets2 = Tensor::empty({working_count}, Device::CUDA, DataType::Int32);
                    home_cuda(keep2, stream);
                    home_cuda(offsets2, stream);
                    note_live(keep2.bytes() + offsets2.bytes());
                    consolidation_keep_minor_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
                        minor_drop2.ptr<uint8_t>(), working_count, keep2.ptr<int>());
                    check(cudaGetLastError());
                    thrust::exclusive_scan(policy, thrust::device_pointer_cast(keep2.ptr<int>()),
                                           thrust::device_pointer_cast(keep2.ptr<int>()) + working_count,
                                           thrust::device_pointer_cast(offsets2.ptr<int>()));
                    note_free(minor_drop2.bytes());
                    minor_drop2 = {};
                    // Release pre-Pass-1 result.points/normals before allocating compacted buffers to bound VRAM.
                    if (reuse_compacted) {
                        result.points = {};
                        result.normals = {};
                        reuse_compacted = false;
                    }
                    auto compact_points = Tensor::empty({post_count, 3}, Device::CUDA);
                    auto compact_normals = Tensor::empty({post_count, 3}, Device::CUDA);
                    auto compact_colors = Tensor::empty({post_count, 3}, Device::CUDA);
                    auto compact_ranges = Tensor::empty({post_count}, Device::CUDA);
                    auto compact_radii = Tensor::empty({post_count}, Device::CUDA);
                    auto compact_moved = Tensor::empty({post_count}, Device::CUDA, DataType::UInt8);
                    auto compact_disp = Tensor::empty({post_count}, Device::CUDA);
                    for (auto* tensor : {&compact_points, &compact_normals, &compact_colors,
                                         &compact_ranges, &compact_radii, &compact_moved, &compact_disp})
                        home_cuda(*tensor, stream);
                    note_live(compact_points.bytes() + compact_normals.bytes() + compact_colors.bytes() +
                              compact_ranges.bytes() + compact_radii.bytes() + compact_moved.bytes() +
                              compact_disp.bytes());
                    consolidation_compact_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
                        output_points.ptr<float>(), output_normals.ptr<float>(), result.colors.ptr<float>(),
                        ranges.ptr<float>(), radii.ptr<float>(), keep2.ptr<int>(), offsets2.ptr<int>(), working_count,
                        compact_points.ptr<float>(), compact_normals.ptr<float>(), compact_colors.ptr<float>(),
                        compact_ranges.ptr<float>(), compact_radii.ptr<float>());
                    check(cudaGetLastError());
                    consolidation_compact_stats_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
                        moved.ptr<uint8_t>(), displacement.ptr<float>(), keep2.ptr<int>(), offsets2.ptr<int>(),
                        working_count, compact_moved.ptr<uint8_t>(), compact_disp.ptr<float>());
                    check(cudaGetLastError());
                    check(cudaStreamSynchronize(stream));
                    note_free(output_points.bytes() + output_normals.bytes() + result.colors.bytes() +
                              ranges.bytes() + radii.bytes() + moved.bytes() + coherent.bytes() +
                              bimodal.bytes() + displacement.bytes() + keep2.bytes() + offsets2.bytes());
                    output_points = std::move(compact_points);
                    output_normals = std::move(compact_normals);
                    result.colors = std::move(compact_colors);
                    ranges = std::move(compact_ranges);
                    radii = std::move(compact_radii);
                    moved = std::move(compact_moved);
                    displacement = std::move(compact_disp);
                    coherent = Tensor::zeros({post_count}, Device::CUDA, DataType::UInt8);
                    bimodal = Tensor::zeros({post_count}, Device::CUDA, DataType::UInt8);
                    home_cuda(coherent, stream);
                    home_cuda(bimodal, stream);
                    note_live(coherent.bytes() + bimodal.bytes());
                    keep2 = {};
                    offsets2 = {};
                    working_count = post_count;
                    working_blocks = (working_count + block_size - 1) / block_size;
                    minor_removed += minor_removed2;
                    rebuild_point_hash(output_points.ptr<float>(), working_count);
                } else {
                    note_free(minor_drop2.bytes());
                    minor_drop2 = {};
                }
            }
            if (!reuse_compacted) {
                scratch_points = Tensor::empty({working_count, 3}, Device::CUDA);
                scratch_normals = Tensor::empty({working_count, 3}, Device::CUDA);
                home_cuda(scratch_points, stream);
                home_cuda(scratch_normals, stream);
                note_live(scratch_points.bytes() + scratch_normals.bytes());
            }
            float* dst_points = reuse_compacted ? result.points.ptr<float>() : scratch_points.ptr<float>();
            float* dst_normals = reuse_compacted ? result.normals.ptr<float>() : scratch_normals.ptr<float>();
            consolidation_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
                output_points.ptr<float>(), output_normals.ptr<float>(), result.colors.ptr<float>(), working_count,
                ranges.ptr<float>(), radii.ptr<float>(), make_pyramid(), origin,
                parameters.normal_radius_fraction, projection_bimodal_sep, parameters.cell_point_bound,
                .9f, .09f, .012f, true, true,
                dst_points, dst_normals,
                moved.ptr<uint8_t>(), coherent.ptr<uint8_t>(), bimodal.ptr<uint8_t>(), displacement.ptr<float>());
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            if (reuse_compacted) {
                std::swap(output_points, result.points);
                std::swap(output_normals, result.normals);
            } else {
                std::swap(output_points, scratch_points);
                std::swap(output_normals, scratch_normals);
            }
        }
        // Final bimodal-safe planar-sharpening pass for high-coherence flat walls/floors (resultant >= 0.94):
        // rebuild hash on the freshly-merged output_points so collapsed sheets find exact neighbors.
        if (!stop.stop_requested()) {
            rebuild_point_hash(output_points.ptr<float>(), working_count);
            float* dst_points = reuse_compacted ? result.points.ptr<float>() : scratch_points.ptr<float>();
            float* dst_normals = reuse_compacted ? result.normals.ptr<float>() : scratch_normals.ptr<float>();
            consolidation_planar_sharpen_kernel<<<unsigned(working_blocks), unsigned(block_size), 0, stream>>>(
                output_points.ptr<float>(), output_normals.ptr<float>(), working_count, ranges.ptr<float>(),
                radii.ptr<float>(), make_pyramid(), origin, parameters.cell_point_bound,
                .94f, .035f, .0035f, coherent.ptr<uint8_t>(), bimodal.ptr<uint8_t>(), dst_points, dst_normals,
                moved.ptr<uint8_t>(), displacement.ptr<float>());
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            if (reuse_compacted) {
                std::swap(output_points, result.points);
                std::swap(output_normals, result.normals);
            } else {
                std::swap(output_points, scratch_points);
                std::swap(output_normals, scratch_normals);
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
        diagnostics.cell_side = cell_side_base;
        diagnostics.peak_extra_bytes = peak_extra_bytes;
        for (size_t i = 0; i < working_count; ++i) {
            diagnostics.points_moved += moved_values[i] != 0;
            diagnostics.coherent_points += coherent_values[i] != 0;
            diagnostics.bimodal_points += bimodal_values[i] != 0;
        }
        for (size_t i = 0; i < count; ++i)
            diagnostics.clamped_radii += parameters.radius_fraction * original_ranges[i] > max_supported_tan_radius;
        diagnostics.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        diagnostics.tsdf_level_points = tsdf_level_points;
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
        result.up_hint_ = up_hint_;
        result.hash_memory_budget_bytes_ = hash_memory_budget_bytes_;
        if (contribution_cache_) {
            result.contribution_cache_ = std::make_shared<DepthFusionContributionCache>(*contribution_cache_);
            for (auto& [id, entry] : result.contribution_cache_->entries)
                entry = std::make_shared<DepthFusionContributionCache::Entry>(*entry);
        }
        return result;
    }
    void DepthFusionAccumulator::setUpHint(glm::vec3 up) {
        const float len = glm::length(up);
        const glm::vec3 normalized = (std::isfinite(len) && len > 1e-4f) ? (up / len) : glm::vec3(0.f);
        const bool old_valid = glm::length(up_hint_) > 0.5f;
        const bool new_valid = glm::length(normalized) > 0.5f;
        if (old_valid != new_valid || (old_valid && new_valid && glm::dot(up_hint_, normalized) < 0.995f)) {
            if (contribution_cache_)
                contribution_cache_->clear();
        }
        up_hint_ = normalized;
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
        const bool have_up = glm::length(up_hint_) > 0.5f;
        const FusionChecks checks{
            consistency_.surface_policy,
            make_float3(up_hint_.x, up_hint_.y, up_hint_.z),
            have_up ? 1 : 0};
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
            Tensor depth, normal, rgb, confidence, sky_mask;
            float median_depth = 1.f;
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
                            pixels * (sizeof(float) * 4 + 3 + (views[i].confidence.is_valid() ? sizeof(float) : 0) +
                                      (views[i].materialize_sky_mask ? size_t(1) : size_t(0)));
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
                        r.median_depth = compute_view_median_depth(depth);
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
                        Tensor cpu_sky_mask = carve_cpu_sky_mask(views[i]);
                        if (cpu_sky_mask.is_valid()) {
                            transfers.emplace_back(cpu_sky_mask, Tensor{});
                            r.sky_mask = cpu_sky_mask.to(Device::CUDA, stream);
                        }
                        home_cuda(r.depth, stream);
                        home_cuda(r.normal, stream);
                        home_cuda(r.rgb, stream);
                        home_cuda(r.confidence, stream);
                        home_cuda(r.sky_mask, stream);
                        r.bytes = r.depth.bytes() + r.normal.bytes() + r.rgb.bytes() +
                                  (r.confidence.is_valid() ? r.confidence.bytes() : 0) +
                                  (r.sky_mask.is_valid() ? r.sky_mask.bytes() : 0);
                        resident_bytes += r.bytes;
                        it = resident.emplace(i, std::move(r)).first;
                    }
                    auto& r = it->second;
                    r.used = ++clock;
                    if (r.confidence.is_valid() && r.sky_mask.is_valid())
                        core::prepare_inputs_for_stream({&r.depth, &r.normal, &r.rgb, &r.confidence, &r.sky_mask}, stream);
                    else if (r.confidence.is_valid())
                        core::prepare_inputs_for_stream({&r.depth, &r.normal, &r.rgb, &r.confidence}, stream);
                    else if (r.sky_mask.is_valid())
                        core::prepare_inputs_for_stream({&r.depth, &r.normal, &r.rgb, &r.sky_mask}, stream);
                    else
                        core::prepare_inputs_for_stream({&r.depth, &r.normal, &r.rgb}, stream);
                    auto v = host[i];
                    v.depth = r.depth.ptr<float>();
                    v.normal = r.normal.ptr<float>();
                    v.rgb = r.rgb.ptr<uint8_t>();
                    v.confidence = r.confidence.is_valid() ? r.confidence.ptr<float>() : nullptr;
                    v.sky_mask = r.sky_mask.is_valid() ? r.sky_mask.ptr<uint8_t>() : nullptr;
                    v.median_depth = r.median_depth;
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
