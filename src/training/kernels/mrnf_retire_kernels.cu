/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "mrnf_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::mrnf_strategy {

    // Opacity floor for reach-based retirement and keep-covered protection: splats at or above this
    // opacity are treated as solid surfaces (ranked by pure reach, and eligible for keep-covered
    // when large and occluded); fainter splats rank by peak / floor and are never spared by
    // keep-covered so front-floating haze and large translucent veils cannot persist.
    constexpr float MRNF_RETIRE_REACH_OPACITY_FLOOR = 0.35f;

    // A row's reach: clamp(peak / max(sigmoid(raw opacity), 1e-6), 0, 1).
    __device__ __forceinline__ float row_reach(const float peak, const float raw_opacity) {
        const float opacity = fmaxf(1.0f / (1.0f + expf(-raw_opacity)), 1e-6f);
        // Explicit at and above the opacity: the fast-math division need not give exactly 1 there.
        return peak >= opacity ? 1.0f : fminf(fmaxf(peak / opacity, 0.0f), 1.0f);
    }

    __global__ void blend_peak_update_kernel(float* __restrict__ step_peak, float* __restrict__ peak,
                                             float* __restrict__ renders, const float peak_decay, const size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float step = step_peak[idx];
        step_peak[idx] = 0.0f;
        if (step > 0.0f)
            renders[idx] += 1.0f;
        peak[idx] = fmaxf(peak[idx] * peak_decay, step);
    }
    void launch_blend_peak_update(float* step_peak, float* peak, float* renders, const float peak_decay,
                                  const size_t N, void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        blend_peak_update_kernel<<<blocks, threads, 0, s>>>(step_peak, peak, renders, peak_decay, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.blend_peak_update");
    }
    __global__ void mrnf_covered_factor_kernel(
        const float* __restrict__ peak,
        const float* __restrict__ renders,
        const float* __restrict__ raw_opacities,
        const float* __restrict__ log_scales,
        float grace,
        float keep_reach,
        float log_size_floor,
        size_t N,
        float* __restrict__ factor) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        // Within the grace: unknown, treated as visible.
        const float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
        const float r = renders[idx] >= grace ? row_reach(peak[idx], raw_opacities[idx]) : 1.0f;
        const float largest = fmaxf(fmaxf(log_scales[idx * 3 + 0], log_scales[idx * 3 + 1]), log_scales[idx * 3 + 2]);
        factor[idx] = op >= MRNF_RETIRE_REACH_OPACITY_FLOOR && r < keep_reach && largest >= log_size_floor ? r : 1.0f;
    }
    void launch_mrnf_covered_factor(
        const float* peak,
        const float* renders,
        const float* raw_opacities,
        const float* log_scales,
        float grace,
        float keep_reach,
        float log_size_floor,
        size_t N,
        float* factor,
        void* stream) {

        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        mrnf_covered_factor_kernel<<<blocks, threads, 0, s>>>(peak, renders, raw_opacities, log_scales, grace,
                                                              keep_reach, log_size_floor, N, factor);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.covered_factor");
    }

    __global__ void mrnf_retire_key_kernel(const float* __restrict__ peak, const float* __restrict__ raw_opacities,
                                           const float dead_peak, const size_t N, float* __restrict__ key) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float p = peak[idx];
        // Dead rows land in [-1, -1 + dead_peak), below every live key in [0, 1].
        if (p < dead_peak) {
            key[idx] = p - 1.0f;
            return;
        }
        const float denom = fmaxf(1.0f / (1.0f + expf(-raw_opacities[idx])), MRNF_RETIRE_REACH_OPACITY_FLOOR);
        key[idx] = p >= denom ? 1.0f : fminf(fmaxf(p / denom, 0.0f), 1.0f);
    }
    void launch_mrnf_retire_key(const float* peak, const float* raw_opacities, const float dead_peak, const size_t N,
                                float* key, void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        mrnf_retire_key_kernel<<<blocks, threads, 0, s>>>(peak, raw_opacities, dead_peak, N, key);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.retire_key");
    }

    namespace {
        constexpr float kCellGuardMinOpacity = 0.15f;
        constexpr float kCellGuardPi = 3.14159265358979323846f;
        constexpr uint32_t kCellGuardMaxProbes = 128u;

        __device__ __forceinline__ uint64_t pack_cell_key(const float x, const float y, const float z,
                                                          const float inv_h) {
            constexpr int32_t kBias = 1 << 20; // +/- 1,048,575 cells (~83 km at 8 cm)
            constexpr int32_t kMaxCoord = (1 << 20) - 1;
            const auto quant = [&](const float v) -> uint64_t {
                const float clamped =
                    fminf(fmaxf(floorf(v * inv_h), -static_cast<float>(kMaxCoord)), static_cast<float>(kMaxCoord));
                const int32_t q = static_cast<int32_t>(clamped);
                return static_cast<uint64_t>(q + kBias) & ((1ULL << 21) - 1ULL);
            };
            return (1ULL << 63) | (quant(x) << 42) | (quant(y) << 21) | quant(z);
        }

        __device__ __forceinline__ uint64_t hash_cell_key(uint64_t x) {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return x;
        }

        __device__ __forceinline__ unsigned long long surfel_effective_area_mm2(
            const float* __restrict__ log_scales, const size_t row, const float op) {
            const float ls0 = fminf(fmaxf(log_scales[row * 3u + 0u], -12.0f), 3.0f);
            const float ls1 = fminf(fmaxf(log_scales[row * 3u + 1u], -12.0f), 3.0f);
            const float ls2 = fminf(fmaxf(log_scales[row * 3u + 2u], -12.0f), 3.0f);
            const float s_min = fminf(ls0, fminf(ls1, ls2));
            // Product of the two largest scales: exp(ls0 + ls1 + ls2 - s_min).
            const float area_m2 = kCellGuardPi * expf(ls0 + ls1 + ls2 - s_min) * fminf(1.0f, op * 2.0f);
            const float mm2 = fminf(fmaxf(area_m2 * 1.0e6f, 1.0f), 1.0e8f);
            return static_cast<unsigned long long>(mm2);
        }

        __global__ void accumulate_cell_coverage_kernel(
            const float* __restrict__ means,
            const float* __restrict__ log_scales,
            const float* __restrict__ raw_opacities,
            const bool* __restrict__ raw_support,
            const bool* __restrict__ free_mask,
            const bool* __restrict__ already_pruned,
            const size_t N,
            const float inv_h,
            unsigned long long* __restrict__ keys,
            int* __restrict__ counts,
            unsigned long long* __restrict__ areas_mm2,
            const uint32_t table_mask) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx >= N)
                return;
            if (!raw_support[idx])
                return;
            if (free_mask != nullptr && free_mask[idx])
                return;
            if (already_pruned != nullptr && already_pruned[idx])
                return;
            const float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
            if (!(op >= kCellGuardMinOpacity))
                return;
            const float x = means[idx * 3u + 0u];
            const float y = means[idx * 3u + 1u];
            const float z = means[idx * 3u + 2u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z))
                return;

            const unsigned long long key = static_cast<unsigned long long>(pack_cell_key(x, y, z, inv_h));
            const unsigned long long area_mm2 = surfel_effective_area_mm2(log_scales, idx, op);
            uint32_t slot = static_cast<uint32_t>(hash_cell_key(key)) & table_mask;
            for (uint32_t p = 0; p < kCellGuardMaxProbes; ++p) {
                const unsigned long long cur = keys[slot];
                if (cur == key) {
                    atomicAdd(&counts[slot], 1);
                    atomicAdd(&areas_mm2[slot], area_mm2);
                    return;
                }
                if (cur == 0ULL) {
                    const unsigned long long prev = atomicCAS(&keys[slot], 0ULL, key);
                    if (prev == 0ULL || prev == key) {
                        atomicAdd(&counts[slot], 1);
                        atomicAdd(&areas_mm2[slot], area_mm2);
                        return;
                    }
                }
                slot = (slot + 1u) & table_mask;
            }
        }

        __global__ void filter_victims_coverage_kernel(
            const float* __restrict__ means,
            const float* __restrict__ log_scales,
            const float* __restrict__ raw_opacities,
            const bool* __restrict__ raw_support,
            const size_t N,
            const int64_t* __restrict__ cand_rows,
            const size_t n_cand,
            const float inv_h,
            const unsigned long long* __restrict__ keys,
            int* __restrict__ counts,
            unsigned long long* __restrict__ areas_mm2,
            const uint32_t table_mask,
            const int min_cell_count,
            const unsigned long long min_cell_area_mm2,
            bool* __restrict__ accepted_mask) {
            const size_t k = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (k >= n_cand)
                return;
            const int64_t row_i64 = cand_rows[k];
            if (row_i64 < 0 || static_cast<size_t>(row_i64) >= N) {
                accepted_mask[k] = false;
                return;
            }
            const size_t row = static_cast<size_t>(row_i64);
            // Off-surface floaters & already-dead dust are never guarded by the LiDAR surface floor.
            if (!raw_support[row]) {
                accepted_mask[k] = true;
                return;
            }
            const float op = 1.0f / (1.0f + expf(-raw_opacities[row]));
            if (!(op >= kCellGuardMinOpacity)) {
                accepted_mask[k] = true;
                return;
            }
            const float x = means[row * 3u + 0u];
            const float y = means[row * 3u + 1u];
            const float z = means[row * 3u + 2u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
                accepted_mask[k] = true;
                return;
            }

            const unsigned long long key = static_cast<unsigned long long>(pack_cell_key(x, y, z, inv_h));
            uint32_t slot = static_cast<uint32_t>(hash_cell_key(key)) & table_mask;
            uint32_t found = table_mask + 1u;
            for (uint32_t p = 0; p < kCellGuardMaxProbes; ++p) {
                const unsigned long long cur = keys[slot];
                if (cur == key) {
                    found = slot;
                    break;
                }
                if (cur == 0ULL)
                    break;
                slot = (slot + 1u) & table_mask;
            }
            if (found > table_mask) {
                // Hash overflow fallback: conservatively protect the surface row.
                accepted_mask[k] = false;
                return;
            }

            // Lock-free exact reservation: decrement count only while count - 1 >= min_cell_count.
            int cur_cnt = counts[found];
            while (cur_cnt > min_cell_count) {
                const int prev = atomicCAS(&counts[found], cur_cnt, cur_cnt - 1);
                if (prev == cur_cnt)
                    break;
                cur_cnt = prev;
            }
            if (cur_cnt <= min_cell_count) {
                accepted_mask[k] = false;
                return;
            }

            // Lock-free exact reservation: decrement area only while remaining area >= min_cell_area_mm2.
            const unsigned long long area_mm2 = surfel_effective_area_mm2(log_scales, row, op);
            unsigned long long cur_area = areas_mm2[found];
            bool area_ok = false;
            while (cur_area >= area_mm2 + min_cell_area_mm2) {
                const unsigned long long prev = atomicCAS(&areas_mm2[found], cur_area, cur_area - area_mm2);
                if (prev == cur_area) {
                    area_ok = true;
                    break;
                }
                cur_area = prev;
            }
            if (!area_ok) {
                atomicAdd(&counts[found], 1);
                accepted_mask[k] = false;
                return;
            }
            accepted_mask[k] = true;
        }
    } // namespace

    void launch_filter_victims_by_cell_coverage(
        const float* means,
        const float* log_scales,
        const float* raw_opacities,
        const bool* raw_support,
        const bool* free_mask,
        const bool* already_pruned,
        const size_t N,
        const int64_t* cand_rows,
        const size_t n_cand,
        const float cell_size,
        const int min_cell_count,
        const float min_cell_area_m2,
        bool* accepted_mask,
        void* stream) {
        if (n_cand == 0 || N == 0 || !means || !log_scales || !raw_opacities || !raw_support || !cand_rows ||
            !accepted_mask || !(cell_size > 1e-4f)) {
            return;
        }
        cudaStream_t s = resolve_stream(stream);
        // Power-of-two table with ample slack (load factor <= 0.25 even on 730m giant walks).
        size_t table_size = 1024;
        const size_t target = std::clamp<size_t>(N * 2u, 1024u, size_t{16} << 20);
        while (table_size < target)
            table_size <<= 1;
        const uint32_t table_mask = static_cast<uint32_t>(table_size - 1u);

        unsigned long long* d_keys = nullptr;
        int* d_counts = nullptr;
        unsigned long long* d_areas = nullptr;
        struct AsyncGuard {
            cudaStream_t stream;
            unsigned long long*& keys;
            int*& counts;
            unsigned long long*& areas;
            ~AsyncGuard() {
                if (areas)
                    cudaFreeAsync(areas, stream);
                if (counts)
                    cudaFreeAsync(counts, stream);
                if (keys)
                    cudaFreeAsync(keys, stream);
            }
        } guard{s, d_keys, d_counts, d_areas};

        LFS_CUDA_CHECK(cudaMallocAsync(&d_keys, table_size * sizeof(unsigned long long), s));
        LFS_CUDA_CHECK(cudaMallocAsync(&d_counts, table_size * sizeof(int), s));
        LFS_CUDA_CHECK(cudaMallocAsync(&d_areas, table_size * sizeof(unsigned long long), s));
        LFS_CUDA_CHECK(cudaMemsetAsync(d_keys, 0, table_size * sizeof(unsigned long long), s));
        LFS_CUDA_CHECK(cudaMemsetAsync(d_counts, 0, table_size * sizeof(int), s));
        LFS_CUDA_CHECK(cudaMemsetAsync(d_areas, 0, table_size * sizeof(unsigned long long), s));

        constexpr int threads = 256;
        const float inv_h = 1.0f / cell_size;
        const int n_blocks = static_cast<int>((N + threads - 1) / threads);
        accumulate_cell_coverage_kernel<<<n_blocks, threads, 0, s>>>(
            means, log_scales, raw_opacities, raw_support, free_mask, already_pruned,
            N, inv_h, d_keys, d_counts, d_areas, table_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.accumulate_cell_coverage");

        const int c_blocks = static_cast<int>((n_cand + threads - 1) / threads);
        const auto min_area_mm2 = static_cast<unsigned long long>(std::max(0.0f, min_cell_area_m2 * 1.0e6f));
        filter_victims_coverage_kernel<<<c_blocks, threads, 0, s>>>(
            means, log_scales, raw_opacities, raw_support, N, cand_rows, n_cand,
            inv_h, d_keys, d_counts, d_areas, table_mask, std::max(0, min_cell_count), min_area_mm2, accepted_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.filter_victims_coverage");
    }

} // namespace lfs::training::mrnf_strategy
