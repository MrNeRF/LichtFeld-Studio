/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "cuda/sift_match.cuh"

#include "core/crash_handler.hpp"
#include "core/pinned_memory_allocator.hpp"

#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lfs::sfm::cuda {
    namespace {
        constexpr std::uint32_t kWarpSize = 32;
        constexpr std::uint32_t kMmaTile = 16;
        constexpr std::uint32_t kHalfMmaTile = kMmaTile / 2;
        constexpr std::uint32_t kQueryTilesPerBlock = 4;
        constexpr std::uint32_t kForwardThreadsPerBlock =
            kQueryTilesPerBlock * kWarpSize;
        constexpr std::uint32_t kCompactionThreads = 256;
        static_assert(
            kCompactionThreads != 0 &&
                (kCompactionThreads & (kCompactionThreads - 1)) == 0 &&
                kCompactionThreads <= 1024,
            "GPU compaction reductions require a power-of-two CUDA block");
        constexpr std::uint32_t kMmaKSteps =
            kSiftDescriptorDimension / kMmaTile;
        constexpr std::int32_t kSquaredDescriptorNorm = 512 * 512;
        constexpr float kInverseSquaredDescriptorNorm = 1.0f / (512.0f * 512.0f);
        constexpr std::int32_t kUnsignedDotCorrection =
            128 * 128 * static_cast<std::int32_t>(kSiftDescriptorDimension);

        [[noreturn]] void throw_cuda_error(
            const cudaError_t status,
            const std::string_view operation) {
            throw std::runtime_error(fmt::format(
                "{} failed: {} ({})",
                operation,
                cudaGetErrorName(status),
                cudaGetErrorString(status)));
        }

        void check_cuda(const cudaError_t status, const std::string_view operation) {
            if (status != cudaSuccess)
                throw_cuda_error(status, operation);
        }

        std::size_t checked_multiply(
            const std::size_t lhs,
            const std::size_t rhs,
            const std::string_view label) {
            if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
                throw std::overflow_error(fmt::format("{} size overflow", label));
            return lhs * rhs;
        }

        std::size_t checked_add(
            const std::size_t lhs,
            const std::size_t rhs,
            const std::string_view label) {
            if (rhs > std::numeric_limits<std::size_t>::max() - lhs)
                throw std::overflow_error(fmt::format("{} size overflow", label));
            return lhs + rhs;
        }

        template <typename T>
        class DeviceBuffer {
        public:
            DeviceBuffer() = default;

            explicit DeviceBuffer(const std::size_t count) {
                allocate(count);
            }

            ~DeviceBuffer() {
                reset();
            }

            DeviceBuffer(const DeviceBuffer&) = delete;
            DeviceBuffer& operator=(const DeviceBuffer&) = delete;

            DeviceBuffer(DeviceBuffer&& other) noexcept
                : data_(std::exchange(other.data_, nullptr)),
                  count_(std::exchange(other.count_, 0)),
                  capacity_(std::exchange(other.capacity_, 0)) {}

            DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
                if (this != &other) {
                    reset();
                    data_ = std::exchange(other.data_, nullptr);
                    count_ = std::exchange(other.count_, 0);
                    capacity_ = std::exchange(other.capacity_, 0);
                }
                return *this;
            }

            void allocate(const std::size_t count) {
                if (count == 0) {
                    count_ = 0;
                    return;
                }
                if (count <= capacity_) {
                    count_ = count;
                    return;
                }
                const std::size_t old_capacity = capacity_;
                reset();
                const std::size_t grow = old_capacity <= std::numeric_limits<std::size_t>::max() / 2
                                             ? std::max(count, old_capacity * 2)
                                             : count;
                std::size_t target = grow;
                if (sizeof(T) > 0 && target > std::numeric_limits<std::size_t>::max() / sizeof(T))
                    target = count;
                const std::size_t bytes = checked_multiply(target, sizeof(T), "CUDA allocation");
                void* allocation = nullptr;
                check_cuda(
                    cudaMalloc(&allocation, bytes),
                    "cudaMalloc");
                data_ = static_cast<T*>(allocation);
                count_ = count;
                capacity_ = target;
            }

            void reset() noexcept {
                if (data_ != nullptr && !core::gpu_process_teardown_started())
                    (void)cudaFree(data_);
                data_ = nullptr;
                count_ = 0;
                capacity_ = 0;
            }

            [[nodiscard]] T* get() const { return data_; }
            [[nodiscard]] std::size_t size() const { return count_; }
            [[nodiscard]] std::size_t bytes() const { return count_ * sizeof(T); }

        private:
            T* data_ = nullptr;
            std::size_t count_ = 0;
            std::size_t capacity_ = 0;
        };

        class CudaEvent {
        public:
            CudaEvent() {
                check_cuda(cudaEventCreate(&event_), "cudaEventCreate");
            }

            ~CudaEvent() {
                if (event_ != nullptr && !core::gpu_process_teardown_started())
                    (void)cudaEventDestroy(event_);
            }

            CudaEvent(const CudaEvent&) = delete;
            CudaEvent& operator=(const CudaEvent&) = delete;

            void record(const cudaStream_t stream = nullptr) const {
                check_cuda(
                    cudaEventRecord(event_, stream),
                    "cudaEventRecord");
            }

            void synchronize() const {
                check_cuda(cudaEventSynchronize(event_), "cudaEventSynchronize");
            }

            [[nodiscard]] float elapsed_since(const CudaEvent& start) const {
                float milliseconds = 0.0f;
                check_cuda(
                    cudaEventElapsedTime(&milliseconds, start.event_, event_),
                    "cudaEventElapsedTime");
                return milliseconds;
            }

        private:
            cudaEvent_t event_ = nullptr;
        };

        struct Candidate {
            std::int32_t score;
            std::int32_t index;
        };

        struct TopTwo {
            Candidate best;
            Candidate second;
        };

        __device__ __forceinline__ bool candidate_better(
            const Candidate lhs,
            const Candidate rhs) {
            return lhs.score > rhs.score ||
                   (lhs.score == rhs.score && lhs.index >= 0 &&
                    (rhs.index < 0 || lhs.index < rhs.index));
        }

        __device__ __forceinline__ void insert_candidate(
            TopTwo& top,
            const Candidate candidate) {
            // SiftGPU initializes both maxima to zero and only promotes a strict
            // positive dot product. Preserve that edge behavior for zero vectors.
            if (candidate.score <= 0 || candidate.index < 0)
                return;
            if (candidate_better(candidate, top.best)) {
                top.second = top.best;
                top.best = candidate;
            } else if (candidate.index != top.best.index &&
                       candidate_better(candidate, top.second)) {
                top.second = candidate;
            }
        }

        __global__ void convert_descriptors_kernel(
            std::uint8_t* descriptor_bytes,
            std::int32_t* descriptor_sums,
            const std::size_t descriptor_rows) {
            __shared__ std::int32_t partial[kSiftDescriptorDimension];

            for (std::size_t row = blockIdx.x;
                 row < descriptor_rows;
                 row += gridDim.x) {
                const std::size_t element =
                    row * kSiftDescriptorDimension + threadIdx.x;
                const std::int32_t signed_value =
                    static_cast<std::int32_t>(descriptor_bytes[element]) - 128;
                reinterpret_cast<std::int8_t*>(descriptor_bytes)[element] =
                    static_cast<std::int8_t>(signed_value);
                partial[threadIdx.x] = signed_value;
                // The first reduction step spans all four warps in the block.
                // A warp-only barrier can read the upper half before those
                // warps have published the current descriptor row.
                __syncthreads();

                for (std::uint32_t stride = kSiftDescriptorDimension / 2;
                     stride > 0;
                     stride /= 2) {
                    if (threadIdx.x < stride)
                        partial[threadIdx.x] += partial[threadIdx.x + stride];
                    __syncthreads();
                }
                if (threadIdx.x == 0)
                    descriptor_sums[row] = partial[0];
                __syncthreads();
            }
        }

        struct DevicePair {
            const std::int8_t* descriptors1;
            const std::int8_t* descriptors2;
            const std::int32_t* sums1;
            const std::int32_t* sums2;
            std::uint64_t direction_offset;
            std::uint32_t rows;
            std::uint32_t cols;
        };

        __device__ __forceinline__ std::int32_t accepted_index(
            const TopTwo top,
            const std::int32_t* minimum_accepted_scores) {
            if (top.best.index < 0)
                return -1;
            const std::int32_t second_score = min(
                max(top.second.score, 0),
                kSquaredDescriptorNorm);
            const std::int32_t minimum_score =
                minimum_accepted_scores[second_score];
            return minimum_score <= kSquaredDescriptorNorm &&
                           top.best.score >= minimum_score
                       ? top.best.index
                       : -1;
        }

        __global__ void build_acceptance_distances_kernel(float* distances) {
            for (std::int32_t score =
                     static_cast<std::int32_t>(
                         blockIdx.x * blockDim.x + threadIdx.x);
                 score <= kSquaredDescriptorNorm;
                 score += static_cast<std::int32_t>(
                     blockDim.x * gridDim.x)) {
                const float normalized =
                    static_cast<float>(score) *
                    kInverseSquaredDescriptorNorm;
                distances[score] = static_cast<float>(
                    acos(min(static_cast<double>(normalized), 1.0)));
            }
        }

        __global__ void build_acceptance_table_kernel(
            const float* distances,
            const float max_ratio,
            const float max_distance,
            std::int32_t* minimum_accepted_scores) {
            for (std::int32_t second_score =
                     static_cast<std::int32_t>(
                         blockIdx.x * blockDim.x + threadIdx.x);
                 second_score <= kSquaredDescriptorNorm;
                 second_score += static_cast<std::int32_t>(
                     blockDim.x * gridDim.x)) {
                const float ratio_distance =
                    distances[second_score] * max_ratio;
                std::int32_t lower = 1;
                std::int32_t upper = kSquaredDescriptorNorm + 1;
                while (lower < upper) {
                    const std::int32_t middle =
                        lower + (upper - lower) / 2;
                    const float distance = distances[middle];
                    if (distance < max_distance &&
                        distance < ratio_distance) {
                        upper = middle;
                    } else {
                        lower = middle + 1;
                    }
                }
                minimum_accepted_scores[second_score] = lower;
            }
        }

        __global__ __launch_bounds__(
            kForwardThreadsPerBlock,
            8) void tensor_core_top_two_kernel(const DevicePair* pairs,
                                               const std::uint32_t* task_offsets,
                                               const std::uint32_t pair_count,
                                               const std::int32_t* minimum_accepted_scores,
                                               std::int32_t* directions) {
            using namespace nvcuda;
            __shared__ std::int32_t
                score_tiles[kQueryTilesPerBlock][kMmaTile * kMmaTile];

            const std::uint32_t warp = threadIdx.x / kWarpSize;
            const std::uint32_t lane = threadIdx.x % kWarpSize;
            const std::uint32_t task = blockIdx.x;
            std::uint32_t lower = 0;
            std::uint32_t upper = pair_count;
            while (lower + 1 < upper) {
                const std::uint32_t middle = lower + (upper - lower) / 2;
                if (task_offsets[middle] <= task)
                    lower = middle;
                else
                    upper = middle;
            }

            const DevicePair pair = pairs[lower];
            const std::uint32_t query_group = task - task_offsets[lower];
            const std::uint32_t query_tile =
                query_group * kQueryTilesPerBlock + warp;
            const std::uint32_t query_begin = query_tile * kMmaTile;
            const bool active_query_tile = query_begin < pair.rows;

            wmma::fragment<
                wmma::matrix_a,
                kMmaTile,
                kMmaTile,
                kMmaTile,
                signed char,
                wmma::row_major>
                query_fragments[kMmaKSteps];
            if (active_query_tile) {
                for (std::uint32_t step = 0;
                     step < kMmaKSteps;
                     ++step) {
                    wmma::load_matrix_sync(
                        query_fragments[step],
                        reinterpret_cast<const signed char*>(pair.descriptors1) +
                            static_cast<std::size_t>(query_begin) *
                                kSiftDescriptorDimension +
                            step * kMmaTile,
                        kSiftDescriptorDimension);
                }
            }

            const std::uint32_t half = lane / kMmaTile;
            const std::uint32_t tile_lane = lane % kMmaTile;
            const std::uint32_t query = query_begin + tile_lane;
            TopTwo forward_half{{0, -1}, {0, -1}};
            for (std::uint32_t candidate_begin = 0;
                 candidate_begin < pair.cols;
                 candidate_begin += kMmaTile) {
                wmma::fragment<
                    wmma::accumulator,
                    kMmaTile,
                    kMmaTile,
                    kMmaTile,
                    std::int32_t>
                    accumulator;
                if (active_query_tile) {
                    wmma::fill_fragment(accumulator, 0);
                    for (std::uint32_t step = 0; step < kMmaKSteps; ++step) {
                        wmma::fragment<
                            wmma::matrix_b,
                            kMmaTile,
                            kMmaTile,
                            kMmaTile,
                            signed char,
                            wmma::col_major>
                            candidate_fragment;
                        wmma::load_matrix_sync(
                            candidate_fragment,
                            reinterpret_cast<const signed char*>(pair.descriptors2) +
                                static_cast<std::size_t>(candidate_begin) *
                                    kSiftDescriptorDimension +
                                step * kMmaTile,
                            kSiftDescriptorDimension);
                        wmma::mma_sync(
                            accumulator,
                            query_fragments[step],
                            candidate_fragment,
                            accumulator);
                    }
                    wmma::store_matrix_sync(
                        score_tiles[warp],
                        accumulator,
                        kMmaTile,
                        wmma::mem_row_major);
                }
                __syncwarp();

                const std::uint32_t candidates_in_tile = min(
                    kMmaTile,
                    pair.cols - candidate_begin);
                if (active_query_tile && query < pair.rows) {
                    const std::uint32_t first_offset = half * kHalfMmaTile;
                    const std::uint32_t end_offset = min(
                        first_offset + kHalfMmaTile,
                        candidates_in_tile);
                    for (std::uint32_t offset = first_offset;
                         offset < end_offset;
                         ++offset) {
                        const std::uint32_t candidate =
                            candidate_begin + offset;
                        const std::int32_t unsigned_dot =
                            score_tiles[warp][tile_lane * kMmaTile + offset] +
                            128 * (pair.sums1[query] +
                                   pair.sums2[candidate]) +
                            kUnsignedDotCorrection;
                        insert_candidate(
                            forward_half,
                            {
                                unsigned_dot,
                                static_cast<std::int32_t>(candidate),
                            });
                    }
                }
            }

            const Candidate partner_best{
                __shfl_down_sync(
                    0xffffffffu,
                    forward_half.best.score,
                    kMmaTile),
                __shfl_down_sync(
                    0xffffffffu,
                    forward_half.best.index,
                    kMmaTile),
            };
            const Candidate partner_second{
                __shfl_down_sync(
                    0xffffffffu,
                    forward_half.second.score,
                    kMmaTile),
                __shfl_down_sync(
                    0xffffffffu,
                    forward_half.second.index,
                    kMmaTile),
            };
            if (half == 0 && active_query_tile && query < pair.rows) {
                insert_candidate(forward_half, partner_best);
                insert_candidate(forward_half, partner_second);
                directions[pair.direction_offset + query] = accepted_index(
                    forward_half,
                    minimum_accepted_scores);
            }
        }

        struct DeviceDescriptorSelection {
            std::uint32_t pair_index;
            std::uint32_t candidate_index;
            std::uint64_t destination_row;
            std::uint64_t reverse_direction_index;
        };
        static_assert(
            sizeof(DeviceDescriptorSelection) ==
            6 * sizeof(std::uint32_t));

        struct DeviceCandidateSummary {
            std::uint32_t selected_count;
            std::uint32_t boundary_errors;
        };
        static_assert(
            sizeof(DeviceCandidateSummary) == 2 * sizeof(std::uint32_t));

        struct DeviceReversePlan {
            std::uint64_t selection_offset;
            std::uint64_t descriptor_row_offset;
            std::uint64_t reverse_direction_offset;
            std::uint32_t selected_count;
            std::uint32_t reserved;
        };
        static_assert(sizeof(DeviceReversePlan) == 8 * sizeof(std::uint32_t));

        struct DeviceFilterSummary {
            std::uint64_t forward_accepted;
            std::uint64_t mutual_accepted;
            std::uint32_t output_count;
            std::uint32_t boundary_errors;
        };
        static_assert(sizeof(DeviceFilterSummary) == 6 * sizeof(std::uint32_t));

        struct DeviceOutputPlan {
            std::uint64_t output_offset;
            std::uint32_t output_count;
            std::uint32_t reserved;
        };
        static_assert(sizeof(DeviceOutputPlan) == 4 * sizeof(std::uint32_t));
        static_assert(sizeof(FeatureMatch) == 2 * sizeof(std::uint32_t));
        static_assert(std::is_trivially_copyable_v<FeatureMatch>);

        __global__ void gather_selected_descriptors_kernel(
            const DevicePair* pairs,
            const DeviceDescriptorSelection* selections,
            const std::size_t selection_count,
            std::int8_t* descriptors,
            std::int32_t* descriptor_sums) {
            for (std::size_t selection_index = blockIdx.x;
                 selection_index < selection_count;
                 selection_index += gridDim.x) {
                const DeviceDescriptorSelection selection =
                    selections[selection_index];
                const DevicePair pair = pairs[selection.pair_index];
                const std::size_t source_offset =
                    static_cast<std::size_t>(selection.candidate_index) *
                    kSiftDescriptorDimension;
                const std::size_t destination_offset =
                    selection.destination_row * kSiftDescriptorDimension;
                descriptors[destination_offset + threadIdx.x] =
                    pair.descriptors2[source_offset + threadIdx.x];
                if (threadIdx.x == 0) {
                    descriptor_sums[selection.destination_row] =
                        pair.sums2[selection.candidate_index];
                }
            }
        }

        __global__ void mark_and_count_selected_candidates_kernel(
            const DevicePair* pairs,
            std::int32_t* directions,
            DeviceCandidateSummary* summaries) {
            const std::uint32_t pair_index = blockIdx.x;
            const DevicePair pair = pairs[pair_index];
            __shared__ std::uint32_t selected[kCompactionThreads];
            __shared__ std::uint32_t errors[kCompactionThreads];

            std::uint32_t local_errors = 0;
            for (std::uint32_t row = threadIdx.x;
                 row < pair.rows;
                 row += blockDim.x) {
                const std::int32_t candidate =
                    directions[pair.direction_offset + row];
                if (candidate < 0) {
                    if (candidate != -1)
                        ++local_errors;
                    continue;
                }
                if (static_cast<std::uint32_t>(candidate) >= pair.cols) {
                    ++local_errors;
                    continue;
                }
                atomicExch(
                    directions + pair.direction_offset + pair.rows + candidate,
                    0);
            }
            __syncthreads();

            std::uint32_t local_selected = 0;
            for (std::uint32_t candidate = threadIdx.x;
                 candidate < pair.cols;
                 candidate += blockDim.x) {
                const std::int32_t marker =
                    directions[pair.direction_offset + pair.rows + candidate];
                if (marker == 0)
                    ++local_selected;
                else if (marker != -1)
                    ++local_errors;
            }
            selected[threadIdx.x] = local_selected;
            errors[threadIdx.x] = local_errors;
            __syncthreads();
            for (std::uint32_t stride = kCompactionThreads / 2;
                 stride > 0;
                 stride /= 2) {
                if (threadIdx.x < stride) {
                    selected[threadIdx.x] += selected[threadIdx.x + stride];
                    errors[threadIdx.x] += errors[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                summaries[pair_index] = {
                    .selected_count = selected[0],
                    .boundary_errors = errors[0],
                };
            }
        }

        __global__ void compact_selected_candidates_kernel(
            const DevicePair* pairs,
            const DeviceReversePlan* plans,
            const std::int32_t* directions,
            const std::uint64_t selection_count,
            DeviceDescriptorSelection* selections,
            std::uint32_t* boundary_errors) {
            const std::uint32_t pair_index = blockIdx.x;
            const DevicePair pair = pairs[pair_index];
            const DeviceReversePlan plan = plans[pair_index];
            if (plan.selected_count == 0)
                return;

            __shared__ std::uint32_t scan[kCompactionThreads];
            __shared__ std::uint32_t running_count;
            __shared__ std::uint32_t chunk_base;
            if (threadIdx.x == 0)
                running_count = 0;
            __syncthreads();

            for (std::uint32_t base = 0; base < pair.cols; base += blockDim.x) {
                const std::uint32_t candidate = base + threadIdx.x;
                std::uint32_t flag = 0;
                if (candidate < pair.cols) {
                    const std::int32_t marker =
                        directions[pair.direction_offset + pair.rows + candidate];
                    if (marker == 0)
                        flag = 1;
                    else if (marker != -1)
                        atomicAdd(boundary_errors, 1U);
                }
                scan[threadIdx.x] = flag;
                __syncthreads();
                for (std::uint32_t offset = 1;
                     offset < kCompactionThreads;
                     offset *= 2) {
                    const std::uint32_t addend =
                        threadIdx.x >= offset
                            ? scan[threadIdx.x - offset]
                            : 0;
                    __syncthreads();
                    if (threadIdx.x >= offset)
                        scan[threadIdx.x] += addend;
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    chunk_base = running_count;
                    running_count += scan[kCompactionThreads - 1];
                }
                __syncthreads();
                if (flag != 0) {
                    const std::uint32_t local_index =
                        chunk_base + scan[threadIdx.x] - 1;
                    const std::uint64_t selection_index =
                        plan.selection_offset + local_index;
                    if (local_index >= plan.selected_count ||
                        selection_index >= selection_count) {
                        atomicAdd(boundary_errors, 1U);
                    } else {
                        selections[selection_index] = {
                            .pair_index = pair_index,
                            .candidate_index = candidate,
                            .destination_row =
                                plan.descriptor_row_offset + local_index,
                            .reverse_direction_index =
                                plan.reverse_direction_offset + local_index,
                        };
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0 && running_count != plan.selected_count)
                atomicAdd(boundary_errors, 1U);
        }

        __global__ void scatter_reverse_directions_kernel(
            const DevicePair* pairs,
            const std::uint32_t pair_count,
            const DeviceDescriptorSelection* selections,
            const std::uint64_t selection_count,
            const std::int32_t* reverse_directions,
            const std::uint64_t reverse_direction_count,
            std::int32_t* directions,
            std::uint32_t* boundary_errors) {
            for (std::uint64_t selection_index =
                     static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
                 selection_index < selection_count;
                 selection_index +=
                 static_cast<std::uint64_t>(blockDim.x) * gridDim.x) {
                const DeviceDescriptorSelection selection =
                    selections[selection_index];
                if (selection.pair_index >= pair_count ||
                    selection.reverse_direction_index >= reverse_direction_count) {
                    atomicAdd(boundary_errors, 1U);
                    continue;
                }
                const DevicePair pair = pairs[selection.pair_index];
                if (selection.candidate_index >= pair.cols) {
                    atomicAdd(boundary_errors, 1U);
                    continue;
                }
                const std::int32_t reverse_row =
                    reverse_directions[selection.reverse_direction_index];
                if (reverse_row < -1 ||
                    reverse_row >= static_cast<std::int32_t>(pair.rows)) {
                    atomicAdd(boundary_errors, 1U);
                    continue;
                }
                directions[pair.direction_offset + pair.rows +
                           selection.candidate_index] = reverse_row;
            }
        }

        __global__ void count_compacted_matches_kernel(
            const DevicePair* pairs,
            const std::int32_t* directions,
            const bool cross_check,
            const std::uint32_t max_num_matches,
            const std::uint32_t min_num_matches,
            DeviceFilterSummary* summaries) {
            const std::uint32_t pair_index = blockIdx.x;
            const DevicePair pair = pairs[pair_index];
            __shared__ std::uint32_t forward[kCompactionThreads];
            __shared__ std::uint32_t mutual[kCompactionThreads];
            __shared__ std::uint32_t errors[kCompactionThreads];

            std::uint32_t local_forward = 0;
            std::uint32_t local_mutual = 0;
            std::uint32_t local_errors = 0;
            for (std::uint32_t row = threadIdx.x;
                 row < pair.rows;
                 row += blockDim.x) {
                const std::int32_t candidate =
                    directions[pair.direction_offset + row];
                if (candidate < 0) {
                    if (candidate != -1)
                        ++local_errors;
                    continue;
                }
                ++local_forward;
                if (static_cast<std::uint32_t>(candidate) >= pair.cols) {
                    ++local_errors;
                    continue;
                }
                if (!cross_check) {
                    ++local_mutual;
                    continue;
                }
                const std::int32_t reverse_row =
                    directions[pair.direction_offset + pair.rows + candidate];
                if (reverse_row < -1 ||
                    reverse_row >= static_cast<std::int32_t>(pair.rows)) {
                    ++local_errors;
                    continue;
                }
                if (reverse_row == static_cast<std::int32_t>(row))
                    ++local_mutual;
            }
            forward[threadIdx.x] = local_forward;
            mutual[threadIdx.x] = local_mutual;
            errors[threadIdx.x] = local_errors;
            __syncthreads();
            for (std::uint32_t stride = kCompactionThreads / 2;
                 stride > 0;
                 stride /= 2) {
                if (threadIdx.x < stride) {
                    forward[threadIdx.x] += forward[threadIdx.x + stride];
                    mutual[threadIdx.x] += mutual[threadIdx.x + stride];
                    errors[threadIdx.x] += errors[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                const std::uint32_t capped =
                    min(mutual[0], max_num_matches);
                summaries[pair_index] = {
                    .forward_accepted = forward[0],
                    .mutual_accepted = mutual[0],
                    .output_count =
                        capped >= min_num_matches ? capped : 0,
                    .boundary_errors = errors[0],
                };
            }
        }

        __global__ void pack_compacted_matches_kernel(
            const DevicePair* pairs,
            const DeviceOutputPlan* plans,
            const std::int32_t* directions,
            const bool cross_check,
            const std::uint64_t output_count,
            FeatureMatch* output,
            std::uint32_t* boundary_errors) {
            const std::uint32_t pair_index = blockIdx.x;
            const DevicePair pair = pairs[pair_index];
            const DeviceOutputPlan plan = plans[pair_index];
            if (plan.output_count == 0)
                return;

            __shared__ std::uint32_t scan[kCompactionThreads];
            __shared__ std::uint32_t running_count;
            __shared__ std::uint32_t chunk_base;
            if (threadIdx.x == 0)
                running_count = 0;
            __syncthreads();

            for (std::uint32_t base = 0; base < pair.rows; base += blockDim.x) {
                if (running_count >= plan.output_count)
                    break;
                const std::uint32_t row = base + threadIdx.x;
                std::int32_t candidate = -1;
                std::uint32_t flag = 0;
                if (row < pair.rows) {
                    candidate = directions[pair.direction_offset + row];
                    if (candidate < 0) {
                        if (candidate != -1)
                            atomicAdd(boundary_errors, 1U);
                    } else if (static_cast<std::uint32_t>(candidate) >= pair.cols) {
                        atomicAdd(boundary_errors, 1U);
                    } else if (!cross_check) {
                        flag = 1;
                    } else {
                        const std::int32_t reverse_row =
                            directions[pair.direction_offset + pair.rows + candidate];
                        if (reverse_row < -1 ||
                            reverse_row >= static_cast<std::int32_t>(pair.rows)) {
                            atomicAdd(boundary_errors, 1U);
                        } else if (reverse_row == static_cast<std::int32_t>(row)) {
                            flag = 1;
                        }
                    }
                }
                scan[threadIdx.x] = flag;
                __syncthreads();
                for (std::uint32_t offset = 1;
                     offset < kCompactionThreads;
                     offset *= 2) {
                    const std::uint32_t addend =
                        threadIdx.x >= offset
                            ? scan[threadIdx.x - offset]
                            : 0;
                    __syncthreads();
                    if (threadIdx.x >= offset)
                        scan[threadIdx.x] += addend;
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    chunk_base = running_count;
                    running_count += scan[kCompactionThreads - 1];
                }
                __syncthreads();
                if (flag != 0) {
                    const std::uint32_t rank =
                        chunk_base + scan[threadIdx.x] - 1;
                    if (rank < plan.output_count) {
                        const std::uint64_t output_index =
                            plan.output_offset + rank;
                        if (output_index >= output_count) {
                            atomicAdd(boundary_errors, 1U);
                        } else {
                            output[output_index] = {
                                .index1 = row,
                                .index2 =
                                    static_cast<std::uint32_t>(candidate),
                            };
                        }
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0 && running_count < plan.output_count)
                atomicAdd(boundary_errors, 1U);
        }

        template <typename T>
        void copy_to_device(DeviceBuffer<T>& destination, const std::span<const T> source,
                            const cudaStream_t stream) {
            if (destination.size() != source.size())
                throw std::logic_error("CUDA copy size does not match allocation");
            if (source.empty())
                return;
            check_cuda(
                cudaMemcpyAsync(
                    destination.get(),
                    source.data(),
                    source.size_bytes(),
                    cudaMemcpyHostToDevice,
                    stream),
                "cudaMemcpyAsync(host to device)");
        }

        struct ActivePair {
            std::size_t request_index = 0;
            std::uint32_t rows = 0;
            std::uint32_t cols = 0;
            std::size_t direction_offset = 0;
            std::uint32_t forward_task_offset = 0;
            std::uint32_t descriptor1 = 0;
            std::uint32_t descriptor2 = 0;
        };
    } // namespace

    struct BatchedSiftMatcher::Impl {
        struct AcceptanceEntry {
            float max_ratio = 0.0f;
            float max_distance = 0.0f;
            DeviceBuffer<std::int32_t> table;
        };

        explicit Impl(const int device_index)
            : device(device_index) {
            check_cuda(cudaSetDevice(device), "cudaSetDevice");
            int least_priority = 0;
            int greatest_priority = 0;
            if (cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess &&
                cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest_priority) == cudaSuccess) {
            } else {
                check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
            }
        }

        ~Impl() {
            if (stream != nullptr && !core::gpu_process_teardown_started()) {
                try {
                    core::PinnedMemoryAllocator::instance().release_stream(stream);
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                }
                (void)cudaStreamDestroy(stream);
                stream = nullptr;
            }
        }

        int device = 0;
        cudaStream_t stream = nullptr;
        DeviceBuffer<std::int8_t> descriptors;
        DeviceBuffer<std::int32_t> descriptor_sums;
        DeviceBuffer<float> acceptance_distances;
        bool acceptance_distances_ready = false;
        std::vector<AcceptanceEntry> acceptance_cache;
        std::vector<std::size_t> row_offsets;
        std::vector<std::uint32_t> row_counts;
        std::vector<std::uint32_t> padded_row_counts;

        // Persistent device scratch arenas and timing events (zero per-call cudaMalloc/cudaFree stalls).
        DeviceBuffer<std::int32_t> scratch_directions;
        DeviceBuffer<DevicePair> scratch_pairs;
        DeviceBuffer<std::uint32_t> scratch_forward_task_offsets;
        DeviceBuffer<DeviceCandidateSummary> scratch_candidate_summaries;
        DeviceBuffer<std::int8_t> scratch_selected_descriptors;
        DeviceBuffer<std::int32_t> scratch_selected_sums;
        DeviceBuffer<DeviceDescriptorSelection> scratch_selections;
        DeviceBuffer<std::int32_t> scratch_reverse_directions;
        DeviceBuffer<DeviceReversePlan> scratch_reverse_plans;
        DeviceBuffer<std::uint32_t> scratch_boundary_errors;
        DeviceBuffer<DevicePair> scratch_reverse_pairs;
        DeviceBuffer<std::uint32_t> scratch_reverse_task_offsets;
        DeviceBuffer<DeviceFilterSummary> scratch_filter_summaries;
        DeviceBuffer<DeviceOutputPlan> scratch_output_plans;
        DeviceBuffer<FeatureMatch> scratch_compacted_matches;
        CudaEvent ev_start;
        CudaEvent ev_stop;
        CudaEvent ev_aux_start;
        CudaEvent ev_aux_stop;
    };

    BatchedSiftMatcher::BatchedSiftMatcher(const int device)
        : impl_(std::make_unique<Impl>(device)) {}

    BatchedSiftMatcher::~BatchedSiftMatcher() = default;
    BatchedSiftMatcher::BatchedSiftMatcher(BatchedSiftMatcher&&) noexcept = default;
    BatchedSiftMatcher& BatchedSiftMatcher::operator=(BatchedSiftMatcher&&) noexcept = default;

    DeviceMemoryInfo BatchedSiftMatcher::memory_info() const {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        DeviceMemoryInfo info;
        check_cuda(
            cudaMemGetInfo(&info.free_bytes, &info.total_bytes),
            "cudaMemGetInfo");
        return info;
    }

    std::size_t BatchedSiftMatcher::resident_bytes() const {
        return checked_add(
            impl_->descriptors.bytes(),
            impl_->descriptor_sums.bytes(),
            "resident descriptor bytes");
    }

    double BatchedSiftMatcher::upload_descriptors(
        const std::span<const DescriptorInput> descriptor_inputs) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (descriptor_inputs.size() > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("Too many descriptor images for uint32 slots");

        impl_->row_offsets.assign(descriptor_inputs.size(), 0);
        impl_->row_counts.assign(descriptor_inputs.size(), 0);
        impl_->padded_row_counts.assign(descriptor_inputs.size(), 0);
        std::size_t total_padded_rows = 0;
        for (std::size_t slot = 0; slot < descriptor_inputs.size(); ++slot) {
            const auto& input = descriptor_inputs[slot];
            if (input.rows > kMaximumDescriptorRows) {
                throw std::invalid_argument(fmt::format(
                    "Descriptor slot {} has {} rows, exceeding the matcher limit {}",
                    slot,
                    input.rows,
                    kMaximumDescriptorRows));
            }
            const std::size_t expected_bytes = checked_multiply(
                input.rows,
                kSiftDescriptorDimension,
                "descriptor blob");
            if (input.bytes.size() != expected_bytes) {
                throw std::invalid_argument(fmt::format(
                    "Descriptor slot {} has {} bytes, expected {} for {}x{}",
                    slot,
                    input.bytes.size(),
                    expected_bytes,
                    input.rows,
                    kSiftDescriptorDimension));
            }
            const std::uint32_t padded_rows = padded_descriptor_rows(input.rows);
            impl_->row_offsets[slot] = total_padded_rows;
            impl_->row_counts[slot] = input.rows;
            impl_->padded_row_counts[slot] = padded_rows;
            total_padded_rows = checked_add(
                total_padded_rows,
                padded_rows,
                "padded descriptor row count");
        }

        const std::size_t total_bytes = checked_multiply(
            total_padded_rows,
            kSiftDescriptorDimension,
            "descriptor arena");
        std::vector<std::uint8_t> packed(total_bytes, 0);
        for (std::size_t slot = 0; slot < descriptor_inputs.size(); ++slot) {
            const auto& input = descriptor_inputs[slot];
            if (input.bytes.empty())
                continue;
            std::memcpy(
                packed.data() +
                    impl_->row_offsets[slot] * kSiftDescriptorDimension,
                input.bytes.data(),
                input.bytes.size());
        }

        impl_->descriptors.allocate(total_bytes);
        impl_->descriptor_sums.allocate(total_padded_rows);
        if (total_padded_rows == 0)
            return 0.0;

        const cudaStream_t stream = impl_->stream;
        impl_->ev_start.record(stream);
        check_cuda(
            cudaMemcpyAsync(
                impl_->descriptors.get(),
                packed.data(),
                total_bytes,
                cudaMemcpyHostToDevice,
                stream),
            "cudaMemcpyAsync(descriptors)");
        const std::uint32_t blocks = static_cast<std::uint32_t>(
            std::min<std::size_t>(total_padded_rows, 65535));
        convert_descriptors_kernel<<<blocks, kSiftDescriptorDimension, 0, stream>>>(
            reinterpret_cast<std::uint8_t*>(impl_->descriptors.get()),
            impl_->descriptor_sums.get(),
            total_padded_rows);
        check_cuda(cudaGetLastError(), "convert_descriptors_kernel launch");
        impl_->ev_stop.record(stream);
        impl_->ev_stop.synchronize();
        return impl_->ev_stop.elapsed_since(impl_->ev_start);
    }

    double BatchedSiftMatcher::upload_descriptors_packed(
        const PackedDescriptorBatch& batch,
        const cudaStream_t transfer_stream) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (batch.slots.size() >
            std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument(
                "Too many packed descriptor images for uint32 slots");
        }
        auto& allocator = core::PinnedMemoryAllocator::instance();
        if (batch.pinned_capacity.empty() ||
            !allocator.is_cuda_host_allocation(
                batch.pinned_capacity.data())) {
            throw std::invalid_argument(
                "Packed descriptor source is not an active CUDA-host allocation");
        }
        const std::size_t charged_bytes =
            allocator.allocation_charged_bytes(
                batch.pinned_capacity.data());
        if (charged_bytes != batch.pinned_capacity.size()) {
            throw std::invalid_argument(fmt::format(
                "Packed descriptor capacity {} disagrees with allocator charge {}",
                batch.pinned_capacity.size(),
                charged_bytes));
        }
        if (batch.used_bytes > batch.pinned_capacity.size()) {
            throw std::invalid_argument(fmt::format(
                "Packed descriptor used bytes {} exceed capacity {}",
                batch.used_bytes,
                batch.pinned_capacity.size()));
        }

        impl_->row_offsets.assign(batch.slots.size(), 0);
        impl_->row_counts.assign(batch.slots.size(), 0);
        impl_->padded_row_counts.assign(batch.slots.size(), 0);
        std::size_t total_padded_rows = 0;
        for (std::size_t slot = 0; slot < batch.slots.size(); ++slot) {
            const PackedDescriptorSlot& input = batch.slots[slot];
            if (input.image_id <= 0)
                throw std::invalid_argument(
                    "Packed descriptor image id must be positive");
            if (input.rows > kMaximumDescriptorRows) {
                throw std::invalid_argument(fmt::format(
                    "Packed descriptor slot {} has {} rows, exceeding the matcher limit {}",
                    slot,
                    input.rows,
                    kMaximumDescriptorRows));
            }
            if (input.packed_row_offset != total_padded_rows) {
                throw std::invalid_argument(fmt::format(
                    "Packed descriptor slot {} starts at row {}, expected {}",
                    slot,
                    input.packed_row_offset,
                    total_padded_rows));
            }
            const std::uint32_t padded_rows =
                padded_descriptor_rows(input.rows);
            impl_->row_offsets[slot] = input.packed_row_offset;
            impl_->row_counts[slot] = input.rows;
            impl_->padded_row_counts[slot] = padded_rows;
            total_padded_rows = checked_add(
                total_padded_rows,
                padded_rows,
                "packed descriptor row count");

            const std::size_t logical_begin = checked_multiply(
                input.packed_row_offset,
                kSiftDescriptorDimension,
                "packed descriptor logical begin");
            const std::size_t logical_bytes = checked_multiply(
                input.rows,
                kSiftDescriptorDimension,
                "packed descriptor logical bytes");
            const std::size_t padded_bytes = checked_multiply(
                padded_rows,
                kSiftDescriptorDimension,
                "packed descriptor padded bytes");
            if (logical_begin > batch.used_bytes ||
                padded_bytes > batch.used_bytes - logical_begin) {
                throw std::invalid_argument(
                    "Packed descriptor slot exceeds used bytes");
            }
            const auto padding = batch.pinned_capacity.subspan(
                logical_begin + logical_bytes,
                padded_bytes - logical_bytes);
            if (!std::ranges::all_of(
                    padding,
                    [](const std::uint8_t byte) { return byte == 0; })) {
                throw std::invalid_argument(fmt::format(
                    "Packed descriptor slot {} has non-zero row padding",
                    slot));
            }
        }

        const std::size_t expected_used_bytes = checked_multiply(
            total_padded_rows,
            kSiftDescriptorDimension,
            "packed descriptor arena");
        if (batch.used_bytes != expected_used_bytes) {
            throw std::invalid_argument(fmt::format(
                "Packed descriptor used bytes {} disagree with planned {}",
                batch.used_bytes,
                expected_used_bytes));
        }

        impl_->descriptors.allocate(batch.used_bytes);
        impl_->descriptor_sums.allocate(total_padded_rows);
        if (total_padded_rows == 0)
            return 0.0;

        const cudaStream_t active_stream = transfer_stream ? transfer_stream : impl_->stream;
        impl_->ev_start.record(active_stream);
        check_cuda(
            cudaMemcpyAsync(
                impl_->descriptors.get(),
                batch.pinned_capacity.data(),
                batch.used_bytes,
                cudaMemcpyHostToDevice,
                active_stream),
            "cudaMemcpyAsync(packed descriptors)");
        const std::uint32_t blocks = static_cast<std::uint32_t>(
            std::min<std::size_t>(total_padded_rows, 65535));
        convert_descriptors_kernel<<<
            blocks,
            kSiftDescriptorDimension,
            0,
            active_stream>>>(
            reinterpret_cast<std::uint8_t*>(
                impl_->descriptors.get()),
            impl_->descriptor_sums.get(),
            total_padded_rows);
        check_cuda(
            cudaGetLastError(),
            "convert_descriptors_kernel packed launch");
        allocator.record_stream(
            const_cast<std::uint8_t*>(
                batch.pinned_capacity.data()),
            active_stream);
        impl_->ev_stop.record(active_stream);
        impl_->ev_stop.synchronize();
        return impl_->ev_stop.elapsed_since(impl_->ev_start);
    }

    double BatchedSiftMatcher::upload_descriptors_device(
        const std::span<const DeviceDescriptorInput> descriptor_inputs) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (descriptor_inputs.size() > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("Too many descriptor images for uint32 slots");

        impl_->row_offsets.assign(descriptor_inputs.size(), 0);
        impl_->row_counts.assign(descriptor_inputs.size(), 0);
        impl_->padded_row_counts.assign(descriptor_inputs.size(), 0);
        std::size_t total_padded_rows = 0;
        for (std::size_t slot = 0; slot < descriptor_inputs.size(); ++slot) {
            const auto& input = descriptor_inputs[slot];
            if (input.rows > kMaximumDescriptorRows) {
                throw std::invalid_argument(fmt::format(
                    "Descriptor slot {} has {} rows, exceeding the matcher limit {}",
                    slot,
                    input.rows,
                    kMaximumDescriptorRows));
            }
            const std::size_t expected_bytes = checked_multiply(
                input.rows,
                kSiftDescriptorDimension,
                "device descriptor blob");
            if (input.byte_count != expected_bytes ||
                (expected_bytes != 0 && input.bytes == nullptr)) {
                throw std::invalid_argument(fmt::format(
                    "Device descriptor slot {} has {} bytes, expected {} for {}x{}",
                    slot,
                    input.byte_count,
                    expected_bytes,
                    input.rows,
                    kSiftDescriptorDimension));
            }
            const std::uint32_t padded_rows = padded_descriptor_rows(input.rows);
            impl_->row_offsets[slot] = total_padded_rows;
            impl_->row_counts[slot] = input.rows;
            impl_->padded_row_counts[slot] = padded_rows;
            total_padded_rows = checked_add(
                total_padded_rows,
                padded_rows,
                "padded device descriptor row count");
        }

        const std::size_t total_bytes = checked_multiply(
            total_padded_rows,
            kSiftDescriptorDimension,
            "device descriptor arena");
        impl_->descriptors.allocate(total_bytes);
        impl_->descriptor_sums.allocate(total_padded_rows);
        if (total_padded_rows == 0)
            return 0.0;

        const cudaStream_t stream = impl_->stream;
        impl_->ev_start.record(stream);
        check_cuda(
            cudaMemsetAsync(impl_->descriptors.get(), 0, total_bytes, stream),
            "cudaMemsetAsync(device descriptor padding)");
        for (std::size_t slot = 0; slot < descriptor_inputs.size(); ++slot) {
            const auto& input = descriptor_inputs[slot];
            if (input.byte_count == 0)
                continue;
            check_cuda(
                cudaMemcpyAsync(
                    reinterpret_cast<std::uint8_t*>(impl_->descriptors.get()) +
                        impl_->row_offsets[slot] * kSiftDescriptorDimension,
                    input.bytes,
                    input.byte_count,
                    cudaMemcpyDeviceToDevice,
                    stream),
                "cudaMemcpyAsync(device descriptors)");
        }
        const std::uint32_t blocks = static_cast<std::uint32_t>(
            std::min<std::size_t>(total_padded_rows, 65535));
        convert_descriptors_kernel<<<blocks, kSiftDescriptorDimension, 0, stream>>>(
            reinterpret_cast<std::uint8_t*>(impl_->descriptors.get()),
            impl_->descriptor_sums.get(),
            total_padded_rows);
        check_cuda(cudaGetLastError(), "convert_descriptors_kernel launch");
        impl_->ev_stop.record(stream);
        impl_->ev_stop.synchronize();
        return impl_->ev_stop.elapsed_since(impl_->ev_start);
    }

    BatchResult BatchedSiftMatcher::match(
        const std::span<const PairRequest> requests,
        const MatchOptions& options) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (!std::isfinite(options.max_ratio) || options.max_ratio <= 0.0f)
            throw std::invalid_argument("SIFT maximum ratio must be finite and positive");
        if (!std::isfinite(options.max_distance) || options.max_distance <= 0.0f)
            throw std::invalid_argument("SIFT maximum distance must be finite and positive");
        if (options.max_num_matches == 0)
            throw std::invalid_argument("SIFT maximum match count must be positive");
        if (options.min_num_matches > options.max_num_matches) {
            throw std::invalid_argument(
                "SIFT minimum match count exceeds maximum match count");
        }
        if (requests.size() > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("Tensor-core batch request count exceeds INT32_MAX");

        const cudaStream_t stream = impl_->stream;
        constexpr std::size_t kAcceptanceTableSize =
            static_cast<std::size_t>(kSquaredDescriptorNorm) + 1;
        if (!impl_->acceptance_distances_ready) {
            impl_->acceptance_distances.allocate(kAcceptanceTableSize);
            constexpr std::uint32_t threads = 256;
            constexpr std::uint32_t blocks =
                (kSquaredDescriptorNorm + threads) / threads;
            build_acceptance_distances_kernel<<<blocks, threads, 0, stream>>>(
                impl_->acceptance_distances.get());
            check_cuda(
                cudaGetLastError(),
                "build_acceptance_distances_kernel launch");
            impl_->acceptance_distances_ready = true;
        }
        const std::int32_t* minimum_accepted_scores_ptr = nullptr;
        for (const auto& entry : impl_->acceptance_cache) {
            if (entry.max_ratio == options.max_ratio &&
                entry.max_distance == options.max_distance) {
                minimum_accepted_scores_ptr = entry.table.get();
                break;
            }
        }
        if (minimum_accepted_scores_ptr == nullptr) {
            constexpr std::size_t kMaxCachedTables = 8;
            if (impl_->acceptance_cache.size() >= kMaxCachedTables) {
                impl_->acceptance_cache.erase(impl_->acceptance_cache.begin());
            }
            Impl::AcceptanceEntry entry;
            entry.max_ratio = options.max_ratio;
            entry.max_distance = options.max_distance;
            entry.table.allocate(kAcceptanceTableSize);
            constexpr std::uint32_t threads = 256;
            constexpr std::uint32_t blocks =
                (kSquaredDescriptorNorm + threads) / threads;
            build_acceptance_table_kernel<<<blocks, threads, 0, stream>>>(
                impl_->acceptance_distances.get(),
                options.max_ratio,
                options.max_distance,
                entry.table.get());
            check_cuda(
                cudaGetLastError(),
                "build_acceptance_table_kernel launch");
            minimum_accepted_scores_ptr = entry.table.get();
            impl_->acceptance_cache.push_back(std::move(entry));
        }

        BatchResult result;
        result.pairs.resize(requests.size());
        std::vector<ActivePair> active;
        active.reserve(requests.size());
        std::size_t direction_count = 0;
        std::size_t forward_task_count = 0;
        std::size_t source_row_count = 0;
        std::size_t planned_temporary_workspace_bytes = 0;

        for (std::size_t request_index = 0;
             request_index < requests.size();
             ++request_index) {
            const PairRequest request = requests[request_index];
            if (request.descriptor1 >= impl_->row_counts.size() ||
                request.descriptor2 >= impl_->row_counts.size()) {
                throw std::out_of_range(fmt::format(
                    "Pair {} references descriptor slots ({}, {}) outside [0, {})",
                    request_index,
                    request.descriptor1,
                    request.descriptor2,
                    impl_->row_counts.size()));
            }
            const std::uint32_t rows = impl_->row_counts[request.descriptor1];
            const std::uint32_t cols = impl_->row_counts[request.descriptor2];
            if (rows == 0 || cols == 0)
                continue;
            if (impl_->padded_row_counts[request.descriptor1] < rows ||
                impl_->padded_row_counts[request.descriptor2] < cols) {
                throw std::logic_error("Padded descriptor dimensions are smaller than input");
            }
            const std::size_t pair_directions = checked_add(
                rows,
                options.cross_check ? cols : 0,
                "match direction count");
            const std::size_t query_tiles =
                (static_cast<std::size_t>(rows) + kMmaTile - 1) / kMmaTile;
            const std::size_t forward_tasks =
                (query_tiles + kQueryTilesPerBlock - 1) /
                kQueryTilesPerBlock;
            const std::size_t maximum_tiles =
                static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
            if (forward_tasks > maximum_tiles ||
                forward_task_count > maximum_tiles - forward_tasks) {
                throw std::invalid_argument(
                    "Tensor-core tile count exceeds CUDA grid limit");
            }
            active.push_back({
                .request_index = request_index,
                .rows = rows,
                .cols = cols,
                .direction_offset = direction_count,
                .forward_task_offset =
                    static_cast<std::uint32_t>(forward_task_count),
                .descriptor1 = request.descriptor1,
                .descriptor2 = request.descriptor2,
            });
            direction_count = checked_add(
                direction_count,
                pair_directions,
                "batch match directions");
            forward_task_count = checked_add(
                forward_task_count,
                forward_tasks,
                "batch forward tensor-core tasks");
            source_row_count = checked_add(
                source_row_count,
                rows,
                "batch source descriptor rows");
            planned_temporary_workspace_bytes = checked_add(
                planned_temporary_workspace_bytes,
                match_temporary_workspace_bytes(
                    rows,
                    cols,
                    options.max_num_matches,
                    options.cross_check),
                "GPU match temporary workspace");
        }

        result.temporary_workspace_bytes =
            planned_temporary_workspace_bytes;
        if (active.empty())
            return result;

        auto& device_directions = impl_->scratch_directions;
        device_directions.allocate(direction_count);
        result.device_direction_bytes = device_directions.bytes();
        result.device_source_rows_compacted = source_row_count;

        std::vector<DevicePair> host_pairs;
        host_pairs.reserve(active.size());
        std::vector<std::uint32_t> host_forward_task_offsets;
        host_forward_task_offsets.reserve(active.size() + 1);
        for (const ActivePair& pair : active) {
            host_pairs.push_back({
                .descriptors1 = impl_->descriptors.get() +
                                impl_->row_offsets[pair.descriptor1] *
                                    kSiftDescriptorDimension,
                .descriptors2 = impl_->descriptors.get() +
                                impl_->row_offsets[pair.descriptor2] *
                                    kSiftDescriptorDimension,
                .sums1 = impl_->descriptor_sums.get() +
                         impl_->row_offsets[pair.descriptor1],
                .sums2 = impl_->descriptor_sums.get() +
                         impl_->row_offsets[pair.descriptor2],
                .direction_offset = pair.direction_offset,
                .rows = pair.rows,
                .cols = pair.cols,
            });
            host_forward_task_offsets.push_back(pair.forward_task_offset);
        }
        host_forward_task_offsets.push_back(
            static_cast<std::uint32_t>(forward_task_count));

        auto& device_pairs = impl_->scratch_pairs;
        auto& device_forward_task_offsets = impl_->scratch_forward_task_offsets;
        device_pairs.allocate(host_pairs.size());
        device_forward_task_offsets.allocate(host_forward_task_offsets.size());
        copy_to_device(
            device_pairs,
            std::span<const DevicePair>(host_pairs),
            stream);
        copy_to_device(
            device_forward_task_offsets,
            std::span<const std::uint32_t>(host_forward_task_offsets),
            stream);

        impl_->ev_start.record(stream);
        check_cuda(
            cudaMemsetAsync(
                device_directions.get(),
                0xff,
                device_directions.bytes(),
                stream),
            "cudaMemsetAsync(match directions)");
        tensor_core_top_two_kernel<<<
            static_cast<std::uint32_t>(forward_task_count),
            kForwardThreadsPerBlock,
            0,
            stream>>>(
            device_pairs.get(),
            device_forward_task_offsets.get(),
            static_cast<std::uint32_t>(active.size()),
            minimum_accepted_scores_ptr,
            device_directions.get());
        check_cuda(
            cudaGetLastError(),
            "tensor_core_top_two_kernel(forward) launch");
        result.tensor_core_launches = 1;
        impl_->ev_stop.record(stream);
        impl_->ev_stop.synchronize();
        result.gpu_milliseconds =
            impl_->ev_stop.elapsed_since(impl_->ev_start);

        if (options.cross_check) {
            // A mutual match must first survive the forward ratio/distance
            // gate. Mark and count the destination rows on the device; only
            // the per-pair counts cross the PCIe boundary before the compact
            // reverse launch is planned.
            auto& device_candidate_summaries = impl_->scratch_candidate_summaries;
            device_candidate_summaries.allocate(active.size());
            impl_->ev_start.record(stream);
            mark_and_count_selected_candidates_kernel<<<
                static_cast<std::uint32_t>(active.size()),
                kCompactionThreads,
                0,
                stream>>>(
                device_pairs.get(),
                device_directions.get(),
                device_candidate_summaries.get());
            check_cuda(
                cudaGetLastError(),
                "mark_and_count_selected_candidates_kernel launch");
            impl_->ev_stop.record(stream);

            std::vector<DeviceCandidateSummary> candidate_summaries(
                active.size());
            check_cuda(
                cudaMemcpyAsync(
                    candidate_summaries.data(),
                    device_candidate_summaries.get(),
                    device_candidate_summaries.bytes(),
                    cudaMemcpyDeviceToHost,
                    stream),
                "cudaMemcpyAsync(selective reverse counts)");
            check_cuda(
                cudaStreamSynchronize(stream),
                "cudaStreamSynchronize(selective reverse counts)");
            result.compaction_gpu_milliseconds +=
                impl_->ev_stop.elapsed_since(impl_->ev_start);

            std::vector<DeviceReversePlan> host_reverse_plans(active.size());
            std::vector<DevicePair> host_reverse_pairs;
            std::vector<std::uint32_t> host_reverse_task_offsets;
            host_reverse_pairs.reserve(active.size());
            host_reverse_task_offsets.reserve(active.size() + 1);
            std::size_t selection_count = 0;
            std::size_t selected_padded_rows = 0;
            std::size_t reverse_direction_count = 0;
            std::size_t reverse_task_count = 0;
            for (std::size_t active_index = 0;
                 active_index < active.size();
                 ++active_index) {
                const ActivePair& pair = active[active_index];
                const DeviceCandidateSummary summary =
                    candidate_summaries[active_index];
                if (summary.boundary_errors != 0 ||
                    summary.selected_count > pair.cols) {
                    throw std::runtime_error(fmt::format(
                        "GPU forward candidate compaction failed its boundary checks for request {}: selected={} cols={} errors={}",
                        pair.request_index,
                        summary.selected_count,
                        pair.cols,
                        summary.boundary_errors));
                }
                host_reverse_plans[active_index] = {
                    .selection_offset = selection_count,
                    .descriptor_row_offset = selected_padded_rows,
                    .reverse_direction_offset = reverse_direction_count,
                    .selected_count = summary.selected_count,
                    .reserved = 0,
                };
                if (summary.selected_count == 0)
                    continue;

                const std::size_t selected_rows = summary.selected_count;
                const std::size_t padded_rows = checked_multiply(
                    (checked_add(
                         selected_rows,
                         kMmaTile - 1,
                         "selected descriptor row padding") /
                     kMmaTile),
                    kMmaTile,
                    "selected descriptor row padding");
                const std::size_t reverse_tasks =
                    ((selected_rows + kMmaTile - 1) / kMmaTile +
                     kQueryTilesPerBlock - 1) /
                    kQueryTilesPerBlock;
                const std::size_t maximum_tasks =
                    static_cast<std::size_t>(
                        std::numeric_limits<std::int32_t>::max());
                if (reverse_tasks > maximum_tasks ||
                    reverse_task_count > maximum_tasks - reverse_tasks) {
                    throw std::invalid_argument(
                        "Selective reverse tile count exceeds CUDA grid limit");
                }

                const DevicePair& original = host_pairs[active_index];
                host_reverse_pairs.push_back({
                    .descriptors1 = nullptr,
                    .descriptors2 = original.descriptors1,
                    .sums1 = nullptr,
                    .sums2 = original.sums1,
                    .direction_offset = reverse_direction_count,
                    .rows = summary.selected_count,
                    .cols = original.rows,
                });
                host_reverse_task_offsets.push_back(
                    static_cast<std::uint32_t>(reverse_task_count));
                selection_count = checked_add(
                    selection_count,
                    selected_rows,
                    "selective reverse selections");
                selected_padded_rows = checked_add(
                    selected_padded_rows,
                    padded_rows,
                    "selected descriptor rows");
                reverse_direction_count = checked_add(
                    reverse_direction_count,
                    selected_rows,
                    "selective reverse directions");
                reverse_task_count = checked_add(
                    reverse_task_count,
                    reverse_tasks,
                    "selective reverse tasks");
            }

            if (selection_count != reverse_direction_count) {
                throw std::logic_error(
                    "Selective reverse selection and direction counts disagree");
            }
            if (selection_count != 0) {
                host_reverse_task_offsets.push_back(
                    static_cast<std::uint32_t>(reverse_task_count));
                const std::size_t selected_descriptor_elements =
                    checked_multiply(
                        selected_padded_rows,
                        kSiftDescriptorDimension,
                        "selected descriptor arena");
                auto& selected_descriptors = impl_->scratch_selected_descriptors;
                auto& selected_sums = impl_->scratch_selected_sums;
                auto& device_selections = impl_->scratch_selections;
                auto& device_reverse_directions = impl_->scratch_reverse_directions;
                auto& device_reverse_plans = impl_->scratch_reverse_plans;
                auto& device_boundary_errors = impl_->scratch_boundary_errors;
                selected_descriptors.allocate(selected_descriptor_elements);
                selected_sums.allocate(selected_padded_rows);
                device_selections.allocate(selection_count);
                device_reverse_directions.allocate(reverse_direction_count);
                device_reverse_plans.allocate(host_reverse_plans.size());
                device_boundary_errors.allocate(1);
                copy_to_device(
                    device_reverse_plans,
                    std::span<const DeviceReversePlan>(host_reverse_plans),
                    stream);

                const std::size_t actual_workspace_bytes = checked_add(
                    checked_add(
                        selected_descriptors.bytes(),
                        selected_sums.bytes(),
                        "selected descriptor workspace"),
                    checked_add(
                        device_selections.bytes(),
                        device_reverse_directions.bytes(),
                        "selective reverse metadata"),
                    "selective reverse workspace");
                if (actual_workspace_bytes >
                    result.temporary_workspace_bytes) {
                    throw std::logic_error(fmt::format(
                        "Selective reverse workspace {} exceeds planned bound {}",
                        actual_workspace_bytes,
                        result.temporary_workspace_bytes));
                }

                std::size_t reverse_pair_index = 0;
                for (const DeviceReversePlan& plan : host_reverse_plans) {
                    if (plan.selected_count == 0)
                        continue;
                    if (plan.selection_offset > selection_count ||
                        plan.selected_count >
                            selection_count - plan.selection_offset ||
                        plan.descriptor_row_offset > selected_padded_rows ||
                        plan.selected_count >
                            selected_padded_rows - plan.descriptor_row_offset ||
                        plan.reverse_direction_offset > reverse_direction_count ||
                        plan.selected_count >
                            reverse_direction_count -
                                plan.reverse_direction_offset) {
                        throw std::logic_error(
                            "Selective reverse plan exceeds its compact arenas");
                    }
                    DevicePair& reverse_pair =
                        host_reverse_pairs.at(reverse_pair_index++);
                    reverse_pair.descriptors1 =
                        selected_descriptors.get() +
                        plan.descriptor_row_offset * kSiftDescriptorDimension;
                    reverse_pair.sums1 =
                        selected_sums.get() + plan.descriptor_row_offset;
                }
                if (reverse_pair_index != host_reverse_pairs.size()) {
                    throw std::logic_error(
                        "Selective reverse pair metadata count disagrees with plans");
                }

                auto& device_reverse_pairs = impl_->scratch_reverse_pairs;
                auto& device_reverse_task_offsets = impl_->scratch_reverse_task_offsets;
                device_reverse_pairs.allocate(host_reverse_pairs.size());
                device_reverse_task_offsets.allocate(host_reverse_task_offsets.size());
                copy_to_device(
                    device_reverse_pairs,
                    std::span<const DevicePair>(host_reverse_pairs),
                    stream);
                copy_to_device(
                    device_reverse_task_offsets,
                    std::span<const std::uint32_t>(host_reverse_task_offsets),
                    stream);

                check_cuda(
                    cudaMemsetAsync(
                        selected_descriptors.get(),
                        0,
                        selected_descriptors.bytes(),
                        stream),
                    "cudaMemsetAsync(selective reverse descriptors)");
                check_cuda(
                    cudaMemsetAsync(
                        selected_sums.get(),
                        0,
                        selected_sums.bytes(),
                        stream),
                    "cudaMemsetAsync(selective reverse sums)");
                check_cuda(
                    cudaMemsetAsync(
                        device_boundary_errors.get(),
                        0,
                        device_boundary_errors.bytes(),
                        stream),
                    "cudaMemsetAsync(reverse compaction errors)");
                impl_->ev_start.record(stream);
                compact_selected_candidates_kernel<<<
                    static_cast<std::uint32_t>(active.size()),
                    kCompactionThreads,
                    0,
                    stream>>>(
                    device_pairs.get(),
                    device_reverse_plans.get(),
                    device_directions.get(),
                    selection_count,
                    device_selections.get(),
                    device_boundary_errors.get());
                check_cuda(
                    cudaGetLastError(),
                    "compact_selected_candidates_kernel launch");
                impl_->ev_stop.record(stream);
                std::uint32_t boundary_errors = 0;
                check_cuda(
                    cudaMemcpyAsync(
                        &boundary_errors,
                        device_boundary_errors.get(),
                        sizeof(boundary_errors),
                        cudaMemcpyDeviceToHost,
                        stream),
                    "cudaMemcpyAsync(reverse selection compaction errors)");
                check_cuda(
                    cudaStreamSynchronize(stream),
                    "cudaStreamSynchronize(reverse selection compaction)");
                result.compaction_gpu_milliseconds +=
                    impl_->ev_stop.elapsed_since(impl_->ev_start);
                if (boundary_errors != 0) {
                    throw std::runtime_error(fmt::format(
                        "GPU reverse selection compaction reported {} boundary errors",
                        boundary_errors));
                }

                impl_->ev_start.record(stream);
                const auto gather_blocks = static_cast<std::uint32_t>(
                    std::min<std::size_t>(selection_count, 65535));
                gather_selected_descriptors_kernel<<<
                    gather_blocks,
                    kSiftDescriptorDimension,
                    0,
                    stream>>>(
                    device_pairs.get(),
                    device_selections.get(),
                    selection_count,
                    selected_descriptors.get(),
                    selected_sums.get());
                check_cuda(
                    cudaGetLastError(),
                    "gather_selected_descriptors_kernel launch");
                tensor_core_top_two_kernel<<<
                    static_cast<std::uint32_t>(reverse_task_count),
                    kForwardThreadsPerBlock,
                    0,
                    stream>>>(
                    device_reverse_pairs.get(),
                    device_reverse_task_offsets.get(),
                    static_cast<std::uint32_t>(host_reverse_pairs.size()),
                    minimum_accepted_scores_ptr,
                    device_reverse_directions.get());
                check_cuda(
                    cudaGetLastError(),
                    "tensor_core_top_two_kernel(selective reverse) launch");
                impl_->ev_stop.record(stream);

                impl_->ev_aux_start.record(stream);
                const auto scatter_blocks = static_cast<std::uint32_t>(
                    std::min<std::size_t>(
                        (selection_count + kCompactionThreads - 1) /
                            kCompactionThreads,
                        65535));
                scatter_reverse_directions_kernel<<<
                    scatter_blocks,
                    kCompactionThreads,
                    0,
                    stream>>>(
                    device_pairs.get(),
                    static_cast<std::uint32_t>(active.size()),
                    device_selections.get(),
                    selection_count,
                    device_reverse_directions.get(),
                    reverse_direction_count,
                    device_directions.get(),
                    device_boundary_errors.get());
                check_cuda(
                    cudaGetLastError(),
                    "scatter_reverse_directions_kernel launch");
                impl_->ev_aux_stop.record(stream);

                boundary_errors = 0;
                check_cuda(
                    cudaMemcpyAsync(
                        &boundary_errors,
                        device_boundary_errors.get(),
                        sizeof(boundary_errors),
                        cudaMemcpyDeviceToHost,
                        stream),
                    "cudaMemcpyAsync(reverse compaction errors)");
                check_cuda(
                    cudaStreamSynchronize(stream),
                    "cudaStreamSynchronize(reverse compaction)");
                result.gpu_milliseconds +=
                    impl_->ev_stop.elapsed_since(impl_->ev_start);
                result.compaction_gpu_milliseconds +=
                    impl_->ev_aux_stop.elapsed_since(impl_->ev_aux_start);
                ++result.tensor_core_launches;
                result.selective_reverse_launches = 1;

                if (boundary_errors != 0) {
                    throw std::runtime_error(fmt::format(
                        "GPU reverse compaction reported {} boundary errors",
                        boundary_errors));
                }
            }
        }

        auto& device_filter_summaries = impl_->scratch_filter_summaries;
        device_filter_summaries.allocate(active.size());
        impl_->ev_start.record(stream);
        count_compacted_matches_kernel<<<
            static_cast<std::uint32_t>(active.size()),
            kCompactionThreads,
            0,
            stream>>>(
            device_pairs.get(),
            device_directions.get(),
            options.cross_check,
            options.max_num_matches,
            options.min_num_matches,
            device_filter_summaries.get());
        check_cuda(
            cudaGetLastError(),
            "count_compacted_matches_kernel launch");
        impl_->ev_stop.record(stream);

        std::vector<DeviceFilterSummary> filter_summaries(active.size());
        check_cuda(
            cudaMemcpyAsync(
                filter_summaries.data(),
                device_filter_summaries.get(),
                device_filter_summaries.bytes(),
                cudaMemcpyDeviceToHost,
                stream),
            "cudaMemcpyAsync(compacted match counts)");
        check_cuda(
            cudaStreamSynchronize(stream),
            "cudaStreamSynchronize(compacted match counts)");
        result.compaction_gpu_milliseconds +=
            impl_->ev_stop.elapsed_since(impl_->ev_start);

        std::vector<DeviceOutputPlan> host_output_plans(active.size());
        std::size_t compacted_match_count = 0;
        for (std::size_t active_index = 0;
             active_index < active.size();
             ++active_index) {
            const ActivePair& pair = active[active_index];
            const DeviceFilterSummary summary = filter_summaries[active_index];
            const std::uint64_t capped = std::min<std::uint64_t>(
                summary.mutual_accepted,
                options.max_num_matches);
            const std::uint64_t expected_output =
                capped >= options.min_num_matches ? capped : 0;
            if (summary.boundary_errors != 0 ||
                summary.forward_accepted > pair.rows ||
                summary.mutual_accepted > summary.forward_accepted ||
                summary.output_count != expected_output) {
                throw std::runtime_error(fmt::format(
                    "GPU match compaction failed its boundary checks for request {}: forward={} mutual={} output={} expected={} rows={} errors={}",
                    pair.request_index,
                    summary.forward_accepted,
                    summary.mutual_accepted,
                    summary.output_count,
                    expected_output,
                    pair.rows,
                    summary.boundary_errors));
            }

            PairResult& pair_result = result.pairs[pair.request_index];
            pair_result.forward_accepted = summary.forward_accepted;
            pair_result.cross_check_dropped =
                options.cross_check
                    ? summary.forward_accepted - summary.mutual_accepted
                    : 0;
            pair_result.max_count_dropped =
                summary.mutual_accepted - capped;
            pair_result.min_count_dropped =
                expected_output == 0 ? capped : 0;
            host_output_plans[active_index] = {
                .output_offset = compacted_match_count,
                .output_count = summary.output_count,
                .reserved = 0,
            };
            compacted_match_count = checked_add(
                compacted_match_count,
                summary.output_count,
                "compacted match count");
        }

        const std::size_t compacted_match_bytes = checked_multiply(
            compacted_match_count,
            sizeof(FeatureMatch),
            "compacted match output");
        if (compacted_match_bytes > result.temporary_workspace_bytes) {
            throw std::logic_error(fmt::format(
                "Compacted match workspace {} exceeds planned bound {}",
                compacted_match_bytes,
                result.temporary_workspace_bytes));
        }
        result.compacted_match_bytes_downloaded = compacted_match_bytes;

        if (compacted_match_count != 0) {
            auto& device_output_plans = impl_->scratch_output_plans;
            auto& device_compacted_matches = impl_->scratch_compacted_matches;
            auto& device_boundary_errors = impl_->scratch_boundary_errors;
            device_output_plans.allocate(host_output_plans.size());
            device_compacted_matches.allocate(compacted_match_count);
            device_boundary_errors.allocate(1);
            copy_to_device(
                device_output_plans,
                std::span<const DeviceOutputPlan>(host_output_plans),
                stream);
            check_cuda(
                cudaMemsetAsync(
                    device_boundary_errors.get(),
                    0,
                    device_boundary_errors.bytes(),
                    stream),
                "cudaMemsetAsync(match pack errors)");

            impl_->ev_start.record(stream);
            pack_compacted_matches_kernel<<<
                static_cast<std::uint32_t>(active.size()),
                kCompactionThreads,
                0,
                stream>>>(
                device_pairs.get(),
                device_output_plans.get(),
                device_directions.get(),
                options.cross_check,
                compacted_match_count,
                device_compacted_matches.get(),
                device_boundary_errors.get());
            check_cuda(
                cudaGetLastError(),
                "pack_compacted_matches_kernel launch");
            impl_->ev_stop.record(stream);

            std::uint32_t boundary_errors = 0;
            std::vector<FeatureMatch> compacted_matches(
                compacted_match_count);
            check_cuda(
                cudaMemcpyAsync(
                    &boundary_errors,
                    device_boundary_errors.get(),
                    sizeof(boundary_errors),
                    cudaMemcpyDeviceToHost,
                    stream),
                "cudaMemcpyAsync(match pack errors)");
            check_cuda(
                cudaMemcpyAsync(
                    compacted_matches.data(),
                    device_compacted_matches.get(),
                    compacted_match_bytes,
                    cudaMemcpyDeviceToHost,
                    stream),
                "cudaMemcpyAsync(compacted matches)");
            check_cuda(
                cudaStreamSynchronize(stream),
                "cudaStreamSynchronize(compacted matches)");
            result.compaction_gpu_milliseconds +=
                impl_->ev_stop.elapsed_since(impl_->ev_start);
            if (boundary_errors != 0) {
                throw std::runtime_error(fmt::format(
                    "GPU match packing reported {} boundary errors",
                    boundary_errors));
            }
            for (std::size_t active_index = 0;
                 active_index < active.size();
                 ++active_index) {
                const ActivePair& pair = active[active_index];
                const DeviceOutputPlan plan = host_output_plans[active_index];
                PairResult& pair_result = result.pairs[pair.request_index];
                if (plan.output_offset > compacted_matches.size() ||
                    plan.output_count >
                        compacted_matches.size() - plan.output_offset) {
                    throw std::logic_error(fmt::format(
                        "Compacted match slice is outside the downloaded output for request {}",
                        pair.request_index));
                }
                pair_result.matches.resize(plan.output_count);
                std::copy_n(
                    compacted_matches.data() + plan.output_offset,
                    plan.output_count,
                    pair_result.matches.data());
                for (std::size_t index = 0;
                     index < pair_result.matches.size();
                     ++index) {
                    const FeatureMatch match = pair_result.matches[index];
                    if (match.index1 >= pair.rows || match.index2 >= pair.cols ||
                        (index != 0 &&
                         pair_result.matches[index - 1].index1 >= match.index1)) {
                        throw std::logic_error(fmt::format(
                            "Deterministic compacted match invariant failed for request {} at output {}",
                            pair.request_index,
                            index));
                    }
                }
            }
        }
        return result;
    }
} // namespace lfs::sfm::cuda
