/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/tensor_spatial_ops.hpp"
#include "core/cuda_error.hpp"
#include "internal/cuda_stream_context.hpp"
#include "internal/stream_lifetime.hpp"
#include "internal/tensor_impl.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace lfs::core {

    namespace {

        constexpr uint64_t kEmptyVoxelKey = ~0ULL;
        constexpr size_t kMinVoxelCap = 4096;
        constexpr size_t kMaxVoxelCap = 16ULL * 1024ULL * 1024ULL; // 128 MiB max
        constexpr float kVoxelCoordLimit = 1000000.0f;

        cudaStream_t resolve_live_cuda_stream(const cudaStream_t requested,
                                              const cudaStream_t fallback) noexcept {
            if (requested != nullptr && !is_stream_retired(requested)) {
                return requested;
            }
            const cudaStream_t current = getCurrentCUDAStream();
            if (current != nullptr && !is_stream_retired(current)) {
                return current;
            }
            if (fallback != nullptr && !is_stream_retired(fallback)) {
                return fallback;
            }
            return nullptr;
        }

        double clamp_quantile(const float q) noexcept {
            if (!std::isfinite(q)) {
                return (std::isnan(q) || q < 0.0f) ? 0.0 : 1.0;
            }
            return std::clamp(static_cast<double>(q), 0.0, 1.0);
        }

        bool buffers_overlap(const void* a, const size_t a_bytes,
                             const void* b, const size_t b_bytes) noexcept {
            if (!a || !b || a_bytes == 0 || b_bytes == 0) {
                return false;
            }
            const auto a0 = reinterpret_cast<uintptr_t>(a);
            const auto b0 = reinterpret_cast<uintptr_t>(b);
            const auto a1 = a0 + a_bytes;
            const auto b1 = b0 + b_bytes;
            return a0 < b1 && b0 < a1;
        }

        void flagged_indices_on_stream(
            const Tensor& dense_mask,
            Tensor& out_indices_i32,
            Tensor& out_count_i32,
            const cudaStream_t target_stream) {
            const size_t n = dense_mask.numel();
            LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                           "flagged_indices_async input exceeds INT32_MAX elements");
            LFS_ASSERT_MSG(out_indices_i32.is_contiguous() && out_count_i32.is_contiguous(),
                           "flagged_indices_async outputs must be contiguous");
            LFS_ASSERT_MSG(out_indices_i32.device() == dense_mask.device() &&
                               out_count_i32.device() == dense_mask.device(),
                           "flagged_indices_async output device must match mask device");
            pin_operands({&dense_mask, &out_indices_i32, &out_count_i32});
            LFS_ASSERT_MSG(!buffers_overlap(out_indices_i32.data_ptr(), out_indices_i32.bytes(),
                                            out_count_i32.data_ptr(), out_count_i32.bytes()) &&
                               !buffers_overlap(dense_mask.data_ptr(), dense_mask.bytes(),
                                                out_indices_i32.data_ptr(), out_indices_i32.bytes()) &&
                               !buffers_overlap(dense_mask.data_ptr(), dense_mask.bytes(),
                                                out_count_i32.data_ptr(), out_count_i32.bytes()),
                           "flagged_indices_async outputs must not overlap each other or mask");

            if (dense_mask.device() == Device::CUDA) {
                dense_mask.sync_to_stream(target_stream);
                dense_mask.record_stream(target_stream);
                out_indices_i32.sync_to_stream(target_stream);
                out_indices_i32.record_stream(target_stream);
                out_indices_i32.set_stream(target_stream);
                out_count_i32.sync_to_stream(target_stream);
                out_count_i32.record_stream(target_stream);
                out_count_i32.set_stream(target_stream);
                tensor_ops::launch_flagged_indices_cuda(
                    dense_mask.ptr<uint8_t>(), n,
                    out_indices_i32.ptr<int32_t>(),
                    out_count_i32.ptr<int32_t>(),
                    target_stream);
                return;
            }

            const uint8_t* m = dense_mask.ptr<uint8_t>();
            int32_t* dst = out_indices_i32.ptr<int32_t>();
            int32_t count = 0;
            for (size_t i = 0; i < n; ++i) {
                if (m[i] != 0) {
                    dst[count++] = static_cast<int32_t>(i);
                }
            }
            *out_count_i32.ptr<int32_t>() = count;
        }

        uint64_t pack_voxel_key_cpu(int64_t ix, int64_t iy, int64_t iz) noexcept {
            constexpr int64_t kBias = 1LL << 20;
            constexpr uint64_t kMask = (1ULL << 21) - 1ULL;
            const uint64_t ux = static_cast<uint64_t>(ix + kBias) & kMask;
            const uint64_t uy = static_cast<uint64_t>(iy + kBias) & kMask;
            const uint64_t uz = static_cast<uint64_t>(iz + kBias) & kMask;
            return (ux << 42) | (uy << 21) | uz;
        }

        uint64_t hash_voxel_key_cpu(uint64_t key) noexcept {
            key ^= key >> 33;
            key *= 0xff51afd7ed558ccdULL;
            key ^= key >> 33;
            key *= 0xc4ceb9fe1a85ec53ULL;
            key ^= key >> 33;
            return key;
        }

        size_t next_power_of_two(size_t v) noexcept {
            if (v <= 1) {
                return 1;
            }
            --v;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            if constexpr (sizeof(size_t) > 4) {
                v |= v >> 32;
            }
            return v + 1;
        }

    } // namespace

    SampledXyzBounds compute_sampled_xyz_bounds(
        const Tensor& xyz,
        const size_t max_samples,
        const float low_quantile,
        const float high_quantile) {
        SampledXyzBounds out{};
        if (!xyz.is_valid() || xyz.ndim() != 2 || xyz.shape()[1] != 3 || xyz.shape()[0] == 0) {
            return out;
        }
        const Tensor f32 = xyz.as_dtype(DataType::Float32).contiguous();
        const size_t n = f32.shape()[0];
        const size_t step = (max_samples > 0 && n > max_samples)
                                ? ((n + max_samples - 1) / max_samples)
                                : 1;
        const size_t sample_count = (n + step - 1) / step;
        LFS_ASSERT_MSG(sample_count <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                       "compute_sampled_xyz_bounds sample count exceeds INT32_MAX");
        const double lo_q = clamp_quantile(low_quantile);
        const double hi_q = clamp_quantile(high_quantile);

        if (f32.device() == Device::CUDA) {
            const cudaStream_t s = resolve_live_cuda_stream(nullptr, f32.stream());
            f32.sync_to_stream(s);
            f32.record_stream(s);
            pin_operands({&f32});
            tensor_ops::launch_sampled_xyz_bounds_cuda(
                f32.ptr<float>(), n, step,
                static_cast<float>(lo_q), static_cast<float>(hi_q), &out, s);
            return out;
        }

        const float* p = f32.ptr<float>();
        std::vector<float> xs, ys, zs;
        xs.reserve(sample_count);
        ys.reserve(sample_count);
        zs.reserve(sample_count);
        for (size_t i = 0; i < n; i += step) {
            const float x = p[3 * i + 0];
            const float y = p[3 * i + 1];
            const float z = p[3 * i + 2];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                xs.push_back(x);
                ys.push_back(y);
                zs.push_back(z);
            }
        }
        if (xs.empty()) {
            return out;
        }
        out.valid_count = xs.size();
        out.valid = true;
        const size_t last = xs.size() - 1;
        const size_t lo_idx = std::min(last, static_cast<size_t>(lo_q * static_cast<double>(last)));
        const size_t hi_idx = std::min(last, static_cast<size_t>(hi_q * static_cast<double>(last)));

        auto summarize_axis = [&](std::vector<float>& v, int c) {
            std::sort(v.begin(), v.end());
            out.min[c] = v.front();
            out.max[c] = v.back();
            out.q_low[c] = v[lo_idx];
            out.q_high[c] = v[hi_idx];
        };
        summarize_axis(xs, 0);
        summarize_axis(ys, 1);
        summarize_axis(zs, 2);
        return out;
    }

    FiniteXyzMinMax compute_finite_xyz_minmax(const Tensor& xyz) {
        FiniteXyzMinMax out{};
        if (!xyz.is_valid() || xyz.ndim() != 2 || xyz.shape()[1] != 3 || xyz.shape()[0] == 0) {
            return out;
        }
        const Tensor f32 = xyz.as_dtype(DataType::Float32).contiguous();
        const size_t n = f32.shape()[0];
        if (f32.device() == Device::CUDA) {
            const cudaStream_t s = resolve_live_cuda_stream(nullptr, f32.stream());
            f32.sync_to_stream(s);
            f32.record_stream(s);
            pin_operands({&f32});
            tensor_ops::launch_finite_xyz_minmax_cuda(f32.ptr<float>(), n, &out, s);
            return out;
        }

        const float* p = f32.ptr<float>();
        float lo[3] = {
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
        };
        float hi[3] = {
            -std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };
        size_t count = 0;
        for (size_t i = 0; i < n; ++i) {
            const float x = p[3 * i + 0];
            const float y = p[3 * i + 1];
            const float z = p[3 * i + 2];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                lo[0] = std::min(lo[0], x);
                lo[1] = std::min(lo[1], y);
                lo[2] = std::min(lo[2], z);
                hi[0] = std::max(hi[0], x);
                hi[1] = std::max(hi[1], y);
                hi[2] = std::max(hi[2], z);
                ++count;
            }
        }
        if (count > 0) {
            out.valid = true;
            out.valid_count = count;
            for (int c = 0; c < 3; ++c) {
                out.min[c] = lo[c];
                out.max[c] = hi[c];
            }
        }
        return out;
    }

    void TensorVoxelOccupancy::clear() {
        table_ = Tensor{};
        overflow_ = Tensor{};
        capacity_ = 0;
        max_capacity_ = 0;
        inserted_points_ = 0;
        cell_inv_ = 0.0f;
    }

    bool TensorVoxelOccupancy::had_overflow() const {
        if (!overflow_.is_valid()) {
            return false;
        }
        return overflow_.item<int32_t>() > 0;
    }

    void TensorVoxelOccupancy::reset(const size_t expected_entries,
                                     const float cell_inv,
                                     const Device device,
                                     const cudaStream_t stream,
                                     const size_t max_capacity) {
        if (!(cell_inv > 0.0f) || !std::isfinite(cell_inv)) {
            clear();
            return;
        }
        max_capacity_ = (max_capacity > 0)
                            ? std::clamp(next_power_of_two(max_capacity), kMinVoxelCap, kMaxVoxelCap)
                            : kMaxVoxelCap;
        const size_t desired = std::clamp(next_power_of_two(std::max<size_t>(expected_entries, 1) * 2),
                                          kMinVoxelCap, max_capacity_);
        cell_inv_ = cell_inv;
        inserted_points_ = 0;

        if (device == Device::CUDA) {
            const cudaStream_t target_stream = resolve_live_cuda_stream(stream, nullptr);
            if (!table_.is_valid() || table_.device() != Device::CUDA || capacity_ != desired) {
                CUDAStreamGuard guard(target_stream);
                table_ = Tensor::empty({desired}, Device::CUDA, DataType::Int64);
                capacity_ = desired;
            } else {
                table_.sync_to_stream(target_stream);
                table_.record_stream(target_stream);
                table_.set_stream(target_stream);
            }
            if (!overflow_.is_valid() || overflow_.device() != Device::CUDA) {
                CUDAStreamGuard guard(target_stream);
                overflow_ = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            } else {
                overflow_.sync_to_stream(target_stream);
                overflow_.record_stream(target_stream);
                overflow_.set_stream(target_stream);
                LFS_CUDA_CHECK(cudaMemsetAsync(overflow_.data_ptr(), 0, overflow_.bytes(), target_stream));
            }
            LFS_CUDA_CHECK(cudaMemsetAsync(table_.data_ptr(), 0xFF, table_.bytes(), target_stream));
        } else {
            if (!table_.is_valid() || table_.device() != Device::CPU || capacity_ != desired) {
                table_ = Tensor::empty({desired}, Device::CPU, DataType::Int64);
                capacity_ = desired;
            }
            if (!overflow_.is_valid() || overflow_.device() != Device::CPU) {
                overflow_ = Tensor::zeros({1}, Device::CPU, DataType::Int32);
            } else {
                *overflow_.ptr<int32_t>() = 0;
            }
            std::memset(table_.data_ptr(), 0xFF, table_.bytes());
        }
    }

    void TensorVoxelOccupancy::ensure_capacity_for(const size_t additional_points,
                                                   const cudaStream_t stream) {
        const size_t cap_limit = (max_capacity_ > 0) ? max_capacity_ : kMaxVoxelCap;
        if (!table_.is_valid() || capacity_ == 0 || capacity_ >= cap_limit) {
            return;
        }
        const size_t projected = inserted_points_ + additional_points;
        if (projected * 2 <= capacity_) {
            return;
        }
        const size_t new_cap = std::clamp(next_power_of_two(projected * 2), capacity_ * 2, cap_limit);
        if (new_cap <= capacity_) {
            return;
        }
        const size_t new_mask = new_cap - 1;
        if (table_.device() == Device::CUDA) {
            const cudaStream_t target_stream = resolve_live_cuda_stream(stream, table_.stream());
            CUDAStreamGuard guard(target_stream);
            Tensor new_table = Tensor::empty({new_cap}, Device::CUDA, DataType::Int64);
            LFS_CUDA_CHECK(cudaMemsetAsync(new_table.data_ptr(), 0xFF, new_table.bytes(), target_stream));
            table_.sync_to_stream(target_stream);
            table_.record_stream(target_stream);
            overflow_.sync_to_stream(target_stream);
            overflow_.record_stream(target_stream);
            overflow_.set_stream(target_stream);
            pin_operands({&table_, &new_table, &overflow_});
            tensor_ops::launch_voxel_occupancy_rehash_cuda(
                reinterpret_cast<const uint64_t*>(table_.data_ptr()),
                capacity_,
                reinterpret_cast<uint64_t*>(new_table.data_ptr()),
                new_mask,
                overflow_.ptr<int32_t>(),
                target_stream);
            table_ = std::move(new_table);
            capacity_ = new_cap;
            return;
        }

        Tensor new_table = Tensor::empty({new_cap}, Device::CPU, DataType::Int64);
        std::memset(new_table.data_ptr(), 0xFF, new_table.bytes());
        const auto* old_tbl = reinterpret_cast<const uint64_t*>(table_.data_ptr());
        auto* new_tbl = reinterpret_cast<uint64_t*>(new_table.data_ptr());
        for (size_t i = 0; i < capacity_; ++i) {
            const uint64_t key = old_tbl[i];
            if (key == kEmptyVoxelKey) {
                continue;
            }
            size_t slot = static_cast<size_t>(hash_voxel_key_cpu(key)) & new_mask;
            for (size_t probe = 0; probe < new_cap; ++probe) {
                if (new_tbl[slot] == kEmptyVoxelKey || new_tbl[slot] == key) {
                    new_tbl[slot] = key;
                    break;
                }
                slot = (slot + 1) & new_mask;
            }
        }
        table_ = std::move(new_table);
        capacity_ = new_cap;
    }

    void TensorVoxelOccupancy::insert_points(const Tensor& xyz, const cudaStream_t stream) {
        if (!table_.is_valid() || capacity_ == 0 || !(cell_inv_ > 0.0f) ||
            !xyz.is_valid() || xyz.ndim() != 2 || xyz.shape()[1] != 3 || xyz.shape()[0] == 0) {
            return;
        }
        const Tensor pts = xyz.as_device(table_.device()).as_dtype(DataType::Float32).contiguous();
        const size_t n = pts.shape()[0];
        const cudaStream_t resolved_stream =
            (table_.device() == Device::CUDA) ? resolve_live_cuda_stream(stream, table_.stream()) : nullptr;
        ensure_capacity_for(n, resolved_stream);
        const size_t mask = capacity_ - 1;

        if (table_.device() == Device::CUDA) {
            const cudaStream_t target_stream = resolved_stream;
            pts.sync_to_stream(target_stream);
            pts.record_stream(target_stream);
            table_.sync_to_stream(target_stream);
            table_.record_stream(target_stream);
            table_.set_stream(target_stream);
            overflow_.sync_to_stream(target_stream);
            overflow_.record_stream(target_stream);
            overflow_.set_stream(target_stream);
            pin_operands({&table_, &overflow_, &pts});
            tensor_ops::launch_voxel_occupancy_insert_cuda(
                reinterpret_cast<uint64_t*>(table_.data_ptr()),
                mask, pts.ptr<float>(), n, cell_inv_,
                overflow_.ptr<int32_t>(), target_stream);
            inserted_points_ += n;
            return;
        }

        auto* tbl = reinterpret_cast<uint64_t*>(table_.data_ptr());
        int32_t* ovf = overflow_.ptr<int32_t>();
        const float* p = pts.ptr<float>();
        for (size_t i = 0; i < n; ++i) {
            const float x = p[3 * i + 0], y = p[3 * i + 1], z = p[3 * i + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                continue;
            }
            const float sx = x * cell_inv_, sy = y * cell_inv_, sz = z * cell_inv_;
            if (std::abs(sx) > kVoxelCoordLimit || std::abs(sy) > kVoxelCoordLimit ||
                std::abs(sz) > kVoxelCoordLimit) {
                continue;
            }
            const uint64_t key = pack_voxel_key_cpu(
                static_cast<int64_t>(std::floor(sx)),
                static_cast<int64_t>(std::floor(sy)),
                static_cast<int64_t>(std::floor(sz)));
            size_t slot = static_cast<size_t>(hash_voxel_key_cpu(key)) & mask;
            bool stored = false;
            for (size_t probe = 0; probe < capacity_; ++probe) {
                const uint64_t cur = tbl[slot];
                if (cur == key) {
                    stored = true;
                    break;
                }
                if (cur == kEmptyVoxelKey) {
                    tbl[slot] = key;
                    stored = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if (!stored && ovf) {
                ++(*ovf);
            }
        }
        inserted_points_ += n;
    }

    Tensor TensorVoxelOccupancy::query_occupied(const Tensor& xyz,
                                                const int neighbor_radius,
                                                const cudaStream_t stream) const {
        if (!xyz.is_valid() || xyz.ndim() != 2 || xyz.shape()[1] != 3) {
            return Tensor{};
        }
        const size_t n = xyz.shape()[0];
        const Device target_dev = table_.is_valid() ? table_.device() : xyz.device();
        if (n == 0 || empty()) {
            return Tensor::zeros({n}, target_dev, DataType::Bool);
        }
        const Tensor pts = xyz.as_device(target_dev).as_dtype(DataType::Float32).contiguous();
        const size_t mask = capacity_ - 1;

        if (target_dev == Device::CUDA) {
            const cudaStream_t table_stream = table_.stream();
            const cudaStream_t target_stream = resolve_live_cuda_stream(stream, table_stream);
            CUDAStreamGuard guard(target_stream);
            Tensor out = Tensor::empty({n}, Device::CUDA, DataType::Bool);
            pts.sync_to_stream(target_stream);
            pts.record_stream(target_stream);
            table_.sync_to_stream(target_stream);
            table_.record_stream(target_stream);
            pin_operands({&table_, &pts, &out});
            tensor_ops::launch_voxel_occupancy_query_cuda(
                reinterpret_cast<const uint64_t*>(table_.data_ptr()),
                mask, pts.ptr<float>(), n, cell_inv_, neighbor_radius,
                out.ptr<uint8_t>(), target_stream);
            // Order subsequent mutations on table_'s live home stream after this query read.
            if (target_stream != table_stream &&
                (table_stream == nullptr || !is_stream_retired(table_stream))) {
                waitForCUDAStream(table_stream, target_stream);
            }
            return out;
        }

        Tensor out = Tensor::zeros({n}, Device::CPU, DataType::Bool);
        const auto* tbl = reinterpret_cast<const uint64_t*>(table_.data_ptr());
        const float* p = pts.ptr<float>();
        auto* dst = out.ptr<uint8_t>();
        auto contains = [&](uint64_t key) -> bool {
            size_t slot = static_cast<size_t>(hash_voxel_key_cpu(key)) & mask;
            for (size_t probe = 0; probe < capacity_; ++probe) {
                const uint64_t cur = tbl[slot];
                if (cur == key) {
                    return true;
                }
                if (cur == kEmptyVoxelKey) {
                    return false;
                }
                slot = (slot + 1) & mask;
            }
            return false;
        };
        for (size_t i = 0; i < n; ++i) {
            const float x = p[3 * i + 0], y = p[3 * i + 1], z = p[3 * i + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                continue;
            }
            const float sx = x * cell_inv_, sy = y * cell_inv_, sz = z * cell_inv_;
            if (std::abs(sx) > kVoxelCoordLimit || std::abs(sy) > kVoxelCoordLimit ||
                std::abs(sz) > kVoxelCoordLimit) {
                continue;
            }
            const int64_t ix = static_cast<int64_t>(std::floor(sx));
            const int64_t iy = static_cast<int64_t>(std::floor(sy));
            const int64_t iz = static_cast<int64_t>(std::floor(sz));
            bool found = false;
            if (neighbor_radius <= 0) {
                found = contains(pack_voxel_key_cpu(ix, iy, iz));
            } else {
                for (int dz = -neighbor_radius; dz <= neighbor_radius && !found; ++dz) {
                    for (int dy = -neighbor_radius; dy <= neighbor_radius && !found; ++dy) {
                        for (int dx = -neighbor_radius; dx <= neighbor_radius; ++dx) {
                            if (contains(pack_voxel_key_cpu(ix + dx, iy + dy, iz + dz))) {
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }
            dst[i] = found ? uint8_t{1} : uint8_t{0};
        }
        return out;
    }

    void flagged_indices_async(
        const Tensor& mask,
        Tensor& out_indices_i32,
        Tensor& out_count_i32,
        const cudaStream_t stream) {
        LFS_ASSERT_MSG(mask.is_valid() && mask.ndim() == 1,
                       "flagged_indices_async requires a valid 1D mask");
        LFS_ASSERT_MSG(mask.dtype() == DataType::Bool || mask.dtype() == DataType::UInt8,
                       "flagged_indices_async requires Bool or UInt8 mask");
        LFS_ASSERT_MSG(out_indices_i32.is_valid() && out_indices_i32.dtype() == DataType::Int32 &&
                           out_indices_i32.numel() >= mask.numel(),
                       "flagged_indices_async out_indices_i32 too small or wrong dtype");
        LFS_ASSERT_MSG(out_count_i32.is_valid() && out_count_i32.dtype() == DataType::Int32 &&
                           out_count_i32.numel() >= 1,
                       "flagged_indices_async out_count_i32 must be Int32 with at least 1 element");

        const Tensor dense_mask = mask.contiguous();
        const cudaStream_t target_stream =
            (dense_mask.device() == Device::CUDA) ? resolve_live_cuda_stream(stream, dense_mask.stream()) : nullptr;
        flagged_indices_on_stream(dense_mask, out_indices_i32, out_count_i32, target_stream);
    }

    Tensor compact_rows_by_mask(
        const Tensor& data,
        const Tensor& mask,
        const cudaStream_t stream) {
        LFS_ASSERT_MSG(data.is_valid() && mask.is_valid() && data.ndim() >= 1 && mask.ndim() == 1,
                       "compact_rows_by_mask requires valid data and 1D mask");
        LFS_ASSERT_MSG(mask.dtype() == DataType::Bool || mask.dtype() == DataType::UInt8,
                       "compact_rows_by_mask requires Bool or UInt8 mask");
        LFS_ASSERT_MSG(data.shape()[0] == mask.shape()[0],
                       "compact_rows_by_mask row count mismatch");

        const Tensor dense_data = data.contiguous();
        const Tensor dense_mask = mask.as_device(dense_data.device()).contiguous();
        const size_t n = dense_data.shape()[0];

        std::vector<size_t> out_dims = dense_data.shape().dims();
        if (n == 0) {
            out_dims[0] = 0;
            return Tensor::empty(TensorShape(out_dims), dense_data.device(), dense_data.dtype());
        }

        size_t row_elems = 1;
        for (size_t d = 1; d < dense_data.ndim(); ++d) {
            row_elems *= dense_data.shape()[d];
        }
        const size_t row_bytes = row_elems * dtype_size(dense_data.dtype());

        if (dense_data.device() == Device::CUDA) {
            const cudaStream_t target_stream = resolve_live_cuda_stream(stream, dense_data.stream());
            CUDAStreamGuard guard(target_stream);
            Tensor indices = Tensor::empty({n}, Device::CUDA, DataType::Int32);
            Tensor d_count = Tensor::empty({1}, Device::CUDA, DataType::Int32);
            flagged_indices_on_stream(dense_mask, indices, d_count, target_stream);

            int32_t h_count = 0;
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                &h_count, d_count.ptr<int32_t>(), sizeof(int32_t),
                cudaMemcpyDeviceToHost, target_stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(target_stream));
            LFS_ASSERT_MSG(h_count >= 0 && static_cast<size_t>(h_count) <= n,
                           "compact_rows_by_mask received out-of-range flagged count");

            out_dims[0] = static_cast<size_t>(h_count);
            Tensor out = Tensor::empty(TensorShape(out_dims), Device::CUDA, dense_data.dtype());
            if (h_count > 0 && row_bytes > 0) {
                dense_data.sync_to_stream(target_stream);
                dense_data.record_stream(target_stream);
                indices.record_stream(target_stream);
                out.record_stream(target_stream);
                pin_operands({&dense_data, &indices, &out});
                tensor_ops::launch_gather_rows_bytes_cuda(
                    dense_data.data_ptr(),
                    indices.ptr<int32_t>(),
                    out.data_ptr(),
                    static_cast<size_t>(h_count),
                    row_bytes,
                    target_stream);
            }
            return out;
        }

        const uint8_t* m = dense_mask.ptr<uint8_t>();
        size_t keep_count = 0;
        for (size_t i = 0; i < n; ++i) {
            if (m[i] != 0) {
                ++keep_count;
            }
        }
        out_dims[0] = keep_count;
        Tensor out = Tensor::empty(TensorShape(out_dims), Device::CPU, dense_data.dtype());
        if (keep_count > 0 && row_bytes > 0) {
            const auto* src = static_cast<const uint8_t*>(dense_data.data_ptr());
            auto* dst = static_cast<uint8_t*>(out.data_ptr());
            size_t out_row = 0;
            for (size_t i = 0; i < n; ++i) {
                if (m[i] != 0) {
                    std::memcpy(dst + out_row * row_bytes, src + i * row_bytes, row_bytes);
                    ++out_row;
                }
            }
        }
        return out;
    }

    std::vector<Tensor> compact_rows_multi_by_mask(
        const std::span<const Tensor> inputs,
        const Tensor& mask,
        const cudaStream_t stream) {
        std::vector<Tensor> results;
        results.resize(inputs.size());
        if (inputs.empty()) {
            return results;
        }
        LFS_ASSERT_MSG(mask.is_valid() && mask.ndim() == 1,
                       "compact_rows_multi_by_mask requires a valid 1D mask");
        LFS_ASSERT_MSG(mask.dtype() == DataType::Bool || mask.dtype() == DataType::UInt8,
                       "compact_rows_multi_by_mask requires Bool or UInt8 mask");
        const size_t n = mask.shape()[0];

        Device target_dev = mask.device();
        for (const auto& t : inputs) {
            if (t.is_valid()) {
                target_dev = t.device();
                break;
            }
        }
        const Tensor dense_mask = mask.as_device(target_dev).contiguous();

        std::vector<Tensor> dense_inputs(inputs.size());
        for (size_t k = 0; k < inputs.size(); ++k) {
            if (!inputs[k].is_valid()) {
                continue;
            }
            LFS_ASSERT_MSG(inputs[k].ndim() >= 1 && inputs[k].shape()[0] == n,
                           "compact_rows_multi_by_mask row count mismatch");
            dense_inputs[k] = inputs[k].as_device(target_dev).contiguous();
        }

        if (n == 0) {
            for (size_t k = 0; k < inputs.size(); ++k) {
                if (!dense_inputs[k].is_valid()) {
                    continue;
                }
                auto dims = dense_inputs[k].shape().dims();
                dims[0] = 0;
                results[k] = Tensor::empty(TensorShape(dims), target_dev, dense_inputs[k].dtype());
            }
            return results;
        }

        if (target_dev == Device::CUDA) {
            const cudaStream_t target_stream = resolve_live_cuda_stream(stream, dense_mask.stream());
            CUDAStreamGuard guard(target_stream);
            Tensor indices = Tensor::empty({n}, Device::CUDA, DataType::Int32);
            Tensor d_count = Tensor::empty({1}, Device::CUDA, DataType::Int32);
            flagged_indices_on_stream(dense_mask, indices, d_count, target_stream);

            int32_t h_count = 0;
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                &h_count, d_count.ptr<int32_t>(), sizeof(int32_t),
                cudaMemcpyDeviceToHost, target_stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(target_stream));
            LFS_ASSERT_MSG(h_count >= 0 && static_cast<size_t>(h_count) <= n,
                           "compact_rows_multi_by_mask received out-of-range flagged count");

            const size_t keep_count = static_cast<size_t>(h_count);
            for (size_t k = 0; k < inputs.size(); ++k) {
                if (!dense_inputs[k].is_valid()) {
                    continue;
                }
                auto dims = dense_inputs[k].shape().dims();
                dims[0] = keep_count;
                results[k] = Tensor::empty(TensorShape(dims), Device::CUDA, dense_inputs[k].dtype());
                size_t row_elems = 1;
                for (size_t d = 1; d < dense_inputs[k].ndim(); ++d) {
                    row_elems *= dense_inputs[k].shape()[d];
                }
                const size_t row_bytes = row_elems * dtype_size(dense_inputs[k].dtype());
                if (keep_count > 0 && row_bytes > 0) {
                    dense_inputs[k].sync_to_stream(target_stream);
                    dense_inputs[k].record_stream(target_stream);
                    indices.record_stream(target_stream);
                    results[k].record_stream(target_stream);
                    pin_operands({&dense_inputs[k], &indices, &results[k]});
                    tensor_ops::launch_gather_rows_bytes_cuda(
                        dense_inputs[k].data_ptr(),
                        indices.ptr<int32_t>(),
                        results[k].data_ptr(),
                        keep_count,
                        row_bytes,
                        target_stream);
                }
            }
            return results;
        }

        const uint8_t* m = dense_mask.ptr<uint8_t>();
        std::vector<size_t> keep_indices;
        keep_indices.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (m[i] != 0) {
                keep_indices.push_back(i);
            }
        }
        const size_t keep_count = keep_indices.size();
        for (size_t k = 0; k < inputs.size(); ++k) {
            if (!dense_inputs[k].is_valid()) {
                continue;
            }
            auto dims = dense_inputs[k].shape().dims();
            dims[0] = keep_count;
            results[k] = Tensor::empty(TensorShape(dims), Device::CPU, dense_inputs[k].dtype());
            size_t row_elems = 1;
            for (size_t d = 1; d < dense_inputs[k].ndim(); ++d) {
                row_elems *= dense_inputs[k].shape()[d];
            }
            const size_t row_bytes = row_elems * dtype_size(dense_inputs[k].dtype());
            if (keep_count > 0 && row_bytes > 0) {
                const auto* src = static_cast<const uint8_t*>(dense_inputs[k].data_ptr());
                auto* dst = static_cast<uint8_t*>(results[k].data_ptr());
                for (size_t out_row = 0; out_row < keep_count; ++out_row) {
                    std::memcpy(dst + out_row * row_bytes, src + keep_indices[out_row] * row_bytes, row_bytes);
                }
            }
        }
        return results;
    }

    QuantilesSummary compute_1d_quantiles(
        const Tensor& values,
        const std::span<const float> quantiles,
        const size_t max_samples,
        const cudaStream_t stream) {
        QuantilesSummary out{};
        if (!values.is_valid() || values.numel() == 0 || quantiles.empty()) {
            return out;
        }
        const Tensor f32 = values.as_dtype(DataType::Float32).contiguous();
        const size_t n = f32.numel();
        const size_t step = (max_samples > 0 && n > max_samples)
                                ? ((n + max_samples - 1) / max_samples)
                                : 1;
        const size_t sample_count = (n + step - 1) / step;
        LFS_ASSERT_MSG(sample_count <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                       "compute_1d_quantiles sample count exceeds INT32_MAX");

        std::vector<float> clamped_quantiles(quantiles.size());
        for (size_t i = 0; i < quantiles.size(); ++i) {
            clamped_quantiles[i] = static_cast<float>(clamp_quantile(quantiles[i]));
        }

        if (f32.device() == Device::CUDA) {
            const cudaStream_t s = resolve_live_cuda_stream(stream, f32.stream());
            f32.sync_to_stream(s);
            f32.record_stream(s);
            pin_operands({&f32});
            out.values.resize(quantiles.size(), 0.0f);
            size_t valid_count = 0;
            tensor_ops::launch_1d_quantiles_cuda(
                f32.ptr<float>(), n, step,
                clamped_quantiles.data(), clamped_quantiles.size(),
                out.values.data(), &valid_count, s);
            out.valid_count = valid_count;
            out.valid = valid_count > 0;
            if (!out.valid) {
                out.values.clear();
            }
            return out;
        }

        const float* p = f32.ptr<float>();
        std::vector<float> finite;
        finite.reserve(sample_count);
        for (size_t i = 0; i < n; i += step) {
            if (std::isfinite(p[i])) {
                finite.push_back(p[i]);
            }
        }
        if (finite.empty()) {
            return out;
        }
        std::sort(finite.begin(), finite.end());
        out.valid_count = finite.size();
        out.valid = true;
        out.values.resize(quantiles.size());
        const size_t last = finite.size() - 1;
        for (size_t q_i = 0; q_i < quantiles.size(); ++q_i) {
            const double q = clamp_quantile(quantiles[q_i]);
            const size_t idx = std::min(last, static_cast<size_t>(q * static_cast<double>(last)));
            out.values[q_i] = finite[idx];
        }
        return out;
    }

    QuantilesSummary compute_projected_quantiles(
        const Tensor& xyz,
        const std::array<float, 3> axis,
        const size_t max_samples,
        const std::span<const float> quantiles,
        const cudaStream_t stream) {
        QuantilesSummary out{};
        if (!xyz.is_valid() || xyz.ndim() != 2 || xyz.shape()[1] != 3 ||
            xyz.shape()[0] == 0 || quantiles.empty()) {
            return out;
        }
        const Tensor f32 = xyz.as_dtype(DataType::Float32).contiguous();
        const size_t n = f32.shape()[0];
        const size_t step = (max_samples > 0 && n > max_samples)
                                ? ((n + max_samples - 1) / max_samples)
                                : 1;
        const size_t sample_count = (n + step - 1) / step;
        LFS_ASSERT_MSG(sample_count <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                       "compute_projected_quantiles sample count exceeds INT32_MAX");

        std::vector<float> clamped_quantiles(quantiles.size());
        for (size_t i = 0; i < quantiles.size(); ++i) {
            clamped_quantiles[i] = static_cast<float>(clamp_quantile(quantiles[i]));
        }

        if (f32.device() == Device::CUDA) {
            const cudaStream_t s = resolve_live_cuda_stream(stream, f32.stream());
            f32.sync_to_stream(s);
            f32.record_stream(s);
            pin_operands({&f32});
            out.values.resize(quantiles.size(), 0.0f);
            size_t valid_count = 0;
            tensor_ops::launch_projected_quantiles_cuda(
                f32.ptr<float>(), n, step,
                axis[0], axis[1], axis[2],
                clamped_quantiles.data(), clamped_quantiles.size(),
                out.values.data(), &valid_count, s);
            out.valid_count = valid_count;
            out.valid = valid_count > 0;
            if (!out.valid) {
                out.values.clear();
            }
            return out;
        }

        const float* p = f32.ptr<float>();
        std::vector<float> finite;
        finite.reserve(sample_count);
        for (size_t i = 0; i < n; i += step) {
            const float x = p[3 * i + 0];
            const float y = p[3 * i + 1];
            const float z = p[3 * i + 2];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                const float proj = x * axis[0] + y * axis[1] + z * axis[2];
                if (std::isfinite(proj)) {
                    finite.push_back(proj);
                }
            }
        }
        if (finite.empty()) {
            return out;
        }
        std::sort(finite.begin(), finite.end());
        out.valid_count = finite.size();
        out.valid = true;
        out.values.resize(quantiles.size());
        const size_t last = finite.size() - 1;
        for (size_t q_i = 0; q_i < quantiles.size(); ++q_i) {
            const double q = clamp_quantile(quantiles[q_i]);
            const size_t idx = std::min(last, static_cast<size_t>(q * static_cast<double>(last)));
            out.values[q_i] = finite[idx];
        }
        return out;
    }

    Tensor erode_binary_mask_u8(
        const Tensor& mask_u8,
        const int radius,
        const cudaStream_t stream) {
        LFS_ASSERT_MSG(mask_u8.is_valid() && mask_u8.ndim() == 2 &&
                           (mask_u8.dtype() == DataType::UInt8 || mask_u8.dtype() == DataType::Bool),
                       "erode_binary_mask_u8 requires a 2D UInt8 or Bool tensor");
        const Tensor src = mask_u8.as_dtype(DataType::UInt8).contiguous();
        const int height = static_cast<int>(src.shape()[0]);
        const int width = static_cast<int>(src.shape()[1]);
        if (height <= 0 || width <= 0) {
            return src.clone();
        }
        const int clamped_radius = std::max(0, radius);

        if (src.device() == Device::CUDA) {
            const cudaStream_t target_stream = resolve_live_cuda_stream(stream, src.stream());
            CUDAStreamGuard guard(target_stream);
            Tensor tmp = Tensor::empty(src.shape(), Device::CUDA, DataType::UInt8);
            Tensor dst = Tensor::empty(src.shape(), Device::CUDA, DataType::UInt8);
            src.sync_to_stream(target_stream);
            src.record_stream(target_stream);
            tmp.record_stream(target_stream);
            dst.record_stream(target_stream);
            pin_operands({&src, &tmp, &dst});
            tensor_ops::launch_erode_binary_mask_u8_cuda(
                src.ptr<uint8_t>(), tmp.ptr<uint8_t>(), dst.ptr<uint8_t>(),
                width, height, clamped_radius, target_stream);
            return dst;
        }

        if (clamped_radius == 0) {
            Tensor dst = Tensor::empty(src.shape(), Device::CPU, DataType::UInt8);
            const uint8_t* sp = src.ptr<uint8_t>();
            uint8_t* dp = dst.ptr<uint8_t>();
            const size_t total = src.numel();
            for (size_t i = 0; i < total; ++i) {
                dp[i] = sp[i] != 0 ? uint8_t{255} : uint8_t{0};
            }
            return dst;
        }

        Tensor tmp = Tensor::empty(src.shape(), Device::CPU, DataType::UInt8);
        Tensor dst = Tensor::empty(src.shape(), Device::CPU, DataType::UInt8);
        const uint8_t* sp = src.ptr<uint8_t>();
        uint8_t* tp = tmp.ptr<uint8_t>();
        uint8_t* dp = dst.ptr<uint8_t>();
        for (int y = 0; y < height; ++y) {
            const uint8_t* srow = sp + static_cast<size_t>(y) * width;
            uint8_t* trow = tp + static_cast<size_t>(y) * width;
            for (int x = 0; x < width; ++x) {
                const int x0 = std::max(0, x - radius);
                const int x1 = std::min(width - 1, x + radius);
                uint8_t keep = 255;
                for (int k = x0; k <= x1; ++k) {
                    if (srow[k] == 0) {
                        keep = 0;
                        break;
                    }
                }
                trow[x] = keep;
            }
        }
        for (int y = 0; y < height; ++y) {
            const int y0 = std::max(0, y - radius);
            const int y1 = std::min(height - 1, y + radius);
            uint8_t* drow = dp + static_cast<size_t>(y) * width;
            for (int x = 0; x < width; ++x) {
                uint8_t keep = 255;
                for (int k = y0; k <= y1; ++k) {
                    if (tp[static_cast<size_t>(k) * width + x] == 0) {
                        keep = 0;
                        break;
                    }
                }
                drow[x] = keep;
            }
        }
        return dst;
    }

    void apply_packed_bitmask_footprint_u8_(
        Tensor& dst_u8,
        const Tensor& bits_a,
        const Tensor& bits_b,
        const int side,
        const cudaStream_t stream) {
        if (!dst_u8.is_valid() || dst_u8.ndim() != 2 || dst_u8.dtype() != DataType::UInt8 || side <= 0) {
            return;
        }
        const size_t side_u = static_cast<size_t>(side);
        LFS_ASSERT_MSG(side_u <= std::numeric_limits<size_t>::max() / side_u,
                       "apply_packed_bitmask_footprint_u8_ side^2 overflow");
        const size_t side_sq = side_u * side_u;
        const size_t required_bytes = (side_sq >> 3) + ((side_sq & 7u) ? 1u : 0u);
        const bool have_a = bits_a.is_valid() && bits_a.numel() > 0;
        const bool have_b = bits_b.is_valid() && bits_b.numel() > 0;
        if (!have_a && !have_b) {
            return;
        }
        LFS_ASSERT_MSG(!have_a || bits_a.numel() >= required_bytes,
                       "apply_packed_bitmask_footprint_u8_ bits_a smaller than ceil(side^2 / 8)");
        LFS_ASSERT_MSG(!have_b || bits_b.numel() >= required_bytes,
                       "apply_packed_bitmask_footprint_u8_ bits_b smaller than ceil(side^2 / 8)");
        LFS_ASSERT_MSG(dst_u8.is_contiguous(),
                       "apply_packed_bitmask_footprint_u8_ requires contiguous destination");
        const int height = static_cast<int>(dst_u8.shape()[0]);
        const int width = static_cast<int>(dst_u8.shape()[1]);
        if (width <= 0 || height <= 0) {
            return;
        }

        const Tensor a = have_a ? bits_a.as_device(dst_u8.device()).as_dtype(DataType::UInt8).contiguous() : Tensor{};
        const Tensor b = have_b ? bits_b.as_device(dst_u8.device()).as_dtype(DataType::UInt8).contiguous() : Tensor{};

        if (dst_u8.device() == Device::CUDA) {
            const cudaStream_t target_stream = resolve_live_cuda_stream(stream, dst_u8.stream());
            dst_u8.sync_to_stream(target_stream);
            dst_u8.record_stream(target_stream);
            dst_u8.set_stream(target_stream);
            if (have_a) {
                a.sync_to_stream(target_stream);
                a.record_stream(target_stream);
            }
            if (have_b) {
                b.sync_to_stream(target_stream);
                b.record_stream(target_stream);
            }
            pin_operands({&dst_u8, &a, &b});
            tensor_ops::launch_apply_packed_bitmask_footprint_u8_cuda(
                dst_u8.ptr<uint8_t>(), width, height,
                have_a ? a.ptr<uint8_t>() : nullptr,
                have_b ? b.ptr<uint8_t>() : nullptr,
                side, target_stream);
            return;
        }

        const uint8_t* pa = have_a ? a.ptr<uint8_t>() : nullptr;
        const uint8_t* pb = have_b ? b.ptr<uint8_t>() : nullptr;
        auto masked_at = [&](int sx, int sy) -> bool {
            const size_t idx = static_cast<size_t>(sy) * side_u + static_cast<size_t>(sx);
            const uint8_t bit = static_cast<uint8_t>(1u << (idx & 7u));
            return (pa && (pa[idx >> 3] & bit) != 0) || (pb && (pb[idx >> 3] & bit) != 0);
        };
        uint8_t* dst = dst_u8.ptr<uint8_t>();
        std::vector<uint8_t> keep(static_cast<size_t>(width));
        int cached_y0 = -1, cached_y1 = -1;
        bool any_masked = false;
        for (int y = 0; y < height; ++y) {
            const int sy0 = static_cast<int>(static_cast<int64_t>(y) * side / height);
            const int sy1 = std::min(side, std::max(sy0 + 1, static_cast<int>((static_cast<int64_t>(y + 1) * side + height - 1) / height)));
            if (sy0 != cached_y0 || sy1 != cached_y1) {
                cached_y0 = sy0;
                cached_y1 = sy1;
                any_masked = false;
                for (int x = 0; x < width; ++x) {
                    const int sx0 = static_cast<int>(static_cast<int64_t>(x) * side / width);
                    const int sx1 = std::min(side, std::max(sx0 + 1, static_cast<int>((static_cast<int64_t>(x + 1) * side + width - 1) / width)));
                    bool masked = false;
                    for (int sy = sy0; sy < sy1 && !masked; ++sy) {
                        for (int sx = sx0; sx < sx1; ++sx) {
                            if (masked_at(sx, sy)) {
                                masked = true;
                                break;
                            }
                        }
                    }
                    keep[static_cast<size_t>(x)] = masked ? 0 : 255;
                    any_masked |= masked;
                }
            }
            if (!any_masked) {
                continue;
            }
            uint8_t* row = dst + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int x = 0; x < width; ++x) {
                row[x] &= keep[static_cast<size_t>(x)];
            }
        }
    }

} // namespace lfs::core
