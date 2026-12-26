/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/splat_data.hpp"
#include "core/cuda/initial_scales.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "core/device/flat_surfel.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/sh_value_quant.hpp"
#include "core/shareable_allocation_limit.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_serialization_sink.hpp"
#include "core/tensor_sh.hpp"
#include "nanoflann.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#if LFS_HAS_CUDA
#include <cuda_runtime.h>
#endif
#include <exception>
#include <expected>
#include <format>
#include <ios>
#include <limits>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
    constexpr int MAX_SUPPORTED_SH_DEGREE = 3;
    constexpr size_t SH_CHANNELS = 3;

    template <typename Index>
    [[nodiscard]] std::vector<lfs::core::SplatData::FrozenRange> remap_frozen_ranges_after_keep(
        const std::vector<lfs::core::SplatData::FrozenRange>& ranges,
        const size_t old_size,
        const std::vector<Index>& kept_indices) {
        if (ranges.empty() || old_size == 0 || kept_indices.empty()) {
            return {};
        }

        std::vector<unsigned char> old_frozen(old_size, 0);
        for (const auto& range : ranges) {
            if (range.count == 0 || range.start >= old_size) {
                continue;
            }
            const size_t end = range.count > old_size - range.start
                                   ? old_size
                                   : range.start + range.count;
            std::fill(old_frozen.begin() + static_cast<std::ptrdiff_t>(range.start),
                      old_frozen.begin() + static_cast<std::ptrdiff_t>(end),
                      1);
        }

        std::vector<lfs::core::SplatData::FrozenRange> remapped;
        size_t range_start = 0;
        while (range_start < kept_indices.size()) {
            while (range_start < kept_indices.size()) {
                const auto old_index = kept_indices[range_start];
                if (old_index >= 0 &&
                    static_cast<size_t>(old_index) < old_frozen.size() &&
                    old_frozen[static_cast<size_t>(old_index)]) {
                    break;
                }
                ++range_start;
            }
            if (range_start >= kept_indices.size()) {
                break;
            }

            size_t range_end = range_start + 1;
            while (range_end < kept_indices.size()) {
                const auto old_index = kept_indices[range_end];
                if (old_index < 0 ||
                    static_cast<size_t>(old_index) >= old_frozen.size() ||
                    !old_frozen[static_cast<size_t>(old_index)]) {
                    break;
                }
                ++range_end;
            }

            remapped.push_back({range_start, range_end - range_start});
            range_start = range_end;
        }
        return remapped;
    }

    // Point cloud adaptor for nanoflann
    struct PointCloudAdaptor {
        const float* points;
        size_t num_points;

        PointCloudAdaptor(const float* pts, size_t n)
            : points(pts),
              num_points(n) {}

        inline size_t kdtree_get_point_count() const { return num_points; }

        inline float kdtree_get_pt(const size_t idx, const size_t dim) const {
            return points[idx * 3 + dim];
        }

        template <class BBOX>
        bool kdtree_get_bbox(BBOX& /* bb */) const { return false; }
    };

    using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<float, PointCloudAdaptor>,
        PointCloudAdaptor,
        3>;

    /**
     * @brief Compute mean distance to 3 nearest neighbors for each point
     */
    lfs::core::Tensor compute_mean_neighbor_distances(const lfs::core::Tensor& points) {
        if (!points.is_valid() || points.ndim() != 2 || points.size(1) != 3) {
            LOG_ERROR("Input points must have shape [N, 3], got {}", points.shape().str());
            return lfs::core::Tensor();
        }
        if (points.dtype() != lfs::core::DataType::Float32) {
            LOG_ERROR("Input points must be float32");
            return lfs::core::Tensor();
        }

        const size_t num_points = static_cast<size_t>(points.size(0));
        if (num_points <= 1) {
            return lfs::core::Tensor::full({num_points}, 0.01f, points.device());
        }

#if LFS_HAS_CUDA
        if (lfs::core::gpu_backend_of(points) == lfs::core::GpuBackend::CUDA && num_points >= 4) {
            const lfs::core::GpuBackendScope scope(lfs::core::GpuBackend::CUDA);
            const auto contig = points.is_contiguous() ? points : points.contiguous();
            auto result = lfs::core::Tensor::empty({num_points}, lfs::core::Device::GPU,
                                                   lfs::core::DataType::Float32);
            lfs::core::cuda::mean_knn_distances(contig, result);
            return result;
        }
#endif

        const auto cpu_points =
            (points.device() == lfs::core::Device::CPU ? points : points.cpu()).contiguous();
        const float* const data = cpu_points.ptr<float>();

        PointCloudAdaptor cloud(data, static_cast<int>(num_points));
        KDTree index(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));

        auto result = lfs::core::Tensor::empty({num_points}, lfs::core::Device::CPU);
        float* const result_data = result.ptr<float>();

#pragma omp parallel for if (num_points > 1000)
        for (int i = 0; i < static_cast<int>(num_points); i++) {
            const float query_pt[3] = {
                data[static_cast<size_t>(i) * 3 + 0],
                data[static_cast<size_t>(i) * 3 + 1],
                data[static_cast<size_t>(i) * 3 + 2]};

            const size_t num_results = std::min<size_t>(4, num_points);
            size_t ret_indices[4];
            float out_dists_sqr[4];

            nanoflann::KNNResultSet<float> resultSet(num_results);
            resultSet.init(ret_indices, out_dists_sqr);
            index.findNeighbors(resultSet, &query_pt[0], nanoflann::SearchParameters(10));

            float sum_dist = 0.0f;
            int valid_neighbors = 0;

            for (size_t j = 0; j < num_results && valid_neighbors < 3; j++) {
                if (out_dists_sqr[j] > 1e-8f) {
                    sum_dist += std::sqrt(out_dists_sqr[j]);
                    valid_neighbors++;
                }
            }

            result_data[i] = (valid_neighbors > 0) ? (sum_dist / valid_neighbors) : 0.01f;
        }

        return points.device() == lfs::core::Device::CPU ? result : result.to(points.device());
    }

    lfs::core::Tensor compute_mrnf_knn_log_scales(const lfs::core::Tensor& points) {
        auto cpu_points = points.cpu();
        const int num_points = cpu_points.size(0);

        if (cpu_points.ndim() != 2 || cpu_points.size(1) != 3) {
            LOG_ERROR("Input points must have shape [N, 3], got {}", cpu_points.shape().str());
            return lfs::core::Tensor();
        }

        if (cpu_points.dtype() != lfs::core::DataType::Float32) {
            LOG_ERROR("Input points must be float32");
            return lfs::core::Tensor();
        }

        // Match MRNF: if there are too few points, use log_scale=0.
        if (num_points < 3) {
            auto zeros = lfs::core::Tensor::zeros(
                {static_cast<size_t>(num_points), 3},
                lfs::core::Device::CPU);
            return zeros.to(points.device());
        }

        const float* data = cpu_points.ptr<float>();

        constexpr float percentile = 0.75f;
        std::vector<float> x_vals;
        std::vector<float> y_vals;
        std::vector<float> z_vals;
        x_vals.reserve(num_points);
        y_vals.reserve(num_points);
        z_vals.reserve(num_points);
        for (int i = 0; i < num_points; ++i) {
            const float x = data[i * 3 + 0];
            const float y = data[i * 3 + 1];
            const float z = data[i * 3 + 2];
            if (std::isfinite(x))
                x_vals.push_back(x);
            if (std::isfinite(y))
                y_vals.push_back(y);
            if (std::isfinite(z))
                z_vals.push_back(z);
        }

        if (x_vals.empty() || y_vals.empty() || z_vals.empty()) {
            auto zeros = lfs::core::Tensor::zeros(
                {static_cast<size_t>(num_points), 3},
                lfs::core::Device::CPU);
            return zeros.to(points.device());
        }

        std::sort(x_vals.begin(), x_vals.end());
        std::sort(y_vals.begin(), y_vals.end());
        std::sort(z_vals.begin(), z_vals.end());

        const auto idx_pair = [percentile](const size_t len) {
            const size_t lower_idx = static_cast<size_t>(((1.0f - percentile) / 2.0f) * static_cast<float>(len));
            const size_t upper_idx =
                std::min(len - 1, static_cast<size_t>(((1.0f + percentile) / 2.0f) * static_cast<float>(len)));
            return std::pair<size_t, size_t>{lower_idx, upper_idx};
        };

        const auto [lx, ux] = idx_pair(x_vals.size());
        const auto [ly, uy] = idx_pair(y_vals.size());
        const auto [lz, uz] = idx_pair(z_vals.size());

        const float ex = (x_vals[ux] - x_vals[lx]) * 0.5f;
        const float ey = (y_vals[uy] - y_vals[ly]) * 0.5f;
        const float ez = (z_vals[uz] - z_vals[lz]) * 0.5f;

        float sorted_extents[3] = {ex, ey, ez};
        std::sort(sorted_extents, sorted_extents + 3);
        const float median_size = std::max(sorted_extents[1] * 2.0f, 0.01f);
        const float max_scale = median_size * 0.1f;

        PointCloudAdaptor cloud(data, num_points);
        KDTree index(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));

        auto result = lfs::core::Tensor::zeros(
            {static_cast<size_t>(num_points), 3},
            lfs::core::Device::CPU);
        float* result_data = result.ptr<float>();

#pragma omp parallel for if (num_points > 1000)
        for (int i = 0; i < num_points; i++) {
            const float query_pt[3] = {
                data[i * 3 + 0],
                data[i * 3 + 1],
                data[i * 3 + 2]};

            constexpr size_t num_results = 3; // self + 2 nearest neighbors
            std::vector<size_t> ret_indices(num_results);
            std::vector<float> out_dists_sqr(num_results);

            nanoflann::KNNResultSet<float> result_set(num_results);
            result_set.init(&ret_indices[0], &out_dists_sqr[0]);
            // SearchParameters takes an approximation epsilon; zero requests an exact KNN result.
            index.findNeighbors(result_set, &query_pt[0], nanoflann::SearchParameters(0));

            const float a1 = std::sqrt(std::max(out_dists_sqr[1], 0.0f));
            const float a2 = std::sqrt(std::max(out_dists_sqr[2], 0.0f));
            const float dist = (a1 + a2) * 0.25f;
            const float log_scale = std::log(std::clamp(dist, 1e-3f, max_scale));

            result_data[i * 3 + 0] = log_scale;
            result_data[i * 3 + 1] = log_scale;
            result_data[i * 3 + 2] = log_scale;
        }

        return result.to(points.device());
    }

    // MRNF initial scales into `scaling`: the CUDA kernel when the means live on CUDA, else the CPU search.
    void mrnf_initial_scales(const lfs::core::Tensor& means, lfs::core::Tensor& scaling) {
#if LFS_HAS_CUDA
        if (lfs::core::gpu_backend_of(means) == lfs::core::GpuBackend::CUDA) {
            lfs::core::cuda::mrnf_knn_log_scales(means, scaling);
            return;
        }
#endif
        scaling.copy_from(compute_mrnf_knn_log_scales(means));
    }

    // Flattens the initial splats along their surface normals: the CUDA kernels when the scales live on CUDA, else
    // the same math on the host. Supplied normals must have one row per splat; otherwise a neighborhood fit finds them.
    void flat_surfel_init(const lfs::core::Tensor& means, const lfs::core::Tensor& normals,
                          lfs::core::Tensor& scaling, lfs::core::Tensor& rotation,
                          const float flat_ratio, const float tangent_scale, const float min_scale,
                          const bool geometry_adaptive) {
        using namespace lfs::core;
#if LFS_HAS_CUDA
        if (gpu_backend_of(scaling) == GpuBackend::CUDA) {
            cuda::init_flat_surfel_rotations_and_scales(means, normals, scaling, rotation, flat_ratio, tangent_scale,
                                                        min_scale, geometry_adaptive);
            return;
        }
#endif
        const size_t count = scaling.size(0);
        if (count == 0)
            return;
        const bool has_normals = normals.is_valid() && normals.ndim() == 2 && normals.size(0) == count && normals.size(1) == 3;
        const bool adaptive = geometry_adaptive && count >= 32;
        const auto host = [](const Tensor& tensor) { return tensor.to(DataType::Float32).cpu().contiguous(); };
        const Tensor supplied = has_normals ? host(normals) : Tensor{};

        std::vector<flat_surfel::LocalShape> shapes;
        if (adaptive || (!has_normals && count >= 3)) {
            const Tensor points = host(means);
            const float* const data = points.ptr<float>();
            PointCloudAdaptor cloud(data, count);
            KDTree index(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
            shapes.resize(count);
            tbb::parallel_for(tbb::blocked_range<size_t>(0, count, 256), [&](const tbb::blocked_range<size_t>& range) {
                for (size_t i = range.begin(); i != range.end(); ++i) {
                    KDTree::IndexType rows[flat_surfel::kNeighbors];
                    float distances[flat_surfel::kNeighbors];
                    const size_t found = index.knnSearch(data + i * 3, flat_surfel::kNeighbors, rows, distances);
                    shapes[i] = flat_surfel::shape_from_neighbors(static_cast<int>(found), [&](const int k, float* xyz) {
                        std::copy_n(data + size_t{rows[k]} * 3, 3, xyz);
                        return std::isfinite(distances[k]);
                    });
                }
            });
        }

        Tensor scales = Tensor::empty(scaling.shape(), Device::CPU);
        Tensor rotations = Tensor::empty(rotation.shape(), Device::CPU);
        scales.copy_from(host(scaling));
        const float log_tangent = std::log(std::clamp(tangent_scale, 0.05f, 10.0f));
        const float log_flat = std::log(std::clamp(flat_ratio, 1e-4f, 1.0f));
        const float min_log = std::log(std::max(min_scale, 1e-6f));
        const float* const normal_rows = has_normals ? supplied.ptr<float>() : nullptr;
        float* const scale_rows = scales.ptr<float>();
        float* const rotation_rows = rotations.ptr<float>();
        tbb::parallel_for(tbb::blocked_range<size_t>(0, count, 4096), [&](const tbb::blocked_range<size_t>& range) {
            for (size_t i = range.begin(); i != range.end(); ++i) {
                const auto* const shape = shapes.empty() ? nullptr : &shapes[i];
                const auto* const fitted = adaptive ? shape : nullptr;
                flat_surfel::init_flat_surfel(
                    normal_rows ? normal_rows + i * 3 : (shape ? shape->normal : nullptr),
                    fitted ? &fitted->planarity : nullptr, fitted ? &fitted->linearity : nullptr,
                    fitted ? fitted->major_axis : nullptr,
                    scale_rows + i * 3, rotation_rows + i * 4, log_tangent, log_flat, min_log);
            }
        });
        scaling.copy_from(scales);
        rotation.copy_from(rotations);
    }

    // Allocate a 1D swizzled-layout shN tensor sized for `n` primitives with `capacity`
    // primitive-row slots reserved. Zero-initialised so dead lanes & inactive coefficient
    // slots contribute nothing in Adam updates.
    //
    lfs::core::Tensor allocate_param_tensor(const lfs::core::TensorShape& shape,
                                            size_t capacity,
                                            const lfs::core::SplatTensorAllocator& allocator,
                                            std::string_view name,
                                            lfs::core::DataType dtype = lfs::core::DataType::Float32) {
        using namespace lfs::core;
        Tensor tensor = allocator
                            ? allocator(shape, capacity, dtype, name)
                            : Tensor::zeros_direct(shape, capacity, Device::GPU, dtype);
        tensor.set_name(std::string{name});
        return tensor;
    }

    lfs::core::Tensor home_param_tensor(const lfs::core::Tensor& gathered,
                                        const lfs::core::Tensor& capacity_src,
                                        const lfs::core::SplatTensorAllocator& allocator,
                                        std::string_view name) {
        using namespace lfs::core;
        if (!gathered.is_valid()) {
            return {};
        }
        if (!allocator) {
            Tensor out = gathered;
            out.set_name(std::string{name});
            return out;
        }
        const size_t n = gathered.shape().rank() > 0
                             ? static_cast<size_t>(gathered.shape()[0])
                             : static_cast<size_t>(gathered.numel());
        const size_t cap = std::max(n, capacity_src.is_valid() ? capacity_src.capacity() : n);
        Tensor dest = allocate_param_tensor(gathered.shape(), cap, allocator, name);
        dest.copy_from(gathered);
        return dest;
    }

    [[nodiscard]] uint32_t infer_swizzled_rest_coefficients(size_t n, size_t numel) {
        using namespace lfs::core;
        const size_t blocks = sh_swizzled_block_count(n);
        if (blocks == 0 || numel == 0) {
            return 0;
        }
        const size_t denom = blocks * kShReorderSize * 4u;
        const size_t slots = denom > 0 ? numel / denom : 0;
        if (slots == 0) {
            return 0;
        }
        if (slots <= 3) {
            return sh_rest_coefficients_for_degree(1);
        }
        if (slots <= 6) {
            return sh_rest_coefficients_for_degree(2);
        }
        return sh_rest_coefficients_for_degree(3);
    }

    lfs::core::Tensor allocate_swizzled_shN(size_t n, size_t capacity, uint32_t layout_coeffs_rest) {
        using namespace lfs::core;
        const size_t cap = std::max(capacity, n);
        // Always allocate float4-swizzled fp32 here. Training may convert in-place to
        // pad-dropped Float16 u16 codes via apply_shN_value_quant
        // so densify/export keep a float-native constructor path.
        const size_t logical_floats = sh_swizzled_float_count(n, layout_coeffs_rest);
        const size_t capacity_floats = sh_swizzled_float_count(cap, layout_coeffs_rest);
        if (capacity_floats == 0) {
            return Tensor::zeros({0}, Device::GPU);
        }
        return Tensor::zeros_direct(TensorShape({logical_floats}), capacity_floats, Device::GPU);
    }

    lfs::core::Tensor allocate_swizzled_shN(size_t n,
                                            size_t capacity,
                                            uint32_t layout_coeffs_rest,
                                            const lfs::core::SplatTensorAllocator& allocator,
                                            std::string_view name) {
        using namespace lfs::core;
        const size_t cap = std::max(capacity, n);
        const size_t logical_floats = sh_swizzled_float_count(n, layout_coeffs_rest);
        const size_t capacity_floats = sh_swizzled_float_count(cap, layout_coeffs_rest);
        if (capacity_floats == 0) {
            Tensor tensor = Tensor::zeros({0}, Device::GPU);
            tensor.set_name(std::string{name});
            return tensor;
        }
        if (allocator) {
            // Real SplatExportableStorage forces Float16 and clamps to pad-dropped
            // q16 cells — too small / wrong dtype for float construction — and
            // rejects the swizzled float shape outright once live-N swizzled cells
            // exceed the q16 region (SH1: 12 vs 9, SH3: 48 vs 45 cells/prim near
            // max-cap). Either way fall through to a float zeros_direct workspace;
            // apply_shN_value_quant later encodes into the exportable q16 region
            // via the same allocator.
            Tensor t;
            try {
                t = allocate_param_tensor(TensorShape({logical_floats}),
                                          capacity_floats,
                                          allocator,
                                          name,
                                          DataType::Float32);
            } catch (const ShareableAllocationLimitError& error) {
                LOG_INFO("allocate_swizzled_shN: allocator rejected float topology "
                         "for '{}' ({}); using zeros_direct workspace",
                         name,
                         error.what());
            } catch (const std::exception& error) {
                LOG_DEBUG("allocate_swizzled_shN: allocator rejected float topology "
                          "for '{}' ({}); using zeros_direct workspace",
                          name,
                          error.what());
            }
            if (t.is_valid() && t.dtype() == DataType::Float32 &&
                t.capacity() >= logical_floats) {
                return t;
            }
        }
        Tensor tensor = Tensor::zeros_direct(TensorShape({logical_floats}),
                                             capacity_floats,
                                             Device::GPU);
        tensor.set_name(std::string{name});
        return tensor;
    }

    lfs::core::Tensor home_swizzled_shN(const lfs::core::Tensor& gathered,
                                        size_t n,
                                        size_t primitive_capacity,
                                        uint32_t layout_rest,
                                        const lfs::core::SplatTensorAllocator& allocator,
                                        std::string_view name) {
        using namespace lfs::core;
        if (!gathered.is_valid()) {
            return {};
        }
        if (!allocator) {
            Tensor out = gathered;
            out.set_name(std::string{name});
            return out;
        }
        const size_t cap = std::max(n, primitive_capacity);
        Tensor dest = allocate_swizzled_shN(n, cap, layout_rest, allocator, name);
        dest.copy_from(gathered);
        return dest;
    }

    [[nodiscard]] uint32_t canonical_rest_coefficients(const lfs::core::Tensor& canonical) {
        if (!canonical.is_valid() || canonical.numel() == 0) {
            return 0;
        }
        if (canonical.ndim() == 3) {
            return static_cast<uint32_t>(std::min<size_t>(
                canonical.size(1), lfs::core::kShMaxCoeffsRest));
        }
        if (canonical.ndim() == 2) {
            return static_cast<uint32_t>(std::min<size_t>(
                canonical.size(1) / SH_CHANNELS, lfs::core::kShMaxCoeffsRest));
        }
        return 0;
    }

    void unpack_swizzled_into(const lfs::core::Tensor& source,
                              lfs::core::Tensor& destination,
                              size_t n, uint32_t rest) {
        using namespace lfs::core;
        sh_codec(source, destination, {.destination_format = ShFormat::Canonical, .source_rows = n, .destination_rows = n, .count = n, .source_rest = rest, .destination_rest = rest});
    }

    // Reorder a canonical-layout shN tensor into the swizzled `dst` buffer.
    // canonical may be [N, K, 3] or [N, K*3]. K may be smaller than the resident
    // layout; missing coefficients are zero-filled.
    // When dst is IEEE f16 (exportable GUI), stages through a float buffer then
    // converts element-wise so the CUDA reorder kernels stay float-native.
    void reorder_canonical_into_swizzled(
        const lfs::core::Tensor& canonical,
        lfs::core::Tensor& dst_swizzled,
        size_t n_primitives,
        uint32_t src_coeffs_rest,
        uint32_t layout_coeffs_rest) {
        using namespace lfs::core;
        if (n_primitives == 0 || !dst_swizzled.is_valid()) {
            return;
        }
        if (src_coeffs_rest == 0 || layout_coeffs_rest == 0) {
            return;
        }
        Tensor src = canonical;
        Tensor truncated;
        if (canonical.ndim() == 3 &&
            canonical.size(1) > src_coeffs_rest) {
            truncated = canonical.slice(1, 0, static_cast<int>(src_coeffs_rest)).contiguous();
            src = truncated;
        } else if (canonical.ndim() == 2 &&
                   canonical.size(1) > static_cast<size_t>(src_coeffs_rest) * SH_CHANNELS) {
            truncated = canonical.slice(
                                     1,
                                     0,
                                     static_cast<int>(src_coeffs_rest * SH_CHANNELS))
                            .contiguous();
            src = truncated;
        }
        const GpuBackendScope scope(gpu_backend_of(dst_swizzled).value_or(default_gpu_backend()));
        const Tensor input = (src.device() == dst_swizzled.device() ? src : src.to(dst_swizzled.device())).contiguous();
        sh_codec(input, dst_swizzled, {.source_format = ShFormat::Canonical, .destination_format = sh_storage_format(dst_swizzled, Tensor{}), .source_rows = n_primitives, .destination_rows = n_primitives, .count = n_primitives, .source_rest = src_coeffs_rest, .destination_rest = layout_coeffs_rest});
    }

    // The shN representation is DECLARED by SplatData state (dtype + bounds validity),
    // never inferred from element counts, because degree growth can coincide
    // with densification.
    enum class ShNRepr {
        F32Swizzle,    // fp32 float4-swizzle (pre-quant models, mutation workspaces)
        IeeeF16,       // IEEE half, fp32 topology (standalone viewer path, no bounds)
        Q16PadDropped, // pad-dropped q16 codes + per-block bounds (training resident)
    };

    [[nodiscard]] bool swizzled_storage_matches(const lfs::core::Tensor& shN,
                                                ShNRepr repr,
                                                const lfs::core::Tensor& bounds,
                                                size_t n,
                                                size_t capacity,
                                                uint32_t layout_coeffs_rest) {
        using namespace lfs::core;
        const size_t cap = std::max(capacity, n);
        if (!shN.is_valid() || shN.ndim() != 1)
            return false;
        switch (repr) {
        case ShNRepr::Q16PadDropped: {
            const size_t q16_need = sh_value_quant::sh_value_u16_count(n, layout_coeffs_rest);
            const size_t q16_cap = sh_value_quant::sh_value_u16_count(cap, layout_coeffs_rest);
            const size_t bounds_need = sh_value_quant::n_bounds_for_prims(n) * 2;
            return static_cast<size_t>(shN.shape()[0]) == q16_need &&
                   shN.capacity() >= q16_cap &&
                   bounds.is_valid() &&
                   static_cast<size_t>(bounds.numel()) >= bounds_need;
        }
        case ShNRepr::IeeeF16: {
            const size_t f16_need = sh_swizzled_float_count(n, layout_coeffs_rest);
            const size_t f16_cap = sh_swizzled_float_count(cap, layout_coeffs_rest);
            return static_cast<size_t>(shN.shape()[0]) == f16_need && shN.capacity() >= f16_cap;
        }
        case ShNRepr::F32Swizzle:
            break;
        }
        return static_cast<size_t>(shN.shape()[0]) == sh_swizzled_float_count(n, layout_coeffs_rest) &&
               shN.capacity() >= sh_swizzled_float_count(cap, layout_coeffs_rest);
    }

    // src_rest_hint == 0: same-layout grow/verify (capacity-padded buffers are
    // already complete — no-op). src_rest_hint > 0: forced relayout from the
    // caller-KNOWN old topology; element-count inference is never used to pick
    // a layout whose representation and topology are declared.
    void resize_swizzled_storage_preserving(lfs::core::Tensor& shN,
                                            ShNRepr repr,
                                            size_t n,
                                            size_t capacity,
                                            uint32_t layout_coeffs_rest,
                                            uint32_t src_rest_hint = 0) {
        using namespace lfs::core;
        const GpuBackendScope backend_scope(gpu_backend_of(shN).value_or(default_gpu_backend()));
        const size_t cap = std::max(capacity, n);

        // Q16 has exactly ONE writer: the sh_value codec commit under the trainer's
        // exclusion barrier (codes and bounds are rebuilt together, atomically).
        // A byte-level "preserving" resize here would extend codes without extending
        // bounds — silent corruption. Fail loudly instead.
        if (repr == ShNRepr::Q16PadDropped) {
            LOG_ERROR("resize_swizzled_storage_preserving called on q16 shN "
                      "(n={} cap={} rest={}): q16 storage is codec-owned; "
                      "callers must go through the sh_value mutation path",
                      n, cap, layout_coeffs_rest);
            throw std::runtime_error(
                "resize_swizzled_storage_preserving: q16 shN is codec-owned");
        }

        if (repr == ShNRepr::IeeeF16) {
            const size_t need = sh_swizzled_float_count(n, layout_coeffs_rest);
            const size_t need_cap = sh_swizzled_float_count(cap, layout_coeffs_rest);
            if (shN.capacity() >= need_cap) {
                if (static_cast<size_t>(shN.numel()) < need) {
                    shN.append_zeros(need - static_cast<size_t>(shN.numel()));
                }
                return;
            }
            Tensor grown = Tensor::zeros_direct(TensorShape({need}), need_cap, Device::GPU,
                                                DataType::Float16);
            if (shN.numel() > 0) {
                // The copy runs on the grown buffer's home stream, after its zero fill
                // there, once that stream has waited for the old buffer's writers.
                const size_t copy_n = std::min(static_cast<size_t>(shN.numel()), need);
                grown.slice(0, 0, copy_n).copy_from(shN.slice(0, 0, copy_n));
            }
            grown.set_name(shN.name().empty() ? "splat.shN" : shN.name());
            shN = std::move(grown);
            return;
        }

        // F32Swizzle. Same-layout mode: a capacity-padded mutation workspace already
        // carries the full layout for n — nothing to resize; numel-based inference
        // would misread the padding. Relayout mode (src_rest_hint
        // set) skips this and rebuilds from the declared old topology.
        if (src_rest_hint == 0 && shN.is_valid() &&
            static_cast<size_t>(shN.numel()) >= sh_swizzled_float_count(n, layout_coeffs_rest) &&
            shN.capacity() >= sh_swizzled_float_count(cap, layout_coeffs_rest)) {
            return;
        }

        const uint32_t old_layout_rest =
            src_rest_hint != 0
                ? src_rest_hint
                : ((shN.is_valid() && shN.ndim() == 1 && n > 0)
                       ? infer_swizzled_rest_coefficients(n, static_cast<size_t>(shN.numel()))
                       : 0u);

        Tensor old_canonical;
        if (shN.is_valid() && shN.numel() > 0 && n > 0 && old_layout_rest > 0) {
            old_canonical = Tensor::empty({n, static_cast<size_t>(old_layout_rest), SH_CHANNELS}, shN.device());
            unpack_swizzled_into(shN, old_canonical, n, old_layout_rest);
        }

        Tensor resized = allocate_swizzled_shN(n, cap, layout_coeffs_rest);
        const auto copy_rest = std::min(old_layout_rest, layout_coeffs_rest);
        if (copy_rest > 0 && old_canonical.is_valid() && old_canonical.numel() > 0) {
            reorder_canonical_into_swizzled(old_canonical,
                                            resized,
                                            n,
                                            copy_rest,
                                            layout_coeffs_rest);
        }
        shN = std::move(resized);
    }

} // anonymous namespace

namespace lfs::core {

    // ========== CONSTRUCTOR & DESTRUCTOR ==========

    SplatData::SplatData(int sh_degree,
                         Tensor means_,
                         Tensor sh0_,
                         Tensor shN_,
                         Tensor scaling_,
                         Tensor rotation_,
                         Tensor opacity_,
                         float scene_scale_,
                         ShNLayout shN_layout)
        : _max_sh_degree(sh_degree),
          _active_sh_degree(sh_degree), // Set to max degree when loading; training will override this
          _scene_scale(scene_scale_),
          _means(std::move(means_)),
          _sh0(std::move(sh0_)),
          _scaling(std::move(scaling_)),
          _rotation(std::move(rotation_)),
          _opacity(std::move(opacity_)) {
        const GpuBackendScope backend_scope(gpu_backend_of(_means).value_or(default_gpu_backend()));
        _means.set_name("splat.positions");
        _sh0.set_name("splat.sh0");
        _scaling.set_name("splat.scaling");
        _rotation.set_name("splat.rotation");
        _opacity.set_name("splat.opacity");
        const size_t n = _means.is_valid() ? static_cast<size_t>(_means.shape()[0]) : 0;
        const size_t capacity = _means.is_valid() ? std::max<size_t>(_means.capacity(), n) : n;
        uint32_t layout_coeffs_rest =
            static_cast<uint32_t>(sh_rest_coefficients_for_degree(_max_sh_degree));
        // Resident SH is a one-dimensional float4-swizzled buffer; canonical inputs are
        // rank-2/3.  A few transform/interop call sites clone the resident tensor through
        // this constructor without repeating the layout tag.  Preserve those coefficients
        // instead of silently treating the rank-1 storage as an empty canonical tensor.
        if (shN_layout == ShNLayout::Canonical && shN_.is_valid() && shN_.ndim() == 1 &&
            n > 0 && static_cast<size_t>(shN_.numel()) == sh_swizzled_float_count(n, layout_coeffs_rest)) {
            shN_layout = ShNLayout::Swizzled;
        }
        if (shN_layout == ShNLayout::Swizzled) {
            _shN = std::move(shN_);
            _shN.set_name("splat.shN");
            if (_shN.is_valid() && _shN.ndim() == 1 && n > 0) {
                const auto stored_rest = infer_swizzled_rest_coefficients(n, static_cast<size_t>(_shN.numel()));
                const size_t expected_for_requested_degree = sh_swizzled_float_count(n, layout_coeffs_rest);
                if (stored_rest > 0 && stored_rest != layout_coeffs_rest &&
                    static_cast<size_t>(_shN.numel()) == sh_swizzled_float_count(n, stored_rest)) {
                    Tensor old_canonical = Tensor::empty({n, static_cast<size_t>(stored_rest), SH_CHANNELS}, _shN.device());
                    unpack_swizzled_into(_shN, old_canonical, n, stored_rest);
                    Tensor resized = allocate_swizzled_shN(n, capacity, layout_coeffs_rest);
                    const auto copy_rest = std::min(stored_rest, layout_coeffs_rest);
                    reorder_canonical_into_swizzled(old_canonical,
                                                    resized,
                                                    n,
                                                    copy_rest,
                                                    layout_coeffs_rest);
                    _shN = std::move(resized);
                } else if (stored_rest > 0 &&
                           static_cast<size_t>(_shN.numel()) < expected_for_requested_degree) {
                    _max_sh_degree = sh_degree_for_rest_coefficients(stored_rest);
                    _active_sh_degree = std::min(_active_sh_degree, _max_sh_degree);
                    layout_coeffs_rest =
                        static_cast<uint32_t>(sh_rest_coefficients_for_degree(_max_sh_degree));
                }
            }
            // Accept float4-swizzle fp32/f16 topology OR pad-dropped q16 cell count.
            const size_t expected_floats = sh_swizzled_float_count(n, layout_coeffs_rest);
            const size_t expected_q16 =
                sh_value_quant::sh_value_u16_count(n, layout_coeffs_rest);
            const size_t have =
                _shN.is_valid() && _shN.ndim() == 1 ? static_cast<size_t>(_shN.shape()[0]) : 0;
            const bool shape_ok =
                have == expected_floats || (expected_q16 > 0 && have == expected_q16);
            if (!_shN.is_valid() || _shN.ndim() != 1 || !shape_ok) {
                _shN = allocate_swizzled_shN(n, capacity, layout_coeffs_rest);
            }
            _shN.set_name("splat.shN");
            return;
        }

        // Convert the canonical-layout shN argument into swizzled storage.
        _shN = allocate_swizzled_shN(n, capacity, layout_coeffs_rest);
        _shN.set_name("splat.shN");
        const auto src_rest = std::min(canonical_rest_coefficients(shN_), layout_coeffs_rest);
        if (shN_.is_valid() && shN_.numel() > 0 && n > 0 && src_rest > 0 && layout_coeffs_rest > 0) {
            reorder_canonical_into_swizzled(shN_, _shN, n, src_rest, layout_coeffs_rest);
        }
    }

    SplatData::~SplatData() = default;

    SplatData SplatData::readOnlySnapshot() const {
        SplatData copy;
        copy._max_sh_degree = _max_sh_degree;
        copy._active_sh_degree = _active_sh_degree;
        copy._scene_scale = _scene_scale;
        copy._means = _means;
        copy._sh0 = _sh0;
        copy._shN = _shN;
        copy._shN_value_bounds = _shN_value_bounds;
        copy._scaling = _scaling;
        copy._rotation = _rotation;
        copy._opacity = _opacity;
        copy._opacity_linear = _opacity_linear;
        copy._deleted = _deleted;
        copy._deleted_count.store(_deleted_count.load(std::memory_order_relaxed),
                                  std::memory_order_relaxed);
        return copy;
    }

    SplatData::DensificationRows SplatData::densification_rows(const size_t n) {
        auto& info = _densification_info;
        if (!info.is_valid() || info.numel() == 0 || info.dtype() != DataType::Float32 || n == 0)
            return {};
        if (info.ndim() == 2 && info.shape()[0] >= 2 && info.shape()[1] >= n)
            return {info.ptr<float>(), info.ptr<float>() + info.shape()[1]};
        if (info.ndim() == 1 && info.shape()[0] >= n)
            return {nullptr, info.ptr<float>()};
        return {};
    }

    template <typename CopyTensor>
    SplatData SplatData::copy_with(const CopyTensor& copy_tensor) const {
        // Tensor copies carry neither the name nor the row capacity.
        const auto copied = [&](const Tensor& src, const char* name) {
            if (!src.is_valid())
                return Tensor{};
            Tensor t = copy_tensor(src);
            t.set_name(name);
            return t;
        };

        SplatData copy;
        copy._max_sh_degree = _max_sh_degree;
        copy._active_sh_degree = _active_sh_degree;
        copy._scene_scale = _scene_scale;
        copy._antialiased.store(_antialiased.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
        copy._means = copied(_means, "splat.positions");
        copy._sh0 = copied(_sh0, "splat.sh0");
        copy._shN = copied(_shN, "splat.shN");
        copy._shN_value_bounds = copied(_shN_value_bounds, "splat.shN_value_bounds");
        copy._scaling = copied(_scaling, "splat.scaling");
        copy._rotation = copied(_rotation, "splat.rotation");
        copy._opacity = copied(_opacity, "splat.opacity");
        copy._opacity_linear = copied(_opacity_linear, "splat.opacity_linear");
        copy._densification_info = copied(_densification_info, "splat.densification_info");
        copy._max_screen_share = copied(_max_screen_share, "splat.max_screen_share");
        copy._deleted = copied(_deleted, "splat.deleted_mask");
        copy._frozen_ranges = _frozen_ranges;
        copy._deleted_count.store(_deleted_count.load(std::memory_order_relaxed),
                                  std::memory_order_relaxed);
        // q16 degree validation requires shN row capacity >= its reserved row count.
        if (copy._shN.is_valid() && copy._shN.shape().rank() > 0 &&
            copy._shN.capacity() < copy._shN.shape()[0]) {
            copy._shN.reserve(copy._shN.shape()[0]);
        }
        copy.temporal_rows = temporal_rows;
        copy.playback_timeline = playback_timeline;
        copy.temporal_time_range = temporal_time_range;
        return copy;
    }

    SplatData SplatData::render_pose(Tensor means, Tensor rotations, Tensor logits) const {
        SplatData view;
        view._active_sh_degree = _active_sh_degree;
        view._max_sh_degree = _max_sh_degree;
        view._scene_scale = _scene_scale;
        view._antialiased.store(_antialiased.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
        view._means = std::move(means);
        view._rotation = std::move(rotations);
        const bool same_opacity =
            logits.is_valid() && _opacity.is_valid() &&
            logits.data_ptr() == _opacity.data_ptr() &&
            logits.numel() == _opacity.numel();
        view._opacity = std::move(logits);
        if (same_opacity) {
            view._opacity_linear = _opacity_linear;
        }
        view._scaling = _scaling;
        view._sh0 = _sh0;
        view._shN = _shN;
        view._shN_value_bounds = _shN_value_bounds;
        view._deleted = _deleted;
        view._deleted_count.store(_deleted_count.load(std::memory_order_relaxed), std::memory_order_relaxed);
        view._deleted_mask_version.store(_deleted_mask_version.load(std::memory_order_relaxed), std::memory_order_relaxed);
        return view;
    }

    SplatData SplatData::render_with_deleted_mask(Tensor mask, const std::uint64_t revision) const {
        auto view = render_pose(_means, _rotation, _opacity);
        // A render view uses the mask directly. Edit-time counts belong to the source model.
        view._deleted = std::move(mask);
        view._deleted_mask_version.store(revision, std::memory_order_relaxed);
        return view;
    }

    SplatData SplatData::clone() const {
        return copy_with([](const Tensor& src) { return src.clone(); });
    }

    int SplatData::sh_degree_for_export(const int requested_degree) const {
        return requested_degree < 0 ? get_max_sh_degree()
                                    : std::min({requested_degree, get_active_sh_degree(), get_max_sh_degree()});
    }

    SplatData SplatData::to(const Device device) const {
        return copy_with([device](const Tensor& src) { return src.device() == device ? src.clone() : src.to(device); });
    }

    SplatData SplatData::clone_async(const cudaStream_t stream) const {
        const auto clone_tensor = [stream](const Tensor& source) {
            if (!source.is_valid()) {
                return Tensor{};
            }
            const Tensor contiguous = source.contiguous();
            if (gpu_backend_of(contiguous) != GpuBackend::CUDA || stream == nullptr) {
                return contiguous.clone();
            }
#if LFS_HAS_CUDA
            const GpuBackendScope cuda_scope(GpuBackend::CUDA);
            Tensor result = Tensor::empty(
                contiguous.shape(), Device::GPU, contiguous.dtype());
            contiguous.sync_to_stream(stream);
            result.set_stream(stream);
            if (contiguous.bytes() != 0) {
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    result.data_ptr(), contiguous.data_ptr(),
                    contiguous.bytes(), cudaMemcpyDeviceToDevice, stream));
            }
            result.record_stream(stream);
            return result;
#else
            return contiguous.clone();
#endif
        };

        SplatData copy;
        copy._max_sh_degree = _max_sh_degree;
        copy._active_sh_degree = _active_sh_degree;
        copy._scene_scale = _scene_scale;
        copy._antialiased.store(_antialiased.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
        copy._means = clone_tensor(_means);
        copy._sh0 = clone_tensor(_sh0);
        copy._shN = clone_tensor(_shN);
        copy._shN_value_bounds = clone_tensor(_shN_value_bounds);
        copy._scaling = clone_tensor(_scaling);
        copy._rotation = clone_tensor(_rotation);
        copy._opacity = clone_tensor(_opacity);
        copy._opacity_linear = clone_tensor(_opacity_linear);
        copy._densification_info = clone_tensor(_densification_info);
        copy._max_screen_share = clone_tensor(_max_screen_share);
        copy._deleted = clone_tensor(_deleted);
        copy._deleted_count.store(
            _deleted_count.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
        copy._deleted_mask_version.store(
            _deleted_mask_version.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
        copy._frozen_ranges = _frozen_ranges;
        copy.temporal_rows = temporal_rows;
        copy.playback_timeline = playback_timeline;
        copy.temporal_time_range = temporal_time_range;
        return copy;
    }

    // ========== MOVE SEMANTICS ==========

    SplatData::SplatData(SplatData&& other) noexcept
        : _active_sh_degree(other._active_sh_degree),
          _max_sh_degree(other._max_sh_degree),
          _scene_scale(other._scene_scale),
          _antialiased(other._antialiased.load(std::memory_order_relaxed)),
          _means(std::move(other._means)),
          _sh0(std::move(other._sh0)),
          _shN(std::move(other._shN)),
          _shN_value_bounds(std::move(other._shN_value_bounds)),
          _scaling(std::move(other._scaling)),
          _rotation(std::move(other._rotation)),
          _opacity(std::move(other._opacity)),
          _opacity_linear(std::move(other._opacity_linear)),
          _densification_info(std::move(other._densification_info)),
          _max_screen_share(std::move(other._max_screen_share)),
          _deleted(std::move(other._deleted)),
          _deleted_count(other._deleted_count.load(std::memory_order_relaxed)),
          _deleted_mask_version(other._deleted_mask_version.load(std::memory_order_relaxed)),
          _tensor_allocator(std::move(other._tensor_allocator)),
          _capacity_ensure(std::move(other._capacity_ensure)),
          _param_layout_generation(other._param_layout_generation),
          lod_tree(std::move(other.lod_tree)),
          temporal_rows(std::move(other.temporal_rows)),
          temporal_time_range(std::exchange(other.temporal_time_range, std::nullopt)),
          playback_timeline(std::move(other.playback_timeline)),
          _frozen_ranges(std::move(other._frozen_ranges)) {
        // Reset the moved-from object
        other._active_sh_degree = 0;
        other._max_sh_degree = 0;
        other._scene_scale = 0.0f;
        other._antialiased.store(false, std::memory_order_relaxed);
        other._deleted_count.store(0, std::memory_order_relaxed);
        other._deleted_mask_version.store(0, std::memory_order_relaxed);
        other._param_layout_generation = 0;
        other._frozen_ranges.clear();
    }

    SplatData& SplatData::operator=(SplatData&& other) noexcept {
        if (this != &other) {
            // Move scalar members
            _active_sh_degree = other._active_sh_degree;
            _max_sh_degree = other._max_sh_degree;
            _scene_scale = other._scene_scale;
            _antialiased.store(other._antialiased.load(std::memory_order_relaxed),
                               std::memory_order_relaxed);

            // Move tensors
            _means = std::move(other._means);
            _sh0 = std::move(other._sh0);
            _shN = std::move(other._shN);
            _shN_value_bounds = std::move(other._shN_value_bounds);
            _scaling = std::move(other._scaling);
            _rotation = std::move(other._rotation);
            _opacity = std::move(other._opacity);
            _opacity_linear = std::move(other._opacity_linear);
            _densification_info = std::move(other._densification_info);
            _max_screen_share = std::move(other._max_screen_share);
            _deleted = std::move(other._deleted);

            // Move LOD tree
            lod_tree = std::move(other.lod_tree);
            temporal_rows = std::move(other.temporal_rows);
            playback_timeline = std::move(other.playback_timeline);
            temporal_time_range = std::exchange(other.temporal_time_range, std::nullopt);
            _deleted_count.store(other._deleted_count.load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
            _deleted_mask_version.store(other._deleted_mask_version.load(std::memory_order_relaxed),
                                        std::memory_order_relaxed);
            _tensor_allocator = std::move(other._tensor_allocator);
            _capacity_ensure = std::move(other._capacity_ensure);
            _param_layout_generation = other._param_layout_generation;
            _frozen_ranges = std::move(other._frozen_ranges);
            other._deleted_count.store(0, std::memory_order_relaxed);
            other._deleted_mask_version.store(0, std::memory_order_relaxed);
            other._param_layout_generation = 0;
            other._frozen_ranges.clear();
            other._antialiased.store(false, std::memory_order_relaxed);
        }
        return *this;
    }

    void SplatData::remap_frozen_ranges_after_keep(
        const size_t old_size,
        const std::vector<int>& kept_old_indices) {
        _frozen_ranges = ::remap_frozen_ranges_after_keep(
            _frozen_ranges,
            old_size,
            kept_old_indices);
    }

    void SplatData::remap_frozen_ranges_after_keep(
        const size_t old_size,
        const std::vector<int64_t>& kept_old_indices) {
        _frozen_ranges = ::remap_frozen_ranges_after_keep(
            _frozen_ranges,
            old_size,
            kept_old_indices);
    }

    // ========== COMPUTED GETTERS ==========

    Tensor SplatData::get_means() const {
        return _means;
    }

    Tensor SplatData::get_opacity() const {
        return _opacity.sigmoid().squeeze(-1);
    }

    Tensor SplatData::get_rotation() const {
        // Normalize quaternions along the last dimension
        // _rotation is [N, 4], we want to normalize each quaternion
        // norm = sqrt(sum(x^2)) along dim=1, keepdim=true to get [N, 1]

        auto squared = _rotation.square();
        auto sum_squared = squared.sum({1}, true);    // [N, 1]
        auto norm = sum_squared.sqrt();               // [N, 1]
        return _rotation.div(norm.clamp_min(1e-12f)); // Avoid division by zero
    }

    Tensor SplatData::get_scaling() const {
        return _scaling.exp();
    }

    Tensor SplatData::get_shs() const {
        // _sh0 is [N, 1, 3]; _shN is the swizzled flat buffer. Deswizzle on demand
        // and concatenate to produce [N, K_total, 3].
        const size_t active_rest = active_sh_coeffs_rest();
        if (active_rest == 0) {
            return _sh0;
        }
        auto shN = shN_canonical();
        if (shN.ndim() == 3 && shN.size(1) > active_rest) {
            shN = shN.slice(1, 0, static_cast<int>(active_rest)).contiguous();
        }
        if (shN.device() != _sh0.device()) {
            shN = shN.to(_sh0.device());
        }
        return _sh0.cat(shN, 1);
    }

    void SplatData::detach_from_streams() {
        Tensor* const tensors[] = {
            &_means,
            &_sh0,
            &_shN,
            &_shN_value_bounds,
            &_scaling,
            &_rotation,
            &_opacity,
            &_opacity_linear,
            &_deleted,
            &_densification_info,
            &_max_screen_share,
        };
        for (Tensor* tensor : tensors) {
            if (!tensor->is_valid() || tensor->device() != Device::GPU) {
                continue;
            }
#if LFS_HAS_CUDA
            if (const cudaStream_t stream = tensor->stream()) {
                const cudaError_t sync_status = cudaStreamSynchronize(stream);
                if (sync_status != cudaSuccess) {
                    LOG_WARN("CUDA stream sync in detach_from_streams failed: {}",
                             cudaGetErrorString(sync_status));
                    (void)cudaGetLastError();
                }
            }
#endif
            tensor->set_stream(nullptr);
        }
    }

    Tensor SplatData::shN_canonical() const {
        const GpuBackendScope backend_scope(gpu_backend_of(_shN).value_or(default_gpu_backend()));
        const size_t n = static_cast<size_t>(size());
        const size_t k = max_sh_coeffs_rest();
        // Keep canonical output on the resident buffer's backend.
        const Device dst_device = _shN.is_valid() ? _shN.device() : Device::GPU;
        if (n == 0 || k == 0) {
            return Tensor::zeros({n, k, SH_CHANNELS}, dst_device);
        }
        if (_shN.dtype() == DataType::Float16) {
            Tensor out = Tensor::empty({n, k, SH_CHANNELS}, dst_device);
            sh_codec(_shN, out, {.source_format = sh_storage_format(_shN, _shN_value_bounds), .destination_format = ShFormat::Canonical, .source_rows = n, .destination_rows = n, .count = n, .source_rest = uint32_t(k), .destination_rest = uint32_t(k)},
                     nullptr, shN_value_quantized() ? &_shN_value_bounds : nullptr);
            return out;
        }
        Tensor out = Tensor::empty({n, k, SH_CHANNELS}, dst_device);
        unpack_swizzled_into(_shN, out, n, static_cast<uint32_t>(k));
        return out;
    }

    Tensor SplatData::clone_shN_storage() const {
        if (!_shN.is_valid()) {
            return {};
        }
        Tensor cloned = _shN.clone();
        if (cloned.capacity() < _shN.capacity()) {
            cloned.reserve(_shN.capacity());
        }
        return cloned;
    }

    Tensor SplatData::shN_canonical_cpu() const {
        const size_t n = static_cast<size_t>(size());
        const size_t k = max_sh_coeffs_rest();
        Tensor out = Tensor::empty_pageable_host({n, k, SH_CHANNELS}, DataType::Float32);
        if (n == 0 || k == 0 || !_shN.is_valid() || _shN.numel() == 0) {
            out.zero_();
            return out;
        }
        const Tensor values = _shN.to_pageable_host().contiguous();
        const Tensor bounds = shN_value_quantized() ? _shN_value_bounds.to_pageable_host().contiguous() : Tensor{};
        sh_codec(values, out,
                 {.source_format = sh_storage_format(values, bounds), .destination_format = ShFormat::Canonical, .source_rows = n, .destination_rows = n, .count = n, .source_rest = uint32_t(k), .destination_rest = uint32_t(k)},
                 nullptr, shN_value_quantized() ? &bounds : nullptr);
        return out;
    }

    Tensor SplatData::shN_canonical_cpu_rows(const Tensor& row_indices) const {
        return shN_canonical_cpu_rows(row_indices, get_max_sh_degree());
    }

    Tensor SplatData::shN_canonical_cpu_rows(const Tensor& row_indices, const int degree) const {
        if (!row_indices.is_valid() || row_indices.device() != Device::CPU || row_indices.ndim() != 1 ||
            (row_indices.dtype() != DataType::Int32 && row_indices.dtype() != DataType::Int64)) {
            throw std::invalid_argument("SH rows must be a rank-1 CPU integer tensor");
        }
        if (degree < 0 || degree > get_max_sh_degree() || degree > MAX_SUPPORTED_SH_DEGREE) {
            throw std::invalid_argument("SH degree is outside the model's supported range");
        }
        // Own the indices before validation and asynchronous device transfer.
        const auto indices = row_indices.to(DataType::Int64).contiguous().clone();
        const auto* rows = indices.ptr<int64_t>();
        const size_t selected = indices.numel();
        const size_t n = size();
        for (size_t i = 0; i < selected; ++i) {
            if (rows[i] < 0 || static_cast<uint64_t>(rows[i]) >= n)
                throw std::out_of_range("SH row index is outside the model");
        }
        const auto k = sh_rest_coefficients_for_degree(degree);
        if (selected == 0 || k == 0)
            return Tensor::empty_pageable_host({selected, k, SH_CHANNELS}, DataType::Float32);

        const auto layout = static_cast<uint32_t>(max_sh_coeffs_rest());
        const bool quantized = shN_value_quantized();
        if (!_shN.is_valid() || _shN.numel() == 0 ||
            (_shN.dtype() != DataType::Float32 && _shN.dtype() != DataType::Float16) ||
            (quantized && (!_shN_value_bounds.is_valid() || _shN_value_bounds.dtype() != DataType::Float32 ||
                           _shN_value_bounds.device() != _shN.device() ||
                           _shN_value_bounds.numel() < ((n + 255u) / 256u) * 2u))) {
            throw std::invalid_argument("SH rows require complete resident storage");
        }
        // Gather-decode only the selected rows where the SH lives, then copy
        // just those rows to the host.
        const Tensor device_rows = indices.to(_shN.device());
        Tensor out = Tensor::empty({selected, k, SH_CHANNELS}, _shN.device(), DataType::Float32);
        sh_codec(_shN, out,
                 {.source_format = sh_storage_format(_shN, _shN_value_bounds),
                  .destination_format = ShFormat::Canonical,
                  .source_rows = n,
                  .destination_rows = selected,
                  .count = selected,
                  .source_rest = layout,
                  .destination_rest = static_cast<uint32_t>(k),
                  .match_cpu_rounding = true},
                 &device_rows, quantized ? &_shN_value_bounds : nullptr);
        return out.device() == Device::CPU ? out : out.to_pageable_host();
    }

    Tensor SplatData::shN_ply_rest_cpu() const {
        const size_t n = static_cast<size_t>(size());
        const size_t k = max_sh_coeffs_rest();
        if (n == 0 || k == 0 || !_shN.is_valid() || _shN.numel() == 0)
            return Tensor::zeros({n, k * SH_CHANNELS}, Device::CPU);
        if (_shN.device() == Device::CPU)
            return shN_canonical_cpu().permute({0, 2, 1}).contiguous().reshape({static_cast<int>(n), static_cast<int>(k * SH_CHANNELS)});
        // f_rest is channel-major. Decode on the resident device in bounded row chunks so the
        // transient device buffers stay small, and download each chunk in that layout.
        const GpuBackendScope backend_scope(gpu_backend_of(_shN).value_or(default_gpu_backend()));
        constexpr size_t kChunkRows = size_t{1} << 18; // multiple of the q16 bounds block and the swizzle tile
        const bool half = _shN.dtype() == DataType::Float16;
        const ShFormat format = half ? sh_storage_format(_shN, _shN_value_bounds) : ShFormat::Float32;
        const Tensor* bounds = half && shN_value_quantized() ? &_shN_value_bounds : nullptr;
        Tensor ply = Tensor::empty_pageable_host({n, k * SH_CHANNELS}, DataType::Float32);
        Tensor chunk = Tensor::empty({std::min(n, kChunkRows), k, SH_CHANNELS}, Device::GPU);
        for (size_t row = 0; row < n; row += kChunkRows) {
            const size_t rows = std::min(kChunkRows, n - row);
            Tensor decoded = chunk.slice(0, 0, rows);
            sh_codec(_shN, decoded,
                     {.source_format = format, .destination_format = ShFormat::Canonical, .source_rows = n, .destination_rows = rows, .count = rows, .source_rest = uint32_t(k), .destination_rest = uint32_t(k), .source_offset = row},
                     nullptr, bounds);
            ply.slice(0, row, row + rows)
                .copy_from(decoded.permute({0, 2, 1}).contiguous().reshape({static_cast<int>(rows), static_cast<int>(k * SH_CHANNELS)}));
        }
        return ply;
    }

    void SplatData::shN_set_from_canonical(const Tensor& canonical, size_t capacity) {
        const GpuBackendScope backend_scope(
            gpu_backend_of(_shN).value_or(gpu_backend_of(_means).value_or(default_gpu_backend())));
        const size_t n = static_cast<size_t>(size());
        const size_t cap = std::max<size_t>(capacity, n);
        const uint32_t layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
        const size_t needed_floats = sh_swizzled_float_count(n, layout_rest);
        const size_t needed_capacity = sh_swizzled_float_count(cap, layout_rest);

        // SH degree 2: q16 cell count (rest*3=24/prim) equals ieee-f16 float4-swizzle
        // count (slots*4=24/prim). Size/capacity reuse cannot distinguish the two,
        // so a declared q16 pair must be dropped before any numel check — otherwise
        // IEEE halfs land in the codes buffer while bounds stay attached.
        const auto replace_shN_fp32 = [&]() {
            const bool drop_bounds = _shN.is_valid() && _shN.dtype() == DataType::Float16;
            _shN = allocate_swizzled_shN(n, cap, layout_rest);
            if (drop_bounds) {
                _shN_value_bounds = Tensor{};
            }
        };
        if (shN_value_quantized()) {
            replace_shN_fp32();
        }

        // Adjust _shN's logical size to match the new N without losing reserved capacity
        // when possible. Reallocating drops the pre-alloc buffer and can break async
        // pointer aliasing for downstream kernels; we only do it when capacity is short.
        if (_shN.is_valid() && _shN.capacity() >= needed_capacity) {
            if (_shN.numel() < needed_floats) {
                _shN.append_zeros(needed_floats - _shN.numel());
            } else if (_shN.numel() > needed_floats) {
                // N shrank (e.g. random_choose, crop, prune-then-compact). The Tensor lib
                // doesn't have a "shrink logical size" op other than reassigning shape.
                // Allocate a smaller buffer in this case — it's a one-shot edit operation.
                replace_shN_fp32();
            }
            // else: numel() == needed_floats, nothing to do.
        } else {
            replace_shN_fp32();
        }

        const auto src_rest = std::min(canonical_rest_coefficients(canonical), layout_rest);
        if (n > 0 && layout_rest > 0 && src_rest == 0 && _shN.is_valid() && _shN.numel() > 0) {
            _shN.zero_();
        }
        if (canonical.is_valid() && canonical.numel() > 0 && n > 0 && src_rest > 0 && layout_rest > 0) {
            reorder_canonical_into_swizzled(canonical, _shN, n, src_rest, layout_rest);
        }
    }

    size_t SplatData::active_sh_coeffs_rest() const {
        return sh_rest_coefficients_for_degree(_active_sh_degree);
    }

    size_t SplatData::max_sh_coeffs_rest() const {
        return sh_rest_coefficients_for_degree(_max_sh_degree);
    }

    // ========== UTILITY METHODS ==========

    void SplatData::increment_sh_degree() {
        if (_active_sh_degree < _max_sh_degree) {
            set_active_sh_degree(_active_sh_degree + 1);
        }
    }

    void SplatData::set_active_sh_degree(int sh_degree) {
        const int target_degree = std::clamp(sh_degree, 0, _max_sh_degree);
        const size_t n = static_cast<size_t>(size());
        const size_t cap = _means.is_valid() ? std::max<size_t>(_means.capacity(), n) : n;
        const auto layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());

        // The swizzled layout is pinned to the MAX degree; the active degree is a
        // flag and never a storage mutation. Collision-safe by construction: a
        // degree-up landing on the same iteration as densify/grow touches no bytes.
        if (shN_value_quantized()) {
            if (!swizzled_storage_matches(_shN, ShNRepr::Q16PadDropped, _shN_value_bounds,
                                          n, cap, layout_rest)) {
                LOG_ERROR("set_active_sh_degree: q16 shN/bounds inconsistent with N={} cap={} "
                          "(codes numel={} bounds numel={}) — refusing silent repair",
                          n, cap,
                          _shN.is_valid() ? _shN.numel() : 0,
                          _shN_value_bounds.is_valid() ? _shN_value_bounds.numel() : 0);
                throw std::runtime_error(
                    "set_active_sh_degree: q16 shN storage inconsistent — codec owns q16 sizing");
            }
            _active_sh_degree = target_degree;
            return;
        }

        verify_or_resize_non_q16_shN(n, cap, layout_rest);
        _active_sh_degree = target_degree;
    }

    void SplatData::set_active_sh_degree(int sh_degree, Tensor shN_value_bounds) {
        if (shN_value_bounds.is_valid() && shN_value_bounds.numel() > 0) {
            _shN_value_bounds = std::move(shN_value_bounds);
            if (_shN.is_valid() && _shN.shape().rank() > 0 &&
                _shN.capacity() < _shN.shape()[0]) {
                _shN.reserve(_shN.shape()[0]);
            }
        }
        set_active_sh_degree(sh_degree);
    }

    // Non-quantized shN maintenance shared by the degree setters. IEEE f16 is only
    // accepted when the sizing matches its declared topology; a Float16 buffer that
    // matches neither ieee-f16 nor a legal grow target is q16 codes whose bounds were
    // lost — corrupted state, so fail loudly instead of silently reshaping.
    void SplatData::verify_or_resize_non_q16_shN(size_t n, size_t cap, uint32_t layout_rest) {
        if (_shN.is_valid() && _shN.dtype() == DataType::Float16) {
            if (swizzled_storage_matches(_shN, ShNRepr::IeeeF16, _shN_value_bounds,
                                         n, cap, layout_rest)) {
                return;
            }
            const size_t q16_need = sh_value_quant::sh_value_u16_count(n, layout_rest);
            if (q16_need > 0 && static_cast<size_t>(_shN.numel()) == q16_need) {
                LOG_ERROR("shN looks like q16 codes (numel={}) but bounds are missing — "
                          "refusing to reinterpret as IEEE f16",
                          _shN.numel());
                throw std::runtime_error(
                    "shN storage: q16 codes without bounds — corrupted state");
            }
            resize_swizzled_storage_preserving(_shN, ShNRepr::IeeeF16, n, cap, layout_rest);
            return;
        }
        if (!swizzled_storage_matches(_shN, ShNRepr::F32Swizzle, _shN_value_bounds,
                                      n, cap, layout_rest)) {
            resize_swizzled_storage_preserving(_shN, ShNRepr::F32Swizzle, n, cap, layout_rest);
        }
    }

    Tensor SplatData::allocate_named_param(
        const TensorShape& shape,
        std::size_t capacity,
        DataType dtype,
        std::string_view name) {
        return allocate_param_tensor(shape, capacity, _tensor_allocator, name, dtype);
    }

    void SplatData::set_max_sh_degree(int sh_degree) {
        const int target_degree = std::clamp(sh_degree, 0, MAX_SUPPORTED_SH_DEGREE);
        if (_max_sh_degree == target_degree) {
            if (_active_sh_degree > _max_sh_degree) {
                _active_sh_degree = _max_sh_degree;
            }
            const size_t n = static_cast<size_t>(size());
            const size_t cap = _means.is_valid() ? std::max<size_t>(_means.capacity(), n) : n;
            const auto layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
            if (shN_value_quantized()) {
                if (!swizzled_storage_matches(_shN, ShNRepr::Q16PadDropped, _shN_value_bounds,
                                              n, cap, layout_rest)) {
                    throw std::runtime_error(
                        "set_max_sh_degree: q16 shN storage inconsistent — codec owns q16 sizing");
                }
                return;
            }
            verify_or_resize_non_q16_shN(n, cap, layout_rest);
            return;
        }

        // Changing the maximum degree changes the swizzled topology. Compact
        // residents must be decoded before relayout; quantization resumes at
        // the next quantization entry point.
        if (shN_value_quantized() || shN_ieee_f16()) {
            const size_t n_now = static_cast<size_t>(size());
            Tensor canonical = shN_canonical();
            _shN = Tensor{};
            _shN_value_bounds = Tensor{};
            _max_sh_degree = target_degree;
            if (_active_sh_degree > _max_sh_degree) {
                _active_sh_degree = _max_sh_degree;
            }
            const size_t cap_now = _means.is_valid() ? std::max<size_t>(_means.capacity(), n_now)
                                                     : n_now;
            const auto new_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
            _shN = allocate_swizzled_shN(n_now, cap_now, new_rest);
            if (canonical.is_valid() && canonical.numel() > 0 && n_now > 0 && new_rest > 0) {
                if (canonical.device() != Device::GPU) {
                    canonical = canonical.gpu();
                }
                const auto src_rest = static_cast<uint32_t>(canonical.size(1));
                const auto copy_rest = std::min(src_rest, new_rest);
                if (copy_rest > 0) {
                    reorder_canonical_into_swizzled(canonical, _shN, n_now, copy_rest, new_rest);
                }
            }
            LOG_DEBUG("set_max_sh_degree: relayouted compact shN via canonical to degree {}; "
                      "model left fp32 for codec requantization",
                      target_degree);
            return;
        }

        const auto old_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
        _max_sh_degree = target_degree;
        if (_active_sh_degree > _max_sh_degree) {
            _active_sh_degree = _max_sh_degree;
        }

        const size_t n = static_cast<size_t>(size());
        const size_t cap = _means.is_valid() ? std::max<size_t>(_means.capacity(), n) : n;
        resize_swizzled_storage_preserving(_shN,
                                           ShNRepr::F32Swizzle,
                                           n,
                                           cap,
                                           static_cast<uint32_t>(max_sh_coeffs_rest()),
                                           /*src_rest_hint=*/old_rest);
    }

    bool SplatData::set_sh_degree(const int sh_degree) {
        assert(_means.is_valid());

        const int target_degree = std::clamp(sh_degree, 0, MAX_SUPPORTED_SH_DEGREE);
        bool changed = _max_sh_degree != target_degree || _active_sh_degree != target_degree;

        set_max_sh_degree(target_degree);
        _active_sh_degree = target_degree;
        return changed;
    }

    void SplatData::reserve_capacity(const size_t capacity) {
        // zeros_direct / cuda.direct tensors reject Tensor::reserve when growth would
        // reallocate — rebuild with zeros_direct + D2D copy instead (checkpoint resume
        const auto grow_direct = [](Tensor& t, const size_t cap_rows) {
            if (!t.is_valid() || cap_rows == 0)
                return;
            if (t.capacity() >= cap_rows)
                return;
            if (t.external_storage_kind().empty()) {
                t.reserve(cap_rows);
                return;
            }
            // Renderer-backed tensors grow with live N via capacity_ensure / migrate.
            // Rebuilding them onto private zeros_direct detaches the zero-copy block.
            // cuda.direct still rebuilds here (checkpoint resume).
            const auto kind = t.external_storage_kind();
            if (kind == "vulkan_external_buffer" || kind == "splat.exportable") {
                LOG_DEBUG("reserve_capacity: skip grow of renderer-backed storage "
                          "(kind={}); growth is owned by capacity_ensure/migrate",
                          kind);
                return;
            }
            const GpuBackendScope scope(gpu_backend_of(t).value_or(default_gpu_backend()));
            auto grown = Tensor::zeros_direct(t.shape(), cap_rows, t.device(), t.dtype());
            if (t.numel() > 0 && t.data_ptr() && grown.data_ptr()) {
                const size_t elem_bytes = dtype_size(t.dtype());
                if (elem_bytes > 0) {
                    grown.copy_from(t);
                }
            }
            if (!t.name().empty())
                grown.set_name(t.name());
            t = std::move(grown);
        };

        if (_means.is_valid())
            grow_direct(_means, capacity);
        if (_sh0.is_valid())
            grow_direct(_sh0, capacity);
        if (_shN.is_valid()) {
            const auto layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
            // q16: capacity is pad-dropped uint16 cells.
            // fp32 and ieee-f16: capacity is float4-swizzled element count.
            if (shN_value_quantized()) {
                const size_t need = sh_value_quant::sh_value_u16_count(capacity, layout_rest);
                if (need > 0)
                    grow_direct(_shN, need);
                if (_shN_value_bounds.is_valid()) {
                    const size_t nb = sh_value_quant::n_bounds_for_prims(capacity) * 2;
                    if (nb > 0)
                        grow_direct(_shN_value_bounds, nb);
                }
            } else {
                grow_direct(_shN, sh_swizzled_float_count(capacity, layout_rest));
            }
        }
        if (_scaling.is_valid())
            grow_direct(_scaling, capacity);
        if (_rotation.is_valid())
            grow_direct(_rotation, capacity);
        if (_opacity.is_valid())
            grow_direct(_opacity, capacity);
    }

    // ========== SOFT DELETION ==========

    unsigned long SplatData::visible_count() const {
        if (!_deleted.is_valid()) {
            return size();
        }
        // An exact count: a float sum is exact only to 2^24.
        const size_t deleted_n = _deleted.count_nonzero();
        const size_t total = static_cast<size_t>(size());
        return static_cast<unsigned long>(deleted_n < total ? total - deleted_n : 0);
    }

    void SplatData::refresh_deleted_count() {
        // count_nonzero() reduces + syncs, so this must run on the thread that owns the
        // mask (the trainer), never the render thread. Re-deriving from the live mask
        // each call keeps the cache correct regardless of which path mutated _deleted.
        _deleted_count.store(_deleted.is_valid() ? _deleted.count_nonzero() : 0, std::memory_order_relaxed);
    }

    Tensor SplatData::soft_delete(const Tensor& mask) {
        if (!_means.is_valid() || _means.size(0) == 0) {
            LOG_WARN("soft_delete: invalid or empty SplatData");
            return Tensor();
        }

        const size_t n = size();
        if (mask.size(0) != n) {
            LOG_ERROR("soft_delete: mask size {} != SplatData size {}", mask.size(0), n);
            return Tensor();
        }

        if (!_deleted.is_valid()) {
            _deleted = Tensor::zeros({n}, _means.device(), DataType::Bool);
            _deleted.set_name("splat.deleted_mask");
        }

        const Tensor newly_deleted = mask && _deleted.logical_not();
        const Tensor updated = _deleted || mask;
        _deleted.copy_from(updated);
        refresh_deleted_count();
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
        return newly_deleted;
    }

    void SplatData::undelete(const Tensor& mask) {
        if (!_deleted.is_valid()) {
            return;
        }

        const size_t n = size();
        if (mask.size(0) != n) {
            LOG_ERROR("undelete: mask size {} != SplatData size {}", mask.size(0), n);
            return;
        }

        const Tensor updated = _deleted && mask.logical_not();
        _deleted.copy_from(updated);
        refresh_deleted_count();
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
    }

    void SplatData::clear_deleted() {
        const bool had_deleted = _deleted.is_valid();
        if (_deleted.is_valid()) {
            _deleted = Tensor();
        }
        _deleted_count.store(0, std::memory_order_relaxed);
        if (had_deleted) {
            _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
        }
    }

    bool SplatData::deleted_mask_matches_size() const {
        if (!_deleted.is_valid()) {
            return false;
        }
        const size_t n = size();
        return _deleted.dtype() == DataType::Bool &&
               _deleted.device() == Device::GPU &&
               _deleted.is_contiguous() &&
               _deleted.ndim() == 1 &&
               static_cast<size_t>(_deleted.numel()) == n;
    }

    void SplatData::notify_deleted_mask_changed() {
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
    }

    void SplatData::reconcile_deleted_mask() {
        if (!_deleted.is_valid()) {
            _deleted_count.store(0, std::memory_order_relaxed);
            return;
        }
        if (deleted_mask_matches_size()) {
            return;
        }

        const size_t n = size();
        if (n == 0 || !_means.is_valid()) {
            clear_deleted();
            return;
        }

        // Rebuild to the live N. Preserve a prefix of previous truth values when
        // re-sync on the next densify step if needed. has_deleted_mask()=false
        // is also legal, but preserving prefix avoids a one-frame flash of
        Tensor fresh = Tensor::zeros({n}, _means.device(), DataType::Bool);
        fresh.set_name("splat.deleted_mask");
        const size_t old_n = static_cast<size_t>(_deleted.numel());
        if (old_n > 0 && _deleted.device() == Device::GPU) {
            Tensor src = _deleted;
            if (src.dtype() != DataType::Bool) {
                src = src.to(DataType::Bool);
            }
            if (!src.is_contiguous()) {
                src = src.contiguous();
            }
            const size_t copy_n = std::min(old_n, n);
            if (copy_n > 0 && src.device() == Device::GPU) {
                auto src_prefix = src.ndim() == 1 ? src.slice(0, 0, copy_n) : src;
                auto dst_prefix = fresh.slice(0, 0, copy_n);
                dst_prefix.copy_from(src_prefix.contiguous());
            }
        }
        _deleted = std::move(fresh);
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
        // Count is trainer-owned; best-effort refresh when called from the
        // writer thread. Render-thread callers only need the size contract.
        refresh_deleted_count();
    }

    void SplatData::copy_temporal_rows_from(const SplatData& source, const std::span<const int> indices) {
        const auto gather = [&](const auto& rows) {
            using Rows = std::remove_const_t<typename std::decay_t<decltype(rows)>::element_type>;
            if (!rows)
                return std::shared_ptr<Rows>{};
            auto kept = std::make_shared<Rows>();
            kept->reserve(indices.size());
            for (const int index : indices)
                kept->push_back(rows->at(static_cast<size_t>(index)));
            return kept;
        };
        auto gathered = gather(source.temporal_rows);
        if (source.playback_timeline) {
            auto kept = std::make_shared<TemporalPlaybackTimeline>(*source.playback_timeline);
            kept->groups.clear();
            std::vector<size_t> ends;
            size_t end = 0;
            for (const auto& group : source.playback_timeline->groups) {
                end += group.rows;
                ends.push_back(end);
            }
            for (const int index : indices) {
                const auto group = std::upper_bound(ends.begin(), ends.end(), size_t(index)) - ends.begin();
                const int clip = source.playback_timeline->groups.at(group).clip;
                if (kept->groups.empty() || kept->groups.back().clip != clip)
                    kept->groups.push_back({0, clip});
                ++kept->groups.back().rows;
            }
            playback_timeline = std::move(kept);
        }
        temporal_time_range = source.temporal_time_range;
        temporal_rows = std::move(gathered);
    }

    size_t SplatData::apply_deleted() {
        if (!_deleted.is_valid() || !_means.is_valid()) {
            return 0;
        }

        const size_t old_size = size();

        // Validate mask dimensions match data
        if (_deleted.size(0) != old_size) {
            LOG_ERROR("apply_deleted: mask size {} != data size {}, aborting",
                      _deleted.size(0), old_size);
            clear_deleted();
            return 0;
        }

        // Validate mask is boolean type
        if (_deleted.dtype() != DataType::Bool) {
            LOG_ERROR("apply_deleted: mask is not Bool type, aborting");
            clear_deleted();
            return 0;
        }

        // Validate all required tensors have matching sizes
        if (_sh0.size(0) != old_size || _scaling.size(0) != old_size ||
            _rotation.size(0) != old_size || _opacity.size(0) != old_size) {
            LOG_ERROR("apply_deleted: tensor size mismatch, aborting");
            clear_deleted();
            return 0;
        }

        const auto keep_mask = _deleted.logical_not();
        const size_t new_size = keep_mask.count_nonzero();

        // Nothing to delete
        if (new_size == old_size) {
            clear_deleted();
            return 0;
        }

        // Would delete everything
        if (new_size == 0) {
            LOG_WARN("apply_deleted: would remove all gaussians, aborting");
            return 0;
        }

        LOG_DEBUG("apply_deleted: filtering {} -> {} gaussians", old_size, new_size);

        // Int32 indices of kept primitives, computed once and reused for the param
        // gathers and the shN block-aware gather. nonzero() returns [num_kept, 1].
        Tensor kept_indices = keep_mask.nonzero();
        const auto kept_numel = static_cast<int>(kept_indices.numel());
        if (kept_indices.ndim() > 1)
            kept_indices = kept_indices.reshape({kept_numel});
        kept_indices = kept_indices.to(DataType::Int32);
        const auto kept_indices_host = _frozen_ranges.empty() && !has_temporal_motion()
                                           ? std::vector<int>{}
                                           : kept_indices.to_vector_int();

        Tensor saved_means = _means;
        Tensor saved_sh0 = _sh0;
        Tensor saved_scaling = _scaling;
        Tensor saved_rotation = _rotation;
        Tensor saved_opacity = _opacity;
        Tensor saved_opacity_linear = _opacity_linear;
        Tensor saved_shN = _shN;
        Tensor saved_bounds = _shN_value_bounds;
        Tensor saved_deleted = _deleted;
        Tensor saved_densify = _densification_info;
        Tensor saved_max_share = _max_screen_share;
        auto saved_frozen = _frozen_ranges;

        auto restore = [&]() {
            _means = saved_means;
            _sh0 = saved_sh0;
            _scaling = saved_scaling;
            _rotation = saved_rotation;
            _opacity = saved_opacity;
            _opacity_linear = saved_opacity_linear;
            _shN = saved_shN;
            _shN_value_bounds = saved_bounds;
            _deleted = saved_deleted;
            _densification_info = saved_densify;
            _max_screen_share = saved_max_share;
            _frozen_ranges = saved_frozen;
        };

        try {
            SplatData kept_motion;
            if (has_temporal_motion())
                kept_motion.copy_temporal_rows_from(*this, kept_indices_host);
            // Gather params and shN into pooled tensors first. Homing is the first
            // overwrite of exportable regions; a throw during gather restores by
            // handles alone.
            const auto gather_rows = [&](const Tensor& src) {
                return src.index_select(0, kept_indices).contiguous();
            };
            Tensor gathered_means = gather_rows(_means);
            Tensor gathered_sh0 = gather_rows(_sh0);
            Tensor gathered_scaling = gather_rows(_scaling);
            Tensor gathered_rotation = gather_rows(_rotation);
            Tensor gathered_opacity = gather_rows(_opacity);
            Tensor gathered_opacity_linear;
            if (has_linear_opacity()) {
                Tensor linear_src = _opacity_linear.device() == kept_indices.device()
                                        ? _opacity_linear
                                        : _opacity_linear.to(kept_indices.device());
                gathered_opacity_linear = gather_rows(linear_src);
            }

            if (gathered_means.size(0) != new_size || gathered_sh0.size(0) != new_size ||
                gathered_scaling.size(0) != new_size || gathered_rotation.size(0) != new_size ||
                gathered_opacity.size(0) != new_size) {
                LOG_ERROR("apply_deleted: post-filter size mismatch - means:{} sh0:{} scaling:{} rotation:{} opacity:{} expected:{}",
                          gathered_means.size(0), gathered_sh0.size(0), gathered_scaling.size(0),
                          gathered_rotation.size(0), gathered_opacity.size(0), new_size);
                return 0;
            }

            Tensor gathered_shN;
            const auto layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
            if (_shN.is_valid() && _shN.numel() > 0 && layout_rest > 0) {
                // SH coefficients can live on the GPU while the other rows stay on the host.
                const Tensor shN_indices = kept_indices.to(_shN.device());
                gathered_shN = _shN.device() == Device::GPU
                                   ? allocate_swizzled_shN(new_size, new_size, layout_rest)
                                   : Tensor::zeros({sh_swizzled_float_count(new_size, layout_rest)}, _shN.device());
                sh_codec(_shN, gathered_shN,
                         {.source_format = sh_storage_format(_shN, _shN_value_bounds),
                          .source_rows = old_size,
                          .destination_rows = new_size,
                          .count = new_size,
                          .source_rest = layout_rest,
                          .destination_rest = layout_rest},
                         &shN_indices, shN_value_quantized() ? &_shN_value_bounds : nullptr);
            }

            Tensor new_means = home_param_tensor(gathered_means, _means, _tensor_allocator,
                                                 "SplatData.means");
            Tensor new_sh0 = home_param_tensor(gathered_sh0, _sh0, _tensor_allocator,
                                               "SplatData.sh0");
            Tensor new_scaling = home_param_tensor(gathered_scaling, _scaling, _tensor_allocator,
                                                   "SplatData.scaling");
            Tensor new_rotation = home_param_tensor(gathered_rotation, _rotation, _tensor_allocator,
                                                    "SplatData.rotation");
            Tensor new_opacity = home_param_tensor(gathered_opacity, _opacity, _tensor_allocator,
                                                   "SplatData.opacity");
            if (gathered_shN.is_valid() && !sh_value_quant::enabled() && _tensor_allocator) {
                gathered_shN = home_swizzled_shN(gathered_shN, new_size,
                                                 _means.is_valid() ? _means.capacity() : new_size,
                                                 layout_rest, _tensor_allocator, "SplatData.shN");
            }

            _means = std::move(new_means);
            _sh0 = std::move(new_sh0);
            _scaling = std::move(new_scaling);
            _rotation = std::move(new_rotation);
            _opacity = std::move(new_opacity);
            _opacity_linear = std::move(gathered_opacity_linear);

            if (gathered_shN.is_valid()) {
                _shN_value_bounds = Tensor{};
                _shN = std::move(gathered_shN);
                if (sh_value_quant::enabled()) {
                    (void)apply_shN_value_quant();
                }
            }

            _densification_info = Tensor();
            _max_screen_share = Tensor();
            if (!_frozen_ranges.empty()) {
                remap_frozen_ranges_after_keep(old_size, kept_indices_host);
            }
            clear_deleted();
            temporal_rows = std::move(kept_motion.temporal_rows);
            playback_timeline = std::move(kept_motion.playback_timeline);

            const size_t removed = old_size - new_size;
            LOG_INFO("apply_deleted: removed {} gaussians ({} -> {})", removed, old_size, new_size);
            return removed;
        } catch (const std::exception& e) {
            restore();
            LOG_ERROR("apply_deleted: aborted ({}); model restored", e.what());
            return 0;
        }
    }

    // ========== SERIALIZATION ==========

    namespace {
        constexpr uint32_t SPLAT_DATA_MAGIC = 0x4C465350; // "LFSP"
        constexpr uint32_t SPLAT_DATA_VERSION = 4;
        constexpr uint32_t SPLAT_DATA_MIN_VERSION_FROZEN_RANGES = 4;

        void validate_frozen_ranges(
            const std::vector<SplatData::FrozenRange>& ranges,
            const size_t gaussian_count) {
            for (size_t i = 0; i < ranges.size(); ++i) {
                const auto& range = ranges[i];
                if (range.count == 0 || range.start >= gaussian_count ||
                    range.count > gaussian_count - range.start) {
                    throw std::runtime_error("Invalid SplatData: frozen range exceeds Gaussian count");
                }
                const size_t range_end = range.start + range.count;
                for (size_t j = 0; j < i; ++j) {
                    const auto& previous = ranges[j];
                    const size_t previous_end = previous.start + previous.count;
                    if (range.start < previous_end && previous.start < range_end) {
                        throw std::runtime_error("Invalid SplatData: frozen ranges overlap");
                    }
                }
            }
        }
    } // namespace

    void SplatData::serialize(std::ostream& os) const {
        validate_frozen_ranges(_frozen_ranges, size());
        os.write(reinterpret_cast<const char*>(&SPLAT_DATA_MAGIC), sizeof(SPLAT_DATA_MAGIC));
        os.write(reinterpret_cast<const char*>(&SPLAT_DATA_VERSION), sizeof(SPLAT_DATA_VERSION));
        os.write(reinterpret_cast<const char*>(&_active_sh_degree), sizeof(_active_sh_degree));
        os.write(reinterpret_cast<const char*>(&_max_sh_degree), sizeof(_max_sh_degree));
        os.write(reinterpret_cast<const char*>(&_scene_scale), sizeof(_scene_scale));

        os << _means << _sh0 << _scaling << _rotation << _opacity;

        if (_max_sh_degree > 0) {
            if (!_shN.is_valid()) {
                throw std::runtime_error("shN tensor must be valid when max_sh_degree > 0");
            }
            // On-disk format is canonical [N, K, 3]; deswizzle before writing for
            // forward compatibility and to keep the format identical to pre-swizzle builds.
            if (current_tensor_serialization_sink()) {
                const auto primitives =
                    static_cast<std::size_t>(size());
                const auto coefficients =
                    static_cast<std::uint32_t>(
                        max_sh_coeffs_rest());
                const auto quantized =
                    shN_value_quantized();
                serialize_tensor_with_descriptor(
                    os, _shN,
                    TensorSerializationDescriptor{
                        .serialized_shape =
                            TensorShape{
                                primitives,
                                coefficients,
                                SH_CHANNELS,
                            },
                        .dtype = DataType::Float32,
                        // Serialized SH tensors declare CPU placement.
                        .serialized_device = Device::CPU,
                        .encoding =
                            quantized
                                ? TensorPayloadEncoding::
                                      QuantizedShToCanonical
                                : TensorPayloadEncoding::
                                      SwizzledShToCanonical,
                        .sh_primitives = primitives,
                        .sh_coefficients_rest = coefficients,
                        .sh_layout_coefficients_rest =
                            coefficients,
                    },
                    quantized ? &_shN_value_bounds
                              : nullptr);
            } else {
                Tensor shN_canon = shN_canonical_cpu();
                os << shN_canon;
            }
        }

        const uint8_t has_deleted = _deleted.is_valid() ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&has_deleted), sizeof(has_deleted));
        if (has_deleted)
            os << _deleted;

        const uint8_t has_densification = _densification_info.is_valid() ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&has_densification), sizeof(has_densification));
        if (has_densification)
            os << _densification_info;

        const uint8_t has_frozen_ranges = _frozen_ranges.empty() ? 0 : 1;
        os.write(reinterpret_cast<const char*>(&has_frozen_ranges), sizeof(has_frozen_ranges));
        if (has_frozen_ranges) {
            const uint64_t range_count = _frozen_ranges.size();
            os.write(reinterpret_cast<const char*>(&range_count), sizeof(range_count));
            for (const auto& range : _frozen_ranges) {
                const uint64_t start = range.start;
                const uint64_t count = range.count;
                os.write(reinterpret_cast<const char*>(&start), sizeof(start));
                os.write(reinterpret_cast<const char*>(&count), sizeof(count));
            }
        }

        LOG_DEBUG("Serialized SplatData: {} Gaussians, SH {}/{}", size(), _active_sh_degree, _max_sh_degree);
    }

    void SplatData::deserialize(std::istream& is, SplatTensorAllocator tensor_allocator) {
        TensorArchiveReader archive(is);
        const auto deserialize_started =
            std::chrono::steady_clock::now();
        uint32_t magic = 0, version = 0;
        archive.read_exact(&magic, sizeof(magic), "SplatData magic");
        archive.read_exact(&version, sizeof(version), "SplatData version");

        if (magic != SPLAT_DATA_MAGIC) {
            throw std::runtime_error("Invalid SplatData: wrong magic");
        }
        if (version != 3 && version != SPLAT_DATA_VERSION) {
            throw std::runtime_error("Unsupported SplatData version: " + std::to_string(version));
        }

        int32_t active_sh = 0, max_sh = 0;
        float scene_scale = 0.0f;
        archive.read_exact(&active_sh, sizeof(active_sh), "SplatData active SH degree");
        archive.read_exact(&max_sh, sizeof(max_sh), "SplatData maximum SH degree");
        archive.read_exact(&scene_scale, sizeof(scene_scale), "SplatData scene scale");

        if (max_sh < 0 || max_sh > MAX_SUPPORTED_SH_DEGREE || active_sh < 0 || active_sh > max_sh) {
            throw std::runtime_error("Invalid SplatData: unsupported SH degree range");
        }
        if (!std::isfinite(scene_scale) || scene_scale <= 0.0f) {
            throw std::runtime_error("Invalid SplatData: scene scale must be finite and positive");
        }

        const auto header_finished = std::chrono::steady_clock::now();
#if LFS_HAS_CUDA
        const cudaStream_t upload_stream = getCurrentCUDAStream();
#else
        constexpr cudaStream_t upload_stream = nullptr;
#endif

        Tensor means, sh0, scaling, rotation, opacity;
        Tensor shN_canon;
        const auto load_device = [&](Tensor& tensor) {
            archive.read_tensor(tensor);
        };
        load_device(means);
        load_device(sh0);
        load_device(scaling);
        load_device(rotation);
        load_device(opacity);
        if (max_sh > 0) {
            load_device(shN_canon);
        }

        const auto flags_started = std::chrono::steady_clock::now();
        uint8_t has_deleted = 0;
        archive.read_exact(&has_deleted, sizeof(has_deleted), "SplatData deleted flag");
        if (has_deleted > 1)
            throw std::runtime_error("Invalid SplatData: deleted flag must be boolean");
        Tensor deleted;
        if (has_deleted)
            is >> deleted;

        uint8_t has_densification = 0;
        archive.read_exact(&has_densification, sizeof(has_densification), "SplatData densification flag");
        if (has_densification > 1)
            throw std::runtime_error("Invalid SplatData: densification flag must be boolean");
        Tensor densification;
        if (has_densification)
            is >> densification;

        std::vector<FrozenRange> loaded_frozen_ranges;
        if (version >= SPLAT_DATA_MIN_VERSION_FROZEN_RANGES) {
            uint8_t has_frozen_ranges = 0;
            archive.read_exact(&has_frozen_ranges, sizeof(has_frozen_ranges), "SplatData frozen-ranges flag");
            if (has_frozen_ranges > 1)
                throw std::runtime_error("Invalid SplatData: frozen-ranges flag must be boolean");
            if (has_frozen_ranges) {
                uint64_t range_count = 0;
                archive.read_exact(&range_count, sizeof(range_count), "SplatData frozen-range count");
                if (range_count == 0)
                    throw std::runtime_error("Invalid SplatData: frozen-range count must be positive");
                if (range_count > std::numeric_limits<uint32_t>::max())
                    throw std::runtime_error("Invalid SplatData: frozen-range count exceeds supported range");
                archive.require_remaining_bytes(
                    range_count * 2 * sizeof(uint64_t), "SplatData frozen ranges");
                loaded_frozen_ranges.reserve(range_count);
                for (uint64_t i = 0; i < range_count; ++i) {
                    uint64_t start = 0, count = 0;
                    archive.read_exact(&start, sizeof(start), "SplatData frozen-range start");
                    archive.read_exact(&count, sizeof(count), "SplatData frozen-range count");
                    loaded_frozen_ranges.push_back({static_cast<std::size_t>(start),
                                                    static_cast<std::size_t>(count)});
                }
            }
        }

        const auto require_shape = [](const Tensor& value,
                                      const DataType dtype,
                                      const std::vector<size_t>& shape,
                                      const std::string_view name) {
            if (!value.is_valid() || value.dtype() != dtype || value.shape().dims() != shape) {
                throw std::runtime_error(std::format(
                    "Invalid SplatData: {} must have dtype {} and shape {}",
                    name,
                    dtype_name(dtype),
                    TensorShape(shape).str()));
            }
        };

        if (!means.is_valid() || means.dtype() != DataType::Float32 || means.ndim() != 2 || means.size(1) != 3) {
            throw std::runtime_error("Invalid SplatData: means must be float32 [N,3]");
        }
        const size_t n = means.size(0);
        if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Invalid SplatData: Gaussian count exceeds supported range");
        require_shape(sh0, DataType::Float32, {n, 1, 3}, "sh0");
        require_shape(scaling, DataType::Float32, {n, 3}, "scaling");
        require_shape(rotation, DataType::Float32, {n, 4}, "rotation");
        require_shape(opacity, DataType::Float32, {n, 1}, "opacity");
        if (max_sh > 0) {
            require_shape(
                shN_canon,
                DataType::Float32,
                {n, static_cast<size_t>(sh_rest_coefficients_for_degree(max_sh)), SH_CHANNELS},
                "shN");
        }
        if (has_deleted &&
            (!deleted.is_valid() || !is_bool_like(deleted.dtype()) ||
             deleted.ndim() != 1 || deleted.size(0) != n)) {
            throw std::runtime_error("Invalid SplatData: deleted mask must be bool/uint8 [N]");
        }
        if (has_densification) {
            const bool valid_shape = densification.is_valid() && densification.dtype() == DataType::Float32 &&
                                     ((densification.ndim() == 1 && densification.numel() == 0) ||
                                      (densification.ndim() == 1 && densification.size(0) == n) ||
                                      (densification.ndim() == 2 && densification.size(0) >= 2 &&
                                       densification.size(1) == n));
            if (!valid_shape)
                throw std::runtime_error("Invalid SplatData: densification state has incompatible schema");
        }
        validate_frozen_ranges(loaded_frozen_ranges, n);
        const auto gpu_upload_started =
            std::chrono::steady_clock::now();

        std::vector<Tensor> upload_keep_alive;
        upload_keep_alive.reserve(8);

        const auto copy_param = [&](Tensor source, std::string_view name) {
            if (source.device() == Device::GPU) {
                Tensor source_cuda = std::move(source);
                if (!source_cuda.is_contiguous()) {
                    source_cuda = source_cuda.contiguous();
                }
                if (!tensor_allocator) {
                    source_cuda.set_name(std::string{name});
                    return source_cuda;
                }
                Tensor dst = allocate_param_tensor(source_cuda.shape(),
                                                   source_cuda.capacity(),
                                                   tensor_allocator,
                                                   name);
                source_cuda.sync_to_stream(dst.stream());
                dst.copy_from(source_cuda);
                return dst;
            }
            upload_keep_alive.push_back(std::move(source));
            Tensor& host = upload_keep_alive.back();
            if (!host.is_contiguous()) {
                host = host.contiguous();
            }
            if (!tensor_allocator) {
                Tensor source_cuda = host.to(Device::GPU, upload_stream);
                if (!source_cuda.is_contiguous()) {
                    source_cuda = source_cuda.contiguous();
                }
                source_cuda.set_name(std::string{name});
                return source_cuda;
            }
            Tensor dst = allocate_param_tensor(host.shape(),
                                               host.capacity(),
                                               tensor_allocator,
                                               name);
            if (host.numel() > 0) {
#if LFS_HAS_CUDA
                if (gpu_backend_of(dst) == GpuBackend::CUDA && dst.dtype() == host.dtype() &&
                    dst.is_contiguous()) {
                    LFS_CUDA_CHECK_MSG_STREAM_ARGS(
                        cudaMemcpyAsync(dst.data_ptr(), host.data_ptr(), host.bytes(),
                                        cudaMemcpyHostToDevice, upload_stream),
                        upload_stream,
                        reinterpret_cast<uintptr_t>(dst.data_ptr()),
                        reinterpret_cast<uintptr_t>(host.data_ptr()),
                        host.bytes(),
                        "while uploading tensor '{}' shape={} dtype={} to CUDA",
                        name,
                        host.shape().str(),
                        dtype_name(host.dtype()));
                    dst.record_stream(upload_stream);
                } else {
#endif
                    dst.copy_from(host);
#if LFS_HAS_CUDA
                }
#endif
            }
            return dst;
        };

        Tensor loaded_means = copy_param(std::move(means), "SplatData.means");
        Tensor loaded_sh0 = copy_param(std::move(sh0), "SplatData.sh0");
        Tensor loaded_scaling = copy_param(std::move(scaling), "SplatData.scaling");
        Tensor loaded_rotation = copy_param(std::move(rotation), "SplatData.rotation");
        Tensor loaded_opacity = copy_param(std::move(opacity), "SplatData.opacity");

        Tensor loaded_shN;
        Tensor uploaded_shN_canon;
        uint32_t shN_src_rest = 0;
        uint32_t shN_layout_rest = 0;
        if (max_sh > 0) {
            // shN_canon is canonical [N, K, 3]; reorder into swizzled storage.
            const size_t cap = std::max<size_t>(loaded_means.capacity(), n);
            shN_layout_rest = sh_rest_coefficients_for_degree(max_sh);
            loaded_shN = allocate_swizzled_shN(n,
                                               cap,
                                               shN_layout_rest,
                                               tensor_allocator,
                                               "SplatData.shN");
            shN_src_rest = std::min(canonical_rest_coefficients(shN_canon), shN_layout_rest);
            if (shN_canon.is_valid() && shN_canon.numel() > 0 && n > 0 && shN_src_rest > 0 &&
                shN_layout_rest > 0) {
                if (shN_canon.device() == Device::GPU) {
                    uploaded_shN_canon = std::move(shN_canon);
                } else {
                    uploaded_shN_canon = shN_canon.to(Device::GPU, upload_stream);
                }
                if (!uploaded_shN_canon.is_contiguous()) {
                    uploaded_shN_canon = uploaded_shN_canon.contiguous();
                }
            }
        } else {
            // Allocate an empty swizzled tensor so _shN is valid even at SH degree 0.
            const size_t cap = std::max<size_t>(loaded_means.capacity(), n);
            loaded_shN = allocate_swizzled_shN(n, cap, 0, tensor_allocator, "SplatData.shN");
        }

        Tensor loaded_deleted;
        size_t loaded_deleted_count = 0;
        if (has_deleted) {
            Tensor deleted_host = deleted.device() == Device::CPU ? deleted : deleted.cpu();
            if (!deleted_host.is_contiguous()) {
                deleted_host = deleted_host.contiguous();
            }
            if (deleted_host.numel() > 0) {
                const auto* const bytes =
                    static_cast<const unsigned char*>(deleted_host.data_ptr());
                for (size_t i = 0, count = deleted_host.numel(); i < count; ++i) {
                    loaded_deleted_count += bytes[i] != 0;
                }
            }
            if (loaded_deleted_count > 0) {
                upload_keep_alive.push_back(deleted_host.to(DataType::Bool));
                loaded_deleted = upload_keep_alive.back().to(Device::GPU, upload_stream);
                if (!loaded_deleted.is_contiguous()) {
                    loaded_deleted = loaded_deleted.contiguous();
                }
            }
        }

        Tensor loaded_densification;
        if (has_densification && densification.numel() > 0) {
            loaded_densification = densification.to(Device::GPU, upload_stream);
        }

        TensorCompletion upload_completion;
        upload_completion.include(loaded_means);
        upload_completion.wait();

        if (uploaded_shN_canon.is_valid()) {
            reorder_canonical_into_swizzled(uploaded_shN_canon,
                                            loaded_shN,
                                            n,
                                            shN_src_rest,
                                            shN_layout_rest);
        }
        const auto gpu_upload_finished =
            std::chrono::steady_clock::now();

        // Commit only after the complete serialized model has been read,
        // schema-checked, allocated, and uploaded successfully.
        _tensor_allocator = std::move(tensor_allocator);
        _means = std::move(loaded_means);
        _sh0 = std::move(loaded_sh0);
        _scaling = std::move(loaded_scaling);
        _rotation = std::move(loaded_rotation);
        _opacity = std::move(loaded_opacity);
        _opacity_linear = Tensor{};
        _shN = std::move(loaded_shN);
        _deleted = std::move(loaded_deleted);
        _deleted_count.store(loaded_deleted_count, std::memory_order_relaxed);
        _densification_info = std::move(loaded_densification);
        _frozen_ranges = std::move(loaded_frozen_ranges);
        _max_sh_degree = max_sh;
        _active_sh_degree = active_sh;
        _scene_scale = scene_scale;
        _antialiased.store(false, std::memory_order_relaxed);

        const auto milliseconds =
            [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(
                           end - begin)
                    .count();
            };
        LOG_DEBUG(
            "Splat deserialize stages: gaussians={} header={:.3f} ms tensor_alloc={:.3f} ms tensor_read={:.3f} ms flags={:.3f} ms gpu_upload={:.3f} ms total={:.3f} ms",
            n,
            milliseconds(deserialize_started, header_finished),
            archive.timing().allocation_ms,
            archive.timing().read_ms,
            milliseconds(flags_started, gpu_upload_started),
            milliseconds(gpu_upload_started, gpu_upload_finished),
            milliseconds(deserialize_started, gpu_upload_finished));

        LOG_DEBUG("Deserialized SplatData: {} Gaussians, SH {}/{}", size(), active_sh, max_sh);
    }

    void SplatData::skip_serialized(std::istream& is) {
        TensorArchiveReader archive(is);
        const auto skip_started = std::chrono::steady_clock::now();
        uint32_t magic = 0, version = 0;
        archive.read_exact(&magic, sizeof(magic), "SplatData magic");
        archive.read_exact(&version, sizeof(version), "SplatData version");

        if (magic != SPLAT_DATA_MAGIC) {
            throw std::runtime_error("Invalid SplatData: wrong magic");
        }
        if (version != 3 && version != SPLAT_DATA_VERSION) {
            throw std::runtime_error("Unsupported SplatData version: " + std::to_string(version));
        }

        int32_t active_sh = 0, max_sh = 0;
        float scene_scale = 0.0f;
        archive.read_exact(&active_sh, sizeof(active_sh), "SplatData active SH degree");
        archive.read_exact(&max_sh, sizeof(max_sh), "SplatData maximum SH degree");
        archive.read_exact(&scene_scale, sizeof(scene_scale), "SplatData scene scale");

        if (max_sh < 0 || max_sh > MAX_SUPPORTED_SH_DEGREE || active_sh < 0 || active_sh > max_sh) {
            throw std::runtime_error("Invalid SplatData: unsupported SH degree range");
        }
        if (!std::isfinite(scene_scale) || scene_scale <= 0.0f) {
            throw std::runtime_error("Invalid SplatData: scene scale must be finite and positive");
        }

        archive.skip_tensor(); // means
        archive.skip_tensor(); // sh0
        archive.skip_tensor(); // scaling
        archive.skip_tensor(); // rotation
        archive.skip_tensor(); // opacity
        if (max_sh > 0) {
            archive.skip_tensor(); // shN
        }

        uint8_t has_deleted = 0;
        archive.read_exact(&has_deleted, sizeof(has_deleted), "SplatData deleted flag");
        if (has_deleted > 1)
            throw std::runtime_error("Invalid SplatData: deleted flag must be boolean");
        if (has_deleted)
            archive.skip_tensor();

        uint8_t has_densification = 0;
        archive.read_exact(&has_densification, sizeof(has_densification), "SplatData densification flag");
        if (has_densification > 1)
            throw std::runtime_error("Invalid SplatData: densification flag must be boolean");
        if (has_densification)
            archive.skip_tensor();

        if (version >= SPLAT_DATA_MIN_VERSION_FROZEN_RANGES) {
            uint8_t has_frozen_ranges = 0;
            archive.read_exact(&has_frozen_ranges, sizeof(has_frozen_ranges), "SplatData frozen-ranges flag");
            if (has_frozen_ranges > 1)
                throw std::runtime_error("Invalid SplatData: frozen-ranges flag must be boolean");
            if (has_frozen_ranges) {
                uint64_t range_count = 0;
                archive.read_exact(&range_count, sizeof(range_count), "SplatData frozen-range count");
                if (range_count == 0)
                    throw std::runtime_error("Invalid SplatData: frozen-range count must be positive");
                if (range_count > std::numeric_limits<uint32_t>::max())
                    throw std::runtime_error("Invalid SplatData: frozen-range count exceeds supported range");
                archive.require_remaining_bytes(
                    range_count * 2 * sizeof(uint64_t), "SplatData frozen ranges");
                const auto skip_bytes = range_count * 2 * sizeof(uint64_t);
                if (skip_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
                    throw std::runtime_error("SplatData frozen ranges exceed streamoff");
                }
                is.seekg(static_cast<std::streamoff>(skip_bytes), std::ios::cur);
                if (!is)
                    throw std::runtime_error("Failed to skip SplatData frozen ranges");
            }
        }

        const auto skip_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - skip_started)
                                 .count();
        LOG_DEBUG(
            "Splat skip-serialized stages: sh={}/{} total={:.3f} ms",
            active_sh,
            max_sh,
            skip_ms);
    }

    lfs::Result<std::unique_ptr<SplatData>> SplatData::from_raw_tensors(
        const int active_sh_degree, const int max_sh_degree,
        const float scene_scale, Tensor means, Tensor sh0, Tensor shN_canonical,
        Tensor scaling, Tensor rotation, Tensor opacity, Tensor deleted,
        Tensor densification, std::vector<FrozenRange> frozen_ranges,
        SplatTensorAllocator tensor_allocator) {
        try {
            if (max_sh_degree < 0 || max_sh_degree > MAX_SUPPORTED_SH_DEGREE ||
                active_sh_degree < 0 || active_sh_degree > max_sh_degree ||
                !std::isfinite(scene_scale) || scene_scale <= 0.0f) {
                return lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::IO,
                    .detail = "invalid raw SPLT metadata",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            if (!means.is_valid() || means.device() != Device::CPU ||
                means.dtype() != DataType::Float32 || means.ndim() != 2 ||
                means.size(1) != 3) {
                return lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::IO,
                    .detail = "raw SPLT means shape is invalid",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            const auto n = static_cast<std::size_t>(means.size(0));
            const auto require = [&](const Tensor& value, const DataType dtype,
                                     const std::vector<std::size_t>& shape) {
                return value.is_valid() && value.device() == Device::CPU &&
                       value.dtype() == dtype && value.shape().dims() == shape;
            };
            if (!require(sh0, DataType::Float32, {n, 1, 3}) ||
                !require(scaling, DataType::Float32, {n, 3}) ||
                !require(rotation, DataType::Float32, {n, 4}) ||
                !require(opacity, DataType::Float32, {n, 1}) ||
                !require(shN_canonical, DataType::Float32,
                         {n, static_cast<std::size_t>(sh_rest_coefficients_for_degree(max_sh_degree)),
                          SH_CHANNELS})) {
                return lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::IO,
                    .detail = "raw SPLT tensor manifest does not match tensor shapes",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            const auto is_bool_like = [](const DataType dtype) {
                return dtype == DataType::Bool || dtype == DataType::UInt8;
            };
            if (deleted.is_valid() &&
                (!is_bool_like(deleted.dtype()) || deleted.ndim() != 1 ||
                 static_cast<std::size_t>(deleted.numel()) != n)) {
                return lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::IO,
                    .detail = "raw SPLT deleted mask must be bool/uint8 [N]",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            if (densification.is_valid()) {
                const bool valid_shape =
                    densification.dtype() == DataType::Float32 &&
                    ((densification.ndim() == 1 &&
                      (densification.numel() == 0 ||
                       static_cast<std::size_t>(densification.numel()) == n)) ||
                     (densification.ndim() == 2 &&
                      densification.size(0) >= 2 &&
                      static_cast<std::size_t>(densification.size(1)) == n));
                if (!valid_shape) {
                    return lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::DataLoss,
                        .domain = lfs::ErrorDomain::IO,
                        .detail = "raw SPLT densification state has incompatible schema",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                }
            }
            validate_frozen_ranges(frozen_ranges, n);
            auto result = std::make_unique<SplatData>();
            result->_tensor_allocator = std::move(tensor_allocator);
            const auto copy_param = [&](Tensor source, const std::string_view name) {
                Tensor source_cuda = std::move(source).gpu();
                if (!result->_tensor_allocator) {
                    source_cuda.set_name(std::string(name));
                    return source_cuda;
                }
                Tensor destination = allocate_param_tensor(
                    source_cuda.shape(), source_cuda.capacity(),
                    result->_tensor_allocator, name);
                destination.copy_from(source_cuda);
                return destination;
            };
            result->_means = copy_param(std::move(means), "SplatData.means");
            result->_sh0 = copy_param(std::move(sh0), "SplatData.sh0");
            result->_scaling = copy_param(std::move(scaling), "SplatData.scaling");
            result->_rotation = copy_param(std::move(rotation), "SplatData.rotation");
            result->_opacity = copy_param(std::move(opacity), "SplatData.opacity");
            result->_max_sh_degree = max_sh_degree;
            result->_active_sh_degree = active_sh_degree;
            result->_scene_scale = scene_scale;
            result->_shN = allocate_swizzled_shN(
                n, std::max<std::size_t>(result->_means.capacity(), n),
                static_cast<std::uint32_t>(sh_rest_coefficients_for_degree(max_sh_degree)),
                result->_tensor_allocator, "SplatData.shN");
            if (shN_canonical.numel() > 0)
                reorder_canonical_into_swizzled(
                    shN_canonical.gpu(), result->_shN, n,
                    static_cast<std::size_t>(sh_rest_coefficients_for_degree(max_sh_degree)),
                    static_cast<std::size_t>(sh_rest_coefficients_for_degree(max_sh_degree)));
            if (deleted.is_valid()) {
                auto deleted_bool = std::move(deleted).to(DataType::Bool);
                result->_deleted_count.store(deleted_bool.count_nonzero(), std::memory_order_relaxed);
                result->_deleted = std::move(deleted_bool).gpu();
            }
            if (densification.is_valid() && densification.numel() > 0)
                result->_densification_info = std::move(densification).gpu();
            result->_frozen_ranges = std::move(frozen_ranges);
            return result;
        } catch (const std::exception& error) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::DataLoss,
                .domain = lfs::ErrorDomain::IO,
                .detail = std::format("raw SPLT hydration failed: {}", error.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
    }

    // ========== FREE FUNCTION: FACTORY ==========

    std::expected<SplatData, std::string> init_model_from_pointcloud(
        const param::TrainingParameters& params,
        Tensor scene_center,
        const PointCloud& pcd,
        int capacity,
        SplatTensorAllocator tensor_allocator) {
        auto result = init_model_from_pointcloud(params, std::move(scene_center), pcd, capacity,
                                                 std::move(tensor_allocator), {});
        if (!result)
            return std::unexpected(std::string(result.error().user_message()));
        return std::move(*result);
    }

    std::expected<SplatData, lfs::Error> init_model_from_pointcloud(
        const param::TrainingParameters& params,
        Tensor scene_center,
        const PointCloud& pcd,
        int capacity,
        SplatTensorAllocator tensor_allocator,
        std::span<const std::size_t> cohort_ends) {
        const auto failure = [](lfs::ErrorCode code, std::string message, lfs::core::SourceSite site) {
            return std::unexpected(lfs::make_error({.code = code,
                                                    .domain = lfs::ErrorDomain::Core,
                                                    .user_message = std::move(message),
                                                    .detection = site}));
        };

        try {
            LOG_DEBUG("=== init_model_from_pointcloud starting ===");
            LOG_DEBUG("  capacity={}, random={}, sh_degree={}",
                      capacity, params.optimization.random, params.optimization.sh_degree);
            LOG_DEBUG("  scene_center: is_valid={}, device={}, shape={}",
                      scene_center.is_valid(),
                      scene_center.device() == Device::GPU ? "CUDA" : "CPU",
                      scene_center.shape().str());
            LOG_DEBUG("  pcd.means: is_valid={}, device={}, shape={}, numel={}",
                      pcd.means.is_valid(),
                      pcd.means.device() == Device::GPU ? "CUDA" : "CPU",
                      pcd.means.shape().str(), pcd.means.numel());
            LOG_DEBUG("  pcd.colors: is_valid={}, device={}, shape={}, numel={}",
                      pcd.colors.is_valid(),
                      pcd.colors.device() == Device::GPU ? "CUDA" : "CPU",
                      pcd.colors.shape().str(), pcd.colors.numel());

            // Generate positions and colors based on init type
            Tensor positions, colors;

            if (params.optimization.random) {
                int num_points = params.optimization.init_num_pts;
                if (capacity > 0 && capacity < num_points) {
                    LOG_WARN("Max cap ({}) is less than random init count ({}), "
                             "initializing only {} splats",
                             capacity,
                             num_points,
                             capacity);
                    num_points = capacity;
                }
                const float extent = params.optimization.init_extent;
                const Tensor origin = Tensor::from_vector(
                    std::vector<float>{params.optimization.init_origin_x,
                                       params.optimization.init_origin_y,
                                       params.optimization.init_origin_z},
                    {1, 3}, Device::GPU);

                LOG_DEBUG("  Using random initialization: num_points={}, extent={}, origin=({}, {}, {})",
                          num_points, extent,
                          params.optimization.init_origin_x,
                          params.optimization.init_origin_y,
                          params.optimization.init_origin_z);
                positions = (Tensor::rand({static_cast<size_t>(num_points), 3}, Device::GPU)
                                 .mul(2.0f)
                                 .sub(1.0f))
                                .mul(extent)
                                .add(origin);
                colors = Tensor::rand({static_cast<size_t>(num_points), 3}, Device::GPU);
                LOG_DEBUG("  Random positions created: shape={}, numel={}", positions.shape().str(), positions.numel());
                LOG_DEBUG("  Random colors created: shape={}, numel={}", colors.shape().str(), colors.numel());
            } else {
                LOG_DEBUG("  Using point cloud initialization");
                if (!pcd.means.is_valid() || !pcd.colors.is_valid()) {
                    LOG_ERROR("Point cloud has invalid means or colors: means.is_valid()={}, colors.is_valid()={}",
                              pcd.means.is_valid(), pcd.colors.is_valid());
                    return failure(lfs::ErrorCode::InvalidArgument, "Point cloud has invalid means or colors", LFS_SOURCE_SITE_CURRENT());
                }

                LOG_DEBUG("  Converting pcd.means to CUDA...");
                positions = pcd.means.dtype() == DataType::Float32
                                ? pcd.means.gpu()
                                : pcd.means.to(DataType::Float32).gpu();
                LOG_DEBUG("  positions after .gpu(): is_valid={}, device={}, ptr={}, shape={}, numel={}",
                          positions.is_valid(),
                          positions.device() == Device::GPU ? "CUDA" : "CPU",
                          static_cast<void*>(positions.ptr<float>()),
                          positions.shape().str(), positions.numel());

                // Normalize colors from uint8 [0,255] to float32 [0,1] on GPU so CPU
                // uint8 point clouds upload 4x fewer bytes with no host float32 temporary.
                LOG_DEBUG("  Converting pcd.colors (dtype={}) to float32...",
                          pcd.colors.dtype() == DataType::UInt8 ? "UInt8" : "Float32");
                if (pcd.colors.dtype() == DataType::UInt8) {
                    colors = pcd.colors.gpu().to(DataType::Float32);
                    colors.div_(255.0f);
                } else {
                    colors = pcd.colors.dtype() == DataType::Float32
                                 ? pcd.colors.gpu()
                                 : pcd.colors.to(DataType::Float32).gpu();
                }
                LOG_DEBUG("  colors after conversion: is_valid={}, device={}, shape={}, numel={}",
                          colors.is_valid(),
                          colors.device() == Device::GPU ? "CUDA" : "CPU",
                          colors.shape().str(), colors.numel());
            }

            auto scene_center_device = scene_center.device() == positions.device()
                                           ? scene_center
                                           : scene_center.to(positions.device());
            const size_t n_pos_for_scale = static_cast<size_t>(positions.size(0));
            constexpr size_t kMaxScaleSortPoints = 1'000'000;
            constexpr size_t kScaleSampleTarget = 262'144;
            const Tensor scale_positions =
                n_pos_for_scale > kMaxScaleSortPoints
                    ? positions.slice(0, 0, n_pos_for_scale, n_pos_for_scale / kScaleSampleTarget).contiguous()
                    : positions;
            const Tensor dists = scale_positions.sub(scene_center_device).norm(2.0f, {1}, false);

            // Get median distance for scene scale
            auto sorted_dists = dists.sort(0, false);
            const float scene_scale = sorted_dists.first[dists.size(0) / 2].item();

            // RGB to SH conversion (DC component)
            static constexpr float kInvSH = 0.28209479177387814f;
            auto rgb_to_sh = [](const Tensor& rgb) {
                return rgb.sub(0.5f).div(kInvSH);
            };

            const size_t num_points = positions.size(0);
            if (!cohort_ends.empty() &&
                (cohort_ends.front() == 0 || cohort_ends.back() != num_points ||
                 std::adjacent_find(cohort_ends.begin(), cohort_ends.end(), std::greater_equal{}) != cohort_ends.end() ||
                 params.optimization.random))
                return failure(lfs::ErrorCode::InvalidArgument, "Invalid point cloud seed cohorts", LFS_SOURCE_SITE_CURRENT());
            // Temporal seed scales are computed within each capture cohort.
            const bool use_mrnf_seed_scaling =
                cohort_ends.empty() && param::is_mrnf_strategy(params.optimization.strategy);
            const auto initial_neighbor_distances = [&](const Tensor& rows) {
                if (cohort_ends.empty())
                    return compute_mean_neighbor_distances(rows);
                std::vector<Tensor> local_distances;
                local_distances.reserve(cohort_ends.size());
                std::size_t first = 0;
                for (const auto end : cohort_ends) {
                    local_distances.push_back(compute_mean_neighbor_distances(rows.slice(0, first, end)));
                    first = end;
                }
                return Tensor::cat(local_distances, 0);
            };
            const int64_t feature_shape = static_cast<int64_t>(
                std::pow(params.optimization.sh_degree + 1, 2));

            // Create final tensors first to avoid pool allocations
            Tensor means_, scaling_, rotation_, opacity_, sh0_, shN_, shN_bounds_;
            const bool direct_q16 = capacity > 0 && feature_shape > 1 &&
                                    sh_value_quant::enabled();

            if (capacity > 0 && capacity < num_points) {
                LOG_DEBUG("capacity {} was lower than num_points {}.  Matching capacity to points. ", capacity, num_points);
                capacity = num_points;
            }

            if (capacity > 0) {
                LOG_DEBUG("Creating resident tensors with capacity={}", capacity);

                means_ = allocate_param_tensor(TensorShape({num_points, 3}),
                                               static_cast<size_t>(capacity),
                                               tensor_allocator,
                                               "SplatData.means");
                LOG_DEBUG("  means_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          means_.is_valid(), static_cast<void*>(means_.ptr<float>()),
                          means_.shape().str(), means_.numel());

                scaling_ = allocate_param_tensor(TensorShape({num_points, 3}),
                                                 static_cast<size_t>(capacity),
                                                 tensor_allocator,
                                                 "SplatData.scaling");
                LOG_DEBUG("  scaling_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          scaling_.is_valid(), static_cast<void*>(scaling_.ptr<float>()),
                          scaling_.shape().str(), scaling_.numel());

                rotation_ = allocate_param_tensor(TensorShape({num_points, 4}),
                                                  static_cast<size_t>(capacity),
                                                  tensor_allocator,
                                                  "SplatData.rotation");
                LOG_DEBUG("  rotation_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          rotation_.is_valid(), static_cast<void*>(rotation_.ptr<float>()),
                          rotation_.shape().str(), rotation_.numel());

                opacity_ = allocate_param_tensor(TensorShape({num_points, 1}),
                                                 static_cast<size_t>(capacity),
                                                 tensor_allocator,
                                                 "SplatData.opacity");
                LOG_DEBUG("  opacity_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          opacity_.is_valid(), static_cast<void*>(opacity_.ptr<float>()),
                          opacity_.shape().str(), opacity_.numel());

                sh0_ = allocate_param_tensor(TensorShape({num_points, 1, 3}),
                                             static_cast<size_t>(capacity),
                                             tensor_allocator,
                                             "SplatData.sh0");
                LOG_DEBUG("  sh0_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          sh0_.is_valid(), static_cast<void*>(sh0_.ptr<float>()),
                          sh0_.shape().str(), sh0_.numel());

                if (direct_q16) {
                    const auto rest = static_cast<uint32_t>(feature_shape - 1);
                    const auto n_cells = sh_value_quant::sh_value_u16_count(num_points, rest);
                    const auto cap_cells = sh_value_quant::sh_value_u16_count(static_cast<size_t>(capacity), rest);
                    const auto n_bounds = sh_value_quant::n_bounds_for_prims(num_points);
                    const auto cap_bounds = sh_value_quant::n_bounds_for_prims(static_cast<size_t>(capacity));
                    shN_ = allocate_param_tensor(TensorShape({n_cells}), cap_cells,
                                                 tensor_allocator, "SplatData.shN", DataType::Float16);
                    shN_bounds_ = allocate_param_tensor(TensorShape({n_bounds * 2}), cap_bounds * 2,
                                                        tensor_allocator, "SplatData.shN_value_bounds");
                    shN_.zero_();
                    shN_bounds_.zero_();
                } else {
                    shN_ = allocate_swizzled_shN(num_points,
                                                 static_cast<size_t>(capacity),
                                                 static_cast<uint32_t>(feature_shape - 1),
                                                 tensor_allocator,
                                                 "SplatData.shN");
                }
                LOG_DEBUG("  shN_ allocated: is_valid={}, shape={}, numel={}",
                          shN_.is_valid(), shN_.shape().str(), shN_.numel());

                LOG_DEBUG("Computing and filling values...");
            }

            const auto apply_flat_init = [&](Tensor& means_t, Tensor& scaling_t, Tensor& rotation_t) {
                if (!params.optimization.flat_init || params.optimization.random) {
                    return;
                }
                flat_surfel_init(
                    means_t, pcd.normals, scaling_t, rotation_t,
                    params.optimization.flat_init_ratio,
                    params.optimization.flat_init_tangent_scale,
                    1e-4f,
                    /*geometry_adaptive=*/params.optimization.use_lidar_priors);
                LOG_INFO("Flat surfel init applied to {} splats (normals={}, ratio={:.3f}, tangent_mult={:.2f}, adaptive={})",
                         num_points,
                         pcd.normals.is_valid() && pcd.normals.size(0) == num_points ? "pointcloud" : "knn_pca",
                         params.optimization.flat_init_ratio,
                         params.optimization.flat_init_tangent_scale,
                         params.optimization.use_lidar_priors);
            };

            if (capacity > 0) {
                // Fill the preallocated parameters in place so the pool sees no full-size temporaries.
                means_.copy_from(positions);

                if (use_mrnf_seed_scaling) {
                    if (num_points >= 3)
                        mrnf_initial_scales(means_, scaling_);
                    else
                        scaling_.zero_();
                } else {
                    auto nn_dist = initial_neighbor_distances(means_).clamp_min(1e-7f);
                    std::vector<int> scale_expand_shape = {static_cast<int>(num_points), 3};
                    scaling_.copy_from(nn_dist
                                           .mul(params.optimization.init_scaling)
                                           .log()
                                           .unsqueeze(-1)
                                           .expand(std::span<const int>(scale_expand_shape))
                                           .contiguous());
                }

                rotation_.zero_();
                rotation_.slice(1, 0, 1).fill_(1.0f);
                apply_flat_init(means_, scaling_, rotation_);

                const float init_opacity = std::clamp(params.optimization.init_opacity, 1e-7f, 1.0f - 1e-7f);
                opacity_.fill_(std::log(init_opacity / (1.0f - init_opacity)));

                sh0_.copy_from(colors.unsqueeze(1));
                sh0_.sub_(0.5f).div_(kInvSH);

                if (!direct_q16) {
                    shN_.zero_();
                }
            } else {
                // No capacity specified - allocate directly on GPU without CPU roundtrips.
                // The parameters must not alias the point cloud they start from.
                Tensor means_temp = positions.device() == Device::GPU ? positions.clone() : positions.gpu();
                if (!means_temp.is_contiguous()) {
                    means_temp = means_temp.contiguous();
                }

                Tensor scaling_temp;
                if (use_mrnf_seed_scaling) {
                    scaling_temp = Tensor::zeros({num_points, 3}, Device::GPU);
                    if (num_points >= 3)
                        mrnf_initial_scales(means_temp, scaling_temp);
                } else {
                    auto nn_dist = initial_neighbor_distances(means_temp).clamp_min(1e-7f);
                    std::vector<int> scale_expand_shape = {static_cast<int>(num_points), 3};
                    scaling_temp = nn_dist
                                       .mul(params.optimization.init_scaling)
                                       .log()
                                       .unsqueeze(-1)
                                       .expand(std::span<const int>(scale_expand_shape))
                                       .contiguous();
                }

                auto rotation_temp = Tensor::zeros({num_points, 4}, Device::GPU);
                rotation_temp.slice(1, 0, 1).fill_(1.0f);
                apply_flat_init(means_temp, scaling_temp, rotation_temp);

                const float init_opacity = std::clamp(params.optimization.init_opacity, 1e-7f, 1.0f - 1e-7f);
                auto opacity_temp = Tensor::full({num_points, 1},
                                                 std::log(init_opacity / (1.0f - init_opacity)),
                                                 Device::GPU);

                Tensor colors_device = colors.device() == Device::GPU ? colors : colors.gpu();
                auto sh0_temp = rgb_to_sh(colors_device).unsqueeze(1).contiguous();
                Tensor shN_temp = feature_shape > 1
                                      ? Tensor::zeros({num_points, static_cast<size_t>(feature_shape - 1), 3},
                                                      Device::GPU)
                                      : Tensor::zeros({num_points, 0, 3}, Device::GPU);

                means_ = std::move(means_temp);
                scaling_ = std::move(scaling_temp);
                rotation_ = std::move(rotation_temp);
                opacity_ = std::move(opacity_temp);
                sh0_ = std::move(sh0_temp);
                shN_ = std::move(shN_temp);
            }

            LOG_INFO("Scene scale: {}", scene_scale);

            auto result = SplatData(
                params.optimization.sh_degree,
                std::move(means_),
                std::move(sh0_),
                std::move(shN_),
                std::move(scaling_),
                std::move(rotation_),
                std::move(opacity_),
                scene_scale,
                capacity > 0 ? SplatData::ShNLayout::Swizzled
                             : SplatData::ShNLayout::Canonical);
            result.set_tensor_allocator(std::move(tensor_allocator));
            result.set_antialiased(params.optimization.mip_filter);
            if (direct_q16) {
                result.shN_value_bounds() = std::move(shN_bounds_);
                result.shN_value_bounds().set_name("splat.shN_value_bounds");
            }

            // One-shot pool trim after dataset SfM points finish loading into
            // SplatData / exportable storage. Not on the per-tensor path.
            Tensor::trim_memory_pool();

            return result;

        } catch (const std::exception& e) {
            return std::unexpected(lfs::make_error({
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Core,
                .user_message = std::format("Failed to initialize SplatData: {}", e.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
    }

    bool SplatData::apply_shN_value_quant() {
        const GpuBackendScope backend_scope(gpu_backend_of(_shN).value_or(default_gpu_backend()));
        if (!sh_value_quant::enabled()) {
            return false;
        }
        Tensor& shN = this->shN();
        if (!shN.is_valid() || shN.numel() == 0) {
            return false;
        }
        if (shN.dtype() == DataType::Float16 && shN_value_quantized()) {
            return false;
        }

        const auto n = static_cast<size_t>(size());
        const auto rest = static_cast<std::uint32_t>(max_sh_coeffs_rest());
        if (n == 0 || rest == 0) {
            return false;
        }

        const auto cap = means().is_valid()
                             ? std::max(means().capacity() > 0 ? means().capacity() : n, n)
                             : n;
        const auto n_cells = sh_value_quant::sh_value_u16_count(n, rest);
        const auto capacity_cells = sh_value_quant::sh_value_u16_count(cap, rest);
        const auto n_bounds = sh_value_quant::n_bounds_for_prims(n);
        const auto n_bounds_cap = sh_value_quant::n_bounds_for_prims(cap);

        Tensor float_src = shN;
        if (float_src.device() != Device::GPU) {
            float_src = float_src.gpu();
        }
        if (!float_src.is_contiguous()) {
            float_src = float_src.contiguous();
        }

        Tensor u16 = allocate_named_param(
            TensorShape({n_cells}),
            std::max(n_cells, capacity_cells),
            DataType::Float16,
            "SplatData.shN");
        Tensor bounds = allocate_named_param(
            TensorShape({n_bounds * 2}),
            std::max(n_bounds, n_bounds_cap) * 2,
            DataType::Float32,
            "SplatData.shN_value_bounds");
        u16.set_name("splat.shN");
        bounds.set_name("splat.shN_value_bounds");

        sh_codec(float_src, u16, {.source_format = sh_storage_format(float_src, Tensor{}), .destination_format = ShFormat::Q16, .source_rows = n, .destination_rows = n, .count = n, .source_rest = rest, .destination_rest = rest},
                 nullptr, nullptr, &bounds);
        TensorCompletion completion;
        completion.include(u16);
        completion.wait();

        shN = std::move(u16);
        shN_value_bounds() = std::move(bounds);
        LOG_DEBUG("SH value quant applied: N={} cap={} rest={} cells={} bounds={}",
                  n, cap, rest, n_cells, n_bounds);
        return true;
    }

    Q16BindPtrs resolve_q16_bind_ptrs(const SplatData& model) {
        Q16BindPtrs out{};
        if (!model.shN_value_quantized()) {
            return out;
        }
        const Tensor& codes = model.shN_raw();
        const Tensor& bounds = model.shN_value_bounds();
        if (!codes.is_valid() || codes.numel() == 0) {
            return out;
        }
        out.codes = static_cast<const float*>(resolve_exportable_device_ptr(codes));
        if (bounds.is_valid() && bounds.numel() > 0) {
            out.bounds = static_cast<const float*>(resolve_exportable_device_ptr(bounds));
        }
        out.n_cells_per_prim = static_cast<unsigned>(
            sh_value_quant::n_value_cells_per_prim(
                static_cast<std::uint32_t>(model.max_sh_coeffs_rest())));
        if (codes.has_exportable_provenance()) {
            out.generation = codes.exportable_bound_generation();
            out.generation_checked = true;
            // Codes + bounds must share the same live generation (0.15 alt).
            if (bounds.is_valid() && bounds.has_exportable_provenance() &&
                bounds.exportable_bound_generation() != codes.exportable_bound_generation()) {
                LOG_ERROR(
                    "q16 codes/bounds generation pair mismatch: codes_gen={} bounds_gen={}",
                    codes.exportable_bound_generation(),
                    bounds.exportable_bound_generation());
            }
        }
        return out;
    }

} // namespace lfs::core
