/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/splat_data_transform.hpp"
#include "core/assert.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda/splat_transform.hpp"
#include "core/logger.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "geometry/bounding_box.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <format>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace lfs::core {

    namespace {

        constexpr bool kDefaultHostPercentileBounds =
#if defined(_WIN32) && defined(LFS_BUILD_CUDA_PTX_ONLY)
            true;
#else
            false;
#endif

        constexpr bool use_host_percentile_cuda(const BoundsBackend backend) {
            return backend == BoundsBackend::Host ||
                   (backend == BoundsBackend::Auto && kDefaultHostPercentileBounds);
        }

        Tensor download_percentile_sample(const Tensor& means, const size_t step, const size_t samples) {
            if (step == 1 && means.stride(1) == 1 && means.stride(0) == 3 &&
                samples == static_cast<size_t>(means.size(0))) {
                return means.to_pageable_host();
            }
            constexpr size_t row_bytes = 3 * sizeof(float);
            const auto* source = means.ptr<float>();
            const auto stream = prepare_inputs_for_stream({&means}, nullptr);
            const auto rows_to_copy = means.stride(0) == 0 ? 1 : samples;
            auto host = Tensor::empty_pageable_host({rows_to_copy, 3}, DataType::Float32);
            auto* destination = host.ptr<float>();
            if (means.stride(1) == 1 && means.stride(0) >= 3) {
                LFS_CUDA_CHECK(cudaMemcpy2DAsync(destination, row_bytes, source,
                                                 step * means.stride(0) * sizeof(float), row_bytes, rows_to_copy,
                                                 cudaMemcpyDeviceToHost, stream));
            } else {
                // Views can have strided columns or a broadcast row. Copy their
                // values directly without launching a device gather.
                const auto pitch = std::max<size_t>(1, step * means.stride(0)) * sizeof(float);
                for (size_t axis = 0; axis < 3; ++axis) {
                    LFS_CUDA_CHECK(cudaMemcpy2DAsync(destination + axis, row_bytes,
                                                     source + axis * means.stride(1), pitch,
                                                     sizeof(float), rows_to_copy, cudaMemcpyDeviceToHost, stream));
                }
            }
            means.record_stream(stream);
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (rows_to_copy != samples) {
                auto expanded = Tensor::empty_pageable_host({samples, 3}, DataType::Float32);
                auto* out = expanded.ptr<float>();
                for (size_t row = 0; row < samples; ++row) {
                    out[row * 3] = destination[0];
                    out[row * 3 + 1] = destination[1];
                    out[row * 3 + 2] = destination[2];
                }
                return expanded;
            }
            return host;
        }

        // Bounds between the 1st and 99th percentile of every axis of [N, 3] positions.
        // Clouds up to 512K points use exact order statistics; larger clouds use a
        // uniform stride sample to bound transfer size and selection cost.
        bool percentile_bounds(const Tensor& means, glm::vec3& min_bounds, glm::vec3& max_bounds, const float padding,
                               const bool prefer_host_cuda, const Tensor* deleted_mask = nullptr) {
            LFS_ASSERT(means.ndim() == 2 && means.size(1) == 3 && means.dtype() == DataType::Float32);
            constexpr int64_t kExactPercentileLimit = 524288;
            constexpr int64_t kTargetPercentileSamples = 262144;
            const int64_t rows = means.size(0);
            const auto* const deleted = deleted_mask ? deleted_mask->ptr<uint8_t>() : nullptr;
            const int64_t n = deleted ? std::count(deleted, deleted + rows, uint8_t{0}) : rows;
            if (n == 0)
                return false;
            const int64_t step = (n > kExactPercentileLimit) ? (n / kTargetPercentileSamples) : 1;

            const int64_t sn = (n + step - 1) / step;
            const bool on_cuda = means.device() == Device::CUDA;
            if (on_cuda && !prefer_host_cuda) {
                const Tensor sampled =
                    step > 1 ? means.slice(0, 0, static_cast<size_t>(n), static_cast<size_t>(step)).contiguous()
                             : means;
                const int64_t lo = sn / 100;
                const int64_t hi = sn - 1 - lo;
                for (int i = 0; i < 3; ++i) {
                    const auto sorted = sampled.slice(1, i, i + 1).squeeze(1).sort(0, false).first;
                    min_bounds[i] = sorted[lo].item() - padding;
                    max_bounds[i] = sorted[hi].item() + padding;
                }
                return true;
            }
            // Bound the transfer and avoid a first-use GPU sort when host selection is active.
            const Tensor host = on_cuda ? download_percentile_sample(means, step, sn)
                                        : (means.is_contiguous() ? means : means.contiguous());
            const int64_t host_step = on_cuda ? 1 : step;
            const float* const data = host.ptr<float>();
            std::array<std::vector<float>, 3> columns;
            for (auto& column : columns)
                column.reserve(static_cast<size_t>(sn));
            const auto append_finite = [&](const float* xyz) {
                if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]))
                    return;
                for (size_t axis = 0; axis < 3; ++axis)
                    columns[axis].push_back(xyz[axis]);
            };
            if (deleted) {
                // Sample by visible row index, preserving the order of the
                // original gather without allocating a dense copy of the scene.
                int64_t until_sample = 0;
                for (int64_t row = 0; row < rows; ++row) {
                    if (deleted[row])
                        continue;
                    if (until_sample == 0) {
                        append_finite(data + row * 3);
                        until_sample = step;
                    }
                    --until_sample;
                }
            } else {
                for (int64_t sample = 0; sample < sn; ++sample)
                    append_finite(data + sample * host_step * 3);
            }
            const auto count = columns.front().size();
            if (count == 0)
                return false;
            const auto lo = n > 100 ? count / 100 : 0;
            const auto hi = count - 1 - lo;
#pragma omp parallel for num_threads(3) if (sn > 50000)
            for (int axis = 0; axis < 3; ++axis) {
                auto& column = columns[static_cast<size_t>(axis)];
                const auto lower = column.begin() + lo;
                const auto upper = column.begin() + hi;
                std::nth_element(column.begin(), lower, column.end());
                if (upper != lower)
                    std::nth_element(lower + 1, upper, column.end());
                min_bounds[axis] = *lower - padding;
                max_bounds[axis] = *upper + padding;
            }
            return true;
        }

        constexpr double SH_C1 = 0.48860251190291987;
        constexpr double SH_C2_0 = 1.0925484305920792;
        constexpr double SH_C2_2 = 0.31539156525251999;
        constexpr double SH_C2_3 = 0.54627421529603959;

        constexpr double SH_C3_0 = 0.59004358992664352;
        constexpr double SH_C3_1 = 2.8906114426405538;
        constexpr double SH_C3_2 = 0.45704579946446572;
        constexpr double SH_C3_3 = 0.3731763325901154;
        constexpr double SH_C3_4 = 1.4453057213202769;

        constexpr double SH_SOLVE_EPS = 1e-12;
        constexpr float ROTATION_EPS = 1e-6f;
        constexpr int SH_FIT_SAMPLE_COUNT = 96;

        [[nodiscard]] bool has_significant_rotation(const glm::quat& q) {
            return std::abs(std::abs(q.w) - 1.0f) > ROTATION_EPS ||
                   std::abs(q.x) > ROTATION_EPS ||
                   std::abs(q.y) > ROTATION_EPS ||
                   std::abs(q.z) > ROTATION_EPS;
        }

        [[nodiscard]] int sh_band_offset_in_rest(const int band) {
            // shN omits l=0, so l=1 starts at 0, l=2 at 3, l=3 at 8...
            return band * band - 1;
        }

        [[nodiscard]] std::vector<glm::dvec3> fibonacci_sphere_dirs(const int count) {
            std::vector<glm::dvec3> dirs;
            dirs.reserve(static_cast<size_t>(count));
            constexpr double GOLDEN_ANGLE = 2.39996322972865332;
            for (int i = 0; i < count; ++i) {
                const double t = (static_cast<double>(i) + 0.5) / static_cast<double>(count);
                const double y = 1.0 - 2.0 * t;
                const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
                const double theta = GOLDEN_ANGLE * static_cast<double>(i);
                const double x = std::cos(theta) * r;
                const double z = std::sin(theta) * r;
                dirs.emplace_back(x, y, z);
            }
            return dirs;
        }

        [[nodiscard]] std::vector<double> eval_sh_band_basis(const int band, const glm::dvec3& dir) {
            const double x = dir.x;
            const double y = dir.y;
            const double z = dir.z;
            const double xx = x * x;
            const double yy = y * y;
            const double zz = z * z;

            switch (band) {
            case 0:
                return {0.28209479177387814};
            case 1:
                return {-SH_C1 * y, SH_C1 * z, -SH_C1 * x};
            case 2:
                return {
                    SH_C2_0 * x * y,
                    -SH_C2_0 * y * z,
                    SH_C2_2 * (2.0 * zz - xx - yy),
                    -SH_C2_0 * x * z,
                    SH_C2_3 * (xx - yy)};
            case 3:
                return {
                    SH_C3_0 * y * (-3.0 * xx + yy),
                    SH_C3_1 * x * y * z,
                    SH_C3_2 * y * (xx + yy - 4.0 * zz),
                    SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                    SH_C3_2 * x * (xx + yy - 4.0 * zz),
                    SH_C3_4 * z * (xx - yy),
                    SH_C3_0 * x * (-xx + 3.0 * yy)};
            default:
                return {};
            }
        }

        [[nodiscard]] bool solve_linear_system(std::vector<double> a, std::vector<double>& b, const int n, const int rhs_cols) {
            for (int col = 0; col < n; ++col) {
                int pivot_row = col;
                double pivot_abs = std::abs(a[col * n + col]);
                for (int row = col + 1; row < n; ++row) {
                    const double candidate = std::abs(a[row * n + col]);
                    if (candidate > pivot_abs) {
                        pivot_abs = candidate;
                        pivot_row = row;
                    }
                }
                if (pivot_abs < SH_SOLVE_EPS) {
                    return false;
                }

                if (pivot_row != col) {
                    for (int k = 0; k < n; ++k) {
                        std::swap(a[col * n + k], a[pivot_row * n + k]);
                    }
                    for (int k = 0; k < rhs_cols; ++k) {
                        std::swap(b[col * rhs_cols + k], b[pivot_row * rhs_cols + k]);
                    }
                }

                const double pivot = a[col * n + col];
                for (int k = col; k < n; ++k) {
                    a[col * n + k] /= pivot;
                }
                for (int k = 0; k < rhs_cols; ++k) {
                    b[col * rhs_cols + k] /= pivot;
                }

                for (int row = 0; row < n; ++row) {
                    if (row == col) {
                        continue;
                    }
                    const double factor = a[row * n + col];
                    if (std::abs(factor) < SH_SOLVE_EPS) {
                        continue;
                    }
                    for (int k = col; k < n; ++k) {
                        a[row * n + k] -= factor * a[col * n + k];
                    }
                    for (int k = 0; k < rhs_cols; ++k) {
                        b[row * rhs_cols + k] -= factor * b[col * rhs_cols + k];
                    }
                }
            }
            return true;
        }

        [[nodiscard]] std::optional<std::vector<float>> compute_sh_coeff_rotation_matrix(
            const glm::mat3& rotation_local_to_world,
            const int band,
            const bool mix_bands = false) {
            if (band < 1 || band > 3) {
                return std::nullopt;
            }

            const int basis_count = mix_bands ? (band + 1) * (band + 1) : 2 * band + 1;
            const auto sample_dirs = fibonacci_sphere_dirs(SH_FIT_SAMPLE_COUNT);

            const glm::dmat3 rot(rotation_local_to_world);
            const glm::dmat3 direction_pull = mix_bands ? glm::transpose(rot) : glm::inverse(rot);
            const auto evaluate_basis = [band, mix_bands](const glm::dvec3& dir) {
                if (!mix_bands)
                    return eval_sh_band_basis(band, dir);
                std::vector<double> result;
                for (int degree = 0; degree <= band; ++degree) {
                    const auto part = eval_sh_band_basis(degree, dir);
                    result.insert(result.end(), part.begin(), part.end());
                }
                return result;
            };

            std::vector<double> wtw(static_cast<size_t>(basis_count * basis_count), 0.0);
            std::vector<double> wtl(static_cast<size_t>(basis_count * basis_count), 0.0);

            for (const auto& world_dir : sample_dirs) {
                const glm::dvec3 pulled = direction_pull * world_dir;
                const glm::dvec3 local_dir = mix_bands ? pulled : glm::normalize(pulled);
                const std::vector<double> basis_world = evaluate_basis(world_dir);
                const std::vector<double> basis_local = evaluate_basis(local_dir);

                for (int r = 0; r < basis_count; ++r) {
                    for (int c = 0; c < basis_count; ++c) {
                        wtw[r * basis_count + c] += basis_world[r] * basis_world[c];
                        wtl[r * basis_count + c] += basis_world[r] * basis_local[c];
                    }
                }
            }

            std::vector<double> rhs = wtl; // Solves for K^T in W * K^T = L
            if (!solve_linear_system(std::move(wtw), rhs, basis_count, basis_count)) {
                return std::nullopt;
            }

            // Coefficient row-vectors transform as c' = c * K, where K = (K^T)^T.
            std::vector<float> coeff_matrix(static_cast<size_t>(basis_count * basis_count), 0.0f);
            for (int r = 0; r < basis_count; ++r) {
                for (int c = 0; c < basis_count; ++c) {
                    coeff_matrix[r * basis_count + c] = static_cast<float>(rhs[c * basis_count + r]);
                }
            }
            return coeff_matrix;
        }

        [[nodiscard]] bool rotate_sh_coefficients(SplatData& splat_data, const glm::mat3& rotation_local_to_world) {
            if (!splat_data.shN().is_valid() || splat_data.get_max_sh_degree() <= 0) {
                return true;
            }

            // shN is stored swizzled. Materialise the canonical [N, K, 3] view, rotate band
            // coefficients on it, then reswizzle.
            Tensor shN_canon = splat_data.shN_canonical();
            const int available_coeffs = shN_canon.ndim() >= 2 ? static_cast<int>(shN_canon.size(1)) : 0;
            if (available_coeffs <= 0) {
                return true;
            }

            if (splat_data.get_max_sh_degree() > 3) {
                return false;
            }

            const int max_band = std::min(3, splat_data.get_max_sh_degree());
            const auto device = shN_canon.device();

            const bool orthogonal = std::abs(glm::dot(rotation_local_to_world[0], rotation_local_to_world[1])) <= 1e-6f &&
                                    std::abs(glm::dot(rotation_local_to_world[0], rotation_local_to_world[2])) <= 1e-6f &&
                                    std::abs(glm::dot(rotation_local_to_world[1], rotation_local_to_world[2])) <= 1e-6f;
            if (!orthogonal) {
                // Native rendering does not normalize the pulled direction.
                // Its polynomial remains in bands 0..degree, but shear mixes
                // those bands, including DC. A per-band rotation cannot match.
                const auto matrix = compute_sh_coeff_rotation_matrix(rotation_local_to_world, max_band, true);
                if (!matrix)
                    return false;
                const size_t count = (max_band + 1) * (max_band + 1);
                const auto coefficients = Tensor::cat({splat_data.sh0_raw(), shN_canon}, 1);
                const auto operator_tensor = Tensor::from_vector(*matrix, {count, count}, device);
                const auto transformed = coefficients.permute({2, 0, 1}).matmul(operator_tensor).permute({1, 2, 0});
                splat_data.sh0_raw() = transformed.slice(1, 0, 1).contiguous();
                splat_data.shN_set_from_canonical(transformed.slice(1, 1, count).contiguous(), splat_data.means().capacity());
                return true;
            }

            for (int band = 1; band <= max_band; ++band) {
                const int coeff_count = 2 * band + 1;
                const int offset = sh_band_offset_in_rest(band);
                if (offset + coeff_count > available_coeffs) {
                    break;
                }

                const auto coeff_matrix = compute_sh_coeff_rotation_matrix(rotation_local_to_world, band);
                if (!coeff_matrix.has_value()) {
                    return false;
                }

                const Tensor coeff_matrix_tensor = Tensor::from_vector(
                    coeff_matrix.value(),
                    TensorShape({static_cast<size_t>(coeff_count), static_cast<size_t>(coeff_count)}),
                    device);

                const Tensor band_coeffs = shN_canon.slice(1, offset, offset + coeff_count).contiguous();
                // band_coeffs: [N, coeff_count, 3] → permute to [3, N, coeff_count]
                // matmul broadcasts coeff_matrix [cc, cc] across batch dim 3
                const Tensor channels_first = band_coeffs.permute({2, 0, 1});
                const Tensor rotated = channels_first.matmul(coeff_matrix_tensor);
                const Tensor rotated_band = rotated.permute({1, 2, 0});
                shN_canon.slice(1, offset, offset + coeff_count).copy_from(rotated_band);
            }

            splat_data.shN_set_from_canonical(shN_canon, splat_data.means().capacity());
            return true;
        }

    } // namespace

    // Parent and child transforms are composed in float32. Allow the resulting
    // rounding error for temporal motion while keeping the static affine cutoff.
    constexpr float TEMPORAL_SIMILARITY_TOLERANCE = 1e-5f;

    static bool decompose_similarity(const glm::mat4& transform_matrix, glm::mat3& rot_mat,
                                     glm::vec3& scale, const float tolerance) {
        rot_mat = glm::mat3(transform_matrix);
        for (int i = 0; i < 3; ++i) {
            scale[i] = glm::length(rot_mat[i]);
            if (scale[i] > 0.0f) {
                rot_mat[i] /= scale[i];
            }
        }

        const float largest_scale = std::max({scale.x, scale.y, scale.z});
        return largest_scale > 0.0f && glm::determinant(rot_mat) > 0.0f &&
               std::abs(scale.x - scale.y) <= tolerance * largest_scale &&
               std::abs(scale.x - scale.z) <= tolerance * largest_scale &&
               std::abs(glm::dot(rot_mat[0], rot_mat[1])) <= tolerance &&
               std::abs(glm::dot(rot_mat[0], rot_mat[2])) <= tolerance &&
               std::abs(glm::dot(rot_mat[1], rot_mat[2])) <= tolerance;
    }

    bool supports_temporal_splat_transform(const glm::mat4& transform_matrix) {
        glm::mat3 rotation;
        glm::vec3 scale;
        return decompose_similarity(transform_matrix, rotation, scale, TEMPORAL_SIMILARITY_TOLERANCE);
    }

    SplatData& transform(SplatData& splat_data, const glm::mat4& transform_matrix) {
        LOG_TIMER("transform");

        if (!splat_data._means.is_valid() || splat_data._means.size(0) == 0) {
            LOG_WARN("Cannot transform invalid or empty SplatData");
            return splat_data;
        }

        const int num_points = splat_data._means.size(0);
        auto device = splat_data._means.device();

        // GLM uses column-major storage: mat[col][row], so mat[3] is the translation column.
        // Our tensor MM expects row-major, so we transpose during construction.
        // Final transform: M * p^T where p is [N,4] homogeneous points.
        const std::vector<float> transform_data = {
            transform_matrix[0][0], transform_matrix[1][0], transform_matrix[2][0], transform_matrix[3][0],
            transform_matrix[0][1], transform_matrix[1][1], transform_matrix[2][1], transform_matrix[3][1],
            transform_matrix[0][2], transform_matrix[1][2], transform_matrix[2][2], transform_matrix[3][2],
            transform_matrix[0][3], transform_matrix[1][3], transform_matrix[2][3], transform_matrix[3][3]};

        const auto transform_tensor = Tensor::from_vector(transform_data, TensorShape({4, 4}), device);
        const auto ones = Tensor::ones({static_cast<size_t>(num_points), 1}, device);
        const auto means_homo = splat_data._means.cat(ones, 1);
        const auto transformed_means = transform_tensor.mm(means_homo.t()).t();

        glm::mat3 rot_mat;
        glm::vec3 scale;
        const float tolerance = splat_data.has_temporal_motion() ? TEMPORAL_SIMILARITY_TOLERANCE : 1e-6f;
        const bool similarity = decompose_similarity(transform_matrix, rot_mat, scale, tolerance);
        const glm::quat rotation_quat = glm::quat_cast(rot_mat);
        const bool has_rotation = has_significant_rotation(rotation_quat);

        std::shared_ptr<std::vector<TemporalSplatRow>> transformed_motion;
        if (splat_data.has_temporal_motion() && transform_matrix != glm::mat4(1.0f)) {
            if (!similarity)
                throw std::invalid_argument("Applying a non-uniform or reflected transform to temporal splats is unsupported");
            const glm::dmat3 rotation(rot_mat);
            const glm::dmat3 linear(transform_matrix);
            const glm::dvec3 translation(transform_matrix[3]);
            transformed_motion = std::make_shared<std::vector<TemporalSplatRow>>(splat_data.size());
            for (size_t i = 0; i < transformed_motion->size(); ++i) {
                auto& row = (*transformed_motion)[i];
                row = (*splat_data.temporal_rows)[i];
                const auto vector = [&row](const size_t offset) {
                    return glm::dvec3(row[offset], row[offset + 1], row[offset + 2]);
                };
                const auto set_vector = [&row](const size_t offset, const glm::dvec3& value) {
                    row[offset] = value.x;
                    row[offset + 1] = value.y;
                    row[offset + 2] = value.z;
                };
                set_vector(3, linear * vector(3) + translation);
                for (size_t offset = 6; offset < row.size(); offset += 6) {
                    set_vector(offset, rotation * vector(offset));
                    if (row[2] != axial_quartic_motion_tag)
                        set_vector(offset + 3, linear * vector(offset + 3));
                }
                if (row[2] == axial_quartic_motion_tag) {
                    const auto scale = glm::length(linear[0]);
                    for (const auto offset : axial_quartic_slots)
                        row[offset] *= scale;
                }
            }
        }
        splat_data._means = transformed_means.slice(1, 0, 3).contiguous();

        if (!similarity) {
            // Preserve the full affine covariance instead of averaging node
            // scale. Work from the original quaternion and log scales.
            splat_transform::LinearTransform linear;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    linear.rows[3 * i + j] = transform_matrix[j][i];
            auto scales = splat_data._scaling.contiguous();
            auto rotations = splat_data._rotation.contiguous();
            auto out_scales = Tensor::empty(scales.shape(), device, DataType::Float32);
            auto out_rotations = Tensor::empty(rotations.shape(), device, DataType::Float32);
            if (device == Device::CUDA) {
                const auto stream = scales.stream();
                scales.sync_to_stream(stream);
                rotations.sync_to_stream(stream);
                out_scales.set_stream(stream);
                out_rotations.set_stream(stream);
                cuda::transform_splat_geometry(linear, scales.ptr<float>(), rotations.ptr<float>(),
                                               out_scales.ptr<float>(), out_rotations.ptr<float>(), num_points, stream);
                out_scales.record_stream(stream);
                out_rotations.record_stream(stream);
            } else {
                for (int i = 0; i < num_points; ++i)
                    splat_transform::affine_geometry(linear, scales.ptr<float>() + 3 * i, rotations.ptr<float>() + 4 * i,
                                                     out_scales.ptr<float>() + 3 * i, out_rotations.ptr<float>() + 4 * i);
            }
            splat_data._scaling = std::move(out_scales);
            splat_data._rotation = std::move(out_rotations);
        }

        // 3. Transform rotations (quaternions) and SH orientation if there's rotation
        if (has_rotation) {
            if (similarity) {
                std::vector<float> rot_data = {rotation_quat.w, rotation_quat.x, rotation_quat.y, rotation_quat.z};
                auto rot_tensor = Tensor::from_vector(rot_data, TensorShape({4}), device);

                auto q = splat_data._rotation;
                std::vector<int> expand_shape = {num_points, 4};
                auto q_rot = rot_tensor.unsqueeze(0).expand(std::span<const int>(expand_shape));

                auto w1 = q_rot.slice(1, 0, 1).squeeze(1);
                auto x1 = q_rot.slice(1, 1, 2).squeeze(1);
                auto y1 = q_rot.slice(1, 2, 3).squeeze(1);
                auto z1 = q_rot.slice(1, 3, 4).squeeze(1);

                auto w2 = q.slice(1, 0, 1).squeeze(1);
                auto x2 = q.slice(1, 1, 2).squeeze(1);
                auto y2 = q.slice(1, 2, 3).squeeze(1);
                auto z2 = q.slice(1, 3, 4).squeeze(1);

                auto w_new = w1.mul(w2).sub(x1.mul(x2)).sub(y1.mul(y2)).sub(z1.mul(z2));
                auto x_new = w1.mul(x2).add(x1.mul(w2)).add(y1.mul(z2)).sub(z1.mul(y2));
                auto y_new = w1.mul(y2).sub(x1.mul(z2)).add(y1.mul(w2)).add(z1.mul(x2));
                auto z_new = w1.mul(z2).add(x1.mul(y2)).sub(y1.mul(x2)).add(z1.mul(w2));

                std::vector<Tensor> components = {
                    w_new.unsqueeze(1),
                    x_new.unsqueeze(1),
                    y_new.unsqueeze(1),
                    z_new.unsqueeze(1)};
                splat_data._rotation = Tensor::cat(components, 1);
            }
        }

        // Match extract_rotation_rows: a degenerate node axis skips the SH
        // direction pull. Compare the matrix itself, not quat_cast(shear).
        bool changes_sh = false;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                changes_sh |= std::abs(rot_mat[i][j] - (i == j ? 1.0f : 0.0f)) > ROTATION_EPS;
        if (changes_sh && scale.x > 1e-8f && scale.y > 1e-8f && scale.z > 1e-8f &&
            !rotate_sh_coefficients(splat_data, rot_mat)) {
            throw std::runtime_error("SH transformation is only supported up to degree 3.");
        }

        // 4. Transform scaling
        if (similarity && (std::abs(scale.x - 1.0f) > 1e-6f ||
                           std::abs(scale.y - 1.0f) > 1e-6f ||
                           std::abs(scale.z - 1.0f) > 1e-6f)) {

            float avg_scale = (scale.x + scale.y + scale.z) / 3.0f;
            splat_data._scaling = splat_data._scaling.add(std::log(avg_scale));
        }

        // 5. Update scene scale
        Tensor scene_center = splat_data._means.mean({0}, false);
        Tensor dists = splat_data._means.sub(scene_center).norm(2.0f, {1}, false);
        auto sorted_dists = dists.sort(0, false);
        float new_scene_scale = sorted_dists.first[num_points / 2].item();

        if (std::abs(new_scene_scale - splat_data._scene_scale) > splat_data._scene_scale * 0.1f) {
            splat_data._scene_scale = new_scene_scale;
        }

        if (transformed_motion) {
            splat_data.temporal_rows = std::move(transformed_motion);
        }
        LOG_DEBUG("Transformed {} gaussians", num_points);
        return splat_data;
    }

    Tensor compute_cropbox_mask(const Tensor& means,
                                const glm::vec3& crop_min,
                                const glm::vec3& crop_max,
                                const glm::mat4& points_to_cropbox) {
        LFS_ASSERT_MSG(means.is_valid(), "crop box means must be valid");
        LFS_ASSERT_MSG(means.dtype() == DataType::Float32, "crop box means must be Float32");
        LFS_ASSERT_MSG(means.ndim() == 2, "crop box means must be a 2D tensor");
        LFS_ASSERT_MSG(means.size(1) >= 3, "crop box means must have at least three columns");

        const auto rotation = Tensor::from_vector(
            {points_to_cropbox[0][0], points_to_cropbox[1][0], points_to_cropbox[2][0],
             points_to_cropbox[0][1], points_to_cropbox[1][1], points_to_cropbox[2][1],
             points_to_cropbox[0][2], points_to_cropbox[1][2], points_to_cropbox[2][2]},
            {3, 3},
            means.device());
        const auto translation = Tensor::from_vector(
            {points_to_cropbox[3][0], points_to_cropbox[3][1], points_to_cropbox[3][2]},
            {1, 3},
            means.device());

        const auto xyz_means = means.slice(1, 0, 3);
        const auto local_points = xyz_means.mm(rotation.t()).add(translation);

        auto bbox_min_tensor = Tensor::from_vector(
            {crop_min.x, crop_min.y, crop_min.z}, {3}, means.device());
        auto bbox_max_tensor = Tensor::from_vector(
            {crop_max.x, crop_max.y, crop_max.z}, {3}, means.device());

        auto inside_min = local_points.ge(bbox_min_tensor.unsqueeze(0));
        auto inside_max = local_points.le(bbox_max_tensor.unsqueeze(0));

        auto inside_both = inside_min && inside_max;
        std::vector<int> reduce_dims = {1};
        return inside_both.all(std::span<const int>(reduce_dims), false);
    }

    Tensor compute_crop_polygon_mask(const Tensor& means,
                                     const std::span<const glm::vec2> vertices,
                                     const float half_depth,
                                     const glm::mat4& points_to_polygon) {
        LFS_ASSERT_MSG(means.is_valid(), "crop polygon means must be valid");
        LFS_ASSERT_MSG(means.dtype() == DataType::Float32, "crop polygon means must be Float32");
        LFS_ASSERT_MSG(means.ndim() == 2, "crop polygon means must be a 2D tensor");
        LFS_ASSERT_MSG(means.size(1) >= 3, "crop polygon means must have at least three columns");
        LFS_ASSERT_MSG(crop_polygon::isValidOutline(vertices) && crop_polygon::isValidHalfDepth(half_depth),
                       "crop polygon outline and depth must be valid");

        const size_t num_points = static_cast<size_t>(means.size(0));
        const auto device = means.device();
        const auto rotation = Tensor::from_vector(
            {points_to_polygon[0][0], points_to_polygon[1][0], points_to_polygon[2][0],
             points_to_polygon[0][1], points_to_polygon[1][1], points_to_polygon[2][1],
             points_to_polygon[0][2], points_to_polygon[1][2], points_to_polygon[2][2]},
            {3, 3},
            device);
        const auto translation = Tensor::from_vector(
            {points_to_polygon[3][0], points_to_polygon[3][1], points_to_polygon[3][2]},
            {1, 3},
            device);
        const auto local_pos = means.slice(1, 0, 3).mm(rotation.t()).add(translation);
        const auto x = local_pos.slice(1, 0, 1).squeeze(1);
        const auto y = local_pos.slice(1, 1, 2).squeeze(1);
        const auto z = local_pos.slice(1, 2, 3).squeeze(1);

        // Even-odd rule, vectorised over points with one pass per edge.
        auto crossings = Tensor::zeros({num_points}, device, DataType::Bool);
        for (size_t i = 0, j = vertices.size() - 1; i < vertices.size(); j = i++) {
            const glm::vec2 a = vertices[i];
            const glm::vec2 b = vertices[j];
            if (a.y == b.y)
                continue; // A horizontal edge never straddles a scanline.
            const float slope = (b.x - a.x) / (b.y - a.y);
            const auto straddles = (y < a.y).logical_xor(y < b.y);
            crossings = crossings.logical_xor(straddles.logical_and(x < (y - a.y) * slope + a.x));
        }

        return (z <= half_depth).logical_and(z >= -half_depth).logical_and(crossings);
    }

    static Tensor compute_cropbox_mask(const Tensor& means,
                                       const lfs::geometry::BoundingBox& bounding_box) {
        const glm::mat4 points_to_cropbox = bounding_box.hasFullTransform()
                                                ? bounding_box.getworld2BBoxMat4()
                                                : bounding_box.getworld2BBox().toMat4();
        return compute_cropbox_mask(
            means,
            bounding_box.getMinBounds(),
            bounding_box.getMaxBounds(),
            points_to_cropbox);
    }

    SplatData crop_by_cropbox(const SplatData& splat_data,
                              const lfs::geometry::BoundingBox& bounding_box,
                              const bool inverse) {
        LOG_TIMER("crop_by_cropbox");

        if (!splat_data._means.is_valid() || splat_data._means.size(0) == 0) {
            LOG_WARN("Cannot crop invalid or empty SplatData");
            return SplatData();
        }

        const int num_points = splat_data._means.size(0);

        auto inside_mask = compute_cropbox_mask(splat_data._means, bounding_box);

        // Invert mask if inverse mode
        auto selection_mask = inverse ? inside_mask.logical_not() : inside_mask;
        auto indices = selection_mask.nonzero();
        if (indices.ndim() == 2) {
            indices = indices.squeeze(1);
        }
        const size_t points_selected = static_cast<size_t>(indices.numel());

        if (points_selected == 0) {
            LOG_WARN("No points selected, returning empty SplatData");
            return SplatData();
        }

        auto cropped_means = splat_data._means.index_select(0, indices).contiguous();
        auto cropped_sh0 = splat_data._sh0.index_select(0, indices).contiguous();
        Tensor cropped_shN;
        const size_t layout_rest = splat_data.max_sh_coeffs_rest();
        const bool use_canonical_shN =
            splat_data._shN.is_valid() && splat_data._shN.numel() > 0 && layout_rest > 0 &&
            (splat_data._shN.dtype() != DataType::Float32 || splat_data.shN_value_quantized() ||
             splat_data.shN_ieee_f16());
        if (use_canonical_shN) {
            // q16 / IEEE-f16: dequant to [N,K,3] then index_select (no ptr<float> on codes).
            Tensor canon = splat_data.shN_canonical();
            if (canon.device() != splat_data._means.device()) {
                canon = canon.to(splat_data._means.device());
            }
            auto indices_for_select = indices;
            if (indices_for_select.dtype() != DataType::Int32 &&
                indices_for_select.dtype() != DataType::Int64) {
                indices_for_select = indices_for_select.to(DataType::Int32);
            }
            cropped_shN = canon.index_select(0, indices_for_select).contiguous();
        } else if (splat_data._shN.is_valid() && splat_data._shN.numel() > 0 && layout_rest > 0) {
            cropped_shN = Tensor::empty({static_cast<size_t>(points_selected), layout_rest, 3},
                                        splat_data._shN.device());
            if (indices.dtype() == DataType::Int64) {
                const cudaStream_t stream =
                    prepare_inputs_for_stream({&splat_data._shN, &indices}, cropped_shN.stream());
                shN_swizzled_gather_to_linear_i64(
                    splat_data._shN.ptr<float>(),
                    indices.ptr<int64_t>(),
                    cropped_shN.ptr<float>(),
                    static_cast<size_t>(points_selected),
                    static_cast<uint32_t>(layout_rest),
                    static_cast<uint32_t>(layout_rest),
                    stream);
            } else {
                auto indices_i32 = indices.dtype() == DataType::Int32
                                       ? indices
                                       : indices.to(DataType::Int32);
                const cudaStream_t stream =
                    prepare_inputs_for_stream({&splat_data._shN, &indices_i32}, cropped_shN.stream());
                shN_swizzled_gather_to_linear(
                    splat_data._shN.ptr<float>(),
                    indices_i32.ptr<int>(),
                    cropped_shN.ptr<float>(),
                    static_cast<size_t>(points_selected),
                    static_cast<uint32_t>(layout_rest),
                    static_cast<uint32_t>(layout_rest),
                    stream);
            }
        }
        auto cropped_scaling = splat_data._scaling.index_select(0, indices).contiguous();
        auto cropped_rotation = splat_data._rotation.index_select(0, indices).contiguous();
        auto cropped_opacity = splat_data._opacity.index_select(0, indices).contiguous();

        Tensor scene_center = cropped_means.mean({0}, false);
        Tensor dists = cropped_means.sub(scene_center).norm(2.0f, {1}, false);

        float new_scene_scale = splat_data._scene_scale;
        if (points_selected > 1) {
            auto sorted_dists = dists.sort(0, false);
            new_scene_scale = sorted_dists.first[points_selected / 2].item();
        }

        SplatData cropped_splat(
            splat_data._max_sh_degree,
            std::move(cropped_means),
            std::move(cropped_sh0),
            std::move(cropped_shN),
            std::move(cropped_scaling),
            std::move(cropped_rotation),
            std::move(cropped_opacity),
            new_scene_scale);

        cropped_splat.set_active_sh_degree(splat_data._active_sh_degree);
        cropped_splat.set_antialiased(splat_data._antialiased);
        if (splat_data.has_temporal_motion())
            cropped_splat.copy_temporal_rows_from(splat_data, indices.to(DataType::Int32).to_vector_int());
        else if (splat_data.temporal_time_range)
            cropped_splat.temporal_time_range = splat_data.temporal_time_range;

        if (splat_data._densification_info.is_valid() && splat_data._densification_info.size(0) == num_points) {
            cropped_splat._densification_info =
                splat_data._densification_info.index_select(0, indices).contiguous();
        }
        if (splat_data._max_screen_share.is_valid() &&
            splat_data._max_screen_share.ndim() == 1 &&
            splat_data._max_screen_share.size(0) == num_points) {
            cropped_splat._max_screen_share =
                splat_data._max_screen_share.index_select(0, indices).contiguous();
        }

        (void)cropped_splat.apply_shN_value_quant();

        LOG_DEBUG("Cropped SplatData: {} -> {} points (inverse={})", num_points, points_selected, inverse);
        return cropped_splat;
    }

    Tensor soft_crop_by_cropbox(SplatData& splat_data,
                                const lfs::geometry::BoundingBox& bounding_box,
                                const bool inverse) {
        LOG_TIMER("soft_crop_by_cropbox");

        const auto& means = splat_data.means();
        if (!means.is_valid() || means.size(0) == 0) {
            return Tensor();
        }

        const auto inside_mask = compute_cropbox_mask(means, bounding_box);
        const auto delete_mask = inverse ? inside_mask : inside_mask.logical_not();
        const int points_to_delete = delete_mask.sum_scalar();

        if (points_to_delete == 0) {
            return Tensor();
        }

        return splat_data.soft_delete(delete_mask);
    }

    Tensor soft_crop_by_ellipsoid(SplatData& splat_data,
                                  const glm::mat4& transform,
                                  const glm::vec3& radii,
                                  const bool inverse) {
        LOG_TIMER("soft_crop_by_ellipsoid");

        const auto& means = splat_data.means();
        if (!means.is_valid() || means.size(0) == 0) {
            return Tensor();
        }

        const size_t num_points = static_cast<size_t>(means.size(0));
        const auto device = means.device();

        // Build transformation tensor (GLM column-major to row-major)
        const auto transform_tensor = Tensor::from_vector(
            {transform[0][0], transform[1][0], transform[2][0], transform[3][0],
             transform[0][1], transform[1][1], transform[2][1], transform[3][1],
             transform[0][2], transform[1][2], transform[2][2], transform[3][2],
             transform[0][3], transform[1][3], transform[2][3], transform[3][3]},
            {4, 4}, device);

        // Transform to ellipsoid local space
        const auto ones = Tensor::ones({num_points, 1}, device);
        const auto local_pos = transform_tensor.mm(means.cat(ones, 1).t()).t();

        // Compute normalized distances: (x/rx)^2 + (y/ry)^2 + (z/rz)^2
        const auto x = local_pos.slice(1, 0, 1).squeeze(1) / radii.x;
        const auto y = local_pos.slice(1, 1, 2).squeeze(1) / radii.y;
        const auto z = local_pos.slice(1, 2, 3).squeeze(1) / radii.z;

        const auto dist_sq = x * x + y * y + z * z;
        const auto inside_mask = dist_sq <= 1.0f;
        const auto delete_mask = inverse ? inside_mask : inside_mask.logical_not();
        const int points_to_delete = delete_mask.sum_scalar();

        if (points_to_delete == 0) {
            return Tensor();
        }

        return splat_data.soft_delete(delete_mask);
    }

    Tensor soft_crop_by_polygon(SplatData& splat_data,
                                const glm::mat4& world_to_local,
                                const CropPolygonData& polygon) {
        LOG_TIMER("soft_crop_by_polygon");

        const auto& means = splat_data.means();
        if (!means.is_valid() || means.size(0) == 0 ||
            !crop_polygon::isValidOutline(polygon.vertices) ||
            !crop_polygon::isValidHalfDepth(polygon.half_depth)) {
            return Tensor();
        }

        const auto inside_mask = compute_crop_polygon_mask(means, polygon.vertices, polygon.half_depth, world_to_local);
        const auto delete_mask = polygon.inverse ? inside_mask : inside_mask.logical_not();
        const int points_to_delete = delete_mask.sum_scalar();

        if (points_to_delete == 0) {
            return Tensor();
        }

        return splat_data.soft_delete(delete_mask);
    }

    std::optional<NoiseInfillRange> find_noise_infill(const SplatData& model) {
        for (const auto& range : model.frozen_ranges()) {
            if (range.start != 0 || range.count == 0)
                continue;
            const float opacity = model.opacity_raw().slice(0, 0, 1).item<float>();
            if (opacity == kHiddenOpacity || opacity == kShownNoiseOpacity)
                return NoiseInfillRange{range.count, opacity == kHiddenOpacity};
        }
        return std::nullopt;
    }

    std::size_t noise_infill_rows(const SplatData& model) {
        const auto noise = find_noise_infill(model);
        return noise ? noise->count : 0;
    }

    std::optional<SplatData> without_noise_infill(const SplatData& model) {
        const std::size_t noise_rows = noise_infill_rows(model);
        if (noise_rows == 0)
            return std::nullopt;
        const auto rows = static_cast<std::size_t>(model.size());
        assert(noise_rows <= rows);
        std::vector<bool> keep(rows, true);
        std::fill_n(keep.begin(), noise_rows, false);
        auto keep_mask = Tensor::from_vector(keep, TensorShape({rows}), model.means().device());
        if (model.deleted_mask_matches_size())
            keep_mask = keep_mask.logical_and(model.deleted().logical_not());
        return extract_by_mask(model, keep_mask);
    }

    void random_choose(SplatData& splat_data, int num_required_splat, int seed) {
        LOG_TIMER("random_choose");

        if (!splat_data._means.is_valid() || splat_data._means.size(0) == 0) {
            LOG_WARN("Cannot choose from invalid or empty SplatData");
            return;
        }

        const int num_points = splat_data._means.size(0);

        if (num_required_splat <= 0) {
            LOG_WARN("num_splat must be positive, got {}", num_required_splat);
            return;
        }

        if (num_required_splat >= num_points) {
            LOG_DEBUG("num_splat ({}) >= total points ({}), keeping all data",
                      num_required_splat, num_points);
            return;
        }

        LOG_DEBUG("Randomly selecting {} points from {} total points (seed: {})",
                  num_required_splat, num_points, seed);
        const size_t old_capacity = splat_data._means.is_valid()
                                        ? splat_data._means.capacity()
                                        : static_cast<size_t>(num_points);

        std::vector<int> all_indices(num_points);
        std::iota(all_indices.begin(), all_indices.end(), 0);

        std::mt19937 rng(seed);
        std::shuffle(all_indices.begin(), all_indices.end(), rng);

        std::vector<unsigned char> old_frozen(static_cast<size_t>(num_points), 0);
        if (!splat_data._frozen_ranges.empty()) {
            for (const auto& range : splat_data._frozen_ranges) {
                if (range.count == 0 || range.start >= old_frozen.size()) {
                    continue;
                }
                const size_t end = range.count > old_frozen.size() - range.start
                                       ? old_frozen.size()
                                       : range.start + range.count;
                std::fill(old_frozen.begin() + static_cast<std::ptrdiff_t>(range.start),
                          old_frozen.begin() + static_cast<std::ptrdiff_t>(end),
                          1);
            }
        }
        const size_t frozen_total = std::count(old_frozen.begin(), old_frozen.end(), 1);

        std::vector<int> selected_indices;
        selected_indices.reserve(static_cast<size_t>(num_required_splat));
        if (splat_data._frozen_ranges.empty()) {
            selected_indices.assign(all_indices.begin(), all_indices.begin() + num_required_splat);
        } else {
            std::vector<int> trainable_indices;
            trainable_indices.reserve(all_indices.size());
            for (const int idx : all_indices) {
                if (old_frozen[static_cast<size_t>(idx)]) {
                    if (static_cast<int>(selected_indices.size()) < num_required_splat) {
                        selected_indices.push_back(idx);
                    }
                } else {
                    trainable_indices.push_back(idx);
                }
            }

            if (frozen_total > static_cast<size_t>(num_required_splat)) {
                LOG_WARN("random_choose kept only frozen rows because requested count {} is smaller than frozen count",
                         num_required_splat);
            }
            for (const int idx : trainable_indices) {
                if (static_cast<int>(selected_indices.size()) >= num_required_splat) {
                    break;
                }
                selected_indices.push_back(idx);
            }
            // In their order, so each frozen range stays whole and keeps its place among the others.
            std::ranges::sort(selected_indices);
        }

        auto indices_tensor = Tensor::from_vector(
            selected_indices,
            TensorShape({static_cast<size_t>(num_required_splat)}),
            splat_data._means.device());

        Tensor shN_selected_swizzled;
        Tensor shN_selected_canonical;
        const auto layout_rest = static_cast<uint32_t>(splat_data.max_sh_coeffs_rest());
        const bool q16_or_f16 =
            splat_data._shN.is_valid() && splat_data._shN.numel() > 0 && layout_rest > 0 &&
            (splat_data._shN.dtype() != DataType::Float32 || splat_data.shN_value_quantized() ||
             splat_data.shN_ieee_f16());
        if (q16_or_f16) {
            Tensor canon = splat_data.shN_canonical();
            if (canon.device() != splat_data._means.device()) {
                canon = canon.to(splat_data._means.device());
            }
            shN_selected_canonical = canon.index_select(0, indices_tensor).contiguous();
        } else if (splat_data._shN.is_valid() && splat_data._shN.numel() > 0 &&
                   layout_rest > 0) {
            shN_selected_swizzled = Tensor::zeros_direct(
                {sh_swizzled_float_count(static_cast<size_t>(num_required_splat), layout_rest)},
                sh_swizzled_float_count(static_cast<size_t>(num_required_splat), layout_rest),
                splat_data._shN.device());
            auto indices_i32 = indices_tensor.dtype() == DataType::Int32
                                   ? indices_tensor
                                   : indices_tensor.to(DataType::Int32);
            const cudaStream_t stream = prepare_inputs_for_stream(
                {&splat_data._shN, &indices_i32}, shN_selected_swizzled.stream());
            shN_swizzled_gather_self(
                splat_data._shN.ptr<float>(),
                shN_selected_swizzled.ptr<float>(),
                indices_i32.ptr<int>(),
                static_cast<size_t>(num_required_splat),
                0,
                layout_rest,
                stream);
        }

        splat_data._means = splat_data._means.index_select(0, indices_tensor).contiguous();
        splat_data._sh0 = splat_data._sh0.index_select(0, indices_tensor).contiguous();
        if (shN_selected_canonical.is_valid() && shN_selected_canonical.numel() > 0) {
            splat_data._shN_value_bounds = Tensor{};
            splat_data.shN_set_from_canonical(shN_selected_canonical,
                                              static_cast<size_t>(num_required_splat));
        } else if (shN_selected_swizzled.is_valid() && shN_selected_swizzled.numel() > 0) {
            splat_data._shN = std::move(shN_selected_swizzled);
        }
        (void)splat_data.apply_shN_value_quant();
        splat_data._scaling = splat_data._scaling.index_select(0, indices_tensor).contiguous();
        splat_data._rotation = splat_data._rotation.index_select(0, indices_tensor).contiguous();
        splat_data._opacity = splat_data._opacity.index_select(0, indices_tensor).contiguous();
        if (splat_data._tensor_allocator) {
            const size_t dest_cap = std::max(static_cast<size_t>(num_required_splat), old_capacity);
            const auto home = [&](Tensor& tensor, std::string_view name) {
                if (!tensor.is_valid()) {
                    return;
                }
                Tensor dest = splat_data.allocate_named_param(
                    tensor.shape(), dest_cap, tensor.dtype(), name);
                dest.copy_from(tensor);
                tensor = std::move(dest);
            };
            home(splat_data._means, "SplatData.means");
            home(splat_data._sh0, "SplatData.sh0");
            home(splat_data._scaling, "SplatData.scaling");
            home(splat_data._rotation, "SplatData.rotation");
            home(splat_data._opacity, "SplatData.opacity");
            if (!sh_value_quant::enabled() && splat_data._shN.is_valid() &&
                splat_data._shN.dtype() == DataType::Float32) {
                const auto rest = static_cast<uint32_t>(splat_data.max_sh_coeffs_rest());
                Tensor dest = splat_data.allocate_named_param(
                    splat_data._shN.shape(),
                    sh_swizzled_float_count(dest_cap, rest),
                    DataType::Float32,
                    "SplatData.shN");
                dest.copy_from(splat_data._shN);
                splat_data._shN = std::move(dest);
            }
        }
        if (!splat_data._frozen_ranges.empty()) {
            splat_data.remap_frozen_ranges_after_keep(
                static_cast<size_t>(num_points),
                selected_indices);
        }

        if (splat_data._densification_info.is_valid()) {
            if (splat_data._densification_info.ndim() == 1 &&
                splat_data._densification_info.size(0) == num_points) {
                splat_data._densification_info =
                    splat_data._densification_info.index_select(0, indices_tensor).contiguous();
            } else if (splat_data._densification_info.ndim() == 2 &&
                       splat_data._densification_info.size(1) == num_points) {
                splat_data._densification_info =
                    splat_data._densification_info.index_select(1, indices_tensor).contiguous();
            }
        }
        if (splat_data._max_screen_share.is_valid() &&
            splat_data._max_screen_share.ndim() == 1 &&
            splat_data._max_screen_share.size(0) == num_points) {
            splat_data._max_screen_share =
                splat_data._max_screen_share.index_select(0, indices_tensor).contiguous();
        }

        // keep deleted mask sized to the new N (or invalidate).
        if (splat_data.has_deleted_mask()) {
            if (static_cast<size_t>(splat_data.deleted().numel()) == static_cast<size_t>(num_points)) {
                Tensor gathered = splat_data.deleted()
                                      .index_select(0, indices_tensor)
                                      .contiguous();
                if (gathered.dtype() != DataType::Bool) {
                    gathered = gathered.to(DataType::Bool);
                }
                if (gathered.device() != Device::CUDA) {
                    gathered = gathered.cuda();
                }
                gathered.set_name("splat.deleted_mask");
                splat_data.deleted() = std::move(gathered);
                splat_data.refresh_deleted_count();
                splat_data.notify_deleted_mask_changed();
            } else {
                splat_data.reconcile_deleted_mask();
            }
        }

        Tensor scene_center = splat_data._means.mean({0}, false);
        Tensor dists = splat_data._means.sub(scene_center).norm(2.0f, {1}, false);

        float old_scene_scale = splat_data._scene_scale;
        if (num_required_splat > 1) {
            auto sorted_dists = dists.sort(0, false);
            splat_data._scene_scale = sorted_dists.first[num_required_splat / 2].item();
        }

        LOG_DEBUG("Successfully selected {} random splats in-place (scale: {:.4f} -> {:.4f})",
                  num_required_splat, old_scene_scale, splat_data._scene_scale);
    }

    bool compute_bounds(const SplatData& splat_data,
                        glm::vec3& min_bounds,
                        glm::vec3& max_bounds,
                        const float padding,
                        const bool use_percentile,
                        const BoundsBackend backend) {
        const auto& means = splat_data.means();
        if (!means.is_valid() || means.size(0) == 0) {
            return false;
        }

        const auto& deleted = splat_data.deleted();
        const bool masked = splat_data.has_deleted_mask();
        if (!use_percentile && means.device() == Device::CUDA && means.dtype() == DataType::Float32 &&
            means.is_contiguous() && (!masked || (deleted.is_contiguous() && deleted.numel() >= means.size(0)))) {
            // Reduce in place: an index list plus a gathered copy cost 20 bytes per
            // Gaussian, which a viewport pick cannot take from a training run at the
            // VRAM limit.
            const auto stream = means.stream();
            means.sync_to_stream(stream);
            if (masked)
                deleted.sync_to_stream(stream);
            auto scratch = Tensor::empty({6}, Device::CUDA, DataType::UInt32);
            scratch.set_stream(stream);
            float lo[3], hi[3];
            const bool found = cuda::splat_position_bounds(
                means.ptr<float>(), masked ? deleted.ptr<uint8_t>() : nullptr, static_cast<std::size_t>(means.size(0)),
                scratch.ptr<uint32_t>(), lo, hi, stream);
            scratch.record_stream(stream);
            if (!found)
                return false;
            for (int i = 0; i < 3; ++i) {
                min_bounds[i] = lo[i] - padding;
                max_bounds[i] = hi[i] + padding;
            }
            return true;
        }

        Tensor visible_means = means;
        Tensor deleted_mask = deleted;
        const bool prefer_host_cuda = use_host_percentile_cuda(backend);
        if (use_percentile && masked && (means.device() == Device::CPU || prefer_host_cuda)) {
            if (means.device() == Device::CUDA)
                visible_means = download_percentile_sample(means, 1, means.size(0));
            if (deleted_mask.device() == Device::CUDA)
                deleted_mask = deleted_mask.to_pageable_host();
            if (deleted_mask.ndim() == 1 && deleted_mask.numel() == static_cast<size_t>(means.size(0)) &&
                (deleted_mask.dtype() == DataType::Bool || deleted_mask.dtype() == DataType::UInt8)) {
                if (!deleted_mask.is_contiguous())
                    deleted_mask = deleted_mask.contiguous();
                return percentile_bounds(visible_means, min_bounds, max_bounds, padding, prefer_host_cuda,
                                         &deleted_mask);
            }
        }
        if (masked) {
            const auto visible_indices = deleted_mask.logical_not().nonzero().squeeze(1);
            if (visible_indices.size(0) == 0)
                return false;
            visible_means = visible_means.index_select(0, visible_indices);
        }

        if (visible_means.size(0) == 0) {
            return false;
        }

        const int64_t n = visible_means.size(0);

        if (use_percentile && (n > 100 || (prefer_host_cuda && (visible_means.device() == Device::CUDA || masked)))) {
            return percentile_bounds(visible_means, min_bounds, max_bounds, padding, prefer_host_cuda);
        } else {
            for (int i = 0; i < 3; ++i) {
                const auto col = visible_means.slice(1, i, i + 1).squeeze(1);
                min_bounds[i] = col.min().item() - padding;
                max_bounds[i] = col.max().item() + padding;
            }
        }

        return true;
    }

    bool compute_bounds(const SplatData& splat_data,
                        glm::vec3& min_bounds,
                        glm::vec3& max_bounds,
                        const float padding,
                        const bool use_percentile) {
        return compute_bounds(splat_data, min_bounds, max_bounds, padding, use_percentile, BoundsBackend::Auto);
    }

    bool compute_bounds(const PointCloud& point_cloud,
                        glm::vec3& min_bounds,
                        glm::vec3& max_bounds,
                        const float padding,
                        const bool use_percentile) {
        return compute_bounds(point_cloud, min_bounds, max_bounds, padding, use_percentile, BoundsBackend::Auto);
    }

    bool compute_bounds(const PointCloud& point_cloud,
                        glm::vec3& min_bounds,
                        glm::vec3& max_bounds,
                        const float padding,
                        const bool use_percentile,
                        const BoundsBackend backend) {
        const auto& means = point_cloud.means;
        if (!means.is_valid() || means.size(0) == 0) {
            return false;
        }

        const int64_t n = means.size(0);
        const bool prefer_host_cuda = use_host_percentile_cuda(backend);

        if (use_percentile && (n > 100 || (prefer_host_cuda && means.device() == Device::CUDA))) {
            return percentile_bounds(means, min_bounds, max_bounds, padding, prefer_host_cuda);
        }

        if (means.ndim() == 2 && means.size(1) == 3 && means.dtype() == DataType::Float32) {
            if (means.device() == Device::CUDA && means.is_contiguous()) {
                const auto stream = means.stream();
                means.sync_to_stream(stream);
                auto scratch = Tensor::empty({6}, Device::CUDA, DataType::UInt32);
                scratch.set_stream(stream);
                float lo[3], hi[3];
                const bool found = cuda::splat_position_bounds(
                    means.ptr<float>(), nullptr, static_cast<std::size_t>(n),
                    scratch.ptr<uint32_t>(), lo, hi, stream);
                scratch.record_stream(stream);
                if (!found)
                    return false;
                for (int i = 0; i < 3; ++i) {
                    min_bounds[i] = lo[i] - padding;
                    max_bounds[i] = hi[i] + padding;
                }
                return true;
            }
            if (means.device() == Device::CPU) {
                const Tensor contig = means.is_contiguous() ? means : means.contiguous();
                const float* const data = contig.ptr<float>();
                float lo_x = std::numeric_limits<float>::max();
                float lo_y = std::numeric_limits<float>::max();
                float lo_z = std::numeric_limits<float>::max();
                float hi_x = std::numeric_limits<float>::lowest();
                float hi_y = std::numeric_limits<float>::lowest();
                float hi_z = std::numeric_limits<float>::lowest();
#pragma omp parallel if (n >= 65536)
                {
                    float local_lo_x = std::numeric_limits<float>::max();
                    float local_lo_y = std::numeric_limits<float>::max();
                    float local_lo_z = std::numeric_limits<float>::max();
                    float local_hi_x = std::numeric_limits<float>::lowest();
                    float local_hi_y = std::numeric_limits<float>::lowest();
                    float local_hi_z = std::numeric_limits<float>::lowest();
#pragma omp for schedule(static)
                    for (int64_t i = 0; i < n; ++i) {
                        const float x = data[static_cast<size_t>(i) * 3 + 0];
                        const float y = data[static_cast<size_t>(i) * 3 + 1];
                        const float z = data[static_cast<size_t>(i) * 3 + 2];
                        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                            if (x < local_lo_x)
                                local_lo_x = x;
                            if (y < local_lo_y)
                                local_lo_y = y;
                            if (z < local_lo_z)
                                local_lo_z = z;
                            if (x > local_hi_x)
                                local_hi_x = x;
                            if (y > local_hi_y)
                                local_hi_y = y;
                            if (z > local_hi_z)
                                local_hi_z = z;
                        }
                    }
#pragma omp critical(lfs_point_cloud_bounds)
                    {
                        lo_x = std::min(lo_x, local_lo_x);
                        lo_y = std::min(lo_y, local_lo_y);
                        lo_z = std::min(lo_z, local_lo_z);
                        hi_x = std::max(hi_x, local_hi_x);
                        hi_y = std::max(hi_y, local_hi_y);
                        hi_z = std::max(hi_z, local_hi_z);
                    }
                }
                if (lo_x > hi_x)
                    return false;
                min_bounds = {lo_x - padding, lo_y - padding, lo_z - padding};
                max_bounds = {hi_x + padding, hi_y + padding, hi_z + padding};
                return true;
            }
        }

        for (int i = 0; i < 3; ++i) {
            const auto col = means.slice(1, i, i + 1).squeeze(1);
            min_bounds[i] = col.min().item() - padding;
            max_bounds[i] = col.max().item() + padding;
        }
        return true;
    }

    SplatData extract_by_mask(const SplatData& splat_data, const Tensor& mask) {
        if (!splat_data._means.is_valid() || splat_data._means.size(0) == 0) {
            return SplatData();
        }
        if (!mask.is_valid() || mask.size(0) != splat_data._means.size(0)) {
            return SplatData();
        }

        const auto selection_mask = mask.to(DataType::Bool);
        auto indices = selection_mask.nonzero();
        if (indices.ndim() == 2) {
            indices = indices.squeeze(1);
        }
        const size_t count = static_cast<size_t>(indices.numel());
        if (count == 0) {
            return SplatData();
        }

        Tensor shN_selected;
        const size_t layout_rest = splat_data.max_sh_coeffs_rest();
        const bool use_canonical_shN =
            splat_data._shN.is_valid() && splat_data._shN.numel() > 0 && layout_rest > 0 &&
            (splat_data._shN.device() == Device::CPU || splat_data._shN.dtype() != DataType::Float32 ||
             splat_data.shN_value_quantized() ||
             splat_data.shN_ieee_f16());
        if (use_canonical_shN) {
            Tensor canon = splat_data._shN.device() == Device::CPU
                               ? splat_data.shN_canonical_cpu()
                               : splat_data.shN_canonical();
            if (canon.device() != splat_data._means.device()) {
                canon = canon.to(splat_data._means.device());
            }
            auto indices_for_select = indices;
            if (indices_for_select.dtype() != DataType::Int32 &&
                indices_for_select.dtype() != DataType::Int64) {
                indices_for_select = indices_for_select.to(DataType::Int32);
            }
            shN_selected = canon.index_select(0, indices_for_select).contiguous();
        } else if (splat_data._shN.is_valid() && splat_data._shN.numel() > 0 && layout_rest > 0) {
            shN_selected = Tensor::empty({static_cast<size_t>(count), layout_rest, 3},
                                         splat_data._shN.device());
            if (indices.dtype() == DataType::Int64) {
                const cudaStream_t stream =
                    prepare_inputs_for_stream({&splat_data._shN, &indices}, shN_selected.stream());
                shN_swizzled_gather_to_linear_i64(
                    splat_data._shN.ptr<float>(),
                    indices.ptr<int64_t>(),
                    shN_selected.ptr<float>(),
                    static_cast<size_t>(count),
                    static_cast<uint32_t>(layout_rest),
                    static_cast<uint32_t>(layout_rest),
                    stream);
            } else {
                auto indices_i32 = indices.dtype() == DataType::Int32
                                       ? indices
                                       : indices.to(DataType::Int32);
                const cudaStream_t stream =
                    prepare_inputs_for_stream({&splat_data._shN, &indices_i32}, shN_selected.stream());
                shN_swizzled_gather_to_linear(
                    splat_data._shN.ptr<float>(),
                    indices_i32.ptr<int>(),
                    shN_selected.ptr<float>(),
                    static_cast<size_t>(count),
                    static_cast<uint32_t>(layout_rest),
                    static_cast<uint32_t>(layout_rest),
                    stream);
            }
        }

        SplatData result(
            splat_data._max_sh_degree,
            splat_data._means.index_select(0, indices).contiguous(),
            splat_data._sh0.index_select(0, indices).contiguous(),
            std::move(shN_selected),
            splat_data._scaling.index_select(0, indices).contiguous(),
            splat_data._rotation.index_select(0, indices).contiguous(),
            splat_data._opacity.index_select(0, indices).contiguous(),
            splat_data._scene_scale);
        result.set_active_sh_degree(splat_data._active_sh_degree);
        result.set_antialiased(splat_data._antialiased);
        if (splat_data.has_temporal_motion())
            result.copy_temporal_rows_from(splat_data, indices.to(DataType::Int32).to_vector_int());
        else if (splat_data.temporal_time_range)
            result.temporal_time_range = splat_data.temporal_time_range;

        // If the mask keeps every gaussian, preserve the LOD tree unchanged.
        if (count == static_cast<int>(splat_data.size()) && splat_data.lod_tree) {
            result.lod_tree = std::make_unique<lfs::core::SplatLodTree>(*splat_data.lod_tree);
        }

        (void)result.apply_shN_value_quant();
        return result;
    }

    lfs::Result<SplatData> extract_lod_leaves(const SplatData& splat_data) {
        LFS_ASSERT(splat_data.lod_tree && splat_data.lod_tree->has_tree());
        const SplatLodTree& tree = *splat_data.lod_tree;
        const size_t node_count = tree.total_nodes();
        if (splat_data.size() < node_count) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Core,
                .detail = std::format(
                    "only {} of {} LOD nodes are in memory; the full-detail splats stream from disk",
                    splat_data.size(), node_count),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        LFS_ASSERT(splat_data.size() == node_count);

        std::vector<bool> is_leaf(node_count);
        for (size_t i = 0; i < node_count; ++i) {
            is_leaf[i] = tree.child_count_at(i) == 0;
        }
        Tensor keep = Tensor::from_vector(is_leaf, {node_count}, splat_data.means_raw().device());
        if (splat_data.has_deleted_mask()) {
            keep = keep.logical_and(splat_data.deleted().logical_not());
        }

        SplatData leaves = extract_by_mask(splat_data, keep);
        leaves.lod_tree.reset();
        if (tree.lod_opacity_encoded && leaves.size() > 0) {
            leaves.opacity_raw() = leaves.opacity_raw().logit();
        }
        return leaves;
    }

    std::shared_ptr<SplatData> make_lod_leaf_view(const SplatData& splat_data) {
        LFS_ASSERT(splat_data.lod_tree && splat_data.lod_tree->has_tree());
        const SplatLodTree& tree = *splat_data.lod_tree;
        const size_t rows = splat_data.size();
        LFS_ASSERT(rows <= tree.total_nodes());

        auto view = std::make_shared<SplatData>(
            splat_data.get_max_sh_degree(),
            splat_data.means_raw(),
            splat_data.sh0_raw(),
            splat_data.shN_raw().is_valid() ? splat_data.shN_raw() : Tensor{},
            splat_data.scaling_raw(),
            splat_data.rotation_raw(),
            tree.lod_opacity_encoded ? splat_data.opacity_raw().logit() : splat_data.opacity_raw(),
            splat_data.get_scene_scale(),
            SplatData::ShNLayout::Swizzled);
        view->set_active_sh_degree(
            splat_data.get_active_sh_degree(),
            splat_data.shN_value_quantized() && splat_data.shN_value_bounds().is_valid()
                ? splat_data.shN_value_bounds()
                : Tensor{});
        view->set_antialiased(splat_data.is_antialiased());

        std::vector<bool> interior(rows);
        for (size_t i = 0; i < rows; ++i) {
            interior[i] = tree.child_count_at(i) != 0;
        }
        Tensor hidden = Tensor::from_vector(interior, {rows}, splat_data.means_raw().device());
        if (splat_data.has_deleted_mask()) {
            hidden = hidden.logical_or(splat_data.deleted());
        }
        view->deleted() = std::move(hidden);
        view->notify_deleted_mask_changed();
        view->refresh_deleted_count();
        return view;
    }

} // namespace lfs::core
