/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "colored_voxels_pass.hpp"
#include "core/checked_arithmetic.hpp"
#include "core/collision.hpp"
#include "core/host_metrics.hpp"
#include "core/splat_data.hpp"
#include "core/tensor_backend.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <format>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <thread>

namespace lfs::core {

    void preflightSurfaceMemory(size_t bytes) {
        const auto ram = host_metrics::sample();
        const size_t available = ram.ram_valid ? ram.system_total_bytes - ram.system_used_bytes : size_t(2) << 30;
        if (bytes > available - available / 4)
            throw collisionError("collision.memory", std::format("Schematic needs {} bytes, {} available. Crop or increase voxel size.", bytes, available), ErrorCode::ResourceExhausted);
    }

    voxel::Grid surfaceGrid(glm::vec3 low, glm::vec3 high, CollisionSettings settings, SurfaceOptions options) {
        low = glm::max(low, options.low);
        high = glm::min(high, options.high);
        settings.validate();
        auto extent = high - low;
        if (!(glm::all(glm::greaterThanEqual(extent, glm::vec3(0))) && std::isfinite(extent.x + extent.y + extent.z)))
            throw collisionError("collision.empty", "No finite surface support");
        float size = settings.auto_resolution ? std::max({extent.x / 360, extent.z / 360, extent.y / 380, 1e-6f}) : settings.voxel_size;
        auto origin = glm::floor(low / size) * size;
        auto dims = glm::floor((high - origin) / size) + 1.f;
        if (!glm::all(glm::greaterThanEqual(dims, glm::vec3(1))) || !glm::all(glm::lessThanEqual(dims, glm::vec3(32767))) ||
            double(dims.x) * dims.y * dims.z > max_schematic_cells)
            throw collisionError("collision.output_limit", "Surface grid exceeds schematic byte or coordinate limit. Increase voxel size or crop the model.", ErrorCode::ResourceExhausted);
        const voxel::Grid grid{origin, glm::ivec3(dims), size};
        preflightSurfaceMemory(grid.count() * (sizeof(glm::vec4) + sizeof(float) + schematicScratchPerCell(options)));
        return grid;
    }

    namespace voxel {
        namespace {
            float valueAt(const Tensor& sorted, const size_t index) {
                return sorted.slice(0, index, index + 1).item<float>();
            }

            ColoredVoxels voxelizeColorsHost(const SplatData& data, const CollisionSettings& settings, const glm::mat4& world,
                                             std::stop_token stop, const ProgressCallback& progress, const SurfaceOptions& options) {
                const size_t n = data.size();
                preflightSurfaceMemory(checked_product(n, sizeof(Surface) + 22 * sizeof(float), "Schematic surface buffers"));
                auto bounds_tensor = Tensor::empty({6, n}, Device::CPU);
                auto log_area = Tensor::empty({n}, Device::CPU);
                float* const bounds = bounds_tensor.ptr<float>();
                std::vector<Surface> surfaces(n);
                const auto each_surface = [n](const auto& body) {
                    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 4096), [&](const tbb::blocked_range<size_t>& range) {
                        for (size_t i = range.begin(); i != range.end(); ++i)
                            body(i);
                    });
                };
                {
                    const auto source = captureCollisionSource(data, world);
                    const auto input = [n](const Tensor& value, size_t channels) {
                        if (value.numel() != n * channels)
                            throw collisionError("collision.geometry_invalid", "Invalid surface tensor", ErrorCode::InvalidArgument);
                        return value.to(Device::CPU).contiguous();
                    };
                    const auto means = input(source.means, 3), scales = input(source.scales, 3), rotations = input(source.rotations, 4), opacity = input(source.opacity, 1);
                    const auto dc = input(data.sh0_raw().to(DataType::Float32), 3);
                    const auto deleted = source.deleted.is_valid() ? input(source.deleted, 1) : Tensor{};
                    const bool* const hidden = deleted.is_valid() ? deleted.ptr<bool>() : nullptr;
                    const float max_area = settings.max_gaussian_area > 0 ? settings.max_gaussian_area : INFINITY;
                    float* const areas = log_area.ptr<float>();
                    const auto* const p = means.ptr<float>();
                    const auto* const scale = scales.ptr<float>();
                    const auto* const rotation = rotations.ptr<float>();
                    const auto* const alpha = opacity.ptr<float>();
                    const auto* const color = dc.ptr<float>();
                    each_surface([&](const size_t i) {
                        const auto vec = [i](const float* v) { return glm::vec3(v[3 * i], v[3 * i + 1], v[3 * i + 2]); };
                        const auto* r = rotation + 4 * i;
                        const Surface s = hidden && hidden[i] ? Surface{} : surface(vec(p), vec(scale), glm::quat(r[0], r[1], r[2], r[3]), alpha[i], vec(color), world, max_area);
                        surfaces[i] = s;
                        areas[i] = s.opacity ? std::log(glm::length(glm::cross(s.u, s.v))) : NAN;
                        for (int a = 0; a < 3; ++a) {
                            const auto radius = 2 * (std::abs(s.u[a]) + std::abs(s.v[a]));
                            bounds[a * n + i] = s.opacity ? s.center[a] - radius : INFINITY;
                            bounds[(a + 3) * n + i] = s.opacity ? s.center[a] + radius : -INFINITY;
                        }
                    });
                }
                const auto filter = [&](const Tensor& values, const float limit) {
                    const Tensor flat = values.contiguous();
                    const float* const value = flat.ptr<float>();
                    each_surface([&](const size_t i) {
                        if (!(value[i] > limit))
                            return;
                        surfaces[i].opacity = 0;
                        for (int a = 0; a < 3; ++a) {
                            bounds[a * n + i] = INFINITY;
                            bounds[(a + 3) * n + i] = -INFINITY;
                        }
                    });
                };
                if (settings.cleanup && settings.max_gaussian_area == 0)
                    if (const auto limit = surfaceAreaLimit(log_area))
                        filter(log_area, *limit);
                log_area = {};
                if (settings.cleanup && !hasCrop(options))
                    if (const auto far = surfaceRadiusFilter(bounds_tensor))
                        filter(far->values, far->limit);

                const auto grid = surfaceGridOf(bounds_tensor, settings, options);
                reportProgress(stop, progress, .35f, "Voxelizing surfaces");
                ColoredVoxels out{grid, std::vector<glm::vec4>(grid.count()), std::vector<float>(grid.count())};
                // Tasks own whole layers, so they never write the same cell and the sums do not depend on timing.
                const size_t layers = size_t(grid.dims.y);
                const size_t slab = std::max<size_t>(1, layers / (4 * std::max(1u, std::thread::hardware_concurrency())));
                tbb::parallel_for(tbb::blocked_range<size_t>(0, layers, slab), [&](const tbb::blocked_range<size_t>& range) {
                    const float low = grid.origin.y + (float(range.begin()) - 1) * grid.size;
                    const float high = grid.origin.y + (float(range.end()) + 1) * grid.size;
                    for (size_t i = 0; i < n; ++i)
                        if (bounds[n + i] <= high && bounds[4 * n + i] >= low)
                            deposit(surfaces[i], grid, out.cells.data(), out.heights.data(), int(range.begin()), int(range.end()));
                });
                tbb::parallel_for(tbb::blocked_range<size_t>(0, grid.count(), 65536), [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t i = range.begin(); i != range.end(); ++i)
                        normalizeCell(out.cells[i], out.heights[i]);
                });
                reportProgress(stop, progress, 1, "Surface colors ready");
                return out;
            }
        } // namespace

        bool hasCrop(const SurfaceOptions& options) {
            return glm::any(glm::greaterThan(options.low, glm::vec3(-INFINITY))) ||
                   glm::any(glm::lessThan(options.high, glm::vec3(INFINITY)));
        }

        std::optional<float> surfaceAreaLimit(const Tensor& log_area) {
            const auto samples = log_area.masked_select(log_area.isfinite());
            if (samples.numel() < 16)
                return std::nullopt;
            const auto sorted = samples.sort(0).first;
            const auto q1 = valueAt(sorted, samples.numel() / 4);
            const auto q3 = valueAt(sorted, 3 * samples.numel() / 4);
            return q3 + std::max(3 * (q3 - q1), std::log(64.f));
        }

        std::optional<SurfaceFilter> surfaceRadiusFilter(const Tensor& bounds) {
            const int n = int(bounds.size(1));
            const auto centers = (bounds.slice(0, 0, 3) + bounds.slice(0, 3, 6)) * .5f;
            glm::vec3 med{};
            for (int a = 0; a < 3; ++a) {
                const auto column = Tensor(centers.slice(0, a, a + 1)).reshape({n});
                const auto finite = column.masked_select(column.isfinite());
                if (finite.numel() < 16)
                    return std::nullopt;
                med[a] = valueAt(finite.sort(0).first, finite.numel() / 2);
            }
            const Tensor distance = ((centers.slice(0, 0, 1) - med.x).square() +
                                     (centers.slice(0, 1, 2) - med.y).square() +
                                     (centers.slice(0, 2, 3) - med.z).square())
                                        .sqrt()
                                        .reshape({n});
            const auto finite = distance.masked_select(distance.isfinite());
            if (finite.numel() < 16)
                return std::nullopt;
            const auto sorted = finite.sort(0).first;
            const auto q1 = valueAt(sorted, finite.numel() / 4);
            const auto q3 = valueAt(sorted, 3 * finite.numel() / 4);
            return SurfaceFilter{distance, q3 + std::max(4.f * (q3 - q1), q3)};
        }

        Grid surfaceGridOf(const Tensor& bounds, const CollisionSettings& settings, const SurfaceOptions& options) {
            const auto low = bounds.slice(0, 0, 3).min(1).to(Device::CPU).contiguous();
            const auto high = bounds.slice(0, 3, 6).max(1).to(Device::CPU).contiguous();
            const auto vec = [](const Tensor& t) {
                const auto* p = t.ptr<float>();
                return glm::vec3(p[0], p[1], p[2]);
            };
            return surfaceGrid(vec(low), vec(high), settings, options);
        }
    } // namespace voxel

    ColoredVoxels voxelizeColors(const SplatData& data, CollisionSettings settings, const glm::mat4& world, std::stop_token stop, ProgressCallback progress, SurfaceOptions options) {
        settings.validate();
        (void)collisionInverse(world);
        reportProgress(stop, progress, 0, "Preparing surfaces");
        const size_t n = data.size();
        if (!n || n > INT_MAX || data.sh0_raw().numel() != 3 * n)
            throw collisionError("collision.geometry_invalid", "Expected one DC triplet per Gaussian", ErrorCode::InvalidArgument);
#if LFS_HAS_CUDA
        if (gpu_backend_of(data.means_raw()).value_or(default_gpu_backend()) == GpuBackend::CUDA)
            return voxel::voxelizeColorsCuda(data, settings, world, stop, progress, options);
#endif
        return voxel::voxelizeColorsHost(data, settings, world, stop, progress, options);
    }

} // namespace lfs::core
