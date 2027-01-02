/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mrnf.hpp"
#include "components/temporal_motion_state.hpp"
#include "core/alloc_counter.hpp"
#include "core/assert.hpp"
#include "core/camera.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/sh_value_quant.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/tensor_ops.hpp"
#include "core/tensor_spatial_ops.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "kernels/densification_kernels.hpp"
#include "kernels/mrnf_kernels.hpp"
#include "kernels/pruning_kernels.hpp"
#include "lfs/training/mean_step_scale.cuh"
#include "lfs/training/perf_bench.hpp"
#include "lfs/training/ray_depth_step.cuh"
#include "lfs/training/sh_value_storage.hpp"
#include "lfs/training/signed_evidence.cuh"
#include "noise_infill.hpp"
#include "rasterization/fast_rasterizer.hpp"
#include "rasterization/fastgs/rasterization/include/native_projection.cuh"
#include "strategy_utils.hpp"
#include "training/dataset.hpp"
#include "training/mask_policy.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::training {

    namespace {

        constexpr float MRNF_EDGE_SCORE_WEIGHT = 0.25f;
        constexpr int MRNF_BOUNDS_RECOMPUTE_INTERVAL_REFINES = 5;
        constexpr float MRNF_RAW_OPACITY_PRUNE_THRESHOLD = -5.54126358f; // logit(1 / 255)
        constexpr float MRNF_GHOST_RAW_OPACITY_THRESHOLD = -3.17805383f; // logit(0.04)
        constexpr float MRNF_GHOST_MIN_RENDERS = 30.0f;
        constexpr float MRNF_LOG_MIN_SCALE_THRESHOLD = -23.0258509f; // log(1e-10)
        constexpr float MRNF_SH_C0 = 0.28209479177387814f;

        // Evaluates conservative (min_pixel_mag, max_pixel_mag) at unit ray distance D = 1 across
        // the valid unmasked sensor domain of `cam` using the exact FastGS native projection Jacobian.
        // Returns {0, 0} (fail-closed) for unsupported lens models (e.g. Ortho/Equirect) or near-fold
        // degenerate calibrations where magnification cannot be positively bounded.
        std::pair<float, float> compute_camera_pixel_magnification_bounds(
            const lfs::core::Camera& cam,
            const float eff_fx,
            const float eff_fy,
            const float eff_cx,
            const float eff_cy,
            const float eff_w,
            const float eff_h,
            const FisheyeMaskAperturePolicy aperture_policy) {
            using namespace fast_lfs::rasterization;
            if (!std::isfinite(eff_fx) || !std::isfinite(eff_fy) || !(eff_fx > 0.0f) || !(eff_fy > 0.0f) ||
                !(eff_w > 0.0f) || !(eff_h > 0.0f)) {
                return {0.0f, 0.0f};
            }
            const auto lens_res = resolve_fastgs_lens(cam);
            if (!lens_res)
                return {0.0f, 0.0f};
            const NativeLens& lens = *lens_res;
            if (lens.kind == ProjectionKind::Pinhole) {
                const double f_min = std::min<double>(eff_fx, eff_fy);
                const double max_a = std::max<double>(eff_cx, eff_w - eff_cx) / static_cast<double>(eff_fx);
                const double max_b = std::max<double>(eff_cy, eff_h - eff_cy) / static_cast<double>(eff_fy);
                const double sec_corner = std::sqrt(1.0 + max_a * max_a + max_b * max_b);
                const double f_max = std::max<double>(eff_fx, eff_fy) * sec_corner * sec_corner;
                return {static_cast<float>(f_min), static_cast<float>(f_max)};
            }

            // On circular / masked fisheye lenses, mathematical polynomial regions outside the
            // static physical camera aperture mask can approach a fold where sigma_min(J)
            // collapses by ~100x. Only consult static camera-level aperture masks
            // (extra_mask_paths, never per-frame dynamic masks) using the exact training mask
            // policy so the bound holds across all frames sharing this lens.
            struct LoadedMask {
                unsigned char* data = nullptr;
                int w = 0;
                int h = 0;
                int c = 0;
                LoadedMask() = default;
                LoadedMask(const LoadedMask&) = delete;
                LoadedMask& operator=(const LoadedMask&) = delete;
                LoadedMask(LoadedMask&& o) noexcept
                    : data(std::exchange(o.data, nullptr)), w(o.w), h(o.h), c(o.c) {}
                LoadedMask& operator=(LoadedMask&& o) noexcept {
                    if (this != &o) {
                        if (data)
                            lfs::core::free_image(data);
                        data = std::exchange(o.data, nullptr);
                        w = o.w;
                        h = o.h;
                        c = o.c;
                    }
                    return *this;
                }
                ~LoadedMask() {
                    if (data)
                        lfs::core::free_image(data);
                }
                [[nodiscard]] bool valid() const noexcept { return data != nullptr && w > 0 && h > 0 && c > 0; }
                [[nodiscard]] bool pixel_open(const double px, const double py,
                                              const double fw, const double fh,
                                              const FisheyeMaskAperturePolicy policy) const noexcept {
                    if (!valid())
                        return true;
                    const int mx = std::clamp(static_cast<int>(std::floor((px / fw) * static_cast<double>(w))), 0, w - 1);
                    const int my = std::clamp(static_cast<int>(std::floor((py / fh) * static_cast<double>(h))), 0, h - 1);
                    const float raw = static_cast<float>(
                                          data[(static_cast<size_t>(my) * static_cast<size_t>(w) + static_cast<size_t>(mx)) *
                                               static_cast<size_t>(c)]) *
                                      (1.0f / 255.0f);
                    const float v = policy.invert ? (1.0f - raw) : raw;
                    return v > policy.active_threshold;
                }
            };
            std::vector<LoadedMask> static_masks;
            if (lens.kind == ProjectionKind::Fisheye && aperture_policy.shrinks_aperture) {
                for (const auto& mask_file : cam.extra_mask_paths()) {
                    if (mask_file.empty())
                        continue;
                    try {
                        auto [ptr, mw, mh, mc] = lfs::core::load_image(mask_file);
                        if (ptr && mw > 0 && mh > 0 && mc > 0) {
                            LoadedMask lm;
                            lm.data = ptr;
                            lm.w = mw;
                            lm.h = mh;
                            lm.c = mc;
                            static_masks.push_back(std::move(lm));
                        } else if (ptr) {
                            lfs::core::free_image(ptr);
                        }
                    } catch (...) {
                    }
                }
            }
            const auto aperture_pixel_open = [&](const double px, const double py) -> bool {
                for (const auto& m : static_masks) {
                    if (!m.pixel_open(px, py, eff_w, eff_h, aperture_policy))
                        return false;
                }
                return true;
            };

            auto sample_bounds = [&](const bool use_mask) -> std::tuple<double, double, int> {
                constexpr double kPadPx = 32.0;
                double sv_min = std::numeric_limits<double>::infinity();
                double sv_max = 0.0;
                int valid_hits = 0;

                auto eval_unit_ray = [&](const double ux, const double uy, const double uz) {
                    const auto p = native::project<double>(
                        lens, static_cast<double>(eff_fx), static_cast<double>(eff_fy),
                        static_cast<double>(eff_cx), static_cast<double>(eff_cy), ux, uy, uz);
                    if (!p.valid || !std::isfinite(p.mean_x) || !std::isfinite(p.mean_y))
                        return;
                    if (p.mean_x < -kPadPx || p.mean_x > static_cast<double>(eff_w) + kPadPx ||
                        p.mean_y < -kPadPx || p.mean_y > static_cast<double>(eff_h) + kPadPx)
                        return;
                    if (use_mask && !aperture_pixel_open(p.mean_x, p.mean_y))
                        return;
                    const double a = p.j[0] * p.j[0] + p.j[1] * p.j[1] + p.j[2] * p.j[2];
                    const double b = p.j[0] * p.j[3] + p.j[1] * p.j[4] + p.j[2] * p.j[5];
                    const double c = p.j[3] * p.j[3] + p.j[4] * p.j[4] + p.j[5] * p.j[5];
                    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c))
                        return;
                    const double disc = std::sqrt(std::max(0.0, (a - c) * (a - c) + 4.0 * b * b));
                    const double l_min = std::max(0.0, 0.5 * ((a + c) - disc));
                    const double l_max = std::max(0.0, 0.5 * ((a + c) + disc));
                    sv_min = std::min(sv_min, std::sqrt(l_min));
                    sv_max = std::max(sv_max, std::sqrt(l_max));
                    ++valid_hits;
                };

                if (lens.kind == ProjectionKind::Fisheye) {
                    const double th_lim = std::min<double>(static_cast<double>(lens.domain_limit), 3.14159265358979323846);
                    if (!(th_lim > 1e-4))
                        return {sv_min, sv_max, 0};
                    eval_unit_ray(0.0, 0.0, 1.0);
                    constexpr int kThetaSteps = 128;
                    constexpr int kPhiSteps = 32;
                    constexpr double kTwoPi = 6.28318530717958647692;
                    for (int it = 1; it <= kThetaSteps; ++it) {
                        const double th = th_lim * (static_cast<double>(it) / static_cast<double>(kThetaSteps)) * 0.999;
                        const double st = std::sin(th);
                        const double ct = std::cos(th);
                        for (int ip = 0; ip < kPhiSteps; ++ip) {
                            const double ph = kTwoPi * (static_cast<double>(ip) / static_cast<double>(kPhiSteps));
                            eval_unit_ray(st * std::cos(ph), st * std::sin(ph), ct);
                        }
                    }
                } else if (lens.kind == ProjectionKind::DistortedPerspective) {
                    const double lim = std::min<double>(static_cast<double>(lens.domain_limit), 10.0);
                    const double max_a = std::min(lim, 1.5 * std::max<double>(eff_cx, eff_w - eff_cx) / static_cast<double>(eff_fx));
                    const double max_b = std::min(lim, 1.5 * std::max<double>(eff_cy, eff_h - eff_cy) / static_cast<double>(eff_fy));
                    constexpr int kGrid = 48;
                    for (int iy = 0; iy <= kGrid; ++iy) {
                        const double b = -max_b + 2.0 * max_b * (static_cast<double>(iy) / static_cast<double>(kGrid));
                        for (int ix = 0; ix <= kGrid; ++ix) {
                            const double a = -max_a + 2.0 * max_a * (static_cast<double>(ix) / static_cast<double>(kGrid));
                            if (a * a + b * b >= lim * lim)
                                continue;
                            const double inv_n = 1.0 / std::sqrt(1.0 + a * a + b * b);
                            eval_unit_ray(a * inv_n, b * inv_n, inv_n);
                        }
                    }
                }
                return {sv_min, sv_max, valid_hits};
            };

            if (lens.kind != ProjectionKind::Fisheye && lens.kind != ProjectionKind::DistortedPerspective) {
                return {0.0f, 0.0f};
            }

            const bool has_static_masks = !static_masks.empty();
            auto [sv_min, sv_max, valid_hits] = sample_bounds(has_static_masks);
            if (has_static_masks && valid_hits < 16) {
                // Corrupt or empty mask fallback: evaluate over full sensor rectangle.
                std::tie(sv_min, sv_max, valid_hits) = sample_bounds(false);
            }

            if (valid_hits == 0 || !std::isfinite(sv_min) || !(sv_min > 1e-3) || !std::isfinite(sv_max))
                return {0.0f, 0.0f};
            // 0.90x safety factor covers between-sample polynomial variation on arbitrary distorted lenses.
            return {static_cast<float>(0.90 * sv_min), static_cast<float>(1.10 * sv_max)};
        }

        // Exact coarse linear resolution factor matching SchedulePolicy::coarse_stage.
        inline float coarse_linear_focal_scale(const float coarse_resolution_cap) noexcept {
            if (coarse_resolution_cap >= 1.0f)
                return 1.0f;
            if (coarse_resolution_cap >= 0.30f)
                return 0.5f;
            return 0.25f;
        }

        // Idle tensor-pool bytes a refine may leave cached. With ample free VRAM the next steps
        // reuse the blocks; a tight device gets them back at once.
        [[nodiscard]] size_t refine_trim_threshold_bytes() {
            constexpr size_t AMPLE_FREE_BYTES = size_t{4} << 30;
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                free_bytes = 0;
            }
            return free_bytes >= AMPLE_FREE_BYTES ? size_t{512} << 20 : size_t{32} << 20;
        }

        [[nodiscard]] lfs::core::Tensor compact_bool_indices(
            const lfs::core::Tensor& mask, size_t count) {
            using namespace lfs::core;
            LFS_ASSERT_MSG(mask.ndim() == 1 && mask.is_contiguous() &&
                               mask.device() == Device::CUDA && mask.dtype() == DataType::Bool,
                           "MRNF index compaction requires a contiguous CUDA bool vector");
            LFS_ASSERT_MSG(count <= mask.numel(), "MRNF index count exceeds mask length");
            auto indices = Tensor::empty({count}, Device::CUDA, DataType::Int64);
            indices.set_stream(mask.stream());
            if (count != 0) {
                const size_t actual = tensor_ops::launch_nonzero_bool(
                    mask.ptr<unsigned char>(), indices.ptr<int64_t>(), mask.numel(), count,
                    mask.stream());
                if (actual != count)
                    throw std::runtime_error("MRNF index compaction count mismatch");
            }
            return indices;
        }

        [[nodiscard]] lfs::core::Tensor squeeze_leading_ones(lfs::core::Tensor tensor) {
            while (tensor.is_valid() && tensor.ndim() > 1 && tensor.shape()[0] == 1) {
                tensor = tensor.squeeze(0);
            }
            return tensor;
        }

        [[nodiscard]] bool is_cuda_image(const lfs::core::Tensor& tensor) {
            return tensor.is_valid() &&
                   tensor.device() == lfs::core::Device::CUDA &&
                   (tensor.dtype() == lfs::core::DataType::Float32 ||
                    tensor.dtype() == lfs::core::DataType::UInt8);
        }

        [[nodiscard]] float logit_clamped(const float p) {
            const float q = std::min(std::max(p, 1e-6f), 1.0f - 1e-6f);
            return std::log(q / (1.0f - q));
        }

        [[nodiscard]] std::size_t tensor_vram_required_bytes(
            const lfs::core::Tensor& tensor) noexcept {
            return tensor.is_valid() && tensor.device() == lfs::core::Device::CUDA
                       ? tensor.bytes()
                       : 0;
        }

        [[nodiscard]] std::size_t tensor_vram_allocated_bytes(
            const lfs::core::Tensor& tensor) noexcept {
            if (!tensor.is_valid() || tensor.device() != lfs::core::Device::CUDA) {
                return 0;
            }
            if (tensor.capacity() == 0 || tensor.ndim() == 0) {
                return tensor.bytes();
            }
            std::size_t row_elements = 1;
            for (std::size_t dim = 1; dim < tensor.ndim(); ++dim) {
                row_elements *= tensor.shape()[dim];
            }
            return tensor.committed_rows() * row_elements * lfs::core::dtype_size(tensor.dtype());
        }

        void publish_required_allocated_pair(
            lfs::diagnostics::VramProfiler& profiler,
            const std::string_view name,
            const std::size_t required_bytes,
            const std::size_t allocated_bytes) {
            const std::string prefix = std::string("vram.audit.mrnf.") + std::string(name);
            profiler.setGauge(prefix + ".required_bytes", static_cast<double>(required_bytes));
            profiler.setGauge(prefix + ".allocated_bytes", static_cast<double>(allocated_bytes));
        }

        [[nodiscard]] double compute_decay_gamma(const double start, const double end, const size_t steps) {
            if (steps == 0 || start <= 0.0 || end <= 0.0) {
                return 1.0;
            }
            return std::pow(end / start, 1.0 / static_cast<double>(steps));
        }

        [[nodiscard]] size_t splat_reserved_capacity(const lfs::core::SplatData& splat_data) {
            const size_t n = static_cast<size_t>(splat_data.size());
            if (!splat_data.means().is_valid()) {
                return n;
            }
            // The GUI/exportable allocator commits live-N plus headroom and
            // grows that reservation through preflight_grow_capacity().  The
            // headless path may already be reserved to max_cap.  Use the
            // parameter reservation in both cases, never the configured cap
            // as an independent scratch allocation policy.
            return std::max(splat_data.means().capacity(), n);
        }

        void grow_tensor_preserving_prefix(
            lfs::core::Tensor& tensor,
            const size_t desired_capacity) {
            if (!tensor.is_valid() || tensor.capacity() >= desired_capacity) {
                return;
            }

            const auto kind = tensor.external_storage_kind();
            const bool direct_cuda_storage =
                tensor.device() == lfs::core::Device::CUDA &&
                (tensor.is_external_storage() || !kind.empty());
            if (!direct_cuda_storage) {
                tensor.reserve(desired_capacity);
                return;
            }

            // Tensor::reserve() is deliberately forbidden for cuda.direct and
            // externally-owned storage. Rebuild the owner, copy the logical
            // prefix, and only then swap it in. All MRNF callers use private
            // auxiliary tensors here; model/exportable tensors grow through
            // SplatData::ensure_param_capacity() instead.
            const lfs::core::Tensor source = tensor;
            auto grown = lfs::core::Tensor::zeros_direct(
                source.shape(), desired_capacity, source.device(), source.dtype());
            if (source.numel() > 0) {
                const cudaStream_t copy_stream = grown.stream();
                source.sync_to_stream(copy_stream);
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    grown.data_ptr(), source.data_ptr(), source.bytes(),
                    cudaMemcpyDeviceToDevice, copy_stream));
                LFS_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
            }
            tensor = std::move(grown);
        }

        void reset_vector_buffer(
            lfs::core::Tensor& tensor,
            const size_t size,
            const lfs::core::Device device,
            const size_t reserve_capacity = 0) {
            const size_t desired_capacity = reserve_capacity > 0 ? std::max(reserve_capacity, size) : size;
            const bool needs_new_tensor = !tensor.is_valid() ||
                                          tensor.ndim() != 1 ||
                                          tensor.device() != device ||
                                          tensor.dtype() != lfs::core::DataType::Float32;
            const auto make_fresh = [&]() {
                if (desired_capacity > size) {
                    tensor = lfs::core::Tensor::zeros_direct(lfs::core::TensorShape({size}), desired_capacity, device);
                } else {
                    tensor = zero_splat_vector(size, device);
                }
            };

            if (needs_new_tensor) {
                make_fresh();
                return;
            }

            const size_t current_size = tensor.numel();
            if (current_size == 0) {
                if (size == 0) {
                    if (desired_capacity > tensor.capacity()) {
                        make_fresh();
                    } else {
                        tensor.zero_();
                    }
                } else if (tensor.capacity() >= desired_capacity) {
                    tensor.append_zeros(size);
                } else {
                    make_fresh();
                }
                return;
            }

            if (current_size == size) {
                if (desired_capacity > size && tensor.capacity() < desired_capacity) {
                    grow_tensor_preserving_prefix(tensor, desired_capacity);
                }
                tensor.zero_();
                return;
            }

            if (current_size < size) {
                if (tensor.capacity() < desired_capacity) {
                    grow_tensor_preserving_prefix(tensor, desired_capacity);
                }
                tensor.append_zeros(size - current_size);
                tensor.zero_();
                return;
            }

            make_fresh();
        }

        [[nodiscard]] size_t deleted_mask_capacity(
            const lfs::core::SplatData& splat_data,
            const lfs::core::Tensor& free_mask) {
            return free_mask.is_valid() ? static_cast<size_t>(free_mask.numel())
                                        : static_cast<size_t>(splat_data.size());
        }

        void copy_deleted_mask_prefix(lfs::core::Tensor& destination,
                                      const lfs::core::Tensor& source,
                                      const size_t rows) {
            if (rows == 0) {
                return;
            }
            // Keep the source allocation alive until the asynchronous copy is
            // complete. Today zeros_direct uses the legacy stream, but this
            // remains correct if either tensor gains an explicit stream later.
            const lfs::core::Tensor source_keepalive = source;
            const cudaStream_t copy_stream = destination.stream();
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                destination.ptr<uint8_t>(),
                source_keepalive.ptr<uint8_t>(),
                rows * sizeof(uint8_t),
                cudaMemcpyDeviceToDevice,
                copy_stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        }

        void ensure_deleted_mask_size(
            lfs::core::SplatData& splat_data,
            const lfs::core::Tensor& free_mask) {
            const size_t current_size = static_cast<size_t>(splat_data.size());
            const size_t desired_capacity = deleted_mask_capacity(splat_data, free_mask);
            auto& deleted = splat_data.deleted();
            if (!deleted.is_valid() || deleted.ndim() != 1 || deleted.numel() != current_size) {
                if (desired_capacity > current_size) {
                    deleted = lfs::core::Tensor::zeros_direct(
                        lfs::core::TensorShape({current_size}),
                        desired_capacity,
                        splat_data.means().device(),
                        lfs::core::DataType::Bool);
                } else {
                    deleted = lfs::core::Tensor::zeros_bool({current_size}, splat_data.means().device());
                }
                deleted.set_name("splat.deleted_mask");
                splat_data.notify_deleted_mask_changed();
                return;
            }
            if (deleted.capacity() >= desired_capacity) {
                return;
            }
            // Growing cuda.direct (from prior zeros_direct/reserve) cannot use reserve().
            auto fresh = lfs::core::Tensor::zeros_direct(
                lfs::core::TensorShape({current_size}),
                desired_capacity,
                deleted.device(),
                lfs::core::DataType::Bool);
            copy_deleted_mask_prefix(fresh, deleted, current_size);
            deleted = std::move(fresh);
            splat_data.notify_deleted_mask_changed();
        }

        void sync_deleted_mask_from_free_mask(
            lfs::core::SplatData& splat_data,
            const lfs::core::Tensor& free_mask) {
            const size_t current_size = static_cast<size_t>(splat_data.size());
            const size_t desired_capacity = deleted_mask_capacity(splat_data, free_mask);

            if (!free_mask.is_valid()) {
                splat_data.deleted() = lfs::core::Tensor::zeros_bool({current_size}, splat_data.means().device());
                grow_tensor_preserving_prefix(splat_data.deleted(), desired_capacity);
                splat_data.notify_deleted_mask_changed();
                return;
            }

            splat_data.deleted() = free_mask.slice(0, 0, current_size).clone();
            grow_tensor_preserving_prefix(splat_data.deleted(), desired_capacity);
            splat_data.notify_deleted_mask_changed();
        }

        void set_deleted_mask_rows(
            lfs::core::SplatData& splat_data,
            const lfs::core::Tensor& free_mask,
            const lfs::core::Tensor& indices,
            const bool deleted) {
            if (!indices.is_valid() || indices.numel() == 0) {
                return;
            }

            ensure_deleted_mask_size(splat_data, free_mask);
            auto values = deleted
                              ? lfs::core::Tensor::ones_bool({static_cast<size_t>(indices.numel())}, indices.device())
                              : lfs::core::Tensor::zeros_bool({static_cast<size_t>(indices.numel())}, indices.device());
            splat_data.deleted().index_put_(indices, values);
            splat_data.notify_deleted_mask_changed();
        }

        void append_live_deleted_rows(
            lfs::core::SplatData& splat_data,
            const lfs::core::Tensor& free_mask,
            const size_t n_rows) {
            // Keep deleted.numel() == size(). Safe to call before or after param
            // growth: pad with live(false) rows, never leave a stale
            // mask that violates the VkSplat packer contract.
            if (n_rows == 0 && splat_data.deleted_mask_matches_size()) {
                return;
            }

            const size_t target_size = static_cast<size_t>(splat_data.size());
            auto& deleted = splat_data.deleted();
            const size_t desired_capacity = std::max(
                deleted_mask_capacity(splat_data, free_mask),
                target_size);

            if (!deleted.is_valid() || deleted.ndim() != 1) {
                if (target_size == 0) {
                    return;
                }
                if (desired_capacity > target_size) {
                    deleted = lfs::core::Tensor::zeros_direct(
                        lfs::core::TensorShape({target_size}),
                        desired_capacity,
                        splat_data.means().device(),
                        lfs::core::DataType::Bool);
                } else {
                    deleted = lfs::core::Tensor::zeros_bool(
                        {target_size}, splat_data.means().device());
                }
                deleted.set_name("splat.deleted_mask");
                splat_data.notify_deleted_mask_changed();
                return;
            }

            const size_t cur = static_cast<size_t>(deleted.numel());
            if (cur == target_size) {
                if (deleted.capacity() < desired_capacity &&
                    !deleted.is_external_storage()) {
                    // Capacity-only growth; rebuild with headroom.
                    auto fresh = lfs::core::Tensor::zeros_direct(
                        lfs::core::TensorShape({target_size}),
                        desired_capacity,
                        deleted.device(),
                        lfs::core::DataType::Bool);
                    copy_deleted_mask_prefix(fresh, deleted, target_size);
                    deleted = std::move(fresh);
                    splat_data.notify_deleted_mask_changed();
                }
                return;
            }

            if (cur < target_size) {
                const size_t pad = target_size - cur;
                const size_t grow_cap = std::max(
                    desired_capacity,
                    deleted.capacity() > 0
                        ? static_cast<size_t>(deleted.capacity() * 3 / 2)
                        : target_size);
                if (deleted.capacity() >= target_size) {
                    deleted.append_zeros(pad);
                } else {
                    auto fresh = lfs::core::Tensor::zeros_direct(
                        lfs::core::TensorShape({cur}),
                        grow_cap,
                        deleted.device(),
                        lfs::core::DataType::Bool);
                    copy_deleted_mask_prefix(fresh, deleted, cur);
                    fresh.append_zeros(pad);
                    deleted = std::move(fresh);
                }
                splat_data.notify_deleted_mask_changed();
                return;
            }

            // cur > target_size: oversized/stale mask after a shrink path.
            splat_data.reconcile_deleted_mask();
        }

        void normalize_by_positive_median_inplace(lfs::core::Tensor& tensor) {
            if (tensor.device() == lfs::core::Device::CUDA &&
                tensor.dtype() == lfs::core::DataType::Float32 &&
                tensor.is_valid() && tensor.numel() > 0) {
                kernels::launch_normalize_by_positive_median(tensor.ptr<float>(), tensor.numel());
                return;
            }
            // CPU fallback (tests / rare).
            tensor.masked_fill_(tensor.isnan(), 0.0f);
            auto valid = tensor.masked_select(tensor > 0.0f);
            if (valid.numel() == 0) {
                tensor.zero_();
                return;
            }
            auto [sorted, _] = valid.sort();
            const float median = sorted[valid.numel() / 2].item_as<float>();
            tensor.div_(std::max(median, 1e-9f));
        }

    } // namespace

    lfs::core::Tensor split_child_rows(const lfs::core::Tensor& reused_rows, const size_t first_appended_row,
                                       const size_t appended) {
        using namespace lfs::core;
        assert(!reused_rows.is_valid() || (reused_rows.ndim() == 1 && reused_rows.dtype() == DataType::Int64));
        std::vector<Tensor> rows;
        if (reused_rows.is_valid() && reused_rows.numel() > 0)
            rows.push_back(reused_rows);
        if (appended > 0)
            rows.push_back(Tensor::arange(static_cast<int64_t>(first_appended_row),
                                          static_cast<int64_t>(first_appended_row + appended), 1,
                                          Device::CUDA, DataType::Int64));
        if (rows.empty())
            return Tensor::empty({0}, Device::CUDA, DataType::Int64);
        return (rows.size() == 1 ? rows[0] : Tensor::cat(rows, 0)).contiguous();
    }

    MRNF::MRNF(lfs::core::SplatData& splat_data) : _splat_data(&splat_data) {}
    MRNF::~MRNF() = default;

    void MRNF::restore_temporal_motion(std::unique_ptr<TemporalMotionState> motion) {
        _temporal_motion = std::move(motion);
        // The optimizer already holds the temporal checkpoint's rates.
        if (_params && _temporal_motion)
            _schedule = lfs::core::param::SchedulePolicy(*_params);
        sync_ray_depth();
    }

    void MRNF::initialize_temporal_motion(const std::span<const TemporalMotion> motion) {
        if (motion.empty() || motion.size() != _splat_data->size())
            throw std::invalid_argument("Temporal motion must have one row per Gaussian");
        _temporal_motion = std::make_unique<TemporalMotionState>(motion);
        refresh_capture_schedule();
        sync_ray_depth();
        log_growth_policy();
        // Blob seeding has no timestamp or parent motion for the new rows.
        cancel_blob_seeding();
    }

    void MRNF::initialize(const lfs::core::param::OptimizationParameters& optimParams) {
        using namespace lfs::core;

        _strategy_required_peak_bytes = 0;
        _strategy_allocated_peak_bytes = 0;
        _topology_frozen = false;
        _signed_evidence = {};
        _ray_depth_state = {};
        _persistent_screen_share = {};
        if (_optimizer) {
            _optimizer->set_signed_evidence({});
            _optimizer->set_ray_depth({}, 0.0f);
            _optimizer->set_ray_depth_guard(false, {}, {}, {});
        }
        _initial_active = _splat_data->size();
        full_res_start_iter_ = 1;
        full_res_entry_active_ = _initial_active;
        previous_resolution_cap_ = _coarse_resolution_cap = 1.0f;
        first_window_at_resolution_ = false;
        reset_exchange_state();
        _densify_n_required_peak_bytes = 0;
        _densify_n_allocated_peak_bytes = 0;
        _densify_child_required_peak_bytes = 0;
        _densify_child_allocated_peak_bytes = 0;
        if (optimParams.gut && optimParams.opacity_decay_rendered_only)
            LOG_INFO("opacity_decay_rendered_only has no effect with GUT");
        auto resolved_params = optimParams;
        resolved_params.resolve_mrnf_capacity_defaults();
        _params = std::make_unique<const lfs::core::param::OptimizationParameters>(
            with_noise_outside_cap(resolved_params, _splat_data));
        _schedule = lfs::core::param::SchedulePolicy(*_params);

        if (_params->max_cap > 0) {
            const size_t capacity = static_cast<size_t>(_params->max_cap);
            const size_t current_size = _splat_data->size();
            LOG_INFO("MRNF: pre-allocating capacity for {} Gaussians (current: {}, utilization: {:.1f}%)",
                     capacity, current_size, 100.0f * current_size / capacity);

            // When init_model_from_pointcloud was called with capacity = max_cap, every param
            // is already direct-allocated at that capacity. Re-allocating would briefly hold
            // both old and new buffers (≈2× peak) before the cuda caching allocator releases the
            // freed chunk — so only replace if the param's capacity is actually below the target.
            // Only skip Vulkan/exportable interop storage. zeros_direct marks
            // external_kind="cuda.direct", which is_external_storage() also reports
            // true for — those must still grow to max_cap here.
            // "splat.exportable" is the CUDA-only view of the same packed
            // block (post-grow pre-Vulkan-reimport). Stealing either kind onto a
            // private max_cap buffer orphans the zero-copy layout and, for q16 SH,
            // mis-sizes float topology capacity against pad-dropped cells.
            auto is_interop_external = [](const Tensor& t) {
                if (!t.is_external_storage())
                    return false;
                const auto kind = t.external_storage_kind();
                return kind == "vulkan_external_buffer" || kind == "splat.exportable";
            };

            auto ensure_capacity_direct = [capacity, &is_interop_external](Tensor& param) {
                if (param.capacity() >= capacity)
                    return;
                // GUI exportable / Vulkan-external tensors grow with live N via
                // SplatExportableStorage; do not steal them onto a
                // private zeros_direct max_cap buffer.
                if (is_interop_external(param))
                    return;
                auto new_param = Tensor::zeros_direct(param.shape(), capacity);
                cudaMemcpy(new_param.ptr<float>(), param.ptr<float>(),
                           param.numel() * sizeof(float), cudaMemcpyDeviceToDevice);
                param = std::move(new_param);
            };

            // shN capacity units depend on resident layout: float4-swizzle floats
            // (fp32 / IEEE f16) or pad-dropped q16 u16 cells. Never treat q16 cell
            // capacity as float-slot capacity.
            const auto layout_rest = static_cast<uint32_t>(_splat_data->max_sh_coeffs_rest());
            auto ensure_shN_capacity_direct = [capacity, layout_rest, &is_interop_external,
                                               this](Tensor& param) {
                if (is_interop_external(param))
                    return;
                const bool q16 = _splat_data->shN_value_quantized();
                const size_t need_cap =
                    q16 ? lfs::core::sh_value_quant::sh_value_u16_count(capacity, layout_rest)
                        : lfs::core::sh_swizzled_float_count(capacity, layout_rest);
                if (param.capacity() >= need_cap)
                    return;
                // Refuse to grow quantized codes with a float memcpy — expand via
                // ensure_shN_fp32 / commit instead.
                if (param.dtype() != DataType::Float32) {
                    LOG_DEBUG("MRNF: skip pre-alloc grow of non-float shN (dtype={})",
                              static_cast<int>(param.dtype()));
                    return;
                }
                auto new_param = Tensor::zeros_direct(param.shape(), need_cap);
                cudaMemcpy(new_param.ptr<float>(), param.ptr<float>(),
                           param.numel() * sizeof(float), cudaMemcpyDeviceToDevice);
                param = std::move(new_param);
            };

            ensure_capacity_direct(_splat_data->means());
            ensure_capacity_direct(_splat_data->sh0());
            if (layout_rest > 0 && _splat_data->shN().is_valid() && _splat_data->shN().numel() > 0) {
                ensure_shN_capacity_direct(_splat_data->shN());
            }
            ensure_capacity_direct(_splat_data->scaling_raw());
            ensure_capacity_direct(_splat_data->rotation_raw());
            ensure_capacity_direct(_splat_data->opacity_raw());
        }

        // Convert shN to pad-dropped u16 after reserving float capacity.
        lfs::training::sh_value::apply_shN_value_quant(*_splat_data);

        _optimizer = create_optimizer(*_splat_data, *_params);
        _restored_detail_growth.reset();
        refresh_capture_schedule();
        _optimizer->allocate_gradients(_params->max_cap > 0 ? static_cast<size_t>(_params->max_cap) : 0);
        _scheduler = create_scheduler(*_params, *_optimizer);
        _mean_lr_unscaled = _params->means_lr;
        const double lr_boost = fast_group_lr_boost(_schedule, ParamType::Scaling);
        _scale_lr_current = _params->scaling_lr * lr_boost;
        _mean_lr_gamma = compute_decay_gamma(_params->means_lr, _params->means_lr_end, _params->iterations);
        _scale_lr_gamma = compute_decay_gamma(_params->scaling_lr * lr_boost, _params->scaling_lr_end * lr_boost,
                                              _params->iterations);
        if (_schedule.fast) {
            LOG_INFO("MRNF fast schedule: learning rates x{:.3f} on opacity, scale, shN and rotation, "
                     "opacity decay x{:.3f} on haze and x{:.3f} on solid splats, scale decay x{:.3f}, growth x{:.2f}",
                     lr_boost, _schedule.opacity_decay.haze, _schedule.opacity_decay.solid, _schedule.refine_rate,
                     _schedule.grow_boost);
        }

        // A run that never refines (colors only) keeps no densification statistics.
        if (_params->stop_refine > 0)
            ensure_densification_info_shape();

        const size_t capacity = splat_reserved_capacity(*_splat_data);
        _free_mask = Tensor::zeros_direct(
            TensorShape({capacity}), capacity, _splat_data->means().device(), DataType::Bool);
        sync_deleted_mask_from_free_mask(*_splat_data, _free_mask);

        const size_t n = static_cast<size_t>(_splat_data->size());
        const size_t tracking_capacity = splat_reserved_capacity(*_splat_data);
        reset_vector_buffer(_refine_weight_max, n, _splat_data->means().device(), tracking_capacity);
        if (_params->opacity_decay_rendered_only && !_params->gut)
            reset_vector_buffer(_rendered_count, n, _splat_data->means().device(), tracking_capacity);
        else
            _rendered_count = lfs::core::Tensor();
        if (!surfel_mode() && !_params->gut) {
            reset_vector_buffer(_window_contrib_views, n, _splat_data->means().device(), tracking_capacity);
            reset_vector_buffer(_window_expected_alpha, n, _splat_data->means().device(), tracking_capacity);
        } else {
            _window_contrib_views = lfs::core::Tensor();
            _window_expected_alpha = lfs::core::Tensor();
        }
        _polish_window_vis = lfs::core::Tensor();
        _polish_blend_peak = lfs::core::Tensor();
        _polish_audit_steps = 0;

        publish_vram_attribution();
        compute_bounds();
        _support_envelope_attempted = false;
        _support_envelope_seed_synced = false;
        _support_envelope.clear();
        _last_support_envelope_log.clear();
        _camera_clearance_attempted = false;
        _camera_clearance_seed_synced = false;
        _camera_clearance.clear();
        _last_camera_clearance_log.clear();
        _last_growth_policy_log.clear();
        std::vector<SupportEnvelopeCameraSample> env_cameras;
        const bool collect_env = should_build_support_envelope();
        const bool collect_clearance = should_build_camera_clearance();
        refresh_camera_hull((collect_env || collect_clearance) ? &env_cameras : nullptr);
        if (collect_env) {
            build_support_envelope(env_cameras);
        }
        if (collect_clearance) {
            build_camera_clearance(env_cameras);
        }
        if (!_topology_frozen && _splat_data && _params && _params->stop_refine > 0) {
            ensure_densification_info_shape();
        }
        sync_ray_depth();
        log_growth_policy();

        cancel_blob_seeding();
        // A point cloud that already fills the capacity leaves no room for seeds, so skip capturing views for them.
        // Also disable DoG BlobSeeder in LiDAR surfel mode: multi-view DoG peaks on sky/clouds/distant vehicles
        // produce floating bokeh blobs and puffballs when registered as Zone-B support; verified SLAM landmarks
        // (points3D_visual.ply) and native MRNF growth handle Zone-B cleanly.
        if (!_temporal_motion && !surfel_mode() && n > 0 &&
            (_params->max_cap <= 0 || static_cast<int64_t>(n) < int64_t{_params->max_cap})) {
            _blob_seeder = std::make_unique<BlobSeeder>(_splat_data->means());
        }
    }

    void MRNF::set_training_dataset(std::shared_ptr<CameraDataset> views) {
        const bool dataset_changed = (_views && _views != views);
        if (dataset_changed) {
            reset_exchange_state();
            _support_envelope.clear();
            _last_support_envelope_log.clear();
            _camera_clearance.clear();
            _last_camera_clearance_log.clear();
            if (_optimizer)
                _optimizer->set_signed_evidence_observer_buckets({});
            const int64_t steps = _optimizer ? _optimizer->get_step_count(ParamType::Means) : 0;
            _support_envelope_attempted = (steps > 0);
            _support_envelope_seed_synced = (steps > 0);
            _camera_clearance_attempted = (steps > 0);
            _camera_clearance_seed_synced = (steps > 0);
        }
        _views = std::move(views);
        refresh_capture_schedule();
        std::vector<SupportEnvelopeCameraSample> env_cameras;
        const bool collect_env = should_build_support_envelope();
        const bool collect_clearance = should_build_camera_clearance();
        refresh_camera_hull((collect_env || collect_clearance) ? &env_cameras : nullptr);
        if (collect_env) {
            build_support_envelope(env_cameras);
        }
        if (collect_clearance) {
            build_camera_clearance(env_cameras);
        }
        if (!_topology_frozen && _splat_data && _params && _params->stop_refine > 0) {
            ensure_densification_info_shape();
        }
        sync_ray_depth();
        log_growth_policy();
    }

    lfs::core::Tensor MRNF::edge_score_scratch(const int iter) {
        using namespace lfs::core;
        if (_topology_frozen || !_params || !_params->use_edge_map ||
            iter <= static_cast<int>(_params->start_refine) ||
            iter >= static_cast<int>(_params->stop_refine) ||
            !_splat_data || _splat_data->size() == 0) {
            return {};
        }

        const size_t n = static_cast<size_t>(_splat_data->size());
        if (!_edge_score_sum.is_valid() || _edge_score_sum.ndim() != 1 ||
            _edge_score_sum.numel() != n) {
            _edge_score_sum = zero_splat_vector(n, _splat_data->means().device());
            _edge_sample_count = 0;
        }
        if (!_edge_view_scores.is_valid() || _edge_view_scores.ndim() != 1 ||
            _edge_view_scores.numel() != n) {
            _edge_view_scores = zero_splat_vector(n, _splat_data->means().device());
        } else if (!_edge_view_scores_clean) {
            _edge_view_scores.zero_();
        }
        _edge_view_scores_clean = false;
        return _edge_view_scores;
    }

    void MRNF::on_edge_score_accumulated(const int iter) {
        if (!_params || !_params->use_edge_map ||
            iter <= static_cast<int>(_params->start_refine) ||
            iter >= static_cast<int>(_params->stop_refine) ||
            !_edge_view_scores.is_valid() || !_edge_score_sum.is_valid() ||
            _edge_view_scores.numel() != _edge_score_sum.numel()) {
            return;
        }

        // Match the old per-view estimator boundary: normalize each view's
        // splat vector independently, then apply the frozen mask in effect for
        // that sample before adding it to the persistent refine window.
        if (_edge_view_scores.device() == lfs::core::Device::CUDA &&
            _edge_score_sum.device() == lfs::core::Device::CUDA &&
            _edge_view_scores.dtype() == lfs::core::DataType::Float32 &&
            _edge_score_sum.dtype() == lfs::core::DataType::Float32 &&
            _edge_view_scores.numel() > 0) {
            const cudaStream_t s = lfs::core::getCurrentCUDAStream();
            const size_t n = static_cast<size_t>(_edge_view_scores.numel());
            _edge_view_scores.sync_to_stream(s);
            _edge_score_sum.sync_to_stream(s);
            const float median = kernels::launch_select_positive_median(
                _edge_view_scores.ptr<float>(), n, s);
            const float denom =
                (median > 0.0f && std::isfinite(median)) ? std::max(median, 1e-9f) : 0.0f;
            const auto frozen_mask = make_frozen_mask(*_splat_data, n, _edge_view_scores.device());
            if (frozen_mask.is_valid()) {
                frozen_mask.sync_to_stream(s);
            }
            mrnf_strategy::launch_normalize_accumulate_and_zero_edge_scores(
                _edge_view_scores.ptr<float>(),
                _edge_score_sum.ptr<float>(),
                frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
                frozen_mask.is_valid() ? frozen_mask.numel() : 0,
                denom,
                n,
                s);
            _edge_view_scores.set_stream(s);
            _edge_score_sum.set_stream(s);
            _edge_view_scores_clean = true;
        } else {
            normalize_by_positive_median_inplace(_edge_view_scores);
            zero_frozen_scores_inplace(*_splat_data, _edge_view_scores);
            _edge_score_sum.add_(_edge_view_scores);
            _edge_view_scores_clean = false;
        }
        ++_edge_sample_count;
        publish_vram_attribution();
    }

    void MRNF::on_edge_score_accumulated_sparse(
        const int iter,
        const uint32_t* visible_indices,
        const size_t n_visible,
        void* stream) {
        if (!_params || !_params->use_edge_map ||
            iter <= static_cast<int>(_params->start_refine) ||
            iter >= static_cast<int>(_params->stop_refine) ||
            !_edge_view_scores.is_valid() || !_edge_score_sum.is_valid() ||
            _edge_view_scores.numel() != _edge_score_sum.numel()) {
            return;
        }
        if (visible_indices == nullptr) {
            on_edge_score_accumulated(iter);
            return;
        }
        if (n_visible > 0) {
            const cudaStream_t s =
                stream != nullptr ? static_cast<cudaStream_t>(stream) : lfs::core::getCurrentCUDAStream();
            const size_t n = static_cast<size_t>(_splat_data->size());
            const auto frozen_mask = make_frozen_mask(*_splat_data, n, _splat_data->means().device());
            _edge_view_scores.sync_to_stream(s);
            _edge_score_sum.sync_to_stream(s);
            if (frozen_mask.is_valid()) {
                frozen_mask.sync_to_stream(s);
            }
            kernels::launch_normalize_and_accumulate_edge_scores_sparse(
                _edge_view_scores.ptr<float>(),
                _edge_score_sum.ptr<float>(),
                frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
                frozen_mask.is_valid() ? frozen_mask.numel() : 0,
                visible_indices,
                n_visible,
                s);
            _edge_view_scores.set_stream(s);
            _edge_score_sum.set_stream(s);
        }
        _edge_view_scores_clean = true;
        ++_edge_sample_count;
        publish_vram_attribution();
    }

    bool MRNF::fold_step_stats_sparse(
        const int backward_iter,
        const uint32_t* visible_indices,
        const size_t n_visible,
        void* stream) {
        using namespace lfs::core;
        const int fold_iter = backward_iter + 1;
        if (_topology_frozen || !_params || !_splat_data || visible_indices == nullptr ||
            fold_iter >= static_cast<int>(_params->stop_refine)) {
            return false;
        }
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0) {
            return false;
        }
        auto& info = _splat_data->_densification_info;
        if (!_refine_weight_max.is_valid() || _refine_weight_max.numel() != n ||
            !info.is_valid() || info.ndim() != 2 ||
            info.shape()[0] < densification_row_count() || info.shape()[1] != n) {
            return false;
        }
        const bool do_peak = peak_rows_on();
        if (do_peak && (!_blend_peak.is_valid() || _blend_peak.numel() != n ||
                        !_step_blend_peak.is_valid() || _step_blend_peak.numel() != n ||
                        !_renders.is_valid() || _renders.numel() != n)) {
            return false;
        }

        float* coverage_views = nullptr;
        if (growth_exchange_active(fold_iter)) {
            if (!_exchange_window_views.is_valid() || _exchange_window_views.numel() != n) {
                _exchange_window_views = Tensor::zeros({n}, _splat_data->means().device());
            }
            coverage_views = _exchange_window_views.ptr<float>();
        }

        float inv_peak_scale = 1.0f;
        if (do_peak) {
            const double half_life = peak_half_life_steps();
            _blend_peak_scale *= std::pow(0.5, 1.0 / half_life);
            if (_blend_peak_scale < 1e-3) {
                flush_blend_peak_scale();
            }
            inv_peak_scale = static_cast<float>(1.0 / _blend_peak_scale);
        }

        if (n_visible > 0) {
            const cudaStream_t s =
                stream != nullptr ? static_cast<cudaStream_t>(stream) : getCurrentCUDAStream();
            const auto frozen_mask = make_frozen_mask(*_splat_data, n, _splat_data->means().device());
            _refine_weight_max.sync_to_stream(s);
            info.sync_to_stream(s);
            if (_exchange_window_views.is_valid() && coverage_views != nullptr) {
                _exchange_window_views.sync_to_stream(s);
            }
            if (frozen_mask.is_valid()) {
                frozen_mask.sync_to_stream(s);
            }
            if (do_peak) {
                _step_blend_peak.sync_to_stream(s);
                _blend_peak.sync_to_stream(s);
                _renders.sync_to_stream(s);
            }
            mrnf_strategy::launch_fold_step_stats_sparse(
                visible_indices,
                n_visible,
                _refine_weight_max.ptr<float>(),
                info.ptr<float>(),
                coverage_views,
                frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
                frozen_mask.is_valid() ? frozen_mask.numel() : 0,
                do_peak ? _step_blend_peak.ptr<float>() : nullptr,
                do_peak ? _blend_peak.ptr<float>() : nullptr,
                do_peak ? _renders.ptr<float>() : nullptr,
                inv_peak_scale,
                n,
                s);
            _refine_weight_max.set_stream(s);
            info.set_stream(s);
            if (_exchange_window_views.is_valid() && coverage_views != nullptr) {
                _exchange_window_views.set_stream(s);
            }
            if (do_peak) {
                _step_blend_peak.set_stream(s);
                _blend_peak.set_stream(s);
                _renders.set_stream(s);
            }
        }
        _step_stats_folded_sparse = true;
        return true;
    }

    bool MRNF::prepare_fastgs_fused_mrnf_hooks(
        const int backward_iter,
        const bool allow_noise,
        void* stream,
        FastGSFusedMrnfHooks& out) {
        using namespace lfs::core;
        out = FastGSFusedMrnfHooks{};
        const int fold_iter = backward_iter + 1;
        if (_topology_frozen || !_params || !_splat_data || fold_iter >= static_cast<int>(_params->stop_refine)) {
            return false;
        }
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0) {
            return false;
        }
        auto& info = _splat_data->_densification_info;
        if (!_refine_weight_max.is_valid() || _refine_weight_max.numel() != n ||
            !info.is_valid() || info.ndim() != 2 ||
            info.shape()[0] < densification_row_count() || info.shape()[1] != n) {
            return false;
        }
        const bool do_peak = peak_rows_on();
        if (do_peak && (!_blend_peak.is_valid() || _blend_peak.numel() != n ||
                        !_step_blend_peak.is_valid() || _step_blend_peak.numel() != n ||
                        !_renders.is_valid() || _renders.numel() != n)) {
            return false;
        }

        float* coverage_views = nullptr;
        if (growth_exchange_active(fold_iter)) {
            if (!_exchange_window_views.is_valid() || _exchange_window_views.numel() != n) {
                _exchange_window_views = Tensor::zeros({n}, _splat_data->means().device());
            }
            coverage_views = _exchange_window_views.ptr<float>();
        }

        // The decayed scale is only committed once the sparse backward consumed the fold.
        // A flush keeps the represented peaks unchanged, so it may run ahead of the commit.
        const double half_life = peak_half_life_steps();
        double next_scale = _blend_peak_scale;
        float inv_peak_scale = 1.0f;
        if (do_peak) {
            next_scale = _blend_peak_scale * std::pow(0.5, 1.0 / half_life);
            if (next_scale < 1e-3) {
                flush_blend_peak_scale();
                next_scale = _blend_peak_scale * std::pow(0.5, 1.0 / half_life);
            }
            inv_peak_scale = static_cast<float>(1.0 / next_scale);
        }

        const cudaStream_t s = stream != nullptr ? static_cast<cudaStream_t>(stream) : getCurrentCUDAStream();
        auto frozen_mask = make_frozen_mask(*_splat_data, n, _splat_data->means().device());
        _refine_weight_max.sync_to_stream(s);
        info.sync_to_stream(s);
        if (coverage_views != nullptr) {
            _exchange_window_views.sync_to_stream(s);
        }
        if (frozen_mask.is_valid()) {
            frozen_mask.sync_to_stream(s);
        }
        if (do_peak) {
            _step_blend_peak.sync_to_stream(s);
            _blend_peak.sync_to_stream(s);
            _renders.sync_to_stream(s);
        }

        auto& fold = out.fold;
        fold.refine_weight = _refine_weight_max.ptr<float>();
        fold.densification_info = info.ptr<float>();
        fold.coverage_views = coverage_views;
        fold.frozen_mask = frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr;
        fold.frozen_n = frozen_mask.is_valid() ? frozen_mask.numel() : 0;
        fold.step_peak = do_peak ? _step_blend_peak.ptr<float>() : nullptr;
        fold.peak = do_peak ? _blend_peak.ptr<float>() : nullptr;
        fold.renders = do_peak ? _renders.ptr<float>() : nullptr;
        fold.inv_peak_scale = inv_peak_scale;
        fold.hold_invisible_means = persistent_growth();
        fold.n_primitives = n;
        out.next_blend_peak_scale = next_scale;
        out.fold_prepared = true;

        // The next post_backward injects mean noise on these rows with the means rate that
        // step(backward_iter) sets: apply it right after the rows' Adam update instead.
        if (allow_noise && _bounds_valid && _optimizer && static_cast<size_t>(backward_iter) < _params->iterations) {
            const double scaled_next_mean_lr =
                next_mean_lr(backward_iter) * static_cast<double>(_bounds.median_size);
            const float lr_mean = static_cast<float>(scaled_next_mean_lr);
            const float noise_weight = _params->means_noise_weight;
            auto& noise = out.noise;
            const double scale = static_cast<double>(lr_mean) * static_cast<double>(noise_weight);
            noise.enabled = !(std::isfinite(scale) && scale < 1e-12);
            float max_logit = std::numeric_limits<float>::infinity();
            if (std::isfinite(scale) && scale > 0.0) {
                const double p_min = std::pow(1e-12 / scale, 1.0 / 150.0);
                if (p_min > 0.0 && p_min < 1.0 - 1e-4) {
                    max_logit = static_cast<float>(std::log((1.0 - p_min) / p_min)) + 1e-2f;
                }
            }
            noise.max_logit = max_logit;
            noise.lr_mean_noise_weight = lr_mean * noise_weight;
            noise.median_scale = _bounds.median_size;
            noise.vis_count = info.ptr<float>() + 2 * n;
            noise.frozen_mask = fold.frozen_mask;
            noise.frozen_mask_size = fold.frozen_n;
            noise.seed = (uint64_t{1} << 32) + static_cast<uint64_t>(backward_iter + 1);
            out.noise_prepared = true;
        }
        out.frozen_mask_keepalive = std::move(frozen_mask);
        return true;
    }

    void MRNF::commit_fastgs_fused_mrnf_hooks(const FastGSFusedMrnfHooks& prepared, void* stream) {
        using namespace lfs::core;
        if (!prepared.fold_prepared) {
            return;
        }
        const cudaStream_t s = stream != nullptr ? static_cast<cudaStream_t>(stream) : getCurrentCUDAStream();
        _blend_peak_scale = prepared.next_blend_peak_scale;
        _refine_weight_max.set_stream(s);
        _splat_data->_densification_info.set_stream(s);
        if (prepared.fold.coverage_views != nullptr && _exchange_window_views.is_valid()) {
            _exchange_window_views.set_stream(s);
        }
        if (prepared.fold.peak != nullptr) {
            _step_blend_peak.set_stream(s);
            _blend_peak.set_stream(s);
            _renders.set_stream(s);
        }
        _step_stats_folded_sparse = true;
        _noise_injected_fused = prepared.noise_prepared;
    }

    void MRNF::pre_step(int iter, RenderOutput& render_output) {
        (void)render_output;
        publish_vram_attribution();
        _precomputed_edge_scores = lfs::core::Tensor();
        _edge_precompute_valid = false;

        if (!_params || !_params->use_edge_map || iter >= static_cast<int>(_params->stop_refine)) {
            reset_edge_accumulator();
            publish_vram_attribution();
            return;
        }

        if (!is_refining(iter)) {
            return;
        }

        if (_edge_sample_count <= 0 ||
            !_edge_score_sum.is_valid() ||
            _edge_score_sum.ndim() != 1 ||
            _edge_score_sum.numel() != static_cast<size_t>(_splat_data->size())) {
            reset_edge_accumulator();
            publish_vram_attribution();
            return;
        }

        // FastGS strategy hooks run at iteration start. Close and move the
        // completed [previous-refine, iter) window here, before this iteration's
        // main backward can request a scratch vector. Iteration iter therefore
        // starts the next window after refinement/topology mutation.
        const int completed_views = std::exchange(_edge_sample_count, 0);
        _precomputed_edge_scores = std::move(_edge_score_sum);
        _edge_view_scores = lfs::core::Tensor();
        _edge_view_scores_clean = false;
        _precomputed_edge_scores.sync_to_stream(lfs::core::getCurrentCUDAStream());
        _precomputed_edge_scores.div_(static_cast<float>(completed_views));
        zero_frozen_scores_inplace(*_splat_data, _precomputed_edge_scores);
        _edge_precompute_valid = true;
        publish_vram_attribution();
    }

    size_t MRNF::densification_row_count() const {
        // The view mean needs this view's coverage on its own: row 0 then holds one view, row 2
        // the window coverage and row 3 the count of views with error.
        return 4;
    }

    void MRNF::ensure_densification_info_shape() {
        const size_t n = static_cast<size_t>(_splat_data->size());
        ensure_densification_info_shape_inplace(
            _splat_data->_densification_info,
            n,
            _splat_data->means().device(),
            densification_row_count());
        if (_params) {
            const size_t cap = _params->max_cap > 0 ? static_cast<size_t>(_params->max_cap) : 0;
            ensure_max_screen_share_shape(*_splat_data, n, cap);
            const float limit = _params->max_screen_share;
            if (_optimizer && !_params->gut && persistent_growth() &&
                _splat_data->_max_screen_share.is_valid() &&
                screen_share_cap_active(limit) && _projection_limit < limit) {
                // Use the midpoint in the hinge's log domain so oversized splats are bounded
                // without prematurely shrinking supported wide-angle geometry before subdivision.
                _optimizer->set_screen_share_cap(_splat_data->_max_screen_share.ptr<float>(), static_cast<int>(n),
                                                 std::sqrt(_projection_limit * limit), _params->screen_share_penalty);
            } else {
                publish_screen_share_cap(_optimizer.get(), *_splat_data, *_params);
            }
            if (_optimizer) {
                _optimizer->set_collect_projected_screen_share(
                    _params->gut && screen_share_cap_active(_params->max_screen_share));
            }
        }
    }

    void MRNF::reset_edge_accumulator() {
        _edge_score_sum = lfs::core::Tensor();
        _edge_view_scores = lfs::core::Tensor();
        _edge_sample_count = 0;
        _edge_view_scores_clean = false;
    }

    void MRNF::publish_vram_attribution() noexcept {
        try {
            auto& profiler = lfs::diagnostics::VramProfiler::instance();
            const bool publish_live = profiler.enabled();
            const bool publish_bench = PerfBenchCollector::enabled();
            if (!publish_live && !publish_bench) {
                return;
            }

            std::size_t strategy_required = 0;
            std::size_t strategy_allocated = 0;
            const auto account_tensor = [&](const std::string_view name,
                                            const lfs::core::Tensor& tensor) {
                const auto required = tensor_vram_required_bytes(tensor);
                const auto allocated = tensor_vram_allocated_bytes(tensor);
                strategy_required += required;
                strategy_allocated += allocated;
                if (publish_live) {
                    publish_required_allocated_pair(profiler, name, required, allocated);
                }
            };

            account_tensor("refine_weight_max", _refine_weight_max);
            account_tensor("free_mask", _free_mask);
            account_tensor("refine_counts_device", _refine_counts_dev);
            account_tensor("edge.precomputed_scores", _precomputed_edge_scores);
            account_tensor("edge.score_sum", _edge_score_sum);
            account_tensor("edge.view_scores", _edge_view_scores);
            account_tensor("far_field_mask", _far_field_mask);
            account_tensor("ray_depth_state", _ray_depth_state);
            account_tensor("signed_evidence", _signed_evidence);

            _strategy_required_peak_bytes =
                std::max(_strategy_required_peak_bytes, strategy_required);
            _strategy_allocated_peak_bytes =
                std::max(_strategy_allocated_peak_bytes, strategy_allocated);

            _densify_n_required_peak_bytes = std::max(
                _densify_n_required_peak_bytes, _densify_n_scratch.required_bytes());
            _densify_n_allocated_peak_bytes = std::max(
                _densify_n_allocated_peak_bytes, _densify_n_scratch.resident_bytes());
            if (publish_live) {
                publish_required_allocated_pair(
                    profiler, "strategy_peak", _strategy_required_peak_bytes,
                    _strategy_allocated_peak_bytes);
                publish_required_allocated_pair(
                    profiler, "densify_n_scratch", _densify_n_required_peak_bytes,
                    _densify_n_allocated_peak_bytes);
                publish_required_allocated_pair(
                    profiler, "densify_child", _densify_child_required_peak_bytes,
                    _densify_child_allocated_peak_bytes);
            }

            if (publish_bench) {
                auto& bench = PerfBenchCollector::instance();
                bench.set_mrnf_strategy_bytes(_strategy_required_peak_bytes,
                                              _strategy_allocated_peak_bytes);
                bench.set_mrnf_densify_n_bytes(_densify_n_required_peak_bytes,
                                               _densify_n_allocated_peak_bytes);
                bench.set_mrnf_densify_child_bytes(_densify_child_required_peak_bytes,
                                                   _densify_child_allocated_peak_bytes);
            }
        } catch (...) {
            // Attribution must never alter the training control path.
        }
    }

    void MRNF::post_render(int iter, RenderOutput& render_output) {
        if (iter == 1 && (!_support_envelope_seed_synced || !_camera_clearance_seed_synced) && _params &&
            _params->bg_mode == lfs::core::param::BackgroundMode::Skysphere) {
            _support_envelope_seed_synced = true;
            _support_envelope_attempted = false;
            _support_envelope.clear();
            _camera_clearance_seed_synced = true;
            _camera_clearance_attempted = false;
            _camera_clearance.clear();
            std::vector<SupportEnvelopeCameraSample> env_cameras;
            const bool collect_env = should_build_support_envelope();
            const bool collect_clearance = should_build_camera_clearance();
            if (collect_env || collect_clearance) {
                refresh_camera_hull(&env_cameras);
                if (collect_env)
                    build_support_envelope(env_cameras);
                if (collect_clearance)
                    build_camera_clearance(env_cameras);
            }
            sync_ray_depth();
        }
        const auto& seed_image = render_output.stable_target_image.is_valid() ? render_output.stable_target_image
                                                                              : render_output.target_image;
        if (_blob_seeder && _coarse_resolution_cap >= 1.0f && render_output.camera &&
            iter < static_cast<int>(_params->grow_until_iter) &&
            is_cuda_image(seed_image)) {
            _blob_seeder->capture(*render_output.camera, squeeze_leading_ones(seed_image));
            ++_full_res_blob_views_seen;
            _full_res_blob_view_uids.insert(render_output.camera->uid());
        }
    }

    void MRNF::post_backward(int iter, RenderOutput& /*render_output*/) {
        LOG_TIMER("MRNF::post_backward");
        using namespace lfs::core;
        const bool already_folded_sparse = std::exchange(_step_stats_folded_sparse, false);
        const bool noise_injected_fused = std::exchange(_noise_injected_fused, false);

        // The only degree-bump site is post-commit when refining,
        // otherwise immediately. Respect explicit SH intervals on all captures.
        // On refining steps, bump after refine() so densify/commit sees the prior
        // degree and the next forward first samples rest SH on a stable model.
        const bool refining_this_iter = is_refining(iter);
        const int degree = _splat_data->get_active_sh_degree();
        const bool scheduled_degree = _schedule.paced_growth && _params->sh_degree_interval == 1 &&
                                      degree >= 0 && degree < 3;
        const bool degree_bump_due = scheduled_degree ? iter >= _schedule.sh_promotions[degree]
                                                      : iter % _params->sh_degree_interval == 0;

        if (!_topology_frozen && _params->stop_refine > 0 &&
            iter == static_cast<int>(_params->stop_refine)) {
            const RefineVramWindow vram_window(*_splat_data, _optimizer.get());
            SizeBucketedPool::instance().trim_exact_cache();
            flush_blend_peak_scale();
            const cudaStream_t cur_stream = getCurrentCUDAStream();
            if (_optimizer) {
                _optimizer->flush_lazy_adam(cur_stream);
            }
            if (_refine_weight_max.is_valid())
                _refine_weight_max.sync_to_stream(cur_stream);
            if (_splat_data->_densification_info.is_valid())
                _splat_data->_densification_info.sync_to_stream(cur_stream);
            if (_exchange_window_views.is_valid())
                _exchange_window_views.sync_to_stream(cur_stream);
            if (_renders.is_valid())
                _renders.sync_to_stream(cur_stream);
            if (_splat_data->_max_screen_share.is_valid() &&
                _splat_data->_max_screen_share.numel() > 0) {
                _splat_data->_max_screen_share.sync_to_stream(cur_stream);
                if (_optimizer && _optimizer->last_execution_stream() != nullptr) {
                    waitForCUDAStream(cur_stream, _optimizer->last_execution_stream());
                }
            }
            const size_t n_stop = static_cast<size_t>(_splat_data->size());
            update_persistent_screen_share(n_stop, cur_stream);
            if (!already_folded_sparse && n_stop > 0) {
                fold_step_stats_dense(iter);
            }
            const size_t pruned_at_stop = prune_at_step(iter, /*flush_peaks=*/true);
            // Perform one final validated replacement-only refill before discarding
            // peak and coverage evidence so reclaimed or preexisting free slots are
            // refilled into high-need visible surfaces instead of staying empty in polish.
            if (iter > static_cast<int>(_params->start_refine) &&
                n_stop > 0 &&
                _refine_weight_max.is_valid() && _refine_weight_max.numel() == n_stop &&
                _splat_data->_densification_info.is_valid() &&
                _splat_data->_densification_info.ndim() == 2 &&
                _splat_data->_densification_info.shape()[0] >= densification_row_count() &&
                _splat_data->_densification_info.shape()[1] == n_stop &&
                (pruned_at_stop > 0 || trainable_free_count() > 0)) {
                if (persistent_growth() && _opportunity_error.is_valid() &&
                    _opportunity_error.numel() == n_stop) {
                    update_exchange_importance();
                } else {
                    average_refine_error_over_views();
                }
                (void)grow_and_split(iter, static_cast<int>(pruned_at_stop), compute_refine_candidates(),
                                     /*exchange_quota=*/0, /*replace_only=*/true);
                enforce_max_cap();
                ensure_mean_step_far_mask();
                sync_ray_depth();
            }
            _splat_data->_densification_info = Tensor::empty({0});
            _splat_data->_max_screen_share = Tensor::empty({0});
            publish_screen_share_cap(_optimizer.get(), *_splat_data, *_params);
            _precomputed_edge_scores = Tensor();
            _edge_precompute_valid = false;
            reset_edge_accumulator();
            // Topology freeze safety net: re-encode if the stop_refine step still
            // holds float SH (every regular refine already commits). is_refining()
            // classifies this boundary as an exclusive mutation step even when it
            // is off cadence, so Trainer holds render_mutex_ across this commit.
            if (lfs::core::sh_value_quant::enabled() &&
                _splat_data->shN().is_valid() &&
                _splat_data->shN().dtype() == lfs::core::DataType::Float32) {
                lfs::training::sh_value::commit_shN_after_mutation(*_splat_data);
            }
            _refine_weight_max = Tensor();
            _densify_n_scratch.release();
            reset_exchange_state();
            _blend_peak = Tensor();
            _step_blend_peak = Tensor();
            _renders = Tensor();
            _persistent_screen_share = Tensor();
            if (_optimizer)
                _optimizer->set_signed_evidence({});
            _topology_frozen = true;
            if (!surfel_mode() && !_params->gut &&
                _params->iterations > _params->stop_refine) {
                reset_polish_audit_buffers();
            } else {
                _signed_evidence = Tensor();
                _window_contrib_views = Tensor();
                _window_expected_alpha = Tensor();
                _polish_window_vis = Tensor();
                _polish_blend_peak = Tensor();
                _polish_audit_steps = 0;
            }
            assert(!_refine_weight_max.is_valid());
            assert(_densify_n_scratch.resident_bytes() == 0);
            Tensor::trim_memory_pool();
            publish_vram_attribution();
        }

        if (iter >= static_cast<int>(_params->stop_refine)) {
            if (_topology_frozen && iter > static_cast<int>(_params->stop_refine)) {
                ++_polish_audit_steps;
            }
            const int mid_iter = polish_midpoint_iter();
            const bool do_polish_mid =
                _topology_frozen && !surfel_mode() && !_params->gut &&
                mid_iter > 0 && iter == mid_iter;
            const bool do_final_prune =
                _params->stop_refine > 0 &&
                iter == static_cast<int>(_params->iterations) &&
                iter > static_cast<int>(_params->stop_refine);
            if (do_polish_mid) {
                prune_at_step(iter, /*flush_peaks=*/false);
                reset_polish_audit_buffers();
            } else if (do_final_prune) {
                prune_at_step(iter, /*flush_peaks=*/false);
            }
            // Still honor a late degree schedule after topology freeze (no-op
            // once at max). Metadata-only on q16.
            if (degree_bump_due) {
                _splat_data->increment_sh_degree();
            }
            publish_vram_attribution();
            return;
        }

        ensure_densification_info_shape();

        const size_t n = static_cast<size_t>(_splat_data->size());
        const auto& info = _splat_data->_densification_info;

        assert(info.is_valid());
        assert(info.ndim() == 2);
        assert(info.shape()[0] >= densification_row_count());
        assert(info.shape()[1] == n);

        if (!already_folded_sparse) {
            if (_refine_weight_max.numel() == n) {
                fold_step_stats_dense(iter);
            } else {
                if (info.is_valid() && info.numel() > 0) {
                    _splat_data->_densification_info.zero_();
                }
                if (peak_rows_on()) {
                    fold_blend_peak();
                }
            }
        }

        if (_bounds_valid && !noise_injected_fused) {
            inject_noise(iter);
        }

        if (refining_this_iter) {
            refine(iter);
            _precomputed_edge_scores = Tensor();
            _edge_precompute_valid = false;
        }
        if (degree_bump_due) {
            _splat_data->increment_sh_degree();
        }
        publish_vram_attribution();
    }

    void MRNF::for_each_gaussian_row(const std::function<void(lfs::core::Tensor&)>& visit) {
        flush_blend_peak_scale();
        for (auto* rows : {&_refine_weight_max, &_rendered_count, &_window_contrib_views,
                           &_window_expected_alpha, &_polish_window_vis, &_polish_blend_peak,
                           &_precomputed_edge_scores, &_edge_score_sum,
                           &_free_mask, &_opportunity_error, &_exchange_importance_sum, &_exchange_birth,
                           &_exchange_view_count, &_exchange_window_views, &_far_field_mask,
                           &_planar_surfel_mask, &_ray_depth_state, &_signed_evidence,
                           &_blend_peak, &_step_blend_peak, &_renders, &_persistent_screen_share}) {
            visit(*rows);
        }
        if (_temporal_motion)
            _temporal_motion->for_each_row_tensor(visit);
    }

    int MRNF::polish_midpoint_iter() const noexcept {
        if (!_params || _params->stop_refine == 0 ||
            _params->iterations <= _params->stop_refine + 200u) {
            return -1;
        }
        return static_cast<int>(_params->stop_refine + (_params->iterations - _params->stop_refine) / 2u);
    }

    void MRNF::reset_polish_audit_buffers() {
        _polish_audit_steps = 0;
        if (!_splat_data || !_params || surfel_mode() || _params->gut) {
            _window_contrib_views = lfs::core::Tensor();
            _window_expected_alpha = lfs::core::Tensor();
            _polish_window_vis = lfs::core::Tensor();
            _polish_blend_peak = lfs::core::Tensor();
            return;
        }
        const size_t n = static_cast<size_t>(_splat_data->size());
        const size_t cap = splat_reserved_capacity(*_splat_data);
        const auto dev = _splat_data->means().device();
        reset_vector_buffer(_rendered_count, n, dev, cap);
        reset_vector_buffer(_window_contrib_views, n, dev, cap);
        reset_vector_buffer(_window_expected_alpha, n, dev, cap);
        reset_vector_buffer(_polish_window_vis, n, dev, cap);
        reset_vector_buffer(_polish_blend_peak, n, dev, cap);
    }

    bool MRNF::is_refining(int iter) const {
        const int stop_refine = static_cast<int>(_params->stop_refine);
        if (stop_refine > 0 &&
            (iter == stop_refine ||
             (iter == static_cast<int>(_params->iterations) && iter > stop_refine))) {
            return true;
        }
        if (!surfel_mode() && !_params->gut) {
            const int mid_iter = polish_midpoint_iter();
            if (mid_iter > 0 && iter == mid_iter) {
                return true;
            }
        }
        return (iter < stop_refine &&
                iter > static_cast<int>(_params->start_refine) &&
                iter % _params->refine_every == 0);
    }

    size_t MRNF::prune_at_step(const int iter, const bool flush_peaks) {
        if (!_splat_data || _splat_data->size() == 0 || !_optimizer)
            return 0;
        if (flush_peaks)
            flush_blend_peak_scale();
        const lfs::core::Tensor prune_mask = build_prune_mask(iter);
        const size_t pruned_count = prune_mask.is_valid() ? prune_mask.count_nonzero() : 0;
        if (pruned_count > 0) {
            soft_delete_rows(compact_bool_indices(prune_mask, pruned_count));
            LOG_INFO("MRNF prune at step {} removed {} rows, {} live", iter, pruned_count, active_count());
            LFS_COUNTER_ADD("strategy.mrnf.pruned", static_cast<int64_t>(pruned_count));
        }
        return pruned_count;
    }

    lfs::core::Tensor MRNF::build_prune_mask(const int iter) {
        using namespace lfs::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        auto raw_opacities = _splat_data->opacity_raw();
        if (raw_opacities.ndim() == 2 && raw_opacities.shape()[1] == 1)
            raw_opacities = raw_opacities.squeeze(-1);
        const auto& means = _splat_data->means();
        const auto& log_scales = _splat_data->scaling_raw();
        const auto& rotations = _splat_data->rotation_raw();
        assert(raw_opacities.numel() == n);
        assert(means.shape()[0] == n && means.shape()[1] == 3);
        assert(log_scales.shape()[0] == n && log_scales.shape()[1] == 3);
        assert(rotations.shape()[0] == n && rotations.shape()[1] == 4);

        // Normal regularization intentionally flattens one axis. A thin
        // surface still has useful extent; prune only if every axis collapses
        // or the row is non-finite / degenerate / sub-raster.
        auto prune_mask = Tensor::empty({n}, means.device(), DataType::Bool);
        pruning::launch_compute_mrnf_hard_invalid_mask(
            means.ptr<float>(),
            log_scales.ptr<float>(),
            rotations.ptr<float>(),
            raw_opacities.ptr<float>(),
            prune_mask.ptr<uint8_t>(),
            n,
            MRNF_RAW_OPACITY_PRUNE_THRESHOLD,
            MRNF_LOG_MIN_SCALE_THRESHOLD);

        // Recycle dead low-importance ghosts whose running peak blend weight stayed below
        // MRNF_GHOST_PEAK_THRESHOLD after enough rendered views (sparing newborns, occluded
        // backing with renders < grace, and real high-peak edges/twigs). Post-freeze final
        // polish only removes hard-invalid rows above so low-opacity backing splats are never
        // wiped after replacement is no longer possible.
        const bool at_stop_refine =
            _params->stop_refine > 0 && iter == static_cast<int>(_params->stop_refine);
        if (peak_rows_on() &&
            _blend_peak.is_valid() && _blend_peak.numel() == n &&
            _renders.is_valid() && _renders.numel() == n) {
            if (iter >= _schedule.ghost_prune_start) {
                flush_blend_peak_scale();
                const Tensor dead_ghost = (raw_opacities < MRNF_GHOST_RAW_OPACITY_THRESHOLD)
                                              .logical_and(_blend_peak < MRNF_GHOST_PEAK_THRESHOLD)
                                              .logical_and(_renders >= MRNF_GHOST_MIN_RENDERS);
                prune_mask = prune_mask.logical_or(dead_ghost);
            }
            // Capacity-independent removal of demonstrably occluded underground blobs and
            // demonstrably occluded giant volumetric backing clouds (runs even below 98%
            // capacity and performs a final pre-freeze audit at stop_refine even on early stops).
            const int cloud_prune_start =
                std::max(_schedule.ghost_prune_start, static_cast<int>(_params->iterations / 4u));
            if (!surfel_mode() && (iter >= cloud_prune_start || at_stop_refine) &&
                means.device() == Device::CUDA && log_scales.device() == Device::CUDA) {
                if (iter < _schedule.ghost_prune_start) {
                    flush_blend_peak_scale();
                }
                if (at_stop_refine || !std::isfinite(_covered_log_size_floor)) {
                    update_covered_size_floor(prune_mask);
                }
                mrnf_strategy::OccludedCloudFilterParams cloud_filter{};
                const bool have_cloud = make_cloud_filter_params(n, cloud_filter);
                const bool have_env = _support_envelope.valid();
                if (have_cloud || have_env) {
                    const cudaStream_t cur_s = getCurrentCUDAStream();
                    const float* se_ptr = signed_evidence_ptr(n);
                    if (se_ptr != nullptr)
                        _signed_evidence.sync_to_stream(cur_s);
                    mrnf_strategy::SupportEnvelopeParams env_params{};
                    if (have_env) {
                        _support_envelope.grid().sync_to_stream(cur_s);
                        if (_support_envelope.observer_uvh_dev().is_valid())
                            _support_envelope.observer_uvh_dev().sync_to_stream(cur_s);
                        env_params = _support_envelope.kernel_params();
                    }
                    const float* proj_ptr =
                        (_rendered_count.is_valid() && _rendered_count.device() == Device::CUDA &&
                         _rendered_count.numel() == n)
                            ? _rendered_count.ptr<float>()
                            : nullptr;
                    if (proj_ptr != nullptr)
                        _rendered_count.sync_to_stream(cur_s);
                    const float* win_err_ptr =
                        (_refine_weight_max.is_valid() && _refine_weight_max.device() == Device::CUDA &&
                         _refine_weight_max.numel() == n)
                            ? _refine_weight_max.ptr<float>()
                            : nullptr;
                    if (win_err_ptr != nullptr)
                        _refine_weight_max.sync_to_stream(cur_s);
                    const bool use_planar = _planar_surfel_mask.is_valid() && _planar_surfel_mask.numel() == n;
                    Tensor unsupported_mask = Tensor::zeros_bool({n}, Device::CUDA);
                    mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
                        means.ptr<float>(),
                        log_scales.ptr<float>(),
                        raw_opacities.ptr<float>(),
                        _blend_peak.ptr<float>(),
                        _renders.ptr<float>(),
                        proj_ptr,
                        win_err_ptr,
                        se_ptr,
                        use_planar ? _planar_surfel_mask.ptr<bool>() : nullptr,
                        use_planar ? _planar_surfel_mask.numel() : 0,
                        have_env ? &env_params : nullptr,
                        have_cloud ? &cloud_filter : nullptr,
                        _covered_log_size_floor,
                        at_stop_refine,
                        n,
                        unsupported_mask.ptr<bool>());
                    prune_mask = prune_mask.logical_or(unsupported_mask);
                }
            }
            // In LiDAR surfel mode, NEVER prune LiDAR-supported / solid-band surfels via
            // _renders <= 0 (on large multi-thousand-view captures, newly relocated surfels on
            // rarely-sampled vaults, cornices, and poles start with _renders == 0). Only at the
            // final refine (stop_refine), prune non-supported rows that were never rendered once.
            if (iter >= _schedule.ghost_prune_start && surfel_mode() &&
                at_stop_refine &&
                iter > static_cast<int>(_params->grow_until_iter) &&
                _raw_support_mask.is_valid() && _raw_support_mask.numel() == n) {
                const Tensor never_rendered_unsupported =
                    (_renders <= 0.0f).logical_and(_raw_support_mask.logical_not());
                prune_mask = prune_mask.logical_or(never_rendered_unsupported);
            }
        } else if (_topology_frozen && !surfel_mode() && !_params->gut &&
                   _polish_audit_steps >= 64 &&
                   (!serv_stage2_enabled() ||
                    (_signed_evidence.is_valid() && _signed_evidence.device() == Device::CUDA &&
                     _signed_evidence.ndim() == 2 && _signed_evidence.shape()[0] == n &&
                     _signed_evidence.shape()[1] ==
                         static_cast<size_t>(signed_evidence::kStateStride))) &&
                   _polish_blend_peak.is_valid() && _polish_blend_peak.device() == Device::CUDA &&
                   _polish_blend_peak.numel() == n &&
                   _window_contrib_views.is_valid() && _window_contrib_views.device() == Device::CUDA &&
                   _window_contrib_views.numel() == n &&
                   _rendered_count.is_valid() && _rendered_count.device() == Device::CUDA &&
                   _rendered_count.numel() == n &&
                   means.device() == Device::CUDA && log_scales.device() == Device::CUDA) {
            const bool is_terminal = iter >= static_cast<int>(_params->iterations);
            if (!std::isfinite(_covered_log_size_floor)) {
                update_covered_size_floor(prune_mask);
            }
            mrnf_strategy::OccludedCloudFilterParams cloud_filter{};
            const bool have_cloud = make_polish_cloud_filter_params(n, is_terminal, cloud_filter);
            const bool have_env = _support_envelope.valid();
            if (have_cloud || have_env) {
                const cudaStream_t cur_s = getCurrentCUDAStream();
                const float* se_ptr =
                    (_signed_evidence.is_valid() && _signed_evidence.device() == Device::CUDA &&
                     _signed_evidence.ndim() == 2 && _signed_evidence.shape()[0] == n &&
                     _signed_evidence.shape()[1] ==
                         static_cast<size_t>(signed_evidence::kStateStride))
                        ? _signed_evidence.ptr<float>()
                        : nullptr;
                if (se_ptr != nullptr)
                    _signed_evidence.sync_to_stream(cur_s);
                mrnf_strategy::SupportEnvelopeParams env_params{};
                if (have_env) {
                    _support_envelope.grid().sync_to_stream(cur_s);
                    if (_support_envelope.observer_uvh_dev().is_valid())
                        _support_envelope.observer_uvh_dev().sync_to_stream(cur_s);
                    env_params = _support_envelope.kernel_params();
                }
                _polish_blend_peak.sync_to_stream(cur_s);
                _window_contrib_views.sync_to_stream(cur_s);
                _rendered_count.sync_to_stream(cur_s);
                Tensor zero_err = Tensor::zeros({n}, Device::CUDA);
                const bool use_planar = _planar_surfel_mask.is_valid() && _planar_surfel_mask.numel() == n;
                Tensor unsupported_mask = Tensor::zeros_bool({n}, Device::CUDA);
                mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
                    means.ptr<float>(),
                    log_scales.ptr<float>(),
                    raw_opacities.ptr<float>(),
                    _polish_blend_peak.ptr<float>(),
                    _window_contrib_views.ptr<float>(),
                    _rendered_count.ptr<float>(),
                    zero_err.ptr<float>(),
                    se_ptr,
                    use_planar ? _planar_surfel_mask.ptr<bool>() : nullptr,
                    use_planar ? _planar_surfel_mask.numel() : 0,
                    have_env ? &env_params : nullptr,
                    have_cloud ? &cloud_filter : nullptr,
                    _covered_log_size_floor,
                    /*final_audit=*/true,
                    n,
                    unsupported_mask.ptr<bool>());
                prune_mask = prune_mask.logical_or(unsupported_mask);
            }
        }

        Tensor active_mask;
        if (_free_mask.is_valid() && n > 0) {
            active_mask = _free_mask.slice(0, 0, n).logical_not();
            prune_mask = prune_mask.logical_and(active_mask);
        }
        prune_mask = exclude_frozen_from_mask(*_splat_data, prune_mask);
        return prune_mask;
    }

    void MRNF::refine(int iter) {
        lfs::core::alloc_counter::ScopedSite densify_site("densify");
        LOG_TIMER("MRNF::refine");
        LFS_VRAM_SCOPE("MRNF::refine");
        const RefineVramWindow vram_window(*_splat_data, _optimizer.get());
        using namespace lfs::core;
        // Return cached per-step image buffers to cudaMemPool (stream-ordered,
        // no host sync) so refine's densification scratch reuses the same pool
        // footprint instead of growing another OS chunk.
        SizeBucketedPool::instance().trim_exact_cache();
        flush_blend_peak_scale();
        const cudaStream_t cur_stream = getCurrentCUDAStream();
        if (_optimizer) {
            _optimizer->flush_lazy_adam(cur_stream);
        }
        if (_refine_weight_max.is_valid())
            _refine_weight_max.sync_to_stream(cur_stream);
        if (_splat_data->_densification_info.is_valid())
            _splat_data->_densification_info.sync_to_stream(cur_stream);
        if (_exchange_window_views.is_valid())
            _exchange_window_views.sync_to_stream(cur_stream);
        if (_renders.is_valid())
            _renders.sync_to_stream(cur_stream);
        // q16 stays authoritative for the refine window (gather/scatter/append
        // re-encode only touched 256-splat blocks). IEEE-f16 still expands.

        ++_refine_windows_since_bounds;
        if (!_bounds_valid || _refine_windows_since_bounds >= MRNF_BOUNDS_RECOMPUTE_INTERVAL_REFINES) {
            compute_bounds();
        }

        const size_t n = static_cast<size_t>(_splat_data->size());

        if (_splat_data->_max_screen_share.is_valid() &&
            _splat_data->_max_screen_share.numel() > 0) {
            _splat_data->_max_screen_share.sync_to_stream(cur_stream);
            if (_optimizer && _optimizer->last_execution_stream() != nullptr) {
                waitForCUDAStream(cur_stream, _optimizer->last_execution_stream());
            }
            update_persistent_screen_share(n, cur_stream);
        }

        const auto& means = _splat_data->means();
        assert(means.shape()[0] == n && means.shape()[1] == 3);

        auto prune_mask = build_prune_mask(iter);
        // Retirees join the pruned rows: freed now, refilled by this refine.
        retire_lowest_reach(iter, prune_mask);

        if (!_refine_counts_dev.is_valid() || _refine_counts_dev.numel() < 4) {
            _refine_counts_dev = Tensor::zeros({4}, Device::CUDA, DataType::Int64);
        }
        kernels::launch_packed_refine_counts(
            prune_mask.ptr<bool>(), n,
            nullptr, 0,
            nullptr, 0,
            nullptr, 0,
            _refine_counts_dev.ptr<int64_t>());
        int64_t host_counts[4] = {0, 0, 0, 0};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpy(host_counts, _refine_counts_dev.ptr<int64_t>(),
                       4 * sizeof(int64_t), cudaMemcpyDeviceToHost),
            "MRNF refine prune-count D2H");
        const int pruned_count = static_cast<int>(host_counts[0]);

        if (pruned_count > 0) {
            soft_delete_rows(compact_bool_indices(prune_mask, static_cast<size_t>(pruned_count)));

            // The active count costs a device sync: read it only when the line is emitted.
            if (lfs::core::Logger::get().is_enabled(lfs::core::LogLevel::Debug)) {
                LOG_DEBUG("MRNF: soft-pruned {} splats at iter {} (active: {}, total slots: {})",
                          pruned_count, iter, active_count(), _splat_data->size());
            }
            LFS_COUNTER_ADD("strategy.mrnf.pruned", pruned_count);
        }
        // Release prune_mask before grow_and_split allocates candidate/child buffers.
        prune_mask = Tensor();

        const bool exchanging = growth_exchange_active(iter);
        if (!exchanging || !persistent_growth())
            average_refine_error_over_views();
        bool exchange_ready = false;
        size_t quota = 0;
        if (exchanging) {
            update_exchange_importance();
            const size_t active = active_count();
            // Compare the pre-prune live count to the previous release.
            // Newly released slots are spent before exchanging any donors.
            const bool full = persistent_growth()
                                  ? active + pruned_count >= static_cast<size_t>(growth_capacity(iter - static_cast<int>(_params->refine_every)))
                                  : at_cap(active + _last_retired);
            exchange_ready = _exchange_windows > exchange_warmup_windows() && full;
            if (exchange_ready) {
                // Both rows freed on this refine and preexisting trainable free holes
                // being refilled now count against the voluntary exchange quota.
                const size_t freed_for_quota = std::max<size_t>(
                    static_cast<size_t>(pruned_count), trainable_free_count());
                quota = exchange_quota(iter, active, freed_for_quota);
            }
        } else if (_exchange_importance_sum.is_valid() ||
                   _exchange_birth.is_valid() || _exchange_view_count.is_valid() ||
                   _exchange_window_views.is_valid()) {
            reset_exchange_state();
        }

        auto growth = grow_and_split(
            iter, pruned_count, compute_refine_candidates(),
            exchanging && exchange_ready ? quota : 0);
        const size_t victims_deleted = growth.exchange_victims;
        bool blob_seeds_appended = false;
        if (iter >= static_cast<int>(_params->grow_until_iter)) {
            cancel_blob_seeding();
        } else if (_blob_seeds.valid()) {
            if (_blob_seeds.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                _blob_seed_worker.join();
                blob_seeds_appended = (append_blob_seeds(_blob_seeds.get(), iter) > 0);
            }
        } else if (_blob_seeder && _coarse_resolution_cap >= 1.0f &&
                   (_blob_seeder->budget_exhausted() || blob_views_complete())) {
            start_blob_seeding();
        }
        if (exchanging) {
            record_exchange_births(growth.split_indices);
        }

        const bool debug_log = lfs::core::Logger::get().is_enabled(lfs::core::LogLevel::Debug);
        if (debug_log) {
            LOG_DEBUG("MRNF refine {}: active {} / cap {}, pruned {}, retired {}, exchanged {}, refilled {}, grown {}", iter,
                      active_count(), _params->max_cap, pruned_count, _last_retired, growth.exchange_victims,
                      growth.replacement_count, growth.growth_count);
        }
        enforce_max_cap();
        if (exchanging) {
            reset_exchange_window_outputs();
            if (exchange_ready && debug_log) {
                LOG_DEBUG("MRNF growth exchange: quota={}, victims={}, replacements={}, growth={}, active_after={}",
                          quota, victims_deleted, growth.replacement_count,
                          growth.growth_count, active_count());
            }
        }
        apply_decay(iter);
        ensure_mean_step_far_mask();
        sync_ray_depth();

        const size_t new_n = static_cast<size_t>(_splat_data->size());
        const size_t tracking_capacity = splat_reserved_capacity(*_splat_data);
        reset_vector_buffer(_refine_weight_max, new_n, _splat_data->means().device(), tracking_capacity);
        if (_params->opacity_decay_rendered_only && !_params->gut)
            reset_vector_buffer(_rendered_count, new_n, _splat_data->means().device(), tracking_capacity);
        if (!surfel_mode() && !_params->gut) {
            reset_vector_buffer(_window_contrib_views, new_n, _splat_data->means().device(), tracking_capacity);
            reset_vector_buffer(_window_expected_alpha, new_n, _splat_data->means().device(), tracking_capacity);
        }
        ensure_densification_info_shape();
        _splat_data->_densification_info.zero_();
        if (_splat_data->_max_screen_share.is_valid() &&
            _splat_data->_max_screen_share.numel() > 0) {
            _splat_data->_max_screen_share.zero_();
        }

        // q16 refine never expands; this commit is a safety net for IEEE-f16
        // or any leftover float workspace (e.g. tests that still expand).
        if (lfs::core::sh_value_quant::enabled() &&
            _splat_data->shN().is_valid() &&
            _splat_data->shN().dtype() == lfs::core::DataType::Float32) {
            lfs::training::sh_value::commit_shN_after_mutation(*_splat_data);
        }

        _densify_n_scratch.release();
        publish_vram_attribution();

        // MRNF trim_memory_pool parity with MCMC/IGS+ after refine.
        // Epoch-pinned release: trim runs under the same render_mutex_ exclusive
        // that bars Scene rebuild / preview from holding the float workspace
        // (trainer acquires exclusive for refining steps around post_backward).
        const auto reorder_interval = _params ? _params->morton_reorder_interval : 0;
        const bool morton_next = reorder_interval > 0 &&
                                 static_cast<size_t>(iter) % reorder_interval == 0 &&
                                 !_splat_data->has_frozen_ranges();
        const bool just_reached_cap = _params && _params->max_cap > 0 &&
                                      n < static_cast<size_t>(_params->max_cap) &&
                                      new_n >= static_cast<size_t>(_params->max_cap);
        const bool first_exchange_refine =
            exchange_ready && _exchange_windows == exchange_warmup_windows() + 1;
        if (blob_seeds_appended || just_reached_cap || first_exchange_refine) {
            // One-shot trims right after background blob-seed ingestion, when
            // growth first hits max_cap, and on the first growth-exchange refine
            // so transient startup/growth OS chunks do not stay pinned through
            // steady state.
            lfs::core::Tensor::trim_memory_pool();
        } else if (!morton_next) {
            lfs::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(refine_trim_threshold_bytes());
        }
    }

    void MRNF::soft_delete_rows(const lfs::core::Tensor& indices) {
        using namespace lfs::core;
        if (!indices.is_valid() || indices.numel() == 0) {
            return;
        }
        if (_temporal_motion)
            _temporal_motion->reset_rows(indices);
        mark_as_free(indices);
        set_deleted_mask_rows(*_splat_data, _free_mask, indices, true);

        // A freed slot starts its peak rows afresh for the child that fills it.
        for (auto* rows : {&_blend_peak, &_step_blend_peak, &_renders, &_persistent_screen_share}) {
            if (rows->is_valid() && rows->numel() == static_cast<size_t>(_splat_data->size()))
                rows->index_put_(indices, Tensor::zeros({static_cast<size_t>(indices.numel())}, rows->device()));
        }

        // Zero quaternion so deleted rows exit early in preprocessing.
        auto zero_rotation = Tensor::zeros({static_cast<size_t>(indices.numel()), 4}, _splat_data->rotation_raw().device());
        _splat_data->rotation_raw().index_put_(indices, zero_rotation);

        const auto layout_rest = static_cast<uint32_t>(_splat_data->max_sh_coeffs_rest());
        _optimizer->reset_rows_all_groups(indices);
        zero_adam_grads_at_indices(*_optimizer, indices, layout_rest);
    }

    lfs::core::Tensor MRNF::visibility_accumulator() const {
        if (!_splat_data || !_splat_data->_densification_info.is_valid() ||
            _splat_data->_densification_info.ndim() != 2 ||
            _splat_data->_densification_info.shape()[0] < densification_row_count()) {
            return {};
        }
        return _splat_data->_densification_info.slice(0, 2, 3).squeeze(0);
    }

    bool MRNF::make_cloud_filter_params(
        const size_t n, mrnf_strategy::OccludedCloudFilterParams& out) const {
        out = {};
        const float active_min_focal =
            _min_cam_focal * coarse_linear_focal_scale(_coarse_resolution_cap);
        if (surfel_mode() || !peak_rows_on() || !_camera_hull_valid || !(active_min_focal > 0.0f) ||
            !_blend_peak.is_valid() || _blend_peak.device() != lfs::core::Device::CUDA ||
            _blend_peak.numel() != n ||
            !_renders.is_valid() || _renders.device() != lfs::core::Device::CUDA ||
            _renders.numel() != n) {
            return false;
        }
        const auto window_vis = visibility_accumulator();
        const bool has_vis =
            window_vis.is_valid() && window_vis.device() == lfs::core::Device::CUDA && window_vis.numel() > 0;
        const bool has_proj =
            _rendered_count.is_valid() && _rendered_count.device() == lfs::core::Device::CUDA &&
            _rendered_count.numel() == n;
        if (!has_vis && !has_proj) {
            return false;
        }
        const cudaStream_t cur_s = lfs::core::getCurrentCUDAStream();
        _blend_peak.sync_to_stream(cur_s);
        _renders.sync_to_stream(cur_s);
        if (has_vis) {
            window_vis.sync_to_stream(cur_s);
            out.window_vis = window_vis.ptr<float>();
            out.window_vis_size = window_vis.numel();
        }
        if (has_proj) {
            _rendered_count.sync_to_stream(cur_s);
            out.projected_count = _rendered_count.ptr<float>();
            out.projected_count_size = _rendered_count.numel();
        }
        if (_window_contrib_views.is_valid() && _window_contrib_views.device() == lfs::core::Device::CUDA &&
            _window_contrib_views.numel() == n) {
            _window_contrib_views.sync_to_stream(cur_s);
            out.window_contrib_views = _window_contrib_views.ptr<float>();
            out.window_contrib_views_size = _window_contrib_views.numel();
        }
        if (_window_expected_alpha.is_valid() && _window_expected_alpha.device() == lfs::core::Device::CUDA &&
            _window_expected_alpha.numel() == n) {
            _window_expected_alpha.sync_to_stream(cur_s);
            out.window_expected_alpha = _window_expected_alpha.ptr<float>();
            out.window_expected_alpha_size = _window_expected_alpha.numel();
        }
        out.blend_peak = _blend_peak.ptr<float>();
        out.renders = _renders.ptr<float>();
        out.cam_centroid_x = _cam_centroid[0];
        out.cam_centroid_y = _cam_centroid[1];
        out.cam_centroid_z = _cam_centroid[2];
        out.orbit_radius = _orbit_radius;
        out.cam_max_radius = 1.10f * _orbit_radius + 2.0f;
        out.min_focal_px = active_min_focal;
        out.rs_omega_shear = _rs_omega_shear;
        out.rs_dt_shear = _rs_dt_shear;
        out.mip_filter = _params ? _params->mip_filter : true;
        out.terminal_audit = (_params && _params->stop_refine > 0 && _params->stop_refine >= _params->iterations);
        return true;
    }

    bool MRNF::make_polish_cloud_filter_params(
        const size_t n, const bool terminal_audit, mrnf_strategy::OccludedCloudFilterParams& out) const {
        out = {};
        const float active_min_focal =
            _min_cam_focal * coarse_linear_focal_scale(_coarse_resolution_cap);
        if (surfel_mode() || !_topology_frozen || !_camera_hull_valid || !(active_min_focal > 0.0f) ||
            !_polish_blend_peak.is_valid() || _polish_blend_peak.device() != lfs::core::Device::CUDA ||
            _polish_blend_peak.numel() != n ||
            !_window_contrib_views.is_valid() || _window_contrib_views.device() != lfs::core::Device::CUDA ||
            _window_contrib_views.numel() != n ||
            !_rendered_count.is_valid() || _rendered_count.device() != lfs::core::Device::CUDA ||
            _rendered_count.numel() != n) {
            return false;
        }
        const cudaStream_t cur_s = lfs::core::getCurrentCUDAStream();
        _polish_blend_peak.sync_to_stream(cur_s);
        _window_contrib_views.sync_to_stream(cur_s);
        _rendered_count.sync_to_stream(cur_s);
        out.blend_peak = _polish_blend_peak.ptr<float>();
        out.renders = _window_contrib_views.ptr<float>();
        out.projected_count = _rendered_count.ptr<float>();
        out.projected_count_size = _rendered_count.numel();
        out.window_contrib_views = _window_contrib_views.ptr<float>();
        out.window_contrib_views_size = _window_contrib_views.numel();
        if (_polish_window_vis.is_valid() && _polish_window_vis.device() == lfs::core::Device::CUDA &&
            _polish_window_vis.numel() == n) {
            _polish_window_vis.sync_to_stream(cur_s);
            out.window_vis = _polish_window_vis.ptr<float>();
            out.window_vis_size = _polish_window_vis.numel();
        }
        if (_window_expected_alpha.is_valid() && _window_expected_alpha.device() == lfs::core::Device::CUDA &&
            _window_expected_alpha.numel() == n) {
            _window_expected_alpha.sync_to_stream(cur_s);
            out.window_expected_alpha = _window_expected_alpha.ptr<float>();
            out.window_expected_alpha_size = _window_expected_alpha.numel();
        }
        out.cam_centroid_x = _cam_centroid[0];
        out.cam_centroid_y = _cam_centroid[1];
        out.cam_centroid_z = _cam_centroid[2];
        out.orbit_radius = _orbit_radius;
        out.cam_max_radius = 1.10f * _orbit_radius + 2.0f;
        out.min_focal_px = active_min_focal;
        out.rs_omega_shear = _rs_omega_shear;
        out.rs_dt_shear = _rs_dt_shear;
        out.mip_filter = _params ? _params->mip_filter : true;
        out.terminal_audit = terminal_audit;
        return true;
    }

    lfs::core::Tensor MRNF::window_contrib_views_scratch(const int /*iter*/) {
        if (!_params || !_splat_data || surfel_mode() || _params->gut)
            return {};
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || !_window_contrib_views.is_valid() || _window_contrib_views.numel() != n)
            return {};
        return _window_contrib_views;
    }

    lfs::core::Tensor MRNF::window_expected_alpha_scratch(const int /*iter*/) {
        if (!_params || !_splat_data || surfel_mode() || _params->gut)
            return {};
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || !_window_expected_alpha.is_valid() || _window_expected_alpha.numel() != n)
            return {};
        return _window_expected_alpha;
    }

    lfs::core::Tensor MRNF::polish_window_vis_scratch(const int /*iter*/) {
        if (!_params || !_splat_data || !_topology_frozen || surfel_mode() || _params->gut)
            return {};
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || !_polish_window_vis.is_valid() || _polish_window_vis.numel() != n)
            return {};
        return _polish_window_vis;
    }

    void MRNF::refresh_camera_hull(std::vector<SupportEnvelopeCameraSample>* const out_samples) {
        _camera_hull_valid = false;
        _far_field_mask = {};
        // Invalidate the borrowed pointer before any early return.
        publish_mean_step_far_mask();
        _projection_limit = 1.0f;
        _cam_centroid[0] = 0.0f;
        _cam_centroid[1] = 0.0f;
        _cam_centroid[2] = 0.0f;
        _orbit_radius = 0.0f;
        _min_cam_focal = 0.0f;
        _rs_omega_shear = 0.0f;
        _rs_dt_shear = 0.0f;

        const size_t n_cam = _views ? _views->size() : 0;
        if (out_samples) {
            out_samples->clear();
            out_samples->reserve(n_cam);
        }
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float sum_z = 0.0f;
        std::vector<float> positions;
        positions.reserve(n_cam * 3);
        std::vector<float> focals;
        focals.reserve(n_cam);
        const bool build_observer_buckets =
            _optimizer != nullptr && !_optimizer->has_signed_evidence_observer_buckets();
        struct ObserverCam {
            int uid = -1;
            int photograph_uid = -1;
            int camera_id = -1;
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            std::string rig_pair_key;
            bool has_capture_time = false;
            int64_t capture_time_us = 0;
        };
        const auto extract_rig_pair_key = [](const std::string_view name) -> std::string {
            const size_t slash = name.find_last_of("/\\");
            const size_t dir_end = (slash == std::string_view::npos) ? size_t{0} : (slash + 1u);
            const size_t dot = name.find_last_of('.');
            std::string_view stem =
                (dot != std::string_view::npos && dot > dir_end) ? name.substr(0, dot) : name;
            // Strip pinhole-view face suffixes when views were cut from a multi-lens photograph.
            for (const std::string_view face : {"_px", "_nx", "_py", "_ny", "_pz", "_nz", "_f"}) {
                if (stem.size() > dir_end + face.size() && stem.ends_with(face)) {
                    stem.remove_suffix(face.size());
                    break;
                }
            }
            constexpr std::string_view kLensTag = "_lens";
            const size_t tag = stem.rfind(kLensTag);
            if (tag == std::string_view::npos || tag <= dir_end)
                return {};
            const std::string_view digits = stem.substr(tag + kLensTag.size());
            if (digits.empty())
                return {};
            for (const char ch : digits) {
                if (ch < '0' || ch > '9')
                    return {};
            }
            return std::string(stem.substr(0, tag));
        };
        std::vector<ObserverCam> observer_cams;
        float observer_cell = 2e-3f;
        float observer_inv_cell = 500.0f;
        float concentric_r = 1e-4f;
        float rig_pair_r = 0.5f;
        if (build_observer_buckets) {
            observer_cams.reserve(n_cam);
            const float raw_scale = _splat_data ? _splat_data->get_scene_scale() : 1.0f;
            const float scene_scale = (std::isfinite(raw_scale) && raw_scale > 1e-4f) ? raw_scale : 1.0f;
            observer_cell = std::max(1e-3f, 2e-3f * scene_scale);
            observer_inv_cell = 1.0f / observer_cell;
            concentric_r = 1e-4f * scene_scale;
            rig_pair_r = std::max(0.5f, 0.05f * scene_scale);
        }
        size_t counted = 0;
        float min_focal = 0.0f;
        bool focal_bound_valid = true;
        float max_rs_omega_shear = 0.0f;
        float max_rs_dt_shear = 0.0f;
        struct MagCacheKey {
            int camera_id = 0;
            int model = 0;
            int w = 0;
            int h = 0;
            uint32_t fx_bits = 0;
            uint32_t fy_bits = 0;
            uint32_t cx_bits = 0;
            uint32_t cy_bits = 0;
            size_t dist_hash = 0;
            std::string mask_key;
            bool operator==(const MagCacheKey&) const = default;
        };
        struct MagCacheKeyHash {
            size_t operator()(const MagCacheKey& k) const noexcept {
                size_t h = static_cast<size_t>(k.camera_id) * 0x9E3779B97F4A7C15ULL;
                const auto mix = [&h](const size_t v) {
                    h ^= v + 0x9E3779B9 + (h << 6) + (h >> 2);
                };
                mix(static_cast<size_t>(k.model));
                mix(static_cast<size_t>(k.w));
                mix(static_cast<size_t>(k.h));
                mix(static_cast<size_t>(k.fx_bits));
                mix(static_cast<size_t>(k.fy_bits));
                mix(static_cast<size_t>(k.cx_bits));
                mix(static_cast<size_t>(k.cy_bits));
                mix(k.dist_hash);
                mix(std::hash<std::string>{}(k.mask_key));
                return h;
            }
        };
        const FisheyeMaskAperturePolicy aperture_policy =
            _params ? fisheye_mask_aperture_policy(_params->mask_mode, _params->invert_masks, _params->mask_threshold)
                    : FisheyeMaskAperturePolicy{};
        std::unordered_map<MagCacheKey, std::pair<float, float>, MagCacheKeyHash> mag_cache;
        bool has_wide_lens = false;
        for (size_t i = 0; i < n_cam; ++i) {
            lfs::core::Camera* cam = _views->get_camera(i);
            if (!cam) {
                continue;
            }
            const auto cm_type = cam->camera_model_type();
            if (cm_type == lfs::core::CameraModelType::FISHEYE ||
                cm_type == lfs::core::CameraModelType::THIN_PRISM_FISHEYE ||
                cm_type == lfs::core::CameraModelType::EQUIRECTANGULAR) {
                has_wide_lens = true;
            }
            const float f = std::sqrt(cam->focal_x() * cam->focal_y());
            if (std::isfinite(f) && f > 0.0f)
                focals.push_back(f);
            if (focal_bound_valid) {
                const auto [ifx, ify, icx, icy] = cam->get_intrinsics();
                float eff_fx = ifx;
                float eff_fy = ify;
                float eff_cx = icx;
                float eff_cy = icy;
                float eff_w = static_cast<float>(cam->image_width());
                float eff_h = static_cast<float>(cam->image_height());
                if (_views) {
                    const int cw = cam->camera_width();
                    const int ch = cam->camera_height();
                    if (cw > 0 && ch > 0 && cam->image_width() == cw && cam->image_height() == ch) {
                        float downscale = 1.0f;
                        const int rf = _views->get_resize_factor();
                        const int mw = _views->get_max_width();
                        if (rf > 1)
                            downscale /= static_cast<float>(rf);
                        if (mw > 0) {
                            const float scaled_max =
                                static_cast<float>(std::max(cw, ch)) * downscale;
                            if (scaled_max > static_cast<float>(mw))
                                downscale *= static_cast<float>(mw) / scaled_max;
                        }
                        eff_fx *= downscale;
                        eff_fy *= downscale;
                        eff_cx *= downscale;
                        eff_cy *= downscale;
                        eff_w *= downscale;
                        eff_h *= downscale;
                    }
                }
                size_t dist_hash = 0;
                if (const auto lens_opt = resolve_fastgs_lens(*cam)) {
                    for (float d : lens_opt->distortion) {
                        dist_hash ^= static_cast<size_t>(std::bit_cast<uint32_t>(d)) + 0x9E3779B9 +
                                     (dist_hash << 6) + (dist_hash >> 2);
                    }
                }
                std::string mask_key;
                if (aperture_policy.shrinks_aperture) {
                    for (const auto& mp : cam->extra_mask_paths()) {
                        if (!mp.empty()) {
                            mask_key += mp.string();
                            mask_key.push_back('\n');
                        }
                    }
                }
                const MagCacheKey key{
                    cam->camera_id(), static_cast<int>(cam->camera_model_type()),
                    static_cast<int>(std::lround(eff_w)), static_cast<int>(std::lround(eff_h)),
                    std::bit_cast<uint32_t>(eff_fx), std::bit_cast<uint32_t>(eff_fy),
                    std::bit_cast<uint32_t>(eff_cx), std::bit_cast<uint32_t>(eff_cy),
                    dist_hash, std::move(mask_key)};
                auto it = mag_cache.find(key);
                if (it == mag_cache.end()) {
                    it = mag_cache.emplace(key, compute_camera_pixel_magnification_bounds(
                                                    *cam, eff_fx, eff_fy, eff_cx, eff_cy, eff_w, eff_h, aperture_policy))
                             .first;
                }
                const auto [mag_min, mag_max] = it->second;
                if (!(mag_min > 0.0f) || !std::isfinite(mag_min) || !std::isfinite(mag_max)) {
                    focal_bound_valid = false;
                } else {
                    min_focal = (min_focal > 0.0f) ? std::min(min_focal, mag_min) : mag_min;
                    if (cam->has_rolling_shutter() && eff_w > 0.0f && eff_h > 0.0f) {
                        const auto ws = cam->world_view_transform_start().cpu().contiguous();
                        const auto we = cam->world_view_transform_end().cpu().contiguous();
                        if (ws.is_valid() && we.is_valid() && ws.numel() >= 16 && we.numel() >= 16) {
                            const float* a = ws.ptr<float>();
                            const float* b = we.ptr<float>();
                            double tr = 0.0;
                            double cs[3] = {0.0, 0.0, 0.0};
                            double ce[3] = {0.0, 0.0, 0.0};
                            for (int r = 0; r < 3; ++r) {
                                for (int c = 0; c < 3; ++c) {
                                    tr += static_cast<double>(b[r * 4 + c]) * static_cast<double>(a[r * 4 + c]);
                                    cs[c] -= static_cast<double>(a[r * 4 + c]) * static_cast<double>(a[r * 4 + 3]);
                                    ce[c] -= static_cast<double>(b[r * 4 + c]) * static_cast<double>(b[r * 4 + 3]);
                                }
                            }
                            const double omega_norm = std::acos(std::clamp(0.5 * (tr - 1.0), -1.0, 1.0));
                            const double dt_norm = std::sqrt(
                                (ce[0] - cs[0]) * (ce[0] - cs[0]) +
                                (ce[1] - cs[1]) * (ce[1] - cs[1]) +
                                (ce[2] - cs[2]) * (ce[2] - cs[2]));
                            const double mag_over_dim =
                                static_cast<double>(mag_max) / static_cast<double>(std::min(eff_w, eff_h));
                            if (std::isfinite(omega_norm) && std::isfinite(dt_norm) && std::isfinite(mag_over_dim)) {
                                max_rs_omega_shear =
                                    std::max(max_rs_omega_shear, static_cast<float>(mag_over_dim * omega_norm));
                                max_rs_dt_shear =
                                    std::max(max_rs_dt_shear, static_cast<float>(mag_over_dim * dt_norm));
                            }
                        }
                    }
                }
            }
            auto pos = cam->cam_position().cpu().contiguous();
            if (!pos.is_valid() || pos.numel() < 3) {
                continue;
            }
            const float* p = pos.ptr<float>();
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
                continue;
            }
            if (build_observer_buckets && cam->uid() >= 0) {
                ObserverCam oc;
                oc.uid = cam->uid();
                oc.photograph_uid = cam->photograph_uid();
                oc.camera_id = cam->camera_id();
                oc.x = p[0];
                oc.y = p[1];
                oc.z = p[2];
                oc.rig_pair_key = extract_rig_pair_key(cam->image_name());
                if (const auto ts = cam->capture_seconds(); ts && std::isfinite(*ts)) {
                    oc.has_capture_time = true;
                    oc.capture_time_us = static_cast<int64_t>(std::llround(*ts * 1.0e6));
                }
                observer_cams.push_back(std::move(oc));
            }
            sum_x += p[0];
            sum_y += p[1];
            sum_z += p[2];
            positions.push_back(p[0]);
            positions.push_back(p[1]);
            positions.push_back(p[2]);
            if (out_samples) {
                SupportEnvelopeCameraSample sample;
                sample.position = {p[0], p[1], p[2]};
                const auto r_cpu = cam->R().cpu().contiguous();
                if (r_cpu.is_valid() && r_cpu.numel() >= 9) {
                    const float* r = r_cpu.ptr<float>();
                    sample.right = {r[0], r[1], r[2]};
                    sample.up = {-r[3], -r[4], -r[5]};
                    sample.has_orientation = true;
                }
                out_samples->push_back(sample);
            }
            ++counted;
        }
        if (build_observer_buckets && !observer_cams.empty()) {
            // Order-independent concentric-rig and pair-aware collapse: union cameras within
            // concentric_r (tight tolerance >> float32 jitter, << observer_cell so moving tracks
            // never chain) AND cameras sharing a synchronized rig capture pair (same _lens<N>
            // frame stem, photograph_uid, or capture timestamp across distinct lenses) within
            // physical rig baseline tolerance, then hash each component's canonical mean center.
            struct CellKey {
                int64_t x = 0;
                int64_t y = 0;
                int64_t z = 0;
                bool operator==(const CellKey&) const = default;
            };
            struct CellKeyHash {
                size_t operator()(const CellKey& k) const noexcept {
                    uint64_t h = (static_cast<uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL) ^
                                 (static_cast<uint64_t>(k.y) * 0xBF58476D1CE4E5B9ULL) ^
                                 (static_cast<uint64_t>(k.z) * 0x94D049BB133111EBULL);
                    h ^= (h >> 30);
                    h *= 0xBF58476D1CE4E5B9ULL;
                    h ^= (h >> 27);
                    return static_cast<size_t>(h);
                }
            };
            const size_t m = observer_cams.size();
            std::sort(observer_cams.begin(), observer_cams.end(), [](const ObserverCam& a, const ObserverCam& b) {
                if (a.x != b.x)
                    return a.x < b.x;
                if (a.y != b.y)
                    return a.y < b.y;
                if (a.z != b.z)
                    return a.z < b.z;
                return a.uid < b.uid;
            });
            const float inv_conc = 1.0f / concentric_r;
            const float conc_r2 = concentric_r * concentric_r;
            const auto quant_conc = [&](const float v) -> int64_t {
                return static_cast<int64_t>(std::clamp(std::floor(v * inv_conc), -1.0e9f, 1.0e9f));
            };
            std::vector<size_t> parent(m);
            std::iota(parent.begin(), parent.end(), size_t{0});
            auto find_root = [&](size_t idx) -> size_t {
                while (parent[idx] != idx) {
                    parent[idx] = parent[parent[idx]];
                    idx = parent[idx];
                }
                return idx;
            };
            auto unite = [&](size_t a, size_t b) {
                a = find_root(a);
                b = find_root(b);
                if (a != b)
                    parent[std::max(a, b)] = std::min(a, b);
            };
            std::unordered_map<CellKey, std::vector<size_t>, CellKeyHash> conc_grid;
            conc_grid.reserve(m);
            for (size_t i = 0; i < m; ++i) {
                const auto& c = observer_cams[i];
                const CellKey ck{quant_conc(c.x), quant_conc(c.y), quant_conc(c.z)};
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    for (int64_t dy = -1; dy <= 1; ++dy) {
                        for (int64_t dz = -1; dz <= 1; ++dz) {
                            const auto it = conc_grid.find({ck.x + dx, ck.y + dy, ck.z + dz});
                            if (it == conc_grid.end())
                                continue;
                            for (const size_t j : it->second) {
                                const auto& o = observer_cams[j];
                                const float ex = c.x - o.x;
                                const float ey = c.y - o.y;
                                const float ez = c.z - o.z;
                                if (ex * ex + ey * ey + ez * ez <= conc_r2)
                                    unite(i, j);
                            }
                        }
                    }
                }
                conc_grid[ck].push_back(i);
            }
            // Pair-aware rig capture collapse: keep physically separated lenses (~2-15 cm)
            // of the same capture pose in one observer bucket without merging distinct walking poses.
            const float rig_pair_r2 = rig_pair_r * rig_pair_r;
            const auto unite_group_within_baseline = [&](const std::vector<size_t>& group,
                                                         const bool require_distinct_camera_id) {
                for (size_t a = 0; a < group.size(); ++a) {
                    const size_t ia = group[a];
                    const auto& ca = observer_cams[ia];
                    for (size_t b = a + 1; b < group.size(); ++b) {
                        const size_t ib = group[b];
                        const auto& cb = observer_cams[ib];
                        if (require_distinct_camera_id && ca.camera_id == cb.camera_id)
                            continue;
                        const float ex = ca.x - cb.x;
                        const float ey = ca.y - cb.y;
                        const float ez = ca.z - cb.z;
                        if (ex * ex + ey * ey + ez * ez <= rig_pair_r2)
                            unite(ia, ib);
                    }
                }
            };
            std::unordered_map<int, std::vector<size_t>> by_photo_uid;
            std::unordered_map<std::string_view, std::vector<size_t>> by_pair_key;
            std::unordered_map<int64_t, std::vector<size_t>> by_capture_time;
            for (size_t i = 0; i < m; ++i) {
                const auto& c = observer_cams[i];
                if (c.photograph_uid >= 0)
                    by_photo_uid[c.photograph_uid].push_back(i);
                if (!c.rig_pair_key.empty()) {
                    by_pair_key[c.rig_pair_key].push_back(i);
                } else if (c.has_capture_time && c.camera_id >= 0) {
                    by_capture_time[c.capture_time_us].push_back(i);
                }
            }
            for (const auto& [photo_uid, group] : by_photo_uid) {
                if (group.size() >= 2)
                    unite_group_within_baseline(group, false);
            }
            for (const auto& [key, group] : by_pair_key) {
                if (group.size() >= 2)
                    unite_group_within_baseline(group, false);
            }
            for (const auto& [ts_us, group] : by_capture_time) {
                if (group.size() >= 2)
                    unite_group_within_baseline(group, true);
            }
            struct CompSum {
                double x = 0.0;
                double y = 0.0;
                double z = 0.0;
                size_t count = 0;
            };
            std::unordered_map<size_t, CompSum> comp_sums;
            comp_sums.reserve(m);
            for (size_t i = 0; i < m; ++i) {
                auto& s = comp_sums[find_root(i)];
                s.x += observer_cams[i].x;
                s.y += observer_cams[i].y;
                s.z += observer_cams[i].z;
                ++s.count;
            }
            std::unordered_map<size_t, int> comp_bucket;
            comp_bucket.reserve(comp_sums.size());
            for (const auto& [root, s] : comp_sums) {
                const double inv_n = 1.0 / static_cast<double>(s.count);
                const int b = signed_evidence::compute_observer_bucket(
                    static_cast<float>(s.x * inv_n),
                    static_cast<float>(s.y * inv_n),
                    static_cast<float>(s.z * inv_n),
                    0.0f, 0.0f, 0.0f, observer_inv_cell);
                comp_bucket.emplace(root, b);
            }
            std::vector<std::pair<int, int>> observer_buckets;
            observer_buckets.reserve(m);
            for (size_t i = 0; i < m; ++i) {
                const int b = comp_bucket[find_root(i)];
                if (b >= 0)
                    observer_buckets.emplace_back(observer_cams[i].uid, b);
            }
            if (!observer_buckets.empty()) {
                _optimizer->set_signed_evidence_observer_buckets(std::move(observer_buckets));
            }
        }
        _has_wide_lens = has_wide_lens;
        if (!focals.empty()) {
            // Approximate one pixel of perspective linearization error by
            // f * (sigma / distance)^2 = 1. Convert the corresponding support
            // radius at the alpha cutoff to the screen-share convention.
            auto mid = focals.begin() + focals.size() / 2;
            std::nth_element(focals.begin(), mid, focals.end());
            const float r = std::min(1.0f, std::sqrt(2.0f * std::log(255.0f) / *mid));
            _projection_limit = r / (1.0f + std::sqrt(1.0f - r * r));
        }
        if (counted < 2) {
            return;
        }

        const float inv = 1.0f / static_cast<float>(counted);
        const float cx = sum_x * inv;
        const float cy = sum_y * inv;
        const float cz = sum_z * inv;
        float radius = 0.0f;
        for (size_t i = 0; i < counted; ++i) {
            const float dx = positions[i * 3 + 0] - cx;
            const float dy = positions[i * 3 + 1] - cy;
            const float dz = positions[i * 3 + 2] - cz;
            radius = std::max(radius, std::sqrt(dx * dx + dy * dy + dz * dz));
        }

        const float centroid_norm = std::sqrt(cx * cx + cy * cy + cz * cz);
        const float radius_eps =
            32.0f * std::numeric_limits<float>::epsilon() * std::max(centroid_norm, 1.0f);
        if (!std::isfinite(radius) || radius <= radius_eps) {
            return;
        }

        _cam_centroid[0] = cx;
        _cam_centroid[1] = cy;
        _cam_centroid[2] = cz;
        _orbit_radius = radius;
        _min_cam_focal = focal_bound_valid ? min_focal : 0.0f;
        _rs_omega_shear = max_rs_omega_shear;
        _rs_dt_shear = max_rs_dt_shear;
        _camera_hull_valid = true;
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (n > 0) {
            refresh_far_field_mask(n);
        }
    }

    void MRNF::refresh_far_field_mask(const size_t n) {
        using namespace lfs::core;
        if (!_camera_hull_valid || n == 0) {
            _far_field_mask = Tensor();
            publish_mean_step_far_mask();
            return;
        }
        if (!_far_field_mask.is_valid() ||
            _far_field_mask.device() != Device::CUDA ||
            _far_field_mask.dtype() != DataType::Bool ||
            _far_field_mask.numel() != n) {
            _far_field_mask = Tensor::zeros_bool({n}, Device::CUDA);
        }
        mrnf_strategy::launch_far_field_mask(
            _splat_data->means().ptr<float>(),
            _cam_centroid[0],
            _cam_centroid[1],
            _cam_centroid[2],
            kFarMaskOrbits * _orbit_radius,
            _far_field_mask.ptr<bool>(),
            n);
        publish_mean_step_far_mask();
    }

    void MRNF::publish_mean_step_far_mask() {
        if (!_optimizer) {
            return;
        }
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (!_camera_hull_valid || n == 0 || !_far_field_mask.is_valid() ||
            _far_field_mask.numel() != n) {
            _optimizer->set_mean_step_far_mask({});
            return;
        }
        _optimizer->set_mean_step_far_mask(_far_field_mask);
    }

    void MRNF::ensure_mean_step_far_mask() {
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        refresh_far_field_mask(n);
    }

    lfs::core::Tensor MRNF::sample_gumbel_topk(
        const lfs::core::Tensor& weights,
        const int k,
        const uint64_t seed) {
        using namespace lfs::core;
        if (_topology_frozen || k <= 0 || !weights.is_valid() || weights.numel() == 0) {
            return {};
        }

        auto indices = Tensor::empty({static_cast<size_t>(k)}, Device::CUDA, DataType::Int64);
        mrnf_strategy::launch_gumbel_topk(
            weights.ptr<float>(), weights.numel(), static_cast<size_t>(k), seed, indices.ptr<int64_t>());
        return indices;
    }

    lfs::core::Tensor MRNF::sample_with_roi_share(
        const lfs::core::Tensor& weights,
        const int k,
        const uint64_t seed) {
        const auto split = split_growth_by_roi(*_optimizer, weights, k);
        if (!split)
            return sample_gumbel_topk(weights, k, seed);
        std::vector<lfs::core::Tensor> parts;
        if (split->roi_count > 0)
            parts.push_back(sample_gumbel_topk(split->roi_weights, static_cast<int>(split->roi_count), seed));
        if (split->rest_count > 0)
            parts.push_back(sample_gumbel_topk(split->rest_weights, static_cast<int>(split->rest_count),
                                               seed ^ 0x9e3779b97f4a7c15ull));
        if (parts.empty())
            return {};
        return parts.size() == 1 ? parts[0] : lfs::core::Tensor::cat(parts, 0);
    }

    MRNF::GrowthResult MRNF::grow_and_split(
        int iter,
        int pruned_count,
        lfs::core::Tensor refine_candidates,
        const size_t exchange_quota,
        const bool replace_only) {
        LOG_TIMER("MRNF::grow_and_split");
        LFS_VRAM_SCOPE("MRNF::grow_and_split");
        using namespace lfs::core;
        GrowthResult result;
        const size_t n = static_cast<size_t>(_splat_data->size());
        const size_t current_active = active_count();
        _densify_n_scratch.ensure_n(n, Device::CUDA);
        if (PerfBenchCollector::enabled()) {
            PerfBenchCollector::instance().set_densify_workspace_bytes(
                _densify_n_scratch.resident_bytes());
        }
        publish_vram_attribution();

        lfs::core::Tensor active_mask;
        if (_free_mask.is_valid() && n > 0) {
            active_mask = _free_mask.slice(0, 0, n).logical_not();
        }
        lfs::core::Tensor trainable_mask = make_trainable_mask(*_splat_data, n, _splat_data->means().device());
        if (!refine_candidates.is_valid()) {
            refine_candidates = compute_refine_candidates();
        }
        if (active_mask.is_valid()) {
            refine_candidates = refine_candidates.logical_and(active_mask);
        }
        if (trainable_mask.is_valid()) {
            refine_candidates = refine_candidates.logical_and(trainable_mask);
        }
        fold_need_into_refine_weights();

        // Compute cap_budget first; when at cap (cap_budget <= free_slots), free slots cover
        // the full physical budget and vram_growth_limit() can be skipped completely.
        const int cap_budget = (_params->max_cap > 0)
                                   ? std::max(0, growth_capacity(iter) - static_cast<int>(current_active))
                                   : INT_MAX;
        const size_t free_slots = n - current_active;
        const size_t vram_budget =
            (static_cast<size_t>(cap_budget) <= free_slots)
                ? free_slots
                : std::min<size_t>(
                      INT_MAX, free_slots +
                                   vram_growth_limit(*_splat_data, _optimizer.get(),
                                                     _temporal_motion ? sizeof(TemporalMotion) : 0,
                                                     _temporal_motion ? TemporalMotionState::bytes_per_gaussian : 0));
        const int physical_budget = std::min(cap_budget, static_cast<int>(vram_budget));
        const int exchange_extra = replace_only
                                       ? 0
                                       : static_cast<int>(std::min(
                                             exchange_quota,
                                             static_cast<size_t>(INT_MAX - physical_budget)));
        const int budget = physical_budget + exchange_extra;
        // Persistent refill debt: carry preexisting trainable free slots alongside newly pruned
        // rows so dead or suppressed holes are refilled before any append or voluntary exchange.
        // In replace_only mode, strictly bound replacement to trainable free slots so in-place
        // refill never appends past N or triggers compaction.
        const size_t fillable_free = trainable_free_count();
        const size_t raw_debt = replace_only
                                    ? fillable_free
                                    : std::max<size_t>(static_cast<size_t>(std::max(0, pruned_count)), fillable_free);
        const int refill_debt = static_cast<int>(std::min<size_t>(static_cast<size_t>(INT_MAX), raw_debt));
        const int requested_replace = std::min(refill_debt, physical_budget);
        int n_grow = 0;
        lfs::core::Tensor above_threshold;

        // Two independent draws per barrier. Noise and cap trimming use
        // separate seed ranges so their order cannot change the draws.
        const auto seed = static_cast<uint64_t>(iter) << 1;

        const auto edge_guidance = this->edge_guidance();

        Tensor split_indices;
        Tensor replace_inds;
        Tensor growth_inds;
        Tensor replace_mask;
        int actual_replace = 0;

        // Build replacement weights first so the candidate sum and nonzero count
        // share one D2H transfer. Preserve 100% of the crisp fine-detail distribution for
        // at least 90% of every split budget; at full resolution on paced SfM runs, reserve
        // up to 10% exclusively for persistently oversized (> ~16 px sigma) unresolved slabs
        // using exponentially-decayed screen share across windows so rarely-visited close-up
        // walking-path slabs, wheels, and poles subdivide cleanly without starving mid-field detail.
        const Tensor* slab_share_src =
            (_persistent_screen_share.is_valid() && _persistent_screen_share.numel() == n)
                ? &_persistent_screen_share
                : ((_splat_data->_max_screen_share.is_valid() && _splat_data->_max_screen_share.numel() == n)
                       ? &_splat_data->_max_screen_share
                       : nullptr);
        const bool slab_reserve_active =
            !surfel_mode() && _schedule.paced_growth && _coarse_resolution_cap >= 1.0f &&
            slab_share_src != nullptr;
        Tensor slab_exterior_mask;
        if (slab_reserve_active && _camera_hull_valid && _orbit_radius > 0.0f &&
            _splat_data->means().device() == Device::CUDA && _splat_data->means().shape()[0] == n) {
            slab_exterior_mask = Tensor::zeros_bool({n}, Device::CUDA);
            mrnf_strategy::launch_far_field_mask(
                _splat_data->means().ptr<float>(),
                _cam_centroid[0], _cam_centroid[1], _cam_centroid[2],
                1.10f * _orbit_radius,
                slab_exterior_mask.ptr<bool>(),
                n);
        }
        Tensor slab_split_mask;
        const auto read_packed_counts = [&](int64_t(&out)[4], const char*) {
            const cudaStream_t s = lfs::core::getCurrentCUDAStream();
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(out, _refine_counts_dev.ptr<int64_t>(),
                                4 * sizeof(int64_t), cudaMemcpyDeviceToHost, s),
                "MRNF packed counts D2H");
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(s), "MRNF packed counts D2H sync");
        };
        const auto sample_partition_with_slab_reserve = [&](const Tensor& part_weights, const int part_k,
                                                            const uint64_t part_seed) -> Tensor {
            if (part_k <= 0)
                return {};
            if (!slab_reserve_active || part_k < 10)
                return sample_gumbel_topk(part_weights, part_k, part_seed);
            const int slab_quota = (part_k * 3) / 20; // strictly bounded <= 15%
            const auto slab_excess = ((*slab_share_src - 0.025f) / 0.025f).clamp(0.0f, 8.0f);
            auto slab_active_mask = (part_weights > 0.0f);
            // Slab reserve targets close-up interior surface pancakes inside the camera hull,
            // never exterior far-field sheets outside 1.10x orbit radius (owned by exterior EWA).
            if (slab_exterior_mask.is_valid() && slab_exterior_mask.numel() == n) {
                slab_active_mask = slab_active_mask.logical_and(slab_exterior_mask.logical_not());
            } else if (_far_field_mask.is_valid() && _far_field_mask.numel() == n) {
                slab_active_mask = slab_active_mask.logical_and(_far_field_mask.logical_not());
            }
            const float mean_pw =
                part_weights.sum().item<float>() / static_cast<float>(std::max<size_t>(1, n));
            const Tensor slab_base =
                (std::isfinite(mean_pw) && mean_pw > 0.0f) ? (part_weights + (0.10f * mean_pw)) : part_weights;
            Tensor slab_weights = (slab_base * slab_excess).masked_fill(slab_active_mask.logical_not(), 0.0f);
            kernels::launch_packed_refine_counts(
                nullptr, 0, nullptr, 0,
                slab_weights.ptr<float>(), n,
                nullptr, 0,
                _refine_counts_dev.ptr<int64_t>());
            int64_t slab_counts[4] = {0, 0, 0, 0};
            read_packed_counts(slab_counts, "MRNF slab reserve nnz D2H");
            const int slab_take = std::min(slab_quota, static_cast<int>(slab_counts[2]));
            if (slab_take <= 0)
                return sample_gumbel_topk(part_weights, part_k, part_seed);
            Tensor slab_inds = sample_gumbel_topk(slab_weights, slab_take, part_seed + 17);
            const int actual_slab = slab_inds.is_valid() ? static_cast<int>(slab_inds.numel()) : 0;
            if (actual_slab <= 0)
                return sample_gumbel_topk(part_weights, part_k, part_seed);
            auto ones_b = Tensor::ones_bool({static_cast<size_t>(actual_slab)}, Device::CUDA);
            if (!slab_split_mask.is_valid()) {
                slab_split_mask = Tensor::zeros_bool({n}, Device::CUDA);
            }
            slab_split_mask.index_put_(slab_inds, ones_b);
            const int main_take = part_k - actual_slab;
            if (main_take <= 0)
                return slab_inds;
            Tensor remaining_weights = part_weights.clone();
            Tensor slab_mask = Tensor::zeros_bool({n}, Device::CUDA);
            slab_mask.index_put_(slab_inds, ones_b);
            remaining_weights.masked_fill_(slab_mask, 0.0f);
            Tensor main_inds = sample_gumbel_topk(remaining_weights, main_take, part_seed);
            if (!main_inds.is_valid() || main_inds.numel() == 0)
                return slab_inds;
            return Tensor::cat({main_inds, slab_inds}, 0);
        };
        const auto sample_with_slab_reserve = [&](const Tensor& base_weights, const int total_k,
                                                  const uint64_t base_seed) -> Tensor {
            if (total_k <= 0)
                return {};
            if (!slab_reserve_active || total_k < 10)
                return sample_with_roi_share(base_weights, total_k, base_seed);
            // Split ROI quota ONCE across the full budget so slab reserve preserves ROI shares exactly.
            const auto split = split_growth_by_roi(*_optimizer, base_weights, total_k);
            if (!split)
                return sample_partition_with_slab_reserve(base_weights, total_k, base_seed);
            std::vector<Tensor> parts;
            if (split->roi_count > 0) {
                auto p = sample_partition_with_slab_reserve(
                    split->roi_weights, static_cast<int>(split->roi_count), base_seed);
                if (p.is_valid() && p.numel() > 0)
                    parts.push_back(std::move(p));
            }
            if (split->rest_count > 0) {
                auto p = sample_partition_with_slab_reserve(
                    split->rest_weights, static_cast<int>(split->rest_count),
                    base_seed ^ 0x9e3779b97f4a7c15ull);
                if (p.is_valid() && p.numel() > 0)
                    parts.push_back(std::move(p));
            }
            if (parts.empty())
                return {};
            return parts.size() == 1 ? parts[0] : Tensor::cat(parts, 0);
        };

        Tensor replace_weights;
        if (requested_replace > 0) {
            replace_weights = build_replace_parent_weights(n, active_mask, trainable_mask, edge_guidance,
                                                           _refine_weight_max);
        }

        if (!_refine_counts_dev.is_valid() || _refine_counts_dev.numel() < 4) {
            _refine_counts_dev = Tensor::zeros({4}, Device::CUDA, DataType::Int64);
        }
        kernels::launch_packed_refine_counts(
            refine_candidates.ptr<bool>(), n,
            nullptr, 0,
            (replace_weights.is_valid() ? replace_weights.ptr<float>() : nullptr),
            (replace_weights.is_valid() ? n : 0),
            nullptr, 0,
            _refine_counts_dev.ptr<int64_t>());
        int64_t host_counts[4] = {0, 0, 0, 0};
        read_packed_counts(host_counts, "MRNF grow packed counts D2H");
        float effective_grow_fraction = _params->grow_fraction;
        if (_coarse_resolution_cap >= 1.0f && iter <= _schedule.early_grow_end)
            effective_grow_fraction = std::max(effective_grow_fraction, _schedule.early_grow_fraction);
        effective_grow_fraction *= _schedule.grow_boost;
        const int desired_total = static_cast<int>(
            std::round(static_cast<float>(host_counts[0]) * effective_grow_fraction));
        const int selectable_replace = static_cast<int>(host_counts[2]);

        if (requested_replace > 0) {
            actual_replace = std::min(requested_replace, selectable_replace);
            if (actual_replace > 0) {
                // grow-only index/mask scratch (no per-refine driver alloc).
                _densify_n_scratch.ensure_n(n, Device::CUDA);
                replace_inds = sample_with_slab_reserve(replace_weights, actual_replace, seed);
                actual_replace = replace_inds.is_valid() ? static_cast<int>(replace_inds.numel()) : 0;
                if (actual_replace > 0) {
                    replace_mask = _densify_n_scratch.bool_a_view(n);
                    replace_mask.zero_();
                    auto true_vals = Tensor::ones_bool({static_cast<size_t>(actual_replace)}, Device::CUDA);
                    replace_mask.index_put_(replace_inds, true_vals);
                }
            }
        }

        if (!replace_only && iter < static_cast<int>(_params->grow_until_iter)) {
            above_threshold = refine_candidates;
            n_grow = std::max(0, desired_total - actual_replace);
            // Every exchanged slot goes to growth, also when the error-driven demand is smaller.
            n_grow = std::max(n_grow, exchange_extra);
            if (physical_budget < cap_budget && n_grow > budget - actual_replace) {
                note_vram_growth_limit(*_splat_data, _optimizer.get(),
                                       static_cast<size_t>(std::max(0, budget - actual_replace)),
                                       static_cast<size_t>(n_grow));
            }
            n_grow = std::min(n_grow, budget - actual_replace);
        }

        if (n_grow > 0) {
            Tensor growth_weights = above_threshold * _refine_weight_max;
            mrnf_strategy::launch_apply_edge_guidance(growth_weights.ptr<float>(), edge_guidance,
                                                      static_cast<size_t>(growth_weights.numel()));

            if (replace_mask.is_valid()) {
                // Keep replacement and growth disjoint on device instead of
                // deduplicating sampled indices on the host.
                growth_weights.masked_fill_(replace_mask, 0.0f);
            }

            // Growth nnz is data-dependent on replace_mask — second packed slot.
            kernels::launch_packed_refine_counts(
                nullptr, 0, nullptr, 0,
                growth_weights.ptr<float>(), n,
                nullptr, 0,
                _refine_counts_dev.ptr<int64_t>());
            read_packed_counts(host_counts, "MRNF growth nnz D2H");
            const int selectable_growth = static_cast<int>(host_counts[2]);
            if (selectable_growth > 0) {
                const int growth_budget = std::min(n_grow, selectable_growth);
                growth_inds = sample_with_slab_reserve(growth_weights, growth_budget, seed + 1);
            }
        }

        result.replacement_count = replace_inds.is_valid() ? static_cast<int>(replace_inds.numel()) : 0;
        result.growth_count = growth_inds.is_valid() ? static_cast<int>(growth_inds.numel()) : 0;

        const auto assemble_split_indices = [&]() {
            std::vector<Tensor> split_parts;
            if (replace_inds.is_valid() && replace_inds.numel() > 0)
                split_parts.push_back(replace_inds);
            if (growth_inds.is_valid() && growth_inds.numel() > 0)
                split_parts.push_back(growth_inds);
            if (split_parts.size() == 1)
                return split_parts[0];
            if (split_parts.size() > 1)
                return Tensor::cat(split_parts, 0);
            return Tensor{};
        };
        split_indices = assemble_split_indices();

        // Release per-splat sampling intermediates before exchange ranking and child staging.
        active_mask = Tensor();
        trainable_mask = Tensor();
        refine_candidates = Tensor();
        above_threshold = Tensor();
        replace_weights = Tensor();
        replace_mask = Tensor();
        _precomputed_edge_scores = Tensor();
        _edge_precompute_valid = false;

        if (exchange_quota > 0 && split_indices.is_valid() && split_indices.numel() > 0) {
            const size_t sampled = split_indices.numel();
            const size_t over_cap = sampled > static_cast<size_t>(physical_budget)
                                        ? sampled - static_cast<size_t>(physical_budget)
                                        : 0;
            const size_t wanted_victims = std::min(over_cap, exchange_quota);
            if (wanted_victims > 0) {
                Tensor excluded = Tensor::zeros_bool({n}, Device::CUDA);
                mrnf_strategy::launch_fill_index_mask(
                    split_indices.ptr<int64_t>(), split_indices.numel(), excluded.ptr<bool>());
                const auto victims = select_exchange_victims(wanted_victims, excluded);
                if (victims.is_valid() && victims.numel() > 0) {
                    soft_delete_rows(victims);
                    result.exchange_victim_indices = victims;
                    result.exchange_victims = victims.numel();
                    LFS_COUNTER_ADD("strategy.mrnf.exchanged",
                                    static_cast<int64_t>(result.exchange_victims));
                }
                if (result.exchange_victims < wanted_victims) {
                    const size_t allowed_total = static_cast<size_t>(physical_budget) + result.exchange_victims;
                    const size_t allowed_growth = allowed_total > static_cast<size_t>(result.replacement_count)
                                                      ? allowed_total - static_cast<size_t>(result.replacement_count)
                                                      : 0;
                    if (growth_inds.is_valid() && growth_inds.numel() > allowed_growth) {
                        growth_inds = growth_inds.slice(0, 0, allowed_growth).contiguous();
                        result.growth_count = static_cast<int>(allowed_growth);
                        split_indices = assemble_split_indices();
                    }
                }
            }
        }
        replace_inds = Tensor();
        growth_inds = Tensor();

        if (_exchange_importance_sum.is_valid() && _exchange_importance_sum.numel() == n) {
            _exchange_free_before_growth = _free_mask.is_valid()
                                               ? _free_mask.slice(0, 0, n).clone()
                                               : Tensor::zeros_bool({n}, Device::CUDA);
        }

        if (!split_indices.is_valid() || split_indices.numel() == 0) {
            publish_vram_attribution();
            return result;
        }

        assert(_params->max_cap <= 0 ||
               current_active - result.exchange_victims + split_indices.numel() <=
                   static_cast<size_t>(_params->max_cap));

        // Keep split parents in ascending (Morton) row order so free-slot refills
        // match parent and destination quantiles and preserve spatial locality.
        if (split_indices.numel() > 1) {
            const size_t k = split_indices.numel();
            const int sort_bits = std::max(1, static_cast<int>(std::bit_width(n)));
            const size_t temp_bytes = mrnf_strategy::sort_int64_temp_bytes(k, sort_bits);
            auto sorted = Tensor::empty({k}, split_indices.device(), DataType::Int64);
            Tensor temp = temp_bytes > 0
                              ? Tensor::empty({temp_bytes}, split_indices.device(), DataType::UInt8)
                              : Tensor();
            mrnf_strategy::launch_sort_int64(
                split_indices.ptr<int64_t>(), sorted.ptr<int64_t>(), k,
                temp.is_valid() ? temp.ptr<uint8_t>() : nullptr, temp_bytes, nullptr, sort_bits);
            split_indices = std::move(sorted);
        }

        result.split_indices = split_indices;

        const size_t K = split_indices.numel();
        const size_t sh_rest = _splat_data->max_sh_coeffs_rest();
        const auto layout_rest = static_cast<uint32_t>(sh_rest);
        const bool use_shN = layout_rest > 0 &&
                             _splat_data->shN().is_valid() &&
                             _splat_data->shN().numel() > 0;

        if (_temporal_motion)
            _temporal_motion->reset_rows(split_indices);
        _optimizer->reset_rows_all_groups(split_indices);
        zero_adam_grads_at_indices(*_optimizer, split_indices, layout_rest);

        // Children are staged in canonical fp32 (the SH rest dominates). Large
        // growth events are split into chunks so the staging rows and the SH
        // re-encode batch stay bounded instead of scaling with every new child.
        // A q16 SH block touched by several chunks is re-encoded once per chunk,
        // so its values may differ from a single pass by one quantization step.
        constexpr std::size_t CHILD_CHUNK_BYTES = 16ull << 20;
        const std::size_t child_row_bytes = (3 + 4 + 3 + 3 + 1 + (use_shN ? sh_rest * 3 : 0)) * sizeof(float) +
                                            (_temporal_motion ? 2 * sizeof(TemporalMotion) : 0);
        // One rule per refine: refills and growth alike split at the cap. Free and retired slots
        // count as present because they are being refilled back into the live budget now.
        const bool split_at_cap = at_cap(current_active + std::max(_last_retired, fillable_free));
        const int refine_idx = iter / std::max(1, static_cast<int>(_params->refine_every));
        const bool alternate_rod_mid_axis = (refine_idx & 1) != 0;
        const auto [reused, n_append] = split_parents_into_children(
            split_indices, std::max<std::size_t>(1, CHILD_CHUNK_BYTES / child_row_bytes),
            split_at_cap, slab_split_mask, alternate_rod_mid_axis);

        // One active count for the log and the gauge, read only when either is on.
        const bool debug_log = lfs::core::Logger::get().is_enabled(lfs::core::LogLevel::Debug);
        const bool gauges_on = lfs::diagnostics::VramProfiler::instance().enabled();
        const size_t live_after = debug_log || gauges_on ? active_count() : 0;
        LOG_DEBUG("MRNF: split {} splats at iter {} (reused: {}, appended: {}, active: {}, total slots: {})",
                  K, iter, reused, n_append, live_after, _splat_data->size());
        LFS_COUNTER_ADD("strategy.mrnf.split", K);
        LFS_COUNTER_ADD("strategy.mrnf.appended", n_append);
        if (gauges_on) {
            LFS_GAUGE("model.gaussians.live", live_after);
        }
        LFS_GAUGE("model.gaussians.capacity", static_cast<double>(_splat_data->size()));
        publish_vram_attribution();
        return result;
    }

    std::pair<size_t, size_t> MRNF::split_parents_into_children(
        const lfs::core::Tensor& split_indices, const size_t chunk_rows, const bool split_at_cap,
        const lfs::core::Tensor& slab_split_mask, const bool alternate_rod_mid_axis) {
        using namespace lfs::core;
        assert(split_indices.ndim() == 1 && split_indices.dtype() == DataType::Int64 && chunk_rows > 0);
        const size_t K = split_indices.numel();
        const size_t sh_rest = _splat_data->max_sh_coeffs_rest();
        const bool use_shN = sh_rest > 0 &&
                             _splat_data->shN().is_valid() &&
                             _splat_data->shN().numel() > 0;
        const float conserve_axis_scale = cap_split_axis_scale(split_at_cap);

        // Parents and child destinations are disjoint rows, so each chunk splits
        // its own parents and places its own children.
        // Local to the refine event so the staging storage returns to the CUDA
        // pool before the next phase; no later refine reads the prior children.
        DensifyChildWorkspace densify_ws;
        densify_ws.ensure(std::min(K, chunk_rows), sh_rest, use_shN, /*sh0_flat_layout=*/false, Device::CUDA);
        _densify_child_required_peak_bytes = std::max(
            _densify_child_required_peak_bytes, densify_ws.required_bytes());
        _densify_child_allocated_peak_bytes = std::max(
            _densify_child_allocated_peak_bytes, densify_ws.resident_bytes());
        publish_vram_attribution();

        // Hoist trainable free-slot compaction once outside the chunk loop so multi-chunk
        // splits consume a single cursor instead of scanning _free_mask every chunk.
        Tensor precomputed_free_indices;
        size_t free_cursor = 0;
        if (_free_mask.is_valid()) {
            const size_t current_size = static_cast<size_t>(_splat_data->size());
            if (current_size > 0) {
                auto active_region = _free_mask.slice(0, 0, current_size);
                const size_t n_free = active_region.count_nonzero();
                if (n_free > 0) {
                    precomputed_free_indices = compact_bool_indices(active_region, n_free);
                    if (auto frozen_mask = make_frozen_mask(*_splat_data, current_size, precomputed_free_indices.device());
                        frozen_mask.is_valid() && precomputed_free_indices.numel() > 0) {
                        auto trainable = frozen_mask.index_select(0, precomputed_free_indices).logical_not();
                        precomputed_free_indices =
                            compact_rows_by_mask(precomputed_free_indices, trainable);
                    }
                }
            }
        }

        size_t reused = 0;
        size_t n_append = 0;
        for (size_t first = 0; first < K; first += chunk_rows) {
            const size_t count = std::min(chunk_rows, K - first);
            const Tensor chunk_indices = split_indices.slice(0, first, first + count);
            auto child_means = densify_ws.means_view(count);
            auto child_log_scales = densify_ws.scales_view(count);
            auto child_raw_opacities = densify_ws.opacities_view(count);
            auto child_rotations = densify_ws.rotations_view(count);
            auto child_sh0 = densify_ws.sh0_view(count);
            Tensor child_shN = use_shN ? densify_ws.shN_view(count) : Tensor();

            // The LAS kernel only needs linear shN to copy child rows. shN itself is unchanged
            // for the parent rows, so keep the resident swizzled buffer in place and gather the
            // selected child rows below.
            const bool has_flat_mask =
                surfel_mode() && _flat_class_mask.is_valid() &&
                _flat_class_mask.device() == lfs::core::Device::CUDA &&
                _flat_class_mask.dtype() == lfs::core::DataType::Bool &&
                _flat_class_mask.numel() == static_cast<size_t>(_splat_data->size());
            const bool use_split_clearance = camera_clearance_guard_active();
            const auto split_clearance =
                use_split_clearance ? _camera_clearance.kernel_params() : mrnf_strategy::CameraClearanceParams{};
            const bool use_split_envelope = _support_envelope.valid();
            const auto split_envelope =
                use_split_envelope ? _support_envelope.kernel_params() : mrnf_strategy::SupportEnvelopeParams{};
            if (use_split_envelope) {
                _support_envelope.grid().sync_to_stream(lfs::core::getCurrentCUDAStream());
            }
            // Keep crisp classic 3D subdivision for regular splits; apply analytical
            // coverage-conserving slab/pole subdivision strictly on the <=10% slab reserve.
            if (slab_split_mask.is_valid() && slab_split_mask.numel() > 0) {
                kernels::launch_slab_split_gaussians_inplace(
                    _splat_data->means().ptr<float>(),
                    _splat_data->rotation_raw().ptr<float>(),
                    _splat_data->scaling_raw().ptr<float>(),
                    _splat_data->sh0().ptr<float>(),
                    nullptr,
                    _splat_data->opacity_raw().ptr<float>(),
                    child_means.ptr<float>(),
                    child_rotations.ptr<float>(),
                    child_log_scales.ptr<float>(),
                    child_sh0.ptr<float>(),
                    nullptr,
                    child_raw_opacities.ptr<float>(),
                    chunk_indices.ptr<int64_t>(),
                    static_cast<int>(count),
                    0,
                    slab_split_mask.ptr<bool>(),
                    slab_split_mask.numel(),
                    alternate_rod_mid_axis,
                    nullptr,
                    conserve_axis_scale,
                    surfel_mode(),
                    has_flat_mask ? _flat_class_mask.ptr<bool>() : nullptr,
                    has_flat_mask ? _flat_class_mask.numel() : 0,
                    use_split_clearance ? &split_clearance : nullptr,
                    use_split_envelope ? &split_envelope : nullptr);
            } else {
                const bool use_cov_conserving_3d = false;
                kernels::launch_long_axis_split_gaussians_inplace(
                    _splat_data->means().ptr<float>(),
                    _splat_data->rotation_raw().ptr<float>(),
                    _splat_data->scaling_raw().ptr<float>(),
                    _splat_data->sh0().ptr<float>(),
                    nullptr,
                    _splat_data->opacity_raw().ptr<float>(),
                    child_means.ptr<float>(),
                    child_rotations.ptr<float>(),
                    child_log_scales.ptr<float>(),
                    child_sh0.ptr<float>(),
                    nullptr,
                    child_raw_opacities.ptr<float>(),
                    chunk_indices.ptr<int64_t>(),
                    static_cast<int>(count),
                    0,
                    nullptr,
                    conserve_axis_scale,
                    surfel_mode(),
                    has_flat_mask ? _flat_class_mask.ptr<bool>() : nullptr,
                    has_flat_mask ? _flat_class_mask.numel() : 0,
                    use_split_clearance ? &split_clearance : nullptr,
                    use_split_envelope ? &split_envelope : nullptr,
                    use_cov_conserving_3d);
            }

            if (use_shN) {
                lfs::training::sh_value::gather_shN_to_canonical(
                    *_splat_data, chunk_indices, child_shN);
            }

            Tensor inherited_motion;
            Tensor reset_motion;
            if (_temporal_motion) {
                inherited_motion = _temporal_motion->gather_motion(chunk_indices);
                reset_motion = TemporalMotionState::zero_rows(count);
            }
            size_t append_start = 0;
            Tensor filled;
            lfs::training::sh_value::ShNMutationBatch shn_batch(*_splat_data);
            if (precomputed_free_indices.is_valid() && free_cursor < precomputed_free_indices.numel()) {
                auto [filled_indices, remaining_after_fill] = fill_free_slots_with_data(
                    child_means,
                    child_rotations,
                    child_log_scales,
                    child_sh0,
                    child_shN,
                    child_raw_opacities,
                    static_cast<int64_t>(count),
                    &shn_batch,
                    &precomputed_free_indices,
                    &free_cursor);
                append_start = count - static_cast<size_t>(remaining_after_fill);
                filled = std::move(filled_indices);
            }

            if (_temporal_motion && append_start > 0) {
                _temporal_motion->replace_rows(filled, inherited_motion.slice(0, 0, append_start),
                                               reset_motion.slice(0, 0, append_start));
            }
            // Reset split-parent (in-place child 1) and reused-slot peak/render history BEFORE
            // append_child_rows enlarges _splat_data so auxiliary history tensor lengths still match.
            clear_peak_history(chunk_indices);
            if (append_start > 0)
                clear_peak_history(filled);
            const size_t rows_before_append = static_cast<size_t>(_splat_data->size());
            const size_t appended = append_child_rows(
                child_means,
                child_rotations,
                child_log_scales,
                child_sh0,
                child_shN,
                child_raw_opacities,
                append_start,
                count,
                &shn_batch);
            if (_temporal_motion && appended > 0)
                _temporal_motion->append_copies(inherited_motion.slice(0, append_start, append_start + appended));
            n_append += appended;
            if (_ray_depth_state.is_valid() && append_start + appended > 0) {
                const Tensor child_rows = split_child_rows(filled, rows_before_append, appended);
                const size_t inherited = append_start + appended;
                const Tensor parents = chunk_indices.slice(0, 0, inherited).contiguous();
                LFS_ASSERT_MSG(child_rows.ndim() == 1 && child_rows.numel() == inherited &&
                                   child_rows.dtype() == DataType::Int64 &&
                                   parents.ndim() == 1 && parents.numel() == inherited,
                               "MRNF ray-depth inheritance needs one parent and one child row per split");
                mrnf_strategy::launch_ray_depth_inherit(
                    _ray_depth_state.ptr<float>(), parents.ptr<int64_t>(), child_rows.ptr<int64_t>(),
                    inherited);
            }
            if (_signed_evidence.is_valid()) {
                reset_signed_evidence_rows(chunk_indices);
                if (append_start + appended > 0) {
                    reset_signed_evidence_rows(split_child_rows(filled, rows_before_append, appended));
                }
            }
            clear_rendered_support(chunk_indices);
            shn_batch.flush();
            reused += append_start;
        }

        return {reused, n_append};
    }

    lfs::core::Tensor MRNF::build_replace_parent_weights(
        const size_t n,
        const lfs::core::Tensor& active_mask,
        const lfs::core::Tensor& trainable_mask,
        const mrnf_strategy::EdgeGuidance& edge_guidance,
        const lfs::core::Tensor& need) const {
        using namespace lfs::core;

        const auto& raw_opacities = _splat_data->opacity_raw();
        const auto visibility = growth_visibility();
        assert(raw_opacities.is_contiguous() && raw_opacities.numel() == n);
        assert(visibility.ndim() == 1 && visibility.numel() == n);
        assert(!active_mask.is_valid() || (active_mask.ndim() == 1 && active_mask.numel() == n));
        assert(!trainable_mask.is_valid() || (trainable_mask.ndim() == 1 && trainable_mask.numel() == n));
        auto w_view = _densify_n_scratch.f32_a_view(n);
        mrnf_strategy::launch_replace_parent_weights(
            raw_opacities.ptr<float>(), visibility.ptr<float>(),
            active_mask.is_valid() ? active_mask.ptr<bool>() : nullptr,
            trainable_mask.is_valid() ? trainable_mask.ptr<bool>() : nullptr,
            edge_guidance, w_view.ptr<float>(), n);
        if (need.is_valid()) {
            assert(need.ndim() == 1 && need.numel() == n);
            w_view.mul_(need);
        }
        return w_view;
    }

    lfs::core::Tensor MRNF::compute_refine_candidates() const {
        using namespace lfs::core;
        auto candidate_weights = apply_crop_damping_to_scores(*_optimizer, _refine_weight_max);
        // Growth draws in proportion to the compressed score, so every splat with any score is a
        // candidate and zero-score splats never grow.
        const auto visibility = growth_visibility();
        return (candidate_weights > 0.0f) && (visibility > 0.0f);
    }

    void MRNF::compact_splats(const lfs::core::Tensor& keep_mask) {
        LOG_TIMER("MRNF::compact_splats");
        using namespace lfs::core;
        if (_optimizer) {
            _optimizer->flush_lazy_adam(getCurrentCUDAStream());
        }

        const size_t old_size = static_cast<size_t>(_splat_data->size());
        Tensor valid_indices = keep_mask.nonzero().squeeze(-1);
        const size_t new_size = valid_indices.numel();
        // Stage allocations before changing the model's row layout.
        std::optional<TemporalMotionState> compacted_motion;
        if (_temporal_motion)
            compacted_motion.emplace(_temporal_motion->select_rows(valid_indices));
        const size_t cap = _params->max_cap > 0 ? static_cast<size_t>(_params->max_cap) : 0;

        // Gather kept rows into one max-capacity destination so compaction keeps
        // at most the source and destination allocations live concurrently.
        auto compact = [&](Tensor& t) {
            if (!t.is_valid() || t.numel() == 0)
                return;
            auto dims = t.shape().dims();
            dims[0] = new_size;
            const size_t dest_cap = cap > 0 ? cap : new_size;
            Tensor dest = Tensor::zeros_direct(
                TensorShape(dims), dest_cap, t.device(), t.dtype());
            t.index_select_into(dest, 0, valid_indices, BoundaryMode::Assert);
            t = std::move(dest);
        };

        // shN is swizzled — compact via block-aware gather.
        const auto layout_rest_u32 = static_cast<uint32_t>(_splat_data->max_sh_coeffs_rest());
        auto compact_shN_swizzled = [&](Tensor& t, size_t cap_rows, int uint8_fill = -1) {
            if (!t.is_valid() || t.numel() == 0)
                return;
            if (layout_rest_u32 == 0)
                return;
            auto idx_i32 = valid_indices.as_dtype(lfs::core::DataType::Int32);
            const size_t cap_floats = cap_rows > 0 ? lfs::core::sh_swizzled_float_count(cap_rows, layout_rest_u32)
                                                   : lfs::core::sh_swizzled_float_count(new_size, layout_rest_u32);
            const size_t logical_floats = lfs::core::sh_swizzled_float_count(new_size, layout_rest_u32);
            auto fresh = Tensor::zeros_direct(TensorShape({logical_floats}), cap_floats, t.device(), t.dtype());
            if (t.dtype() == DataType::Float32) {
                lfs::core::shN_swizzled_gather_self(
                    t.ptr<float>(), fresh.ptr<float>(),
                    idx_i32.ptr<int>(), new_size, 0, layout_rest_u32);
            } else if (t.dtype() == DataType::UInt8 || t.dtype() == DataType::Bool) {
                if (uint8_fill >= 0 && cap_floats > 0) {
                    fresh.commit_rows(cap_floats);
                    const cudaError_t err = cudaMemsetAsync(
                        fresh.ptr<uint8_t>(),
                        static_cast<unsigned char>(uint8_fill),
                        cap_floats * sizeof(uint8_t),
                        fresh.stream());
                    if (err != cudaSuccess) {
                        throw std::runtime_error(
                            std::string("MRNF::compact_splats: cudaMemsetAsync failed: ") +
                            cudaGetErrorString(err));
                    }
                }
                lfs::core::shN_swizzled_gather_self_u8(
                    t.ptr<uint8_t>(), fresh.ptr<uint8_t>(),
                    idx_i32.ptr<int>(), new_size, 0, layout_rest_u32);
            } else {
                throw std::runtime_error("MRNF::compact_splats: unsupported swizzled shN dtype");
            }
            t = std::move(fresh);
        };

        compact(_splat_data->means());
        compact(_splat_data->sh0());
        if (_splat_data->shN().is_valid() && _splat_data->shN().numel() > 0) {
            if (_splat_data->shN_value_quantized()) {
                lfs::training::sh_value::compact_shN_gather(
                    *_splat_data, valid_indices, old_size, cap);
            } else {
                compact_shN_swizzled(_splat_data->shN(), cap);
            }
        }
        compact(_splat_data->scaling_raw());
        compact(_splat_data->rotation_raw());
        compact(_splat_data->opacity_raw());

        static constexpr ParamType ALL_PARAMS[] = {
            ParamType::Means, ParamType::Sh0, ParamType::ShN,
            ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};

        for (auto pt : ALL_PARAMS) {
            auto* state = _optimizer->get_state_mutable(pt);
            if (!state)
                continue;
            if (state->is_joint()) {
                // Compact packed rows + rebuild zero bounds → free-zero moments
                // (decode under zero bounds is (m,v)=(0,0) regardless of codes).
                if (pt == ParamType::ShN) {
                    // 1D packed [n_floats * bpc]: allocate correct size (zero free-init).
                    // Swizzled gather of multi-byte cells is not needed when bounds are
                    // zeroed — moments restart clean after compact.
                    const int bpc = state->joint_bits == 16 ? 4 : 2;
                    const size_t logical_floats =
                        lfs::core::sh_swizzled_float_count(new_size, layout_rest_u32);
                    const size_t cap_floats = cap > 0
                                                  ? lfs::core::sh_swizzled_float_count(cap, layout_rest_u32)
                                                  : logical_floats;
                    const size_t logical_bytes = logical_floats * static_cast<size_t>(bpc);
                    const size_t cap_bytes = cap_floats * static_cast<size_t>(bpc);
                    state->exp_avg = Tensor::zeros_direct(
                        TensorShape({logical_bytes}), cap_bytes, Device::CUDA, DataType::UInt8);
                    state->size = logical_floats;
                    state->capacity = cap_floats;
                } else {
                    compact(state->exp_avg);
                    state->size = new_size;
                    state->capacity = cap > 0 ? cap : new_size;
                }
                // grow-only zero bounds (free-zero moments after compact).
                ensure_joint_bounds_capacity(state->joint_bounds, new_size, cap,
                                             Device::CUDA, /*zero_all=*/true);
            } else if (pt == ParamType::ShN) {
                compact_shN_swizzled(state->exp_avg, cap, 128);
                state->size = lfs::core::sh_swizzled_float_count(new_size, layout_rest_u32);
                state->capacity = cap > 0 ? lfs::core::sh_swizzled_float_count(cap, layout_rest_u32)
                                          : lfs::core::sh_swizzled_float_count(new_size, layout_rest_u32);
            } else {
                compact(state->exp_avg);
                state->size = new_size;
                state->capacity = cap > 0 ? cap : new_size;
            }
            // Grad buffers match param dtype/shape (fp32), not joint packed bytes.
            // Fused FastGS leaves grads empty; rebuilding them here would be a
            // 2.48 GiB spike. Preserve the allocated-grad path unchanged.
            if (!(state->grad.is_valid() && state->grad.numel() > 0)) {
                state->grad = {};
            } else if (pt == ParamType::ShN) {
                if (layout_rest_u32 > 0 && state->capacity > 0) {
                    const size_t logical_floats =
                        lfs::core::sh_swizzled_float_count(new_size, layout_rest_u32);
                    state->grad = Tensor::zeros_direct(
                        TensorShape({logical_floats}), state->capacity, Device::CUDA);
                } else {
                    state->grad = {};
                }
            } else if (state->exp_avg.is_valid()) {
                // Param shape for this type (means/sh0/etc.)
                Tensor* param_t = nullptr;
                switch (pt) {
                case ParamType::Means:
                    param_t = &_splat_data->means();
                    break;
                case ParamType::Sh0:
                    param_t = &_splat_data->sh0();
                    break;
                case ParamType::Scaling:
                    param_t = &_splat_data->scaling_raw();
                    break;
                case ParamType::Rotation:
                    param_t = &_splat_data->rotation_raw();
                    break;
                case ParamType::Opacity:
                    param_t = &_splat_data->opacity_raw();
                    break;
                default:
                    break;
                }
                if (param_t && param_t->is_valid()) {
                    if (cap > 0) {
                        state->grad = Tensor::zeros_direct(
                            param_t->shape(), cap, param_t->device());
                    } else {
                        state->grad = Tensor::zeros(param_t->shape(), param_t->device());
                    }
                } else if (!state->is_joint()) {
                    // Legacy fallback: moments share param shape
                    if (cap > 0) {
                        state->grad = Tensor::zeros_direct(
                            state->exp_avg.shape(), cap, state->exp_avg.device());
                    } else {
                        state->grad = Tensor::zeros(state->exp_avg.shape(), state->exp_avg.device());
                    }
                }
            }
            // Capacity invariant after compact: capacity >= size.
            LFS_DEBUG_ASSERT_MSG(state->capacity >= state->size,
                                 "MRNF::compact_splats: state.capacity < state.size");
        }

        const auto& info = _splat_data->_densification_info;
        if (info.is_valid() && info.ndim() == 2 && info.shape()[1] == old_size) {
            // densification_info is [2, N] — capacity is along dim 0, so allocate exact
            // gather into a fresh [2, new_size] (no max_cap reserve on this aux).
            auto dims = info.shape().dims();
            dims[1] = new_size;
            Tensor dest = Tensor::zeros(TensorShape(dims), info.device(), info.dtype());
            info.index_select_into(dest, 1, valid_indices, BoundaryMode::Assert);
            _splat_data->_densification_info = std::move(dest);
        }
        if (_splat_data->_max_screen_share.is_valid() &&
            _splat_data->_max_screen_share.numel() == old_size) {
            Tensor dest = Tensor::zeros({new_size}, _splat_data->_max_screen_share.device(),
                                        _splat_data->_max_screen_share.dtype());
            _splat_data->_max_screen_share.index_select_into(
                dest, 0, valid_indices, BoundaryMode::Assert);
            _splat_data->_max_screen_share = std::move(dest);
        }
        // deleted mask must track the new live N for VkSplat. Compact
        // when sized to the pre-compact N; otherwise rebuild/clear so a stale
        // pre-compact mask cannot freeze the viewport after training.
        if (_splat_data->has_deleted_mask()) {
            if (_splat_data->deleted().numel() == old_size) {
                compact(_splat_data->deleted());
                _splat_data->notify_deleted_mask_changed();
                _splat_data->refresh_deleted_count();
            } else {
                LOG_WARN("MRNF::compact_splats: deleted mask numel {} != old size {}; reconciling",
                         _splat_data->deleted().numel(), old_size);
                _splat_data->reconcile_deleted_mask();
            }
        }
        if (_free_mask.is_valid() && old_size > 0) {
            // Compact the live prefix of free_mask, then extend to max_cap with free=false tail.
            auto live = _free_mask.slice(0, 0, old_size);
            auto dims = live.shape().dims();
            dims[0] = new_size;
            const size_t dest_cap = cap > 0 ? cap : new_size;
            Tensor dest = Tensor::zeros_direct(
                TensorShape(dims), dest_cap, live.device(), live.dtype());
            live.index_select_into(dest, 0, valid_indices, BoundaryMode::Assert);
            if (cap > new_size) {
                // Tail beyond new_size is already zeroed by zeros_direct → free=false.
                // Grow logical size to cap so free_mask covers the reserved range.
                dest.append_zeros(cap - new_size);
            }
            _free_mask = std::move(dest);
        }
        if (_refine_weight_max.is_valid() && _refine_weight_max.numel() > new_size)
            compact(_refine_weight_max);
        if (compacted_motion)
            *_temporal_motion = std::move(*compacted_motion);
        if (_ray_depth_state.is_valid() && _ray_depth_state.shape()[0] == old_size)
            compact(_ray_depth_state);
        else
            _ray_depth_state = Tensor();
        if (_signed_evidence.is_valid() && _signed_evidence.shape()[0] == old_size)
            compact(_signed_evidence);
        else
            _signed_evidence = Tensor();
        if (_rendered_count.is_valid() && _rendered_count.numel() > new_size)
            compact(_rendered_count);
        if (_window_contrib_views.is_valid() && _window_contrib_views.numel() > new_size)
            compact(_window_contrib_views);
        if (_window_expected_alpha.is_valid() && _window_expected_alpha.numel() > new_size)
            compact(_window_expected_alpha);
        if (_polish_window_vis.is_valid() && _polish_window_vis.numel() > new_size)
            compact(_polish_window_vis);
        if (_polish_blend_peak.is_valid() && _polish_blend_peak.numel() > new_size)
            compact(_polish_blend_peak);
        if (_planar_surfel_mask.is_valid() && _planar_surfel_mask.numel() == old_size)
            compact(_planar_surfel_mask);
        else if (_planar_surfel_mask.is_valid())
            _planar_surfel_mask = Tensor();
        auto& lazy_step = _optimizer->lazy_last_step_mutable();
        if (lazy_step.is_valid() && lazy_step.ndim() == 2 &&
            lazy_step.shape()[0] == old_size && lazy_step.shape()[1] == 2) {
            compact(lazy_step);
        } else if (lazy_step.is_valid()) {
            lazy_step = Tensor();
        }
        auto& geom_step = _optimizer->geom_last_step_mutable();
        if (geom_step.is_valid() && geom_step.ndim() == 2 &&
            geom_step.shape()[0] == old_size && geom_step.shape()[1] == 2) {
            compact(geom_step);
        } else if (geom_step.is_valid()) {
            geom_step = Tensor();
        }
        flush_blend_peak_scale();
        for (auto* rows : {&_blend_peak, &_step_blend_peak, &_renders, &_persistent_screen_share}) {
            if (rows->is_valid() && rows->numel() == old_size)
                compact(*rows);
            else
                *rows = Tensor();
        }
        if (_precomputed_edge_scores.is_valid() && _precomputed_edge_scores.numel() > new_size)
            compact(_precomputed_edge_scores);
        if (_edge_score_sum.is_valid() && _edge_score_sum.numel() > new_size)
            compact(_edge_score_sum);
        const bool has_exchange_state = _exchange_importance_sum.is_valid() ||
                                        _exchange_birth.is_valid();
        const bool exchange_state_aligned =
            !has_exchange_state ||
            (_exchange_importance_sum.is_valid() &&
             _exchange_importance_sum.numel() == old_size &&
             _exchange_birth.is_valid() && _exchange_birth.numel() == old_size &&
             (!_exchange_view_count.is_valid() || _exchange_view_count.numel() == old_size));
        if (!exchange_state_aligned) {
            reset_exchange_state();
        } else if (has_exchange_state) {
            if (_opportunity_error.is_valid())
                compact(_opportunity_error);
            compact(_exchange_importance_sum);
            if (_exchange_view_count.is_valid())
                compact(_exchange_view_count);
            compact(_exchange_birth);
        }
        const auto compact_exchange_output = [&](Tensor& output) {
            if (!output.is_valid())
                return true;
            if (output.numel() != old_size) {
                output = Tensor();
                return false;
            }
            compact(output);
            return true;
        };
        if (!compact_exchange_output(_exchange_window_views)) {
            _exchange_window_views = Tensor();
        }
        _edge_view_scores = Tensor();
        _edge_view_scores_clean = false;

        remap_frozen_ranges_after_compaction(*_splat_data, valid_indices, old_size);
        apply_frozen_ranges_to_optimizer(*_splat_data, *_optimizer);
        ensure_mean_step_far_mask();
        sync_ray_depth();
    }

    void MRNF::inject_noise(int iter) {
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0)
            return;

        const float lr_mean = static_cast<float>(_optimizer->get_param_lr(ParamType::Means));

        const auto seed = (uint64_t{1} << 32) + static_cast<uint64_t>(iter);
        const auto frozen_mask = make_frozen_mask(*_splat_data, n, _splat_data->means().device());
        auto vis = visibility_accumulator();
        if (vis.is_valid()) {
            vis.sync_to_stream(lfs::core::getCurrentCUDAStream());
        }

        const bool use_envelope = _support_envelope.valid();
        const auto env_params =
            use_envelope ? _support_envelope.kernel_params() : mrnf_strategy::SupportEnvelopeParams{};
        if (use_envelope) {
            _support_envelope.grid().sync_to_stream(lfs::core::getCurrentCUDAStream());
            if (_support_envelope.observer_uvh_dev().is_valid())
                _support_envelope.observer_uvh_dev().sync_to_stream(lfs::core::getCurrentCUDAStream());
        }

        mrnf_strategy::launch_mrnf_noise_injection(
            _splat_data->means().ptr<float>(),
            _splat_data->opacity_raw().ptr<float>(),
            vis.ptr<float>(),
            frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
            frozen_mask.is_valid() ? frozen_mask.numel() : 0,
            lr_mean,
            _params->means_noise_weight,
            _bounds.median_size,
            n, seed, nullptr,
            use_envelope ? &env_params : nullptr);
    }

    void MRNF::set_planar_surfel_mask(lfs::core::Tensor mask) {
        if (!mask.is_valid() || mask.numel() == 0 ||
            mask.device() != lfs::core::Device::CUDA ||
            mask.dtype() != lfs::core::DataType::Bool) {
            _planar_surfel_mask = {};
            return;
        }
        const lfs::core::CUDAStreamGuard guard(mask.stream());
        _planar_surfel_mask = mask.is_contiguous() ? mask.clone() : mask.contiguous();
    }

    void MRNF::clear_rendered_support(const lfs::core::Tensor& indices) {
        if (indices.numel() == 0)
            return;
        const auto zeros = lfs::core::Tensor::zeros({indices.numel()}, _splat_data->means().device());
        if (_rendered_count.is_valid() && _rendered_count.numel() > 0)
            _rendered_count.index_put_(indices, zeros);
        if (_window_contrib_views.is_valid() && _window_contrib_views.numel() > 0)
            _window_contrib_views.index_put_(indices, zeros);
        if (_window_expected_alpha.is_valid() && _window_expected_alpha.numel() > 0)
            _window_expected_alpha.index_put_(indices, zeros);
    }

    void MRNF::clear_peak_history(const lfs::core::Tensor& indices) {
        if (indices.numel() == 0)
            return;
        flush_blend_peak_scale();
        for (auto* rows : {&_blend_peak, &_step_blend_peak, &_renders, &_persistent_screen_share}) {
            if (rows->is_valid() && rows->numel() > 0) {
                rows->index_put_(indices, lfs::core::Tensor::zeros({indices.numel()}, rows->device()));
            }
        }
    }

    void MRNF::clear_planar_surfel_mask(const lfs::core::Tensor& indices) {
        if (_planar_surfel_mask.is_valid() && indices.numel() > 0 &&
            _planar_surfel_mask.dtype() == lfs::core::DataType::Bool &&
            _planar_surfel_mask.numel() == static_cast<size_t>(_splat_data->size())) {
            _planar_surfel_mask.index_put_(
                indices, lfs::core::Tensor::zeros_bool({indices.numel()}, _planar_surfel_mask.device()));
        }
    }

    void MRNF::update_persistent_screen_share(const size_t n, void* const stream) {
        using namespace lfs::core;
        if (n == 0 || !_splat_data || !_splat_data->_max_screen_share.is_valid() ||
            _splat_data->_max_screen_share.device() != Device::CUDA ||
            _splat_data->_max_screen_share.numel() != n) {
            return;
        }
        const auto cur_stream = static_cast<cudaStream_t>(stream);
        if (!_persistent_screen_share.is_valid() ||
            _persistent_screen_share.device() != Device::CUDA ||
            _persistent_screen_share.numel() != n) {
            _persistent_screen_share = _splat_data->_max_screen_share.clone();
        } else {
            _persistent_screen_share.sync_to_stream(cur_stream);
            mrnf_strategy::launch_update_persistent_screen_share(
                _persistent_screen_share.ptr<float>(),
                _splat_data->_max_screen_share.ptr<float>(),
                /*decay=*/0.95f, n, cur_stream);
        }
    }

    void MRNF::apply_decay(int iter) {
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0)
            return;

        const float train_t = static_cast<float>(iter) / static_cast<float>(_params->iterations);
        const auto frozen_mask = make_frozen_mask(*_splat_data, n, _splat_data->means().device());

        assert(!_params->opacity_decay_rendered_only || _params->gut || _rendered_count.numel() == n);
        lfs::core::Tensor reach;
        if (peak_rows_on()) {
            flush_blend_peak_scale();
            ensure_peak_rows(); // rows appended by this refine start within the grace: factor 1
            reach = covered_factor();
        }
        const bool flat_ratio_set =
            _params && (_params->max_flatness_ratio > 0.0f && _params->max_flatness_ratio < 1.0f);
        const bool scale_decay_rendered_only =
            surfel_mode() && _params->opacity_decay_rendered_only && !_params->gut;
        // In LiDAR surfel mode, keep scale_decay_rendered_only (never shrink unrendered walls into
        // pinholes) and grant verified planar wall surfels (_planar_surfel_mask) opaque/scale decay
        // relief while keeping non-planar/floater decay full so stale floaters recycle cleanly.
        // A supported foreground competes with an explicit environment.
        // Taper the opacity prior at solid coverage while keeping its full
        // recycling pressure on translucent particles.
        const bool environment = _params->bg_mode == lfs::core::param::BackgroundMode::Skysphere &&
                                 !_params->use_lidar_priors && !_params->random;
        const bool opaque_preserving_decay = (flat_ratio_set || environment) && !surfel_mode();
        const bool use_planar_decay_mask =
            surfel_mode() && _planar_surfel_mask.is_valid() &&
            _planar_surfel_mask.device() == lfs::core::Device::CUDA &&
            _planar_surfel_mask.dtype() == lfs::core::DataType::Bool &&
            _planar_surfel_mask.is_contiguous() &&
            _planar_surfel_mask.numel() == n;
        if (use_planar_decay_mask) {
            _planar_surfel_mask.sync_to_stream(lfs::core::getCurrentCUDAStream());
        }
        const float rate_scale = static_cast<float>(_schedule.refine_rate);
        const auto opacity_scales = _schedule.opacity_decay;
        const bool have_gpu_means =
            _splat_data->means().device() == lfs::core::Device::CUDA &&
            _splat_data->means().shape()[0] == n;
        const bool use_clearance = have_gpu_means && camera_clearance_guard_active();
        const auto clearance_params =
            use_clearance ? _camera_clearance.kernel_params() : mrnf_strategy::CameraClearanceParams{};
        const bool use_envelope = have_gpu_means && _support_envelope.valid();
        const auto envelope_params =
            use_envelope ? _support_envelope.kernel_params() : mrnf_strategy::SupportEnvelopeParams{};
        const float* se_ptr = have_gpu_means ? signed_evidence_ptr(n) : nullptr;
        if (se_ptr != nullptr) {
            _signed_evidence.sync_to_stream(lfs::core::getCurrentCUDAStream());
        }
        if (use_envelope) {
            _support_envelope.grid().sync_to_stream(lfs::core::getCurrentCUDAStream());
            if (_support_envelope.observer_uvh_dev().is_valid())
                _support_envelope.observer_uvh_dev().sync_to_stream(lfs::core::getCurrentCUDAStream());
        }
        mrnf_strategy::OccludedCloudFilterParams cloud_filter{};
        const bool have_cloud_filter = have_gpu_means && make_cloud_filter_params(n, cloud_filter);
        float* pss_ptr =
            (have_gpu_means && (_schedule.paced_growth || surfel_mode()) &&
             _persistent_screen_share.is_valid() && _persistent_screen_share.device() == lfs::core::Device::CUDA &&
             _persistent_screen_share.numel() == n)
                ? _persistent_screen_share.ptr<float>()
                : nullptr;
        if (pss_ptr != nullptr) {
            _persistent_screen_share.sync_to_stream(lfs::core::getCurrentCUDAStream());
        }
        const float exterior_ewa_limit =
            (pss_ptr != nullptr && _camera_hull_valid &&
             (!_params || !_params->gut) &&
             _projection_limit > 0.0f && _projection_limit < 1.0f)
                ? _projection_limit
                : 0.0f;
        if (!have_cloud_filter && exterior_ewa_limit > 0.0f && _orbit_radius > 0.0f) {
            cloud_filter.cam_centroid_x = _cam_centroid[0];
            cloud_filter.cam_centroid_y = _cam_centroid[1];
            cloud_filter.cam_centroid_z = _cam_centroid[2];
            cloud_filter.orbit_radius = _orbit_radius;
        }
        mrnf_strategy::launch_mrnf_decay(
            _splat_data->opacity_raw().ptr<float>(),
            _splat_data->scaling_raw().ptr<float>(),
            frozen_mask.is_valid() ? frozen_mask.ptr<bool>() : nullptr,
            frozen_mask.is_valid() ? frozen_mask.numel() : 0,
            _params->opacity_decay * opacity_scales.haze,
            _params->scale_decay * rate_scale,
            train_t,
            n, nullptr,
            _params->opacity_decay_rendered_only && !_params->gut ? _rendered_count.ptr<float>() : nullptr,
            reach.is_valid() ? reach.ptr<float>() : nullptr,
            opaque_preserving_decay,
            scale_decay_rendered_only,
            _params->max_elongation_ratio,
            use_planar_decay_mask ? _planar_surfel_mask.ptr<bool>() : nullptr,
            use_planar_decay_mask ? _planar_surfel_mask.numel() : 0,
            _params->opacity_decay * opacity_scales.solid,
            have_gpu_means ? _splat_data->means().ptr<float>() : nullptr,
            use_clearance ? &clearance_params : nullptr,
            se_ptr, (_schedule.paced_growth || use_envelope) ? _splat_data->rotation_raw().ptr<float>() : nullptr,
            use_envelope ? &envelope_params : nullptr,
            !surfel_mode() ? _covered_log_size_floor : std::numeric_limits<float>::infinity(),
            (have_cloud_filter || exterior_ewa_limit > 0.0f) ? &cloud_filter : nullptr,
            /*extent_clearance=*/_schedule.paced_growth,
            pss_ptr,
            exterior_ewa_limit);
    }

    void MRNF::enforce_max_cap() {
        if (_params->max_cap <= 0)
            return;

        using namespace lfs::core;

        const size_t n = _splat_data->size();
        const size_t cap = static_cast<size_t>(_params->max_cap);
        if (n <= cap)
            return;

        LOG_INFO("MRNF: count {} exceeds max_cap {}, pruning excess", n, cap);

        auto opacities = _splat_data->get_opacity();
        if (opacities.ndim() == 2 && opacities.shape()[1] == 1)
            opacities = opacities.squeeze(-1);
        opacities = apply_crop_damping_to_scores(*_optimizer, opacities);

        const auto seed = (uint64_t{2} << 32) + n;

        auto keep_mask = Tensor::zeros_bool({n}, opacities.device());
        const auto frozen_mask = make_frozen_mask(*_splat_data, n, opacities.device());
        size_t keep_budget = cap;
        if (frozen_mask.is_valid()) {
            const size_t frozen_count = frozen_row_count(*_splat_data, n);
            if (frozen_count > cap) {
                LOG_WARN("MRNF: {} frozen splats exceed max_cap {}; preserving frozen rows", frozen_count, cap);
                return;
            }
            keep_mask = frozen_mask.clone();
            keep_budget = cap - frozen_count;
            opacities = opacities.masked_fill(frozen_mask, 0.0f);
        }

        if (keep_budget > 0) {
            auto keep_indices = Tensor::empty({keep_budget}, Device::CUDA, DataType::Int64);
            mrnf_strategy::launch_gumbel_topk(
                opacities.ptr<float>(), n, keep_budget, seed, keep_indices.ptr<int64_t>());

            auto true_vals = Tensor::ones_bool({keep_budget}, opacities.device());
            keep_mask.index_put_(keep_indices, true_vals);
        }
        compact_splats(keep_mask);

        assert(_splat_data->size() <= cap);
    }

    size_t MRNF::active_count() const {
        if (!_free_mask.is_valid()) {
            return static_cast<size_t>(_splat_data->size());
        }

        const size_t current_size = static_cast<size_t>(_splat_data->size());
        if (current_size == 0)
            return 0;

        const auto active_region = _free_mask.slice(0, 0, current_size);
        return current_size - active_region.count_nonzero();
    }

    size_t MRNF::free_count() const {
        if (!_free_mask.is_valid()) {
            return 0;
        }

        const size_t current_size = static_cast<size_t>(_splat_data->size());
        if (current_size == 0)
            return 0;

        const auto active_region = _free_mask.slice(0, 0, current_size);
        return active_region.count_nonzero();
    }

    size_t MRNF::trainable_free_count() const {
        if (!_free_mask.is_valid()) {
            return 0;
        }

        const size_t current_size = static_cast<size_t>(_splat_data->size());
        if (current_size == 0)
            return 0;

        auto free_region = _free_mask.slice(0, 0, current_size);
        if (auto frozen_mask = make_frozen_mask(*_splat_data, current_size, free_region.device());
            frozen_mask.is_valid()) {
            return free_region.logical_and(frozen_mask.logical_not()).count_nonzero();
        }
        return free_region.count_nonzero();
    }

    void MRNF::mark_as_free(const lfs::core::Tensor& indices) {
        if (!_free_mask.is_valid() || indices.numel() == 0) {
            return;
        }

        auto target_indices = indices;
        if (auto frozen_mask = make_frozen_mask(*_splat_data, _splat_data->size(), indices.device());
            frozen_mask.is_valid()) {
            auto trainable = frozen_mask.index_select(0, indices).logical_not();
            target_indices = lfs::core::compact_rows_by_mask(indices, trainable);
            if (target_indices.numel() == 0) {
                return;
            }
        }

        auto true_vals = lfs::core::Tensor::ones_bool({static_cast<size_t>(target_indices.numel())}, target_indices.device());
        _free_mask.index_put_(target_indices, true_vals);
    }

    std::pair<lfs::core::Tensor, int64_t> MRNF::fill_free_slots_with_data(
        const lfs::core::Tensor& positions,
        const lfs::core::Tensor& rotations,
        const lfs::core::Tensor& scales,
        const lfs::core::Tensor& sh0,
        const lfs::core::Tensor& shN,
        const lfs::core::Tensor& opacities,
        int64_t count,
        lfs::training::sh_value::ShNMutationBatch* shn_batch,
        const lfs::core::Tensor* precomputed_free_indices,
        size_t* precomputed_free_offset) {

        using namespace lfs::core;

        if (!_free_mask.is_valid() || count == 0) {
            return {Tensor(), count};
        }

        const size_t current_size = static_cast<size_t>(_splat_data->size());
        Tensor target_indices;
        int64_t slots_to_fill = 0;
        if (precomputed_free_indices != nullptr && precomputed_free_offset != nullptr) {
            const size_t total_free = precomputed_free_indices->is_valid()
                                          ? static_cast<size_t>(precomputed_free_indices->numel())
                                          : 0;
            const size_t avail = total_free > *precomputed_free_offset
                                     ? (total_free - *precomputed_free_offset)
                                     : 0;
            if (avail == 0) {
                return {Tensor(), count};
            }
            slots_to_fill = std::min(count, static_cast<int64_t>(avail));
            target_indices = precomputed_free_indices->slice(
                0, *precomputed_free_offset, *precomputed_free_offset + static_cast<size_t>(slots_to_fill));
            *precomputed_free_offset += static_cast<size_t>(slots_to_fill);
        } else {
            auto active_region = _free_mask.slice(0, 0, current_size);
            auto free_indices = compact_bool_indices(active_region,
                                                     active_region.count_nonzero());
            if (auto frozen_mask = make_frozen_mask(*_splat_data, current_size, free_indices.device());
                frozen_mask.is_valid() && free_indices.numel() > 0) {
                auto trainable = frozen_mask.index_select(0, free_indices).logical_not();
                free_indices = compact_rows_by_mask(free_indices, trainable);
            }
            const int64_t num_free = free_indices.numel();
            if (num_free == 0) {
                return {Tensor(), count};
            }
            slots_to_fill = std::min(count, num_free);
            target_indices = free_indices.slice(0, 0, slots_to_fill);
        }

        // one fused kernel writes all attrs + zeros Adam scales + clears free mask.
        float* adam_ptrs[12] = {};
        const int n_adam = collect_adam_scale_ptrs(*_optimizer, adam_ptrs);
        const int opacity_dim = (_splat_data->opacity_raw().ndim() == 2) ? 1 : 0;
        auto pos_slice = positions.slice(0, 0, slots_to_fill);
        auto rot_slice = rotations.slice(0, 0, slots_to_fill);
        auto scale_slice = scales.slice(0, 0, slots_to_fill);
        auto sh0_slice = sh0.slice(0, 0, slots_to_fill);
        auto opac_slice = opacities.slice(0, 0, slots_to_fill);

        kernels::launch_fill_free_slots_fused(
            target_indices.ptr<int64_t>(),
            static_cast<size_t>(slots_to_fill),
            pos_slice.ptr<float>(),
            rot_slice.ptr<float>(),
            scale_slice.ptr<float>(),
            sh0_slice.ptr<float>(),
            opac_slice.ptr<float>(),
            _splat_data->means().ptr<float>(),
            _splat_data->rotation_raw().ptr<float>(),
            _splat_data->scaling_raw().ptr<float>(),
            _splat_data->sh0().ptr<float>(),
            _splat_data->opacity_raw().ptr<float>(),
            opacity_dim,
            adam_ptrs,
            n_adam,
            _free_mask.ptr<bool>(),
            current_size);

        const auto layout_rest = static_cast<uint32_t>(_splat_data->max_sh_coeffs_rest());
        if (layout_rest > 0 && shN.is_valid() && shN.numel() > 0 &&
            _splat_data->shN().is_valid() && _splat_data->shN().numel() > 0) {
            auto shN_slice = shN.slice(0, 0, slots_to_fill);
            if (shn_batch) {
                shn_batch->scatter(target_indices, shN_slice);
            } else {
                lfs::training::sh_value::scatter_canonical_into_shN(
                    *_splat_data, target_indices, shN_slice);
            }
        }

        // Reset all six packed joint Adam groups in one batched pass and zero residual grads
        // so reused slots never inherit stale moments or pre-split gradients.
        _optimizer->reset_rows_all_groups(target_indices);
        zero_adam_grads_at_indices(*_optimizer, target_indices, layout_rest);
        for (auto* rows : {&_blend_peak, &_step_blend_peak, &_renders, &_persistent_screen_share}) {
            if (rows->is_valid() && rows->numel() == current_size) {
                rows->index_put_(
                    target_indices,
                    Tensor::zeros({static_cast<size_t>(slots_to_fill)}, rows->device()));
            }
        }
        if (_ray_depth_state.is_valid())
            _ray_depth_state.index_put_(
                target_indices,
                Tensor::full({static_cast<size_t>(slots_to_fill), static_cast<size_t>(ray_depth::kStateStride)},
                             ray_depth::kUnobserved, Device::CUDA));
        reset_signed_evidence_rows(target_indices);

        clear_rendered_support(target_indices);
        clear_planar_surfel_mask(target_indices);
        set_deleted_mask_rows(*_splat_data, _free_mask, target_indices, false);

        return {target_indices, count - slots_to_fill};
    }

    size_t MRNF::append_child_rows(
        const lfs::core::Tensor& child_means,
        const lfs::core::Tensor& child_rotations,
        const lfs::core::Tensor& child_log_scales,
        const lfs::core::Tensor& child_sh0,
        const lfs::core::Tensor& child_shN,
        const lfs::core::Tensor& child_raw_opacities,
        const size_t append_start,
        const size_t K,
        lfs::training::sh_value::ShNMutationBatch* shn_batch) {
        using namespace lfs::core;
        if (K <= append_start) {
            return 0;
        }

        const size_t n_append = K - append_start;
        const size_t old_size = static_cast<size_t>(_splat_data->size());
        const auto layout_rest = static_cast<uint32_t>(_splat_data->max_sh_coeffs_rest());
        const bool use_shN = layout_rest > 0 &&
                             _splat_data->shN().is_valid() &&
                             _splat_data->shN().numel() > 0 &&
                             child_shN.is_valid() &&
                             child_shN.numel() > 0;

        // capacity-ensure MUST succeed before free_mask or
        // any param mutates. A mid-commit throw left torn Means/Sh0 vs Scaling
        // and free_mask past size() → loss spikes then abort.
        if (!_optimizer->preflight_grow_capacity(n_append)) {
            LOG_ERROR(
                "MRNF densify aborted: capacity-ensure failed for {} -> {} rows "
                "(no params mutated)",
                old_size, old_size + n_append);
            return 0;
        }

        // Grow bookkeeping first, then params (size()), then the deleted mask
        // — never leave deleted.numel() != size() mid-grow (the viewer packer
        // rejects stale masks and freezes the viewport).
        if (_temporal_motion)
            _temporal_motion->reserve_for_append(n_append);
        ensure_auxiliary_capacity_for_growth(old_size + n_append);

        auto append_means = child_means.slice(0, append_start, K);
        auto append_sh0 = child_sh0.slice(0, append_start, K);
        Tensor append_shN;
        if (use_shN) {
            append_shN = child_shN.slice(0, append_start, K);
        }
        auto append_scaling = child_log_scales.slice(0, append_start, K);
        auto append_rotation = child_rotations.slice(0, append_start, K);
        auto append_opacity = child_raw_opacities.slice(0, append_start, K);
        if (_splat_data->opacity_raw().ndim() == 2) {
            append_opacity = append_opacity.unsqueeze(-1);
        }

        _optimizer->add_new_params(ParamType::Means, append_means, true);
        _optimizer->add_new_params(ParamType::Sh0, append_sh0, true);

        if (use_shN && append_shN.is_valid() && append_shN.numel() > 0) {
            if (shn_batch) {
                shn_batch->append(append_shN, old_size);
            } else {
                lfs::training::sh_value::append_canonical_to_shN(
                    *_splat_data, append_shN, old_size);
            }
            _optimizer->extend_state_for_new_params(ParamType::ShN, n_append);
        } else {
            _optimizer->extend_state_for_new_params(ParamType::ShN, n_append);
        }
        _optimizer->add_new_params(ParamType::Scaling, append_scaling, true);
        _optimizer->add_new_params(ParamType::Rotation, append_rotation, true);
        _optimizer->add_new_params(ParamType::Opacity, append_opacity, true);
        // Append live (false) deleted rows now that size() has advanced.
        append_live_deleted_rows(*_splat_data, _free_mask, n_append);
        if (_splat_data->has_deleted_mask() &&
            !_splat_data->deleted_mask_matches_size()) {
            _splat_data->reconcile_deleted_mask();
        }
        if (_splat_data->has_frozen_ranges()) {
            apply_frozen_ranges_to_optimizer(*_splat_data, *_optimizer);
        }

        return n_append;
    }

    void MRNF::ensure_auxiliary_capacity_for_growth(const size_t target_size) {
        using namespace lfs::core;
        if (target_size == 0) {
            return;
        }

        const auto device = _splat_data->means().device();
        const size_t reserved = std::max(target_size, splat_reserved_capacity(*_splat_data));
        const auto ensure = [&](Tensor& tensor, const DataType dtype) {
            if (!tensor.is_valid() || tensor.ndim() != 1 || tensor.device() != device ||
                tensor.dtype() != dtype) {
                tensor = Tensor::zeros_direct(TensorShape({target_size}), reserved, device, dtype);
                return;
            }
            if (tensor.capacity() < reserved) {
                grow_tensor_preserving_prefix(tensor, reserved);
            }
            if (tensor.numel() < target_size) {
                tensor.append_zeros(target_size - tensor.numel());
            }
        };

        if (_params->opacity_decay_rendered_only && !_params->gut)
            ensure(_rendered_count, DataType::Float32);
        if (!surfel_mode() && !_params->gut) {
            ensure(_window_contrib_views, DataType::Float32);
            ensure(_window_expected_alpha, DataType::Float32);
        }
        ensure(_free_mask, DataType::Bool);
        ensure(_refine_weight_max, DataType::Float32);
        if (_planar_surfel_mask.is_valid())
            ensure(_planar_surfel_mask, DataType::Bool);
        if (_persistent_screen_share.is_valid())
            ensure(_persistent_screen_share, DataType::Float32);
        if (_ray_depth_state.is_valid())
            ensure_ray_depth_rows(target_size);
        if (_signed_evidence.is_valid())
            ensure_signed_evidence_rows(target_size);
    }

    void MRNF::start_blob_seeding() {
        std::promise<BlobSeeds> promise;
        _blob_seeds = promise.get_future();
        _blob_seed_worker = std::jthread(
            [seeder = std::move(_blob_seeder), promise = std::move(promise)](const std::stop_token stop) mutable {
                BlobSeeds seeds;
                cudaStream_t stream = nullptr;
                try {
                    LFS_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                    const lfs::core::CUDAStreamGuard guard(stream);
                    seeds = seeder->triangulate(stop);
                    seeder.reset();
                } catch (const std::exception& e) {
                    LOG_ERROR("Blob seeding failed: {}", e.what());
                    seeds = {};
                }
                if (stream) {
                    LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(stream), stream, "blob seeding: synchronize worker stream");
                    lfs::core::CudaMemoryPool::instance().release_stream(stream);
                    LFS_CUDA_LOG_STREAM_DESTROY(stream, "blob seeding: destroy worker stream");
                }
                promise.set_value(std::move(seeds));
            });
    }

    void MRNF::cancel_blob_seeding() {
        _blob_seeder.reset();
        _blob_seed_worker = {};
        _blob_seeds = {};
        _full_res_blob_views_seen = 0;
        _full_res_blob_view_uids.clear();
    }

    bool MRNF::blob_views_complete() const noexcept {
        const size_t views = _views ? _views->size() : 0;
        const size_t draws = static_cast<size_t>(_full_res_blob_views_seen);
        if (draws <= views)
            return false;
        // Capture from the first step on: the first epoch showed every view. After a coarse stage it starts inside an
        // epoch, so wait for the missing views. Two epochs of draws hold a complete epoch; a view still missing then is
        // one the sampler leaves out, and waiting longer would drop all seeds.
        return !_schedule.fast || _full_res_blob_view_uids.size() >= views || draws >= 2 * views;
    }

    size_t MRNF::append_external_zone_b_seeds(const std::vector<float>& means,
                                              const std::vector<float>& colors,
                                              const std::vector<float>& log_scales) {
        BlobSeeds seeds;
        seeds.means = means;
        seeds.colors = colors;
        seeds.log_scales = log_scales;
        const size_t added = append_blob_seeds(std::move(seeds));
        if (added > 0)
            ensure_mean_step_far_mask();
        return added;
    }

    size_t MRNF::replace_lowest_opacity_with_seeds(const std::vector<float>& means,
                                                   const std::vector<float>& colors,
                                                   const std::vector<float>& log_scales,
                                                   const float opacity) {
        using namespace lfs::core;
        const size_t raw_req = log_scales.size();
        if (raw_req == 0 || means.size() < raw_req * 3 || colors.size() < raw_req * 3 || !_splat_data || !_optimizer)
            return 0;
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0)
            return 0;
        _optimizer->flush_lazy_adam(getCurrentCUDAStream());

        std::vector<float> pos_v;
        std::vector<float> sh0_v;
        std::vector<float> scl_v;
        std::vector<float> rot_v;
        pos_v.reserve(raw_req * 3);
        sh0_v.reserve(raw_req * 3);
        scl_v.reserve(raw_req * 3);
        rot_v.reserve(raw_req * 4);
        const bool filter_clearance = camera_clearance_guard_active();
        const auto host_clearance =
            filter_clearance ? _camera_clearance.host_params() : mrnf_strategy::CameraClearanceParams{};
        const bool filter_envelope = _support_envelope.valid();
        const auto host_envelope =
            filter_envelope ? _support_envelope.host_params() : mrnf_strategy::SupportEnvelopeParams{};
        size_t clearance_rejected = 0;
        size_t envelope_rejected = 0;
        for (size_t i = 0; i < raw_req; ++i) {
            const float px = means[i * 3 + 0];
            const float py = means[i * 3 + 1];
            const float pz = means[i * 3 + 2];
            if (filter_clearance &&
                mrnf_strategy::is_inside_camera_clearance(host_clearance, px, py, pz)) {
                ++clearance_rejected;
                continue;
            }
            if (filter_envelope &&
                mrnf_strategy::is_buried_below_support_envelope(host_envelope, px, py, pz)) {
                ++envelope_rejected;
                continue;
            }
            pos_v.push_back(px);
            pos_v.push_back(py);
            pos_v.push_back(pz);
            for (int c = 0; c < 3; ++c) {
                sh0_v.push_back((colors[i * 3 + c] - 0.5f) / MRNF_SH_C0);
                scl_v.push_back(log_scales[i]);
            }
            rot_v.push_back(1.0f);
            rot_v.push_back(0.0f);
            rot_v.push_back(0.0f);
            rot_v.push_back(0.0f);
        }
        const size_t req = pos_v.size() / 3;
        if (clearance_rejected > 0 || envelope_rejected > 0) {
            LOG_INFO("MRNF: filtered {} clearance + {} underground void seeds out of {} before injection",
                     clearance_rejected, envelope_rejected, raw_req);
        }
        if (req == 0)
            return 0;
        const float op_logit = logit_clamped(std::clamp(opacity, 0.05f, 0.90f));
        const auto dev = _splat_data->means().device();
        auto pos_all = Tensor::from_vector(pos_v, TensorShape({req, 3}), dev);
        auto rot_all = Tensor::from_vector(rot_v, TensorShape({req, 4}), dev);
        auto scl_all = Tensor::from_vector(scl_v, TensorShape({req, 3}), dev);
        auto sh0_all = Tensor::from_vector(sh0_v, TensorShape({req, 1, 3}), dev);
        auto opa_flat_all = Tensor::full({req}, op_logit, dev);
        const size_t sh_rest = _splat_data->max_sh_coeffs_rest();
        const bool has_shn = sh_rest > 0 && _splat_data->shN().is_valid() && _splat_data->shN().numel() > 0;
        Tensor shN_all;
        if (has_shn) {
            shN_all = Tensor::zeros({req, sh_rest, 3}, dev);
        }

        auto reset_seed_row_state = [&](const Tensor& idx) {
            if (!idx.is_valid() || idx.numel() == 0)
                return;
            const size_t cnt = static_cast<size_t>(idx.numel());
            if (_schedule.paced_growth) {
                const auto zeros = Tensor::zeros({cnt}, dev);
                for (auto* rows : {&_exchange_window_views, &_window_contrib_views, &_window_expected_alpha,
                                   &_step_blend_peak, &_edge_score_sum,
                                   &_edge_view_scores, &_precomputed_edge_scores, &_splat_data->_max_screen_share,
                                   &_persistent_screen_share})
                    if (rows->is_valid() && rows->numel() == n)
                        rows->index_put_(idx, zeros);
                auto& info = _splat_data->_densification_info;
                if (info.is_valid() && info.ndim() == 2 && info.shape()[1] == n) {
                    for (size_t row = 0; row < info.shape()[0]; ++row)
                        info.slice(0, row, row + 1).squeeze(0).index_put_(idx, zeros);
                }
            }
            if (_refine_weight_max.is_valid() && static_cast<size_t>(_refine_weight_max.numel()) == n) {
                _refine_weight_max.index_put_(idx, Tensor::zeros({cnt}, dev));
            }
            if (_blend_peak.is_valid() && static_cast<size_t>(_blend_peak.numel()) == n) {
                flush_blend_peak_scale();
                _blend_peak.index_put_(idx, Tensor::ones({cnt}, dev));
            }
            if (_renders.is_valid() && static_cast<size_t>(_renders.numel()) == n) {
                _renders.index_put_(idx, Tensor::zeros({cnt}, dev));
            }
            if (_raw_support_mask.is_valid() && static_cast<size_t>(_raw_support_mask.numel()) == n &&
                _raw_support_mask.dtype() == DataType::Bool) {
                _raw_support_mask.index_put_(idx, Tensor::zeros_bool({cnt}, dev));
            }
            if (_flat_class_mask.is_valid() && static_cast<size_t>(_flat_class_mask.numel()) == n &&
                _flat_class_mask.dtype() == DataType::Bool) {
                _flat_class_mask.index_put_(idx, Tensor::zeros_bool({cnt}, dev));
            }
            if (_planar_surfel_mask.is_valid() && static_cast<size_t>(_planar_surfel_mask.numel()) == n &&
                _planar_surfel_mask.dtype() == DataType::Bool) {
                _planar_surfel_mask.index_put_(idx, Tensor::zeros_bool({cnt}, dev));
            }
            if (_opportunity_error.is_valid() && _opportunity_error.numel() == n)
                _opportunity_error.index_put_(idx, Tensor::zeros({cnt}, dev));
            if (_exchange_birth.is_valid() && static_cast<size_t>(_exchange_birth.numel()) == n) {
                _exchange_birth.index_put_(
                    idx, Tensor::full({cnt}, static_cast<float>(_exchange_windows), dev));
            }
            if (_exchange_importance_sum.is_valid() && static_cast<size_t>(_exchange_importance_sum.numel()) == n) {
                _exchange_importance_sum.index_put_(idx, Tensor::zeros({cnt}, dev));
            }
            if (_exchange_view_count.is_valid() && static_cast<size_t>(_exchange_view_count.numel()) == n) {
                _exchange_view_count.index_put_(idx, Tensor::zeros({cnt}, dev));
            }
        };

        // First reuse any already-free slots in _free_mask so we avoid overwriting live splats when possible.
        size_t total_inserted = 0;
        if (_free_mask.is_valid() && free_count() > 0) {
            lfs::training::sh_value::ShNMutationBatch shn_batch(*_splat_data);
            auto [filled_idx, rem] = fill_free_slots_with_data(
                pos_all, rot_all, scl_all, sh0_all, shN_all, opa_flat_all, static_cast<int64_t>(req), &shn_batch);
            shn_batch.flush();
            total_inserted = req - static_cast<size_t>(rem);
            reset_seed_row_state(filled_idx);
        }

        const size_t remaining = req - total_inserted;
        if (remaining > 0) {
            auto op_flat = _splat_data->opacity_raw();
            if (op_flat.ndim() == 2 && op_flat.shape()[1] == 1)
                op_flat = op_flat.squeeze(-1);
            auto cand_mask = op_flat < -2.9444f; // opacity < 0.05
            if (_free_mask.is_valid() && static_cast<size_t>(_free_mask.numel()) == n) {
                cand_mask = cand_mask.logical_and(_free_mask.logical_not());
            }
            if (const auto frozen_mask = make_frozen_mask(*_splat_data, n, op_flat.device()); frozen_mask.is_valid()) {
                cand_mask = cand_mask.logical_and(frozen_mask.logical_not());
            }
            size_t eligible = cand_mask.count_nonzero();
            if (eligible == 0) {
                // Fall back to the next opacity band only if the weaker band is empty.
                cand_mask = op_flat < -1.7346f; // opacity < 0.15
                if (_free_mask.is_valid() && static_cast<size_t>(_free_mask.numel()) == n)
                    cand_mask = cand_mask.logical_and(_free_mask.logical_not());
                if (const auto frozen_mask = make_frozen_mask(*_splat_data, n, op_flat.device()); frozen_mask.is_valid())
                    cand_mask = cand_mask.logical_and(frozen_mask.logical_not());
                eligible = cand_mask.count_nonzero();
            }
            if (eligible > 0) {
                const size_t count = std::min(remaining, eligible);
                Tensor target_idx;
                if (_schedule.paced_growth) {
                    // Logits are monotone in opacity. Rank all eligible donors independently of Morton order.
                    target_idx = Tensor::empty({count}, dev, DataType::Int64);
                    mrnf_strategy::launch_lowest_eligible_rows(
                        op_flat.ptr<float>(), cand_mask.ptr<bool>(), n, count, target_idx.ptr<int64_t>());
                } else {
                    target_idx = cand_mask.nonzero().squeeze(-1).slice(0, 0, count).contiguous();
                }
                const int64_t s0 = static_cast<int64_t>(total_inserted);
                const int64_t s1 = static_cast<int64_t>(total_inserted + count);
                auto pos = pos_all.slice(0, s0, s1).contiguous();
                auto rot = rot_all.slice(0, s0, s1).contiguous();
                auto scl = scl_all.slice(0, s0, s1).contiguous();
                auto sh0_t = sh0_all.slice(0, s0, s1).contiguous();
                auto opa_t = _splat_data->opacity_raw().ndim() == 2
                                 ? Tensor::full({count, 1}, op_logit, dev)
                                 : Tensor::full({count}, op_logit, dev);

                _splat_data->means().index_put_(target_idx, pos);
                _splat_data->rotation_raw().index_put_(target_idx, rot);
                _splat_data->scaling_raw().index_put_(target_idx, scl);
                _splat_data->sh0().index_put_(target_idx, sh0_t);
                _splat_data->opacity_raw().index_put_(target_idx, opa_t);

                if (shN_all.is_valid() && shN_all.numel() > 0) {
                    lfs::training::sh_value::ShNMutationBatch shn_batch(*_splat_data);
                    auto shN_zero = shN_all.slice(0, s0, s1).contiguous();
                    shn_batch.scatter(target_idx, shN_zero);
                    shn_batch.flush();
                }
                if (_splat_data->has_deleted_mask() && static_cast<size_t>(_splat_data->deleted().numel()) == n) {
                    set_deleted_mask_rows(*_splat_data, _free_mask, target_idx, false);
                }

                _optimizer->reset_rows_all_groups(target_idx);
                zero_adam_grads_at_indices(*_optimizer, target_idx, has_shn ? static_cast<uint32_t>(sh_rest) : 0u);
                if (_ray_depth_state.is_valid() && static_cast<size_t>(_ray_depth_state.shape()[0]) >= n) {
                    _ray_depth_state.index_put_(
                        target_idx,
                        Tensor::full({count, static_cast<size_t>(ray_depth::kStateStride)},
                                     ray_depth::kUnobserved, dev));
                }
                reset_signed_evidence_rows(target_idx);
                clear_rendered_support(target_idx);
                clear_planar_surfel_mask(target_idx);
                reset_seed_row_state(target_idx);
                total_inserted += count;
            }
        }
        if (total_inserted > 0) {
            ensure_mean_step_far_mask();
            LOG_DEBUG("MRNF: injected {} sealed-foreground void seeds", total_inserted);
        }
        return total_inserted;
    }

    size_t MRNF::append_blob_seeds(BlobSeeds seeds, const int iter) {
        using namespace lfs::core;
        LOG_TIMER("MRNF::append_blob_seeds");
        const bool filter_clearance = camera_clearance_guard_active();
        if ((_blob_seed_reject_fn || filter_clearance) && !seeds.log_scales.empty()) {
            const size_t total_in = seeds.size();
            if (seeds.means.size() < total_in * 3 || seeds.colors.size() < total_in * 3) {
                return 0;
            }
            const auto host_clearance =
                filter_clearance ? _camera_clearance.host_params() : mrnf_strategy::CameraClearanceParams{};
            BlobSeeds kept;
            kept.means.reserve(seeds.means.size());
            kept.colors.reserve(seeds.colors.size());
            kept.log_scales.reserve(seeds.log_scales.size());
            size_t rejected_sky = 0;
            size_t rejected_clearance = 0;
            for (size_t i = 0; i < total_in; ++i) {
                if (_blob_seed_reject_fn && _blob_seed_reject_fn(&seeds.means[i * 3], &seeds.colors[i * 3])) {
                    ++rejected_sky;
                    continue;
                }
                if (filter_clearance &&
                    mrnf_strategy::is_inside_camera_clearance(
                        host_clearance, seeds.means[i * 3], seeds.means[i * 3 + 1], seeds.means[i * 3 + 2])) {
                    ++rejected_clearance;
                    continue;
                }
                kept.means.insert(kept.means.end(), &seeds.means[i * 3], &seeds.means[i * 3 + 3]);
                kept.colors.insert(kept.colors.end(), &seeds.colors[i * 3], &seeds.colors[i * 3 + 3]);
                kept.log_scales.push_back(seeds.log_scales[i]);
            }
            if (rejected_sky > 0 || rejected_clearance > 0) {
                LOG_INFO("MRNF: filtered {} sky + {} camera-clearance / {} blob seeds before injection",
                         rejected_sky, rejected_clearance, total_in);
            }
            seeds = std::move(kept);
        }
        size_t budget = _params->max_cap > 0
                            ? std::min(static_cast<size_t>(std::max<int64_t>(0, int64_t{_params->max_cap} - static_cast<int64_t>(active_count()))),
                                       static_cast<size_t>(kBlobSeedCapacityFraction * _params->max_cap))
                            : seeds.size();
        if (iter >= 0 && detail_growth_active() && _params->max_cap > 0) {
            const int64_t scheduled_room =
                std::max<int64_t>(0, int64_t{growth_capacity(iter)} - static_cast<int64_t>(active_count()));
            budget = std::min(budget, static_cast<size_t>(scheduled_room));
        }
        const size_t count = clamp_growth_to_vram(std::min(seeds.size(), budget), *_splat_data, _optimizer.get(), _temporal_motion ? sizeof(TemporalMotion) : 0,
                                                  _temporal_motion ? TemporalMotionState::bytes_per_gaussian : 0);
        if (count == 0) {
            return 0;
        }

        std::vector<float> means(seeds.means.begin(), seeds.means.begin() + static_cast<std::ptrdiff_t>(count * 3));
        std::vector<float> sh0(count * 3);
        std::vector<float> scales(count * 3);
        std::vector<float> rotations(count * 4, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            for (int c = 0; c < 3; ++c) {
                sh0[i * 3 + c] = (seeds.colors[i * 3 + c] - 0.5f) / MRNF_SH_C0;
                scales[i * 3 + c] = seeds.log_scales[i];
            }
            rotations[i * 4] = 1.0f;
        }
        auto pos = Tensor::from_vector(means, TensorShape({count, 3}), Device::CUDA);
        auto rot = Tensor::from_vector(rotations, TensorShape({count, 4}), Device::CUDA);
        auto scl = Tensor::from_vector(scales, TensorShape({count, 3}), Device::CUDA);
        auto sh0_t = Tensor::from_vector(sh0, TensorShape({count, 1, 3}), Device::CUDA);
        auto opa = Tensor::full({count}, logit_clamped(kBlobSeedOpacity), Device::CUDA);
        Tensor shN;
        if (const size_t sh_rest = _splat_data->max_sh_coeffs_rest(); sh_rest > 0) {
            shN = Tensor::zeros({count, sh_rest, 3}, Device::CUDA);
        }

        lfs::training::sh_value::ShNMutationBatch shn_batch(*_splat_data);
        auto [filled, remaining_after_fill] = fill_free_slots_with_data(
            pos, rot, scl, sh0_t, shN, opa, static_cast<int64_t>(count), &shn_batch);
        const size_t append_start = count - static_cast<size_t>(remaining_after_fill);
        append_child_rows(pos, rot, scl, sh0_t, shN, opa, append_start, count, &shn_batch);
        shn_batch.flush();
        LOG_INFO("MRNF: added {} blob seeds{}", count, surfel_mode() ? " (Zone-B visual)" : "");
        LFS_COUNTER_ADD("strategy.mrnf.blob_seed", count);
        return count;
    }

    void MRNF::compute_bounds() {
        const size_t current_size = static_cast<size_t>(_splat_data->size());
        lfs::core::Tensor include_mask;
        size_t n = current_size;

        const bool has_free = (_free_mask.is_valid() && current_size > 0 && free_count() > 0);
        auto frozen_mask = make_frozen_mask(*_splat_data, current_size, _splat_data->means().device());
        if (has_free && frozen_mask.is_valid()) {
            include_mask = _free_mask.slice(0, 0, current_size)
                               .logical_not()
                               .logical_and(frozen_mask.logical_not())
                               .contiguous();
            n = static_cast<size_t>(include_mask.count_nonzero());
        } else if (has_free) {
            include_mask = _free_mask.slice(0, 0, current_size).logical_not().contiguous();
            n = current_size - free_count();
        } else if (frozen_mask.is_valid()) {
            include_mask = frozen_mask.logical_not().contiguous();
            n = static_cast<size_t>(include_mask.count_nonzero());
        }

        if (n == 0) {
            _bounds_valid = false;
            _median_splat_extent = 0.0f;
            _median_splat_extent_valid = false;
            if (_optimizer) {
                _optimizer->set_per_splat_mean_step(false, 0.0f);
            }
            return;
        }

        const bool* include_ptr = include_mask.is_valid() ? include_mask.ptr<bool>() : nullptr;
        mrnf_strategy::MRNFBounds candidate{};
        mrnf_strategy::launch_percentile_bounds(
            _splat_data->means().ptr<float>(),
            current_size,
            _params->bounds_percentile,
            &candidate,
            nullptr,
            include_ptr,
            n);

        float coordinate_scale = 1.0f;
        bool finite_bounds = std::isfinite(candidate.max_extent) && candidate.max_extent >= 0.0f;
        for (int axis = 0; axis < 3; ++axis) {
            finite_bounds = finite_bounds &&
                            std::isfinite(candidate.center[axis]) &&
                            std::isfinite(candidate.extent[axis]) &&
                            candidate.extent[axis] >= 0.0f;
            coordinate_scale = std::max(coordinate_scale, std::abs(candidate.center[axis]));
        }
        const float extent_epsilon =
            32.0f * std::numeric_limits<float>::epsilon() * coordinate_scale;
        if (!finite_bounds || candidate.max_extent <= extent_epsilon) {
            if (!_bounds_valid) {
                LOG_WARN("MRNF: spatial bounds unavailable for a degenerate active model; "
                         "skipping bounds-dependent noise and pruning");
            }
            return;
        }

        if (!std::isfinite(candidate.median_size) || candidate.median_size <= extent_epsilon) {
            // A line-like model has a useful spatial extent but a zero median
            // axis. Use its full largest-axis extent to keep the mean LR finite.
            candidate.median_size =
                candidate.max_extent <= std::numeric_limits<float>::max() / 2.0f
                    ? candidate.max_extent * 2.0f
                    : candidate.max_extent;
        }

        _bounds = candidate;

        _bounds_valid = true;
        _refine_windows_since_bounds = 0;

        float median_extent = 0.0f;
        bool median_ok = false;
        const auto& scales = _splat_data->scaling_raw();
        if (scales.is_valid() && scales.numel() >= current_size * 3) {
            mrnf_strategy::launch_median_geomean_extent(
                scales.ptr<float>(),
                current_size,
                &median_extent,
                &median_ok,
                nullptr,
                include_ptr);
        }
        _median_splat_extent = median_extent;
        _median_splat_extent_valid =
            median_ok && std::isfinite(median_extent) && median_extent > 0.0f;

        sync_mean_learning_rate();
    }

    float MRNF::compute_ray_depth_scene_far_limit(
        const mrnf_strategy::SupportEnvelopeParams& ep) const noexcept {
        if (!_support_envelope.valid() && !_camera_hull_valid)
            return 0.0f;
        const float env_diag =
            (_support_envelope.valid() && ep.inv_cell > 0.0f)
                ? std::hypot(static_cast<float>(ep.nx) / ep.inv_cell,
                             static_cast<float>(ep.ny) / ep.inv_cell)
                : 0.0f;
        const float cam_span = _camera_hull_valid ? 2.0f * _orbit_radius : 0.0f;
        const float scale_ref = _splat_data ? 4.0f * std::max(0.0f, _splat_data->get_scene_scale()) : 0.0f;
        const float scene_ref = std::max({env_diag, cam_span, scale_ref});
        if (!std::isfinite(scene_ref) || !(scene_ref > 0.0f))
            return 0.0f;
        return 6.0f * scene_ref;
    }

    void MRNF::sync_ray_depth() {
        if (!_optimizer || !_splat_data)
            return;
        const bool stage1_enabled = serv_stage1_enabled();
        mrnf_strategy::SupportEnvelopeParams env_params{};
        lfs::core::Tensor env_grid;
        if (_support_envelope.valid()) {
            _support_envelope.grid().sync_to_stream(lfs::core::getCurrentCUDAStream());
            env_params = _support_envelope.kernel_params();
            env_grid = _support_envelope.grid();
        }
        const float scene_far_limit = compute_ray_depth_scene_far_limit(env_params);
        // Ray-depth moves canonical means along a single camera's ray, which is
        // ill-posed for synchronized multi-view temporal batches. During coarse blurred
        // stages, keep state allocated in observe-only mode (lr=0) so observer anchors stay live.
        const bool on = !_temporal_motion && _params &&
                        _params->ray_depth_lr > 0.0f && _params->means_lr > 0.0f;
        if (!on) {
            _ray_depth_state = lfs::core::Tensor();
            _optimizer->set_ray_depth({}, 0.0f);
            _optimizer->set_ray_depth_guard(false, {}, env_params, std::move(env_grid), scene_far_limit);
            sync_signed_evidence();
            return;
        }
        ensure_ray_depth_rows(static_cast<size_t>(_splat_data->size()));
        const auto clearance_params =
            camera_clearance_guard_active()
                ? _camera_clearance.kernel_params()
                : mrnf_strategy::CameraClearanceParams{};
        _optimizer->set_ray_depth_guard(stage1_enabled, clearance_params, env_params, std::move(env_grid),
                                        scene_far_limit);
        sync_signed_evidence();
    }

    void MRNF::sync_signed_evidence() {
        if (!_optimizer || !_splat_data)
            return;
        const bool on = serv_stage2_enabled() && !_temporal_motion && !_topology_frozen &&
                        _params && _params->stop_refine > 0 && !_params->gut &&
                        !_params->use_lidar_priors && !surfel_mode() &&
                        _splat_data->means().device() == lfs::core::Device::CUDA;
        if (!on) {
            // Preserve read-only _signed_evidence across post-freeze polish audits while keeping
            // the optimizer detached so polish steps do not mutate or pay overhead for it.
            const bool keep_for_polish_audit =
                _topology_frozen && _polish_blend_peak.is_valid() &&
                !surfel_mode() && _params && !_params->gut && !_params->use_lidar_priors;
            if (!keep_for_polish_audit) {
                _signed_evidence = lfs::core::Tensor();
            }
            _optimizer->set_signed_evidence({});
            return;
        }
        ensure_signed_evidence_rows(static_cast<size_t>(_splat_data->size()));
    }

    void MRNF::ensure_signed_evidence_rows(const size_t n) {
        using namespace lfs::core;
        constexpr size_t stride = static_cast<size_t>(signed_evidence::kStateStride);
        const size_t reserved = std::max(n, splat_reserved_capacity(*_splat_data));
        auto& state = _signed_evidence;
        if (!state.is_valid() || state.ndim() != 2 || state.shape()[1] != stride ||
            state.device() != Device::CUDA || state.shape()[0] > n) {
            state = Tensor::zeros_direct(TensorShape({n, stride}), reserved, Device::CUDA, DataType::Float32);
        } else if (const size_t rows = state.shape()[0]; rows < n) {
            if (state.capacity() < reserved)
                grow_tensor_preserving_prefix(state, reserved);
            state.append_zeros(n - rows);
        }
        if (_optimizer)
            _optimizer->set_signed_evidence(state);
    }

    void MRNF::reset_signed_evidence_rows(const lfs::core::Tensor& indices) {
        using namespace lfs::core;
        if (!_signed_evidence.is_valid() || !indices.is_valid() || indices.numel() == 0)
            return;
        const size_t count = static_cast<size_t>(indices.numel());
        constexpr size_t stride = static_cast<size_t>(signed_evidence::kStateStride);
        _signed_evidence.index_put_(
            indices,
            Tensor::zeros({count, stride}, _signed_evidence.device(), DataType::Float32));
    }

    const float* MRNF::signed_evidence_ptr(const size_t n) const noexcept {
        if (!_signed_evidence.is_valid() || _signed_evidence.ndim() != 2 ||
            _signed_evidence.device() != lfs::core::Device::CUDA ||
            _signed_evidence.shape()[0] != n ||
            _signed_evidence.shape()[1] != static_cast<size_t>(signed_evidence::kStateStride)) {
            return nullptr;
        }
        return _signed_evidence.ptr<float>();
    }

    // Sizes the rows to n (new rows unobserved) and hands them to the optimizer with the
    // current bound, which decays with the position learning rate.
    void MRNF::ensure_ray_depth_rows(const size_t n) {
        using namespace lfs::core;
        constexpr size_t stride = static_cast<size_t>(ray_depth::kStateStride);
        const size_t reserved = std::max(n, splat_reserved_capacity(*_splat_data));
        auto& state = _ray_depth_state;
        if (!state.is_valid() || state.ndim() != 2 || state.shape()[1] != stride ||
            state.device() != Device::CUDA || state.shape()[0] > n) {
            state = Tensor::zeros_direct(TensorShape({n, stride}), reserved, Device::CUDA, DataType::Float32);
            state.fill_(ray_depth::kUnobserved);
        } else if (const size_t rows = state.shape()[0]; rows < n) {
            if (state.capacity() < reserved)
                grow_tensor_preserving_prefix(state, reserved);
            state.append_zeros(n - rows);
            state.slice(0, rows, n).fill_(ray_depth::kUnobserved);
        }
        const bool coarse_blocked = _coarse_resolution_cap < 1.0f;
        const double decay = _mean_lr_unscaled / static_cast<double>(_params->means_lr);
        _optimizer->set_ray_depth(
            state, coarse_blocked ? 0.0f : static_cast<float>(_params->ray_depth_lr * decay));
    }

    void MRNF::sync_mean_learning_rate() {
        sync_ray_depth();
        if (!_optimizer || !_bounds_valid)
            return;
        _optimizer->set_param_lr(ParamType::Means, _mean_lr_unscaled * _bounds.median_size);
        if (_median_splat_extent_valid) {
            _optimizer->set_per_splat_mean_step(true, _median_splat_extent);
            const size_t n = static_cast<size_t>(_splat_data->size());
            if (_camera_hull_valid && n > 0 && (!_far_field_mask.is_valid() || _far_field_mask.numel() != n)) {
                refresh_far_field_mask(n);
            } else {
                publish_mean_step_far_mask();
            }
        } else {
            _optimizer->set_per_splat_mean_step(false, 0.0f);
        }
    }

    bool MRNF::screen_share_shrink_active(const int iter) const {
        // Shrink only once growth has ended and refinement has begun. Compare
        // cadence buckets rather than multiplying a potentially large step.
        return iter > 0 && _params->refine_every > 0 &&
               static_cast<size_t>(iter) / _params->refine_every >
                   _params->start_refine / _params->refine_every &&
               iter >= static_cast<int>(_params->grow_until_iter);
    }

    double MRNF::next_mean_lr(const int iter) const {
        const double end = _params->means_lr_end;
        if (!_schedule.paced_growth || !(_mean_lr_unscaled > 0 && end > 0) || iter <= 0)
            return _mean_lr_unscaled * _mean_lr_gamma;
        // Exponential decay on F(t) = (t + t^2)/2. Take the fraction of the remaining
        // log distance, so resuming or restarting means decay preserves the endpoint.
        const double total = std::max(1.0, static_cast<double>(_params->iterations) - 1);
        if (iter >= total)
            return end;
        const double prev = iter - 1;
        const double fraction = (total + 2 * prev + 1) / ((total - prev) * (2 * total + prev));
        return _mean_lr_unscaled * std::pow(end / _mean_lr_unscaled, fraction);
    }

    void MRNF::step(int iter) {
        LOG_TIMER("MRNF::step");
        if (iter < _params->iterations || (_temporal_motion && iter == _params->iterations)) {
            if (_params->gut) {
                publish_screen_share_cap(_optimizer.get(), *_splat_data, *_params,
                                         screen_share_shrink_active(iter) ? 1.f : 0.f);
            }
            _optimizer->step(iter);
            if (_temporal_motion) {
                _temporal_motion->step(
                    {.step = static_cast<std::uint64_t>(iter),
                     .scene_extent = _splat_data->get_scene_scale()},
                    lfs::core::getCurrentCUDAStream());
            }
            _optimizer->zero_grad(iter);

            _mean_lr_unscaled = next_mean_lr(iter);
            _scale_lr_current *= _scale_lr_gamma;
            _optimizer->set_param_lr(ParamType::Scaling, _scale_lr_current);
            sync_mean_learning_rate();
            apply_late_lr_anneal(iter);
        }
    }

    // After growth ends, smoothly cosine-anneal scaling, rotation, opacity, and color
    // rates to late_lr_anneal so splats settle cleanly without per-view memorization.
    void MRNF::apply_late_lr_anneal(const int iter) {
        const int start = static_cast<int>(_params->grow_until_iter);
        const int end = static_cast<int>(_params->iterations);
        if (iter < start || end <= start)
            return;
        assert(_params->shs_lr > 0.0f && _params->late_lr_anneal > 0.0f && _params->late_lr_anneal <= 1.0f);
        const double progress = std::min(1.0, static_cast<double>(iter - start) / static_cast<double>(end - start));
        constexpr double pi = 3.14159265358979323846;
        const double min_factor = static_cast<double>(_params->late_lr_anneal);
        const double factor = min_factor + (1.0 - min_factor) * 0.5 * (1.0 + std::cos(pi * progress));
        // _scale_lr_current already holds its boost.
        _optimizer->set_param_lr(ParamType::Scaling, _scale_lr_current * factor);
        _optimizer->set_param_lr(ParamType::Rotation,
                                 _params->rotation_lr * fast_group_lr_boost(_schedule, ParamType::Rotation) * factor);
        _optimizer->set_param_lr(ParamType::Opacity,
                                 _params->opacity_lr * fast_group_lr_boost(_schedule, ParamType::Opacity) * factor);
        _optimizer->set_param_lr(ParamType::Sh0, static_cast<double>(_params->shs_lr) * factor);
        _optimizer->set_param_lr(ParamType::ShN,
                                 _params->shs_lr / 20.0f * fast_group_lr_boost(_schedule, ParamType::ShN) * factor);
    }

    void MRNF::remove_gaussians(const lfs::core::Tensor& mask) {
        using namespace lfs::core;

        const Tensor prune_mask = exclude_frozen_from_mask(*_splat_data, mask);
        Tensor keep_mask = prune_mask.logical_not();
        const size_t old_size = static_cast<size_t>(_splat_data->size());
        const int n_remove = static_cast<int>(old_size - keep_mask.to(DataType::Int32).sum().template item<int>());

        LOG_INFO("MRNF::remove_gaussians: mask size={}, n_remove={}, current size={}",
                 mask.numel(), n_remove, _splat_data->size());

        if (n_remove == 0)
            return;

        compact_splats(keep_mask);
        // q16 compact stays packed; this commit is only for a leftover float workspace.
        if (lfs::core::sh_value_quant::enabled() &&
            _splat_data->shN().is_valid() &&
            _splat_data->shN().dtype() == lfs::core::DataType::Float32) {
            lfs::training::sh_value::commit_shN_after_mutation(*_splat_data);
        }

        if (_splat_data->size() == 0) {
            _bounds_valid = false;
        } else if (_bounds_valid) {
            compute_bounds();
        }
    }

    mrnf_strategy::EdgeGuidance MRNF::edge_guidance() {
        if (_topology_frozen || !_params || !_params->use_edge_map || !_edge_precompute_valid) {
            return {};
        }

        const size_t n = static_cast<size_t>(_splat_data->size());
        if (!_precomputed_edge_scores.is_valid() ||
            _precomputed_edge_scores.ndim() != 1 ||
            _precomputed_edge_scores.numel() != n) {
            return {};
        }

        return {
            .scores = _precomputed_edge_scores.ptr<float>(),
            .median = kernels::launch_select_positive_median(_precomputed_edge_scores.ptr<float>(), n,
                                                             _precomputed_edge_scores.stream()),
            .weight = MRNF_EDGE_SCORE_WEIGHT,
        };
    }

    namespace {
        constexpr uint32_t LFS_MAGIC = 0x4C464252; // "LFBR"
        // Sections are written at version 3, the newest layout that builds without the trailing state read.
        // Version 4 sections end with the retire start and the peak rows; checkpoints that have them still load.
        constexpr uint32_t LFS_VERSION = 3;
        constexpr uint32_t LFS_MAX_VERSION = 4;
        // Later versions may append fields; a reader takes the ones it knows.
        constexpr uint32_t OPPORTUNITY_STATE_VERSION = 2;
        // Optional append-only tags written after the v1/v2 trailing payload so older readers ignore them.
        constexpr uint32_t CAPACITY_TRAILER_TAG = 0x43415031u;         // "CAP1"
        constexpr uint32_t DETAIL_POLICY_TRAILER_TAG = 0x4D524450u;    // "MRDP"
        constexpr uint32_t SUPPORT_ENVELOPE_TRAILER_TAG = 0x53454E56u; // "SENV"
        constexpr uint32_t CAMERA_CLEARANCE_TRAILER_TAG = 0x43434C52u; // "CCLR"
        constexpr uint32_t SIGNED_EVIDENCE_TRAILER_TAG = 0x53455631u;  // "SEV1"
        constexpr uint32_t SIGNED_EVIDENCE_TRAILER_VERSION_LEGACY_V1 = 1u;
        constexpr uint32_t SIGNED_EVIDENCE_TRAILER_VERSION = 2u;
    } // namespace

    void MRNF::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&LFS_MAGIC), sizeof(LFS_MAGIC));
        os.write(reinterpret_cast<const char*>(&LFS_VERSION), sizeof(LFS_VERSION));

        if (_optimizer) {
            uint8_t has_optimizer = 1;
            os.write(reinterpret_cast<const char*>(&has_optimizer), sizeof(has_optimizer));
            _optimizer->serialize(os);
        } else {
            uint8_t has_optimizer = 0;
            os.write(reinterpret_cast<const char*>(&has_optimizer), sizeof(has_optimizer));
        }

        if (_scheduler) {
            uint8_t has_scheduler = 1;
            os.write(reinterpret_cast<const char*>(&has_scheduler), sizeof(has_scheduler));
            _scheduler->serialize(os);
        } else {
            uint8_t has_scheduler = 0;
            os.write(reinterpret_cast<const char*>(&has_scheduler), sizeof(has_scheduler));
        }

        const uint8_t has_free_mask = _free_mask.is_valid() ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&has_free_mask), sizeof(has_free_mask));
        if (has_free_mask) {
            os << _free_mask;
        }

        os.write(reinterpret_cast<const char*>(&_mean_lr_unscaled), sizeof(_mean_lr_unscaled));
        os.write(reinterpret_cast<const char*>(&_scale_lr_current), sizeof(_scale_lr_current));
    }

    void MRNF::serialize_trailing_state(std::ostream& os) const {
        const uint32_t version = _opportunity_error.is_valid() ? OPPORTUNITY_STATE_VERSION : 1u;
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));
        write_peak_state(os);
        if (version >= OPPORTUNITY_STATE_VERSION) {
            const uint64_t initial = _initial_active;
            os.write(reinterpret_cast<const char*>(&initial), sizeof(initial));
            os.write(reinterpret_cast<const char*>(&_exchange_windows), sizeof(_exchange_windows));
            os << _opportunity_error << _exchange_importance_sum << _exchange_view_count << _exchange_birth;
        }
        if (_support_envelope.valid()) {
            const uint32_t tag = SUPPORT_ENVELOPE_TRAILER_TAG;
            os.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
            _support_envelope.write(os);
        }
        if (_camera_clearance.valid()) {
            const uint32_t tag = CAMERA_CLEARANCE_TRAILER_TAG;
            os.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
            _camera_clearance.write(os);
        }
        if (!_topology_frozen && _signed_evidence.is_valid() &&
            _signed_evidence.ndim() == 2 &&
            _signed_evidence.shape()[0] == _splat_data->size() &&
            _signed_evidence.shape()[1] == static_cast<size_t>(signed_evidence::kStateStride) &&
            _signed_evidence.dtype() == lfs::core::DataType::Float32 &&
            _signed_evidence.numel() > 0 &&
            _signed_evidence.abs().max().item<float>() > 0.0f) {
            const uint32_t tag = SIGNED_EVIDENCE_TRAILER_TAG;
            const uint32_t ev_ver = SIGNED_EVIDENCE_TRAILER_VERSION;
            os.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
            os.write(reinterpret_cast<const char*>(&ev_ver), sizeof(ev_ver));
            os << _signed_evidence;
        }
        if (_schedule.paced_growth) {
            const uint64_t entry = full_res_entry_active_;
            os.write(reinterpret_cast<const char*>(&CAPACITY_TRAILER_TAG), sizeof(CAPACITY_TRAILER_TAG));
            os.write(reinterpret_cast<const char*>(&full_res_start_iter_), sizeof(full_res_start_iter_));
            os.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
            os.write(reinterpret_cast<const char*>(&previous_resolution_cap_), sizeof(previous_resolution_cap_));
            const uint8_t first = first_window_at_resolution_;
            os.write(reinterpret_cast<const char*>(&first), sizeof(first));
            if (_schedule.detail_growth) {
                const uint8_t detail_flag = 1u;
                os.write(reinterpret_cast<const char*>(&DETAIL_POLICY_TRAILER_TAG), sizeof(DETAIL_POLICY_TRAILER_TAG));
                os.write(reinterpret_cast<const char*>(&detail_flag), sizeof(detail_flag));
            }
        }
    }

    void MRNF::deserialize_trailing_state(std::istream& is) {
        uint32_t version = 0;
        lfs::core::serialization_detail::read_exact(is, &version, sizeof(version), "MRNF trailing state version");
        if (version == 0)
            throw std::runtime_error("Invalid MRNF trailing state: version 0");
        read_peak_state(is);
        if (version >= OPPORTUNITY_STATE_VERSION) {
            using namespace lfs::core;
            uint64_t initial = 0;
            serialization_detail::read_exact(is, &initial, sizeof(initial), "MRNF initial population");
            serialization_detail::read_exact(is, &_exchange_windows, sizeof(_exchange_windows), "MRNF window count");
            if (_exchange_windows <= 0 || _exchange_windows > INT_MAX / 2 || initial > INT_MAX)
                throw std::runtime_error("Invalid MRNF growth counters");
            _initial_active = initial;
            for (auto* rows : {&_opportunity_error, &_exchange_importance_sum, &_exchange_view_count, &_exchange_birth}) {
                is >> *rows;
                if (!rows->is_valid() || rows->ndim() != 1 || rows->numel() != _splat_data->size() ||
                    rows->dtype() != DataType::Float32)
                    throw std::runtime_error("Invalid MRNF growth evidence");
                if (rows->device() != Device::CUDA)
                    *rows = rows->cuda();
            }
        }
        _support_envelope.clear();
        _support_envelope_attempted = true;
        _support_envelope_seed_synced = true;
        _camera_clearance.clear();
        _camera_clearance_attempted = true;
        _camera_clearance_seed_synced = true;
        bool saw_capacity_trailer = false;
        bool saw_detail_policy = false;
        bool restored_detail_growth = false;
        while (true) {
            uint32_t trailer_tag = 0u;
            is.read(reinterpret_cast<char*>(&trailer_tag), sizeof(trailer_tag));
            if (is.gcount() == 0 && is.eof()) {
                is.clear();
                break;
            }
            if (is.gcount() != static_cast<std::streamsize>(sizeof(trailer_tag)))
                break;
            if (trailer_tag == CAPACITY_TRAILER_TAG) {
                uint64_t entry = 0;
                using lfs::core::serialization_detail::read_exact;
                read_exact(is, &full_res_start_iter_, sizeof(full_res_start_iter_), "MRNF full resolution start");
                read_exact(is, &entry, sizeof(entry), "MRNF full resolution population");
                read_exact(is, &previous_resolution_cap_, sizeof(previous_resolution_cap_), "MRNF resolution cap");
                uint8_t first = 0;
                read_exact(is, &first, sizeof(first), "MRNF first resolution window");
                if (first > 1 || full_res_start_iter_ < 1 || entry > INT_MAX ||
                    !(previous_resolution_cap_ > 0.f && previous_resolution_cap_ <= 1.f))
                    throw std::runtime_error("Invalid MRNF capacity state");
                full_res_entry_active_ = entry;
                first_window_at_resolution_ = first != 0;
                _coarse_resolution_cap = previous_resolution_cap_;
                saw_capacity_trailer = true;
            } else if (trailer_tag == DETAIL_POLICY_TRAILER_TAG) {
                uint8_t detail_flag = 0;
                lfs::core::serialization_detail::read_exact(
                    is, &detail_flag, sizeof(detail_flag), "MRNF detail policy");
                if (detail_flag > 1)
                    throw std::runtime_error("Invalid MRNF detail policy flag");
                saw_detail_policy = true;
                restored_detail_growth = detail_flag != 0;
            } else if (trailer_tag == SUPPORT_ENVELOPE_TRAILER_TAG) {
                _support_envelope.read(is);
            } else if (trailer_tag == CAMERA_CLEARANCE_TRAILER_TAG) {
                _camera_clearance.read(is);
            } else if (trailer_tag == SIGNED_EVIDENCE_TRAILER_TAG) {
                uint32_t ev_ver = 0u;
                lfs::core::serialization_detail::read_exact(
                    is, &ev_ver, sizeof(ev_ver), "MRNF signed evidence version");
                if (ev_ver == SIGNED_EVIDENCE_TRAILER_VERSION_LEGACY_V1) {
                    lfs::core::Tensor legacy_se;
                    is >> legacy_se;
                    if (!legacy_se.is_valid() || legacy_se.dtype() != lfs::core::DataType::Float32 ||
                        legacy_se.ndim() != 2 || legacy_se.shape()[0] != _splat_data->size() ||
                        legacy_se.shape()[1] != 6) {
                        throw std::runtime_error("Invalid legacy MRNF checkpoint: v1 signed evidence tensor malformed");
                    }
                    LOG_DEBUG("MRNF: ignoring legacy v1 6-column signed evidence trailer on resume");
                    _signed_evidence = {};
                } else if (ev_ver == SIGNED_EVIDENCE_TRAILER_VERSION) {
                    lfs::core::Tensor se;
                    is >> se;
                    if (!se.is_valid() || se.dtype() != lfs::core::DataType::Float32 ||
                        se.ndim() != 2 || se.shape()[0] != _splat_data->size() ||
                        se.shape()[1] != static_cast<size_t>(signed_evidence::kStateStride)) {
                        throw std::runtime_error("Invalid MRNF checkpoint: signed evidence tensor has incompatible schema");
                    }
                    const auto dev = _splat_data->means().device();
                    if (se.device() != dev)
                        se = se.to(dev);
                    _signed_evidence = std::move(se);
                } else {
                    throw std::runtime_error("Unsupported MRNF signed evidence trailer version");
                }
            } else {
                break;
            }
        }
        if (saw_capacity_trailer) {
            _restored_detail_growth = saw_detail_policy ? restored_detail_growth : false;
            _schedule.detail_growth = _schedule.detail_growth && *_restored_detail_growth;
        } else {
            _restored_detail_growth.reset();
        }
        if (_optimizer) {
            const bool have_rd = _ray_depth_state.is_valid();
            const auto clearance_params =
                (have_rd && camera_clearance_guard_active())
                    ? _camera_clearance.kernel_params()
                    : mrnf_strategy::CameraClearanceParams{};
            const auto env_params =
                _support_envelope.valid()
                    ? _support_envelope.kernel_params()
                    : mrnf_strategy::SupportEnvelopeParams{};
            const auto env_grid =
                _support_envelope.valid() ? _support_envelope.grid() : lfs::core::Tensor();
            const float scene_far_limit = compute_ray_depth_scene_far_limit(env_params);
            _optimizer->set_ray_depth_guard(have_rd && serv_stage1_enabled(), clearance_params, env_params, env_grid,
                                            scene_far_limit);
            if (!_topology_frozen && serv_stage2_enabled() && _signed_evidence.is_valid()) {
                _optimizer->set_signed_evidence(_signed_evidence);
            } else {
                _optimizer->set_signed_evidence({});
            }
        }
    }

    void MRNF::write_peak_state(std::ostream& os) const {
        const int32_t retire_first_iter = static_cast<int32_t>(_retire_first_iter);
        os.write(reinterpret_cast<const char*>(&retire_first_iter), sizeof(retire_first_iter));

        const size_t model_size = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        const uint8_t has_peak_rows = (_blend_peak.is_valid() && _renders.is_valid() &&
                                       _blend_peak.ndim() == 1 && _renders.ndim() == 1 &&
                                       _blend_peak.numel() == model_size &&
                                       _renders.numel() == model_size)
                                          ? 1
                                          : 0;
        os.write(reinterpret_cast<const char*>(&has_peak_rows), sizeof(has_peak_rows));
        if (has_peak_rows) {
            if (_blend_peak_scale != 1.0) {
                // Flush the deferred scale in-place so the represented peaks stay
                // identical without allocating a transient tensor whose address
                // changes between snapshot prepare and capture.
                const_cast<MRNF*>(this)->flush_blend_peak_scale();
            }
            os << _blend_peak;
            os << _renders;
        }
    }

    void MRNF::read_peak_state(std::istream& is) {
        int32_t retire_first_iter = -1;
        lfs::core::serialization_detail::read_exact(
            is, &retire_first_iter, sizeof(retire_first_iter), "MRNF retire first iter");
        if (retire_first_iter < -1)
            throw std::runtime_error("Invalid MRNF checkpoint: retire first iter is invalid");

        uint8_t has_peak_rows = 0;
        lfs::core::serialization_detail::read_exact(
            is, &has_peak_rows, sizeof(has_peak_rows), "MRNF peak-rows flag");
        if (has_peak_rows > 1)
            throw std::runtime_error("Invalid MRNF checkpoint: peak-rows flag must be boolean");
        lfs::core::Tensor blend_peak;
        lfs::core::Tensor renders;
        if (has_peak_rows) {
            is >> blend_peak;
            is >> renders;
            const size_t model_size = static_cast<size_t>(_splat_data->size());
            if (!blend_peak.is_valid() || blend_peak.dtype() != lfs::core::DataType::Float32 ||
                blend_peak.ndim() != 1 || blend_peak.numel() != model_size ||
                !renders.is_valid() || renders.dtype() != lfs::core::DataType::Float32 ||
                renders.ndim() != 1 || renders.numel() != model_size) {
                throw std::runtime_error("Invalid MRNF checkpoint: peak rows have incompatible schema");
            }
        }

        // Nothing changes until everything has been read and placed on the model's device.
        if (has_peak_rows && peak_rows_on()) {
            const auto dev = _splat_data->means().device();
            auto step_blend_peak = zero_splat_vector(blend_peak.numel(), dev);
            if (blend_peak.device() != dev)
                blend_peak = blend_peak.to(dev);
            if (renders.device() != dev)
                renders = renders.to(dev);
            _blend_peak = std::move(blend_peak);
            _renders = std::move(renders);
            _step_blend_peak = std::move(step_blend_peak);
        }
        _retire_first_iter = static_cast<int>(retire_first_iter);
    }

    void MRNF::deserialize(std::istream& is) {
        cancel_blob_seeding();
        _ray_depth_state = lfs::core::Tensor();
        _signed_evidence = lfs::core::Tensor();
        _blend_peak = lfs::core::Tensor();
        _step_blend_peak = lfs::core::Tensor();
        _renders = lfs::core::Tensor();
        _persistent_screen_share = lfs::core::Tensor();
        _blend_peak_scale = 1.0;
        _retire_first_iter = -1;
        _step_stats_folded_sparse = false;
        _noise_injected_fused = false;
        _edge_view_scores_clean = false;
        // The optional trailing block restores completed opportunity windows.
        reset_exchange_state();
        uint32_t magic = 0, version = 0;
        lfs::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "MRNF magic");
        lfs::core::serialization_detail::read_exact(is, &version, sizeof(version), "MRNF version");

        if (magic != LFS_MAGIC)
            throw std::runtime_error("Invalid MRNF checkpoint: wrong magic");
        if (version == 0 || version > LFS_MAX_VERSION)
            throw std::runtime_error("Unsupported MRNF checkpoint version: " + std::to_string(version));

        uint8_t has_optimizer = 0;
        lfs::core::serialization_detail::read_exact(
            is, &has_optimizer, sizeof(has_optimizer), "MRNF optimizer flag");
        if (has_optimizer > 1 || (has_optimizer && !_optimizer))
            throw std::runtime_error("Invalid MRNF checkpoint: optimizer flag/state mismatch");
        if (has_optimizer)
            _optimizer->deserialize(is);

        uint8_t has_scheduler = 0;
        lfs::core::serialization_detail::read_exact(
            is, &has_scheduler, sizeof(has_scheduler), "MRNF scheduler flag");
        if (has_scheduler > 1 || (has_scheduler && !_scheduler))
            throw std::runtime_error("Invalid MRNF checkpoint: scheduler flag/state mismatch");
        if (has_scheduler)
            _scheduler->deserialize(is);

        const double optimizer_mean_lr = _optimizer ? _optimizer->get_param_lr(ParamType::Means) : 0.0;
        const double optimizer_scaling_lr = _optimizer ? _optimizer->get_param_lr(ParamType::Scaling) : 0.0;

        if (version >= 2) {
            uint8_t has_free_mask = 0;
            lfs::core::serialization_detail::read_exact(
                is, &has_free_mask, sizeof(has_free_mask), "MRNF free-mask flag");
            if (has_free_mask > 1)
                throw std::runtime_error("Invalid MRNF checkpoint: free-mask flag must be boolean");
            if (has_free_mask) {
                lfs::core::Tensor free_mask;
                is >> free_mask;
                const size_t model_size = static_cast<size_t>(_splat_data->size());
                const size_t max_capacity = _params && _params->max_cap > 0
                                                ? static_cast<size_t>(_params->max_cap)
                                                : model_size;
                if (!free_mask.is_valid() || !lfs::core::is_bool_like(free_mask.dtype()) ||
                    free_mask.ndim() != 1 || free_mask.numel() < model_size ||
                    free_mask.numel() > max_capacity) {
                    throw std::runtime_error("Invalid MRNF checkpoint: free mask has incompatible schema");
                }
                if (free_mask.device() != lfs::core::Device::CUDA)
                    free_mask = free_mask.cuda();
                _free_mask = std::move(free_mask);
            }
        }
        if (version >= 3) {
            double mean_lr_unscaled = 0.0;
            double scale_lr_current = 0.0;
            lfs::core::serialization_detail::read_exact(
                is, &mean_lr_unscaled, sizeof(mean_lr_unscaled), "MRNF mean learning rate");
            lfs::core::serialization_detail::read_exact(
                is, &scale_lr_current, sizeof(scale_lr_current), "MRNF scale learning rate");
            if (!std::isfinite(mean_lr_unscaled) || mean_lr_unscaled < 0.0 ||
                !std::isfinite(scale_lr_current) || scale_lr_current < 0.0) {
                throw std::runtime_error("Invalid MRNF checkpoint: learning-rate state is invalid");
            }
            _mean_lr_unscaled = mean_lr_unscaled;
            _scale_lr_current = scale_lr_current;
        } else {
            _mean_lr_unscaled = _params ? _params->means_lr : _mean_lr_unscaled;
            _scale_lr_current = optimizer_scaling_lr > 0.0
                                    ? optimizer_scaling_lr
                                    : (_params ? _params->scaling_lr * fast_group_lr_boost(_schedule, ParamType::Scaling)
                                               : _scale_lr_current);
        }

        if (version >= 4)
            read_peak_state(is);

        if (!_free_mask.is_valid()) {
            const size_t capacity = splat_reserved_capacity(*_splat_data);
            _free_mask = lfs::core::Tensor::zeros_direct(
                {capacity}, capacity, _splat_data->means().device(), lfs::core::DataType::Bool);
        }
        sync_deleted_mask_from_free_mask(*_splat_data, _free_mask);

        const size_t n = static_cast<size_t>(_splat_data->size());
        const size_t capacity = splat_reserved_capacity(*_splat_data);
        const size_t tracking_capacity = capacity;
        reset_vector_buffer(_refine_weight_max, n, _splat_data->means().device(), tracking_capacity);
        if (_params->opacity_decay_rendered_only && !_params->gut) {
            reset_vector_buffer(_rendered_count, n, _splat_data->means().device(), tracking_capacity);
            _rendered_count.fill_(1.0f);
        } else
            _rendered_count = lfs::core::Tensor();
        if (!surfel_mode() && !_params->gut) {
            reset_vector_buffer(_window_contrib_views, n, _splat_data->means().device(), tracking_capacity);
            reset_vector_buffer(_window_expected_alpha, n, _splat_data->means().device(), tracking_capacity);
        } else {
            _window_contrib_views = lfs::core::Tensor();
            _window_expected_alpha = lfs::core::Tensor();
        }
        _polish_window_vis = lfs::core::Tensor();
        _polish_blend_peak = lfs::core::Tensor();
        _polish_audit_steps = 0;
        ensure_densification_info_shape();
        // Both current-window visibility (row 2) and error view count (row 3) restart empty on resume.
        _splat_data->_densification_info.slice(0, 2, 4).zero_();
        _precomputed_edge_scores = lfs::core::Tensor();
        _edge_precompute_valid = false;
        _planar_surfel_mask = lfs::core::Tensor();
        _support_envelope.clear();
        _support_envelope_attempted = true;
        _support_envelope_seed_synced = true;
        _camera_clearance.clear();
        _camera_clearance_attempted = true;
        _camera_clearance_seed_synced = true;

        if (_splat_data->size() == 0 || active_count() == 0) {
            _bounds_valid = false;
        } else {
            compute_bounds();
        }

        if (version < 3 && _bounds_valid && optimizer_mean_lr > 0.0 && _bounds.median_size > 0.0f) {
            _mean_lr_unscaled = optimizer_mean_lr / static_cast<double>(_bounds.median_size);
        }

        refresh_decay_schedule_from_current_state();

        if (_optimizer) {
            _optimizer->set_param_lr(ParamType::Scaling, _scale_lr_current);
            sync_mean_learning_rate();
        }
        const int64_t completed_steps = _optimizer ? _optimizer->get_step_count(ParamType::Means) : 0;
        _topology_frozen = _params && _params->stop_refine > 0 &&
                           completed_steps >= static_cast<int64_t>(_params->stop_refine);
        if (_topology_frozen && !surfel_mode() && !_params->gut &&
            _params->iterations > _params->stop_refine) {
            reset_polish_audit_buffers();
        }
        ensure_mean_step_far_mask();
        sync_ray_depth();
        publish_vram_attribution();
    }

    bool MRNF::can_adopt_checkpoint_state(const IStrategy& loaded) const noexcept {
        const auto* source = dynamic_cast<const MRNF*>(&loaded);
        return source &&
               static_cast<bool>(_optimizer) == static_cast<bool>(source->_optimizer) &&
               static_cast<bool>(_scheduler) == static_cast<bool>(source->_scheduler);
    }

    void MRNF::adopt_checkpoint_state(IStrategy& loaded) noexcept {
        auto& source = checked_checkpoint_source<MRNF>(loaded);
        _temporal_motion.swap(source._temporal_motion);
        cancel_blob_seeding();
        if (_optimizer)
            _optimizer->adopt_checkpoint_state(*source._optimizer);
        if (_scheduler)
            _scheduler->adopt_checkpoint_state(*source._scheduler);
        _params.swap(source._params);
        if (_optimizer && _params) {
            _optimizer->set_collect_projected_screen_share(
                _params->gut && screen_share_cap_active(_params->max_screen_share));
        }
        std::swap(_refine_weight_max, source._refine_weight_max);
        std::swap(_rendered_count, source._rendered_count);
        std::swap(_window_contrib_views, source._window_contrib_views);
        std::swap(_window_expected_alpha, source._window_expected_alpha);
        std::swap(_polish_window_vis, source._polish_window_vis);
        std::swap(_polish_blend_peak, source._polish_blend_peak);
        std::swap(_polish_audit_steps, source._polish_audit_steps);
        std::swap(_blend_peak, source._blend_peak);
        std::swap(_step_blend_peak, source._step_blend_peak);
        std::swap(_renders, source._renders);
        std::swap(_persistent_screen_share, source._persistent_screen_share);
        std::swap(_support_envelope, source._support_envelope);
        std::swap(_support_envelope_attempted, source._support_envelope_attempted);
        std::swap(_support_envelope_seed_synced, source._support_envelope_seed_synced);
        std::swap(_last_support_envelope_log, source._last_support_envelope_log);
        std::swap(_camera_clearance, source._camera_clearance);
        std::swap(_camera_clearance_attempted, source._camera_clearance_attempted);
        std::swap(_camera_clearance_seed_synced, source._camera_clearance_seed_synced);
        std::swap(_last_camera_clearance_log, source._last_camera_clearance_log);
        std::swap(_blend_peak_scale, source._blend_peak_scale);
        _step_stats_folded_sparse = false;
        _noise_injected_fused = false;
        std::swap(_retire_first_iter, source._retire_first_iter);
        std::swap(_precomputed_edge_scores, source._precomputed_edge_scores);
        std::swap(_edge_precompute_valid, source._edge_precompute_valid);
        std::swap(_edge_score_sum, source._edge_score_sum);
        std::swap(_edge_view_scores, source._edge_view_scores);
        std::swap(_edge_sample_count, source._edge_sample_count);
        std::swap(_edge_view_scores_clean, source._edge_view_scores_clean);
        std::swap(_free_mask, source._free_mask);
        reset_exchange_state();
        std::swap(_initial_active, source._initial_active);
        std::swap(full_res_start_iter_, source.full_res_start_iter_);
        std::swap(full_res_entry_active_, source.full_res_entry_active_);
        std::swap(previous_resolution_cap_, source.previous_resolution_cap_);
        std::swap(first_window_at_resolution_, source.first_window_at_resolution_);
        std::swap(_schedule.detail_growth, source._schedule.detail_growth);
        std::swap(_restored_detail_growth, source._restored_detail_growth);
        if (source._opportunity_error.is_valid() && persistent_growth()) {
            std::swap(_exchange_windows, source._exchange_windows);
            std::swap(_opportunity_error, source._opportunity_error);
            std::swap(_exchange_importance_sum, source._exchange_importance_sum);
            std::swap(_exchange_view_count, source._exchange_view_count);
            std::swap(_exchange_birth, source._exchange_birth);
        }
        std::swap(_far_field_mask, source._far_field_mask);
        std::swap(_planar_surfel_mask, source._planar_surfel_mask);
        std::swap(_cam_centroid, source._cam_centroid);
        std::swap(_orbit_radius, source._orbit_radius);
        std::swap(_min_cam_focal, source._min_cam_focal);
        std::swap(_rs_omega_shear, source._rs_omega_shear);
        std::swap(_rs_dt_shear, source._rs_dt_shear);
        std::swap(_camera_hull_valid, source._camera_hull_valid);
        std::swap(_bounds, source._bounds);
        std::swap(_bounds_valid, source._bounds_valid);
        std::swap(_refine_windows_since_bounds, source._refine_windows_since_bounds);
        std::swap(_median_splat_extent, source._median_splat_extent);
        std::swap(_median_splat_extent_valid, source._median_splat_extent_valid);
        publish_mean_step_far_mask();
        std::swap(_mean_lr_unscaled, source._mean_lr_unscaled);
        std::swap(_scale_lr_current, source._scale_lr_current);
        std::swap(_mean_lr_gamma, source._mean_lr_gamma);
        std::swap(_scale_lr_gamma, source._scale_lr_gamma);
        std::swap(_coarse_resolution_cap, source._coarse_resolution_cap);
        std::swap(_full_res_blob_views_seen, source._full_res_blob_views_seen);
        std::swap(_full_res_blob_view_uids, source._full_res_blob_view_uids);
        std::swap(_topology_frozen, source._topology_frozen);
        std::swap(_ray_depth_state, source._ray_depth_state);
        std::swap(_signed_evidence, source._signed_evidence);
        if (_optimizer) {
            const bool ray_depth_on =
                !_temporal_motion && _params && _params->ray_depth_lr > 0.0f && _params->means_lr > 0.0f &&
                _ray_depth_state.is_valid();
            const bool stage1_on = serv_stage1_enabled();
            const auto clearance_params =
                (ray_depth_on && camera_clearance_guard_active())
                    ? _camera_clearance.kernel_params()
                    : mrnf_strategy::CameraClearanceParams{};
            const auto env_params =
                _support_envelope.valid()
                    ? _support_envelope.kernel_params()
                    : mrnf_strategy::SupportEnvelopeParams{};
            const auto env_grid =
                _support_envelope.valid() ? _support_envelope.grid() : lfs::core::Tensor();
            const float scene_far_limit = compute_ray_depth_scene_far_limit(env_params);
            const bool coarse_blocked = _coarse_resolution_cap < 1.0f;
            const double decay = (_params && _params->means_lr > 0.0f)
                                     ? (_mean_lr_unscaled / static_cast<double>(_params->means_lr))
                                     : 1.0;
            const float effective_rd_lr =
                (ray_depth_on && !coarse_blocked) ? static_cast<float>(_params->ray_depth_lr * decay) : 0.0f;
            _optimizer->rebind_transient_serv_state_noexcept(
                ray_depth_on ? _ray_depth_state : lfs::core::Tensor(),
                effective_rd_lr,
                ray_depth_on && stage1_on,
                clearance_params,
                (!_topology_frozen && serv_stage2_enabled() && _signed_evidence.is_valid())
                    ? _signed_evidence
                    : lfs::core::Tensor(),
                env_params,
                env_grid,
                scene_far_limit);
        }
        publish_vram_attribution();
    }

    void MRNF::reserve_optimizer_capacity(size_t capacity) {
        if (_optimizer) {
            _optimizer->reserve_capacity(capacity);
            LOG_INFO("MRNF: reserved optimizer capacity for {} Gaussians", capacity);
        }
    }

    void MRNF::set_optimization_params(const lfs::core::param::OptimizationParameters& params) {
        const bool was_persistent = persistent_growth();
        const bool renderer_changed = _params && _params->gut != params.gut;
        const bool schedule_changed =
            _params && (_params->fast_schedule != params.fast_schedule ||
                        _params->training_schedule != params.training_schedule);
        const bool support_changed = !_params || _params->opacity_decay_rendered_only != params.opacity_decay_rendered_only;
        auto resolved_params = params;
        resolved_params.resolve_mrnf_capacity_defaults();
        _params = std::make_unique<const lfs::core::param::OptimizationParameters>(with_noise_outside_cap(resolved_params, _splat_data));
        if (schedule_changed)
            _restored_detail_growth.reset();
        refresh_capture_schedule();
        if (renderer_changed || was_persistent != persistent_growth())
            reset_exchange_state();
        if ((support_changed || renderer_changed) && params.gut && params.opacity_decay_rendered_only)
            LOG_INFO("opacity_decay_rendered_only has no effect with GUT");
        if (_splat_data && (support_changed || renderer_changed)) {
            if (params.opacity_decay_rendered_only && !params.gut)
                reset_vector_buffer(_rendered_count, _splat_data->size(), _splat_data->means().device(), splat_reserved_capacity(*_splat_data));
            else
                _rendered_count = lfs::core::Tensor();
            if (!surfel_mode() && !params.gut) {
                reset_vector_buffer(_window_contrib_views, _splat_data->size(), _splat_data->means().device(), splat_reserved_capacity(*_splat_data));
                reset_vector_buffer(_window_expected_alpha, _splat_data->size(), _splat_data->means().device(), splat_reserved_capacity(*_splat_data));
            } else {
                _window_contrib_views = lfs::core::Tensor();
                _window_expected_alpha = lfs::core::Tensor();
                _polish_window_vis = lfs::core::Tensor();
                _polish_blend_peak = lfs::core::Tensor();
                _polish_audit_steps = 0;
            }
        }

        if (_mean_lr_unscaled <= 0.0) {
            _mean_lr_unscaled = _params->means_lr;
        }
        if (_scale_lr_current <= 0.0) {
            _scale_lr_current = _params->scaling_lr * fast_group_lr_boost(_schedule, ParamType::Scaling);
        }

        refresh_decay_schedule_from_current_state();
        if (_splat_data) {
            if (!_topology_frozen && _params->stop_refine > 0) {
                ensure_densification_info_shape();
            }
            if (renderer_changed) {
                // FastGS angular measurements and GUT projected areas have
                // different units; begin a fresh window when switching renderers.
                if (_splat_data->_max_screen_share.is_valid()) {
                    _splat_data->_max_screen_share.zero_();
                }
                _persistent_screen_share = {};
            }
        }

        if (_optimizer) {
            _optimizer->set_param_lr(ParamType::Scaling, _scale_lr_current);
            sync_mean_learning_rate();
        }
        log_growth_policy();
    }

    void MRNF::log_growth_policy() {
        if (!_params || !_views)
            return;
        const size_t views = _views->size();
        const size_t refine_every = std::max<size_t>(1, _params->refine_every);
        const double windows_per_pass = static_cast<double>(views) / static_cast<double>(refine_every);
        const bool persistent = persistent_growth();
        const double peak_hl = peak_half_life_steps();
        const float cfg_limit = _params->max_screen_share;
        const bool tightened_cap = !_params->gut && persistent &&
                                   screen_share_cap_active(cfg_limit) && _projection_limit < cfg_limit;
        const float eff_screen_share = tightened_cap ? std::sqrt(_projection_limit * cfg_limit) : cfg_limit;
        const char* reason = "active";
        if (!persistent) {
            if (_params->max_cap <= 0)
                reason = "uncapped";
            else if (surfel_mode())
                reason = "surfel_mode";
            else
                reason = "views<=base_peak_half_life";
        }
        const std::string line = std::format(
            "MRNF growth: views={} refine_every={} windows_per_pass={:.2f} persistent={} ({}) "
            "peak_half_life={:.0f} hold_invisible_means={} fast={} paced={} detail={} screen_share_limit={:.4f}",
            views, refine_every, windows_per_pass, persistent, reason, peak_hl, persistent,
            _schedule.fast, _schedule.paced_growth, detail_growth_active(), eff_screen_share);
        if (line != _last_growth_policy_log) {
            _last_growth_policy_log = line;
            LOG_INFO("{}", line);
        }
    }

    void MRNF::refresh_capture_schedule() {
        if (!_params)
            return;
        const size_t views = !temporal_run_ && !_temporal_motion && persistent_growth() ? _views->size() : 0;
        const auto previous = _schedule;
        _schedule = lfs::core::param::SchedulePolicy(*_params, views);
        if (_restored_detail_growth.has_value()) {
            _schedule.detail_growth = _schedule.detail_growth && *_restored_detail_growth;
        }
        // create_optimizer starts with the parameter-only policy. A dataset may also
        // arrive after initialization. Preserve any annealing already applied.
        if (_optimizer && (previous.paced_growth || _schedule.paced_growth) && previous.lr_boost != _schedule.lr_boost) {
            const double ratio = static_cast<double>(_schedule.lr_boost) / previous.lr_boost;
            for (const auto group : {ParamType::Opacity, ParamType::Scaling, ParamType::Rotation, ParamType::ShN})
                _optimizer->set_param_lr(group, _optimizer->get_param_lr(group) * ratio);
            _scale_lr_current *= ratio;
        }
    }

    void MRNF::on_resolution_stage_change(const int iter) {
        if (!_schedule.paced_growth || _topology_frozen || previous_resolution_cap_ == _coarse_resolution_cap)
            return;
        // Smaller cameras can already be at half resolution during the quarter
        // phase. Rebase once at the global boundary, never on alternating views.
        if (previous_resolution_cap_ < _coarse_resolution_cap && _coarse_resolution_cap < 1.f &&
            iter < _schedule.coarse_quarter_end)
            return;
        const float previous = std::exchange(previous_resolution_cap_, _coarse_resolution_cap);
        if (_coarse_resolution_cap <= previous)
            return; // entering the initial coarse stage
        if (_coarse_resolution_cap >= 1.0f) {
            full_res_start_iter_ = iter;
            full_res_entry_active_ = active_count();
        }

        first_window_at_resolution_ = true;
        // Discard the unfinished window before the next pre-render refinement.
        // Keep lifetime peak, coverage and birth statistics in their original units.
        for (auto* rows : {&_refine_weight_max, &_rendered_count, &_window_contrib_views,
                           &_window_expected_alpha, &_step_blend_peak,
                           &_splat_data->_densification_info, &_splat_data->_max_screen_share})
            if (rows->is_valid())
                rows->zero_();
        reset_exchange_window_outputs();
        reset_edge_accumulator();
        _precomputed_edge_scores = {};
        _edge_precompute_valid = false;

        // A coarse sample represents one observation per 2x2 fine pixels.
        const float retention = previous < 0.35f && _coarse_resolution_cap >= 1.0f ? 1.f / 16.f : 1.f / 4.f;
        for (auto* rows : {&_opportunity_error, &_exchange_importance_sum})
            if (rows->is_valid())
                rows->mul_(retention);
    }

    void MRNF::restart_mean_lr() {
        if (!_params)
            return;
        _mean_lr_unscaled = _params->means_lr;
        refresh_decay_schedule_from_current_state();
        sync_mean_learning_rate();
    }

    void MRNF::set_coarse_resolution_cap(const float cap_fraction) {
        const bool was_coarse = _coarse_resolution_cap < 1.0f;
        _coarse_resolution_cap =
            (std::isfinite(cap_fraction) && cap_fraction > 0.0f) ? std::clamp(cap_fraction, 0.05f, 1.0f) : 1.0f;
        if (was_coarse != (_coarse_resolution_cap < 1.0f)) {
            sync_ray_depth();
        }
    }

    void MRNF::refresh_decay_schedule_from_current_state() {
        const int64_t completed_steps = _optimizer ? std::max<int64_t>(0, _optimizer->get_step_count(ParamType::Means))
                                                   : 0;
        const size_t remaining_steps =
            (_params && _params->iterations > static_cast<size_t>(completed_steps))
                ? (_params->iterations - static_cast<size_t>(completed_steps))
                : 0;

        const double mean_lr_end = _params ? _params->means_lr_end : _mean_lr_unscaled;
        const double scaling_lr_end =
            _params ? _params->scaling_lr_end * fast_group_lr_boost(_schedule, ParamType::Scaling) : _scale_lr_current;
        _mean_lr_gamma = compute_decay_gamma(_mean_lr_unscaled, mean_lr_end, remaining_steps);
        _scale_lr_gamma = compute_decay_gamma(_scale_lr_current, scaling_lr_end, remaining_steps);
    }

} // namespace lfs::training
