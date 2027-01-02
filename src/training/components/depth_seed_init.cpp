/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/depth_seed_init.hpp"
#include "components/background_sh.hpp"
#include "components/calibration_correction.hpp"
#include "core/cuda/initial_scales.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/cuda_error.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "depth_anchor/depth_anchor_cache.hpp"
#include "io/cache_image_loader.hpp"
#include "kernels/tsdf_fusion.hpp"
#include "lfs/training/tsdf_camera_model.cuh"
#include "rasterization/fast_rasterizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <glm/mat4x4.hpp>
#include <limits>
#include <list>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lfs::training {

    namespace {

        // Exception-safe RAII wrapper for temporary CUDA allocations.
        template <typename T>
        class CudaBuffer {
        public:
            CudaBuffer() = default;
            ~CudaBuffer() { reset(); }
            CudaBuffer(const CudaBuffer&) = delete;
            CudaBuffer& operator=(const CudaBuffer&) = delete;

            [[nodiscard]] bool alloc(const size_t count) {
                reset();
                if (count == 0)
                    return true;
                void* p = nullptr;
                if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess)
                    return false;
                ptr_ = static_cast<T*>(p);
                return true;
            }

            void reset() noexcept {
                if (ptr_) {
                    static_cast<void>(cudaFree(ptr_));
                    ptr_ = nullptr;
                }
            }

            [[nodiscard]] T* get() const noexcept { return ptr_; }

        private:
            T* ptr_ = nullptr;
        };

        struct Vec3 {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
        };

        [[nodiscard]] inline float dist2(const Vec3& a, const Vec3& b) noexcept {
            const float dx = a.x - b.x;
            const float dy = a.y - b.y;
            const float dz = a.z - b.z;
            return dx * dx + dy * dy + dz * dz;
        }

        [[nodiscard]] inline uint64_t hash_cell(const int64_t ix, const int64_t iy, const int64_t iz) noexcept {
            uint64_t h = static_cast<uint64_t>(ix) * 73856093ull;
            h ^= static_cast<uint64_t>(iy) * 19349663ull;
            h ^= static_cast<uint64_t>(iz) * 83492791ull;
            h ^= (h >> 33);
            h *= 0xff51afd7ed558ccdull;
            h ^= (h >> 33);
            return h;
        }

        struct CellKey {
            int64_t x = 0;
            int64_t y = 0;
            int64_t z = 0;
            bool operator==(const CellKey& o) const noexcept {
                return x == o.x && y == o.y && z == o.z;
            }
        };

        struct CellKeyHash {
            size_t operator()(const CellKey& k) const noexcept {
                return static_cast<size_t>(hash_cell(k.x, k.y, k.z));
            }
        };

        // Compact exact 27-neighbor spatial hash for fixed-radius occupancy queries.
        class SpatialOccupancyGrid {
        public:
            explicit SpatialOccupancyGrid(const float radius)
                : inv_cell_(radius > 0.0f ? (1.0 / static_cast<double>(radius)) : 1.0),
                  radius2_(radius * radius) {}

            void reserve(const size_t expected_points) {
                points_.reserve(expected_points);
                buckets_.reserve(expected_points);
            }

            void insert(const Vec3& p) {
                const uint32_t idx = static_cast<uint32_t>(points_.size());
                points_.push_back(p);
                buckets_[cell_of(p)].push_back(idx);
            }

            [[nodiscard]] bool has_point_within(const Vec3& p) const noexcept {
                const CellKey c = cell_of(p);
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    for (int64_t dy = -1; dy <= 1; ++dy) {
                        for (int64_t dx = -1; dx <= 1; ++dx) {
                            const auto it = buckets_.find(CellKey{c.x + dx, c.y + dy, c.z + dz});
                            if (it == buckets_.end())
                                continue;
                            for (const uint32_t idx : it->second) {
                                if (dist2(p, points_[idx]) < radius2_)
                                    return true;
                            }
                        }
                    }
                }
                return false;
            }

        private:
            [[nodiscard]] CellKey cell_of(const Vec3& p) const noexcept {
                return CellKey{
                    static_cast<int64_t>(std::floor(static_cast<double>(p.x) * inv_cell_)),
                    static_cast<int64_t>(std::floor(static_cast<double>(p.y) * inv_cell_)),
                    static_cast<int64_t>(std::floor(static_cast<double>(p.z) * inv_cell_)),
                };
            }

            double inv_cell_ = 1.0;
            float radius2_ = 0.0f;
            std::vector<Vec3> points_;
            std::unordered_map<CellKey, std::vector<uint32_t>, CellKeyHash> buckets_;
        };

        struct EligibleCamera {
            std::shared_ptr<core::Camera> cam;
            kernels::DepthAnchor anchor{};
            Vec3 center{};
            Vec3 forward{};
            uint64_t stream_key = 0;
            int photograph_uid = -1;
            int uid = -1;
        };

        struct LoadedViewGpu {
            core::Tensor depth;
            core::Tensor normal;
            core::Tensor rgb;
            core::Tensor mask;
            core::Tensor ray_state;
            DepthSeedViewGpu view{};
            bool valid = false;
        };

        [[nodiscard]] uint64_t physical_stream_key(const core::Camera& cam) noexcept {
            const uint64_t model = static_cast<uint64_t>(cam.camera_model_type());
            const uint64_t w = static_cast<uint64_t>(std::max(0, cam.camera_width()));
            const uint64_t h = static_cast<uint64_t>(std::max(0, cam.camera_height()));
            const uint64_t f_bin = static_cast<uint64_t>(std::llround(cam.focal_x()));
            return (model << 56) ^ (w << 36) ^ (h << 16) ^ (f_bin & 0xffffull);
        }

        [[nodiscard]] bool resolve_camera_anchor(
            core::Camera& cam,
            const DepthSeedInputs& inputs,
            kernels::DepthAnchor& out_anchor) {
            if (inputs.metric_depth_mode) {
                // Exclude integer-encoded depth maps in metric mode.
                if (cam.depth_prior_quantization_step() > 0.0f)
                    return false;
                out_anchor = {};
                out_anchor.valid = true;
                out_anchor.model = 1;
                out_anchor.scale = 1.0f;
                out_anchor.shift = 0.0f;
                out_anchor.floor = 0.0f;
                out_anchor.metric = true;
                return true;
            }
            if (!inputs.depth_anchors)
                return false;
            const auto it = inputs.depth_anchors->find(cam.uid());
            if (it == inputs.depth_anchors->end() || !it->second.valid)
                return false;
            out_anchor = it->second;
            return std::isfinite(out_anchor.scale) && std::isfinite(out_anchor.shift) &&
                   std::isfinite(out_anchor.floor) && std::fabs(out_anchor.scale) > 0.0f;
        }

        [[nodiscard]] bool compute_sfm_median_spacing_gpu(
            const core::Tensor& means_cuda,
            const cudaStream_t stream,
            float& out_spacing,
            std::string& out_error) {
            out_spacing = 0.0f;
            const size_t n = means_cuda.shape()[0];
            if (n < 2)
                return true;
            const uint32_t n_pts = static_cast<uint32_t>(n);
            const uint32_t n_samples = static_cast<uint32_t>(std::min<size_t>(n, 8192u));

            auto d_spacings = core::Tensor::zeros({n_samples}, core::Device::CUDA, core::DataType::Float32);
            d_spacings.set_stream(stream);
            if (!depth_seed_kernels::launch_sfm_sample_spacing(
                    means_cuda.ptr<float>(), n_pts, n_samples, d_spacings.ptr<float>(), stream)) {
                out_error = "launch_sfm_sample_spacing failed";
                return false;
            }
            std::vector<float> h_spacings(n_samples, 0.0f);
            if (cudaMemcpyAsync(h_spacings.data(), d_spacings.ptr<float>(),
                                n_samples * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                out_error = "CUDA readback failed in compute_sfm_median_spacing_gpu";
                return false;
            }

            std::vector<float> positive;
            positive.reserve(n_samples);
            for (const float v : h_spacings) {
                if (std::isfinite(v) && v > 0.0f)
                    positive.push_back(v);
            }
            if (positive.empty()) {
                out_error = "No finite positive neighbor spacing in SfM cloud";
                return false;
            }
            const size_t mid = positive.size() / 2u;
            std::nth_element(positive.begin(), positive.begin() + static_cast<ptrdiff_t>(mid), positive.end());
            float med = positive[mid];
            if ((positive.size() % 2u) == 0u && mid > 0u) {
                const float lo = *std::max_element(
                    positive.begin(), positive.begin() + static_cast<ptrdiff_t>(mid));
                med = 0.5f * (lo + med);
            }
            if (!std::isfinite(med) || !(med > 0.0f)) {
                out_error = "Non-positive median SfM spacing";
                return false;
            }
            out_spacing = med;
            return true;
        }

        [[nodiscard]] std::vector<size_t> select_stratified_references(
            const std::vector<std::vector<size_t>>& streams,
            const size_t max_refs) {
            std::vector<size_t> refs;
            if (max_refs == 0 || streams.empty())
                return refs;
            size_t total = 0;
            for (const auto& s : streams)
                total += s.size();
            if (total == 0)
                return refs;

            const size_t target = std::min(total, max_refs);
            refs.reserve(target);
            size_t remaining = target;
            size_t remaining_total = total;
            for (size_t si = 0; si < streams.size() && remaining > 0; ++si) {
                const auto& s = streams[si];
                if (s.empty())
                    continue;
                size_t quota = 0;
                if (si + 1 == streams.size()) {
                    quota = std::min(remaining, s.size());
                } else {
                    const double frac = static_cast<double>(s.size()) / static_cast<double>(remaining_total);
                    quota = std::max<size_t>(1u, static_cast<size_t>(std::llround(frac * static_cast<double>(remaining))));
                    quota = std::min({quota, s.size(), remaining});
                }
                for (size_t k = 0; k < quota; ++k) {
                    const size_t pos =
                        quota == 1 ? (s.size() / 2u)
                                   : ((k * (s.size() - 1u) + (quota - 1u) / 2u) / (quota - 1u));
                    refs.push_back(s[pos]);
                }
                remaining -= quota;
                remaining_total -= s.size();
            }
            return refs;
        }

        bool build_tsdf_camera_model(
            const core::Camera& camera,
            const int render_width,
            const int render_height,
            const CalibrationCorrection* calibration,
            tsdf_cam::TsdfCameraModel& out_model) {
            out_model = {};
            if (render_width <= 0 || render_height <= 0)
                return false;
            const auto [ifx, ify, icx, icy] = camera.get_intrinsics();
            const int base_w = camera.image_width();
            const int base_h = camera.image_height();
            if (base_w <= 0 || base_h <= 0 || !(ifx > 0.0f) || !(ify > 0.0f) ||
                !std::isfinite(ifx) || !std::isfinite(ify)) {
                return false;
            }
            const float sx = static_cast<float>(render_width) / static_cast<float>(base_w);
            const float sy = static_cast<float>(render_height) / static_cast<float>(base_h);
            out_model.width = render_width;
            out_model.height = render_height;
            out_model.native_width = base_w;
            out_model.native_height = base_h;
            out_model.fx = ifx * sx;
            out_model.fy = ify * sy;
            out_model.cx = icx * sx;
            out_model.cy = icy * sy;
            out_model.photo_uid = camera.photograph_uid() >= 0 ? camera.photograph_uid() : camera.uid();

            if (calibration != nullptr) {
                const int photo_slot = out_model.photo_uid;
                const int slot = calibration->slot_for(photo_slot);
                if (calibration->is_shared()) {
                    out_model.calib_residual_zero = calibration->shared_slot_is_zero(slot);
                } else {
                    const float disp =
                        calibration->loaded_max_displacement_px_for_photo(photo_slot, out_model.fx, out_model.fy);
                    out_model.calib_residual_zero = (disp <= 1e-6f);
                }
                if (!out_model.calib_residual_zero)
                    return false;
            } else {
                out_model.calib_residual_zero = true;
            }

            if (const auto lens_exp = resolve_fastgs_lens(camera); lens_exp.has_value()) {
                out_model.lens = *lens_exp;
                if (out_model.lens.kind != fast_lfs::rasterization::ProjectionKind::Pinhole) {
                    out_model.undistort = native_lens_params(camera, out_model.lens);
                    out_model.undistort.src_fx = out_model.fx;
                    out_model.undistort.src_fy = out_model.fy;
                    out_model.undistort.src_cx = out_model.cx;
                    out_model.undistort.src_cy = out_model.cy;
                    out_model.undistort.src_width = render_width;
                    out_model.undistort.src_height = render_height;
                }
            } else if (camera.camera_model_type() == core::CameraModelType::PINHOLE) {
                out_model.lens.kind = fast_lfs::rasterization::ProjectionKind::Pinhole;
            } else {
                return false;
            }

            const auto w2c_cpu = camera.world_view_transform().cpu().contiguous();
            const auto c_cpu = camera.cam_position().cpu().contiguous();
            if (!c_cpu.is_valid() || c_cpu.numel() < 3)
                return false;
            const float* C = c_cpu.ptr<float>();
            for (int i = 0; i < 3; ++i) {
                if (!std::isfinite(C[i]))
                    return false;
                out_model.cam_center[i] = C[i];
            }
            if (w2c_cpu.is_valid() && w2c_cpu.numel() >= 16) {
                const float* W = w2c_cpu.ptr<float>();
                for (int i = 0; i < 16; ++i) {
                    if (!std::isfinite(W[i]))
                        return false;
                    out_model.w2c[i] = W[i];
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        out_model.R_c2w[r * 3 + c] = W[c * 4 + r];
                    }
                }
            } else {
                const auto r_cpu = camera.R().cpu().contiguous();
                const auto t_cpu = camera.T().cpu().contiguous();
                if (!r_cpu.is_valid() || r_cpu.numel() < 9 || !t_cpu.is_valid() || t_cpu.numel() < 3)
                    return false;
                const float* R = r_cpu.ptr<float>();
                const float* T = t_cpu.ptr<float>();
                for (int i = 0; i < 9; ++i) {
                    if (!std::isfinite(R[i]))
                        return false;
                }
                for (int i = 0; i < 3; ++i) {
                    if (!std::isfinite(T[i]))
                        return false;
                }
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        out_model.w2c[r * 4 + c] = R[r * 3 + c];
                        out_model.R_c2w[r * 3 + c] = R[c * 3 + r];
                    }
                    out_model.w2c[r * 4 + 3] = T[r];
                }
                out_model.w2c[12] = out_model.w2c[13] = out_model.w2c[14] = 0.0f;
                out_model.w2c[15] = 1.0f;
            }

            if (camera.has_rolling_shutter()) {
                const auto ws = camera.world_view_transform_start().cpu().contiguous();
                const auto we = camera.world_view_transform_end().cpu().contiguous();
                if (!ws.is_valid() || ws.numel() < 16 || !we.is_valid() || we.numel() < 16)
                    return false;
                const float* sp = ws.ptr<float>();
                const float* ep = we.ptr<float>();
                for (int i = 0; i < 16; ++i) {
                    if (!std::isfinite(sp[i]) || !std::isfinite(ep[i]))
                        return false;
                    out_model.w2c_start[i] = sp[i];
                    out_model.w2c_end[i] = ep[i];
                }
                out_model.has_rolling_shutter = true;
                out_model.shutter_type = static_cast<int>(camera.shutter_type()) + 1;
            }
            out_model.valid = true;
            return true;
        }

        class BoundedViewCache {
        public:
            explicit BoundedViewCache(const DepthSeedInputs& inputs, const size_t capacity, const bool require_masks)
                : inputs_(inputs), capacity_(std::max<size_t>(3u, capacity)), require_masks_(require_masks) {}

            const LoadedViewGpu* get(const EligibleCamera& ec) {
                const auto it = map_.find(ec.uid);
                if (it != map_.end()) {
                    lru_.splice(lru_.begin(), lru_, it->second);
                    return it->second->second.valid ? &it->second->second : nullptr;
                }

                LoadedViewGpu loaded = load_view(ec);
                if (lru_.size() >= capacity_) {
                    const int evict_uid = lru_.back().first;
                    map_.erase(evict_uid);
                    lru_.pop_back();
                }
                lru_.emplace_front(ec.uid, std::move(loaded));
                map_[ec.uid] = lru_.begin();
                return lru_.front().second.valid ? &lru_.front().second : nullptr;
            }

        private:
            LoadedViewGpu load_view(const EligibleCamera& ec) const {
                LoadedViewGpu out{};
                auto& cam = *ec.cam;
                const int seed_max_w =
                    inputs_.dataset_max_width > 0
                        ? std::min(inputs_.dataset_max_width, inputs_.max_seed_long_side)
                        : inputs_.max_seed_long_side;
                const bool apply_undist = inputs_.apply_undistortion && cam.is_undistort_prepared();

                try {
                    out.depth = cam.read_depth_prior(inputs_.resize_factor, seed_max_w);
                    if (!out.depth.is_valid() || out.depth.ndim() != 2)
                        return out;
                    if (out.depth.device() != core::Device::CUDA)
                        out.depth = out.depth.to(core::Device::CUDA);
                    if (out.depth.dtype() != core::DataType::Float32)
                        out.depth = out.depth.to(core::DataType::Float32);
                    out.depth = out.depth.contiguous();

                    const int h = static_cast<int>(out.depth.shape()[0]);
                    const int w = static_cast<int>(out.depth.shape()[1]);
                    if (w <= 2 || h <= 2)
                        return out;

                    out.normal = cam.read_normal_prior(inputs_.resize_factor, seed_max_w,
                                                       inputs_.normal_decode, apply_undist);
                    if (!out.normal.is_valid() || out.normal.ndim() != 3 ||
                        out.normal.shape()[0] != 3 ||
                        static_cast<int>(out.normal.shape()[1]) != h ||
                        static_cast<int>(out.normal.shape()[2]) != w) {
                        return out;
                    }
                    if (out.normal.device() != core::Device::CUDA)
                        out.normal = out.normal.to(core::Device::CUDA);
                    if (out.normal.dtype() != core::DataType::Float32)
                        out.normal = out.normal.to(core::DataType::Float32);
                    out.normal = out.normal.contiguous();

                    out.rgb = cam.load_and_get_image(inputs_.resize_factor, seed_max_w,
                                                     /*output_uint8=*/false, /*update_dimensions=*/false);
                    if (!out.rgb.is_valid() || out.rgb.ndim() != 3 || out.rgb.shape()[0] != 3)
                        return out;
                    if (out.rgb.device() != core::Device::CUDA)
                        out.rgb = out.rgb.to(core::Device::CUDA);
                    if (out.rgb.dtype() != core::DataType::Float32)
                        out.rgb = out.rgb.to(core::DataType::Float32);
                    if (apply_undist) {
                        const auto scaled = core::prepare_undistort_params(
                            cam.undistort_params(),
                            static_cast<int>(out.rgb.shape()[2]),
                            static_cast<int>(out.rgb.shape()[1]),
                            inputs_.resize_factor,
                            seed_max_w);
                        out.rgb = core::undistort_image(out.rgb.contiguous(), scaled, nullptr);
                    }
                    if (static_cast<int>(out.rgb.shape()[1]) != h ||
                        static_cast<int>(out.rgb.shape()[2]) != w) {
                        return out;
                    }
                    out.rgb = out.rgb.contiguous();

                    // Fail CLOSED on missing or misaligned required masks (explicit or alpha-as-mask),
                    // using the same CacheLoader-bypassing decoder as depth-anchor calibration so
                    // same-size/same-mtime disk mask replacements never return stale pixels.
                    if (require_masks_) {
                        out.mask = loadFreshCameraMaskForPrior(
                            cam,
                            inputs_.resize_factor, seed_max_w,
                            inputs_.invert_masks, inputs_.mask_threshold,
                            inputs_.binarize_masks, apply_undist, inputs_.mask_sampling,
                            inputs_.use_alpha_as_mask);
                        if (!out.mask.is_valid())
                            return out;
                        if (out.mask.ndim() == 3 && out.mask.shape()[0] == 1)
                            out.mask = out.mask.squeeze(0);
                        if (out.mask.ndim() != 2 ||
                            static_cast<int>(out.mask.shape()[0]) != h ||
                            static_cast<int>(out.mask.shape()[1]) != w) {
                            return out;
                        }
                        if (out.mask.device() != core::Device::CUDA)
                            out.mask = out.mask.to(core::Device::CUDA);
                        if (out.mask.dtype() != core::DataType::Float32)
                            out.mask = out.mask.to(core::DataType::Float32);
                        out.mask = out.mask.contiguous();
                    }

                    tsdf_cam::TsdfCameraModel cam_model{};
                    if (!build_tsdf_camera_model(cam, w, h, inputs_.calibration, cam_model) ||
                        !cam_model.valid || !cam_model.calib_residual_zero) {
                        return out;
                    }

                    out.view.cam = cam_model;
                    out.view.depth = out.depth.ptr<float>();
                    out.view.normal = out.normal.ptr<float>();
                    out.view.rgb = out.rgb.ptr<float>();
                    out.view.mask = out.mask.is_valid() ? out.mask.ptr<float>() : nullptr;
                    out.view.width = w;
                    out.view.height = h;
                    out.view.anchor_model = ec.anchor.model;
                    out.view.anchor_scale = ec.anchor.scale;
                    out.view.anchor_shift = ec.anchor.shift;
                    out.view.anchor_floor = ec.anchor.floor;
                    out.view.use_optical_axis_depth =
                        cam.is_undistort_prepared()
                            ? !core::keeps_ray_distance(cam.undistort_params())
                            : (cam.camera_model_type() == core::CameraModelType::PINHOLE);
                    out.view.quantized_depth = cam.depth_prior_quantization_step() > 0.0f;
                    out.view.normal_was_world_space = inputs_.normal_decode.world_space;

                    if (const auto git = inputs_.aperture_guards.find(cam.camera_id());
                        git != inputs_.aperture_guards.end() && git->second.r_norm > 0.0f) {
                        const float min_side = static_cast<float>(std::min(w, h));
                        const float r_px = git->second.r_norm * min_side;
                        out.view.has_aperture_guard = true;
                        out.view.aperture_cx_px = git->second.cx_norm * static_cast<float>(w);
                        out.view.aperture_cy_px = git->second.cy_norm * static_cast<float>(h);
                        out.view.aperture_r2_px = r_px * r_px;
                    }

                    out.valid = true;
                    return out;
                } catch (const std::exception& e) {
                    LOG_WARN("DA3_SEED_INIT: skipping view '{}' due to load error: {}", cam.image_name(), e.what());
                    return LoadedViewGpu{};
                }
            }

            const DepthSeedInputs& inputs_;
            size_t capacity_ = 12;
            bool require_masks_ = false;
            std::list<std::pair<int, LoadedViewGpu>> lru_;
            std::unordered_map<int, std::list<std::pair<int, LoadedViewGpu>>::iterator> map_;
        };

        [[nodiscard]] uint32_t split_hash_u32(uint32_t x) noexcept {
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            return x;
        }

        struct ViewDepthCal {
            bool has_cal = false;
            float beta[13] = {0.0f};
            float sigma_rel = 0.03f;
            float mad_before = 0.0f;
            float mad_after = 0.0f;
        };

        void eval_depth_cal_basis(
            const float dx,
            const float dy,
            const float dz,
            const float d_aff,
            const float ref_length,
            double (&phi)[13]) {
            // Scale-invariant bounded log-depth coordinate (identical to device apply_depth_cal).
            const double rl = static_cast<double>(ref_length);
            const double d_norm = (rl > 0.0) ? std::clamp(static_cast<double>(d_aff) / rl, 0.05, 8.0) : 1.0;
            const double ld = std::clamp(std::log(d_norm), -2.5, 2.0);
            const double x = static_cast<double>(dx);
            const double y = static_cast<double>(dy);
            const double z = static_cast<double>(dz);
            phi[0] = 1.0;
            phi[1] = x;
            phi[2] = y;
            phi[3] = z;
            phi[4] = x * x - y * y;
            phi[5] = x * y;
            phi[6] = x * z;
            phi[7] = y * z;
            phi[8] = ld;
            phi[9] = ld * ld;
            phi[10] = x * ld;
            phi[11] = y * ld;
            phi[12] = z * ld;
        }

        bool solve_spd_13x13(const double A[13][13], const double b[13], double (&x)[13]) {
            double L[13][13] = {};
            for (int i = 0; i < 13; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double sum = A[i][j];
                    for (int k = 0; k < j; ++k)
                        sum -= L[i][k] * L[j][k];
                    if (i == j) {
                        if (!(sum > 1.0e-12) || !std::isfinite(sum))
                            return false;
                        L[i][j] = std::sqrt(sum);
                    } else {
                        L[i][j] = sum / L[j][j];
                    }
                }
            }
            double y[13] = {};
            for (int i = 0; i < 13; ++i) {
                double sum = b[i];
                for (int k = 0; k < i; ++k)
                    sum -= L[i][k] * y[k];
                y[i] = sum / L[i][i];
            }
            for (int i = 12; i >= 0; --i) {
                double sum = y[i];
                for (int k = i + 1; k < 13; ++k)
                    sum -= L[k][i] * x[k];
                x[i] = sum / L[i][i];
                if (!std::isfinite(x[i]))
                    return false;
            }
            return true;
        }

        ViewDepthCal fit_smooth_depth_cal_13dof(
            const std::vector<tsdf_kernels::TsdfDepthCalSample>& samples,
            const float ref_length) {
            ViewDepthCal out{};
            if (!std::isfinite(ref_length) || !(ref_length > 0.0f))
                return out;
            const float min_d = 0.05f * ref_length;
            std::vector<size_t> fit_idx, val_idx;
            fit_idx.reserve(samples.size());
            val_idx.reserve(samples.size() / 4u + 1u);
            for (size_t i = 0; i < samples.size(); ++i) {
                const auto& s = samples[i];
                if (!std::isfinite(s.dx) || !std::isfinite(s.dy) || !std::isfinite(s.dz) ||
                    !(s.d_aff > min_d) || !(s.d_sfm > min_d)) {
                    continue;
                }
                // Deterministic point-ID holdout prevents the same 3D SfM point switching folds across cameras.
                if ((split_hash_u32(s.point_id) % 5u) == 0u)
                    val_idx.push_back(i);
                else
                    fit_idx.push_back(i);
            }
            if (fit_idx.size() < 40u || val_idx.size() < 10u)
                return out;

            std::vector<double> val_abs_before;
            val_abs_before.reserve(val_idx.size());
            for (const size_t idx : val_idx) {
                const auto& s = samples[idx];
                val_abs_before.push_back(std::abs(std::log(static_cast<double>(s.d_sfm) /
                                                           static_cast<double>(s.d_aff))));
            }
            auto median_of = [](std::vector<double>& v) -> double {
                if (v.empty())
                    return 0.0;
                const size_t m = v.size() / 2u;
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(m), v.end());
                return v[m];
            };
            const double mad_before = median_of(val_abs_before);
            out.mad_before = static_cast<float>(mad_before);
            out.mad_after = out.mad_before;
            out.sigma_rel = std::clamp(static_cast<float>(1.4826 * mad_before), 0.015f, 0.25f);

            std::vector<double> y_fit(fit_idx.size(), 0.0);
            std::vector<double> w_fit(fit_idx.size(), 1.0);
            for (size_t k = 0; k < fit_idx.size(); ++k) {
                const auto& s = samples[fit_idx[k]];
                y_fit[k] = std::log(static_cast<double>(s.d_sfm) / static_cast<double>(s.d_aff));
            }

            double beta[13] = {};
            std::vector<double> abs_res(fit_idx.size(), 0.0);
            constexpr double kRidgeNonConst = 10.0;
            for (int iter = 0; iter < 6; ++iter) {
                double A[13][13] = {};
                double rhs[13] = {};
                A[0][0] = 1.0;
                for (int p = 1; p < 13; ++p)
                    A[p][p] = kRidgeNonConst;
                for (size_t k = 0; k < fit_idx.size(); ++k) {
                    const auto& s = samples[fit_idx[k]];
                    double phi[13];
                    eval_depth_cal_basis(s.dx, s.dy, s.dz, s.d_aff, ref_length, phi);
                    const double wk = w_fit[k];
                    const double yk = y_fit[k];
                    for (int r = 0; r < 13; ++r) {
                        const double wr = wk * phi[r];
                        rhs[r] += wr * yk;
                        for (int c = r; c < 13; ++c)
                            A[r][c] += wr * phi[c];
                    }
                }
                for (int r = 0; r < 13; ++r)
                    for (int c = 0; c < r; ++c)
                        A[r][c] = A[c][r];
                if (!solve_spd_13x13(A, rhs, beta))
                    return out;

                for (size_t k = 0; k < fit_idx.size(); ++k) {
                    const auto& s = samples[fit_idx[k]];
                    double phi[13];
                    eval_depth_cal_basis(s.dx, s.dy, s.dz, s.d_aff, ref_length, phi);
                    double pred = 0.0;
                    for (int p = 0; p < 13; ++p)
                        pred += phi[p] * beta[p];
                    abs_res[k] = std::abs(y_fit[k] - pred);
                }
                std::vector<double> tmp = abs_res;
                const double scale = std::max(1.4826 * median_of(tmp), 0.015);
                const double huber_c = 1.345 * scale;
                for (size_t k = 0; k < fit_idx.size(); ++k) {
                    const double u = abs_res[k] / huber_c;
                    w_fit[k] = (u <= 1.0) ? 1.0 : (1.0 / u);
                }
            }

            // Strictly cross-validate on held-out SfM observations: accept ONLY if held-out MAD improves!
            std::vector<double> val_abs_after;
            val_abs_after.reserve(val_idx.size());
            for (const size_t idx : val_idx) {
                const auto& s = samples[idx];
                double phi[13];
                eval_depth_cal_basis(s.dx, s.dy, s.dz, s.d_aff, ref_length, phi);
                double f = 0.0;
                for (int p = 0; p < 13; ++p)
                    f += phi[p] * beta[p];
                f = std::clamp(f, -0.35, 0.35);
                const double d_cal = static_cast<double>(s.d_aff) * std::exp(f);
                val_abs_after.push_back(std::abs(std::log(static_cast<double>(s.d_sfm) / d_cal)));
            }
            const double mad_after = median_of(val_abs_after);
            if (std::isfinite(mad_after) && mad_after < mad_before) {
                out.has_cal = true;
                for (int p = 0; p < 13; ++p)
                    out.beta[p] = static_cast<float>(beta[p]);
                out.mad_after = static_cast<float>(mad_after);
                out.sigma_rel = std::clamp(static_cast<float>(1.4826 * mad_after), 0.015f, 0.25f);
            }
            return out;
        }

        [[nodiscard]] uint64_t pack_host_block_key(const int32_t bx, const int32_t by, const int32_t bz) noexcept {
            constexpr int64_t kBias = 1ll << 20;
            constexpr uint64_t kMask = (1ull << 21) - 1ull;
            const uint64_t ux = static_cast<uint64_t>(static_cast<int64_t>(bx) + kBias) & kMask;
            const uint64_t uy = static_cast<uint64_t>(static_cast<int64_t>(by) + kBias) & kMask;
            const uint64_t uz = static_cast<uint64_t>(static_cast<int64_t>(bz) + kBias) & kMask;
            return (1ull << 63) | ux | (uy << 21) | (uz << 42);
        }

        // Sparse 8x8x8 GPU block-hash volumetric TSDF fusion:
        //   - VRAM-independent deterministic voxel pitch v = h with key-only discovery + canonical halo tiling
        //   - Deterministic Pass-0 fixed-point SfM/surface-seed anchoring
        //   - Cross-validated smooth 13-DOF camera-space depth residual calibration (race-free, point-ID split)
        //   - Verified open-sky infinity observations via BackgroundSH + DA3 provenance
        //   - Trusted front-surface SfM occlusion + symmetric visibility S >= 3 && I >= 3 && S > F
        bool run_volumetric_tsdf_fusion(
            const core::Tensor& sfm_means_cuda,
            const float* const sfm_means_cpu,
            const size_t ref_n,
            const std::vector<EligibleCamera>& eligible,
            const std::vector<std::vector<size_t>>& streams,
            const DepthSeedInputs& inputs,
            const float h,
            const bool have_sfm_hull,
            const float hull_min_x, const float hull_max_x,
            const float hull_min_y, const float hull_max_y,
            const float hull_min_z, const float hull_max_z,
            const Vec3& hull_center,
            const float hull_max_r2,
            const SpatialOccupancyGrid& sfm_grid,
            const cudaStream_t stream,
            std::vector<DepthSeedCandidate>& out_gap_candidates,
            float& out_voxel_spacing,
            std::string& out_error) {
            const auto t0 = std::chrono::steady_clock::now();

            const bool sky_path_active =
                inputs.skybox != nullptr &&
                inputs.skybox->has_sky_prior() &&
                !inputs.skybox->is_closed_black() &&
                !inputs.skybox->is_sfm_enclosed();

            // Freeze voxel pitch strictly from scene geometry (VRAM-independent).
            const float v = h;
            const float trunc_dist = 2.0f * v;
            const float min_valid_depth = 1.0e-4f * h;
            const float mask_valid_threshold =
                (inputs.mask_mode == core::param::MaskMode::SegmentAndIgnore) ? 0.75f : 0.5f;

            // Similarity-invariant reference depth length L_ref for calibration log-depth basis.
            float cal_ref_length = 100.0f * h;
            if (!eligible.empty()) {
                std::vector<float> cam_r;
                cam_r.reserve(eligible.size());
                for (const auto& ec : eligible) {
                    const float r = std::sqrt(dist2(ec.center, hull_center));
                    if (std::isfinite(r) && r > min_valid_depth)
                        cam_r.push_back(r);
                }
                if (!cam_r.empty()) {
                    const size_t mid = cam_r.size() / 2u;
                    std::nth_element(cam_r.begin(), cam_r.begin() + static_cast<std::ptrdiff_t>(mid), cam_r.end());
                    cal_ref_length = std::max(cam_r[mid] * 0.25f, 10.0f * h);
                }
            }

            constexpr size_t max_int_views = 256u;

            // Compute SfM kNN normals, planarity, and clamped local spacing once on GPU.
            core::Tensor sfm_normals_gpu;
            core::Tensor sfm_planarity_gpu;
            core::Tensor sfm_dist_gpu;
            core::Tensor sfm_spacing_clamped_gpu;
            if (ref_n >= 3u) {
                const core::CUDAStreamGuard guard(stream);
                // Normalize SfM coordinates by voxel pitch h before kNN PCA & distance queries so
                // internal fixed thresholds inside estimate_knn_normals/mean_knn_distances are
                // strictly scale-equivariant across arbitrary scene scales.
                auto sfm_means_unit = (sfm_means_cuda * (1.0f / h)).contiguous();
                sfm_normals_gpu = core::Tensor::empty({ref_n, 3u}, core::Device::CUDA, core::DataType::Float32);
                sfm_planarity_gpu = core::Tensor::empty({ref_n}, core::Device::CUDA, core::DataType::Float32);
                sfm_dist_gpu = core::Tensor::empty({ref_n}, core::Device::CUDA, core::DataType::Float32);
                sfm_normals_gpu.set_stream(stream);
                sfm_planarity_gpu.set_stream(stream);
                sfm_dist_gpu.set_stream(stream);
                core::cuda::estimate_knn_normals(sfm_means_unit, sfm_normals_gpu, &sfm_planarity_gpu);
                core::cuda::mean_knn_distances(sfm_means_unit, sfm_dist_gpu);
            }
            std::vector<float> sfm_norm_oriented;
            std::vector<float> sfm_spacing_clamped;
            core::Tensor sfm_plan_cpu_t, sfm_dist_cpu_t;
            const float* spp = nullptr;
            const float* sdp = nullptr;
            if (ref_n >= 3u) {
                auto sn_cpu = sfm_normals_gpu.to(core::Device::CPU).contiguous();
                sfm_plan_cpu_t = sfm_planarity_gpu.to(core::Device::CPU).contiguous();
                sfm_dist_cpu_t = sfm_dist_gpu.to(core::Device::CPU).contiguous();
                const float* snp = sn_cpu.ptr<float>();
                spp = sfm_plan_cpu_t.ptr<float>();
                sdp = sfm_dist_cpu_t.ptr<float>();

                std::vector<Vec3> cam_centers;
                cam_centers.reserve(std::min<size_t>(eligible.size(), 256u));
                const size_t c_stride = std::max<size_t>(1u, eligible.size() / 256u);
                for (size_t i = 0; i < eligible.size(); i += c_stride)
                    cam_centers.push_back(eligible[i].center);

                sfm_norm_oriented.assign(ref_n * 3u, 0.0f);
                sfm_spacing_clamped.assign(ref_n, h);
                for (size_t i = 0; i < ref_n; ++i) {
                    const float raw_d = (sdp != nullptr && std::isfinite(sdp[i]) && sdp[i] > 0.0f) ? (sdp[i] * h) : h;
                    sfm_spacing_clamped[i] = std::clamp(raw_d, 0.5f * h, 4.0f * h);
                    float nx = snp[i * 3u + 0u];
                    float ny = snp[i * 3u + 1u];
                    float nz = snp[i * 3u + 2u];
                    const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (!std::isfinite(nlen) || !(nlen > 0.5f))
                        continue;
                    nx /= nlen;
                    ny /= nlen;
                    nz /= nlen;
                    if (!cam_centers.empty()) {
                        const Vec3 p{sfm_means_cpu[i * 3u + 0u], sfm_means_cpu[i * 3u + 1u], sfm_means_cpu[i * 3u + 2u]};
                        float best_d2 = std::numeric_limits<float>::max();
                        Vec3 best_c = cam_centers[0];
                        for (const auto& cc : cam_centers) {
                            const float d2 = dist2(p, cc);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_c = cc;
                            }
                        }
                        if (((best_c.x - p.x) * nx + (best_c.y - p.y) * ny + (best_c.z - p.z) * nz) < 0.0f) {
                            nx = -nx;
                            ny = -ny;
                            nz = -nz;
                        }
                    }
                    sfm_norm_oriented[i * 3u + 0u] = nx;
                    sfm_norm_oriented[i * 3u + 1u] = ny;
                    sfm_norm_oriented[i * 3u + 2u] = nz;
                }
                const core::CUDAStreamGuard guard(stream);
                sfm_normals_gpu = core::Tensor::from_vector(sfm_norm_oriented, {ref_n, 3u}, core::Device::CUDA);
                sfm_spacing_clamped_gpu = core::Tensor::from_vector(sfm_spacing_clamped, {ref_n}, core::Device::CUDA);
            }

            bool any_cam_has_mask = false;
            if (inputs.mask_mode != core::param::MaskMode::None) {
                for (const auto& cam : inputs.train_cameras) {
                    if (cam && (cam->has_mask() || !cam->all_mask_paths().empty() ||
                                (inputs.use_alpha_as_mask && cam->has_alpha()))) {
                        any_cam_has_mask = true;
                        break;
                    }
                }
            }
            BoundedViewCache cache(inputs, /*capacity=*/8u, any_cam_has_mask);

            // Deterministic, race-free smooth 13-DOF camera-space depth calibration scratch.
            constexpr uint32_t kCalZbufPixels = 512u * 512u;
            constexpr uint32_t kMaxCalSamples = 8192u;
            const size_t cal_pt_blocks = (ref_n + 255u) / 256u;
            CudaBuffer<uint32_t> d_cal_zbuf;
            CudaBuffer<uint8_t> d_cal_valid;
            CudaBuffer<uint32_t> d_cal_block_counts;
            CudaBuffer<tsdf_kernels::TsdfDepthCalSample> d_cal_samples;
            CudaBuffer<uint32_t> d_cal_count;
            const bool can_calibrate_depth =
                (ref_n >= 64u) &&
                d_cal_zbuf.alloc(kCalZbufPixels) &&
                d_cal_valid.alloc(ref_n) &&
                d_cal_block_counts.alloc(std::max<size_t>(cal_pt_blocks, 1u)) &&
                d_cal_samples.alloc(kMaxCalSamples) &&
                d_cal_count.alloc(1u);

            // Reusable per-view front-surface hit buffer and sky mask tensors.
            CudaBuffer<uint64_t> d_front_hits;
            size_t front_hits_cap = 0u;
            CudaBuffer<tsdf_kernels::TsdfRayStateCounts> d_ray_counts;
            if (d_ray_counts.alloc(1u))
                (void)cudaMemsetAsync(d_ray_counts.get(), 0, sizeof(tsdf_kernels::TsdfRayStateCounts), stream);
            core::Tensor sky_fg_seal, sky_fg_bwd, sky_seal_depth;
            std::unordered_map<uint64_t, std::vector<uint8_t>> ray_state_host_cache;

            auto ensure_front_hits = [&](const LoadedViewGpu& lv) -> bool {
                const size_t npix = static_cast<size_t>(lv.view.width) * static_cast<size_t>(lv.view.height);
                if (npix > front_hits_cap) {
                    if (!d_front_hits.alloc(npix))
                        return false;
                    front_hits_cap = npix;
                }
                return tsdf_kernels::launch_tsdf_render_front_surface(
                    lv.view,
                    ref_n >= 3u ? sfm_means_cuda.ptr<float>() : nullptr,
                    sfm_normals_gpu.is_valid() ? sfm_normals_gpu.ptr<float>() : nullptr,
                    sfm_spacing_clamped_gpu.is_valid() ? sfm_spacing_clamped_gpu.ptr<float>() : nullptr,
                    sfm_planarity_gpu.is_valid() ? sfm_planarity_gpu.ptr<float>() : nullptr,
                    static_cast<uint32_t>(ref_n),
                    0.35f,
                    min_valid_depth,
                    d_front_hits.get(),
                    stream);
            };

            auto attach_view_ray_state = [&](const EligibleCamera& ec, LoadedViewGpu& lv, const bool front_rendered) -> bool {
                if (!sky_path_active) {
                    lv.view.ray_state = nullptr;
                    return true;
                }
                const int photo_uid = ec.cam->uid();
                const size_t h_v = static_cast<size_t>(lv.view.height);
                const size_t w_v = static_cast<size_t>(lv.view.width);
                const size_t npix = h_v * w_v;
                // Cache keyed by (photo_uid, width, height) so resolution mismatches never collide.
                const uint64_t cache_key =
                    (static_cast<uint64_t>(static_cast<uint32_t>(photo_uid)) << 32) |
                    ((static_cast<uint64_t>(w_v & 0xffffu)) << 16) |
                    static_cast<uint64_t>(h_v & 0xffffu);
                auto it = ray_state_host_cache.find(cache_key);
                if (it != ray_state_host_cache.end() && it->second.size() == npix) {
                    if (!lv.ray_state.is_valid() || lv.ray_state.numel() != npix) {
                        const core::CUDAStreamGuard guard(stream);
                        lv.ray_state = core::Tensor::empty({h_v, w_v}, core::Device::CUDA, core::DataType::UInt8);
                        lv.ray_state.set_stream(stream);
                    }
                    if (cudaMemcpyAsync(lv.ray_state.ptr<uint8_t>(), it->second.data(),
                                        npix * sizeof(uint8_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        return false;
                    }
                    lv.view.ray_state = lv.ray_state.ptr<uint8_t>();
                    return true;
                }

                // Compute verified open-sky & foreground labels ONCE per view using LichtFeld Studio's
                // unified multi-view parallax + SfM geometry + topological flood pipeline.
                bool have_front = front_rendered;
                if (!have_front && ref_n >= 3u) {
                    if (!ensure_front_hits(lv))
                        return false;
                    have_front = true;
                }
                const core::CUDAStreamGuard guard(stream);
                core::Tensor sky_valid_u8;
                if (lv.mask.is_valid()) {
                    sky_valid_u8 = lv.mask.ge(mask_valid_threshold).to(core::DataType::UInt8).contiguous();
                }
                const bool sky_ok = inputs.skybox->build_sfm_sky_masks(
                    *ec.cam, lv.rgb, sky_fg_seal, sky_fg_bwd, sky_seal_depth, sky_valid_u8);
                // Fail closed when active open-sky labels cannot be produced.
                if (!sky_ok ||
                    !sky_fg_bwd.is_valid() || sky_fg_bwd.device() != core::Device::CUDA ||
                    sky_fg_bwd.dtype() != core::DataType::UInt8 ||
                    sky_fg_bwd.shape() != core::TensorShape{h_v, w_v} ||
                    !sky_seal_depth.is_valid() || sky_seal_depth.device() != core::Device::CUDA ||
                    sky_seal_depth.dtype() != core::DataType::Float32 ||
                    sky_seal_depth.shape() != core::TensorShape{h_v, w_v}) {
                    return false;
                }
                if (!sky_fg_bwd.is_contiguous())
                    sky_fg_bwd = sky_fg_bwd.contiguous();
                if (!sky_seal_depth.is_contiguous())
                    sky_seal_depth = sky_seal_depth.contiguous();
                sky_fg_bwd.sync_to_stream(stream);
                sky_seal_depth.sync_to_stream(stream);
                if (!lv.ray_state.is_valid() || lv.ray_state.numel() != npix) {
                    lv.ray_state = core::Tensor::empty({h_v, w_v}, core::Device::CUDA, core::DataType::UInt8);
                    lv.ray_state.set_stream(stream);
                }
                if (!tsdf_kernels::launch_tsdf_classify_ray_states(
                        lv.view,
                        sky_fg_bwd.ptr<uint8_t>(),
                        have_front ? d_front_hits.get() : nullptr,
                        mask_valid_threshold,
                        min_valid_depth,
                        lv.ray_state.ptr<uint8_t>(),
                        stream,
                        sky_seal_depth.ptr<float>(),
                        /*sky_path_active=*/true,
                        d_ray_counts.get())) {
                    return false;
                }
                std::vector<uint8_t> host_rs(npix);
                if (cudaMemcpyAsync(host_rs.data(), lv.ray_state.ptr<uint8_t>(),
                                    npix * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    return false;
                }
                ray_state_host_cache.emplace(cache_key, std::move(host_rs));
                lv.view.ray_state = lv.ray_state.ptr<uint8_t>();
                return true;
            };

            std::unordered_map<int, ViewDepthCal> depth_cal_cache;
            std::vector<tsdf_kernels::TsdfDepthCalSample> h_cal_samples;
            std::vector<float> cal_mad_before_all, cal_mad_after_all;
            size_t cal_views_improved = 0u;
            auto attach_view_depth_cal = [&](const EligibleCamera& ec, LoadedViewGpu& lv) {
                lv.view.depth_cal_ref_length = cal_ref_length;
                if (!can_calibrate_depth)
                    return;
                const int photo_uid = ec.cam->uid();
                auto it = depth_cal_cache.find(photo_uid);
                if (it == depth_cal_cache.end()) {
                    ViewDepthCal vc{};
                    lv.view.has_depth_cal = false;
                    if (tsdf_kernels::launch_tsdf_sample_sfm_residuals(
                            lv.view,
                            sfm_means_cuda.ptr<float>(),
                            sfm_normals_gpu.is_valid() ? sfm_normals_gpu.ptr<float>() : nullptr,
                            static_cast<uint32_t>(ref_n),
                            static_cast<uint32_t>(photo_uid),
                            mask_valid_threshold,
                            min_valid_depth,
                            d_cal_zbuf.get(),
                            d_cal_valid.get(),
                            d_cal_block_counts.get(),
                            d_cal_samples.get(),
                            d_cal_count.get(),
                            kMaxCalSamples,
                            stream)) {
                        uint32_t h_cnt = 0u;
                        if (cudaMemcpyAsync(&h_cnt, d_cal_count.get(), sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                            cudaStreamSynchronize(stream) == cudaSuccess) {
                            const uint32_t n_take = std::min(h_cnt, kMaxCalSamples);
                            if (n_take >= 50u) {
                                h_cal_samples.resize(n_take);
                                if (cudaMemcpyAsync(h_cal_samples.data(), d_cal_samples.get(),
                                                    static_cast<size_t>(n_take) *
                                                        sizeof(tsdf_kernels::TsdfDepthCalSample),
                                                    cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                                    cudaStreamSynchronize(stream) == cudaSuccess) {
                                    vc = fit_smooth_depth_cal_13dof(h_cal_samples, cal_ref_length);
                                    if (vc.mad_before > 0.0f) {
                                        cal_mad_before_all.push_back(vc.mad_before);
                                        cal_mad_after_all.push_back(vc.mad_after);
                                        if (vc.has_cal)
                                            ++cal_views_improved;
                                    }
                                }
                            }
                        }
                    }
                    it = depth_cal_cache.emplace(photo_uid, vc).first;
                }
                const ViewDepthCal& vc = it->second;
                lv.view.has_depth_cal = vc.has_cal;
                std::copy_n(vc.beta, 13, lv.view.depth_cal_beta);
                lv.view.depth_cal_sigma_rel = vc.sigma_rel;
            };

            // Strictly disjoint even (integration) and odd (validation) camera partitions.
            std::vector<std::vector<size_t>> integ_streams, val_streams;
            size_t val_total = 0;
            for (const auto& s : streams) {
                std::vector<size_t> ev, od;
                ev.reserve((s.size() + 1u) / 2u);
                od.reserve(s.size() / 2u);
                for (size_t i = 0; i < s.size(); ++i) {
                    if ((i & 1u) == 0u)
                        ev.push_back(s[i]);
                    else
                        od.push_back(s[i]);
                }
                if (!ev.empty())
                    integ_streams.push_back(std::move(ev));
                if (!od.empty()) {
                    val_total += od.size();
                    val_streams.push_back(std::move(od));
                }
            }
            // Fallback for heterogeneous-focal rigs (e.g. singleton streams): alternate globally
            // so distinct-focal cameras still form disjoint integration and validation sets.
            if (val_total < 3u && eligible.size() >= 6u) {
                integ_streams.clear();
                val_streams.clear();
                std::vector<size_t> ev, od;
                ev.reserve((eligible.size() + 1u) / 2u);
                od.reserve(eligible.size() / 2u);
                for (size_t i = 0; i < eligible.size(); ++i) {
                    if ((i & 1u) == 0u)
                        ev.push_back(i);
                    else
                        od.push_back(i);
                }
                integ_streams.push_back(std::move(ev));
                val_streams.push_back(std::move(od));
            }
            if (val_streams.empty()) {
                out_error = "PHOTO_TSDF requires disjoint integration and validation photographs";
                return false;
            }
            const auto integ_indices = select_stratified_references(integ_streams, max_int_views);
            const auto val_indices = select_stratified_references(val_streams, max_int_views);

            // Step A: Key-only exact block discovery at deterministic pitch v = h (~192 MiB scratch, ZERO voxel blocks!).
            constexpr uint32_t kDiscCap = 4194304u;
            constexpr uint32_t kDiscTable = 8388608u;
            CudaBuffer<tsdf_kernels::TsdfHashEntry> d_disc_table;
            CudaBuffer<tsdf_kernels::TsdfBlockCoord> d_disc_coords;
            CudaBuffer<uint32_t> d_disc_count;
            CudaBuffer<uint32_t> d_disc_overflow;
            if (!d_disc_table.alloc(kDiscTable) ||
                !d_disc_coords.alloc(kDiscCap) ||
                !d_disc_count.alloc(1u) ||
                !d_disc_overflow.alloc(1u)) {
                out_error = "CUDA allocation failed for TSDF key-only discovery table";
                return false;
            }
            tsdf_kernels::TsdfGridDevice disc_grid{};
            disc_grid.table = d_disc_table.get();
            disc_grid.blocks = nullptr;
            disc_grid.block_coords = d_disc_coords.get();
            disc_grid.block_count = d_disc_count.get();
            disc_grid.overflow = d_disc_overflow.get();
            disc_grid.table_mask = kDiscTable - 1u;
            disc_grid.block_capacity = kDiscCap;
            disc_grid.origin_x = hull_center.x;
            disc_grid.origin_y = hull_center.y;
            disc_grid.origin_z = hull_center.z;
            disc_grid.voxel_size = v;
            disc_grid.inv_voxel_size = 1.0f / v;
            disc_grid.trunc_dist = trunc_dist;
            disc_grid.has_hull = have_sfm_hull;
            disc_grid.hull_min_x = hull_min_x;
            disc_grid.hull_max_x = hull_max_x;
            disc_grid.hull_min_y = hull_min_y;
            disc_grid.hull_max_y = hull_max_y;
            disc_grid.hull_min_z = hull_min_z;
            disc_grid.hull_max_z = hull_max_z;
            disc_grid.hull_cx = hull_center.x;
            disc_grid.hull_cy = hull_center.y;
            disc_grid.hull_cz = hull_center.z;
            disc_grid.hull_max_r2 = hull_max_r2;

            if (!tsdf_kernels::launch_tsdf_init_key_table(
                    d_disc_table.get(), kDiscTable, d_disc_count.get(), d_disc_overflow.get(), stream)) {
                out_error = "launch_tsdf_init_key_table failed";
                return false;
            }
            if (ref_n >= 3u) {
                if (!tsdf_kernels::launch_tsdf_discover_sfm_blocks(
                        disc_grid, sfm_means_cuda.ptr<float>(), sfm_normals_gpu.ptr<float>(),
                        sfm_planarity_gpu.ptr<float>(), static_cast<uint32_t>(ref_n), 0.35f, stream)) {
                    out_error = "launch_tsdf_discover_sfm_blocks failed";
                    return false;
                }
            }
            size_t integrated_views = 0;
            for (const size_t vi : integ_indices) {
                LoadedViewGpu* lv = const_cast<LoadedViewGpu*>(cache.get(eligible[vi]));
                if (!lv || !lv->valid)
                    continue;
                if (!attach_view_ray_state(eligible[vi], *lv, /*front_rendered=*/false)) {
                    out_error = "attach_view_ray_state failed during discovery";
                    return false;
                }
                attach_view_depth_cal(eligible[vi], *lv);
                if (!tsdf_kernels::launch_tsdf_discover_view_blocks(
                        disc_grid, lv->view, mask_valid_threshold, min_valid_depth, stream)) {
                    out_error = "launch_tsdf_discover_view_blocks failed";
                    return false;
                }
                ++integrated_views;
            }
            if (integrated_views < 3u) {
                out_error = std::format("PHOTO_TSDF integrated only {} views (< 3 required)", integrated_views);
                return false;
            }
            uint32_t h_total_blocks = 0u, h_disc_ovf = 0u;
            if (cudaMemcpyAsync(&h_total_blocks, d_disc_count.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaMemcpyAsync(&h_disc_ovf, d_disc_overflow.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                out_error = "Failed reading TSDF discovery block counts";
                return false;
            }
            if (h_disc_ovf > 0u || h_total_blocks > kDiscCap) {
                out_error = std::format(
                    "PHOTO_TSDF key discovery overflow (ovf={}, blocks={}/{}, v={:.4f}m)",
                    h_disc_ovf, h_total_blocks, kDiscCap, v);
                return false;
            }

            std::vector<tsdf_kernels::TsdfBlockCoord> h_all_blocks(h_total_blocks);
            if (h_total_blocks > 0u) {
                if (cudaMemcpyAsync(h_all_blocks.data(), d_disc_coords.get(),
                                    static_cast<size_t>(h_total_blocks) * sizeof(tsdf_kernels::TsdfBlockCoord),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    out_error = "Failed reading discovered TSDF block coordinates";
                    return false;
                }
            }
            d_disc_table.reset();
            d_disc_coords.reset();
            d_disc_count.reset();
            d_disc_overflow.reset();

            // Canonical host sort guarantees bit-identical block order independent of GPU warp scheduling!
            std::sort(h_all_blocks.begin(), h_all_blocks.end(),
                      [](const tsdf_kernels::TsdfBlockCoord& a, const tsdf_kernels::TsdfBlockCoord& b) {
                          if (a.bx != b.bx)
                              return a.bx < b.bx;
                          if (a.by != b.by)
                              return a.by < b.by;
                          return a.bz < b.bz;
                      });
            std::unordered_set<uint64_t> all_block_keys;
            all_block_keys.reserve(h_all_blocks.size() * 2u + 1u);
            for (const auto& bc : h_all_blocks)
                all_block_keys.insert(pack_host_block_key(bc.bx, bc.by, bc.bz));

            // Step B: VRAM-independent tiled Pass 0 + Pass 1 + Pass 2 with exact 1-block halo!
            // Live free VRAM determines ONLY tile count; extracted crossings are 100% bit-identical.
            size_t free_vram = 0, total_vram = 0;
            uint32_t max_tile_blocks = 262144u;
            if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > (1ull << 30)) {
                const size_t tile_budget = std::clamp<size_t>(
                    static_cast<size_t>(0.42 * static_cast<double>(free_vram)),
                    512ull << 20, 9ull << 30);
                // Peak per-block memory during Pass-0 anchor stamping = TsdfBlock (8 KiB) + TsdfAnchorFixedVoxel*512 (12 KiB) + overhead.
                const size_t bytes_per_block =
                    sizeof(tsdf_kernels::TsdfBlock) +
                    static_cast<size_t>(tsdf_kernels::kBlockVoxels) * sizeof(tsdf_kernels::TsdfAnchorFixedVoxel) +
                    64u;
                max_tile_blocks = static_cast<uint32_t>(std::clamp<size_t>(tile_budget / bytes_per_block, 16384u, 524288u));
            }

            std::vector<tsdf_kernels::TsdfCrossing> h_all_crossings;
            size_t num_tiles = 0u;
            size_t cursor = 0u;
            while (cursor < h_all_blocks.size()) {
                // Choose contiguous owned slice [cursor, owned_end) such that owned + 1-block halo <= max_tile_blocks.
                size_t owned_target = std::min<size_t>(
                    h_all_blocks.size() - cursor,
                    (h_all_blocks.size() <= max_tile_blocks) ? h_all_blocks.size()
                                                             : std::max<size_t>(1024u, (max_tile_blocks * 3u) / 4u));
                std::vector<tsdf_kernels::TsdfBlockCoord> tile_coords;
                size_t owned_n = 0u;
                while (true) {
                    const size_t end_i = cursor + owned_target;
                    std::unordered_set<uint64_t> owned_keys;
                    owned_keys.reserve(owned_target * 2u + 1u);
                    for (size_t k = cursor; k < end_i; ++k)
                        owned_keys.insert(pack_host_block_key(h_all_blocks[k].bx, h_all_blocks[k].by, h_all_blocks[k].bz));
                    std::unordered_set<uint64_t> halo_keys;
                    std::vector<tsdf_kernels::TsdfBlockCoord> halo_coords;
                    for (size_t k = cursor; k < end_i; ++k) {
                        const auto& bc = h_all_blocks[k];
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            for (int32_t dy = -1; dy <= 1; ++dy) {
                                for (int32_t dx = -1; dx <= 1; ++dx) {
                                    if (dx == 0 && dy == 0 && dz == 0)
                                        continue;
                                    const uint64_t nk = pack_host_block_key(bc.bx + dx, bc.by + dy, bc.bz + dz);
                                    if (!owned_keys.contains(nk) && all_block_keys.contains(nk) && halo_keys.insert(nk).second) {
                                        halo_coords.push_back(tsdf_kernels::TsdfBlockCoord{bc.bx + dx, bc.by + dy, bc.bz + dz, 0u});
                                    }
                                }
                            }
                        }
                    }
                    if (owned_target + halo_coords.size() <= max_tile_blocks || owned_target <= 1024u) {
                        owned_n = owned_target;
                        tile_coords.reserve(owned_n + halo_coords.size());
                        for (size_t k = cursor; k < end_i; ++k)
                            tile_coords.push_back(h_all_blocks[k]);
                        for (const auto& hc : halo_coords)
                            tile_coords.push_back(hc);
                        break;
                    }
                    owned_target = std::max<size_t>(1024u, (owned_target * 2u) / 3u);
                }
                cursor += owned_n;
                ++num_tiles;

                const uint32_t tile_total = static_cast<uint32_t>(tile_coords.size());
                uint32_t tile_table_size = 1024u;
                while (tile_table_size < tile_total * 2u && tile_table_size < (1u << 23))
                    tile_table_size <<= 1u;

                CudaBuffer<tsdf_kernels::TsdfHashEntry> d_table;
                CudaBuffer<tsdf_kernels::TsdfBlock> d_blocks;
                CudaBuffer<tsdf_kernels::TsdfBlockCoord> d_coords;
                CudaBuffer<tsdf_kernels::TsdfBlockCoord> d_tile_upload;
                CudaBuffer<uint32_t> d_block_count;
                CudaBuffer<uint32_t> d_overflow;
                CudaBuffer<uint32_t> d_active_blocks;
                CudaBuffer<uint32_t> d_active_count;
                if (!d_table.alloc(tile_table_size) ||
                    !d_blocks.alloc(tile_total) ||
                    !d_coords.alloc(tile_total) ||
                    !d_tile_upload.alloc(tile_total) ||
                    !d_block_count.alloc(1u) ||
                    !d_overflow.alloc(1u) ||
                    !d_active_blocks.alloc(tile_total) ||
                    !d_active_count.alloc(1u)) {
                    out_error = "CUDA allocation failed for TSDF tile volume";
                    return false;
                }
                if (cudaMemcpyAsync(d_tile_upload.get(), tile_coords.data(),
                                    static_cast<size_t>(tile_total) * sizeof(tsdf_kernels::TsdfBlockCoord),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    out_error = "Failed uploading TSDF tile coordinates";
                    return false;
                }

                tsdf_kernels::TsdfGridDevice grid = disc_grid;
                grid.table = d_table.get();
                grid.blocks = d_blocks.get();
                grid.block_coords = d_coords.get();
                grid.block_count = d_block_count.get();
                grid.overflow = d_overflow.get();
                grid.table_mask = tile_table_size - 1u;
                grid.block_capacity = tile_total;

                if (!tsdf_kernels::launch_tsdf_load_tile_blocks(
                        grid, tile_table_size, d_tile_upload.get(), tile_total, stream)) {
                    out_error = "launch_tsdf_load_tile_blocks failed";
                    return false;
                }
                d_tile_upload.reset();

                // Deterministic Pass 0: Fixed-point SfM/surface-seed anchor stamping.
                if (ref_n >= 3u) {
                    CudaBuffer<tsdf_kernels::TsdfAnchorFixedVoxel> d_anchor_scratch;
                    if (!d_anchor_scratch.alloc(static_cast<size_t>(tile_total) *
                                                static_cast<size_t>(tsdf_kernels::kBlockVoxels))) {
                        out_error = "CUDA allocation failed for deterministic Pass-0 anchor scratch";
                        return false;
                    }
                    if (!tsdf_kernels::launch_tsdf_anchor_sfm_deterministic(
                            grid, tile_total,
                            sfm_means_cuda.ptr<float>(),
                            sfm_normals_gpu.ptr<float>(),
                            sfm_planarity_gpu.ptr<float>(),
                            static_cast<uint32_t>(ref_n),
                            0.35f,
                            d_anchor_scratch.get(),
                            stream)) {
                        out_error = "launch_tsdf_anchor_sfm_deterministic failed";
                        return false;
                    }
                }

                // Pass 1: Integrate all stratified views into loaded tile blocks (lookup_only = true).
                uint32_t view_stamp = 1u;
                for (const size_t vi : integ_indices) {
                    LoadedViewGpu* lv = const_cast<LoadedViewGpu*>(cache.get(eligible[vi]));
                    if (!lv || !lv->valid)
                        continue;
                    if (!attach_view_ray_state(eligible[vi], *lv, /*front_rendered=*/false)) {
                        out_error = "attach_view_ray_state failed during integration";
                        return false;
                    }
                    attach_view_depth_cal(eligible[vi], *lv);
                    if (cudaMemsetAsync(d_active_count.get(), 0, sizeof(uint32_t), stream) != cudaSuccess) {
                        out_error = "cudaMemsetAsync failed for TSDF active block count";
                        return false;
                    }
                    if (!tsdf_kernels::launch_tsdf_allocate_view(
                            grid, lv->view, mask_valid_threshold, min_valid_depth,
                            view_stamp++, d_active_blocks.get(), d_active_count.get(),
                            tile_total, stream, /*lookup_only=*/true)) {
                        out_error = "launch_tsdf_allocate_view(lookup_only) failed";
                        return false;
                    }
                    uint32_t h_active = 0u;
                    if (cudaMemcpyAsync(&h_active, d_active_count.get(), sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) {
                        out_error = "Failed reading TSDF active block count";
                        return false;
                    }
                    h_active = std::min(h_active, tile_total);
                    if (h_active > 0u) {
                        if (!tsdf_kernels::launch_tsdf_integrate_view(
                                grid, lv->view, mask_valid_threshold, min_valid_depth,
                                d_active_blocks.get(), h_active, stream)) {
                            out_error = "launch_tsdf_integrate_view failed";
                            return false;
                        }
                    }
                }
                d_active_blocks.reset();
                d_active_count.reset();

                // Deterministic 2-pass Pass 2 extraction ONLY over owned blocks [0, owned_n) (ZERO crossing cap!).
                CudaBuffer<uint32_t> d_b_counts;
                CudaBuffer<uint32_t> d_tile_total_c;
                if (!d_b_counts.alloc(owned_n) || !d_tile_total_c.alloc(1u)) {
                    out_error = "CUDA allocation failed for tile crossing counters";
                    return false;
                }
                if (!tsdf_kernels::launch_tsdf_count_crossings(
                        grid, static_cast<uint32_t>(owned_n), d_b_counts.get(), d_tile_total_c.get(), stream)) {
                    out_error = "launch_tsdf_count_crossings failed";
                    return false;
                }
                std::vector<uint32_t> h_b_counts(owned_n, 0u);
                uint32_t h_tile_c = 0u;
                if (cudaMemcpyAsync(h_b_counts.data(), d_b_counts.get(),
                                    owned_n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaMemcpyAsync(&h_tile_c, d_tile_total_c.get(), sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    out_error = "Failed reading tile crossing counts";
                    return false;
                }
                if (h_tile_c > 0u) {
                    uint32_t running = 0u;
                    for (uint32_t& c : h_b_counts) {
                        const uint32_t cnt = c;
                        c = running;
                        running += cnt;
                    }
                    CudaBuffer<tsdf_kernels::TsdfCrossing> d_tile_crossings;
                    if (!d_tile_crossings.alloc(h_tile_c)) {
                        out_error = "CUDA allocation failed for tile crossings";
                        return false;
                    }
                    if (cudaMemcpyAsync(d_b_counts.get(), h_b_counts.data(),
                                        owned_n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        out_error = "Failed uploading tile crossing offsets";
                        return false;
                    }
                    if (!tsdf_kernels::launch_tsdf_extract_crossings_deterministic(
                            grid, static_cast<uint32_t>(owned_n), d_b_counts.get(),
                            d_tile_crossings.get(), h_tile_c, stream)) {
                        out_error = "launch_tsdf_extract_crossings_deterministic failed";
                        return false;
                    }
                    const size_t old_sz = h_all_crossings.size();
                    h_all_crossings.resize(old_sz + h_tile_c);
                    if (cudaMemcpyAsync(h_all_crossings.data() + old_sz, d_tile_crossings.get(),
                                        static_cast<size_t>(h_tile_c) * sizeof(tsdf_kernels::TsdfCrossing),
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) {
                        out_error = "Failed copying extracted tile crossings to host";
                        return false;
                    }
                }
            }

            const uint32_t num_crossings = static_cast<uint32_t>(h_all_crossings.size());
            tsdf_kernels::TsdfExtractStats h_stats{};
            h_stats.provisional_crossings = num_crossings;

            std::vector<tsdf_kernels::TsdfSurfelOut> h_surfels;
            size_t validated_views = 0;
            if (num_crossings > 0u) {
                CudaBuffer<tsdf_kernels::TsdfCrossing> d_crossings;
                CudaBuffer<tsdf_kernels::TsdfVisibility> d_vis;
                CudaBuffer<tsdf_kernels::TsdfExtractStats> d_stats;
                if (!d_crossings.alloc(num_crossings) ||
                    !d_vis.alloc(num_crossings) ||
                    !d_stats.alloc(1u)) {
                    out_error = "CUDA allocation failed for TSDF Pass-3 validation buffers";
                    return false;
                }
                if (cudaMemcpyAsync(d_crossings.get(), h_all_crossings.data(),
                                    static_cast<size_t>(num_crossings) * sizeof(tsdf_kernels::TsdfCrossing),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemsetAsync(d_vis.get(), 0,
                                    static_cast<size_t>(num_crossings) * sizeof(tsdf_kernels::TsdfVisibility),
                                    stream) != cudaSuccess ||
                    cudaMemsetAsync(d_stats.get(), 0, sizeof(tsdf_kernels::TsdfExtractStats), stream) != cudaSuccess) {
                    out_error = "Failed initializing Pass-3 validation GPU buffers";
                    return false;
                }

                // Pass 3a: Disjoint visibility validation + front-surface occlusion + verified infinity!
                for (const size_t vi : val_indices) {
                    LoadedViewGpu* lv = const_cast<LoadedViewGpu*>(cache.get(eligible[vi]));
                    if (!lv || !lv->valid)
                        continue;
                    bool have_front = false;
                    if (ref_n >= 3u) {
                        if (!ensure_front_hits(*lv)) {
                            out_error = "launch_tsdf_render_front_surface failed during Pass 3a";
                            return false;
                        }
                        have_front = true;
                    }
                    if (!attach_view_ray_state(eligible[vi], *lv, have_front)) {
                        out_error = "attach_view_ray_state failed during Pass 3a";
                        return false;
                    }
                    attach_view_depth_cal(eligible[vi], *lv);
                    if (!tsdf_kernels::launch_tsdf_validate_view(
                            disc_grid, lv->view, mask_valid_threshold, min_valid_depth,
                            d_crossings.get(), num_crossings, d_vis.get(), stream,
                            have_front ? d_front_hits.get() : nullptr,
                            sfm_normals_gpu.is_valid() ? sfm_normals_gpu.ptr<float>() : nullptr,
                            sfm_spacing_clamped_gpu.is_valid() ? sfm_spacing_clamped_gpu.ptr<float>() : nullptr,
                            static_cast<uint32_t>(ref_n))) {
                        out_error = "launch_tsdf_validate_view failed";
                        return false;
                    }
                    ++validated_views;
                }
                if (validated_views < 3u) {
                    out_error = std::format("PHOTO_TSDF validated only {} disjoint views (< 3 required)", validated_views);
                    return false;
                }

                // Pass 3b: Deterministic compaction of accepted surfels.
                CudaBuffer<tsdf_kernels::TsdfSurfelOut> d_out;
                if (!d_out.alloc(num_crossings)) {
                    out_error = "CUDA allocation failed for TSDF surfel output buffer";
                    return false;
                }
                if (!tsdf_kernels::launch_tsdf_finalize_surfels(
                        disc_grid, d_crossings.get(), d_vis.get(), num_crossings,
                        d_out.get(), d_stats.get(), stream)) {
                    out_error = "launch_tsdf_finalize_surfels failed";
                    return false;
                }
                if (cudaMemcpyAsync(&h_stats, d_stats.get(), sizeof(tsdf_kernels::TsdfExtractStats),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    out_error = "Failed reading TSDF finalize stats";
                    return false;
                }
                const uint32_t n_acc = std::min(h_stats.accepted_surfels, num_crossings);
                h_surfels.resize(n_acc);
                if (n_acc > 0u) {
                    if (cudaMemcpyAsync(h_surfels.data(), d_out.get(),
                                        static_cast<size_t>(n_acc) * sizeof(tsdf_kernels::TsdfSurfelOut),
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) {
                        out_error = "Failed reading accepted TSDF surfels to host";
                        return false;
                    }
                }

                // Pass 3c: Joint first-surface competing-surface visibility qualification.
                // Resolves competing double-layer sheets using measured sigma_perp separation
                // against independently supported observed rear surfaces.
                if (n_acc > 0u) {
                    d_crossings.reset();
                    d_vis.reset();
                    CudaBuffer<uint32_t> d_joint_extra_free;
                    CudaBuffer<uint64_t> d_obs_back_hits;
                    size_t obs_back_cap = 0u;
                    if (!d_joint_extra_free.alloc(n_acc) ||
                        cudaMemsetAsync(d_joint_extra_free.get(), 0,
                                        static_cast<size_t>(n_acc) * sizeof(uint32_t), stream) != cudaSuccess) {
                        out_error = "CUDA allocation failed for Pass-3c joint competing visibility";
                        return false;
                    }
                    for (const size_t vi : val_indices) {
                        LoadedViewGpu* lv = const_cast<LoadedViewGpu*>(cache.get(eligible[vi]));
                        if (!lv || !lv->valid)
                            continue;
                        bool have_front = false;
                        if (ref_n >= 3u) {
                            if (!ensure_front_hits(*lv)) {
                                out_error = "launch_tsdf_render_front_surface failed during Pass 3c";
                                return false;
                            }
                            have_front = true;
                        }
                        if (!attach_view_ray_state(eligible[vi], *lv, have_front)) {
                            out_error = "attach_view_ray_state failed during Pass 3c";
                            return false;
                        }
                        attach_view_depth_cal(eligible[vi], *lv);
                        const size_t npix_v =
                            static_cast<size_t>(lv->view.width) * static_cast<size_t>(lv->view.height);
                        if (npix_v > obs_back_cap) {
                            if (!d_obs_back_hits.alloc(npix_v)) {
                                out_error = "CUDA allocation failed for Pass-3c observed back-hit buffer";
                                return false;
                            }
                            obs_back_cap = npix_v;
                        }
                        if (!tsdf_kernels::launch_tsdf_joint_competing_visibility(
                                disc_grid, lv->view, mask_valid_threshold, min_valid_depth,
                                d_out.get(), n_acc, d_obs_back_hits.get(), d_joint_extra_free.get(), stream,
                                have_front ? d_front_hits.get() : nullptr,
                                sfm_normals_gpu.is_valid() ? sfm_normals_gpu.ptr<float>() : nullptr,
                                sfm_spacing_clamped_gpu.is_valid() ? sfm_spacing_clamped_gpu.ptr<float>() : nullptr,
                                static_cast<uint32_t>(ref_n))) {
                            out_error = "launch_tsdf_joint_competing_visibility failed";
                            return false;
                        }
                    }
                    std::vector<uint32_t> h_extra_free(n_acc, 0u);
                    if (cudaMemcpyAsync(h_extra_free.data(), d_joint_extra_free.get(),
                                        static_cast<size_t>(n_acc) * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) {
                        out_error = "Failed reading Pass-3c joint extra free counts";
                        return false;
                    }
                    std::vector<tsdf_kernels::TsdfSurfelOut> kept;
                    kept.reserve(n_acc);
                    uint32_t joint_rej = 0u;
                    uint32_t photo_val_after = 0u;
                    for (uint32_t i = 0u; i < n_acc; ++i) {
                        auto s = h_surfels[i];
                        s.free_views += h_extra_free[i];
                        if (tsdf_kernels::tsdf_crossing_photo_valid(
                                s.integration_views, s.support_views, s.free_views)) {
                            kept.push_back(s);
                            ++photo_val_after;
                        } else {
                            ++joint_rej;
                        }
                    }
                    h_surfels = std::move(kept);
                    h_stats.accepted_surfels = static_cast<uint32_t>(h_surfels.size());
                    h_stats.photo_validated_surfels = photo_val_after;
                    h_stats.rejected_freespace += joint_rej;
                }
            }

            out_voxel_spacing = v;
            size_t tsdf_valid = 0;
            size_t photo_validated_host = 0;
            out_gap_candidates.clear();
            out_gap_candidates.reserve(h_surfels.size());
            for (const auto& s : h_surfels) {
                if (!std::isfinite(s.x) || !std::isfinite(s.y) || !std::isfinite(s.z))
                    continue;
                const bool photo_ok = tsdf_kernels::tsdf_crossing_photo_valid(
                    s.integration_views, s.support_views, s.free_views);
                if (!photo_ok)
                    continue;
                const float sig_p = (std::isfinite(s.sigma_perp) && s.sigma_perp > 0.0f)
                                        ? std::clamp(s.sigma_perp, 0.25f * v, 2.0f * v)
                                        : (0.5f * v);
                ++tsdf_valid;
                if (photo_ok)
                    ++photo_validated_host;

                if (photo_ok && !sfm_grid.has_point_within(Vec3{s.x, s.y, s.z})) {
                    out_gap_candidates.push_back(DepthSeedCandidate{
                        s.x,
                        s.y,
                        s.z,
                        s.nx,
                        s.ny,
                        s.nz,
                        s.r,
                        s.g,
                        s.b,
                        sig_p,
                        s.depth_conf,
                        s.normal_conf,
                        s.support_views,
                    });
                }
            }

            if (tsdf_valid == 0u || photo_validated_host == 0u ||
                photo_validated_host != static_cast<size_t>(h_stats.photo_validated_surfels)) {
                out_error = std::format(
                    "PHOTO_TSDF photographic qualification mismatch/empty "
                    "(accepted={}, photo_val_host={}, photo_val_gpu={}); refusing fallback",
                    tsdf_valid, photo_validated_host, h_stats.photo_validated_surfels);
                return false;
            }

            float med_cal_before = 0.0f, med_cal_after = 0.0f;
            if (!cal_mad_before_all.empty()) {
                const size_t m = cal_mad_before_all.size() / 2u;
                std::nth_element(cal_mad_before_all.begin(), cal_mad_before_all.begin() + static_cast<std::ptrdiff_t>(m), cal_mad_before_all.end());
                std::nth_element(cal_mad_after_all.begin(), cal_mad_after_all.begin() + static_cast<std::ptrdiff_t>(m), cal_mad_after_all.end());
                med_cal_before = cal_mad_before_all[m];
                med_cal_after = cal_mad_after_all[m];
            }
            tsdf_kernels::TsdfRayStateCounts h_rc{};
            if (d_ray_counts.get() != nullptr) {
                (void)cudaMemcpyAsync(&h_rc, d_ray_counts.get(), sizeof(h_rc), cudaMemcpyDeviceToHost, stream);
                (void)cudaStreamSynchronize(stream);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            LOG_INFO("PHOTO_TSDF v={:.4f}m trunc={:.4f}m tiles={} blocks={} int_views={} val_views={} "
                     "sky_inf={} crossings={} accepted={} "
                     "(tsdf_valid={} photo_val={} gap_seeds={}) "
                     "sky_rays(fin={} inf={} leak_open={} leak_gap={} leak_dome={} leak_border={}) "
                     "cal(views={} improved={} mad={:.4f}->{:.4f} L_ref={:.2f}m) "
                     "rej(freespace={} unsup={} unint={} blocked={} hull={}) wall_ms={:.1f}",
                     v, trunc_dist, num_tiles, h_total_blocks, integrated_views, validated_views,
                     sky_path_active ? 1 : 0, num_crossings,
                     h_surfels.size(), tsdf_valid, photo_validated_host, out_gap_candidates.size(),
                     h_rc.finite, h_rc.infinity, h_rc.excl_open_leak, h_rc.excl_gap_leak,
                     h_rc.excl_dome_leak, h_rc.excl_border_leak,
                     cal_mad_before_all.size(), cal_views_improved, med_cal_before, med_cal_after, cal_ref_length,
                     h_stats.rejected_freespace, h_stats.rejected_unsupported, h_stats.rejected_unintegrated,
                     h_stats.rejected_blocked, h_stats.rejected_hull, ms);
            return true;
        }

        std::vector<DepthSeedCandidate> spatial_thin_deterministic(
            const std::vector<DepthSeedCandidate>& sorted_candidates,
            const float radius) {
            std::vector<DepthSeedCandidate> out;
            if (sorted_candidates.empty() || !(radius > 0.0f))
                return out;
            SpatialOccupancyGrid grid(radius);
            grid.reserve(std::min<size_t>(sorted_candidates.size(), 1000000u));
            out.reserve(std::min<size_t>(sorted_candidates.size(), 500000u));
            for (const auto& c : sorted_candidates) {
                const Vec3 p{c.x, c.y, c.z};
                if (!grid.has_point_within(p)) {
                    grid.insert(p);
                    out.push_back(c);
                }
            }
            return out;
        }

    } // namespace

    DepthSeedResult build_depth_seeded_model(
        const core::SplatData& model,
        const DepthSeedInputs& inputs,
        const cudaStream_t stream) {
        DepthSeedResult res{};
        const auto t_start = std::chrono::steady_clock::now();

        const size_t orig_n = static_cast<size_t>(model.size());
        res.stats.original_sfm_count = orig_n;
        if (orig_n < 2) {
            res.ok = true;
            return res;
        }

        // Cap total initialized Gaussian primitives at 50% of max_cap, leaving headroom for refinement.
        const size_t total_init_cap = inputs.max_cap / 2u;
        const size_t seed_budget = total_init_cap > orig_n ? (total_init_cap - orig_n) : 0u;
        res.stats.seed_budget = seed_budget;
        if (inputs.max_cap > 0u && seed_budget == 0u) {
            res.ok = true;
            return res;
        }

        // Step 1: Derive scale-invariant median local SfM spacing h from uncapped original SfM cloud
        // (invariant to Gaussian max_cap when sfm_reference_means is provided).
        const bool use_ref_override =
            inputs.sfm_reference_means.is_valid() &&
            inputs.sfm_reference_means.ndim() == 2 &&
            inputs.sfm_reference_means.shape()[0] >= 3 &&
            inputs.sfm_reference_means.shape()[1] >= 3;
        auto means_cuda = use_ref_override ? inputs.sfm_reference_means : model.means();
        if (!means_cuda.is_valid() || means_cuda.ndim() != 2 || means_cuda.shape()[1] < 3) {
            res.error = "Invalid SfM means tensor";
            return res;
        }
        if (means_cuda.shape()[1] > 3)
            means_cuda = means_cuda.slice(1, 0, 3);
        if (means_cuda.device() != core::Device::CUDA)
            means_cuda = means_cuda.to(core::Device::CUDA);
        if (means_cuda.dtype() != core::DataType::Float32)
            means_cuda = means_cuda.to(core::DataType::Float32);
        means_cuda = means_cuda.contiguous();
        const size_t ref_n = static_cast<size_t>(means_cuda.shape()[0]);

        float h_sfm = 0.0f;
        if (!compute_sfm_median_spacing_gpu(means_cuda, stream, h_sfm, res.error)) {
            return res;
        }
        res.stats.median_sfm_spacing = h_sfm;
        res.stats.final_seed_spacing = h_sfm;

        // Step 2: Deduplicate eligible photographs and stratify reference cameras.
        std::unordered_set<int> seen_photo_uids;
        std::vector<EligibleCamera> eligible;
        eligible.reserve(inputs.train_cameras.size());
        const int seed_max_w =
            inputs.dataset_max_width > 0
                ? std::min(inputs.dataset_max_width, inputs.max_seed_long_side)
                : inputs.max_seed_long_side;
        std::vector<float> eff_focals;
        eff_focals.reserve(inputs.train_cameras.size());
        for (const auto& cam : inputs.train_cameras) {
            if (!cam || !cam->has_depth() || !cam->has_normal())
                continue;
            const int photo_uid = cam->photograph_uid();
            if (!seen_photo_uids.insert(photo_uid).second)
                continue;
            kernels::DepthAnchor anchor{};
            if (!resolve_camera_anchor(*cam, inputs, anchor))
                continue;

            int eff_w = std::max(4, cam->camera_width());
            int eff_h = std::max(4, cam->camera_height());
            if (inputs.resize_factor > 1) {
                eff_w = std::max(4, eff_w / inputs.resize_factor);
                eff_h = std::max(4, eff_h / inputs.resize_factor);
            }
            if (seed_max_w > 0 && std::max(eff_w, eff_h) > seed_max_w) {
                const double sc = static_cast<double>(seed_max_w) / static_cast<double>(std::max(eff_w, eff_h));
                eff_w = std::max(4, static_cast<int>(std::lround(eff_w * sc)));
                eff_h = std::max(4, static_cast<int>(std::lround(eff_h * sc)));
            }
            tsdf_cam::TsdfCameraModel probe_model{};
            if (!build_tsdf_camera_model(*cam, eff_w, eff_h, inputs.calibration, probe_model) ||
                !probe_model.valid || !probe_model.calib_residual_zero) {
                continue;
            }
            Vec3 fwd{probe_model.w2c[8], probe_model.w2c[9], probe_model.w2c[10]};
            const float fn = std::sqrt(fwd.x * fwd.x + fwd.y * fwd.y + fwd.z * fwd.z);
            if (!std::isfinite(fn) || !(fn > 1.0e-6f))
                continue;
            fwd.x /= fn;
            fwd.y /= fn;
            fwd.z /= fn;
            const float f_min = std::min(probe_model.fx, probe_model.fy);
            if (std::isfinite(f_min) && f_min > 0.0f)
                eff_focals.push_back(f_min);

            EligibleCamera ec{};
            ec.cam = cam;
            ec.anchor = anchor;
            ec.center = Vec3{probe_model.cam_center[0], probe_model.cam_center[1], probe_model.cam_center[2]};
            ec.forward = fwd;
            ec.stream_key = physical_stream_key(*cam);
            ec.photograph_uid = photo_uid;
            ec.uid = cam->uid();
            eligible.push_back(std::move(ec));
        }

        res.stats.eligible_photographs = eligible.size();
        if (eligible.size() < 3) {
            if (!inputs.train_cameras.empty()) {
                res.error = std::format(
                    "DA3_SEED_INIT found only {} eligible calibrated photographs (< 3 required); refusing silent SfM-only fallback",
                    eligible.size());
                return res;
            }
            res.ok = true;
            return res;
        }

        std::sort(eligible.begin(), eligible.end(), [](const EligibleCamera& a, const EligibleCamera& b) {
            if (a.stream_key != b.stream_key)
                return a.stream_key < b.stream_key;
            if (a.cam->image_name() != b.cam->image_name())
                return a.cam->image_name() < b.cam->image_name();
            return a.uid < b.uid;
        });

        // Scale-equivariant optical Nyquist voxel pitch: 2 TSDF depth-map pixels at median
        // surface-to-nearest-camera distance. Decouples sparse SLAM/SfM triangulation density
        // from TSDF voxel resolution and gap-exclusion radius with zero hardcoded world units.
        auto means_cpu = means_cuda.to(core::Device::CPU).contiguous();
        const float* mp = means_cpu.ptr<float>();
        float h_nyq = h_sfm;
        if (!eff_focals.empty() && ref_n > 0u) {
            const size_t f_mid = eff_focals.size() / 2u;
            std::nth_element(eff_focals.begin(),
                             eff_focals.begin() + static_cast<std::ptrdiff_t>(f_mid),
                             eff_focals.end());
            const float f_int_med = eff_focals[f_mid];

            std::vector<Vec3> sampled_cams;
            const size_t c_stride = std::max<size_t>(1u, eligible.size() / 256u);
            sampled_cams.reserve(std::min<size_t>(eligible.size(), 256u) + 1u);
            for (size_t i = 0; i < eligible.size(); i += c_stride)
                sampled_cams.push_back(eligible[i].center);

            std::vector<float> near_d2;
            const size_t p_stride = std::max<size_t>(1u, ref_n / 16384u);
            near_d2.reserve(std::min<size_t>(ref_n, 16384u) + 1u);
            for (size_t i = 0; i < ref_n; i += p_stride) {
                const float x = mp[i * 3u + 0u];
                const float y = mp[i * 3u + 1u];
                const float z = mp[i * 3u + 2u];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    continue;
                const Vec3 p{x, y, z};
                float best = std::numeric_limits<float>::max();
                for (const auto& cc : sampled_cams)
                    best = std::min(best, dist2(p, cc));
                if (std::isfinite(best) && best > 0.0f)
                    near_d2.push_back(best);
            }
            if (!near_d2.empty() && f_int_med > 0.0f) {
                const size_t d_mid = near_d2.size() / 2u;
                std::nth_element(near_d2.begin(),
                                 near_d2.begin() + static_cast<std::ptrdiff_t>(d_mid),
                                 near_d2.end());
                const float d_cam_med = std::sqrt(near_d2[d_mid]);
                const float nyq = (2.0f * d_cam_med) / f_int_med;
                if (std::isfinite(nyq) && nyq > 0.0f)
                    h_nyq = nyq;
            }
        }
        const float h = std::min(h_sfm, h_nyq);
        res.stats.final_seed_spacing = h;

        // Build exact 27-neighbor SfM occupancy spatial hash at radius 2*h (TSDF truncation band,
        // ensuring gap-fill points only populate genuine empty gaps without stacking on existing SfM/seeds).
        SpatialOccupancyGrid sfm_grid(2.0f * h);
        sfm_grid.reserve(ref_n);
        std::vector<float> sfm_xs, sfm_ys, sfm_zs;
        sfm_xs.reserve(ref_n);
        sfm_ys.reserve(ref_n);
        sfm_zs.reserve(ref_n);
        for (size_t i = 0; i < ref_n; ++i) {
            const float x = mp[i * 3u + 0u];
            const float y = mp[i * 3u + 1u];
            const float z = mp[i * 3u + 2u];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                sfm_grid.insert(Vec3{x, y, z});
                sfm_xs.push_back(x);
                sfm_ys.push_back(y);
                sfm_zs.push_back(z);
            }
        }

        const auto percentile_of = [](std::vector<float>& v, const double q) -> float {
            const size_t idx = std::min<size_t>(
                v.size() - 1u,
                static_cast<size_t>(std::floor(std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1u))));
            std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(idx), v.end());
            return v[idx];
        };
        const bool have_sfm_hull = sfm_xs.size() >= 64u;
        float hull_min_x = -std::numeric_limits<float>::infinity();
        float hull_max_x = std::numeric_limits<float>::infinity();
        float hull_min_y = -std::numeric_limits<float>::infinity();
        float hull_max_y = std::numeric_limits<float>::infinity();
        float hull_min_z = -std::numeric_limits<float>::infinity();
        float hull_max_z = std::numeric_limits<float>::infinity();
        Vec3 hull_center{};
        float hull_max_r2 = std::numeric_limits<float>::infinity();
        if (have_sfm_hull) {
            const float x01 = percentile_of(sfm_xs, 0.01);
            const float x50 = percentile_of(sfm_xs, 0.50);
            const float x99 = percentile_of(sfm_xs, 0.99);
            const float y01 = percentile_of(sfm_ys, 0.01);
            const float y50 = percentile_of(sfm_ys, 0.50);
            const float y99 = percentile_of(sfm_ys, 0.99);
            const float z01 = percentile_of(sfm_zs, 0.01);
            const float z50 = percentile_of(sfm_zs, 0.50);
            const float z99 = percentile_of(sfm_zs, 0.99);
            const float px = 0.05f * std::max(0.0f, x99 - x01) + 10.0f * h;
            const float py = 0.05f * std::max(0.0f, y99 - y01) + 10.0f * h;
            const float pz = 0.05f * std::max(0.0f, z99 - z01) + 10.0f * h;
            hull_min_x = x01 - px;
            hull_max_x = x99 + px;
            hull_min_y = y01 - py;
            hull_max_y = y99 + py;
            hull_min_z = z01 - pz;
            hull_max_z = z99 + pz;
            hull_center = Vec3{x50, y50, z50};
            std::vector<float> radii2;
            radii2.reserve(sfm_xs.size());
            for (size_t i = 0; i < ref_n; ++i) {
                const float x = mp[i * 3u + 0u];
                const float y = mp[i * 3u + 1u];
                const float z = mp[i * 3u + 2u];
                if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
                    radii2.push_back(dist2(Vec3{x, y, z}, hull_center));
            }
            const float r99 = std::sqrt(std::max(0.0f, percentile_of(radii2, 0.99)));
            const float max_r = 1.05f * r99 + 10.0f * h;
            hull_max_r2 = max_r * max_r;
        }
        sfm_xs.clear();
        sfm_ys.clear();
        sfm_zs.clear();

        std::vector<std::vector<size_t>> streams;
        for (size_t i = 0; i < eligible.size(); ++i) {
            if (streams.empty() || eligible[streams.back().back()].stream_key != eligible[i].stream_key)
                streams.emplace_back();
            streams.back().push_back(i);
        }

        // Sparse 8x8x8 GPU Volumetric TSDF Fusion + independent conservative free-space
        // visibility validation.
        std::vector<DepthSeedCandidate> gap_candidates;
        float tsdf_voxel_spacing = 0.0f;

        if (!run_volumetric_tsdf_fusion(
                means_cuda, mp, ref_n,
                eligible, streams, inputs, h,
                have_sfm_hull, hull_min_x, hull_max_x, hull_min_y, hull_max_y,
                hull_min_z, hull_max_z, hull_center, hull_max_r2, sfm_grid, stream,
                gap_candidates, tsdf_voxel_spacing, res.error)) {
            return res;
        }
        res.stats.post_gap_candidates = gap_candidates.size();
        if (gap_candidates.empty()) {
            res.stats.wall_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_start)
                                    .count();
            res.ok = true;
            return res;
        }

        // Independently thin & cap trainable Gaussian gap seeds to seed_budget.
        std::sort(gap_candidates.begin(), gap_candidates.end(),
                  [](const DepthSeedCandidate& a, const DepthSeedCandidate& b) {
                      if (a.residual != b.residual)
                          return a.residual < b.residual;
                      if (a.x != b.x)
                          return a.x < b.x;
                      if (a.y != b.y)
                          return a.y < b.y;
                      return a.z < b.z;
                  });
        const auto thinned_at_h = spatial_thin_deterministic(gap_candidates, h);
        float h_final = h;
        std::vector<DepthSeedCandidate> accepted;
        if (inputs.max_cap == 0u) {
            accepted = thinned_at_h;
        } else if (seed_budget > 0u) {
            accepted = thinned_at_h;
            if (accepted.size() > seed_budget) {
                h_final = static_cast<float>(
                    static_cast<double>(h) *
                    std::sqrt(static_cast<double>(accepted.size()) / static_cast<double>(seed_budget)));
                accepted = spatial_thin_deterministic(gap_candidates, h_final);
                if (accepted.size() > seed_budget) {
                    std::sort(accepted.begin(), accepted.end(),
                              [](const DepthSeedCandidate& a, const DepthSeedCandidate& b) {
                                  if (a.x != b.x)
                                      return a.x < b.x;
                                  if (a.y != b.y)
                                      return a.y < b.y;
                                  return a.z < b.z;
                              });
                    std::vector<DepthSeedCandidate> trimmed;
                    trimmed.reserve(seed_budget);
                    const size_t n_cur = accepted.size();
                    for (size_t k = 0; k < seed_budget; ++k) {
                        const size_t pick = (k * n_cur) / seed_budget;
                        trimmed.push_back(accepted[pick]);
                    }
                    accepted = std::move(trimmed);
                }
            }
        }

        res.stats.final_seed_spacing = h_final;
        res.stats.accepted_seeds = accepted.size();
        if (accepted.empty()) {
            res.stats.wall_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_start)
                                    .count();
            LOG_INFO("DA3_SEED_INIT added=0 (budget={}) orig_sfm={} h={:.4f} wall_ms={:.1f}",
                     seed_budget, orig_n, h, res.stats.wall_ms);
            res.ok = true;
            return res;
        }

        // Step 5: Direct Gaussian materialization (scale-invariant, NO live mutation).
        const uint32_t k_seeds = static_cast<uint32_t>(accepted.size());
        const float seed_spacing = std::max(h_final, tsdf_voxel_spacing);
        const float sigma_t = inputs.tangent_spacing_factor * seed_spacing;
        const float flat_ratio = std::clamp(inputs.flat_init_ratio, 1.0e-3f, 0.5f);
        const float sigma_n = flat_ratio * sigma_t;
        const float op_clamped = std::clamp(inputs.init_opacity, 1.0e-4f, 1.0f - 1.0e-4f);
        const float raw_opacity = std::log(op_clamped / (1.0f - op_clamped));
        res.stats.tangent_sigma = sigma_t;
        res.stats.normal_sigma = sigma_n;

        CudaBuffer<DepthSeedCandidate> d_accepted;
        if (!d_accepted.alloc(k_seeds)) {
            res.error = "CUDA allocation failed for accepted depth seeds";
            return res;
        }
        if (cudaMemcpyAsync(d_accepted.get(), accepted.data(),
                            static_cast<size_t>(k_seeds) * sizeof(DepthSeedCandidate),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            res.error = "CUDA H2D failed for accepted depth seeds";
            return res;
        }

        auto seed_means = core::Tensor::empty({k_seeds, 3}, core::Device::CUDA, core::DataType::Float32);
        auto seed_sh0 = core::Tensor::empty({k_seeds, 1, 3}, core::Device::CUDA, core::DataType::Float32);
        auto seed_scaling = core::Tensor::empty({k_seeds, 3}, core::Device::CUDA, core::DataType::Float32);
        auto seed_rotation = core::Tensor::empty({k_seeds, 4}, core::Device::CUDA, core::DataType::Float32);
        auto seed_opacity = core::Tensor::empty({k_seeds, 1}, core::Device::CUDA, core::DataType::Float32);

        const bool mat_ok = depth_seed_kernels::launch_materialize_seeds(
            d_accepted.get(), k_seeds,
            std::log(sigma_t), std::log(sigma_n), raw_opacity,
            seed_means.ptr<float>(),
            seed_sh0.ptr<float>(),
            seed_scaling.ptr<float>(),
            seed_rotation.ptr<float>(),
            seed_opacity.ptr<float>(),
            stream);
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        d_accepted.reset();
        if (!mat_ok || sync_err != cudaSuccess) {
            res.error = "Failed to materialize depth seeds on GPU";
            return res;
        }

        const int max_sh_deg = model.get_max_sh_degree();
        const int active_sh_deg = model.get_active_sh_degree();
        const bool antialiased = model.is_antialiased();
        const float orig_scene_scale = model.get_scene_scale();
        auto frozen_ranges = model.frozen_ranges();

        core::Tensor seed_shN;
        if (max_sh_deg > 0) {
            const size_t rest = static_cast<size_t>((max_sh_deg + 1) * (max_sh_deg + 1) - 1);
            seed_shN = core::Tensor::zeros({k_seeds, rest, 3}, core::Device::CUDA, core::DataType::Float32);
        }

        core::SplatData seed_splat(
            max_sh_deg,
            std::move(seed_means),
            std::move(seed_sh0),
            std::move(seed_shN),
            std::move(seed_scaling),
            std::move(seed_rotation),
            std::move(seed_opacity),
            orig_scene_scale);
        seed_splat.set_active_sh_degree(active_sh_deg);
        seed_splat.set_antialiased(antialiased);

        // Scene::mergeSplatsWithTransforms handles quantized shN directly without mutating `model`.
        auto merged = core::Scene::mergeSplatsWithTransforms(
            {{&model, glm::mat4{1.0f}}, {&seed_splat, glm::mat4{1.0f}}});
        if (!merged) {
            res.error = "Scene::mergeSplatsWithTransforms failed while appending depth seeds";
            return res;
        }

        auto merged_with_base_scale = std::make_unique<core::SplatData>(
            merged->get_max_sh_degree(),
            std::move(merged->means_raw()),
            std::move(merged->sh0_raw()),
            std::move(merged->shN_raw()),
            std::move(merged->scaling_raw()),
            std::move(merged->rotation_raw()),
            std::move(merged->opacity_raw()),
            orig_scene_scale,
            core::SplatData::ShNLayout::Swizzled);
        merged_with_base_scale->set_active_sh_degree(active_sh_deg);
        merged_with_base_scale->set_antialiased(antialiased);
        merged_with_base_scale->set_frozen_ranges(std::move(frozen_ranges));

        res.stats.wall_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_start)
                                .count();
        res.added_seeds = accepted.size();
        res.merged_model = std::move(merged_with_base_scale);
        res.ok = true;

        LOG_INFO("DA3_SEED_INIT orig_sfm={} added={} total={} budget={} h_sfm={:.4f} h_nyq={:.4f} h={:.4f} h_final={:.4f} "
                 "sigma_t={:.4f} sigma_n={:.5f} op={:.2f} elig_photos={} post_gap={} wall_ms={:.1f}",
                 res.stats.original_sfm_count,
                 res.stats.accepted_seeds,
                 res.merged_model->size(),
                 res.stats.seed_budget,
                 res.stats.median_sfm_spacing,
                 h_nyq,
                 h,
                 res.stats.final_seed_spacing,
                 res.stats.tangent_sigma,
                 res.stats.normal_sigma,
                 op_clamped,
                 res.stats.eligible_photographs,
                 res.stats.post_gap_candidates,
                 res.stats.wall_ms);

        return res;
    }

} // namespace lfs::training
