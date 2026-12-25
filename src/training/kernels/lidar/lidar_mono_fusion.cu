/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lidar_mono_fusion.hpp"

#include "core/cuda_error.hpp"
#include "core/tensor_cuda_interop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lfs::training {
    namespace {

        constexpr int kThreads = 256;
        constexpr int kBlock2D = 16;
        constexpr int kSampleGrid = 48; // 48 x 48 = 2304 stratified samples

        __device__ __forceinline__ bool is_mono_depth_edge_or_sky_border(
            const float* __restrict__ mono_depth,
            const int x,
            const int y,
            const int w,
            const int h,
            const float center_d,
            const float edge_rel_thresh,
            const int sky_erode_radius) {
            if (!isfinite(center_d) || center_d <= 0.0f) {
                return true;
            }
            const float max_delta = edge_rel_thresh * fmaxf(center_d, 1.0e-4f);
            const int r_sky = max(1, sky_erode_radius);
            const int y0 = max(0, y - r_sky);
            const int y1 = min(h - 1, y + r_sky);
            const int x0 = max(0, x - r_sky);
            const int x1 = min(w - 1, x + r_sky);
            for (int ny = y0; ny <= y1; ++ny) {
                const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(w);
                const bool near_y = abs(ny - y) <= 1;
                for (int nx = x0; nx <= x1; ++nx) {
                    const float nd = __ldg(mono_depth + row + static_cast<size_t>(nx));
                    if (!isfinite(nd) || nd <= 0.0f) {
                        return true;
                    }
                    if (near_y && abs(nx - x) <= 1) {
                        if (fabsf(nd - center_d) > max_delta) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        __device__ __forceinline__ bool is_near_masked_pixel(
            const float* __restrict__ base_weight,
            const int x,
            const int y,
            const int w,
            const int h,
            const int radius) {
            if (base_weight == nullptr) {
                return false;
            }
            const float cw = __ldg(base_weight + static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x));
            if (!isfinite(cw) || cw <= 0.0f) {
                return true;
            }
            if (radius <= 0) {
                return false;
            }
            // Probe 8 compass directions at stepped radii up to `radius` so monocular
            // receptive-field halos bleeding out of masked foreground distractors (e.g.
            // operator hands/legs or fisheye vignette rims) are suppressed without
            // scanning an O(r^2) box.
            constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
            constexpr int kDy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
            const int steps[5] = {
                min(2, radius),
                min(5, radius),
                min(9, radius),
                min(13, radius),
                radius};
            int prev_step = 0;
            for (int si = 0; si < 5; ++si) {
                const int r = steps[si];
                if (r <= prev_step) {
                    continue;
                }
                prev_step = r;
                const int diag_r = max(1, (r * 707 + 500) / 1000);
                for (int d = 0; d < 8; ++d) {
                    const int step_len = (d < 4) ? r : diag_r;
                    const int nx = min(w - 1, max(0, x + kDx[d] * step_len));
                    const int ny = min(h - 1, max(0, y + kDy[d] * step_len));
                    const float nw = __ldg(base_weight + static_cast<size_t>(ny) * static_cast<size_t>(w) + static_cast<size_t>(nx));
                    if (!isfinite(nw) || nw <= 0.0f) {
                        return true;
                    }
                }
            }
            return false;
        }

        __global__ void sample_lidar_mono_depth_pairs_kernel(
            const float* __restrict__ lidar_depth,
            const float* __restrict__ mono_depth,
            const float* __restrict__ base_weight,
            const int w,
            const int h,
            const int gx,
            const int gy,
            const float min_depth_m,
            const float max_depth_m,
            const float edge_rel_thresh,
            const int mask_erode_radius,
            float2* __restrict__ out_pairs) {
            const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int total = gx * gy;
            if (tid >= total)
                return;

            const int ix = tid % gx;
            const int iy = tid / gx;
            const int x = min(w - 2, max(1, static_cast<int>(((static_cast<int64_t>(ix) * 2 + 1) * w) / (2 * gx))));
            const int y = min(h - 2, max(1, static_cast<int>(((static_cast<int64_t>(iy) * 2 + 1) * h) / (2 * gy))));
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);

            if (is_near_masked_pixel(base_weight, x, y, w, h, mask_erode_radius)) {
                out_pairs[tid] = make_float2(-1.0f, -1.0f);
                return;
            }
            const float ld = lidar_depth[idx];
            const float md = mono_depth[idx];
            if (!isfinite(ld) || ld < min_depth_m || ld > max_depth_m ||
                is_mono_depth_edge_or_sky_border(mono_depth, x, y, w, h, md, edge_rel_thresh, 1)) {
                out_pairs[tid] = make_float2(-1.0f, -1.0f);
                return;
            }
            out_pairs[tid] = make_float2(md, ld);
        }

        __global__ void sample_lidar_mono_normal_cos_kernel(
            const float* __restrict__ lidar_normal,
            const float* __restrict__ mono_normal,
            const float* __restrict__ base_weight,
            const int w,
            const int h,
            const int gx,
            const int gy,
            const float min_prior_norm,
            const int mask_erode_radius,
            float* __restrict__ out_cos) {
            const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int total = gx * gy;
            if (tid >= total)
                return;

            const int ix = tid % gx;
            const int iy = tid / gx;
            const int x = min(w - 1, max(0, static_cast<int>(((static_cast<int64_t>(ix) * 2 + 1) * w) / (2 * gx))));
            const int y = min(h - 1, max(0, static_cast<int>(((static_cast<int64_t>(iy) * 2 + 1) * h) / (2 * gy))));
            const size_t n_pix = static_cast<size_t>(w) * static_cast<size_t>(h);
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);

            if (is_near_masked_pixel(base_weight, x, y, w, h, mask_erode_radius)) {
                out_cos[tid] = -2.0f;
                return;
            }
            const float lx = lidar_normal[idx];
            const float ly = lidar_normal[n_pix + idx];
            const float lz = lidar_normal[2 * n_pix + idx];
            const float mx = mono_normal[idx];
            const float my = mono_normal[n_pix + idx];
            const float mz = mono_normal[2 * n_pix + idx];
            if (!isfinite(lx) || !isfinite(ly) || !isfinite(lz) ||
                !isfinite(mx) || !isfinite(my) || !isfinite(mz)) {
                out_cos[tid] = -2.0f;
                return;
            }
            const float ln = sqrtf(lx * lx + ly * ly + lz * lz);
            const float mn = sqrtf(mx * mx + my * my + mz * mz);
            if (ln < min_prior_norm || mn < min_prior_norm) {
                out_cos[tid] = -2.0f;
                return;
            }
            out_cos[tid] = (lx * mx + ly * my + lz * mz) / (ln * mn);
        }

        __global__ void fuse_lidar_mono_depth_kernel(
            const float* __restrict__ lidar_depth,
            const float* __restrict__ mono_depth,
            const float* __restrict__ base_weight,
            float* __restrict__ fused_depth,
            float* __restrict__ fused_weight,
            const int w,
            const int h,
            const int anchor_valid,
            const int anchor_model,
            const float anchor_scale,
            const float anchor_shift,
            const float anchor_floor,
            const float mono_weight_scale,
            const float edge_rel_thresh,
            const int sky_erode_radius,
            const int mask_erode_radius,
            const float min_depth_m,
            const float max_depth_m,
            const float far_taper_m) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= w || y >= h)
                return;
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);

            float bw = 1.0f;
            if (base_weight != nullptr) {
                const float v = __ldg(base_weight + idx);
                bw = (isfinite(v) && v > 0.0f) ? v : 0.0f;
            }
            if (bw <= 0.0f) {
                fused_depth[idx] = 0.0f;
                fused_weight[idx] = 0.0f;
                return;
            }

            const float ld = __ldg(lidar_depth + idx);
            if (isfinite(ld) && ld > 0.0f) {
                fused_depth[idx] = ld;
                fused_weight[idx] = 1.0f;
                return;
            }

            if (!anchor_valid || mono_weight_scale <= 0.0f ||
                is_near_masked_pixel(base_weight, x, y, w, h, mask_erode_radius)) {
                fused_depth[idx] = 0.0f;
                fused_weight[idx] = 0.0f;
                return;
            }

            const float md = __ldg(mono_depth + idx);
            if (is_mono_depth_edge_or_sky_border(
                    mono_depth, x, y, w, h, md, edge_rel_thresh, sky_erode_radius)) {
                fused_depth[idx] = 0.0f;
                fused_weight[idx] = 0.0f;
                return;
            }

            float d_m = 0.0f;
            if (anchor_model == 1) {
                d_m = anchor_scale * md + anchor_shift;
            } else {
                const float q = anchor_scale * md + anchor_shift;
                if (!isfinite(q) || q <= 1.0e-4f) {
                    fused_depth[idx] = 0.0f;
                    fused_weight[idx] = 0.0f;
                    return;
                }
                d_m = (1.0f / q) - anchor_floor;
            }

            if (!isfinite(d_m) || d_m < min_depth_m || d_m > max_depth_m) {
                fused_depth[idx] = 0.0f;
                fused_weight[idx] = 0.0f;
                return;
            }

            const float inv_taper = far_taper_m > 0.0f ? (d_m / far_taper_m) : 0.0f;
            const float taper = 1.0f / (1.0f + inv_taper * inv_taper);
            fused_depth[idx] = d_m;
            fused_weight[idx] = mono_weight_scale * taper;
        }

        __global__ void fuse_lidar_mono_normals_kernel(
            const float* __restrict__ lidar_normal,
            const float* __restrict__ mono_normal,
            const float* __restrict__ mono_depth,
            const float* __restrict__ base_weight,
            const float* __restrict__ lidar_normal_conf,
            float* __restrict__ fused_normal,
            float* __restrict__ fused_weight,
            const int w,
            const int h,
            const float mono_weight_scale,
            const float edge_rel_thresh,
            const int mask_erode_radius,
            const float min_prior_norm) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= w || y >= h)
                return;
            const size_t n_pix = static_cast<size_t>(w) * static_cast<size_t>(h);
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);

            float bw = 1.0f;
            if (base_weight != nullptr) {
                const float v = __ldg(base_weight + idx);
                bw = (isfinite(v) && v > 0.0f) ? v : 0.0f;
            }
            if (bw <= 0.0f) {
                fused_normal[idx] = 0.0f;
                fused_normal[n_pix + idx] = 0.0f;
                fused_normal[2 * n_pix + idx] = 0.0f;
                fused_weight[idx] = 0.0f;
                return;
            }

            const float lx = __ldg(lidar_normal + idx);
            const float ly = __ldg(lidar_normal + n_pix + idx);
            const float lz = __ldg(lidar_normal + 2 * n_pix + idx);
            const bool lidar_ok = isfinite(lx) && isfinite(ly) && isfinite(lz) &&
                                  (lx * lx + ly * ly + lz * lz >= min_prior_norm * min_prior_norm);
            if (lidar_ok) {
                float lconf = 1.0f;
                if (lidar_normal_conf != nullptr) {
                    const float c = __ldg(lidar_normal_conf + idx);
                    lconf = (isfinite(c) && c > 0.0f) ? fminf(c, 1.0f) : 0.0f;
                }
                fused_normal[idx] = lx;
                fused_normal[n_pix + idx] = ly;
                fused_normal[2 * n_pix + idx] = lz;
                fused_weight[idx] = lconf;
                return;
            }

            if (mono_weight_scale <= 0.0f ||
                is_near_masked_pixel(base_weight, x, y, w, h, mask_erode_radius)) {
                fused_normal[idx] = 0.0f;
                fused_normal[n_pix + idx] = 0.0f;
                fused_normal[2 * n_pix + idx] = 0.0f;
                fused_weight[idx] = 0.0f;
                return;
            }

            const float mx = __ldg(mono_normal + idx);
            const float my = __ldg(mono_normal + n_pix + idx);
            const float mz = __ldg(mono_normal + 2 * n_pix + idx);
            const float mn2 = mx * mx + my * my + mz * mz;
            if (!isfinite(mx) || !isfinite(my) || !isfinite(mz) ||
                mn2 < min_prior_norm * min_prior_norm) {
                fused_normal[idx] = 0.0f;
                fused_normal[n_pix + idx] = 0.0f;
                fused_normal[2 * n_pix + idx] = 0.0f;
                fused_weight[idx] = 0.0f;
                return;
            }

            if (mono_depth != nullptr) {
                if (is_mono_depth_edge_or_sky_border(
                        mono_depth, x, y, w, h, __ldg(mono_depth + idx), edge_rel_thresh, 1)) {
                    fused_normal[idx] = 0.0f;
                    fused_normal[n_pix + idx] = 0.0f;
                    fused_normal[2 * n_pix + idx] = 0.0f;
                    fused_weight[idx] = 0.0f;
                    return;
                }
            }

            const float inv_mn = rsqrtf(mn2);
            fused_normal[idx] = mx * inv_mn;
            fused_normal[n_pix + idx] = my * inv_mn;
            fused_normal[2 * n_pix + idx] = mz * inv_mn;
            fused_weight[idx] = mono_weight_scale;
        }

        __global__ void refine_sky_bwd_mask_with_mono_depth_kernel(
            const float* __restrict__ mono_depth,
            uint8_t* __restrict__ fg_bwd_mask,
            const int w,
            const int h,
            const int erode_radius) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= w || y >= h)
                return;
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
            if (fg_bwd_mask[idx] != 0u)
                return;

            const int r = max(0, erode_radius);
            const int y0 = max(0, y - r);
            const int y1 = min(h - 1, y + r);
            const int x0 = max(0, x - r);
            const int x1 = min(w - 1, x + r);
            for (int ny = y0; ny <= y1; ++ny) {
                const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(w);
                for (int nx = x0; nx <= x1; ++nx) {
                    const float d = __ldg(mono_depth + row + static_cast<size_t>(nx));
                    if (!isfinite(d) || d <= 0.0f) {
                        return;
                    }
                }
            }
            fg_bwd_mask[idx] = 255u;
        }

    } // namespace

    kernels::DepthAnchor fit_lidar_mono_depth_anchor(
        const core::Tensor& lidar_depth,
        const core::Tensor& mono_depth,
        const LidarMonoDepthFusionConfig& cfg,
        cudaStream_t stream,
        const float* base_weight) {
        kernels::DepthAnchor anchor{};
        if (!lidar_depth.is_valid() || !mono_depth.is_valid() ||
            lidar_depth.ndim() != 2 || mono_depth.ndim() != 2 ||
            lidar_depth.shape() != mono_depth.shape()) {
            return anchor;
        }
        const int h = static_cast<int>(lidar_depth.shape()[0]);
        const int w = static_cast<int>(lidar_depth.shape()[1]);
        if (w < 4 || h < 4) {
            return anchor;
        }

        stream = stream ? stream : core::getCurrentCUDAStream();
        const int gx = std::min(kSampleGrid, w - 2);
        const int gy = std::min(kSampleGrid, h - 2);
        const int total = gx * gy;

        auto dev_pairs = core::Tensor::empty(
            {static_cast<size_t>(total), size_t{2}}, core::Device::CUDA, core::DataType::Float32);
        dev_pairs.set_stream(stream);
        const int blocks = (total + kThreads - 1) / kThreads;
        sample_lidar_mono_depth_pairs_kernel<<<blocks, kThreads, 0, stream>>>(
            lidar_depth.ptr<float>(),
            mono_depth.ptr<float>(),
            base_weight,
            w, h, gx, gy,
            cfg.min_depth_m, cfg.max_depth_m, cfg.edge_rel_thresh, cfg.mask_erode_radius,
            reinterpret_cast<float2*>(dev_pairs.ptr<float>()));
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_mono.sample_depth_pairs");

        std::vector<float2> host_raw(static_cast<size_t>(total));
        LFS_CUDA_CHECK(cudaMemcpyAsync(host_raw.data(), dev_pairs.ptr<float>(),
                                       static_cast<size_t>(total) * sizeof(float2),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<lfs::gpu_ops::AnchorSample> valid_pairs;
        valid_pairs.reserve(host_raw.size());
        for (const auto& p : host_raw) {
            if (p.x > 0.0f && p.y > 0.0f && std::isfinite(p.x) && std::isfinite(p.y)) {
                valid_pairs.push_back({p.x, p.y});
            }
        }
        if (static_cast<int>(valid_pairs.size()) < cfg.min_anchor_inliers) {
            return anchor;
        }

        anchor = kernels::fit_depth_anchor_from_samples(valid_pairs, /*min_samples=*/64);
        if (!anchor.valid ||
            std::fabs(anchor.corr) < cfg.min_anchor_corr ||
            anchor.samples < cfg.min_anchor_inliers) {
            anchor.valid = false;
        }
        return anchor;
    }

    std::pair<float, int> measure_lidar_mono_normal_alignment(
        const core::Tensor& lidar_normal,
        const core::Tensor& mono_normal,
        const float min_prior_norm,
        cudaStream_t stream,
        const float* base_weight) {
        if (!lidar_normal.is_valid() || !mono_normal.is_valid() ||
            lidar_normal.ndim() != 3 || mono_normal.ndim() != 3 ||
            lidar_normal.shape() != mono_normal.shape() ||
            lidar_normal.shape()[0] != 3) {
            return {0.0f, 0};
        }
        const int h = static_cast<int>(lidar_normal.shape()[1]);
        const int w = static_cast<int>(lidar_normal.shape()[2]);
        if (w < 2 || h < 2) {
            return {0.0f, 0};
        }

        stream = stream ? stream : core::getCurrentCUDAStream();
        const int gx = std::min(kSampleGrid, w);
        const int gy = std::min(kSampleGrid, h);
        const int total = gx * gy;

        auto dev_cos = core::Tensor::empty(
            {static_cast<size_t>(total)}, core::Device::CUDA, core::DataType::Float32);
        dev_cos.set_stream(stream);
        const int blocks = (total + kThreads - 1) / kThreads;
        sample_lidar_mono_normal_cos_kernel<<<blocks, kThreads, 0, stream>>>(
            lidar_normal.ptr<float>(),
            mono_normal.ptr<float>(),
            base_weight,
            w, h, gx, gy,
            min_prior_norm,
            LidarMonoNormalFusionConfig{}.mask_erode_radius,
            dev_cos.ptr<float>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_mono.sample_normal_cos");

        std::vector<float> host_cos(static_cast<size_t>(total));
        LFS_CUDA_CHECK(cudaMemcpyAsync(host_cos.data(), dev_cos.ptr<float>(),
                                       static_cast<size_t>(total) * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        double sum = 0.0;
        int count = 0;
        for (const float c : host_cos) {
            if (c >= -1.001f && c <= 1.001f && std::isfinite(c)) {
                sum += static_cast<double>(c);
                ++count;
            }
        }
        return {count > 0 ? static_cast<float>(sum / static_cast<double>(count)) : 0.0f, count};
    }

    void fuse_lidar_mono_depth(
        const core::Tensor& lidar_depth,
        const core::Tensor& mono_depth,
        const float* base_weight,
        const kernels::DepthAnchor& anchor,
        core::Tensor& fused_depth_out,
        core::Tensor& fused_weight_out,
        const LidarMonoDepthFusionConfig& cfg,
        cudaStream_t stream) {
        if (!lidar_depth.is_valid() || !mono_depth.is_valid() ||
            lidar_depth.ndim() != 2 || mono_depth.ndim() != 2 ||
            lidar_depth.shape() != mono_depth.shape()) {
            return;
        }
        const int h = static_cast<int>(lidar_depth.shape()[0]);
        const int w = static_cast<int>(lidar_depth.shape()[1]);
        const size_t num_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (num_pixels == 0)
            return;

        stream = stream ? stream : core::getCurrentCUDAStream();
        if (!fused_depth_out.is_valid() || fused_depth_out.shape() != lidar_depth.shape()) {
            fused_depth_out = core::Tensor::empty(lidar_depth.shape(), core::Device::CUDA, core::DataType::Float32);
        }
        fused_depth_out.set_stream(stream);
        if (!fused_weight_out.is_valid() || fused_weight_out.shape() != lidar_depth.shape()) {
            fused_weight_out = core::Tensor::empty(lidar_depth.shape(), core::Device::CUDA, core::DataType::Float32);
        }
        fused_weight_out.set_stream(stream);

        const dim3 block(kBlock2D, kBlock2D);
        const dim3 grid((w + kBlock2D - 1) / kBlock2D, (h + kBlock2D - 1) / kBlock2D);
        fuse_lidar_mono_depth_kernel<<<grid, block, 0, stream>>>(
            lidar_depth.ptr<float>(),
            mono_depth.ptr<float>(),
            base_weight,
            fused_depth_out.ptr<float>(),
            fused_weight_out.ptr<float>(),
            w, h,
            anchor.valid ? 1 : 0,
            anchor.model,
            anchor.scale,
            anchor.shift,
            anchor.floor,
            cfg.mono_weight_scale,
            cfg.edge_rel_thresh,
            cfg.sky_erode_radius,
            cfg.mask_erode_radius,
            cfg.min_depth_m,
            cfg.max_depth_m,
            cfg.far_taper_m);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_mono.fuse_depth");
    }

    void fuse_lidar_mono_normals(
        const core::Tensor& lidar_normal,
        const core::Tensor& mono_normal,
        const core::Tensor& mono_depth,
        const float* base_weight,
        core::Tensor& fused_normal_out,
        core::Tensor& fused_weight_out,
        const LidarMonoNormalFusionConfig& cfg,
        cudaStream_t stream,
        const float* lidar_normal_conf) {
        if (!lidar_normal.is_valid() || !mono_normal.is_valid() ||
            lidar_normal.ndim() != 3 || mono_normal.ndim() != 3 ||
            lidar_normal.shape() != mono_normal.shape() ||
            lidar_normal.shape()[0] != 3) {
            return;
        }
        const int h = static_cast<int>(lidar_normal.shape()[1]);
        const int w = static_cast<int>(lidar_normal.shape()[2]);
        const size_t num_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (num_pixels == 0)
            return;

        stream = stream ? stream : core::getCurrentCUDAStream();
        if (!fused_normal_out.is_valid() || fused_normal_out.shape() != lidar_normal.shape()) {
            fused_normal_out = core::Tensor::empty(lidar_normal.shape(), core::Device::CUDA, core::DataType::Float32);
        }
        fused_normal_out.set_stream(stream);
        const core::TensorShape weight_shape{static_cast<size_t>(h), static_cast<size_t>(w)};
        if (!fused_weight_out.is_valid() || fused_weight_out.shape() != weight_shape) {
            fused_weight_out = core::Tensor::empty(weight_shape, core::Device::CUDA, core::DataType::Float32);
        }
        fused_weight_out.set_stream(stream);

        const float* mono_depth_ptr =
            (mono_depth.is_valid() && mono_depth.ndim() == 2 &&
             mono_depth.shape()[0] == static_cast<size_t>(h) &&
             mono_depth.shape()[1] == static_cast<size_t>(w))
                ? mono_depth.ptr<float>()
                : nullptr;

        const dim3 block(kBlock2D, kBlock2D);
        const dim3 grid((w + kBlock2D - 1) / kBlock2D, (h + kBlock2D - 1) / kBlock2D);
        fuse_lidar_mono_normals_kernel<<<grid, block, 0, stream>>>(
            lidar_normal.ptr<float>(),
            mono_normal.ptr<float>(),
            mono_depth_ptr,
            base_weight,
            lidar_normal_conf,
            fused_normal_out.ptr<float>(),
            fused_weight_out.ptr<float>(),
            w, h,
            cfg.mono_weight_scale,
            cfg.edge_rel_thresh,
            cfg.mask_erode_radius,
            cfg.min_prior_norm);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_mono.fuse_normals");
    }

    void refine_sky_bwd_mask_with_mono_depth(
        const core::Tensor& mono_depth,
        core::Tensor& fg_bwd_mask_inout,
        const int erode_radius,
        cudaStream_t stream) {
        if (!mono_depth.is_valid() || !fg_bwd_mask_inout.is_valid() ||
            mono_depth.ndim() != 2 || fg_bwd_mask_inout.ndim() != 2 ||
            mono_depth.shape() != fg_bwd_mask_inout.shape() ||
            fg_bwd_mask_inout.dtype() != core::DataType::UInt8) {
            return;
        }
        const int h = static_cast<int>(mono_depth.shape()[0]);
        const int w = static_cast<int>(mono_depth.shape()[1]);
        const size_t num_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (num_pixels == 0)
            return;

        stream = stream ? stream : core::getCurrentCUDAStream();
        const dim3 block(kBlock2D, kBlock2D);
        const dim3 grid((w + kBlock2D - 1) / kBlock2D, (h + kBlock2D - 1) / kBlock2D);
        refine_sky_bwd_mask_with_mono_depth_kernel<<<grid, block, 0, stream>>>(
            mono_depth.ptr<float>(),
            fg_bwd_mask_inout.ptr<uint8_t>(),
            w, h, erode_radius);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_mono.refine_sky_bwd_mask");
    }

} // namespace lfs::training
