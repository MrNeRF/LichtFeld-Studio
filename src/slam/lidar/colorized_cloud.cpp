/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/colorized_cloud.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <utility>

namespace lfs::slam::lidar {

    bool sampleColorFromImage(
        const PreviewImageBuffer& img,
        const TersusCameraCalibration& cam,
        const Eigen::Vector3d& p_world,
        const uint8_t* lowres_mask,
        const int mask_w,
        const int mask_h,
        Eigen::Vector3f& rgb_out,
        float& weight_out) {
        if (img.rgb.empty() || img.width <= 0 || img.height <= 0 || cam.width <= 0 || cam.height <= 0)
            return false;
        const Eigen::Vector3d p_cam = img.R_WC.transpose() * (p_world - img.C_W);
        const double dist = p_cam.norm();
        if (dist < 0.4 || dist > 65.0)
            return false;
        double u_nat = 0.0, v_nat = 0.0;
        if (!projectFisheyeWithJacobian(cam, p_cam, u_nat, v_nat, nullptr))
            return false;

        const double u_img = u_nat * double(img.width) / double(cam.width);
        const double v_img = v_nat * double(img.height) / double(cam.height);
        const int x0 = int(std::floor(u_img));
        const int y0 = int(std::floor(v_img));
        if (x0 < 2 || x0 >= img.width - 2 || y0 < 2 || y0 >= img.height - 2)
            return false;

        const double rn = std::hypot(u_nat - cam.cx, v_nat - cam.cy) / (0.5 * double(std::min(cam.width, cam.height)));
        if (rn > 0.90)
            return false;

        if (lowres_mask != nullptr && mask_w > 0 && mask_h > 0) {
            const int mx = std::clamp(int(u_nat * double(mask_w) / double(cam.width)), 0, mask_w - 1);
            const int my = std::clamp(int(v_nat * double(mask_h) / double(cam.height)), 0, mask_h - 1);
            if (lowres_mask[size_t(my) * size_t(mask_w) + size_t(mx)] == 0)
                return false;
        }

        const float fx = static_cast<float>(u_img - double(x0));
        const float fy = static_cast<float>(v_img - double(y0));
        const auto samplePx = [&](const int x, const int y) -> Eigen::Vector3f {
            const size_t idx = (size_t(y) * size_t(img.width) + size_t(x)) * 3;
            return Eigen::Vector3f(float(img.rgb[idx + 0]), float(img.rgb[idx + 1]), float(img.rgb[idx + 2])) *
                   (1.0f / 255.0f);
        };
        const Eigen::Vector3f c00 = samplePx(x0, y0);
        const Eigen::Vector3f c10 = samplePx(x0 + 1, y0);
        const Eigen::Vector3f c01 = samplePx(x0, y0 + 1);
        const Eigen::Vector3f c11 = samplePx(x0 + 1, y0 + 1);
        rgb_out = (1.0f - fx) * (1.0f - fy) * c00 + fx * (1.0f - fy) * c10 +
                  (1.0f - fx) * fy * c01 + fx * fy * c11;
        const float center_w = std::max(0.05f, 1.0f - static_cast<float>(rn));
        const float dist_w = 1.0f / (1.0f + 0.08f * static_cast<float>(dist));
        weight_out = center_w * dist_w;
        return true;
    }

    core::Tensor buildNativeFisheyeMask(
        const TersusCameraCalibration& cam,
        const std::vector<const PreviewImageBuffer*>& samples,
        std::vector<uint8_t>& lowres_mask_out,
        int& low_w_out,
        int& low_h_out) {
        const int W = cam.width;
        const int H = cam.height;
        const int lw = (!samples.empty() && samples[0]->width > 0) ? samples[0]->width : 364;
        const int lh = (!samples.empty() && samples[0]->height > 0) ? samples[0]->height : 364;
        low_w_out = lw;
        low_h_out = lh;
        lowres_mask_out.assign(size_t(lw) * size_t(lh), 255);

        const double cx_l = cam.cx * double(lw) / double(W);
        const double cy_l = cam.cy * double(lh) / double(H);
        const double max_r_l = 0.455 * double(std::min(lw, lh));

        // Circular FOV mask excluding black fisheye bezel and rim chromatic fringe.
        for (int y = 0; y < lh; ++y) {
            for (int x = 0; x < lw; ++x) {
                const double r = std::hypot(double(x) - cx_l, double(y) - cy_l);
                if (r > max_r_l)
                    lowres_mask_out[size_t(y) * size_t(lw) + size_t(x)] = 0;
            }
        }

        // Detect persistent near-black rigid hardware occluders at the lower/outer rim.
        if (samples.size() >= 12) {
            const size_t step = std::max<size_t>(1, samples.size() / 40);
            std::vector<const PreviewImageBuffer*> sub;
            for (size_t i = 0; i < samples.size(); i += step) {
                if (samples[i]->width == lw && samples[i]->height == lh &&
                    samples[i]->rgb.size() == size_t(lw) * size_t(lh) * 3) {
                    sub.push_back(samples[i]);
                }
            }
            if (sub.size() >= 10) {
                std::vector<uint8_t> occ(size_t(lw) * size_t(lh), 0);
                std::vector<float> vals(sub.size());
                for (int y = int(0.32 * lh); y < lh; ++y) {
                    for (int x = 0; x < lw; ++x) {
                        const bool in_lower = (y >= int(0.45 * lh));
                        const bool in_side = (x < int(0.16 * lw) || x >= int(0.84 * lw));
                        if (!in_lower && !in_side)
                            continue;
                        const size_t idx = size_t(y) * size_t(lw) + size_t(x);
                        if (lowres_mask_out[idx] == 0)
                            continue;
                        const double r = std::hypot(double(x) - cx_l, double(y) - cy_l);
                        if (r < 0.28 * double(std::min(lw, lh)))
                            continue;
                        double mean = 0.0;
                        for (size_t s = 0; s < sub.size(); ++s) {
                            const uint8_t* p = sub[s]->rgb.data() + idx * 3;
                            const float lum = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                            vals[s] = lum;
                            mean += lum;
                        }
                        mean /= double(sub.size());
                        double var = 0.0;
                        for (float v : vals)
                            var += (double(v) - mean) * (double(v) - mean);
                        const double sd = std::sqrt(var / double(sub.size()));
                        std::nth_element(vals.begin(), vals.begin() + ptrdiff_t((vals.size() * 3) / 4), vals.end());
                        const float p75 = vals[(vals.size() * 3) / 4];
                        if (p75 < 32.0f && sd < 14.0)
                            occ[idx] = 1;
                    }
                }
                std::vector<uint8_t> keep_occ(size_t(lw) * size_t(lh), 0);
                std::deque<std::pair<int, int>> q;
                for (int y = int(0.32 * lh); y < lh; ++y) {
                    for (int x = 0; x < lw; ++x) {
                        const size_t idx = size_t(y) * size_t(lw) + size_t(x);
                        if (!occ[idx])
                            continue;
                        const double r = std::hypot(double(x) - cx_l, double(y) - cy_l);
                        if (r >= max_r_l - 8.0) {
                            keep_occ[idx] = 1;
                            q.emplace_back(x, y);
                        }
                    }
                }
                constexpr int kDx[4] = {1, -1, 0, 0};
                constexpr int kDy[4] = {0, 0, 1, -1};
                while (!q.empty()) {
                    const auto [cx0, cy0] = q.front();
                    q.pop_front();
                    for (int d = 0; d < 4; ++d) {
                        const int nx = cx0 + kDx[d];
                        const int ny = cy0 + kDy[d];
                        if (nx < 0 || nx >= lw || ny < int(0.32 * lh) || ny >= lh)
                            continue;
                        const size_t nidx = size_t(ny) * size_t(lw) + size_t(nx);
                        if (occ[nidx] && !keep_occ[nidx]) {
                            keep_occ[nidx] = 1;
                            q.emplace_back(nx, ny);
                        }
                    }
                }
                constexpr int kDilate = 3;
                for (int y = int(0.32 * lh); y < lh; ++y) {
                    for (int x = 0; x < lw; ++x) {
                        if (!keep_occ[size_t(y) * size_t(lw) + size_t(x)])
                            continue;
                        for (int dy = -kDilate; dy <= kDilate; ++dy) {
                            for (int dx = -kDilate; dx <= kDilate; ++dx) {
                                const int nx = x + dx;
                                const int ny = y + dy;
                                if (nx >= 0 && nx < lw && ny >= 0 && ny < lh)
                                    lowres_mask_out[size_t(ny) * size_t(lw) + size_t(nx)] = 0;
                            }
                        }
                    }
                }
            }
        }

        // Upsample to native camera resolution [H, W] uint8 CPU tensor.
        auto mask_t = core::Tensor::empty({size_t(H), size_t(W)}, core::Device::CPU, core::DataType::UInt8);
        uint8_t* dst = mask_t.ptr<uint8_t>();
        const double sx = double(lw) / double(W);
        const double sy = double(lh) / double(H);
        const double max_r_nat = 0.455 * double(std::min(W, H));
        for (int y = 0; y < H; ++y) {
            const int ly = std::clamp(int(y * sy), 0, lh - 1);
            const size_t row_off = size_t(y) * size_t(W);
            const size_t lrow_off = size_t(ly) * size_t(lw);
            for (int x = 0; x < W; ++x) {
                const double r = std::hypot(double(x) - cam.cx, double(y) - cam.cy);
                if (r > max_r_nat) {
                    dst[row_off + size_t(x)] = 0;
                } else {
                    const int lx = std::clamp(int(x * sx), 0, lw - 1);
                    dst[row_off + size_t(x)] = lowres_mask_out[lrow_off + size_t(lx)];
                }
            }
        }
        return mask_t;
    }

    namespace {
        template <typename MapT>
        void appendVoxelMap(
            const MapT& voxels,
            const Eigen::Matrix3f& R_dw_f,
            float* pp,
            float* cp,
            float* np,
            size_t& idx) {
            for (const auto& [key, v] : voxels) {
                (void)key;
                const float inv_c = 1.0f / float(std::max<uint32_t>(1, v.count));
                const Eigen::Vector3f p = R_dw_f * (v.pos_sum * inv_c);
                const Eigen::Vector3f nrm =
                    v.nrm_sum.norm() > 1e-4f ? (R_dw_f * v.nrm_sum.normalized()) : Eigen::Vector3f(0.0f, -1.0f, 0.0f);
                const Eigen::Vector3f col =
                    v.col_weight > 1e-4f ? (v.col_sum / v.col_weight) : Eigen::Vector3f(0.65f, 0.65f, 0.65f);
                pp[3 * idx + 0] = p.x();
                pp[3 * idx + 1] = p.y();
                pp[3 * idx + 2] = p.z();
                cp[3 * idx + 0] = std::clamp(col.x(), 0.0f, 1.0f);
                cp[3 * idx + 1] = std::clamp(col.y(), 0.0f, 1.0f);
                cp[3 * idx + 2] = std::clamp(col.z(), 0.0f, 1.0f);
                np[3 * idx + 0] = nrm.x();
                np[3 * idx + 1] = nrm.y();
                np[3 * idx + 2] = nrm.z();
                ++idx;
            }
        }

        void finalizeSnapshotCloud(
            core::Tensor&& pts,
            core::Tensor&& cols,
            core::Tensor&& nrms,
            const size_t n,
            Snapshot& state) {
            const float* pp = pts.ptr<float>();
            const float* cp = cols.ptr<float>();
            // Lightweight strided subset for state.points/colors so SlamScenePublisher initializes
            // and maintains the live viewport scene immediately.
            const size_t sp_stride = std::max<size_t>(1, n / 4096);
            const size_t n_sp = (n + sp_stride - 1) / sp_stride;
            auto sp_pts = core::Tensor::empty({n_sp, 3}, core::Device::CPU, core::DataType::Float32);
            auto sp_cols = core::Tensor::empty({n_sp, 3}, core::Device::CPU, core::DataType::Float32);
            float* spp = sp_pts.ptr<float>();
            float* scp = sp_cols.ptr<float>();
            size_t sp_idx = 0;
            for (size_t i = 0; i < n && sp_idx < n_sp; i += sp_stride, ++sp_idx) {
                std::memcpy(spp + 3 * sp_idx, pp + 3 * i, 3 * sizeof(float));
                std::memcpy(scp + 3 * sp_idx, cp + 3 * i, 3 * sizeof(float));
            }

            state.points = std::move(sp_pts);
            state.colors = std::move(sp_cols);
            state.map_points = n;
            ++state.bulk_revision;
            state.depth_points = std::move(pts);
            state.depth_colors = std::move(cols);
            state.depth_normals = std::move(nrms);
            state.depth_point_count = n;
            ++state.depth_revision;
            state.depth_completed_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                    .count());
            state.depth_map_version = state.map_version;
            state.depth_surface_stale = false;
            state.depth_surface_map_version_compatible = true;
            state.depth_surface_compatible_map_version = state.map_version;
        }
    } // namespace

    void exportVoxelCloudToSnapshot(
        const std::unordered_map<uint64_t, ColorVoxel>& dense_voxels,
        const Eigen::Matrix3d& R_DW,
        Snapshot& state) {
        const size_t n = dense_voxels.size();
        if (n == 0)
            return;
        auto pts = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        auto cols = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        auto nrms = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        size_t idx = 0;
        appendVoxelMap(dense_voxels, R_DW.cast<float>(), pts.ptr<float>(), cols.ptr<float>(), nrms.ptr<float>(), idx);
        finalizeSnapshotCloud(std::move(pts), std::move(cols), std::move(nrms), n, state);
    }

    void exportVoxelCloudsToSnapshot(
        const std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash>& near_voxels,
        const std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash>& far_voxels,
        const Eigen::Matrix3d& R_DW,
        Snapshot& state) {
        const size_t n = near_voxels.size() + far_voxels.size();
        if (n == 0)
            return;
        auto pts = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        auto cols = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        auto nrms = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        const Eigen::Matrix3f R_dw_f = R_DW.cast<float>();
        size_t idx = 0;
        appendVoxelMap(near_voxels, R_dw_f, pts.ptr<float>(), cols.ptr<float>(), nrms.ptr<float>(), idx);
        appendVoxelMap(far_voxels, R_dw_f, pts.ptr<float>(), cols.ptr<float>(), nrms.ptr<float>(), idx);
        finalizeSnapshotCloud(std::move(pts), std::move(cols), std::move(nrms), n, state);
    }

} // namespace lfs::slam::lidar
