/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/colorized_cloud.hpp"

#include <core/logger.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <numbers>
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
        float& weight_out,
        float* footprint_m_out,
        const double override_circle_radius_fraction) {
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

        const double r_px = std::hypot(u_nat - cam.cx, v_nat - cam.cy);
        double rn = 0.0;
        if (override_circle_radius_fraction > 0.0) {
            const double valid_r = std::max(1.0, override_circle_radius_fraction * double(std::min(cam.width, cam.height)));
            rn = r_px / valid_r;
            if (rn > 1.0)
                return false;
        } else if (override_circle_radius_fraction == 0.0) {
            // Explicit opt-out (e.g. CaptureMaskSpec::enable_lens_circle == false): accept pixels
            // across the full sensor while retaining soft radial center preference in weighting.
            const double half_diag = std::max(1.0, 0.5 * std::hypot(double(cam.width), double(cam.height)));
            rn = std::clamp(r_px / half_diag, 0.0, 1.0);
        } else if (cam.cropped_rectangular_fisheye) {
            const double valid_r = std::max(1.0, cam.validCircleRadiusPx());
            rn = r_px / valid_r;
            if (rn > 1.0)
                return false;
        } else {
            rn = r_px / (0.5 * double(std::min(cam.width, cam.height)));
            if (rn > 0.90)
                return false;
        }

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
        Eigen::Vector3f rgb = (1.0f - fx) * (1.0f - fy) * c00 + fx * (1.0f - fy) * c10 +
                              (1.0f - fx) * fy * c01 + fx * fy * c11;

        // Sky-bleed silhouette guard: when a thin dark twig/branch silhouetted against bright overcast
        // sky lands in a downsampled or slightly offset pixel, the bilinear sample blends bright neutral
        // sky into the branch. Check 3x3 neighbors: a real solid white wall is uniformly bright in 3x3
        // (untouched), whereas a twig against sky has a markedly darker neighbor pixel in 3x3.
        float sky_bleed_penalty = 1.0f;
        const float lum = 0.299f * rgb.x() + 0.587f * rgb.y() + 0.114f * rgb.z();
        const float chroma = std::max({rgb.x(), rgb.y(), rgb.z()}) - std::min({rgb.x(), rgb.y(), rgb.z()});
        if (lum > 0.72f && chroma < 0.14f) {
            float min_lum = lum;
            Eigen::Vector3f darkest = rgb;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const Eigen::Vector3f nb = samplePx(x0 + dx, y0 + dy);
                    const float nl = 0.299f * nb.x() + 0.587f * nb.y() + 0.114f * nb.z();
                    if (nl < min_lum) {
                        min_lum = nl;
                        darkest = nb;
                    }
                }
            }
            if (min_lum < lum - 0.14f) {
                rgb = darkest;
                sky_bleed_penalty = 0.35f;
            }
        }

        // Physical pixel footprint in meters: weight inversely by footprint^2 so close high-res
        // observations (e.g. 1.5m vs 6m -> ~16x higher weight) dominate blurry far views.
        const double f_img = 0.5 * (cam.fx + cam.fy) * (double(img.width) / double(cam.width));
        const float footprint_m = static_cast<float>(dist / std::max(f_img, 1.0));
        if (footprint_m_out != nullptr)
            *footprint_m_out = footprint_m;

        const float center_w = cam.cropped_rectangular_fisheye
                                   ? std::max(0.05f, 1.0f - 0.85f * static_cast<float>(rn))
                                   : std::max(0.05f, 1.0f - static_cast<float>(rn));
        const float inv_fp2 = 1.0f / std::max(footprint_m * footprint_m, 1e-4f);
        rgb_out = rgb;
        weight_out = center_w * std::min(inv_fp2, 1e4f) * sky_bleed_penalty;
        return true;
    }

    core::Tensor buildNativeFisheyeMask(
        const TersusCameraCalibration& cam,
        const std::vector<const PreviewImageBuffer*>& samples,
        std::vector<uint8_t>& lowres_mask_out,
        int& low_w_out,
        int& low_h_out,
        const double override_circle_radius_fraction) {
        const int W = cam.width;
        const int H = cam.height;
        const double eff_frac = override_circle_radius_fraction > 0.0
                                    ? override_circle_radius_fraction
                                    : cam.circle_radius_fraction;
        int default_lw = 364;
        int default_lh = 364;
        if (W > 0 && H > 0 && W != H) {
            if (W >= H) {
                default_lw = 364;
                default_lh = std::max(32, int(std::lround(364.0 * double(H) / double(W))));
            } else {
                default_lh = 364;
                default_lw = std::max(32, int(std::lround(364.0 * double(W) / double(H))));
            }
        }
        const int lw = (!samples.empty() && samples[0]->width > 0) ? samples[0]->width : default_lw;
        const int lh = (!samples.empty() && samples[0]->height > 0) ? samples[0]->height : default_lh;
        low_w_out = lw;
        low_h_out = lh;
        lowres_mask_out.assign(size_t(lw) * size_t(lh), 255);

        const double cx_l = cam.cx * double(lw) / double(W);
        const double cy_l = cam.cy * double(lh) / double(H);
        const double max_r_l = eff_frac * double(std::min(lw, lh));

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
        const double max_r_nat = eff_frac * double(std::min(W, H));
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
        [[nodiscard]] inline uint64_t coarseKeyFromPacked(const uint64_t key) noexcept {
            constexpr uint64_t kMask = (1ULL << 21) - 1ULL;
            constexpr int64_t kBias = 1LL << 20;
            const int64_t ix = static_cast<int64_t>((key >> 42) & kMask) - kBias;
            const int64_t iy = static_cast<int64_t>((key >> 21) & kMask) - kBias;
            const int64_t iz = static_cast<int64_t>(key & kMask) - kBias;
            return packVoxelKey(ix >> 2, iy >> 2, iz >> 2);
        }

        template <typename MapT>
        [[nodiscard]] bool hasAnyReflectivity(const MapT& voxels) noexcept {
            for (const auto& [_, v] : voxels) {
                if (v.refl_count > 0u)
                    return true;
            }
            return false;
        }

        template <typename MapT>
        void appendVoxelMap(
            const MapT& voxels,
            const Eigen::Matrix3f& R_dw_f,
            float* pp,
            float* cp,
            float* np,
            float* rp,
            size_t& idx,
            const std::unordered_map<uint64_t, uint32_t, VoxelKeyHash>* coarse_counts = nullptr,
            const uint32_t min_coarse_hits = 3u) {
            for (const auto& [key, v] : voxels) {
                if (coarse_counts != nullptr && v.count <= 1u) {
                    const auto cit = coarse_counts->find(coarseKeyFromPacked(key));
                    if (cit == coarse_counts->end() || cit->second < min_coarse_hits)
                        continue;
                }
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
                if (rp != nullptr) {
                    const float mean_r = v.refl_count > 0u ? (v.refl_sum / float(v.refl_count)) : 0.0f;
                    rp[idx] = std::clamp(mean_r * (1.0f / 255.0f), 0.0f, 1.0f);
                }
                ++idx;
            }
        }

        template <typename MapT>
        [[nodiscard]] std::unordered_map<uint64_t, uint32_t, VoxelKeyHash> buildCoarseSupportMap(
            const MapT& voxels) {
            std::unordered_map<uint64_t, uint32_t, VoxelKeyHash> coarse;
            coarse.reserve(voxels.size() / 4 + 16);
            for (const auto& [key, _] : voxels) {
                auto& hits = coarse[coarseKeyFromPacked(key)];
                if (hits < UINT32_MAX)
                    ++hits;
            }
            return coarse;
        }

        template <typename MapT>
        [[nodiscard]] size_t countSupportedVoxels(
            const MapT& voxels,
            const std::unordered_map<uint64_t, uint32_t, VoxelKeyHash>& coarse,
            const uint32_t min_coarse_hits) {
            size_t kept = 0;
            for (const auto& [key, v] : voxels) {
                if (v.count >= 2u) {
                    ++kept;
                    continue;
                }
                const auto cit = coarse.find(coarseKeyFromPacked(key));
                if (cit != coarse.end() && cit->second >= min_coarse_hits)
                    ++kept;
            }
            return kept;
        }

        void finalizeSnapshotCloud(
            core::Tensor&& pts,
            core::Tensor&& cols,
            core::Tensor&& nrms,
            core::Tensor&& refls,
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
            state.depth_reflectivity = std::move(refls);
            state.depth_point_count = n;
            ++state.depth_revision;
            ++state.depth_updates;
            state.depth_completed_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                    .count());
            state.depth_map_version = state.map_version;
            state.depth_warp_epoch = state.map_warp_epoch;
            state.depth_surface_stale = false;
            state.depth_surface_map_version_compatible = true;
            state.depth_surface_compatible_map_version = state.map_version;
        }
    } // namespace

    // --- LiveDenseCloud::FlatU32Table ---

    void LiveDenseCloud::FlatU32Table::reserve(const size_t expected_entries) {
        size_t cap = 16;
        const size_t target = (expected_entries * 10) / 6 + 16;
        while (cap < target)
            cap <<= 1;
        if (cap > keys.size())
            rehash(cap);
    }

    void LiveDenseCloud::FlatU32Table::clear() {
        std::fill(keys.begin(), keys.end(), kEmptyKey);
        count = 0;
    }

    void LiveDenseCloud::FlatU32Table::release() {
        keys.clear();
        keys.shrink_to_fit();
        values.clear();
        values.shrink_to_fit();
        count = 0;
        mask = 0;
    }

    void LiveDenseCloud::FlatU32Table::rehash(const size_t new_cap) {
        std::vector<uint64_t> old_keys = std::move(keys);
        std::vector<uint32_t> old_values = std::move(values);
        keys.assign(new_cap, kEmptyKey);
        values.assign(new_cap, 0u);
        mask = new_cap - 1;
        count = 0;
        const VoxelKeyHash hasher{};
        for (size_t i = 0; i < old_keys.size(); ++i) {
            const uint64_t k = old_keys[i];
            if (k == kEmptyKey)
                continue;
            size_t slot = hasher(k) & mask;
            while (keys[slot] != kEmptyKey)
                slot = (slot + 1) & mask;
            keys[slot] = k;
            values[slot] = old_values[i];
            ++count;
        }
    }

    uint32_t* LiveDenseCloud::FlatU32Table::find(const uint64_t key) noexcept {
        if (keys.empty())
            return nullptr;
        size_t slot = VoxelKeyHash{}(key)&mask;
        while (true) {
            const uint64_t cur = keys[slot];
            if (cur == key)
                return &values[slot];
            if (cur == kEmptyKey)
                return nullptr;
            slot = (slot + 1) & mask;
        }
    }

    const uint32_t* LiveDenseCloud::FlatU32Table::find(const uint64_t key) const noexcept {
        if (keys.empty())
            return nullptr;
        size_t slot = VoxelKeyHash{}(key)&mask;
        while (true) {
            const uint64_t cur = keys[slot];
            if (cur == key)
                return &values[slot];
            if (cur == kEmptyKey)
                return nullptr;
            slot = (slot + 1) & mask;
        }
    }

    std::pair<uint32_t&, bool> LiveDenseCloud::FlatU32Table::emplace(
        const uint64_t key, const uint32_t default_val) {
        if (keys.empty() || (count + 1) * 10 >= keys.size() * 6)
            rehash(keys.empty() ? 1024 : keys.size() * 2);
        size_t slot = VoxelKeyHash{}(key)&mask;
        while (true) {
            const uint64_t cur = keys[slot];
            if (cur == key)
                return {values[slot], false};
            if (cur == kEmptyKey) {
                keys[slot] = key;
                values[slot] = default_val;
                ++count;
                return {values[slot], true};
            }
            slot = (slot + 1) & mask;
        }
    }

    // --- LiveDenseCloud ---

    LiveDenseCloud::LiveDenseCloud(const double initial_voxel_m, const size_t max_voxels, const Eigen::Matrix3d& R_DW)
        : voxel_size_(std::max(1e-3, initial_voxel_m)),
          inv_voxel_(1.0 / voxel_size_),
          max_voxels_(std::max<size_t>(64, max_voxels)),
          R_dw_f_(R_DW.cast<float>()) {
        const size_t initial_hint = std::min<size_t>(max_voxels_, 262144);
        voxels_.reserve(initial_hint);
        fine_table_.reserve(initial_hint);
        coarse_table_.reserve(initial_hint / 4 + 1024);
        int device_count = 0;
        use_cuda_ = (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0);
    }

    LiveDenseCloud::~LiveDenseCloud() = default;

    void LiveDenseCloud::emitVoxel(LiveVoxel& v) {
        v.emitted_index = static_cast<uint32_t>(emitted_count_++);
        if (full_rebuild_needed_)
            return;
        const float inv_c = 1.0f / float(std::max<uint32_t>(1u, v.count));
        const Eigen::Vector3f p = R_dw_f_ * (v.pos_sum * inv_c);
        const Eigen::Vector3f nrm =
            v.nrm_sum.norm() > 1e-4f ? (R_dw_f_ * v.nrm_sum.normalized()) : Eigen::Vector3f(0.0f, -1.0f, 0.0f);
        const Eigen::Vector3f col =
            v.col_weight > 1e-4f ? (v.col_sum / v.col_weight) : Eigen::Vector3f(0.65f, 0.65f, 0.65f);
        pending_pts_.push_back(p.x());
        pending_pts_.push_back(p.y());
        pending_pts_.push_back(p.z());
        pending_cols_.push_back(std::clamp(col.x(), 0.0f, 1.0f));
        pending_cols_.push_back(std::clamp(col.y(), 0.0f, 1.0f));
        pending_cols_.push_back(std::clamp(col.z(), 0.0f, 1.0f));
        pending_nrms_.push_back(nrm.x());
        pending_nrms_.push_back(nrm.y());
        pending_nrms_.push_back(nrm.z());
    }

    void LiveDenseCloud::insertScan(
        const std::vector<Eigen::Vector3d>& world_pts,
        const Eigen::Vector3d& sensor_pos_world,
        const ColorSamplerFn& sample_color,
        const bool has_camera_preview) {
        if (world_pts.empty())
            return;
        touched_.clear();
        touched_.reserve(world_pts.size());

        // Pass 1: accumulate into fine + coarse spatial hash tables.
        for (const auto& pw : world_pts) {
            if (!pw.allFinite())
                continue;
            const int64_t ix = static_cast<int64_t>(std::floor(pw.x() * inv_voxel_));
            const int64_t iy = static_cast<int64_t>(std::floor(pw.y() * inv_voxel_));
            const int64_t iz = static_cast<int64_t>(std::floor(pw.z() * inv_voxel_));
            const uint64_t fkey = packVoxelKey(ix, iy, iz);
            const uint64_t ckey = packVoxelKey(ix >> 2, iy >> 2, iz >> 2);

            auto [v_idx, inserted] = fine_table_.emplace(fkey, static_cast<uint32_t>(voxels_.size()));
            if (inserted) {
                voxels_.emplace_back();
                auto [c_hits, _] = coarse_table_.emplace(ckey, 0u);
                if (c_hits < UINT32_MAX)
                    ++c_hits;
            }
            auto& v = voxels_[v_idx];
            v.pos_sum += pw.cast<float>();
            ++v.count;
            const Eigen::Vector3d view_dir = sensor_pos_world - pw;
            const double view_norm = view_dir.norm();
            if (view_norm > 1e-6)
                v.nrm_sum += (view_dir / view_norm).cast<float>();
            if (sample_color && v.emitted_index == kUnemitted)
                sample_color(pw, v.col_sum, v.col_weight, v.best_footprint_m);
            if (v.emitted_index == kUnemitted) {
                touched_.emplace_back(v_idx, ckey);
            } else if (recent_obs_pts_.size() < kMaxIncrementalSparsePoints * 3) {
                const Eigen::Vector3f pd = R_dw_f_ * pw.cast<float>();
                const Eigen::Vector3f col =
                    v.col_weight > 1e-4f ? (v.col_sum / v.col_weight) : Eigen::Vector3f(0.65f, 0.65f, 0.65f);
                recent_obs_pts_.push_back(pd.x());
                recent_obs_pts_.push_back(pd.y());
                recent_obs_pts_.push_back(pd.z());
                recent_obs_cols_.push_back(std::clamp(col.x(), 0.0f, 1.0f));
                recent_obs_cols_.push_back(std::clamp(col.y(), 0.0f, 1.0f));
                recent_obs_cols_.push_back(std::clamp(col.z(), 0.0f, 1.0f));
            }
        }

        // Pass 2: promote voxels backed by multi-scan observations or coarse neighborhood support.
        for (const auto& [v_idx, ckey] : touched_) {
            auto& v = voxels_[v_idx];
            if (v.emitted_index != kUnemitted)
                continue;
            const uint32_t* c_ptr = coarse_table_.find(ckey);
            const uint32_t coarse_support = c_ptr ? *c_ptr : 0u;
            const bool geometrically_supported = (v.count >= 2u) || (coarse_support >= 4u);
            if (!geometrically_supported)
                continue;
            if (has_camera_preview && v.col_weight <= 1e-4f && v.count < 3u && coarse_support < 8u)
                continue;
            emitVoxel(v);
        }

        // Pass 3: keep memory bounded without ever stopping accumulation.
        if (emitted_count_ >= max_voxels_) {
            coarsen();
        } else if (voxels_.size() >= max_voxels_ + std::max<size_t>(max_voxels_ / 2, 16384)) {
            pruneTentative();
        }
    }

    void LiveDenseCloud::coarsen() {
        const size_t target_headroom = std::max<size_t>(1, (max_voxels_ * 9) / 10);
        constexpr double kMaxVoxelM = 2.0;

        do {
            voxel_size_ = std::min(kMaxVoxelM, voxel_size_ * std::numbers::sqrt2);
            inv_voxel_ = 1.0 / voxel_size_;
            ++coarsen_count_;

            fine_table_.clear();
            coarse_table_.clear();
            std::vector<LiveVoxel> merged;
            merged.reserve(emitted_count_ / 2 + 1024);

            for (const auto& v : voxels_) {
                if (v.emitted_index == kUnemitted || v.count == 0u)
                    continue;
                const Eigen::Vector3d p = (v.pos_sum / float(v.count)).cast<double>();
                const int64_t ix = static_cast<int64_t>(std::floor(p.x() * inv_voxel_));
                const int64_t iy = static_cast<int64_t>(std::floor(p.y() * inv_voxel_));
                const int64_t iz = static_cast<int64_t>(std::floor(p.z() * inv_voxel_));
                const uint64_t fkey = packVoxelKey(ix, iy, iz);
                const uint64_t ckey = packVoxelKey(ix >> 2, iy >> 2, iz >> 2);

                auto [m_idx, inserted] = fine_table_.emplace(fkey, static_cast<uint32_t>(merged.size()));
                if (inserted) {
                    LiveVoxel mv = v;
                    mv.emitted_index = m_idx;
                    merged.push_back(mv);
                    auto [c_hits, _] = coarse_table_.emplace(ckey, 0u);
                    if (c_hits < UINT32_MAX)
                        ++c_hits;
                } else {
                    auto& mv = merged[m_idx];
                    mv.pos_sum += v.pos_sum;
                    mv.nrm_sum += v.nrm_sum;
                    if (v.col_weight > 0.0f) {
                        const Eigen::Vector3f v_rgb = v.col_sum / v.col_weight;
                        fuseVoxelColorSample(mv.col_sum, mv.col_weight, mv.best_footprint_m,
                                             v_rgb, v.col_weight, v.best_footprint_m);
                    }
                    mv.count += v.count;
                }
            }

            voxels_.swap(merged);
            emitted_count_ = voxels_.size();
        } while (emitted_count_ >= target_headroom && voxel_size_ < kMaxVoxelM);

        pending_pts_.clear();
        pending_cols_.clear();
        pending_nrms_.clear();
        uploaded_count_ = 0;
        full_rebuild_needed_ = true;
        LOG_INFO("LiveDenseCloud: adaptively coarsened live grid to {:.1f} cm ({} voxels retained, pass {})",
                 voxel_size_ * 100.0, emitted_count_, coarsen_count_);
    }

    void LiveDenseCloud::pruneTentative() {
        fine_table_.clear();
        coarse_table_.clear();
        std::vector<LiveVoxel> kept;
        kept.reserve(emitted_count_ + 1024);

        for (const auto& v : voxels_) {
            if (v.emitted_index == kUnemitted || v.count == 0u)
                continue;
            const Eigen::Vector3d p = (v.pos_sum / float(v.count)).cast<double>();
            const int64_t ix = static_cast<int64_t>(std::floor(p.x() * inv_voxel_));
            const int64_t iy = static_cast<int64_t>(std::floor(p.y() * inv_voxel_));
            const int64_t iz = static_cast<int64_t>(std::floor(p.z() * inv_voxel_));
            const uint64_t fkey = packVoxelKey(ix, iy, iz);
            const uint64_t ckey = packVoxelKey(ix >> 2, iy >> 2, iz >> 2);

            auto [k_idx, inserted] = fine_table_.emplace(fkey, static_cast<uint32_t>(kept.size()));
            if (inserted) {
                kept.push_back(v);
                auto [c_hits, _] = coarse_table_.emplace(ckey, 0u);
                if (c_hits < UINT32_MAX)
                    ++c_hits;
            } else {
                // Should not happen since keys were unique, but guard defensively.
                kept[k_idx].pos_sum += v.pos_sum;
                kept[k_idx].nrm_sum += v.nrm_sum;
                if (v.col_weight > 0.0f) {
                    const Eigen::Vector3f v_rgb = v.col_sum / v.col_weight;
                    fuseVoxelColorSample(kept[k_idx].col_sum, kept[k_idx].col_weight, kept[k_idx].best_footprint_m,
                                         v_rgb, v.col_weight, v.best_footprint_m);
                }
                kept[k_idx].count += v.count;
            }
        }
        voxels_.swap(kept);
    }

    bool LiveDenseCloud::growStorage(const size_t min_capacity, const size_t keep_count) {
        const size_t new_cap = std::max(min_capacity, std::max<size_t>(storage_capacity_ * 2, 65536));
        const core::Device dev = use_cuda_ ? core::Device::CUDA : core::Device::CPU;
        auto new_pts = core::Tensor::empty({new_cap, size_t{3}}, dev, core::DataType::Float32);
        auto new_cols = core::Tensor::empty({new_cap, size_t{3}}, dev, core::DataType::Float32);
        auto new_nrms = core::Tensor::empty({new_cap, size_t{3}}, dev, core::DataType::Float32);
        if (!new_pts.is_valid() || !new_cols.is_valid() || !new_nrms.is_valid()) {
            LOG_ERROR("LiveDenseCloud: failed to allocate storage for {} points", new_cap);
            return false;
        }

        if (keep_count > 0 && pts_storage_.is_valid() && cols_storage_.is_valid() && nrms_storage_.is_valid()) {
            const size_t bytes = keep_count * 3 * sizeof(float);
            if (use_cuda_) {
                const cudaStream_t stream = new_pts.stream();
                const cudaError_t e1 = cudaMemcpyAsync(new_pts.ptr<float>(), pts_storage_.ptr<float>(), bytes,
                                                       cudaMemcpyDeviceToDevice, stream);
                const cudaError_t e2 = cudaMemcpyAsync(new_cols.ptr<float>(), cols_storage_.ptr<float>(), bytes,
                                                       cudaMemcpyDeviceToDevice, stream);
                const cudaError_t e3 = cudaMemcpyAsync(new_nrms.ptr<float>(), nrms_storage_.ptr<float>(), bytes,
                                                       cudaMemcpyDeviceToDevice, stream);
                const cudaError_t es = cudaStreamSynchronize(stream);
                if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || es != cudaSuccess) {
                    LOG_ERROR("LiveDenseCloud: device-to-device grow copy failed ({}, {}, {}, sync={})",
                              cudaGetErrorString(e1), cudaGetErrorString(e2), cudaGetErrorString(e3),
                              cudaGetErrorString(es));
                    return false;
                }
            } else {
                std::memcpy(new_pts.ptr<float>(), pts_storage_.ptr<float>(), bytes);
                std::memcpy(new_cols.ptr<float>(), cols_storage_.ptr<float>(), bytes);
                std::memcpy(new_nrms.ptr<float>(), nrms_storage_.ptr<float>(), bytes);
            }
        }

        pts_storage_ = std::move(new_pts);
        cols_storage_ = std::move(new_cols);
        nrms_storage_ = std::move(new_nrms);
        storage_capacity_ = new_cap;
        return true;
    }

    bool LiveDenseCloud::uploadRange(
        const size_t dst_offset,
        const float* const pts,
        const float* const cols,
        const float* const nrms,
        const size_t count) {
        if (count == 0)
            return true;
        if (!pts_storage_.is_valid() || !cols_storage_.is_valid() || !nrms_storage_.is_valid())
            return false;
        const size_t elem_off = dst_offset * 3;
        const size_t bytes = count * 3 * sizeof(float);
        if (use_cuda_) {
            const cudaStream_t stream = pts_storage_.stream();
            const cudaError_t e1 =
                cudaMemcpyAsync(pts_storage_.ptr<float>() + elem_off, pts, bytes, cudaMemcpyHostToDevice, stream);
            const cudaError_t e2 =
                cudaMemcpyAsync(cols_storage_.ptr<float>() + elem_off, cols, bytes, cudaMemcpyHostToDevice, stream);
            const cudaError_t e3 =
                cudaMemcpyAsync(nrms_storage_.ptr<float>() + elem_off, nrms, bytes, cudaMemcpyHostToDevice, stream);
            const cudaError_t es = cudaStreamSynchronize(stream);
            if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || es != cudaSuccess) {
                LOG_ERROR("LiveDenseCloud: host-to-device upload failed ({}, {}, {}, sync={})",
                          cudaGetErrorString(e1), cudaGetErrorString(e2), cudaGetErrorString(e3),
                          cudaGetErrorString(es));
                return false;
            }
        } else {
            std::memcpy(pts_storage_.ptr<float>() + elem_off, pts, bytes);
            std::memcpy(cols_storage_.ptr<float>() + elem_off, cols, bytes);
            std::memcpy(nrms_storage_.ptr<float>() + elem_off, nrms, bytes);
        }
        return true;
    }

    void LiveDenseCloud::attachNativeSnapshot(Snapshot& state, const size_t count) const {
        auto wrap = [count, cap = storage_capacity_](const core::Tensor& storage) {
            auto owner = std::make_shared<core::Tensor>(storage);
            void* const ptr = owner->data_ptr();
            return core::Tensor::from_external_owner(
                ptr, {count, size_t{3}},
                storage.device(), storage.dtype(), std::move(owner), cap,
                storage.stream(), "slam.native_dense");
        };
        state.depth_points = wrap(pts_storage_);
        state.depth_colors = wrap(cols_storage_);
        state.depth_normals = wrap(nrms_storage_);
    }

    void LiveDenseCloud::rebuildSparseReservoir(
        const float* const pts, const float* const cols, const size_t n) {
        sparse_pts_.clear();
        sparse_cols_.clear();
        if (n == 0)
            return;
        const size_t n_sp = std::min(kMaxSparsePoints, n);
        sparse_pts_.resize(n_sp * 3);
        sparse_cols_.resize(n_sp * 3);
        for (size_t k = 0; k < n_sp; ++k) {
            const size_t idx = (n_sp == 1) ? (n - 1) : ((k * (n - 1)) / (n_sp - 1));
            std::memcpy(sparse_pts_.data() + 3 * k, pts + 3 * idx, 3 * sizeof(float));
            std::memcpy(sparse_cols_.data() + 3 * k, cols + 3 * idx, 3 * sizeof(float));
        }
    }

    void LiveDenseCloud::appendSparseReservoir(
        const float* const pts, const float* const cols, const size_t n) {
        if (n == 0)
            return;
        const size_t add_n = std::min(kMaxIncrementalSparsePoints, n);
        const size_t prev_n = sparse_pts_.size() / 3;
        // Endpoint-inclusive stratified thinning on the historical prefix while preserving recent frontier density.
        if (prev_n + add_n > kMaxSparsePoints && prev_n > 0) {
            const size_t keep_recent = std::min(prev_n, kMaxSparsePoints / 4);
            const size_t old_n = prev_n - keep_recent;
            const size_t target_old =
                (kMaxSparsePoints > keep_recent + add_n) ? (kMaxSparsePoints - keep_recent - add_n) : size_t{0};
            const size_t keep_old = std::min(old_n, target_old);
            for (size_t k = 0; k < keep_old; ++k) {
                const size_t src = (keep_old == 1) ? (old_n - 1) : ((k * (old_n - 1)) / (keep_old - 1));
                if (k != src) {
                    std::memcpy(sparse_pts_.data() + 3 * k, sparse_pts_.data() + 3 * src, 3 * sizeof(float));
                    std::memcpy(sparse_cols_.data() + 3 * k, sparse_cols_.data() + 3 * src, 3 * sizeof(float));
                }
            }
            if (keep_recent > 0) {
                std::memmove(sparse_pts_.data() + 3 * keep_old, sparse_pts_.data() + 3 * old_n,
                             keep_recent * 3 * sizeof(float));
                std::memmove(sparse_cols_.data() + 3 * keep_old, sparse_cols_.data() + 3 * old_n,
                             keep_recent * 3 * sizeof(float));
            }
            sparse_pts_.resize((keep_old + keep_recent) * 3);
            sparse_cols_.resize((keep_old + keep_recent) * 3);
        }
        const size_t room =
            kMaxSparsePoints > (sparse_pts_.size() / 3) ? (kMaxSparsePoints - (sparse_pts_.size() / 3)) : 0;
        const size_t actual_add = std::min(add_n, room);
        if (actual_add == 0)
            return;
        const size_t base = sparse_pts_.size() / 3;
        sparse_pts_.resize((base + actual_add) * 3);
        sparse_cols_.resize((base + actual_add) * 3);
        for (size_t k = 0; k < actual_add; ++k) {
            const size_t idx = (actual_add == 1) ? (n - 1) : ((k * (n - 1)) / (actual_add - 1));
            std::memcpy(sparse_pts_.data() + 3 * (base + k), pts + 3 * idx, 3 * sizeof(float));
            std::memcpy(sparse_cols_.data() + 3 * (base + k), cols + 3 * idx, 3 * sizeof(float));
        }
    }

    void LiveDenseCloud::publishSparseReservoir(Snapshot& state) {
        const size_t n_sp = sparse_pts_.size() / 3;
        if (n_sp == 0)
            return;
        auto sp_pts = core::Tensor::empty({n_sp, size_t{3}}, core::Device::CPU, core::DataType::Float32);
        auto sp_cols = core::Tensor::empty({n_sp, size_t{3}}, core::Device::CPU, core::DataType::Float32);
        std::memcpy(sp_pts.ptr<float>(), sparse_pts_.data(), n_sp * 3 * sizeof(float));
        std::memcpy(sp_cols.ptr<float>(), sparse_cols_.data(), n_sp * 3 * sizeof(float));
        state.points = std::move(sp_pts);
        state.colors = std::move(sp_cols);
        ++state.bulk_revision;
    }

    void LiveDenseCloud::publishToSnapshot(Snapshot& state) {
        if (emitted_count_ == 0)
            return;

        if (!full_rebuild_needed_ && emitted_count_ == uploaded_count_) {
            if (!recent_obs_pts_.empty()) {
                appendSparseReservoir(recent_obs_pts_.data(), recent_obs_cols_.data(), recent_obs_pts_.size() / 3);
                recent_obs_pts_.clear();
                recent_obs_cols_.clear();
                publishSparseReservoir(state);
            }
            state.map_points = emitted_count_;
            state.depth_point_count = emitted_count_;
            return;
        }

        const bool can_incremental =
            !full_rebuild_needed_ && uploaded_count_ > 0 && emitted_count_ > uploaded_count_ &&
            pts_storage_.is_valid() && cols_storage_.is_valid() && nrms_storage_.is_valid() &&
            pending_pts_.size() == (emitted_count_ - uploaded_count_) * 3 &&
            pending_cols_.size() == pending_pts_.size() &&
            pending_nrms_.size() == pending_pts_.size();

        if (can_incremental) {
            const size_t delta = emitted_count_ - uploaded_count_;
            if (emitted_count_ > storage_capacity_ && !growStorage(emitted_count_, uploaded_count_)) {
                full_rebuild_needed_ = true;
                return;
            }
            if (!uploadRange(uploaded_count_, pending_pts_.data(), pending_cols_.data(), pending_nrms_.data(), delta)) {
                full_rebuild_needed_ = true;
                return;
            }
            appendSparseReservoir(pending_pts_.data(), pending_cols_.data(), delta);
            if (!recent_obs_pts_.empty()) {
                appendSparseReservoir(recent_obs_pts_.data(), recent_obs_cols_.data(), recent_obs_pts_.size() / 3);
                recent_obs_pts_.clear();
                recent_obs_cols_.clear();
            }
            uploaded_count_ = emitted_count_;
            pending_pts_.clear();
            pending_cols_.clear();
            pending_nrms_.clear();

            publishSparseReservoir(state);
            attachNativeSnapshot(state, emitted_count_);
            // Keep state.depth_revision unchanged so SlamScenePublisher takes the O(delta) append path.
            ++state.depth_updates;
        } else {
            std::vector<float> host_pts(emitted_count_ * 3);
            std::vector<float> host_cols(emitted_count_ * 3);
            std::vector<float> host_nrms(emitted_count_ * 3);
            size_t out_idx = 0;
            for (auto& v : voxels_) {
                if (v.emitted_index == kUnemitted || v.count == 0u)
                    continue;
                v.emitted_index = static_cast<uint32_t>(out_idx);
                const float inv_c = 1.0f / float(std::max<uint32_t>(1u, v.count));
                const Eigen::Vector3f p = R_dw_f_ * (v.pos_sum * inv_c);
                const Eigen::Vector3f nrm =
                    v.nrm_sum.norm() > 1e-4f ? (R_dw_f_ * v.nrm_sum.normalized()) : Eigen::Vector3f(0.0f, -1.0f, 0.0f);
                const Eigen::Vector3f col =
                    v.col_weight > 1e-4f ? (v.col_sum / v.col_weight) : Eigen::Vector3f(0.65f, 0.65f, 0.65f);
                host_pts[3 * out_idx + 0] = p.x();
                host_pts[3 * out_idx + 1] = p.y();
                host_pts[3 * out_idx + 2] = p.z();
                host_cols[3 * out_idx + 0] = std::clamp(col.x(), 0.0f, 1.0f);
                host_cols[3 * out_idx + 1] = std::clamp(col.y(), 0.0f, 1.0f);
                host_cols[3 * out_idx + 2] = std::clamp(col.z(), 0.0f, 1.0f);
                host_nrms[3 * out_idx + 0] = nrm.x();
                host_nrms[3 * out_idx + 1] = nrm.y();
                host_nrms[3 * out_idx + 2] = nrm.z();
                ++out_idx;
            }
            emitted_count_ = out_idx;
            if (emitted_count_ == 0)
                return;

            // Allocate fresh storage on full rebuild so any older Snapshot owner stays immutable.
            storage_capacity_ = 0;
            if (!growStorage(emitted_count_ + emitted_count_ / 2, 0)) {
                full_rebuild_needed_ = true;
                return;
            }
            if (!uploadRange(0, host_pts.data(), host_cols.data(), host_nrms.data(), emitted_count_)) {
                full_rebuild_needed_ = true;
                return;
            }
            uploaded_count_ = emitted_count_;
            full_rebuild_needed_ = false;
            pending_pts_.clear();
            pending_cols_.clear();
            pending_nrms_.clear();
            recent_obs_pts_.clear();
            recent_obs_cols_.clear();

            rebuildSparseReservoir(host_pts.data(), host_cols.data(), emitted_count_);
            publishSparseReservoir(state);
            attachNativeSnapshot(state, emitted_count_);
            ++state.depth_revision;
            ++state.depth_updates;
        }

        state.map_points = emitted_count_;
        state.depth_point_count = emitted_count_;
        state.depth_completed_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
        state.depth_map_version = state.map_version;
        state.depth_warp_epoch = state.map_warp_epoch;
        state.depth_surface_stale = false;
        state.depth_surface_map_version_compatible = true;
        state.depth_surface_compatible_map_version = state.map_version;
    }

    void LiveDenseCloud::clear() {
        voxels_.clear();
        voxels_.shrink_to_fit();
        fine_table_.release();
        coarse_table_.release();
        touched_.clear();
        touched_.shrink_to_fit();
        pending_pts_.clear();
        pending_pts_.shrink_to_fit();
        pending_cols_.clear();
        pending_cols_.shrink_to_fit();
        pending_nrms_.clear();
        pending_nrms_.shrink_to_fit();
        sparse_pts_.clear();
        sparse_pts_.shrink_to_fit();
        sparse_cols_.clear();
        sparse_cols_.shrink_to_fit();
        recent_obs_pts_.clear();
        recent_obs_pts_.shrink_to_fit();
        recent_obs_cols_.clear();
        recent_obs_cols_.shrink_to_fit();
        pts_storage_ = {};
        cols_storage_ = {};
        nrms_storage_ = {};
        storage_capacity_ = 0;
        uploaded_count_ = 0;
        emitted_count_ = 0;
        full_rebuild_needed_ = true;
    }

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
        const bool emit_refl = hasAnyReflectivity(dense_voxels);
        core::Tensor refls = emit_refl
                                 ? core::Tensor::empty({n}, core::Device::CPU, core::DataType::Float32)
                                 : core::Tensor{};
        size_t idx = 0;
        appendVoxelMap(dense_voxels, R_DW.cast<float>(), pts.ptr<float>(), cols.ptr<float>(), nrms.ptr<float>(),
                       emit_refl ? refls.ptr<float>() : nullptr, idx);
        finalizeSnapshotCloud(std::move(pts), std::move(cols), std::move(nrms), std::move(refls), n, state);
    }

    void exportVoxelCloudsToSnapshot(
        const std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash>& near_voxels,
        const std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash>& far_voxels,
        const Eigen::Matrix3d& R_DW,
        Snapshot& state) {
        const size_t raw_n = near_voxels.size() + far_voxels.size();
        if (raw_n == 0)
            return;

        // Filter isolated single-hit floating noise voxels using per-tier 4x coarse-cell support.
        constexpr uint32_t kMinCoarseHits = 3u;
        const bool filter_near = near_voxels.size() >= 64;
        const bool filter_far = far_voxels.size() >= 64;
        std::unordered_map<uint64_t, uint32_t, VoxelKeyHash> near_coarse;
        std::unordered_map<uint64_t, uint32_t, VoxelKeyHash> far_coarse;
        size_t kept_near = near_voxels.size();
        size_t kept_far = far_voxels.size();
        if (filter_near) {
            near_coarse = buildCoarseSupportMap(near_voxels);
            kept_near = countSupportedVoxels(near_voxels, near_coarse, kMinCoarseHits);
        }
        if (filter_far) {
            far_coarse = buildCoarseSupportMap(far_voxels);
            kept_far = countSupportedVoxels(far_voxels, far_coarse, kMinCoarseHits);
        }
        const bool use_near_filter = filter_near && kept_near > 0;
        const bool use_far_filter = filter_far && kept_far > 0;
        const size_t n = (use_near_filter ? kept_near : near_voxels.size()) +
                         (use_far_filter ? kept_far : far_voxels.size());
        if (n == 0)
            return;
        if (n < raw_n) {
            LOG_INFO("Stage 6 voxel denoiser: kept {} / {} voxels (removed {} isolated specks)",
                     n, raw_n, raw_n - n);
        }

        auto pts = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        auto cols = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        auto nrms = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        const bool emit_refl = hasAnyReflectivity(near_voxels) || hasAnyReflectivity(far_voxels);
        core::Tensor refls = emit_refl
                                 ? core::Tensor::empty({n}, core::Device::CPU, core::DataType::Float32)
                                 : core::Tensor{};
        float* rp = emit_refl ? refls.ptr<float>() : nullptr;
        const Eigen::Matrix3f R_dw_f = R_DW.cast<float>();
        size_t idx = 0;
        appendVoxelMap(near_voxels, R_dw_f, pts.ptr<float>(), cols.ptr<float>(), nrms.ptr<float>(), rp, idx,
                       use_near_filter ? &near_coarse : nullptr, kMinCoarseHits);
        appendVoxelMap(far_voxels, R_dw_f, pts.ptr<float>(), cols.ptr<float>(), nrms.ptr<float>(), rp, idx,
                       use_far_filter ? &far_coarse : nullptr, kMinCoarseHits);
        finalizeSnapshotCloud(std::move(pts), std::move(cols), std::move(nrms), std::move(refls), idx, state);
    }

} // namespace lfs::slam::lidar
