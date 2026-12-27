/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Immutable multiscale camera free-space clearance builder.
//
// Attribution: Inspired by SERV (Signed Evidence Ratio Voting) by Juan Rafael Salas Molina:
//   Project page: https://juanrafaelsalas.github.io/serv/
//   Repository:   https://github.com/JuanRafaelSalas/LichtFeld-Studio (branch `serv`)
//   Paper:        https://juanrafaelsalas.github.io/serv/paper/serv.pdf

#include "camera_clearance.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "nanoflann.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <unordered_map>

namespace lfs::training {
    namespace {

        using mrnf_strategy::CameraClearanceParams;
        using mrnf_strategy::CameraClearanceRange;
        using mrnf_strategy::CameraClearanceSphere;

        constexpr size_t kMinCameras = 4;
        constexpr size_t kMinLandmarks = 64;
        constexpr size_t kLandmarkNeighbors = 48;
        constexpr size_t kMinNearNeighborRank = 4;     // >= 5th nearest landmark (0-indexed) resists isolated outliers
        constexpr float kNearLandmarkFraction = 0.65f; // clear of nearest real surface while covering near-camera domes
        constexpr float kMedLandmarkFraction = 0.45f;
        constexpr float kMaxExtentFraction = 0.15f;
        constexpr float kSuppressedSeedLogit = -5.0f;

        struct PointCloudAdaptor {
            const float* points = nullptr;
            size_t count = 0;

            [[nodiscard]] size_t kdtree_get_point_count() const { return count; }
            [[nodiscard]] float kdtree_get_pt(const size_t idx, const size_t dim) const {
                return points[idx * 3u + dim];
            }
            template <class BBox>
            bool kdtree_get_bbox(BBox&) const {
                return false;
            }
        };

        using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
            nanoflann::L2_Simple_Adaptor<float, PointCloudAdaptor>,
            PointCloudAdaptor, 3>;

        template <typename T>
        void read_exact_val(std::istream& is, T& out, const char* what) {
            is.read(reinterpret_cast<char*>(&out), sizeof(T));
            if (is.gcount() != static_cast<std::streamsize>(sizeof(T))) {
                throw std::runtime_error(std::string("Truncated CameraClearance stream reading ") + what);
            }
        }

        lfs::core::Tensor upload_bytes_cuda(const void* data, const size_t bytes) {
            if (bytes == 0)
                return {};
            auto t = lfs::core::Tensor::empty({bytes}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
            const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(t.ptr<std::uint8_t>(), data, bytes, cudaMemcpyHostToDevice, stream),
                "CameraClearance upload");
            t.set_stream(stream);
            return t;
        }

    } // namespace

    void CameraClearance::clear() noexcept {
        _host_spheres.clear();
        _dev_spheres = {};
        _num_levels = 0;
        _origin = {0.0f, 0.0f, 0.0f};
        _inv_cell.fill(0.0f);
        _hash_mask.fill(0u);
        for (int lv = 0; lv < CameraClearanceParams::kMaxLevels; ++lv) {
            _host_keys[lv].clear();
            _host_ranges[lv].clear();
            _dev_keys[lv] = {};
            _dev_ranges[lv] = {};
        }
    }

    CameraClearanceParams CameraClearance::host_params() const noexcept {
        CameraClearanceParams p{};
        if (_host_spheres.empty())
            return p;
        p.spheres = _host_spheres.data();
        p.num_spheres = static_cast<int>(_host_spheres.size());
        p.num_levels = _num_levels;
        p.origin_x = _origin[0];
        p.origin_y = _origin[1];
        p.origin_z = _origin[2];
        for (int lv = 0; lv < _num_levels; ++lv) {
            p.inv_cell[lv] = _inv_cell[lv];
            p.hash_keys[lv] = _host_keys[lv].empty() ? nullptr : _host_keys[lv].data();
            p.hash_ranges[lv] = _host_ranges[lv].empty() ? nullptr : _host_ranges[lv].data();
            p.hash_mask[lv] = _hash_mask[lv];
        }
        return p;
    }

    CameraClearanceParams CameraClearance::kernel_params() const noexcept {
        CameraClearanceParams p{};
        if (_host_spheres.empty() || !_dev_spheres.is_valid())
            return p;
        p.spheres = reinterpret_cast<const CameraClearanceSphere*>(_dev_spheres.ptr<std::uint8_t>());
        p.num_spheres = static_cast<int>(_host_spheres.size());
        p.num_levels = _num_levels;
        p.origin_x = _origin[0];
        p.origin_y = _origin[1];
        p.origin_z = _origin[2];
        for (int lv = 0; lv < _num_levels; ++lv) {
            p.inv_cell[lv] = _inv_cell[lv];
            p.hash_keys[lv] = _dev_keys[lv].is_valid()
                                  ? reinterpret_cast<const std::uint64_t*>(_dev_keys[lv].ptr<std::uint8_t>())
                                  : nullptr;
            p.hash_ranges[lv] = _dev_ranges[lv].is_valid()
                                    ? reinterpret_cast<const CameraClearanceRange*>(_dev_ranges[lv].ptr<std::uint8_t>())
                                    : nullptr;
            p.hash_mask[lv] = _hash_mask[lv];
        }
        return p;
    }

    bool CameraClearance::build(const std::vector<SupportEnvelopeCameraSample>& cameras,
                                const lfs::core::Tensor& initial_means,
                                const lfs::core::Tensor& initial_opacity_raw,
                                std::string* const last_logged_summary) {
        clear();
        if (cameras.size() < kMinCameras || !initial_means.is_valid() || initial_means.ndim() != 2 ||
            initial_means.shape()[1] != 3 || initial_means.dtype() != lfs::core::DataType::Float32) {
            return false;
        }

        // Collect finite camera positions and compute camera bounding extent.
        std::vector<std::array<float, 3>> raw_cams;
        raw_cams.reserve(cameras.size());
        float cmin[3] = {std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::infinity()};
        float cmax[3] = {-std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity()};
        for (const auto& cam : cameras) {
            const auto& p = cam.position;
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                continue;
            raw_cams.push_back(p);
            for (int a = 0; a < 3; ++a) {
                cmin[a] = std::min(cmin[a], p[a]);
                cmax[a] = std::max(cmax[a], p[a]);
            }
        }
        if (raw_cams.size() < kMinCameras)
            return false;

        const float dx = cmax[0] - cmin[0];
        const float dy = cmax[1] - cmin[1];
        const float dz = cmax[2] - cmin[2];
        const float cam_extent = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!std::isfinite(cam_extent) || cam_extent <= 1e-5f)
            return false;

        // Deduplicate concentric rig camera centers (e.g., dual-fisheye lenses or split-pinhole cubemap faces).
        const float dedup_eps = std::max(1e-4f, 1e-4f * cam_extent);
        const float dedup_eps2 = dedup_eps * dedup_eps;
        const float origin_x = 0.5f * (cmin[0] + cmax[0]);
        const float origin_y = 0.5f * (cmin[1] + cmax[1]);
        const float origin_z = 0.5f * (cmin[2] + cmax[2]);
        std::vector<std::array<float, 3>> unique_cams;
        unique_cams.reserve(raw_cams.size());
        {
            const float inv_cell = 1.0f / dedup_eps;
            std::unordered_map<std::uint64_t, std::vector<size_t>> cell_map;
            cell_map.reserve(raw_cams.size());
            for (const auto& p : raw_cams) {
                const int32_t ix = mrnf_strategy::clearance_detail::quantize_cell(p[0], origin_x, inv_cell);
                const int32_t iy = mrnf_strategy::clearance_detail::quantize_cell(p[1], origin_y, inv_cell);
                const int32_t iz = mrnf_strategy::clearance_detail::quantize_cell(p[2], origin_z, inv_cell);
                bool duplicate = false;
                for (int32_t ox = -1; ox <= 1 && !duplicate; ++ox) {
                    for (int32_t oy = -1; oy <= 1 && !duplicate; ++oy) {
                        for (int32_t oz = -1; oz <= 1 && !duplicate; ++oz) {
                            const auto it = cell_map.find(
                                mrnf_strategy::clearance_detail::pack_cell_key(ix + ox, iy + oy, iz + oz));
                            if (it == cell_map.end())
                                continue;
                            for (const size_t idx : it->second) {
                                const float ex = p[0] - unique_cams[idx][0];
                                const float ey = p[1] - unique_cams[idx][1];
                                const float ez = p[2] - unique_cams[idx][2];
                                if (ex * ex + ey * ey + ez * ez <= dedup_eps2) {
                                    duplicate = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!duplicate) {
                    const size_t new_idx = unique_cams.size();
                    unique_cams.push_back(p);
                    cell_map[mrnf_strategy::clearance_detail::pack_cell_key(ix, iy, iz)].push_back(new_idx);
                }
            }
        }
        if (unique_cams.size() < 2)
            return false;

        // Copy valid initial landmarks to host.
        const auto means_host = initial_means.device() == lfs::core::Device::CPU
                                    ? initial_means.contiguous()
                                    : initial_means.to_pageable_host();
        lfs::core::Tensor op_host;
        const float* op_ptr = nullptr;
        const size_t n_pts = means_host.shape()[0];
        if (initial_opacity_raw.is_valid() && initial_opacity_raw.numel() == n_pts &&
            initial_opacity_raw.dtype() == lfs::core::DataType::Float32) {
            op_host = initial_opacity_raw.device() == lfs::core::Device::CPU
                          ? initial_opacity_raw.contiguous()
                          : initial_opacity_raw.to_pageable_host();
            op_ptr = op_host.ptr<float>();
        }
        const float* mp = means_host.ptr<float>();
        std::vector<float> valid_pts;
        valid_pts.reserve(n_pts * 3u);
        for (size_t i = 0; i < n_pts; ++i) {
            if (op_ptr != nullptr && !(op_ptr[i] > kSuppressedSeedLogit))
                continue;
            const float x = mp[i * 3u + 0u];
            const float y = mp[i * 3u + 1u];
            const float z = mp[i * 3u + 2u];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            valid_pts.push_back(x);
            valid_pts.push_back(y);
            valid_pts.push_back(z);
        }
        const size_t valid_count = valid_pts.size() / 3u;
        if (valid_count < kMinLandmarks)
            return false;

        PointCloudAdaptor cloud{valid_pts.data(), valid_count};
        KDTree tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(16));
        const size_t k = std::min(kLandmarkNeighbors, valid_count);
        std::vector<uint32_t> ret_indices(k);
        std::vector<float> ret_dist_sq(k);

        const float min_r = 1e-4f * std::max(cam_extent, 1.0f);
        const float max_r_cap = kMaxExtentFraction * cam_extent;
        std::vector<CameraClearanceSphere> spheres;
        spheres.reserve(unique_cams.size());
        std::vector<float> radii_for_log;
        radii_for_log.reserve(unique_cams.size());

        const size_t idx_p10 = std::min(
            k - 1u,
            std::max(kMinNearNeighborRank, static_cast<size_t>(std::lround(0.10 * static_cast<double>(k - 1u)))));
        const size_t idx_p50 = k / 2u;

        for (const auto& c : unique_cams) {
            const size_t found = tree.knnSearch(c.data(), k, ret_indices.data(), ret_dist_sq.data());
            if (found < std::min<size_t>(8u, k))
                continue;
            // nanoflann returns neighbors sorted by ascending squared distance.
            const size_t i10 = std::min(idx_p10, found - 1u);
            const size_t i50 = std::min(idx_p50, found - 1u);
            const float d_near = std::sqrt(std::max(0.0f, ret_dist_sq[i10]));
            const float d_med = std::sqrt(std::max(0.0f, ret_dist_sq[i50]));
            const float r = std::min({kNearLandmarkFraction * d_near, kMedLandmarkFraction * d_med, max_r_cap});
            if (!std::isfinite(r) || r <= min_r)
                continue;
            spheres.push_back(CameraClearanceSphere{c[0], c[1], c[2], 1.0f / r});
            radii_for_log.push_back(r);
        }

        if (spheres.empty())
            return false;

        if (!rebuild_index(std::move(spheres)))
            return false;

        std::sort(radii_for_log.begin(), radii_for_log.end());
        const float r_p10 = radii_for_log[radii_for_log.size() / 10u];
        const float r_p50 = radii_for_log[radii_for_log.size() / 2u];
        const float r_p90 = radii_for_log[(radii_for_log.size() * 9u) / 10u];
        const std::string summary = std::format(
            "MRNF CameraClearance: built {} unique camera spheres across {} dyadic levels "
            "(r p10/p50/p90 = {:.3f}/{:.3f}/{:.3f}, cam_extent={:.2f})",
            _host_spheres.size(), _num_levels, r_p10, r_p50, r_p90, cam_extent);
        if (last_logged_summary && *last_logged_summary == summary) {
            LOG_DEBUG("{} (unchanged)", summary);
        } else {
            LOG_INFO("{}", summary);
            if (last_logged_summary)
                *last_logged_summary = summary;
        }
        return true;
    }

    bool CameraClearance::build_from_spheres(std::vector<CameraClearanceSphere> spheres) {
        clear();
        return rebuild_index(std::move(spheres));
    }

    bool CameraClearance::rebuild_index(std::vector<CameraClearanceSphere> spheres) {
        spheres.erase(
            std::remove_if(spheres.begin(), spheres.end(), [](const CameraClearanceSphere& s) {
                if (!std::isfinite(s.x) || !std::isfinite(s.y) || !std::isfinite(s.z) ||
                    !std::isfinite(s.inv_r) || !(s.inv_r > 0.0f))
                    return true;
                const double r = 1.0 / static_cast<double>(s.inv_r);
                return !std::isfinite(r) || !(r > 1e-12) || r > 1e12;
            }),
            spheres.end());
        if (spheres.empty())
            return false;

        // Compute origin midpoint so translated scenes (e.g., ENU/UTM coords) never saturate cell keys.
        double smin[3] = {spheres[0].x, spheres[0].y, spheres[0].z};
        double smax[3] = {spheres[0].x, spheres[0].y, spheres[0].z};
        for (const auto& s : spheres) {
            smin[0] = std::min<double>(smin[0], s.x);
            smin[1] = std::min<double>(smin[1], s.y);
            smin[2] = std::min<double>(smin[2], s.z);
            smax[0] = std::max<double>(smax[0], s.x);
            smax[1] = std::max<double>(smax[1], s.y);
            smax[2] = std::max<double>(smax[2], s.z);
        }
        _origin = {
            static_cast<float>(0.5 * (smin[0] + smax[0])),
            static_cast<float>(0.5 * (smin[1] + smax[1])),
            static_cast<float>(0.5 * (smin[2] + smax[2])),
        };
        if (!std::isfinite(_origin[0]) || !std::isfinite(_origin[1]) || !std::isfinite(_origin[2]))
            _origin = {0.0f, 0.0f, 0.0f};

        // Direct scan for small camera counts: exact and faster than hashing.
        if (static_cast<int>(spheres.size()) <= CameraClearanceParams::kDirectScanLimit) {
            _host_spheres = std::move(spheres);
            _num_levels = 0;
            _dev_spheres = upload_bytes_cuda(
                _host_spheres.data(), _host_spheres.size() * sizeof(CameraClearanceSphere));
            return _dev_spheres.is_valid();
        }

        // Assign each sphere to a dyadic radius bucket [0, kMaxLevels):
        // bucket 0 holds the largest radii (r_max/2, r_max], bucket 1 holds (r_max/4, r_max/2], ...
        // Any sphere in bucket lv has radius <= cell_size_lv, guaranteeing exact 27-cell neighborhood coverage.
        double r_max = 0.0;
        for (const auto& s : spheres) {
            r_max = std::max(r_max, 1.0 / static_cast<double>(s.inv_r));
        }
        if (!std::isfinite(r_max) || !(r_max > 0.0))
            return false;

        std::array<std::vector<CameraClearanceSphere>, CameraClearanceParams::kMaxLevels> buckets;
        std::array<double, CameraClearanceParams::kMaxLevels> bucket_max_r{};
        for (const auto& s : spheres) {
            const double r = 1.0 / static_cast<double>(s.inv_r);
            int lv = 0;
            if (r < r_max) {
                const double ratio = r_max / r;
                if (std::isfinite(ratio) && ratio > 1.0) {
                    const double lg = std::floor(std::log2(ratio));
                    lv = lg >= static_cast<double>(CameraClearanceParams::kMaxLevels - 1)
                             ? (CameraClearanceParams::kMaxLevels - 1)
                             : std::max(0, static_cast<int>(lg));
                }
            }
            buckets[lv].push_back(s);
            bucket_max_r[lv] = std::max(bucket_max_r[lv], r);
        }

        _host_spheres.clear();
        _host_spheres.reserve(spheres.size());
        _num_levels = 0;

        for (int b = 0; b < CameraClearanceParams::kMaxLevels; ++b) {
            if (buckets[b].empty())
                continue;
            const int lv = _num_levels++;
            const double cell_d = bucket_max_r[b] * 1.001;
            const float inv_h = static_cast<float>(1.0 / cell_d);
            if (!std::isfinite(inv_h) || !(inv_h > 0.0f)) {
                clear();
                return false;
            }
            _inv_cell[lv] = inv_h;

            // Group spheres in this level by overflow-safe origin-relative packed 3D cell key.
            std::unordered_map<std::uint64_t, std::vector<CameraClearanceSphere>> cells;
            cells.reserve(buckets[b].size());
            for (const auto& s : buckets[b]) {
                const int32_t ix = mrnf_strategy::clearance_detail::quantize_cell(s.x, _origin[0], inv_h);
                const int32_t iy = mrnf_strategy::clearance_detail::quantize_cell(s.y, _origin[1], inv_h);
                const int32_t iz = mrnf_strategy::clearance_detail::quantize_cell(s.z, _origin[2], inv_h);
                const std::uint64_t key = mrnf_strategy::clearance_detail::pack_cell_key(ix, iy, iz);
                cells[key].push_back(s);
            }

            // Build power-of-two open-addressed hash table with <= 0.45 load factor.
            const size_t min_slots = std::max<size_t>(16u, cells.size() * 3u);
            const size_t table_size = std::bit_ceil(min_slots);
            const std::uint32_t mask = static_cast<std::uint32_t>(table_size - 1u);
            _hash_mask[lv] = mask;
            _host_keys[lv].assign(table_size, 0ULL);
            _host_ranges[lv].assign(table_size, CameraClearanceRange{0u, 0u});

            for (const auto& [key, list] : cells) {
                const std::uint32_t start = static_cast<std::uint32_t>(_host_spheres.size());
                const std::uint32_t count = static_cast<std::uint32_t>(list.size());
                _host_spheres.insert(_host_spheres.end(), list.begin(), list.end());

                std::uint32_t slot = static_cast<std::uint32_t>(mrnf_strategy::clearance_detail::hash_cell_key(key)) & mask;
                bool inserted = false;
                for (std::uint32_t p = 0u; p < CameraClearanceParams::kMaxProbes; ++p) {
                    if (_host_keys[lv][slot] == 0ULL) {
                        _host_keys[lv][slot] = key;
                        _host_ranges[lv][slot] = CameraClearanceRange{start, count};
                        inserted = true;
                        break;
                    }
                    slot = (slot + 1u) & mask;
                }
                if (!inserted) {
                    // Should never happen at <0.34 load factor; fail open cleanly if it ever did.
                    clear();
                    return false;
                }
            }

            _dev_keys[lv] = upload_bytes_cuda(
                _host_keys[lv].data(), _host_keys[lv].size() * sizeof(std::uint64_t));
            _dev_ranges[lv] = upload_bytes_cuda(
                _host_ranges[lv].data(), _host_ranges[lv].size() * sizeof(CameraClearanceRange));
            if (!_dev_keys[lv].is_valid() || !_dev_ranges[lv].is_valid()) {
                clear();
                return false;
            }
        }

        _dev_spheres = upload_bytes_cuda(
            _host_spheres.data(), _host_spheres.size() * sizeof(CameraClearanceSphere));
        if (!_dev_spheres.is_valid()) {
            clear();
            return false;
        }
        return true;
    }

    void CameraClearance::write(std::ostream& os) const {
        const uint32_t version = kFormatVersion;
        const uint32_t count = static_cast<uint32_t>(_host_spheres.size());
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));
        os.write(reinterpret_cast<const char*>(&count), sizeof(count));
        if (count > 0u) {
            os.write(reinterpret_cast<const char*>(_host_spheres.data()),
                     static_cast<std::streamsize>(count * sizeof(CameraClearanceSphere)));
        }
    }

    void CameraClearance::read(std::istream& is) {
        clear();
        uint32_t version = 0u;
        uint32_t count = 0u;
        read_exact_val(is, version, "version");
        read_exact_val(is, count, "sphere count");
        if (version != kFormatVersion || count > 1'000'000u) {
            throw std::runtime_error("Invalid CameraClearance checkpoint header");
        }
        if (count == 0u)
            return;
        std::vector<CameraClearanceSphere> spheres(count);
        is.read(reinterpret_cast<char*>(spheres.data()),
                static_cast<std::streamsize>(count * sizeof(CameraClearanceSphere)));
        if (is.gcount() != static_cast<std::streamsize>(count * sizeof(CameraClearanceSphere))) {
            throw std::runtime_error("Truncated CameraClearance sphere payload");
        }
        if (!rebuild_index(std::move(spheres))) {
            LOG_WARN("CameraClearance: failed to rebuild spatial hash during checkpoint load ({} spheres)", count);
        }
    }

} // namespace lfs::training
