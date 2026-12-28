/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/loop_closure.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>

namespace lfs::slam::lidar {

    namespace {
        // Exact inverse right Jacobian of SO(3): d/d(dth) Log(Exp(phi) * Exp(dth)) = J_r^{-1}(phi).
        Eigen::Matrix3d rightJacobianInverseSO3(const Eigen::Vector3d& phi) noexcept {
            const double theta2 = phi.squaredNorm();
            const Eigen::Matrix3d K = engine::skew(phi);
            double coeff = 1.0 / 12.0;
            if (theta2 > 1e-8) {
                const double theta = std::sqrt(theta2);
                const double half = 0.5 * theta;
                const double cot_half = std::cos(half) / std::max(std::sin(half), 1e-12);
                coeff = (1.0 / theta2) - (0.5 * cot_half / theta);
            } else {
                coeff = (1.0 / 12.0) + theta2 / 720.0;
            }
            return Eigen::Matrix3d::Identity() + 0.5 * K + coeff * (K * K);
        }

        // Exact left Jacobian of SO(3): J_l(phi) = J_r(-phi).
        Eigen::Matrix3d leftJacobianSO3(const Eigen::Vector3d& phi) noexcept {
            const double theta2 = phi.squaredNorm();
            const Eigen::Matrix3d K = engine::skew(phi);
            double a = 0.5;
            double b = 1.0 / 6.0;
            if (theta2 > 1e-8) {
                const double theta = std::sqrt(theta2);
                a = (1.0 - std::cos(theta)) / theta2;
                b = (theta - std::sin(theta)) / (theta2 * theta);
            } else {
                a = 0.5 - theta2 / 24.0;
                b = (1.0 / 6.0) - theta2 / 120.0;
            }
            return Eigen::Matrix3d::Identity() + a * K + b * (K * K);
        }

        // Exact inverse left Jacobian of SO(3): J_l^{-1}(phi) = J_r^{-1}(-phi).
        Eigen::Matrix3d leftJacobianInverseSO3(const Eigen::Vector3d& phi) noexcept {
            return rightJacobianInverseSO3(-phi);
        }

        struct LoopPathGate {
            double trans_m = 1.2;
            double z_m = 1.0;
            double yaw_rad = 5.0 * (std::numbers::pi / 180.0);
            double tilt_rad = 6.5 * (std::numbers::pi / 180.0);
        };

        struct CumulativePathLengths {
            std::vector<double> total;
            std::vector<double> horiz;
        };

        CumulativePathLengths computeCumulativePathLengths(const std::vector<LidarKeyframe>& lidar_kfs) {
            CumulativePathLengths out;
            out.total.assign(lidar_kfs.size(), 0.0);
            out.horiz.assign(lidar_kfs.size(), 0.0);
            for (size_t i = 1; i < lidar_kfs.size(); ++i) {
                const Eigen::Vector3d d = lidar_kfs[i].p_WI - lidar_kfs[i - 1].p_WI;
                out.total[i] = out.total[i - 1] + d.norm();
                out.horiz[i] = out.horiz[i - 1] + d.head<2>().norm();
            }
            return out;
        }

        LoopPathGate loopGateForPathLength(const double path_len_m, const double horiz_len_m) noexcept {
            constexpr double kDeg = std::numbers::pi / 180.0;
            const double L = std::max(0.0, path_len_m);
            const double Lh = std::max(0.0, horiz_len_m);
            return {
                std::clamp(0.8 + 0.012 * L, 1.2, 15.0),
                std::clamp(0.5 + 0.0025 * Lh, 0.9, 4.0),
                kDeg * std::clamp(2.5 + 0.35 * std::sqrt(L), 5.0, 18.0),
                kDeg * 6.5,
            };
        }

        // Detects a flat indoor overhead ceiling slab within 12 m XY around the local sensor origin.
        // Returns true with median clearance H_c (m) when >= 40% of ground cells have an overhead
        // surface >= 1.8 m above ground with tight IQR (< 0.35 m). Open sky and irregular tree
        // canopy fail both tests; indoors, |dz| >= H_c - 0.30 m guarantees a floor-crossing snap.
        bool estimateOverheadSlabClearance(const std::vector<Eigen::Vector3d>& pts_local,
                                           const Eigen::Matrix3d& R_world_from_local,
                                           double& clearance_out) {
            if (pts_local.size() < 200 || !R_world_from_local.allFinite())
                return false;
            constexpr float kRad = 12.0f;
            constexpr float kRad2 = kRad * kRad;
            constexpr float kRes = 0.8f;
            constexpr float kInvRes = 1.25f;
            constexpr int kGrid = 32; // 25.6 m span covering +/-12 m
            constexpr float kHalf = 0.5f * float(kGrid) * kRes;
            struct CellZ {
                std::vector<float> zs;
            };
            std::vector<CellZ> cells(size_t(kGrid * kGrid));
            for (const auto& pt : pts_local) {
                if (!pt.allFinite())
                    continue;
                const Eigen::Vector3d pw = R_world_from_local * pt;
                const float x = float(pw.x());
                const float y = float(pw.y());
                if (!(x * x + y * y <= kRad2))
                    continue;
                const int gx = int(std::floor((x + kHalf) * kInvRes));
                const int gy = int(std::floor((y + kHalf) * kInvRes));
                if (unsigned(gx) < kGrid && unsigned(gy) < kGrid)
                    cells[size_t(gy * kGrid + gx)].zs.push_back(float(pw.z()));
            }
            size_t n_ground = 0;
            std::vector<float> clearances;
            clearances.reserve(256);
            int min_gx = kGrid, max_gx = -1, min_gy = kGrid, max_gy = -1;
            for (int gy = 0; gy < kGrid; ++gy) {
                for (int gx = 0; gx < kGrid; ++gx) {
                    auto& c = cells[size_t(gy * kGrid + gx)];
                    if (c.zs.size() < 2)
                        continue;
                    const size_t p5 = c.zs.size() / 20;
                    std::nth_element(c.zs.begin(), c.zs.begin() + ptrdiff_t(p5), c.zs.end());
                    const float gz = c.zs[p5];
                    ++n_ground;
                    float min_over = 1e9f;
                    float max_over = -1e9f;
                    for (const float z : c.zs) {
                        if (z >= gz + 1.8f) {
                            min_over = std::min(min_over, z);
                            max_over = std::max(max_over, z);
                        }
                    }
                    if (!(min_over < 1e8f))
                        continue;
                    // Reject vertically continuous wall columns: a horizontal ceiling slab is thin
                    // (<= 0.55 m vertical span) and separated from the floor by open air below it.
                    if ((max_over - min_over) > 0.55f)
                        continue;
                    size_t mid_cnt = 0;
                    for (const float z : c.zs) {
                        if (z > gz + 0.50f && z < min_over - 0.35f)
                            ++mid_cnt;
                    }
                    if (mid_cnt >= 2)
                        continue;
                    clearances.push_back(min_over - gz);
                    min_gx = std::min(min_gx, gx);
                    max_gx = std::max(max_gx, gx);
                    min_gy = std::min(min_gy, gy);
                    max_gy = std::max(max_gy, gy);
                }
            }
            if (n_ground < 12 || clearances.size() * 5 < n_ground * 2)
                return false;
            const float span_x = float(max_gx - min_gx) * kRes;
            const float span_y = float(max_gy - min_gy) * kRes;
            if (std::max(span_x, span_y) < 2.0f || std::min(span_x, span_y) < 1.5f)
                return false;
            std::sort(clearances.begin(), clearances.end());
            const float p25 = clearances[clearances.size() / 4];
            const float p50 = clearances[clearances.size() / 2];
            const float p75 = clearances[(clearances.size() * 3) / 4];
            if ((p75 - p25) < 0.35f && p50 >= 1.8f && p50 <= 8.0f) {
                clearance_out = double(p50);
                return true;
            }
            return false;
        }

        // Exact world-Z twist angle of relative rotation E = R_cur * R_ref^T (in [-pi, pi]).
        // Returns false if near the 180-deg tilt singularity.
        bool worldYawResidualAndJacobian(const Eigen::Matrix3d& R_cur,
                                         const Eigen::Matrix3d& R_ref,
                                         double& r_yaw_out,
                                         Eigen::RowVector3d* J_body_out = nullptr) noexcept {
            const Eigen::Matrix3d E = R_cur * R_ref.transpose();
            const double s = E(1, 0) - E(0, 1);
            const double c = E(0, 0) + E(1, 1);
            const double n = s * s + c * c;
            if (n < 1e-8)
                return false;
            r_yaw_out = std::atan2(s, c);
            if (J_body_out != nullptr) {
                const Eigen::RowVector3d J_world((s * E(2, 1) - c * E(2, 0)) / n,
                                                 -(c * E(2, 1) + s * E(2, 0)) / n,
                                                 1.0);
                *J_body_out = J_world * R_cur;
            }
            return true;
        }

        struct CoarseBevSeed {
            Eigen::Matrix3d R_target_from_src = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_target_from_src = Eigen::Vector3d::Zero();
            double fwd_score = 0.0;
            double rev_score = 0.0;
            double second_ratio = 1.0;
            double dx_w = 0.0;
            double dy_w = 0.0;
            double dz_w = 0.0;
            double dyaw = 0.0;
        };

        struct BevStructureMap {
            static constexpr int kSize = 288;
            static constexpr float kRes = 0.4f;
            static constexpr float kInvRes = 2.5f;
            static constexpr int kGroundSize = 144;
            static constexpr float kGroundRes = 0.8f;
            static constexpr float kInvGroundRes = 1.25f;
            static constexpr float kHalfSpan = 0.5f * float(kSize) * kRes; // 57.6 m

            Eigen::Vector2f origin = Eigen::Vector2f::Zero();
            std::vector<uint8_t> soft;
            std::vector<uint8_t> pooled;
            std::vector<Eigen::Vector2f> occ_centers;
            std::vector<float> ground_z;
            std::vector<uint8_t> has_ground;
            float fallback_ground_z = 0.0f;

            void build(const std::vector<Eigen::Vector3d>& pts_w,
                       const Eigen::Vector2f& center_xy,
                       const bool build_pooled) {
                origin = center_xy - Eigen::Vector2f(kHalfSpan, kHalfSpan);
                soft.assign(size_t(kSize * kSize), 0u);
                ground_z.assign(size_t(kGroundSize * kGroundSize), 0.0f);
                has_ground.assign(size_t(kGroundSize * kGroundSize), 0u);
                occ_centers.clear();

                // 1. Collect per-cell z samples on 0.8 m ground grid within 45 m XY of center.
                std::vector<std::vector<float>> g_bins(size_t(kGroundSize * kGroundSize));
                std::vector<float> all_z;
                all_z.reserve(std::min<size_t>(pts_w.size(), 12000));
                constexpr float kMaxRange2 = 45.0f * 45.0f;
                const size_t z_stride = std::max<size_t>(1, pts_w.size() / 12000);
                for (size_t i = 0; i < pts_w.size(); ++i) {
                    if (!pts_w[i].allFinite())
                        continue;
                    const float x = float(pts_w[i].x());
                    const float y = float(pts_w[i].y());
                    const float z = float(pts_w[i].z());
                    const float rx = x - center_xy.x();
                    const float ry = y - center_xy.y();
                    if (!(rx * rx + ry * ry <= kMaxRange2))
                        continue;
                    const int gx = int(std::floor((x - origin.x()) * kInvGroundRes));
                    const int gy = int(std::floor((y - origin.y()) * kInvGroundRes));
                    if (unsigned(gx) < kGroundSize && unsigned(gy) < kGroundSize)
                        g_bins[size_t(gy * kGroundSize + gx)].push_back(z);
                    if (i % z_stride == 0)
                        all_z.push_back(z);
                }
                if (all_z.empty())
                    return;
                const size_t p10 = all_z.size() / 10;
                std::nth_element(all_z.begin(), all_z.begin() + ptrdiff_t(p10), all_z.end());
                fallback_ground_z = all_z[p10];

                for (size_t idx = 0; idx < g_bins.size(); ++idx) {
                    auto& v = g_bins[idx];
                    if (v.size() < 2)
                        continue;
                    const size_t p5 = v.size() / 20;
                    std::nth_element(v.begin(), v.begin() + ptrdiff_t(p5), v.end());
                    ground_z[idx] = v[p5];
                    has_ground[idx] = 1u;
                }

                auto localGround = [&](const float x, const float y) -> float {
                    const int gx = int(std::floor((x - origin.x()) * kInvGroundRes));
                    const int gy = int(std::floor((y - origin.y()) * kInvGroundRes));
                    if (unsigned(gx) < kGroundSize && unsigned(gy) < kGroundSize) {
                        const size_t idx = size_t(gy * kGroundSize + gx);
                        if (has_ground[idx])
                            return ground_z[idx];
                    }
                    float best_z = 1e9f;
                    bool found = false;
                    for (int dy = -2; dy <= 2; ++dy) {
                        const int ny = gy + dy;
                        if (unsigned(ny) >= kGroundSize)
                            continue;
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int nx = gx + dx;
                            if (unsigned(nx) >= kGroundSize)
                                continue;
                            const size_t nidx = size_t(ny * kGroundSize + nx);
                            if (has_ground[nidx]) {
                                best_z = std::min(best_z, ground_z[nidx]);
                                found = true;
                            }
                        }
                    }
                    return found ? best_z : fallback_ground_z;
                };

                // 2. Accumulate vertical structure occupancy on 0.4 m grid.
                struct CellStat {
                    float z_min = 1e9f;
                    float z_max = -1e9f;
                    uint16_t cnt = 0;
                };
                std::vector<CellStat> cells(size_t(kSize * kSize));
                for (const auto& pt : pts_w) {
                    if (!pt.allFinite())
                        continue;
                    const float x = float(pt.x());
                    const float y = float(pt.y());
                    const float z = float(pt.z());
                    const float rx = x - center_xy.x();
                    const float ry = y - center_xy.y();
                    if (!(rx * rx + ry * ry <= kMaxRange2))
                        continue;
                    const int ix = int(std::floor((x - origin.x()) * kInvRes));
                    const int iy = int(std::floor((y - origin.y()) * kInvRes));
                    if (unsigned(ix) >= kSize || unsigned(iy) >= kSize)
                        continue;
                    const float dz_g = z - localGround(x, y);
                    if (dz_g < 0.40f || dz_g > 12.0f)
                        continue;
                    auto& c = cells[size_t(iy * kSize + ix)];
                    c.z_min = std::min(c.z_min, z);
                    c.z_max = std::max(c.z_max, z);
                    if (c.cnt < 65000u)
                        ++c.cnt;
                }

                for (int iy = 0; iy < kSize; ++iy) {
                    for (int ix = 0; ix < kSize; ++ix) {
                        const auto& c = cells[size_t(iy * kSize + ix)];
                        if (c.cnt < 2u || (c.z_max - c.z_min) < 0.50f)
                            continue;
                        occ_centers.emplace_back(origin.x() + (float(ix) + 0.5f) * kRes,
                                                 origin.y() + (float(iy) + 0.5f) * kRes);
                        soft[size_t(iy * kSize + ix)] = 255u;
                        for (int dy = -1; dy <= 1; ++dy) {
                            const int ny = iy + dy;
                            if (unsigned(ny) >= kSize)
                                continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int nx = ix + dx;
                                if (unsigned(nx) >= kSize)
                                    continue;
                                auto& v = soft[size_t(ny * kSize + nx)];
                                if (v < 128u)
                                    v = 128u;
                            }
                        }
                    }
                }

                if (build_pooled) {
                    // Separable 5x5 max-pooling (radius 2 = +/-0.8 m) guarantees a true upper bound
                    // on soft[] for stride-4 (1.6 m) coarse lattice evaluation.
                    std::vector<uint8_t> tmp(size_t(kSize * kSize), 0u);
                    pooled.assign(size_t(kSize * kSize), 0u);
                    for (int iy = 0; iy < kSize; ++iy) {
                        const int row = iy * kSize;
                        for (int ix = 0; ix < kSize; ++ix) {
                            uint8_t m = 0;
                            const int x0 = std::max(0, ix - 2);
                            const int x1 = std::min(kSize - 1, ix + 2);
                            for (int x = x0; x <= x1; ++x)
                                m = std::max(m, soft[size_t(row + x)]);
                            tmp[size_t(row + ix)] = m;
                        }
                    }
                    for (int iy = 0; iy < kSize; ++iy) {
                        const int y0 = std::max(0, iy - 2);
                        const int y1 = std::min(kSize - 1, iy + 2);
                        for (int ix = 0; ix < kSize; ++ix) {
                            uint8_t m = 0;
                            for (int y = y0; y <= y1; ++y)
                                m = std::max(m, tmp[size_t(y * kSize + ix)]);
                            pooled[size_t(iy * kSize + ix)] = m;
                        }
                    }
                }
            }
        };

        // Coarse 4-DOF (x, y, z, yaw) bird's-eye-view alignment in world-level Z-up frame for
        // long-range loop closures whose drift exceeds direct ICP capture radius (~3 m).
        std::vector<CoarseBevSeed> coarseAlignBev4Dof(
            const std::vector<Eigen::Vector3d>& tgt_pts_t,
            const std::vector<Eigen::Vector3d>& src_pts_s,
            const Eigen::Matrix3d& R_t,
            const Eigen::Vector3d& p_t,
            const Eigen::Matrix3d& R_s,
            const Eigen::Vector3d& p_s,
            const LoopPathGate& gate,
            bool* rejected_ambiguous_out = nullptr) {
            if (rejected_ambiguous_out)
                *rejected_ambiguous_out = false;
            if (tgt_pts_t.size() < 200 || src_pts_s.size() < 200 ||
                !R_t.allFinite() || !p_t.allFinite() || !R_s.allFinite() || !p_s.allFinite())
                return {};

            const Eigen::Vector3d c_w = p_s - p_t;
            std::vector<Eigen::Vector3d> tgt_w;
            tgt_w.reserve(tgt_pts_t.size());
            for (const auto& q : tgt_pts_t)
                tgt_w.push_back(R_t * q);
            std::vector<Eigen::Vector3d> src_w;
            src_w.reserve(src_pts_s.size());
            for (const auto& q : src_pts_s)
                src_w.push_back(R_s * q + c_w);

            const Eigen::Vector2f pivot(float(c_w.x()), float(c_w.y()));
            BevStructureMap tgt_bev, src_bev;
            tgt_bev.build(tgt_w, Eigen::Vector2f::Zero(), true);
            src_bev.build(src_w, pivot, false);
            if (tgt_bev.occ_centers.size() < 60 || src_bev.occ_centers.size() < 60)
                return {};

            // Cap evaluated source cells to <= 1200 by uniform striding for sub-15 ms runtime.
            std::vector<Eigen::Vector2f> src_eval;
            constexpr size_t kMaxSrcCells = 1200;
            if (src_bev.occ_centers.size() <= kMaxSrcCells) {
                src_eval = src_bev.occ_centers;
            } else {
                src_eval.reserve(kMaxSrcCells);
                const double step = double(src_bev.occ_centers.size()) / double(kMaxSrcCells);
                for (size_t i = 0; i < kMaxSrcCells; ++i)
                    src_eval.push_back(src_bev.occ_centers[size_t(double(i) * step)]);
            }

            constexpr int kSize = BevStructureMap::kSize;
            constexpr float kRes = BevStructureMap::kRes;
            constexpr float kInvRes = BevStructureMap::kInvRes;
            constexpr int kCoarseStride = 4;
            constexpr float kCoarseStep = float(kCoarseStride) * kRes; // 1.6 m
            constexpr float kYawStep = float(std::numbers::pi / 180.0);

            const float max_r = float(gate.trans_m);
            const float max_r2 = max_r * max_r;
            const int n_shift = int(std::ceil(max_r / kCoarseStep));
            const int n_yaw = int(std::ceil(float(gate.yaw_rad) / kYawStep));
            const float norm_fwd = 1.0f / (255.0f * float(src_eval.size()));

            struct Peak {
                float yaw = 0.0f;
                float dx = 0.0f;
                float dy = 0.0f;
                float score = 0.0f;
            };
            std::vector<Peak> coarse_all;
            coarse_all.reserve(size_t((2 * n_yaw + 1) * (2 * n_shift + 1) * (2 * n_shift + 1)));

            std::vector<int> gx(src_eval.size());
            std::vector<int> gy(src_eval.size());
            const uint8_t* pooled_ptr = tgt_bev.pooled.data();
            const uint8_t* soft_ptr = tgt_bev.soft.data();

            for (int iy = -n_yaw; iy <= n_yaw; ++iy) {
                const float yaw = float(iy) * kYawStep;
                const float cy = std::cos(yaw);
                const float sy = std::sin(yaw);
                for (size_t i = 0; i < src_eval.size(); ++i) {
                    const float rx = src_eval[i].x() - pivot.x();
                    const float ry = src_eval[i].y() - pivot.y();
                    const float qx = cy * rx - sy * ry + pivot.x();
                    const float qy = sy * rx + cy * ry + pivot.y();
                    gx[i] = int(std::floor((qx - tgt_bev.origin.x()) * kInvRes));
                    gy[i] = int(std::floor((qy - tgt_bev.origin.y()) * kInvRes));
                }
                for (int dy_i = -n_shift; dy_i <= n_shift; ++dy_i) {
                    const float dy = float(dy_i) * kCoarseStep;
                    const int dgy = dy_i * kCoarseStride;
                    for (int dx_i = -n_shift; dx_i <= n_shift; ++dx_i) {
                        const float dx = float(dx_i) * kCoarseStep;
                        if (dx * dx + dy * dy > max_r2)
                            continue;
                        const int dgx = dx_i * kCoarseStride;
                        uint32_t sum = 0;
                        for (size_t i = 0; i < src_eval.size(); ++i) {
                            const int x = gx[i] + dgx;
                            const int y = gy[i] + dgy;
                            if (unsigned(x) < kSize && unsigned(y) < kSize)
                                sum += pooled_ptr[y * kSize + x];
                        }
                        const float sc = float(sum) * norm_fwd;
                        if (sc >= 0.18f)
                            coarse_all.push_back({yaw, dx, dy, sc});
                    }
                }
            }
            if (coarse_all.empty())
                return {};

            std::sort(coarse_all.begin(), coarse_all.end(),
                      [](const Peak& a, const Peak& b) { return a.score > b.score; });

            // Non-maximum suppression: keep top 5 well-separated coarse peaks (2.4 m, 3 deg).
            std::vector<Peak> top_coarse;
            top_coarse.reserve(5);
            for (const auto& p : coarse_all) {
                bool duplicate_peak = false;
                for (const auto& kept : top_coarse) {
                    const float d2 = (p.dx - kept.dx) * (p.dx - kept.dx) + (p.dy - kept.dy) * (p.dy - kept.dy);
                    if (d2 < 2.4f * 2.4f && std::abs(p.yaw - kept.yaw) < 3.0f * kYawStep) {
                        duplicate_peak = true;
                        break;
                    }
                }
                if (!duplicate_peak) {
                    top_coarse.push_back(p);
                    if (top_coarse.size() >= 5)
                        break;
                }
            }

            // Refine each coarse peak on unpooled soft grid (+/-1.6 m at 0.4 m, +/-1.0 deg at 0.25 deg).
            std::vector<Peak> refined;
            refined.reserve(top_coarse.size());
            for (const auto& cp : top_coarse) {
                Peak best = {cp.yaw, cp.dx, cp.dy, -1.0f};
                for (int iy = -4; iy <= 4; ++iy) {
                    const float yaw = cp.yaw + float(iy) * (0.25f * kYawStep);
                    if (std::abs(yaw) > float(gate.yaw_rad) + 1e-4f)
                        continue;
                    const float cy = std::cos(yaw);
                    const float sy = std::sin(yaw);
                    for (size_t i = 0; i < src_eval.size(); ++i) {
                        const float rx = src_eval[i].x() - pivot.x();
                        const float ry = src_eval[i].y() - pivot.y();
                        const float qx = cy * rx - sy * ry + pivot.x() + cp.dx;
                        const float qy = sy * rx + cy * ry + pivot.y() + cp.dy;
                        gx[i] = int(std::floor((qx - tgt_bev.origin.x()) * kInvRes));
                        gy[i] = int(std::floor((qy - tgt_bev.origin.y()) * kInvRes));
                    }
                    for (int dy_i = -4; dy_i <= 4; ++dy_i) {
                        const float dy = cp.dy + float(dy_i) * kRes;
                        for (int dx_i = -4; dx_i <= 4; ++dx_i) {
                            const float dx = cp.dx + float(dx_i) * kRes;
                            if (dx * dx + dy * dy > max_r2)
                                continue;
                            uint32_t sum = 0;
                            for (size_t i = 0; i < src_eval.size(); ++i) {
                                const int x = gx[i] + dx_i;
                                const int y = gy[i] + dy_i;
                                if (unsigned(x) < kSize && unsigned(y) < kSize)
                                    sum += soft_ptr[y * kSize + x];
                            }
                            const float sc = float(sum) * norm_fwd;
                            if (sc > best.score)
                                best = {yaw, dx, dy, sc};
                        }
                    }
                }
                if (best.score >= 0.22f)
                    refined.push_back(best);
            }
            if (refined.empty())
                return {};

            std::sort(refined.begin(), refined.end(),
                      [](const Peak& a, const Peak& b) { return a.score > b.score; });

            // Deduplicate refined peaks and compute distinct second-best ratio.
            std::vector<Peak> unique_ref;
            for (const auto& p : refined) {
                bool duplicate_peak = false;
                for (const auto& kept : unique_ref) {
                    const float d2 = (p.dx - kept.dx) * (p.dx - kept.dx) + (p.dy - kept.dy) * (p.dy - kept.dy);
                    if (d2 < 2.4f * 2.4f && std::abs(p.yaw - kept.yaw) < 3.0f * kYawStep) {
                        duplicate_peak = true;
                        break;
                    }
                }
                if (!duplicate_peak)
                    unique_ref.push_back(p);
            }
            if (unique_ref.empty())
                return {};

            const double s1 = double(unique_ref[0].score);
            const double s2 = unique_ref.size() > 1 ? double(unique_ref[1].score) : 0.0;
            const double second_ratio = s1 > 1e-6 ? (s2 / s1) : 1.0;

            const Eigen::Matrix3d Rt_T = R_t.transpose();
            const Eigen::Vector3d t_init = Rt_T * c_w;
            std::vector<CoarseBevSeed> seeds;
            bool any_bimodal_rejected = false;
            const size_t n_emit = std::min<size_t>(2, unique_ref.size());
            for (size_t pi = 0; pi < n_emit; ++pi) {
                const auto& pk = unique_ref[pi];
                // Reverse BEV overlap check (target cells inside source 45 m footprint -> src soft grid).
                const float cy = std::cos(-pk.yaw);
                const float sy = std::sin(-pk.yaw);
                uint32_t rev_sum = 0;
                size_t rev_cnt = 0;
                const size_t t_stride = std::max<size_t>(1, tgt_bev.occ_centers.size() / 1200);
                for (size_t i = 0; i < tgt_bev.occ_centers.size(); i += t_stride) {
                    const float tx = tgt_bev.occ_centers[i].x() - pk.dx - pivot.x();
                    const float ty = tgt_bev.occ_centers[i].y() - pk.dy - pivot.y();
                    if (tx * tx + ty * ty > 42.0f * 42.0f)
                        continue;
                    ++rev_cnt;
                    const float sx_w = cy * tx - sy * ty + pivot.x();
                    const float sy_w = sy * tx + cy * ty + pivot.y();
                    const int ix = int(std::floor((sx_w - src_bev.origin.x()) * kInvRes));
                    const int iy = int(std::floor((sy_w - src_bev.origin.y()) * kInvRes));
                    if (unsigned(ix) < kSize && unsigned(iy) < kSize)
                        rev_sum += src_bev.soft[size_t(iy * kSize + ix)];
                }
                const double rev_score = rev_cnt >= 30 ? (double(rev_sum) / (255.0 * double(rev_cnt))) : 0.0;
                if (rev_score < 0.18)
                    continue;

                // Estimate Z offset via overlapping 0.8 m ground-cell histogram mode + median.
                std::vector<float> dz_vals;
                dz_vals.reserve(512);
                const float fcy = std::cos(pk.yaw);
                const float fsy = std::sin(pk.yaw);
                constexpr int kGS = BevStructureMap::kGroundSize;
                constexpr float kGR = BevStructureMap::kGroundRes;
                constexpr float kIGR = BevStructureMap::kInvGroundRes;
                for (int gy_i = 0; gy_i < kGS; ++gy_i) {
                    for (int gx_i = 0; gx_i < kGS; ++gx_i) {
                        const size_t sidx = size_t(gy_i * kGS + gx_i);
                        if (!src_bev.has_ground[sidx])
                            continue;
                        const float sx_w = src_bev.origin.x() + (float(gx_i) + 0.5f) * kGR;
                        const float sy_w = src_bev.origin.y() + (float(gy_i) + 0.5f) * kGR;
                        const float rx = sx_w - pivot.x();
                        const float ry = sy_w - pivot.y();
                        const float tx_w = fcy * rx - fsy * ry + pivot.x() + pk.dx;
                        const float ty_w = fsy * rx + fcy * ry + pivot.y() + pk.dy;
                        const int tgx = int(std::floor((tx_w - tgt_bev.origin.x()) * kIGR));
                        const int tgy = int(std::floor((ty_w - tgt_bev.origin.y()) * kIGR));
                        if (unsigned(tgx) >= kGS || unsigned(tgy) >= kGS)
                            continue;
                        const size_t tidx = size_t(tgy * kGS + tgx);
                        if (!tgt_bev.has_ground[tidx])
                            continue;
                        const float dz = tgt_bev.ground_z[tidx] - src_bev.ground_z[sidx];
                        if (std::abs(dz) <= float(gate.z_m))
                            dz_vals.push_back(dz);
                    }
                }
                const double fallback_dz = double(tgt_bev.fallback_ground_z - src_bev.fallback_ground_z);
                bool have_dz = false;
                double dz_est = 0.0;
                if (dz_vals.size() >= 15) {
                    const float z_max = float(gate.z_m);
                    constexpr float kBinW = 0.10f;
                    const int n_bins = std::max(3, int(std::ceil(2.0f * z_max / kBinW)) + 1);
                    std::vector<float> hist(size_t(n_bins), 0.0f);
                    for (const float dz : dz_vals) {
                        const int bi = std::clamp(int(std::floor((dz + z_max) / kBinW)), 0, n_bins - 1);
                        hist[size_t(bi)] += 1.0f;
                    }
                    std::vector<float> smooth(size_t(n_bins), 0.0f);
                    int best_bin = 0;
                    float best_h = -1.0f;
                    for (int bi = 0; bi < n_bins; ++bi) {
                        float sm = hist[size_t(bi)];
                        if (bi > 0)
                            sm += 0.5f * hist[size_t(bi - 1)];
                        if (bi + 1 < n_bins)
                            sm += 0.5f * hist[size_t(bi + 1)];
                        smooth[size_t(bi)] = sm;
                        if (sm > best_h) {
                            best_h = sm;
                            best_bin = bi;
                        }
                    }
                    // Reject strongly bimodal vertical distributions (e.g. stacked identical decks
                    // >= 1.5 m apart with comparable support).
                    constexpr int kMinModeSepBins = 15; // 1.5 m
                    float second_h = 0.0f;
                    for (int bi = 0; bi < n_bins; ++bi) {
                        if (std::abs(bi - best_bin) >= kMinModeSepBins)
                            second_h = std::max(second_h, smooth[size_t(bi)]);
                    }
                    if (best_h > 0.0f && second_h >= 0.70f * best_h) {
                        any_bimodal_rejected = true;
                        continue;
                    }

                    const float mode_z = -z_max + (float(best_bin) + 0.5f) * kBinW;
                    std::vector<float> in_mode;
                    in_mode.reserve(dz_vals.size());
                    for (const float dz : dz_vals) {
                        if (std::abs(dz - mode_z) <= 0.25f)
                            in_mode.push_back(dz);
                    }
                    if (in_mode.size() >= 10) {
                        std::nth_element(in_mode.begin(),
                                         in_mode.begin() + ptrdiff_t(in_mode.size() / 2),
                                         in_mode.end());
                        dz_est = double(in_mode[in_mode.size() / 2]);
                        have_dz = true;
                    }
                }
                if (!have_dz) {
                    // Never clamp an out-of-gate fallback to the boundary; drop ambiguous seeds.
                    if (std::abs(fallback_dz) <= gate.z_m) {
                        dz_est = fallback_dz;
                        have_dz = true;
                    } else {
                        continue;
                    }
                }

                const Eigen::Matrix3d R_z = engine::expSO3(Eigen::Vector3d(0.0, 0.0, double(pk.yaw)));
                CoarseBevSeed seed;
                seed.R_target_from_src = engine::orthonormalizeSO3(Rt_T * R_z * R_s);
                seed.t_target_from_src = t_init + Rt_T * Eigen::Vector3d(double(pk.dx), double(pk.dy), dz_est);
                seed.fwd_score = double(pk.score);
                seed.rev_score = rev_score;
                seed.second_ratio = second_ratio;
                seed.dx_w = double(pk.dx);
                seed.dy_w = double(pk.dy);
                seed.dz_w = dz_est;
                seed.dyaw = double(pk.yaw);
                seeds.push_back(seed);
            }
            if (seeds.empty() && any_bimodal_rejected && rejected_ambiguous_out)
                *rejected_ambiguous_out = true;
            return seeds;
        }
    } // namespace

    IcpResult runPointToPlaneIcp(
        const VoxelSurfelMap& target_map,
        const std::vector<Eigen::Vector3d>& src_pts,
        const Eigen::Matrix3d& init_R,
        const Eigen::Vector3d& init_t,
        const double max_trans_corr_m,
        const double max_rot_corr_rad,
        const std::vector<uint8_t>* src_reflectivity) {
        IcpResult out;
        out.R_target_from_src = engine::orthonormalizeSO3(init_R);
        out.t_target_from_src = init_t;
        if (src_pts.size() < 200 || target_map.voxelCount() < 80)
            return out;

        const bool has_src_refl =
            (src_reflectivity != nullptr && src_reflectivity->size() == src_pts.size() &&
             std::any_of(src_reflectivity->begin(), src_reflectivity->end(),
                         [](const uint8_t r) { return r > 0u; }));
        constexpr double kIcpReflSigma = 40.0;

        std::vector<double> stages;
        if (max_trans_corr_m > 4.0)
            stages = {3.00, 1.50, 0.75, 0.45};
        else
            stages = {1.20, 0.50};
        std::vector<double> abs_res;
        abs_res.reserve(src_pts.size());

        struct IcpAccum {
            Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
            size_t cnt = 0;
        };
        const size_t n_src = src_pts.size();

        for (const double max_dist : stages) {
            const double max_dist_sq = max_dist * max_dist;
            const double huber = 0.25 * max_dist;
            const int search_rad = (max_dist > target_map.voxelSize() * 1.2)
                                       ? (max_trans_corr_m > 4.0 ? 4 : 3)
                                       : 1;
            for (int iter = 0; iter < 10; ++iter) {
                const Eigen::Matrix3d R_cur = out.R_target_from_src;
                const Eigen::Matrix3d R_cur_T = R_cur.transpose();
                const Eigen::Vector3d t_cur = out.t_target_from_src;

                auto evalRange = [&](const size_t begin, const size_t end, IcpAccum& acc) {
                    for (size_t i = begin; i < end; ++i) {
                        const Eigen::Vector3d& pb = src_pts[i];
                        const Eigen::Vector3d pw = R_cur * pb + t_cur;
                        Eigen::Vector3d c, n;
                        float w_surf = 1.0f;
                        float tgt_refl = 0.0f;
                        bool has_tgt_refl = false;
                        if (!target_map.findNearestPlane(pw, max_dist_sq, c, n, search_rad,
                                                         &w_surf,
                                                         has_src_refl ? &tgt_refl : nullptr,
                                                         has_src_refl ? &has_tgt_refl : nullptr))
                            continue;
                        const double r = n.dot(pw - c);
                        const double ar = std::abs(r);
                        if (ar > max_dist)
                            continue;
                        double w = (ar <= huber ? 1.0 : (huber / ar)) * double(w_surf);
                        if (has_src_refl && has_tgt_refl) {
                            const double dr = (double((*src_reflectivity)[i]) - double(tgt_refl)) / kIcpReflSigma;
                            w *= 1.0 / (1.0 + dr * dr);
                        }
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = pb.cross(R_cur_T * n);
                        J.tail<3>() = n;
                        acc.H.noalias() += w * (J * J.transpose());
                        acc.g.noalias() += (w * r) * J;
                        ++acc.cnt;
                    }
                };

                IcpAccum total;
                if (n_src >= 512) {
                    total = tbb::parallel_reduce(
                        tbb::blocked_range<size_t>(0, n_src, 256),
                        IcpAccum{},
                        [&](const tbb::blocked_range<size_t>& r, IcpAccum acc) {
                            evalRange(r.begin(), r.end(), acc);
                            return acc;
                        },
                        [](const IcpAccum& a, const IcpAccum& b) {
                            IcpAccum merged;
                            merged.H = a.H + b.H;
                            merged.g = a.g + b.g;
                            merged.cnt = a.cnt + b.cnt;
                            return merged;
                        });
                } else {
                    evalRange(0, n_src, total);
                }

                if (total.cnt < 250)
                    return out;
                Eigen::Matrix<double, 6, 6> H = total.H;
                H.diagonal().array() += 1e-3;
                const Eigen::Matrix<double, 6, 1> dx = -H.ldlt().solve(total.g);
                if (!dx.allFinite())
                    return out;
                out.R_target_from_src = engine::orthonormalizeSO3(out.R_target_from_src * engine::expSO3(dx.head<3>()));
                out.t_target_from_src += dx.tail<3>();
                if (dx.norm() < 1e-4)
                    break;
            }
        }

        // Strict verification pass (0.20 m tight plane residual + 6-DOF geometric conditioning + reflectivity).
        abs_res.clear();
        size_t tight_inliers = 0;
        Eigen::Matrix<double, 6, 6> H_verify = Eigen::Matrix<double, 6, 6>::Zero();
        const Eigen::Matrix3d R_final_T = out.R_target_from_src.transpose();
        std::vector<double> refl_diffs;
        if (has_src_refl)
            refl_diffs.reserve(src_pts.size());
        double refl_sum_s = 0.0;
        double refl_sum_t = 0.0;
        double refl_sum_ss = 0.0;
        double refl_sum_tt = 0.0;
        double refl_sum_st = 0.0;
        for (size_t i = 0; i < src_pts.size(); ++i) {
            const Eigen::Vector3d& pb = src_pts[i];
            const Eigen::Vector3d pw = out.R_target_from_src * pb + out.t_target_from_src;
            Eigen::Vector3d c, n;
            float w_surf = 1.0f;
            float tgt_refl = 0.0f;
            bool has_tgt_refl = false;
            if (!target_map.findNearestPlane(pw, 0.45 * 0.45, c, n, 1, &w_surf,
                                             has_src_refl ? &tgt_refl : nullptr,
                                             has_src_refl ? &has_tgt_refl : nullptr))
                continue;
            const double ar = std::abs(n.dot(pw - c));
            if (ar < 0.20) {
                abs_res.push_back(ar);
                ++tight_inliers;
                Eigen::Matrix<double, 6, 1> J;
                J.head<3>() = pb.cross(R_final_T * n);
                J.tail<3>() = n;
                H_verify.noalias() += J * J.transpose();
                if (has_src_refl && has_tgt_refl) {
                    const double rs = double((*src_reflectivity)[i]);
                    const double rt = double(tgt_refl);
                    refl_diffs.push_back(std::abs(rs - rt));
                    refl_sum_s += rs;
                    refl_sum_t += rt;
                    refl_sum_ss += rs * rs;
                    refl_sum_tt += rt * rt;
                    refl_sum_st += rs * rt;
                }
            }
        }
        if (abs_res.size() < 350)
            return out;
        std::nth_element(abs_res.begin(), abs_res.begin() + ptrdiff_t(abs_res.size() / 2), abs_res.end());
        out.median_res = abs_res[abs_res.size() / 2];
        out.inliers = tight_inliers;
        out.inlier_ratio = double(tight_inliers) / double(src_pts.size());

        const double rot_corr = engine::logSO3(init_R.transpose() * out.R_target_from_src).norm();
        const double trans_corr = (out.t_target_from_src - init_t).norm();
        // Coupled 6-DOF conditioning on verified geometric inliers (decoupled from intensity weights).
        const Eigen::Matrix3d H_RR = H_verify.topLeftCorner<3, 3>();
        const Eigen::Matrix3d H_Rt = H_verify.topRightCorner<3, 3>();
        const Eigen::Matrix3d H_tt = H_verify.bottomRightCorner<3, 3>();
        Eigen::Matrix3d Lambda_t =
            H_tt - H_Rt.transpose() * (H_RR + Eigen::Matrix3d::Identity() * 1e-3).ldlt().solve(H_Rt);
        Lambda_t = (0.5 * (Lambda_t + Lambda_t.transpose())).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_t(Lambda_t);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_r(H_RR);
        const double min_t_eig = eig_t.info() == Eigen::Success ? eig_t.eigenvalues()(0) : 0.0;
        const double max_t_eig = eig_t.info() == Eigen::Success ? eig_t.eigenvalues()(2) : 0.0;
        const double min_r_eig = eig_r.info() == Eigen::Success ? eig_r.eigenvalues()(0) : 0.0;

        out.accepted = (out.inliers >= 400 &&
                        out.inlier_ratio >= 0.32 &&
                        out.median_res <= 0.055 &&
                        trans_corr < max_trans_corr_m &&
                        rot_corr < max_rot_corr_rad &&
                        min_r_eig > 5.0 &&
                        min_t_eig > 35.0 &&
                        min_t_eig > 0.03 * std::max(max_t_eig, 1.0));

        // Intensity-assisted false-loop discrimination: reject geometrically ambiguous twin
        // loops only when reflectivity mismatch is stark and statistically well-supported,
        // never when reflectivity is uniform or absent.
        out.reflectivity_inliers = refl_diffs.size();
        if (refl_diffs.size() >= 150) {
            const double n_rp = double(refl_diffs.size());
            const double mean_s = refl_sum_s / n_rp;
            const double mean_t = refl_sum_t / n_rp;
            const double var_s = std::max(0.0, refl_sum_ss / n_rp - mean_s * mean_s);
            const double var_t = std::max(0.0, refl_sum_tt / n_rp - mean_t * mean_t);
            const double std_s = std::sqrt(var_s);
            const double std_t = std::sqrt(var_t);
            const bool both_textured = (std_s >= 15.0 && std_t >= 15.0);
            if (both_textured) {
                const double cov = refl_sum_st / n_rp - mean_s * mean_t;
                out.reflectivity_corr = std::clamp(cov / (std_s * std_t), -1.0, 1.0);
            }
            std::nth_element(refl_diffs.begin(),
                             refl_diffs.begin() + ptrdiff_t(refl_diffs.size() / 2),
                             refl_diffs.end());
            out.reflectivity_mad = refl_diffs[refl_diffs.size() / 2];

            if (out.accepted) {
                const bool stark_level_mismatch = (out.reflectivity_mad > 65.0);
                const bool stark_pattern_mismatch =
                    (both_textured && out.reflectivity_corr < 0.15 && out.reflectivity_mad > 40.0);
                const bool marginal_geom = (out.inlier_ratio < 0.50 || out.median_res > 0.035);
                const bool marginal_refl_mismatch =
                    marginal_geom && ((both_textured && out.reflectivity_corr < 0.25 && out.reflectivity_mad > 35.0) ||
                                      out.reflectivity_mad > 50.0);
                if (stark_level_mismatch || stark_pattern_mismatch || marginal_refl_mismatch) {
                    out.accepted = false;
                    out.rejected_by_reflectivity = true;
                }
            }
        }
        return out;
    }

    std::optional<PoseGraphEdge> tryLoopClosure(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const size_t cur_id,
        const size_t min_kf_gap,
        const double max_xy_radius_m,
        IcpResult* icp_out,
        bool* had_candidate_out,
        const double max_dz_m,
        const double max_trans_corr_m,
        const std::vector<std::pair<size_t, size_t>>* existing_loops,
        const std::vector<uint8_t>* query_reflectivity) {
        if (had_candidate_out)
            *had_candidate_out = false;
        if (cur_id < min_kf_gap || cur_id >= lidar_kfs.size())
            return std::nullopt;

        auto isAlreadyLinked = [&](const size_t cand_j) -> bool {
            if (!existing_loops)
                return false;
            for (const auto& [a, b] : *existing_loops) {
                const size_t da = a > cand_j ? (a - cand_j) : (cand_j - a);
                const size_t db = b > cur_id ? (b - cur_id) : (cur_id - b);
                if (da <= 10 && db <= 4)
                    return true;
                const size_t da2 = a > cur_id ? (a - cur_id) : (cur_id - a);
                const size_t db2 = b > cand_j ? (b - cand_j) : (cand_j - b);
                if (da2 <= 4 && db2 <= 10)
                    return true;
            }
            return false;
        };

        const double max_d2 = max_xy_radius_m * max_xy_radius_m;
        std::vector<std::pair<double, size_t>> nearby;
        nearby.reserve(64);
        for (size_t j = 0; j + min_kf_gap <= cur_id; ++j) {
            if (isAlreadyLinked(j))
                continue;
            const Eigen::Vector3d d = lidar_kfs[cur_id].p_WI - lidar_kfs[j].p_WI;
            if (std::abs(d.z()) > max_dz_m)
                continue;
            const double d2 = d.x() * d.x() + d.y() * d.y();
            if (d2 < max_d2)
                nearby.emplace_back(d2, j);
        }
        if (nearby.empty())
            return std::nullopt;
        if (had_candidate_out)
            *had_candidate_out = true;
        std::sort(nearby.begin(), nearby.end());

        // Select up to 3 temporally separated candidate clusters (>= 15 KFs apart), reserving slots
        // for long-range revisits (gap >= 60 KFs) so local turnaround loops never crowd out true
        // global loop closures while keeping global sweep latency tight (~5-8 s).
        constexpr size_t kMaxCandidates = 3;
        constexpr size_t kClusterSepKf = 15;
        constexpr size_t kLongRangeGapKf = 60;
        std::vector<size_t> cand_js;
        cand_js.reserve(kMaxCandidates);

        auto tryAddCluster = [&](const size_t j) {
            for (const size_t prev : cand_js) {
                const size_t gap = j > prev ? (j - prev) : (prev - j);
                if (gap < kClusterSepKf)
                    return;
            }
            cand_js.push_back(j);
        };

        // Prioritize up to 2 nearest long-range clusters first.
        for (const auto& [d2, j] : nearby) {
            if (cur_id >= j + kLongRangeGapKf) {
                tryAddCluster(j);
                if (cand_js.size() >= 2)
                    break;
            }
        }
        // Fill remaining slots with nearest temporally distinct clusters overall.
        for (const auto& [d2, j] : nearby) {
            if (cand_js.size() >= kMaxCandidates)
                break;
            tryAddCluster(j);
        }

        std::optional<PoseGraphEdge> best_edge;
        IcpResult best_icp;
        IcpResult last_icp;
        const auto cum_path = computeCumulativePathLengths(lidar_kfs);
        for (const size_t cand_j : cand_js) {
            const double path_len_m = cum_path.total[cur_id] - cum_path.total[cand_j];
            const double horiz_len_m = cum_path.horiz[cur_id] - cum_path.horiz[cand_j];
            const LoopPathGate gate = loopGateForPathLength(path_len_m, horiz_len_m);
            const double eff_max_trans = std::min(max_trans_corr_m, gate.trans_m);
            double eff_max_dz = std::min(max_dz_m, gate.z_m);
            const double rot_gate = std::min(max_trans_corr_m > 4.0 ? 0.35 : 0.28, gate.yaw_rad + 0.08);

            // Build local fine (0.25 m) target submap in cand_j's IMU frame; coarse (1.0 m)
            // submap is built lazily only if BEV finds no vertical-structure seeds.
            VoxelSurfelMap submap(0.25, 20, 0.08, 120'000);
            const bool can_use_bev = (path_len_m >= 60.0 && eff_max_trans > 2.2);
            std::optional<VoxelSurfelMap> coarse_submap;
            const Eigen::Matrix3d& Rj = lidar_kfs[cand_j].R_WI;
            const Eigen::Matrix3d Rj_T = Rj.transpose();
            const Eigen::Vector3d& pj = lidar_kfs[cand_j].p_WI;
            const size_t j0 = cand_j > 5 ? cand_j - 5 : 0;
            const size_t j1 = std::min(lidar_kfs.size() - 1, cand_j + 5);
            double submap_z_sum = 0.0;
            size_t submap_z_cnt = 0;
            std::vector<Eigen::Vector3d> tgt_pts_all;
            std::vector<uint8_t> tgt_refl_all;
            const bool keep_tgt_pts = can_use_bev || (eff_max_dz > 1.5);
            if (keep_tgt_pts)
                tgt_pts_all.reserve(24'000);
            for (size_t k = j0; k <= j1; ++k) {
                const Eigen::Matrix3d R_jk = Rj_T * lidar_kfs[k].R_WI;
                const Eigen::Vector3d t_jk = Rj_T * (lidar_kfs[k].p_WI - pj);
                std::vector<Eigen::Vector3d> pts_j;
                pts_j.reserve(lidar_kfs[k].scan_imu_icp.size());
                for (const auto& pt : lidar_kfs[k].scan_imu_icp) {
                    const Eigen::Vector3d q = R_jk * pt + t_jk;
                    pts_j.push_back(q);
                    submap_z_sum += (lidar_kfs[k].R_WI * pt + lidar_kfs[k].p_WI).z();
                    ++submap_z_cnt;
                }
                const std::vector<uint8_t>* kf_refl =
                    (!lidar_kfs[k].scan_imu_icp_refl.empty() &&
                     lidar_kfs[k].scan_imu_icp_refl.size() == pts_j.size())
                        ? &lidar_kfs[k].scan_imu_icp_refl
                        : nullptr;
                submap.insert(pts_j, kf_refl);
                if (keep_tgt_pts) {
                    tgt_pts_all.insert(tgt_pts_all.end(), pts_j.begin(), pts_j.end());
                    if (kf_refl != nullptr)
                        tgt_refl_all.insert(tgt_refl_all.end(), kf_refl->begin(), kf_refl->end());
                }
            }
            submap.finalizePlanes();

            const std::vector<uint8_t>* cur_refl =
                (query_reflectivity != nullptr &&
                 query_reflectivity->size() == lidar_kfs[cur_id].scan_imu_icp.size())
                    ? query_reflectivity
                    : ((!lidar_kfs[cur_id].scan_imu_icp_refl.empty() &&
                        lidar_kfs[cur_id].scan_imu_icp_refl.size() == lidar_kfs[cur_id].scan_imu_icp.size())
                           ? &lidar_kfs[cur_id].scan_imu_icp_refl
                           : nullptr);

            const Eigen::Matrix3d& R_cur = lidar_kfs[cur_id].R_WI;
            const Eigen::Vector3d& p_cur = lidar_kfs[cur_id].p_WI;
            const Eigen::Matrix3d init_R = Rj_T * R_cur;
            const Eigen::Vector3d init_t = Rj_T * (p_cur - pj);

            // Overhead ceiling-slab veto (independent of path length L): indoors with a flat ceiling
            // clearance H_c, any |dz| >= H_c - 0.30 m crosses a floor slab and is rejected.
            if (eff_max_dz > 1.5) {
                double hc = 0.0;
                if (!tgt_pts_all.empty() && estimateOverheadSlabClearance(tgt_pts_all, Rj, hc))
                    eff_max_dz = std::min(eff_max_dz, std::max(0.8, hc - 0.30));
                if (estimateOverheadSlabClearance(lidar_kfs[cur_id].scan_imu_icp, R_cur, hc))
                    eff_max_dz = std::min(eff_max_dz, std::max(0.8, hc - 0.30));
            }
            const LoopPathGate eff_gate{eff_max_trans, eff_max_dz, gate.yaw_rad, gate.tilt_rad};

            auto checkPathAndOrientationGates = [&](IcpResult& res) {
                if (!res.accepted)
                    return;
                const Eigen::Vector3d dt_j = res.t_target_from_src - init_t;
                const Eigen::Vector3d dt_w = Rj * dt_j;
                const double tot_t = dt_j.norm();
                const double tot_r = engine::logSO3(init_R.transpose() * res.R_target_from_src).norm();
                if (tot_t >= eff_max_trans || std::abs(dt_w.z()) > eff_max_dz || tot_r >= rot_gate) {
                    res.accepted = false;
                    return;
                }
                // Separate world yaw vs tilt change: gravity constrains tilt tightly even on long loops.
                const Eigen::Matrix3d R_cur_corr = Rj * res.R_target_from_src;
                double dyaw_w = 0.0;
                if (worldYawResidualAndJacobian(R_cur_corr, R_cur, dyaw_w)) {
                    if (std::abs(dyaw_w) > gate.yaw_rad + 0.04) {
                        res.accepted = false;
                        return;
                    }
                    const Eigen::Matrix3d R_no_yaw = engine::expSO3(Eigen::Vector3d(0.0, 0.0, -dyaw_w)) * R_cur_corr;
                    const double dtilt = engine::logSO3(R_cur.transpose() * R_no_yaw).norm();
                    if (dtilt > gate.tilt_rad) {
                        res.accepted = false;
                        return;
                    }
                }
            };

            auto attemptIcpFrom = [&](const Eigen::Matrix3d& start_R, const Eigen::Vector3d& start_t,
                                      const bool from_bev_seed = false) -> IcpResult {
                Eigen::Matrix3d seed_R = start_R;
                Eigen::Vector3d seed_t = start_t;
                bool coarse_seeded = from_bev_seed;
                if (!from_bev_seed && coarse_submap && coarse_submap->voxelCount() >= 40) {
                    const auto coarse = runPointToPlaneIcp(
                        *coarse_submap, lidar_kfs[cur_id].scan_imu_icp, start_R, start_t,
                        eff_max_trans, rot_gate, cur_refl);
                    if (coarse.t_target_from_src.allFinite() &&
                        (coarse.t_target_from_src - init_t).norm() < eff_max_trans &&
                        engine::logSO3(init_R.transpose() * coarse.R_target_from_src).norm() < rot_gate) {
                        seed_R = coarse.R_target_from_src;
                        seed_t = coarse.t_target_from_src;
                        coarse_seeded = true;
                    }
                }
                const double fine_trans_gate = from_bev_seed
                                                   ? 2.0
                                                   : (can_use_bev
                                                          ? std::min(eff_max_trans, 2.5)
                                                          : (coarse_seeded ? std::min(eff_max_trans, 4.0) : eff_max_trans));
                const double fine_rot_gate = from_bev_seed ? 0.12 : rot_gate;
                auto res = runPointToPlaneIcp(
                    submap, lidar_kfs[cur_id].scan_imu_icp, seed_R, seed_t,
                    fine_trans_gate, fine_rot_gate, cur_refl);
                checkPathAndOrientationGates(res);
                return res;
            };

            auto icp = attemptIcpFrom(init_R, init_t, false);

            // For long-range revisits, run global 4-DOF BEV vertical-structure alignment + Z-mode
            // whenever direct tight ICP failed OR had moderate inlier ratio (< 0.75) so a flat-ground
            // local minimum can never shadow the true vertical-structure global alignment.
            bool bev_aliased = false;
            if (can_use_bev && !tgt_pts_all.empty() && (!icp.accepted || icp.inlier_ratio < 0.75)) {
                std::vector<Eigen::Vector3d> src_pts_local;
                const size_t c0 = cur_id > 2 ? cur_id - 2 : 0;
                const size_t c1 = std::min(lidar_kfs.size() - 1, cur_id + 2);
                const Eigen::Matrix3d R_cur_T = R_cur.transpose();
                src_pts_local.reserve(10'000);
                for (size_t k = c0; k <= c1; ++k) {
                    const Eigen::Matrix3d R_ck = R_cur_T * lidar_kfs[k].R_WI;
                    const Eigen::Vector3d t_ck = R_cur_T * (lidar_kfs[k].p_WI - p_cur);
                    for (const auto& pt : lidar_kfs[k].scan_imu_icp)
                        src_pts_local.push_back(R_ck * pt + t_ck);
                }
                bool bev_ambiguous = false;
                const auto bev_seeds = coarseAlignBev4Dof(
                    tgt_pts_all, src_pts_local, Rj, pj, R_cur, p_cur, eff_gate, &bev_ambiguous);
                if (bev_ambiguous) {
                    bev_aliased = true;
                    icp.accepted = false;
                } else if (!bev_seeds.empty()) {
                    std::vector<IcpResult> bev_verified;
                    bev_verified.reserve(bev_seeds.size());
                    for (const auto& seed : bev_seeds) {
                        const auto retry = attemptIcpFrom(seed.R_target_from_src, seed.t_target_from_src, true);
                        if (retry.accepted)
                            bev_verified.push_back(retry);
                    }
                    // If two distinct BEV peaks both verify at substantially different poses,
                    // geometric aliasing (periodic architecture) is proven -> reject candidate.
                    for (size_t a = 0; a < bev_verified.size() && !bev_aliased; ++a) {
                        for (size_t b = a + 1; b < bev_verified.size(); ++b) {
                            const double dp =
                                (bev_verified[a].t_target_from_src - bev_verified[b].t_target_from_src).norm();
                            const double dr = engine::logSO3(bev_verified[a].R_target_from_src.transpose() *
                                                             bev_verified[b].R_target_from_src)
                                                  .norm();
                            if (dp > 0.50 || dr > 0.05) {
                                bev_aliased = true;
                                break;
                            }
                        }
                    }
                    if (bev_aliased) {
                        icp.accepted = false;
                    } else if (!bev_verified.empty()) {
                        // Pick the best verified BEV candidate, then check for near-tied
                        // geometric disagreement against direct ICP (rejects ambiguous periodic
                        // ties while allowing a clearly superior BEV wall+ground peak to rescue
                        // a weak ground-only local minimum).
                        IcpResult best_bev = bev_verified.front();
                        for (size_t b = 1; b < bev_verified.size(); ++b) {
                            const auto& retry = bev_verified[b];
                            if (retry.inlier_ratio > best_bev.inlier_ratio + 1e-4 ||
                                (std::abs(retry.inlier_ratio - best_bev.inlier_ratio) <= 1e-4 &&
                                 retry.median_res < best_bev.median_res)) {
                                best_bev = retry;
                            }
                        }
                        if (icp.accepted) {
                            const double dp = (best_bev.t_target_from_src - icp.t_target_from_src).norm();
                            const double dr = engine::logSO3(best_bev.R_target_from_src.transpose() *
                                                             icp.R_target_from_src)
                                                  .norm();
                            if ((dp > 0.50 || dr > 0.05) &&
                                std::abs(best_bev.inlier_ratio - icp.inlier_ratio) < 0.10) {
                                bev_aliased = true;
                                icp.accepted = false;
                            }
                        }
                        if (!bev_aliased &&
                            (!icp.accepted || best_bev.inlier_ratio > icp.inlier_ratio + 1e-4 ||
                             (std::abs(best_bev.inlier_ratio - icp.inlier_ratio) <= 1e-4 &&
                              best_bev.median_res < icp.median_res))) {
                            icp = best_bev;
                        }
                    }
                } else if (!icp.accepted && eff_max_trans > 4.0) {
                    // Structure-poor long loop (< 60 vertical BEV cells): fall back lazily to 1.0 m
                    // coarse-to-fine ICP so terrain/tunnel revisits without walls still work.
                    coarse_submap.emplace(1.0, 40, 0.15, 30'000);
                    const std::vector<uint8_t>* refl_ptr =
                        (tgt_refl_all.size() == tgt_pts_all.size()) ? &tgt_refl_all : nullptr;
                    coarse_submap->insert(tgt_pts_all, refl_ptr);
                    coarse_submap->finalizePlanes();
                    const auto retry = attemptIcpFrom(init_R, init_t, false);
                    if (retry.accepted)
                        icp = retry;
                }
            }

            // If vertical drift still exceeds coarse capture radius, retry once with a Z-centroid
            // seed while strictly enforcing total path-length, slab-crossing, and verification gates.
            if (!bev_aliased && !icp.accepted && eff_max_trans > 4.0 && submap_z_cnt > 100 &&
                !lidar_kfs[cur_id].scan_imu_icp.empty()) {
                double src_z_sum = 0.0;
                for (const auto& pt : lidar_kfs[cur_id].scan_imu_icp)
                    src_z_sum += (R_cur * pt + p_cur).z();
                const double submap_z_mean = submap_z_sum / double(submap_z_cnt);
                const double src_z_mean = src_z_sum / double(lidar_kfs[cur_id].scan_imu_icp.size());
                const double dz_raw = submap_z_mean - src_z_mean;
                if (std::abs(dz_raw) > 1.2 && std::abs(dz_raw) <= eff_max_dz) {
                    const Eigen::Vector3d shifted_t = init_t + Rj_T * Eigen::Vector3d(0.0, 0.0, dz_raw);
                    const auto retry = attemptIcpFrom(init_R, shifted_t, false);
                    if (retry.accepted)
                        icp = retry;
                }
            }

            last_icp = icp;
            if (!icp.accepted)
                continue;
            if (!best_edge ||
                icp.inlier_ratio > best_icp.inlier_ratio + 1e-4 ||
                (std::abs(icp.inlier_ratio - best_icp.inlier_ratio) <= 1e-4 && icp.median_res < best_icp.median_res)) {
                PoseGraphEdge le;
                le.from = cand_j;
                le.to = cur_id;
                le.R_from_to = icp.R_target_from_src;
                le.t_from_to = icp.t_target_from_src;
                le.info_r = 1.0 / (0.006 * 0.006);
                le.info_t = 1.0 / (0.020 * 0.020);
                le.is_loop = true;
                best_edge = le;
                best_icp = icp;
            }
        }
        if (icp_out)
            *icp_out = best_edge ? best_icp : last_icp;
        return best_edge;
    }

    PoseGraphEdge makeOdometryEdge(
        const LidarKeyframe& prev,
        const LidarKeyframe& cur) {
        PoseGraphEdge oe;
        oe.from = prev.id;
        oe.to = cur.id;
        oe.R_from_to = prev.R_WI.transpose() * cur.R_WI;
        oe.t_from_to = prev.R_WI.transpose() * (cur.p_WI - prev.p_WI);
        const double step_dist = oe.t_from_to.norm();
        const double step_rot = engine::logSO3(oe.R_from_to).norm();
        const bool span_degen = cur.has_degenerate_scan;
        const double span_rmse = cur.span_mean_rmse_m > 0.0 ? cur.span_mean_rmse_m : 0.065;
        const double rmse_scale = std::clamp(span_rmse / 0.065, 0.75, 2.5);
        const double overlap_scale =
            (cur.span_min_inlier_ratio > 0.0 && cur.span_min_inlier_ratio < 0.45)
                ? std::clamp(0.45 / std::max(cur.span_min_inlier_ratio, 0.15), 1.0, 2.5)
                : 1.0;
        const double qual = rmse_scale * overlap_scale;
        const double sigma_r =
            std::max(0.0022, 0.0018 * step_dist + 0.0025 * step_rot) * qual * (span_degen ? 2.5 : 1.0);
        const double sigma_t = std::max(0.012, 0.010 * step_dist) * qual * (span_degen ? 4.0 : 1.0);
        oe.info_r = 1.0 / (sigma_r * sigma_r);
        oe.info_t = 1.0 / (sigma_t * sigma_t);

        if (cur.has_rel_cov && cur.rel_cov_6x6.allFinite()) {
            // Combine calibrated baseline floor with directional IESKF state-clone relative
            // covariance so weak axes absorb drift while well-constrained indoor axes stay rigid.
            constexpr double kIeskfCovScale = 1.0;
            Eigen::Matrix<double, 6, 6> Sigma_total = Eigen::Matrix<double, 6, 6>::Zero();
            Sigma_total.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (sigma_r * sigma_r);
            Sigma_total.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (sigma_t * sigma_t);
            Sigma_total += kIeskfCovScale * 0.5 * (cur.rel_cov_6x6 + cur.rel_cov_6x6.transpose());
            Sigma_total = (0.5 * (Sigma_total + Sigma_total.transpose())).eval();
            const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
            const Eigen::Matrix<double, 6, 6> info = Sigma_total.ldlt().solve(I6);
            if (info.allFinite()) {
                oe.info_6x6 = (0.5 * (info + info.transpose())).eval();
                oe.use_info_6x6 = true;
            }
        }
        oe.is_loop = false;
        return oe;
    }

    size_t pruneInconsistentLoopEdges(
        const std::vector<Eigen::Matrix3d>& R_list,
        const std::vector<Eigen::Vector3d>& p_list,
        std::vector<PoseGraphEdge>& edges,
        const double max_trans_err_m,
        const double max_rot_err_rad) {
        const size_t N = R_list.size();
        size_t pruned = 0;
        edges.erase(
            std::remove_if(edges.begin(), edges.end(), [&](const PoseGraphEdge& e) {
                if (!e.is_loop || e.from >= N || e.to >= N)
                    return false;
                const Eigen::Matrix3d RiT = R_list[e.from].transpose();
                const Eigen::Vector3d er = engine::logSO3(e.R_from_to.transpose() * RiT * R_list[e.to]);
                const Eigen::Vector3d et = RiT * (p_list[e.to] - p_list[e.from]) - e.t_from_to;
                if (et.norm() > max_trans_err_m || er.norm() > max_rot_err_rad) {
                    ++pruned;
                    return true;
                }
                return false;
            }),
            edges.end());
        return pruned;
    }

    size_t pruneInconsistentGnssPriors(
        const std::vector<Eigen::Matrix3d>& R_list,
        const std::vector<Eigen::Vector3d>& p_list,
        std::vector<GnssPriorFactor>& gnss_priors,
        const double max_horiz_err_m,
        const double max_vert_err_m,
        const double max_sigma_mult,
        const size_t min_remaining) {
        const size_t N = R_list.size();
        if (gnss_priors.size() <= min_remaining || N == 0)
            return 0;

        std::vector<GnssPriorFactor> kept;
        kept.reserve(gnss_priors.size());
        size_t pruned = 0;
        for (const auto& g : gnss_priors) {
            if (g.kf_id >= N || !g.p_world_target.allFinite() || !g.R_enu_from_world.allFinite()) {
                ++pruned;
                continue;
            }
            const bool has_lever = g.lever_arm_imu.squaredNorm() > 1e-12;
            const Eigen::Vector3d p_ant_w =
                has_lever ? Eigen::Vector3d(p_list[g.kf_id] + R_list[g.kf_id] * g.lever_arm_imu)
                          : p_list[g.kf_id];
            const Eigen::Vector3d err_enu = g.R_enu_from_world * (p_ant_w - g.p_world_target);
            const double se_raw = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
            const double sn_raw = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
            const double se = std::hypot(se_raw, 0.020);
            const double sn = std::hypot(sn_raw, 0.020);
            const double sv = std::hypot(g.sigma_v_m, 0.035);
            const double horiz_tol = std::max(max_horiz_err_m, max_sigma_mult * std::max(se, sn));
            const double vert_tol = std::max(max_vert_err_m, max_sigma_mult * sv);
            const bool bad_h = err_enu.head<2>().norm() > horiz_tol;
            const bool bad_v = g.use_vertical && g.sigma_v_m > 0.0 && std::abs(err_enu.z()) > vert_tol;
            if (bad_h || bad_v) {
                ++pruned;
                continue;
            }
            kept.push_back(g);
        }
        if (pruned == 0 || kept.size() < min_remaining)
            return 0;
        gnss_priors.swap(kept);
        return pruned;
    }

    void optimizePoseGraph(
        std::vector<Eigen::Matrix3d>& R_list,
        std::vector<Eigen::Vector3d>& p_list,
        const std::vector<PoseGraphEdge>& edges,
        const std::vector<Eigen::Vector3d>& gravity_body_down,
        const std::vector<uint8_t>* has_gravity_obs,
        const std::vector<GnssPriorFactor>* gnss_priors,
        const bool warm_start) {
        const size_t N = R_list.size();
        if (N < 3 || edges.empty())
            return;
        const int dim = int(6 * N);

        size_t valid_gnss_count = 0;
        bool any_gnss_vertical = false;
        if (gnss_priors != nullptr) {
            for (const auto& g : *gnss_priors) {
                const double se = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
                const double sn = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
                if (g.kf_id < N && se > 0.0 && sn > 0.0 && g.p_world_target.allFinite() &&
                    g.R_enu_from_world.allFinite()) {
                    ++valid_gnss_count;
                    if (g.use_vertical && g.sigma_v_m > 0.0)
                        any_gnss_vertical = true;
                }
            }
        }
        bool any_gravity_obs = false;
        for (size_t i = 0; i < N; ++i) {
            if (has_gravity_obs && (i >= has_gravity_obs->size() || (*has_gravity_obs)[i] == 0))
                continue;
            if (i < gravity_body_down.size() && gravity_body_down[i].squaredNorm() >= 0.5) {
                any_gravity_obs = true;
                break;
            }
        }

        const Eigen::Matrix3d R0_anchor = R_list[0];
        const Eigen::Vector3d p0_anchor = p_list[0];
        const Eigen::Vector3d u0_world_up_body = R0_anchor.transpose() * Eigen::Vector3d::UnitZ();
        std::vector<Eigen::Vector3d> init_body_up(N);
        for (size_t i = 0; i < N; ++i)
            init_body_up[i] = R_list[i].transpose() * Eigen::Vector3d::UnitZ();

        // Honest accel-bias-limited gravity weight (sigma ~0.005 rad = 0.29 deg) when no 3D RTK
        // sets global vertical, and softer weight when 3D RTK vertical anchors the world frame.
        const double kWGravBase =
            (valid_gnss_count >= 3 && any_gnss_vertical) ? (1.0 / (0.015 * 0.015)) : (1.0 / (0.005 * 0.005));
        constexpr double kGravCauchy = 0.03 * 0.03;
        // When no RTK gauge is active but gravity observations exist, pin only p[0] (3 DOF) and
        // world-Z yaw of R[0] (1 DOF) so KF 0's roll/pitch can unbend freely to true gravity.
        const bool yaw_only_gauge = (valid_gnss_count < 3) && any_gravity_obs;
        const size_t grav_start = (valid_gnss_count < 3 && !yaw_only_gauge) ? 1 : 0;

        auto evalObjective = [&](const std::vector<Eigen::Matrix3d>& R_cur,
                                 const std::vector<Eigen::Vector3d>& p_cur,
                                 const double loop_cauchy,
                                 const double gnss_cauchy,
                                 const double w_tilt_init) -> double {
            double cost = 0.0;
            if (valid_gnss_count < 3) {
                const Eigen::Vector3d ep0 = p_cur[0] - p0_anchor;
                double r_yaw = 0.0;
                if (yaw_only_gauge && worldYawResidualAndJacobian(R_cur[0], R0_anchor, r_yaw)) {
                    cost += 0.5 * 1e9 * (r_yaw * r_yaw + ep0.squaredNorm());
                } else {
                    const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_cur[0]);
                    cost += 0.5 * 1e9 * (er0.squaredNorm() + ep0.squaredNorm());
                }
            } else {
                if (!any_gravity_obs) {
                    const Eigen::Vector3d e_tilt = R_cur[0] * u0_world_up_body - Eigen::Vector3d::UnitZ();
                    cost += 0.5 * 1e6 * e_tilt.squaredNorm();
                }
                if (!any_gnss_vertical) {
                    const double ez0 = p_cur[0].z() - p0_anchor.z();
                    cost += 0.5 * 1e9 * ez0 * ez0;
                }
                const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_cur[0]);
                const Eigen::Vector3d ep0 = p_cur[0] - p0_anchor;
                cost += 0.5 * 1e-3 * (er0.squaredNorm() + ep0.squaredNorm());
            }
            if (w_tilt_init > 0.0) {
                for (size_t i = 0; i < N; ++i) {
                    const Eigen::Vector3d et = R_cur[i] * init_body_up[i] - Eigen::Vector3d::UnitZ();
                    cost += 0.5 * w_tilt_init * et.squaredNorm();
                }
            }

            for (size_t i = grav_start; i < N; ++i) {
                if (has_gravity_obs && (i >= has_gravity_obs->size() || (*has_gravity_obs)[i] == 0))
                    continue;
                if (i >= gravity_body_down.size() || gravity_body_down[i].squaredNorm() < 0.5)
                    continue;
                const Eigen::Vector3d err = R_cur[i] * gravity_body_down[i] - Eigen::Vector3d(0.0, 0.0, -1.0);
                cost += 0.5 * kWGravBase * kGravCauchy * std::log1p(err.squaredNorm() / kGravCauchy);
            }

            if (gnss_priors != nullptr && valid_gnss_count > 0) {
                for (const auto& g : *gnss_priors) {
                    const double se_raw = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
                    const double sn_raw = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
                    if (g.kf_id >= N || !(se_raw > 0.0) || !(sn_raw > 0.0) || !g.p_world_target.allFinite() ||
                        !g.R_enu_from_world.allFinite()) {
                        continue;
                    }
                    const double se = std::hypot(se_raw, 0.020);
                    const double sn = std::hypot(sn_raw, 0.020);
                    const double sv = std::hypot(g.sigma_v_m, 0.035);
                    const double we = 1.0 / (se * se);
                    const double wn = 1.0 / (sn * sn);
                    const double wv = (g.use_vertical && g.sigma_v_m > 0.0) ? (1.0 / (sv * sv)) : 0.0;
                    const bool has_lever = g.lever_arm_imu.squaredNorm() > 1e-12;
                    const Eigen::Vector3d p_ant_w = has_lever
                                                        ? Eigen::Vector3d(p_cur[g.kf_id] + R_cur[g.kf_id] * g.lever_arm_imu)
                                                        : p_cur[g.kf_id];
                    const Eigen::Vector3d err_enu = g.R_enu_from_world * (p_ant_w - g.p_world_target);
                    const double chi2 = we * err_enu.x() * err_enu.x() + wn * err_enu.y() * err_enu.y() +
                                        wv * err_enu.z() * err_enu.z();
                    cost += 0.5 * gnss_cauchy * std::log1p(chi2 / gnss_cauchy);
                }
            }

            for (const auto& e : edges) {
                const Eigen::Matrix3d RiT = R_cur[e.from].transpose();
                const Eigen::Vector3d er = engine::logSO3(e.R_from_to.transpose() * RiT * R_cur[e.to]);
                const Eigen::Vector3d et = RiT * (p_cur[e.to] - p_cur[e.from]) - e.t_from_to;
                double n2 = 0.0;
                if (e.use_info_6x6) {
                    Eigen::Matrix<double, 6, 1> err;
                    err.head<3>() = er;
                    err.tail<3>() = et;
                    n2 = std::max(0.0, double(err.transpose() * e.info_6x6 * err));
                } else {
                    n2 = e.info_r * er.squaredNorm() + e.info_t * et.squaredNorm();
                }
                if (e.is_loop)
                    cost += 0.5 * loop_cauchy * std::log1p(n2 / loop_cauchy);
                else
                    cost += 0.5 * n2;
            }
            return cost;
        };

        // Progressive gravity-constrained GNC stages: on fresh GNSS-anchored solves, first align
        // global (x, y, z, yaw) while holding initial world roll/pitch softly, then release full
        // 6-DOF refinement governed by odometry covariance, static gravity, loops, and RTK.
        struct GncStage {
            double loop_cauchy;
            double gnss_cauchy;
            double w_tilt_init;
            int max_iters;
        };
        const double init_tilt_w = (!warm_start && valid_gnss_count >= 3) ? 1e4 : 0.0;
        const std::vector<GncStage> stages = warm_start
                                                 ? std::vector<GncStage>{{100.0, 36.0, 0.0, 10},
                                                                         {25.0, 9.0, 0.0, 14}}
                                                 : std::vector<GncStage>{{1e5, 1e5, init_tilt_w, 8},
                                                                         {2500.0, 400.0, 0.0, 8},
                                                                         {100.0, 36.0, 0.0, 10},
                                                                         {25.0, 9.0, 0.0, 14}};

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(edges.size() * 144 + N * 36 + valid_gnss_count * 36 + 36);
        std::vector<Eigen::Matrix3d> R_trial(N);
        std::vector<Eigen::Vector3d> p_trial(N);

        for (const auto& stage : stages) {
            const double loop_cauchy = stage.loop_cauchy;
            const double gnss_cauchy = stage.gnss_cauchy;
            const double w_tilt_init = stage.w_tilt_init;
            double cur_cost = evalObjective(R_list, p_list, loop_cauchy, gnss_cauchy, w_tilt_init);
            double lambda = 1e-4;

            for (int iter = 0; iter < stage.max_iters; ++iter) {
                triplets.clear();
                Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);

                auto addBlock = [&](const int bi, const int bj, const Eigen::Matrix<double, 6, 6>& M) {
                    for (int r = 0; r < 6; ++r)
                        for (int c = 0; c < 6; ++c)
                            if (M(r, c) != 0.0)
                                triplets.emplace_back(bi + r, bj + c, M(r, c));
                };

                if (valid_gnss_count < 3) {
                    // Anchor keyframe 0 translation and either world-Z yaw only (when gravity
                    // observations fix global roll/pitch) or full SO(3) when no gravity exists.
                    double r_yaw = 0.0;
                    Eigen::RowVector3d J_yaw;
                    if (yaw_only_gauge && worldYawResidualAndJacobian(R_list[0], R0_anchor, r_yaw, &J_yaw)) {
                        const Eigen::Matrix3d Hr0 = 1e9 * (J_yaw.transpose() * J_yaw);
                        const Eigen::Vector3d gr0 = 1e9 * (J_yaw.transpose() * r_yaw);
                        for (int r = 0; r < 3; ++r) {
                            b(r) += gr0(r);
                            for (int c = 0; c < 3; ++c)
                                if (Hr0(r, c) != 0.0)
                                    triplets.emplace_back(r, c, Hr0(r, c));
                        }
                    } else {
                        const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_list[0]);
                        const Eigen::Matrix3d Jr0 = rightJacobianInverseSO3(er0);
                        const Eigen::Matrix3d Hr0 = 1e9 * (Jr0.transpose() * Jr0);
                        const Eigen::Vector3d gr0 = 1e9 * (Jr0.transpose() * er0);
                        for (int r = 0; r < 3; ++r) {
                            b(r) += gr0(r);
                            for (int c = 0; c < 3; ++c)
                                if (Hr0(r, c) != 0.0)
                                    triplets.emplace_back(r, c, Hr0(r, c));
                        }
                    }
                    const Eigen::Vector3d ep0 = p_list[0] - p0_anchor;
                    for (int k = 0; k < 3; ++k) {
                        triplets.emplace_back(3 + k, 3 + k, 1e9);
                        b(3 + k) += 1e9 * ep0(k);
                    }
                } else {
                    // RTK position priors constrain global translation and yaw; keep rank-aware world-frame
                    // gauge anchors only for unconstrained DOFs (world tilt if no gravity obs, world Z if 2D).
                    if (!any_gravity_obs) {
                        const Eigen::Vector3d e_tilt = R_list[0] * u0_world_up_body - Eigen::Vector3d::UnitZ();
                        const Eigen::Matrix3d J_t = -R_list[0] * engine::skew(u0_world_up_body);
                        const Eigen::Matrix3d H_t = 1e6 * (J_t.transpose() * J_t);
                        const Eigen::Vector3d g_t = 1e6 * (J_t.transpose() * e_tilt);
                        for (int r = 0; r < 3; ++r) {
                            b(r) += g_t(r);
                            for (int c = 0; c < 3; ++c)
                                if (H_t(r, c) != 0.0)
                                    triplets.emplace_back(r, c, H_t(r, c));
                        }
                    }
                    if (!any_gnss_vertical) {
                        triplets.emplace_back(5, 5, 1e9);
                        b(5) += 1e9 * (p_list[0].z() - p0_anchor.z());
                    }
                    const Eigen::Vector3d er0 = engine::logSO3(R0_anchor.transpose() * R_list[0]);
                    const Eigen::Vector3d ep0 = p_list[0] - p0_anchor;
                    for (int k = 0; k < 3; ++k) {
                        triplets.emplace_back(k, k, 1e-3);
                        b(k) += 1e-3 * er0(k);
                        triplets.emplace_back(3 + k, 3 + k, 1e-3);
                        b(3 + k) += 1e-3 * ep0(k);
                    }
                }

                if (w_tilt_init > 0.0) {
                    for (size_t i = 0; i < N; ++i) {
                        const Eigen::Vector3d et = R_list[i] * init_body_up[i] - Eigen::Vector3d::UnitZ();
                        const Eigen::Matrix3d J_t = -R_list[i] * engine::skew(init_body_up[i]);
                        const Eigen::Matrix3d H_t = w_tilt_init * (J_t.transpose() * J_t);
                        const Eigen::Vector3d g_t = w_tilt_init * (J_t.transpose() * et);
                        const int bi = int(6 * i);
                        for (int r = 0; r < 3; ++r) {
                            b(bi + r) += g_t(r);
                            for (int c = 0; c < 3; ++c) {
                                if (H_t(r, c) != 0.0)
                                    triplets.emplace_back(bi + r, bi + c, H_t(r, c));
                            }
                        }
                    }
                }

                // Gravity tilt anchor preserving Z-up leveling on keyframes with genuinely calm IMU gravity.
                for (size_t i = grav_start; i < N; ++i) {
                    if (has_gravity_obs && (i >= has_gravity_obs->size() || (*has_gravity_obs)[i] == 0))
                        continue;
                    if (i >= gravity_body_down.size() || gravity_body_down[i].squaredNorm() < 0.5)
                        continue;
                    const Eigen::Vector3d z_w = R_list[i] * gravity_body_down[i];
                    const Eigen::Vector3d err = z_w - Eigen::Vector3d(0.0, 0.0, -1.0);
                    const double w_rob = kGravCauchy / (kGravCauchy + err.squaredNorm());
                    const double w_grav = kWGravBase * w_rob;
                    const Eigen::Matrix3d J_r = -R_list[i] * engine::skew(gravity_body_down[i]);
                    const Eigen::Matrix3d H_rr = w_grav * (J_r.transpose() * J_r);
                    const Eigen::Vector3d g_r = w_grav * (J_r.transpose() * err);
                    const int bi = int(6 * i);
                    for (int r = 0; r < 3; ++r) {
                        b(bi + r) += g_r(r);
                        for (int c = 0; c < 3; ++c)
                            if (H_rr(r, c) != 0.0)
                                triplets.emplace_back(bi + r, bi + c, H_rr(r, c));
                    }
                }

                // Optional RTK GNSS antenna-phase-center priors with lever arm, anisotropic ENU diagonal
                // information (we, wn, wv), and graduated Cauchy GNC reweighting.
                if (gnss_priors != nullptr && valid_gnss_count > 0) {
                    for (const auto& g : *gnss_priors) {
                        const double se_raw = g.sigma_e_m > 0.0 ? g.sigma_e_m : g.sigma_h_m;
                        const double sn_raw = g.sigma_n_m > 0.0 ? g.sigma_n_m : g.sigma_h_m;
                        if (g.kf_id >= N || !(se_raw > 0.0) || !(sn_raw > 0.0) || !g.p_world_target.allFinite() ||
                            !g.R_enu_from_world.allFinite()) {
                            continue;
                        }
                        const double se = std::hypot(se_raw, 0.020);
                        const double sn = std::hypot(sn_raw, 0.020);
                        const double sv = std::hypot(g.sigma_v_m, 0.035);
                        const double we = 1.0 / (se * se);
                        const double wn = 1.0 / (sn * sn);
                        const double wv = (g.use_vertical && g.sigma_v_m > 0.0) ? (1.0 / (sv * sv)) : 0.0;
                        const Eigen::Matrix3d& Ri = R_list[g.kf_id];
                        const bool has_lever = g.lever_arm_imu.squaredNorm() > 1e-12;
                        const Eigen::Vector3d p_ant_w = has_lever
                                                            ? Eigen::Vector3d(p_list[g.kf_id] + Ri * g.lever_arm_imu)
                                                            : p_list[g.kf_id];
                        const Eigen::Vector3d err_w = p_ant_w - g.p_world_target;
                        const Eigen::Vector3d err_enu = g.R_enu_from_world * err_w;
                        const double chi2 = we * err_enu.x() * err_enu.x() + wn * err_enu.y() * err_enu.y() +
                                            wv * err_enu.z() * err_enu.z();
                        const double w_gnc = gnss_cauchy / (gnss_cauchy + chi2);

                        Eigen::Matrix3d W_enu = Eigen::Matrix3d::Zero();
                        W_enu(0, 0) = we * w_gnc;
                        W_enu(1, 1) = wn * w_gnc;
                        W_enu(2, 2) = wv * w_gnc;
                        const Eigen::Matrix3d W_w = g.R_enu_from_world.transpose() * W_enu * g.R_enu_from_world;
                        const int bi = int(6 * g.kf_id);
                        if (!has_lever) {
                            const Eigen::Vector3d g_p = W_w * err_w;
                            for (int r = 0; r < 3; ++r) {
                                b(bi + 3 + r) += g_p(r);
                                for (int c = 0; c < 3; ++c) {
                                    if (W_w(r, c) != 0.0)
                                        triplets.emplace_back(bi + 3 + r, bi + 3 + c, W_w(r, c));
                                }
                            }
                        } else {
                            Eigen::Matrix<double, 3, 6> J_g;
                            J_g.block<3, 3>(0, 0) = -Ri * engine::skew(g.lever_arm_imu);
                            J_g.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
                            const Eigen::Matrix<double, 6, 6> H_g = J_g.transpose() * W_w * J_g;
                            const Eigen::Matrix<double, 6, 1> grad_g = J_g.transpose() * (W_w * err_w);
                            addBlock(bi, bi, H_g);
                            b.segment<6>(bi) += grad_g;
                        }
                    }
                }

                for (const auto& e : edges) {
                    const Eigen::Matrix3d& Ri = R_list[e.from];
                    const Eigen::Vector3d& pi = p_list[e.from];
                    const Eigen::Matrix3d& Rj = R_list[e.to];
                    const Eigen::Vector3d& pj = p_list[e.to];

                    const Eigen::Matrix3d RiT = Ri.transpose();
                    const Eigen::Matrix3d dR = e.R_from_to.transpose() * RiT * Rj;
                    const Eigen::Vector3d er = engine::logSO3(dR);
                    const Eigen::Vector3d dp_local = RiT * (pj - pi);
                    const Eigen::Vector3d et = dp_local - e.t_from_to;

                    Eigen::Matrix<double, 6, 1> err;
                    err.head<3>() = er;
                    err.tail<3>() = et;

                    double robust_w = 1.0;
                    if (e.is_loop) {
                        const double n2 =
                            e.use_info_6x6 ? std::max(0.0, double(err.transpose() * e.info_6x6 * err))
                                           : (e.info_r * er.squaredNorm() + e.info_t * et.squaredNorm());
                        robust_w = loop_cauchy / (loop_cauchy + n2);
                    }

                    // Exact SO(3) right-Jacobian inverse for rotational residuals.
                    const Eigen::Matrix3d Jr_inv = rightJacobianInverseSO3(er);
                    Eigen::Matrix<double, 6, 6> Ji = Eigen::Matrix<double, 6, 6>::Zero();
                    Eigen::Matrix<double, 6, 6> Jj = Eigen::Matrix<double, 6, 6>::Zero();
                    Ji.block<3, 3>(0, 0) = -Jr_inv * (Rj.transpose() * Ri);
                    Ji.block<3, 3>(3, 0) = engine::skew(dp_local);
                    Ji.block<3, 3>(3, 3) = -RiT;
                    Jj.block<3, 3>(0, 0) = Jr_inv;
                    Jj.block<3, 3>(3, 3) = RiT;

                    Eigen::Matrix<double, 6, 6> W = Eigen::Matrix<double, 6, 6>::Zero();
                    if (e.use_info_6x6) {
                        W = e.info_6x6 * robust_w;
                    } else {
                        W.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (e.info_r * robust_w);
                        W.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (e.info_t * robust_w);
                    }

                    const Eigen::Matrix<double, 6, 6> Hii = Ji.transpose() * W * Ji;
                    const Eigen::Matrix<double, 6, 6> Hij = Ji.transpose() * W * Jj;
                    const Eigen::Matrix<double, 6, 6> Hjj = Jj.transpose() * W * Jj;
                    const Eigen::Matrix<double, 6, 1> gi = Ji.transpose() * W * err;
                    const Eigen::Matrix<double, 6, 1> gj = Jj.transpose() * W * err;

                    const int bi = int(6 * e.from);
                    const int bj = int(6 * e.to);
                    addBlock(bi, bi, Hii);
                    addBlock(bi, bj, Hij);
                    addBlock(bj, bi, Hij.transpose());
                    addBlock(bj, bj, Hjj);
                    b.segment<6>(bi) += gi;
                    b.segment<6>(bj) += gj;
                }

                Eigen::SparseMatrix<double> H_base(dim, dim);
                H_base.setFromTriplets(triplets.begin(), triplets.end());
                Eigen::VectorXd diag_scale(dim);
                for (int k = 0; k < dim; ++k)
                    diag_scale(k) = std::max(1.0, H_base.coeff(k, k));

                // Levenberg-Marquardt backtracking with strict objective-descent verification.
                bool accepted = false;
                double max_step = 0.0;
                for (int lm_try = 0; lm_try < 6; ++lm_try) {
                    Eigen::SparseMatrix<double> H_lm = H_base;
                    for (int k = 0; k < dim; ++k)
                        H_lm.coeffRef(k, k) += lambda * diag_scale(k) + 1e-6;

                    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
                    solver.compute(H_lm);
                    if (solver.info() != Eigen::Success) {
                        lambda = std::min(1e7, lambda * 10.0);
                        continue;
                    }
                    const Eigen::VectorXd dx = solver.solve(-b);
                    if (solver.info() != Eigen::Success || !dx.allFinite()) {
                        lambda = std::min(1e7, lambda * 10.0);
                        continue;
                    }

                    max_step = 0.0;
                    for (size_t i = 0; i < N; ++i) {
                        const Eigen::Vector3d dth = dx.segment<3>(int(6 * i));
                        const Eigen::Vector3d dp = dx.segment<3>(int(6 * i + 3));
                        R_trial[i] = engine::orthonormalizeSO3(R_list[i] * engine::expSO3(dth));
                        p_trial[i] = p_list[i] + dp;
                        max_step = std::max(max_step, std::max(dth.norm(), dp.norm()));
                    }

                    const double trial_cost = evalObjective(R_trial, p_trial, loop_cauchy, gnss_cauchy, w_tilt_init);
                    if (std::isfinite(trial_cost) && trial_cost <= cur_cost + 1e-9) {
                        R_list.swap(R_trial);
                        p_list.swap(p_trial);
                        cur_cost = trial_cost;
                        lambda = std::max(1e-6, lambda * 0.35);
                        accepted = true;
                        break;
                    }
                    lambda = std::min(1e7, lambda * 5.0);
                }

                if (!accepted || max_step < 1e-5)
                    break;
            }
        }
    }

    void warpPoseWithKeyframeCorrections(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<Eigen::Matrix3d>& R_orig,
        const std::vector<Eigen::Vector3d>& p_orig,
        const std::vector<Eigen::Matrix3d>& R_opt,
        const std::vector<Eigen::Vector3d>& p_opt,
        const uint64_t t_ns,
        Eigen::Matrix3d& R_io,
        Eigen::Vector3d& p_io) {
        if (lidar_kfs.empty())
            return;
        const auto it = std::lower_bound(lidar_kfs.begin(), lidar_kfs.end(), t_ns,
                                         [](const LidarKeyframe& k, uint64_t t) { return k.t_ns < t; });
        size_t i0 = 0, i1 = 0;
        double alpha = 0.0;
        if (it == lidar_kfs.begin()) {
            i0 = i1 = 0;
        } else if (it == lidar_kfs.end()) {
            i0 = i1 = lidar_kfs.size() - 1;
        } else {
            i1 = size_t(it - lidar_kfs.begin());
            i0 = i1 - 1;
            const double den = double(lidar_kfs[i1].t_ns - lidar_kfs[i0].t_ns);
            alpha = den > 0.0 ? std::clamp(double(t_ns - lidar_kfs[i0].t_ns) / den, 0.0, 1.0) : 0.0;
        }
        const Eigen::Matrix3d dR0 = R_opt[i0] * R_orig[i0].transpose();
        const Eigen::Vector3d dt0 = p_opt[i0] - dR0 * p_orig[i0];
        if (i0 == i1 || alpha <= 1e-12) {
            R_io = engine::orthonormalizeSO3(dR0 * R_io);
            p_io = dR0 * p_io + dt0;
            return;
        }
        const Eigen::Matrix3d dR1 = R_opt[i1] * R_orig[i1].transpose();
        const Eigen::Vector3d dt1 = p_opt[i1] - dR1 * p_orig[i1];
        if (alpha >= 1.0 - 1e-12) {
            R_io = engine::orthonormalizeSO3(dR1 * R_io);
            p_io = dR1 * p_io + dt1;
            return;
        }

        // Exact SE(3) geodesic interpolation: C(alpha) = C_0 * Exp(alpha * Log(C_0^{-1} * C_1)).
        const Eigen::Matrix3d R_rel = dR0.transpose() * dR1;
        const Eigen::Vector3d t_rel = dR0.transpose() * (dt1 - dt0);
        const Eigen::Vector3d omega = engine::logSO3(R_rel);
        const Eigen::Vector3d v = leftJacobianInverseSO3(omega) * t_rel;

        const Eigen::Vector3d a_omega = alpha * omega;
        const Eigen::Matrix3d R_step = engine::expSO3(a_omega);
        const Eigen::Vector3d t_step = leftJacobianSO3(a_omega) * (alpha * v);

        const Eigen::Matrix3d dR = engine::orthonormalizeSO3(dR0 * R_step);
        const Eigen::Vector3d dt = dR0 * t_step + dt0;
        R_io = engine::orthonormalizeSO3(dR * R_io);
        p_io = dR * p_io + dt;
    }

    void accumulateKeyframeGravity(
        LidarKeyframe& kf,
        const Eigen::Matrix3d& scan_R_WI,
        const Eigen::Vector3d& scan_body_up) {
        const double norm = scan_body_up.norm();
        if (!(norm > 1e-3) || !scan_body_up.allFinite() || !scan_R_WI.allFinite())
            return;
        const Eigen::Vector3d g_kf_down = kf.R_WI.transpose() * (scan_R_WI * (-scan_body_up / norm));
        if (!g_kf_down.allFinite())
            return;
        kf.gravity_body_down_sum += g_kf_down;
        ++kf.gravity_obs_count;
        const double sum_norm = kf.gravity_body_down_sum.norm();
        if (sum_norm > 1e-3) {
            kf.gravity_body_down = kf.gravity_body_down_sum / sum_norm;
            kf.has_gravity_obs = true;
        }
    }

    GravityLevelingResult applyGlobalGravityLeveling(
        const std::vector<CalmImuGravitySample>& calm_samples,
        std::vector<TimedPose>& continuous_poses,
        std::vector<LidarKeyframe>& lidar_kfs,
        std::vector<CapturedRigPair>& rig_pairs,
        const uint64_t pose_interp_tolerance_ns) {
        GravityLevelingResult res;
        if (calm_samples.size() < 20 || continuous_poses.empty())
            return res;

        Eigen::Vector3d g_up_sum = Eigen::Vector3d::Zero();
        size_t g_used = 0;
        for (const auto& gs : calm_samples) {
            Eigen::Matrix3d R_w;
            Eigen::Vector3d p_w;
            if (!interpolatePose(continuous_poses, gs.t_ns, R_w, p_w, pose_interp_tolerance_ns))
                continue;
            const Eigen::Vector3d u_w = R_w * gs.body_up;
            if (u_w.allFinite()) {
                g_up_sum += u_w;
                ++g_used;
            }
        }
        res.samples_used = g_used;
        if (g_used < 20 || g_up_sum.norm() <= 1.0)
            return res;

        const Eigen::Vector3d g_up = g_up_sum.normalized();
        const double tilt_rad = std::acos(std::clamp(g_up.z(), -1.0, 1.0));
        res.tilt_deg = tilt_rad * (180.0 / std::numbers::pi);
        if (!(tilt_rad > 1e-3 && tilt_rad < 0.35))
            return res;

        const Eigen::Matrix3d R_level =
            Eigen::Quaterniond::FromTwoVectors(g_up, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        for (auto& tp : continuous_poses) {
            tp.R = engine::orthonormalizeSO3(R_level * tp.R);
            tp.p = R_level * tp.p;
        }
        for (auto& kf : lidar_kfs) {
            kf.R_WI = engine::orthonormalizeSO3(R_level * kf.R_WI);
            kf.p_WI = R_level * kf.p_WI;
        }
        for (auto& rp : rig_pairs) {
            rp.R_WI_lidar = engine::orthonormalizeSO3(R_level * rp.R_WI_lidar);
            rp.p_WI_lidar = R_level * rp.p_WI_lidar;
            rp.R_WI = rp.R_WI_lidar;
            rp.p_WI = rp.p_WI_lidar;
        }
        res.applied = true;
        return res;
    }

    KeyframeDenseAccumulator::KeyframeDenseAccumulator(
        const double near_voxel_m,
        const double far_voxel_m,
        const size_t max_active_voxels,
        const size_t max_flushed_pts,
        const double far_preserve_range_m)
        : inv_near_voxel_(near_voxel_m > 1e-4 ? (1.0 / near_voxel_m) : 25.0),
          inv_far_voxel_(far_voxel_m > 1e-4 ? (1.0 / far_voxel_m) : 12.5),
          max_near_active_(std::max<size_t>(1, (max_active_voxels * 7) / 10)),
          max_far_active_(std::max<size_t>(1, max_active_voxels - max_near_active_)),
          max_flushed_pts_(std::max<size_t>(1, max_flushed_pts)),
          far_preserve_range_m_(std::max(0.0, far_preserve_range_m)) {
        const size_t near_hint = std::min<size_t>(max_near_active_, 49152);
        const size_t far_hint = std::min<size_t>(max_far_active_, 16384);
        near_index_.reserve(near_hint);
        far_index_.reserve(far_hint);
        near_voxels_.reserve(near_hint);
        far_voxels_.reserve(far_hint);
    }

    void KeyframeDenseAccumulator::reset(const Eigen::Matrix3d& kf_R_WI, const Eigen::Vector3d& kf_p_WI) {
        near_index_.clear();
        far_index_.clear();
        near_voxels_.clear();
        far_voxels_.clear();
        kf_R_WI_ = kf_R_WI;
        kf_p_WI_ = kf_p_WI;
        last_scan_t_ns_ = 0;
        active_ = true;
    }

    void KeyframeDenseAccumulator::accumulate(
        const std::vector<Eigen::Vector3d>& scan_imu,
        const Eigen::Matrix3d& scan_R_WI,
        const Eigen::Vector3d& scan_p_WI,
        const uint64_t scan_t_ns,
        const std::vector<uint8_t>* scan_reflectivity) {
        if (!active_ || scan_imu.empty())
            return;
        if (scan_t_ns > last_scan_t_ns_)
            last_scan_t_ns_ = scan_t_ns;

        const bool has_refl = (scan_reflectivity != nullptr && scan_reflectivity->size() == scan_imu.size());
        const Eigen::Matrix3d R_kf_scan = kf_R_WI_.transpose() * scan_R_WI;
        const Eigen::Vector3d t_kf_scan = kf_R_WI_.transpose() * (scan_p_WI - kf_p_WI_);
        const double far_r2_thresh = far_preserve_range_m_ * far_preserve_range_m_;

        for (size_t i = 0; i < scan_imu.size(); ++i) {
            const auto& pb = scan_imu[i];
            if (!pb.allFinite())
                continue;
            const double r2 = pb.squaredNorm();
            if (!(r2 > 1e-8))
                continue;
            const double range = std::sqrt(r2);
            const Eigen::Vector3d p_kf = R_kf_scan * pb + t_kf_scan;
            const bool is_far = (r2 >= far_r2_thresh);
            auto& target_index = is_far ? far_index_ : near_index_;
            auto& target_voxels = is_far ? far_voxels_ : near_voxels_;
            const double inv_v = is_far ? inv_far_voxel_ : inv_near_voxel_;
            const size_t cap = is_far ? max_far_active_ : max_near_active_;

            const uint64_t key = voxelKeyFor(p_kf, inv_v);
            uint32_t idx = target_index.find(key);
            if (idx == FlatVoxelIndex::kNotFound) {
                if (target_voxels.size() >= cap)
                    continue;
                idx = static_cast<uint32_t>(target_voxels.size());
                target_index.emplace(key, idx);
                target_voxels.emplace_back();
            }
            auto& v = target_voxels[idx];
            v.pos_sum += p_kf.cast<float>();
            v.view_sum += (R_kf_scan * (-pb / range)).cast<float>();
            const float range_f = static_cast<float>(range);
            if (range_f < v.min_range)
                v.min_range = range_f;
            if (has_refl) {
                v.refl_sum += static_cast<float>((*scan_reflectivity)[i]);
                ++v.refl_count;
            }
            ++v.count;
        }
    }

    void KeyframeDenseAccumulator::flushTo(LidarKeyframe& kf, const VoxelSurfelMap* surfel_map) {
        if (!active_)
            return;
        if (last_scan_t_ns_ > kf.end_t_ns)
            kf.end_t_ns = last_scan_t_ns_;
        if (kf.end_t_ns < kf.t_ns)
            kf.end_t_ns = kf.t_ns;

        if (near_voxels_.empty() && far_voxels_.empty()) {
            active_ = false;
            return;
        }

        // Guarantee neither tier starves the other when capped: if total exceeds max_flushed_pts_,
        // far keeps up to 45% (all of far if smaller) and near gets the remaining >= 55%.
        size_t keep_far = far_voxels_.size();
        size_t keep_near = near_voxels_.size();
        if (keep_far + keep_near > max_flushed_pts_) {
            const size_t max_far = std::max<size_t>(1, (max_flushed_pts_ * 45) / 100);
            keep_far = std::min(far_voxels_.size(), max_far);
            keep_near = std::min(near_voxels_.size(), max_flushed_pts_ - keep_far);
            if (keep_far + keep_near < max_flushed_pts_) {
                keep_far = std::min(far_voxels_.size(), max_flushed_pts_ - keep_near);
            }
        }

        bool any_refl = false;
        for (const auto& v : near_voxels_) {
            if (v.refl_count > 0u) {
                any_refl = true;
                break;
            }
        }
        if (!any_refl) {
            for (const auto& v : far_voxels_) {
                if (v.refl_count > 0u) {
                    any_refl = true;
                    break;
                }
            }
        }

        const size_t total_keep = keep_far + keep_near;
        kf.scan_imu_dense.clear();
        kf.scan_imu_nrm.clear();
        kf.scan_imu_is_far.clear();
        kf.scan_imu_dense_refl.clear();
        kf.scan_imu_dense.reserve(total_keep);
        kf.scan_imu_nrm.resize(total_keep);
        kf.scan_imu_is_far.reserve(total_keep);
        if (any_refl)
            kf.scan_imu_dense_refl.reserve(total_keep);

        auto pushVoxel = [&](const LocalVoxel& v, const uint8_t is_far_flag) {
            const float inv_c = 1.0f / static_cast<float>(std::max<uint32_t>(1, v.count));
            const Eigen::Vector3f p_kf = v.pos_sum * inv_c;
            const size_t out_i = kf.scan_imu_dense.size();
            kf.scan_imu_dense.push_back(p_kf);
            kf.scan_imu_is_far.push_back(is_far_flag);
            if (any_refl) {
                const uint8_t r_u8 =
                    v.refl_count > 0u
                        ? static_cast<uint8_t>(std::clamp<long>(
                              std::lround(double(v.refl_sum) / double(v.refl_count)), 0L, 255L))
                        : 0u;
                kf.scan_imu_dense_refl.push_back(r_u8);
            }
            kf.scan_imu_nrm[out_i] =
                v.view_sum.squaredNorm() > 1e-8f
                    ? Eigen::Vector3f(v.view_sum.normalized())
                    : (p_kf.squaredNorm() > 1e-8f ? Eigen::Vector3f(-p_kf.normalized())
                                                  : Eigen::Vector3f::UnitZ());
        };

        auto emitList = [&](const std::vector<LocalVoxel>& list, const size_t keep, const uint8_t is_far_flag) {
            if (keep == 0 || list.empty())
                return;
            if (list.size() <= keep) {
                for (const auto& v : list) {
                    if (v.count > 0)
                        pushVoxel(v, is_far_flag);
                }
            } else {
                for (size_t k = 0; k < keep; ++k) {
                    const size_t idx = std::min(
                        list.size() - 1,
                        static_cast<size_t>((static_cast<double>(k) * static_cast<double>(list.size())) /
                                            static_cast<double>(keep)));
                    if (list[idx].count > 0)
                        pushVoxel(list[idx], is_far_flag);
                }
            }
        };

        emitList(near_voxels_, keep_near, 0);
        emitList(far_voxels_, keep_far, 1);
        const size_t emitted = kf.scan_imu_dense.size();
        kf.scan_imu_nrm.resize(emitted);

        if (surfel_map != nullptr && emitted > 0) {
            const Eigen::Matrix3d R_WI = kf.R_WI;
            const Eigen::Vector3d p_WI = kf.p_WI;
            const Eigen::Matrix3d R_IW = R_WI.transpose();
            tbb::parallel_for(tbb::blocked_range<size_t>(0, emitted, 512), [&](const tbb::blocked_range<size_t>& r) {
                for (size_t i = r.begin(); i < r.end(); ++i) {
                    const Eigen::Vector3d pw = R_WI * kf.scan_imu_dense[i].cast<double>() + p_WI;
                    Eigen::Vector3d c_pln, n_pln;
                    if (surfel_map->findNearestPlane(pw, 0.45 * 0.45, c_pln, n_pln)) {
                        Eigen::Vector3f n_kf = (R_IW * n_pln).cast<float>();
                        if (n_kf.dot(kf.scan_imu_nrm[i]) < 0.0f)
                            n_kf = -n_kf;
                        const float nn = n_kf.norm();
                        if (nn > 1e-6f)
                            kf.scan_imu_nrm[i] = n_kf / nn;
                    }
                }
            });
        }

        near_index_.clear();
        far_index_.clear();
        near_voxels_.clear();
        far_voxels_.clear();
        active_ = false;
    }

    void KeyframeDenseAccumulator::release() {
        near_index_.release();
        far_index_.release();
        std::vector<LocalVoxel>().swap(near_voxels_);
        std::vector<LocalVoxel>().swap(far_voxels_);
        active_ = false;
        last_scan_t_ns_ = 0;
    }

    void StationarySubmapBuilder::feedScan(
        const uint64_t scan_t_ns,
        const std::vector<Eigen::Vector3d>& deskewed_imu,
        const Eigen::Matrix3d& scan_R_WI,
        const Eigen::Vector3d& scan_p_WI,
        const uint32_t static_imu_streak,
        const size_t calm_accel_count,
        const Eigen::Vector3d& calm_accel_body_sum,
        const LidarKeyframe& anchor_kf) {
        constexpr uint32_t kMinStreakToAccum = 6u;
        constexpr size_t kMaxScansPerSubmap = 48u;
        constexpr double kMaxRangeSq = 45.0 * 45.0;
        constexpr double kMinRangeSq = 0.5 * 0.5;

        if (static_imu_streak < kMinStreakToAccum) {
            if (active_)
                flush();
            return;
        }

        if (!active_) {
            active_ = true;
            anchor_kf_id_ = anchor_kf.id;
            anchor_R_WI_ = anchor_kf.R_WI;
            anchor_p_WI_ = anchor_kf.p_WI;
            start_t_ns_ = scan_t_ns;
            end_t_ns_ = scan_t_ns;
            scan_count_ = 0;
            grav_sum_.setZero();
            grav_cnt_ = 0;
            even_pts_.clear();
            odd_pts_.clear();
        }

        end_t_ns_ = scan_t_ns;

        if (calm_accel_count >= 5 && calm_accel_body_sum.norm() > 1e-3) {
            const Eigen::Vector3d g_world_down = -(scan_R_WI * calm_accel_body_sum.normalized());
            const Eigen::Vector3d g_anchor_down = anchor_R_WI_.transpose() * g_world_down;
            if (g_anchor_down.allFinite()) {
                grav_sum_ += g_anchor_down;
                ++grav_cnt_;
            }
        }

        if (scan_count_ >= kMaxScansPerSubmap || deskewed_imu.empty())
            return;

        const Eigen::Matrix3d R_anchor_from_scan = anchor_R_WI_.transpose() * scan_R_WI;
        const Eigen::Vector3d t_anchor_from_scan = anchor_R_WI_.transpose() * (scan_p_WI - anchor_p_WI_);
        const auto ds = voxelDownsample(deskewed_imu, 0.10);
        auto& dst = (scan_count_ % 2u == 0u) ? even_pts_ : odd_pts_;
        dst.reserve(dst.size() + ds.size());
        for (const auto& p : ds) {
            const double r2 = p.squaredNorm();
            if (r2 < kMinRangeSq || r2 > kMaxRangeSq || !p.allFinite())
                continue;
            dst.push_back(R_anchor_from_scan * p + t_anchor_from_scan);
        }
        ++scan_count_;
    }

    void StationarySubmapBuilder::flush() {
        if (!active_)
            return;
        active_ = false;

        constexpr size_t kMinScansForSubmap = 12u;
        constexpr size_t kMinPointsForSubmap = 500u;
        if (scan_count_ >= kMinScansForSubmap && !even_pts_.empty() && !odd_pts_.empty()) {
            std::vector<Eigen::Vector3d> all_pts;
            all_pts.reserve(even_pts_.size() + odd_pts_.size());
            all_pts.insert(all_pts.end(), even_pts_.begin(), even_pts_.end());
            all_pts.insert(all_pts.end(), odd_pts_.begin(), odd_pts_.end());

            StationarySubmap sm;
            sm.kf_id = anchor_kf_id_;
            sm.start_t_ns = start_t_ns_;
            sm.end_t_ns = end_t_ns_;
            sm.scan_count = scan_count_;
            if (grav_cnt_ > 0 && grav_sum_.norm() > 1e-3) {
                sm.gravity_body_down = grav_sum_.normalized();
                sm.has_gravity = true;
            }
            sm.points_kf = voxelDownsample(all_pts, 0.09);
            sm.points_even_kf = voxelDownsample(even_pts_, 0.20);
            sm.points_odd_kf = voxelDownsample(odd_pts_, 0.20);

            if (sm.points_kf.size() >= kMinPointsForSubmap &&
                sm.points_even_kf.size() >= 200u && sm.points_odd_kf.size() >= 200u) {
                // Deduplicate micro-splits of the same physical stationary pause (< 0.5 m and <= 10 s apart),
                // never collapsing a grand loop revisit that returns to the starting spot minutes later.
                const bool is_micro_split =
                    has_emitted_ && !submaps_.empty() &&
                    (anchor_p_WI_ - last_emitted_p_WI_).norm() < 0.50 &&
                    sm.start_t_ns <= submaps_.back().end_t_ns + 10'000'000'000ULL;
                if (is_micro_split) {
                    const uint64_t merged_end_t = std::max(submaps_.back().end_t_ns, sm.end_t_ns);
                    if (sm.points_kf.size() > submaps_.back().points_kf.size()) {
                        submaps_.back() = std::move(sm);
                        last_emitted_p_WI_ = anchor_p_WI_;
                    }
                    submaps_.back().end_t_ns = merged_end_t;
                } else {
                    submaps_.push_back(std::move(sm));
                    last_emitted_p_WI_ = anchor_p_WI_;
                    has_emitted_ = true;
                }
            }
        }

        even_pts_.clear();
        odd_pts_.clear();
        scan_count_ = 0;
        grav_sum_.setZero();
        grav_cnt_ = 0;
    }

    std::vector<PoseGraphEdge> registerStationarySubmaps(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<StationarySubmap>& submaps,
        const std::vector<std::pair<size_t, size_t>>* existing_loops) {
        if (submaps.size() < 2 || lidar_kfs.empty())
            return {};

        const size_t S = submaps.size();
        std::vector<std::unique_ptr<VoxelSurfelMap>> maps(S);
        std::vector<std::vector<Eigen::Vector3d>> queries(S);
        tbb::parallel_for(tbb::blocked_range<size_t>(0, S), [&](const tbb::blocked_range<size_t>& r) {
            for (size_t i = r.begin(); i < r.end(); ++i) {
                if (submaps[i].kf_id >= lidar_kfs.size() || submaps[i].points_kf.size() < 500)
                    continue;
                auto m = std::make_unique<VoxelSurfelMap>(0.40, 20, 0.06, 120'000);
                m->insert(submaps[i].points_kf);
                m->finalizePlanes();
                maps[i] = std::move(m);
                queries[i] = voxelDownsample(submaps[i].points_kf, 0.20);
            }
        });

        const auto cum_path = computeCumulativePathLengths(lidar_kfs);
        struct CandPair {
            size_t a = 0;
            size_t b = 0;
            double d_odom = 0.0;
            double path_len_m = 0.0;
            double horiz_len_m = 0.0;
            bool near_seq = false;
        };
        std::vector<CandPair> cands;
        for (size_t a = 0; a < S; ++a) {
            if (!maps[a] || queries[a].size() < 200)
                continue;
            const size_t kf_a = submaps[a].kf_id;
            for (size_t b = a + 1; b < S; ++b) {
                if (!maps[b] || queries[b].size() < 200)
                    continue;
                const size_t kf_b = submaps[b].kf_id;
                if (kf_a == kf_b)
                    continue;
                const double d_odom = (lidar_kfs[kf_b].p_WI - lidar_kfs[kf_a].p_WI).norm();
                const size_t kf_hi = std::max(kf_a, kf_b);
                const size_t kf_lo = std::min(kf_a, kf_b);
                const double path_len_m = cum_path.total[kf_hi] - cum_path.total[kf_lo];
                const double horiz_len_m = cum_path.horiz[kf_hi] - cum_path.horiz[kf_lo];
                const bool near_seq = (b <= a + 2);
                const bool is_long_revisit = (path_len_m >= 25.0);
                // Never skip a grand loop revisit whose drifted pose happens to land within 2 m!
                if (!is_long_revisit && d_odom < 2.0)
                    continue;
                const double max_cand_dist = near_seq ? 28.0 : 20.0;
                if (d_odom > max_cand_dist)
                    continue;
                if (existing_loops != nullptr) {
                    bool dup = false;
                    for (const auto& [ef, et] : *existing_loops) {
                        if (std::abs(int64_t(ef) - int64_t(kf_lo)) <= 2 &&
                            std::abs(int64_t(et) - int64_t(kf_hi)) <= 2) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup)
                        continue;
                }
                cands.push_back({a, b, d_odom, path_len_m, horiz_len_m, near_seq});
            }
        }
        if (cands.empty())
            return {};

        struct RegMode {
            bool use_fwd = true;
            bool use_rev = true;
            bool use_grav = true;
            int iters = 16;
            bool fine_only = false;
        };

        auto runSymReg = [](const VoxelSurfelMap& map_a,
                            const VoxelSurfelMap& map_b,
                            const std::vector<Eigen::Vector3d>& q_a,
                            const std::vector<Eigen::Vector3d>& q_b,
                            const Eigen::Vector3d& g_a,
                            const Eigen::Vector3d& g_b,
                            const bool has_grav,
                            const Eigen::Matrix3d& R_seed,
                            const Eigen::Vector3d& t_seed,
                            const RegMode& mode,
                            Eigen::Matrix3d& R_out,
                            Eigen::Vector3d& t_out) -> bool {
            Eigen::Matrix3d R = R_seed;
            Eigen::Vector3d t = t_seed;
            bool ok_any = false;
            for (int iter = 0; iter < mode.iters; ++iter) {
                const bool coarse = !mode.fine_only && (iter < 5);
                const double search_r = coarse ? 0.90 : 0.50;
                const double search_r2 = search_r * search_r;
                const double max_ar = coarse ? 0.45 : 0.22;
                const double delta = coarse ? 0.12 : 0.06;
                const int vox_rad = coarse ? 2 : 1;

                const Eigen::Matrix3d RT = R.transpose();
                Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
                size_t obs = 0;

                if (mode.use_fwd) {
                    for (const auto& p : q_b) {
                        const Eigen::Vector3d pw = R * p + t;
                        Eigen::Vector3d c_pln, n_pln;
                        float ws = 1.0f;
                        if (!map_a.findNearestPlane(pw, search_r2, c_pln, n_pln, vox_rad, &ws))
                            continue;
                        const double r = n_pln.dot(pw - c_pln);
                        const double ar = std::abs(r);
                        if (ar > max_ar)
                            continue;
                        const double rob = coarse ? (ar <= delta ? 1.0 : (delta / ar))
                                                  : (1.0 / (1.0 + (ar / delta) * (ar / delta)));
                        const double sig = 0.04 + 0.001 * p.norm();
                        const double w = rob * double(ws) / (sig * sig);
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = p.cross(RT * n_pln);
                        J.tail<3>() = n_pln;
                        H.noalias() += w * (J * J.transpose());
                        g.noalias() += (w * r) * J;
                        ++obs;
                    }
                }
                if (mode.use_rev) {
                    for (const auto& q : q_a) {
                        const Eigen::Vector3d u = RT * (q - t);
                        Eigen::Vector3d c_pln, n_pln;
                        float ws = 1.0f;
                        if (!map_b.findNearestPlane(u, search_r2, c_pln, n_pln, vox_rad, &ws))
                            continue;
                        const double r = n_pln.dot(u - c_pln);
                        const double ar = std::abs(r);
                        if (ar > max_ar)
                            continue;
                        const double rob = coarse ? (ar <= delta ? 1.0 : (delta / ar))
                                                  : (1.0 / (1.0 + (ar / delta) * (ar / delta)));
                        const double sig = 0.04 + 0.001 * q.norm();
                        const double w = rob * double(ws) / (sig * sig);
                        Eigen::Matrix<double, 6, 1> J;
                        J.head<3>() = n_pln.cross(u);
                        J.tail<3>() = -(R * n_pln);
                        H.noalias() += w * (J * J.transpose());
                        g.noalias() += (w * r) * J;
                        ++obs;
                    }
                }
                if (obs < 80)
                    return false;

                if (mode.use_grav && has_grav) {
                    const Eigen::Vector3d err_g = R * g_b - g_a;
                    const Eigen::Matrix3d J_g = -R * engine::skew(g_b);
                    constexpr double kWGrav = 1.0 / (0.035 * 0.035);
                    H.block<3, 3>(0, 0).noalias() += kWGrav * (J_g.transpose() * J_g);
                    g.head<3>().noalias() += kWGrav * (J_g.transpose() * err_g);
                }

                // Mild LM damping preserving conditioning on weak corridor modes.
                H = (0.5 * (H + H.transpose())).eval();
                for (int k = 0; k < 6; ++k)
                    H(k, k) += std::max(1.0, 1e-3 * H(k, k));
                const Eigen::Matrix<double, 6, 1> dx = H.ldlt().solve(-g);
                if (!dx.allFinite())
                    return false;
                if (dx.head<3>().norm() > 0.25 || dx.tail<3>().norm() > 1.5)
                    return false;
                R = engine::orthonormalizeSO3(R * engine::expSO3(dx.head<3>()));
                t += dx.tail<3>();
                ok_any = true;
                if (!coarse && dx.norm() < 1e-4)
                    break;
            }
            if (!ok_any)
                return false;
            R_out = R;
            t_out = t;
            return true;
        };

        std::vector<std::optional<PoseGraphEdge>> out_edges(cands.size());
        tbb::parallel_for(tbb::blocked_range<size_t>(0, cands.size()), [&](const tbb::blocked_range<size_t>& r) {
            for (size_t ci = r.begin(); ci < r.end(); ++ci) {
                const auto& c = cands[ci];
                const auto& sm_a = submaps[c.a];
                const auto& sm_b = submaps[c.b];
                const auto& kf_a = lidar_kfs[sm_a.kf_id];
                const auto& kf_b = lidar_kfs[sm_b.kf_id];

                const Eigen::Matrix3d R_init = kf_a.R_WI.transpose() * kf_b.R_WI;
                const Eigen::Vector3d t_init = kf_a.R_WI.transpose() * (kf_b.p_WI - kf_a.p_WI);
                const bool both_grav = sm_a.has_gravity && sm_b.has_gravity;
                LoopPathGate gate = loopGateForPathLength(c.path_len_m, c.horiz_len_m);
                if (gate.z_m > 1.5) {
                    double hc = 0.0;
                    if (estimateOverheadSlabClearance(sm_a.points_kf, kf_a.R_WI, hc))
                        gate.z_m = std::min(gate.z_m, std::max(0.8, hc - 0.30));
                    if (estimateOverheadSlabClearance(sm_b.points_kf, kf_b.R_WI, hc))
                        gate.z_m = std::min(gate.z_m, std::max(0.8, hc - 0.30));
                }
                const double max_dt_corr = std::max(gate.trans_m, c.near_seq ? (0.15 * c.d_odom) : 0.0);
                const double max_dr_corr = std::max(0.15, gate.yaw_rad + 0.05);

                auto tryVerifyCandidate = [&](const Eigen::Matrix3d& R_seed,
                                              const Eigen::Vector3d& t_seed) -> std::optional<PoseGraphEdge> {
                    Eigen::Matrix3d R_sym = R_seed;
                    Eigen::Vector3d t_sym = t_seed;
                    if (!runSymReg(*maps[c.a], *maps[c.b], queries[c.a], queries[c.b],
                                   sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                                   R_seed, t_seed, {true, true, true, 16, false}, R_sym, t_sym)) {
                        return std::nullopt;
                    }

                    // Path-length displacement & rotation sanity relative to odometry.
                    const Eigen::Vector3d dt_j = t_sym - t_init;
                    const Eigen::Vector3d dt_w = kf_a.R_WI * dt_j;
                    const double dt_corr = dt_j.norm();
                    const double dr_corr = engine::logSO3(R_init.transpose() * R_sym).norm();
                    if (dt_corr > max_dt_corr || std::abs(dt_w.z()) > gate.z_m || dr_corr > max_dr_corr)
                        return std::nullopt;
                    if (both_grav) {
                        const double tilt_err = (R_sym * sm_b.gravity_body_down - sm_a.gravity_body_down).norm();
                        if (tilt_err > 0.06)
                            return std::nullopt;
                    }

                    // Tight bidirectional coverage, median residual check, and observable-mode 6x6 Hessian.
                    const Eigen::Matrix3d RT = R_sym.transpose();
                    std::vector<double> fwd_res, rev_res;
                    fwd_res.reserve(queries[c.b].size());
                    rev_res.reserve(queries[c.a].size());
                    size_t fwd_overlap = 0;
                    size_t rev_overlap = 0;
                    Eigen::Matrix<double, 6, 6> H_ver = Eigen::Matrix<double, 6, 6>::Zero();
                    for (const auto& p : queries[c.b]) {
                        const Eigen::Vector3d pw = R_sym * p + t_sym;
                        Eigen::Vector3d c_pln, n_pln;
                        if (!maps[c.a]->findNearestPlane(pw, 0.40 * 0.40, c_pln, n_pln, 1))
                            continue;
                        ++fwd_overlap;
                        const double ar = std::abs(n_pln.dot(pw - c_pln));
                        if (ar <= 0.15) {
                            fwd_res.push_back(ar);
                            const double sig = 0.045 + 0.001 * p.norm();
                            Eigen::Matrix<double, 6, 1> J;
                            J.head<3>() = p.cross(RT * n_pln);
                            J.tail<3>() = n_pln;
                            H_ver.noalias() += (1.0 / (sig * sig)) * (J * J.transpose());
                        }
                    }
                    for (const auto& q : queries[c.a]) {
                        const Eigen::Vector3d u = RT * (q - t_sym);
                        Eigen::Vector3d c_pln, n_pln;
                        if (!maps[c.b]->findNearestPlane(u, 0.40 * 0.40, c_pln, n_pln, 1))
                            continue;
                        ++rev_overlap;
                        const double ar = std::abs(n_pln.dot(u - c_pln));
                        if (ar <= 0.15) {
                            rev_res.push_back(ar);
                            const double sig = 0.045 + 0.001 * q.norm();
                            Eigen::Matrix<double, 6, 1> J;
                            J.head<3>() = n_pln.cross(u);
                            J.tail<3>() = -(R_sym * n_pln);
                            H_ver.noalias() += (1.0 / (sig * sig)) * (J * J.transpose());
                        }
                    }
                    const double fwd_ratio = double(fwd_res.size()) / double(queries[c.b].size());
                    const double rev_ratio = double(rev_res.size()) / double(queries[c.a].size());
                    const double fwd_ov_ratio = fwd_overlap > 0 ? (double(fwd_res.size()) / double(fwd_overlap)) : 0.0;
                    const double rev_ov_ratio = rev_overlap > 0 ? (double(rev_res.size()) / double(rev_overlap)) : 0.0;
                    if (fwd_res.size() < 350 || rev_res.size() < 350 || fwd_ratio < 0.06 || rev_ratio < 0.06 ||
                        fwd_ov_ratio < 0.70 || rev_ov_ratio < 0.70) {
                        return std::nullopt;
                    }
                    std::nth_element(fwd_res.begin(), fwd_res.begin() + fwd_res.size() / 2, fwd_res.end());
                    std::nth_element(rev_res.begin(), rev_res.begin() + rev_res.size() / 2, rev_res.end());
                    if (fwd_res[fwd_res.size() / 2] > 0.07 || rev_res[rev_res.size() / 2] > 0.07)
                        return std::nullopt;

                    // Independent even/odd split-scan consistency check.
                    Eigen::Matrix3d R_even, R_odd;
                    Eigen::Vector3d t_even, t_odd;
                    if (!runSymReg(*maps[c.a], *maps[c.b], sm_a.points_even_kf, sm_b.points_even_kf,
                                   sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                                   R_sym, t_sym, {true, true, true, 8, true}, R_even, t_even)) {
                        return std::nullopt;
                    }
                    if (!runSymReg(*maps[c.a], *maps[c.b], sm_a.points_odd_kf, sm_b.points_odd_kf,
                                   sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                                   R_sym, t_sym, {true, true, true, 8, true}, R_odd, t_odd)) {
                        return std::nullopt;
                    }
                    if ((t_even - t_odd).norm() > 0.12 ||
                        engine::logSO3(R_even.transpose() * R_odd).norm() > 0.025) {
                        return std::nullopt;
                    }

                    // Directional one-way consistency check (catches corridor/periodic ambiguities).
                    Eigen::Matrix3d R_fwd, R_rev;
                    Eigen::Vector3d t_fwd, t_rev;
                    if (!runSymReg(*maps[c.a], *maps[c.b], queries[c.a], queries[c.b],
                                   sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                                   R_sym, t_sym, {true, false, true, 6, true}, R_fwd, t_fwd)) {
                        return std::nullopt;
                    }
                    if (!runSymReg(*maps[c.a], *maps[c.b], queries[c.a], queries[c.b],
                                   sm_a.gravity_body_down, sm_b.gravity_body_down, both_grav,
                                   R_sym, t_sym, {false, true, true, 6, true}, R_rev, t_rev)) {
                        return std::nullopt;
                    }
                    if ((t_fwd - t_rev).norm() > 0.35 ||
                        engine::logSO3(R_fwd.transpose() * R_rev).norm() > 0.04) {
                        return std::nullopt;
                    }

                    // Construct PSD observable-mode directional 6x6 information matrix via exact Schur
                    // factorization: unobservable corridor translation modes are cleanly projected to 0.
                    const double total_obs = double(fwd_res.size() + rev_res.size());
                    const double eff_scale = 0.5 * std::min(1.0, 120.0 / std::max(total_obs, 1.0));
                    H_ver = (0.5 * eff_scale * (H_ver + H_ver.transpose())).eval();

                    Eigen::Matrix3d H_RR = 0.5 * (H_ver.block<3, 3>(0, 0) + H_ver.block<3, 3>(0, 0).transpose());
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_r(H_RR);
                    if (eig_r.info() != Eigen::Success || eig_r.eigenvalues()(0) < 10.0)
                        return std::nullopt;

                    const Eigen::Matrix3d H_Rt = H_ver.block<3, 3>(0, 3);
                    const Eigen::Matrix3d H_tR = H_Rt.transpose();
                    const Eigen::Matrix3d H_RR_inv_Rt = H_RR.ldlt().solve(H_Rt);
                    if (!H_RR_inv_Rt.allFinite())
                        return std::nullopt;
                    Eigen::Matrix3d Lambda_t = H_ver.block<3, 3>(3, 3) - H_tR * H_RR_inv_Rt;
                    Lambda_t = (0.5 * (Lambda_t + Lambda_t.transpose())).eval();
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_t(Lambda_t);
                    if (eig_t.info() != Eigen::Success)
                        return std::nullopt;
                    const Eigen::Vector3d ev_t = eig_t.eigenvalues().cwiseMax(0.0);
                    if (ev_t(2) < 50.0 || ev_t(1) < 20.0)
                        return std::nullopt;

                    constexpr double kMaxInfoR = 1.0 / (0.005 * 0.005);
                    constexpr double kMaxInfoT = 1.0 / (0.015 * 0.015);
                    Eigen::Vector3d ev_r_c = eig_r.eigenvalues().cwiseMax(0.0).cwiseMin(kMaxInfoR);
                    Eigen::Vector3d ev_t_c = Eigen::Vector3d::Zero();
                    const double t_obs_thresh = std::max(0.005 * ev_t(2), 15.0);
                    int obs_t_modes = 0;
                    for (int k = 0; k < 3; ++k) {
                        if (ev_t(k) >= t_obs_thresh) {
                            ev_t_c(k) = std::min(ev_t(k), kMaxInfoT);
                            ++obs_t_modes;
                        } else if (std::abs(eig_t.eigenvectors().col(k).dot(dt_j)) > 0.35) {
                            // Reject large shift along an unobservable translation mode.
                            return std::nullopt;
                        }
                    }
                    if (obs_t_modes < 2)
                        return std::nullopt;

                    const Eigen::Matrix3d H_RR_c =
                        eig_r.eigenvectors() * ev_r_c.asDiagonal() * eig_r.eigenvectors().transpose();
                    const Eigen::Matrix3d Lambda_t_c =
                        eig_t.eigenvectors() * ev_t_c.asDiagonal() * eig_t.eigenvectors().transpose();
                    const Eigen::Matrix3d L_tr = H_RR_inv_Rt.transpose();

                    Eigen::Matrix<double, 6, 6> info_clean = Eigen::Matrix<double, 6, 6>::Zero();
                    info_clean.block<3, 3>(0, 0) = H_RR_c;
                    info_clean.block<3, 3>(0, 3) = H_RR_c * L_tr.transpose();
                    info_clean.block<3, 3>(3, 0) = L_tr * H_RR_c;
                    info_clean.block<3, 3>(3, 3) = L_tr * H_RR_c * L_tr.transpose() + Lambda_t_c;
                    info_clean = (0.5 * (info_clean + info_clean.transpose())).eval();
                    if (!info_clean.allFinite())
                        return std::nullopt;

                    PoseGraphEdge edge;
                    edge.from = sm_a.kf_id;
                    edge.to = sm_b.kf_id;
                    edge.R_from_to = R_sym;
                    edge.t_from_to = t_sym;
                    edge.info_r = ev_r_c.mean();
                    edge.info_t = ev_t_c.mean();
                    edge.info_6x6 = info_clean;
                    edge.use_info_6x6 = true;
                    edge.is_loop = true;
                    return edge;
                };

                auto edge = tryVerifyCandidate(R_init, t_init);
                if (!edge && c.path_len_m >= 60.0) {
                    // Long-range stationary revisit exceeded local capture radius (~0.9 m): run
                    // 4-DOF BEV vertical-structure alignment + Z-mode to seed symmetric fine ICP.
                    bool bev_ambiguous = false;
                    const auto bev_seeds = coarseAlignBev4Dof(
                        sm_a.points_kf, sm_b.points_kf, kf_a.R_WI, kf_a.p_WI, kf_b.R_WI, kf_b.p_WI,
                        gate, &bev_ambiguous);
                    if (bev_ambiguous)
                        continue;
                    std::vector<PoseGraphEdge> bev_edges;
                    bev_edges.reserve(bev_seeds.size());
                    for (const auto& seed : bev_seeds) {
                        if (auto cand = tryVerifyCandidate(seed.R_target_from_src, seed.t_target_from_src))
                            bev_edges.push_back(std::move(*cand));
                    }
                    bool aliased = false;
                    for (size_t i = 0; i < bev_edges.size() && !aliased; ++i) {
                        for (size_t j = i + 1; j < bev_edges.size(); ++j) {
                            const double dp = (bev_edges[i].t_from_to - bev_edges[j].t_from_to).norm();
                            const double dr =
                                engine::logSO3(bev_edges[i].R_from_to.transpose() * bev_edges[j].R_from_to).norm();
                            if (dp > 0.50 || dr > 0.05) {
                                aliased = true;
                                break;
                            }
                        }
                    }
                    if (!aliased && !bev_edges.empty())
                        edge = std::move(bev_edges.front());
                }
                if (edge)
                    out_edges[ci] = std::move(edge);
            }
        });

        std::vector<PoseGraphEdge> edges;
        for (auto& e : out_edges) {
            if (e)
                edges.push_back(*e);
        }
        return edges;
    }

} // namespace lfs::slam::lidar
