/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "support_envelope.hpp"
#include "core/lod_merge_math.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace lfs::training {

    namespace {

        constexpr size_t kMinLandmarks = 500;
        constexpr size_t kMinCameras = 4;
        constexpr uint32_t kMinCellPoints = 4u;
        constexpr int kMinNeighborCells = 3;
        constexpr size_t kMinSupportedCells = 16;
        constexpr double kMinUpCoherence = 0.65;
        constexpr double kLevelUpCoherence = 0.90;
        constexpr double kMinCamAboveFrac = 0.95;
        constexpr float kSuppressedSeedLogitThreshold = -5.0f;

        bool try_grid_index(const double coord, const double origin, const double inv_cell,
                            const int limit, int& out) noexcept {
            if (!std::isfinite(coord) || !std::isfinite(origin) || !(inv_cell > 0.0) || limit <= 0)
                return false;
            const double f = std::floor((coord - origin) * inv_cell);
            if (!std::isfinite(f) || f < 0.0 || f >= static_cast<double>(limit))
                return false;
            out = static_cast<int>(f);
            return true;
        }

        double sorted_percentile(std::vector<double>& v, const double q) {
            if (v.empty())
                return 0.0;
            const size_t idx = std::min<size_t>(
                v.size() - 1,
                static_cast<size_t>(std::floor(std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1))));
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(idx), v.end());
            return v[idx];
        }

        struct WireHeader {
            uint32_t fmt = 0u;
            int32_t nx = 0;
            int32_t ny = 0;
            float n[3] = {};
            float e1[3] = {};
            float e2[3] = {};
            float u0 = 0.0f;
            float v0 = 0.0f;
            float inv_cell = 0.0f;
            float floor_h = 0.0f;
            float floor_margin = 0.0f;
        };
        static_assert(sizeof(WireHeader) == 68, "WireHeader must remain tightly packed");

        bool is_finite_vec3(const std::array<float, 3>& v) noexcept {
            return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
        }

    } // namespace

    mrnf_strategy::SupportEnvelopeParams SupportEnvelope::kernel_params() const noexcept {
        mrnf_strategy::SupportEnvelopeParams p{};
        if (!valid())
            return p;
        p.grid = _grid.ptr<float>();
        p.nx = _nx;
        p.ny = _ny;
        p.n_x = _n[0];
        p.n_y = _n[1];
        p.n_z = _n[2];
        p.e1_x = _e1[0];
        p.e1_y = _e1[1];
        p.e1_z = _e1[2];
        p.e2_x = _e2[0];
        p.e2_y = _e2[1];
        p.e2_z = _e2[2];
        p.u0 = _u0;
        p.v0 = _v0;
        p.inv_cell = _inv_cell;
        p.floor_h = _floor_h;
        p.floor_margin = _floor_margin;
        const int n_obs = std::min<int>(
            static_cast<int>(_observer_uvh.size()),
            mrnf_strategy::SupportEnvelopeParams::kMaxObserverAnchors);
        if (n_obs > 0 && _observer_uvh_dev.is_valid() &&
            _observer_uvh_dev.numel() == static_cast<size_t>(n_obs) * 3u) {
            p.observer_uvh = _observer_uvh_dev.ptr<float>();
            p.num_observers = n_obs;
        }
        return p;
    }

    mrnf_strategy::SupportEnvelopeParams SupportEnvelope::host_params() const noexcept {
        auto p = kernel_params();
        p.grid = (!_host_grid.empty() && static_cast<int>(_host_grid.size()) == _nx * _ny)
                     ? _host_grid.data()
                     : nullptr;
        const int n_obs = std::min<int>(
            static_cast<int>(_observer_uvh.size()),
            mrnf_strategy::SupportEnvelopeParams::kMaxObserverAnchors);
        p.observer_uvh = n_obs > 0 ? &_observer_uvh[0][0] : nullptr;
        p.num_observers = n_obs;
        return p;
    }

    bool SupportEnvelope::build(const std::vector<SupportEnvelopeCameraSample>& cameras,
                                const lfs::core::Tensor& initial_means,
                                const lfs::core::Tensor& initial_opacity_raw,
                                const double max_spread_mult,
                                std::string* const last_logged_summary) {
        using namespace lfs::core;
        clear();
        if (cameras.size() < kMinCameras || !initial_means.is_valid() || initial_means.ndim() != 2 ||
            initial_means.shape()[1] != 3 || initial_means.shape()[0] < kMinLandmarks) {
            return false;
        }

        // Estimate camera-derived gravity axis from camera-up coherence and horizontal-axis scatter.
        double sum_up[3] = {0.0, 0.0, 0.0};
        double horiz_scatter[9] = {};
        size_t valid_up = 0;
        std::vector<std::array<double, 3>> cam_pos;
        cam_pos.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (!is_finite_vec3(cam.position))
                continue;
            cam_pos.push_back({static_cast<double>(cam.position[0]),
                               static_cast<double>(cam.position[1]),
                               static_cast<double>(cam.position[2])});
            if (!cam.has_orientation || !is_finite_vec3(cam.up) || !is_finite_vec3(cam.right))
                continue;
            const double ux = static_cast<double>(cam.up[0]);
            const double uy = static_cast<double>(cam.up[1]);
            const double uz = static_cast<double>(cam.up[2]);
            const double un = std::sqrt(ux * ux + uy * uy + uz * uz);
            if (!std::isfinite(un) || !(un > 1e-6))
                continue;
            sum_up[0] += ux / un;
            sum_up[1] += uy / un;
            sum_up[2] += uz / un;
            const double rx[3] = {static_cast<double>(cam.right[0]),
                                  static_cast<double>(cam.right[1]),
                                  static_cast<double>(cam.right[2])};
            const double rn = std::sqrt(rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]);
            if (std::isfinite(rn) && rn > 1e-6) {
                const double inv_rn = 1.0 / rn;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        horiz_scatter[a * 3 + b] += (rx[a] * inv_rn) * (rx[b] * inv_rn);
            }
            ++valid_up;
        }
        if (cam_pos.size() < kMinCameras || valid_up < kMinCameras)
            return false;

        const double up_norm = std::sqrt(sum_up[0] * sum_up[0] + sum_up[1] * sum_up[1] + sum_up[2] * sum_up[2]);
        const double up_coherence = up_norm / static_cast<double>(valid_up);
        if (!std::isfinite(up_coherence) || up_coherence < kMinUpCoherence)
            return false;

        double n_hat[3] = {sum_up[0] / up_norm, sum_up[1] / up_norm, sum_up[2] / up_norm};
        {
            const double inv_n = 1.0 / static_cast<double>(valid_up);
            std::array<float, 9> scatter_f{};
            for (size_t k = 0; k < 9; ++k)
                scatter_f[k] = static_cast<float>(horiz_scatter[k] * inv_n);
            const auto eig = lodmath::eigen_symmetric_3x3(scatter_f);
            // eigen_symmetric_3x3 returns eigenvalues in descending order: values[0] >= values[1] >= values[2].
            const double eval_max = static_cast<double>(eig.values[0]);
            const double eval_min = static_cast<double>(eig.values[2]);
            double gx = static_cast<double>(eig.vectors[2]);
            double gy = static_cast<double>(eig.vectors[5]);
            double gz = static_cast<double>(eig.vectors[8]);
            const double gn = std::sqrt(gx * gx + gy * gy + gz * gz);
            if (std::isfinite(gn) && gn > 1e-6) {
                gx /= gn;
                gy /= gn;
                gz /= gn;
            }
            const double dot_up = gx * n_hat[0] + gy * n_hat[1] + gz * n_hat[2];
            if (std::isfinite(eval_max) && std::isfinite(eval_min) && eval_max < 0.95 && eval_min < 0.02 &&
                std::abs(dot_up) > 0.85) {
                const double sgn = (dot_up >= 0.0) ? 1.0 : -1.0;
                n_hat[0] = sgn * gx;
                n_hat[1] = sgn * gy;
                n_hat[2] = sgn * gz;
            } else if (up_coherence < kLevelUpCoherence) {
                return false;
            }
        }

        const double ref[3] = {std::abs(n_hat[0]) < 0.9 ? 1.0 : 0.0,
                               std::abs(n_hat[0]) < 0.9 ? 0.0 : 1.0, 0.0};
        double e1[3] = {
            n_hat[1] * ref[2] - n_hat[2] * ref[1],
            n_hat[2] * ref[0] - n_hat[0] * ref[2],
            n_hat[0] * ref[1] - n_hat[1] * ref[0],
        };
        const double e1_len = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
        if (!(e1_len > 1e-8))
            return false;
        e1[0] /= e1_len;
        e1[1] /= e1_len;
        e1[2] /= e1_len;
        const double e2[3] = {
            n_hat[1] * e1[2] - n_hat[2] * e1[1],
            n_hat[2] * e1[0] - n_hat[0] * e1[2],
            n_hat[0] * e1[1] - n_hat[1] * e1[0],
        };

        // Camera hull geometry in tangent coordinates.
        double u_c = 0.0;
        double v_c = 0.0;
        double max_r = 0.0;
        std::vector<double> cam_u(cam_pos.size());
        std::vector<double> cam_v(cam_pos.size());
        std::vector<double> cam_h(cam_pos.size());
        {
            std::vector<double> cx(cam_pos.size()), cy(cam_pos.size()), cz(cam_pos.size());
            for (size_t i = 0; i < cam_pos.size(); ++i) {
                cx[i] = cam_pos[i][0];
                cy[i] = cam_pos[i][1];
                cz[i] = cam_pos[i][2];
                cam_u[i] = cx[i] * e1[0] + cy[i] * e1[1] + cz[i] * e1[2];
                cam_v[i] = cx[i] * e2[0] + cy[i] * e2[1] + cz[i] * e2[2];
                cam_h[i] = cx[i] * n_hat[0] + cy[i] * n_hat[1] + cz[i] * n_hat[2];
            }
            const double c_med[3] = {sorted_percentile(cx, 0.5),
                                     sorted_percentile(cy, 0.5),
                                     sorted_percentile(cz, 0.5)};
            std::vector<double> cam_dists(cam_pos.size());
            for (size_t i = 0; i < cam_pos.size(); ++i) {
                const double dx = cam_pos[i][0] - c_med[0];
                const double dy = cam_pos[i][1] - c_med[1];
                const double dz = cam_pos[i][2] - c_med[2];
                cam_dists[i] = std::sqrt(dx * dx + dy * dy + dz * dz);
            }
            const double cam_r = sorted_percentile(cam_dists, 0.90);
            auto cam_u_tmp = cam_u;
            auto cam_v_tmp = cam_v;
            const double cam_span = std::max({sorted_percentile(cam_u_tmp, 0.95) - sorted_percentile(cam_u_tmp, 0.05),
                                              sorted_percentile(cam_v_tmp, 0.95) - sorted_percentile(cam_v_tmp, 0.05),
                                              1e-3});
            u_c = c_med[0] * e1[0] + c_med[1] * e1[1] + c_med[2] * e1[2];
            v_c = c_med[0] * e2[0] + c_med[1] * e2[1] + c_med[2] * e2[2];
            max_r = std::max(3.5 * cam_r, 2.5 * cam_span);
        }

        // Project initial immutable landmarks into (u, v, h) within camera-relative domain,
        // skipping seeds already suppressed by upstream sky/parallax seed filtering.
        const size_t n_pts = static_cast<size_t>(initial_means.shape()[0]);
        std::vector<double> pu, pv, ph;
        {
            const auto means_cpu = initial_means.cpu().contiguous();
            const float* mp = means_cpu.ptr<float>();
            Tensor op_cpu;
            const float* op_ptr = nullptr;
            if (initial_opacity_raw.is_valid() && initial_opacity_raw.numel() == n_pts &&
                initial_opacity_raw.dtype() == DataType::Float32) {
                op_cpu = initial_opacity_raw.cpu().contiguous();
                op_ptr = op_cpu.ptr<float>();
            }
            pu.reserve(n_pts);
            pv.reserve(n_pts);
            ph.reserve(n_pts);
            for (size_t i = 0; i < n_pts; ++i) {
                if (op_ptr != nullptr && (!std::isfinite(op_ptr[i]) || op_ptr[i] <= kSuppressedSeedLogitThreshold))
                    continue;
                const double x = static_cast<double>(mp[i * 3 + 0]);
                const double y = static_cast<double>(mp[i * 3 + 1]);
                const double z = static_cast<double>(mp[i * 3 + 2]);
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    continue;
                const double u = x * e1[0] + y * e1[1] + z * e1[2];
                const double v = x * e2[0] + y * e2[1] + z * e2[2];
                if (std::abs(u - u_c) <= max_r && std::abs(v - v_c) <= max_r) {
                    pu.push_back(u);
                    pv.push_back(v);
                    ph.push_back(x * n_hat[0] + y * n_hat[1] + z * n_hat[2]);
                }
            }
        }
        if (pu.size() < kMinLandmarks)
            return false;

        double u0 = 0.0, u1 = 0.0, v0 = 0.0, v1 = 0.0;
        double h_p01 = 0.0, h_p99 = 0.0;
        {
            auto tmp = pu;
            u0 = sorted_percentile(tmp, 0.005);
            u1 = sorted_percentile(tmp, 0.995);
            tmp = pv;
            v0 = sorted_percentile(tmp, 0.005);
            v1 = sorted_percentile(tmp, 0.995);
            tmp = ph;
            h_p01 = sorted_percentile(tmp, 0.01);
            h_p99 = sorted_percentile(tmp, 0.99);
        }

        // Single density-adaptive ground grid (one CSR binning pass).
        const double span = std::max({u1 - u0, v1 - v0, 1e-3});
        const int bins = std::clamp(
            static_cast<int>(std::lround(std::sqrt(static_cast<double>(pu.size()) / 16.0))),
            kMinBins, kMaxBins);
        const double cell = span / static_cast<double>(bins);
        const int nx = std::clamp(static_cast<int>(std::ceil((u1 - u0) / cell)) + 1, 1, kGridCap);
        const int ny = std::clamp(static_cast<int>(std::ceil((v1 - v0) / cell)) + 1, 1, kGridCap);
        const size_t n_cells = static_cast<size_t>(nx) * static_cast<size_t>(ny);
        const double inv_cell = 1.0 / cell;

        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_low_raw(n_cells, kNaN);
        std::vector<uint8_t> rejected_ambiguous(n_cells, 0u);
        size_t pop_cells = 0;
        {
            std::vector<uint32_t> counts(n_cells, 0u);
            std::vector<int32_t> pt_cell(pu.size(), -1);
            for (size_t i = 0; i < pu.size(); ++i) {
                int iu = 0, iv = 0;
                if (try_grid_index(pu[i], u0, inv_cell, nx, iu) && try_grid_index(pv[i], v0, inv_cell, ny, iv)) {
                    const int32_t c = iu * ny + iv;
                    pt_cell[i] = c;
                    ++counts[static_cast<size_t>(c)];
                }
            }
            std::vector<uint32_t> offsets(n_cells + 1, 0u);
            for (size_t c = 0; c < n_cells; ++c)
                offsets[c + 1] = offsets[c] + counts[c];
            std::vector<double> bucket_h(offsets[n_cells], 0.0);
            std::vector<uint32_t> write_pos = offsets;
            for (size_t i = 0; i < pu.size(); ++i) {
                const int32_t c = pt_cell[i];
                if (c >= 0)
                    bucket_h[write_pos[static_cast<size_t>(c)]++] = ph[i];
            }
            std::vector<double> scratch;
            rejected_ambiguous.assign(n_cells, 0u);
            for (size_t c = 0; c < n_cells; ++c) {
                const uint32_t cnt = counts[c];
                if (cnt < kMinCellPoints)
                    continue;
                const uint32_t st = offsets[c];
                scratch.assign(bucket_h.begin() + st, bucket_h.begin() + st + cnt);
                const size_t idx_lo = std::max<size_t>(
                    1u, static_cast<size_t>(std::floor(0.05 * static_cast<double>(cnt - 1))));
                std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(idx_lo), scratch.end());
                const double h_lo = scratch[idx_lo];
                if (max_spread_mult > 0.0) {
                    const size_t idx_hi = std::min<size_t>(
                        cnt - 1u, static_cast<size_t>(std::floor(0.95 * static_cast<double>(cnt - 1))));
                    if (idx_hi > idx_lo) {
                        std::nth_element(
                            scratch.begin() + static_cast<std::ptrdiff_t>(idx_lo + 1u),
                            scratch.begin() + static_cast<std::ptrdiff_t>(idx_hi),
                            scratch.end());
                        if (scratch[idx_hi] - h_lo > max_spread_mult * cell) {
                            rejected_ambiguous[c] = 1u;
                            continue;
                        }
                    }
                }
                h_low_raw[c] = static_cast<float>(h_lo);
                ++pop_cells;
            }
        }
        if (pop_cells == 0)
            return false;

        // Conservative 3x3 reduction: preserve rejected and unpopulated cells strictly as NaN
        // (never re-impute unsupported or high-spread cells from neighbors), and retain observed
        // lower values directly without despike lifting.
        std::vector<float> h_min1(n_cells, kNaN);
        std::vector<float> relief1(n_cells, 0.0f);
        size_t sup_cells = 0;
        for (int ix = 0; ix < nx; ++ix) {
            const int i0 = std::max(0, ix - 1);
            const int i1 = std::min(nx - 1, ix + 1);
            for (int iy = 0; iy < ny; ++iy) {
                const size_t c = static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy);
                if (!std::isfinite(h_low_raw[c]))
                    continue;
                float lo = std::numeric_limits<float>::infinity();
                float hi = -std::numeric_limits<float>::infinity();
                int pop_n = 0;
                const int j0 = std::max(0, iy - 1);
                const int j1 = std::min(ny - 1, iy + 1);
                for (int jx = i0; jx <= i1; ++jx) {
                    const size_t row = static_cast<size_t>(jx) * static_cast<size_t>(ny);
                    for (int jy = j0; jy <= j1; ++jy) {
                        const float v = h_low_raw[row + static_cast<size_t>(jy)];
                        if (std::isfinite(v)) {
                            lo = std::min(lo, v);
                            hi = std::max(hi, v);
                            ++pop_n;
                        }
                    }
                }
                if (pop_n < kMinNeighborCells)
                    continue;
                h_min1[c] = lo;
                relief1[c] = std::max(0.0f, hi - lo);
                ++sup_cells;
            }
        }
        if (sup_cells < kMinSupportedCells)
            return false;

        // Unilateral camera verification against supported cells only.
        size_t cam_checked = 0;
        size_t cam_above = 0;
        std::vector<double> clearances;
        clearances.reserve(cam_pos.size());
        for (size_t i = 0; i < cam_pos.size(); ++i) {
            int iu = 0, iv = 0;
            if (!try_grid_index(cam_u[i], u0, inv_cell, nx, iu) || !try_grid_index(cam_v[i], v0, inv_cell, ny, iv))
                continue;
            const float lo = h_min1[static_cast<size_t>(iu) * static_cast<size_t>(ny) + static_cast<size_t>(iv)];
            if (!std::isfinite(lo))
                continue;
            ++cam_checked;
            const double clr = cam_h[i] - static_cast<double>(lo);
            if (clr > 0.0)
                ++cam_above;
            clearances.push_back(clr);
        }
        const size_t min_checked = std::max<size_t>(kMinCameras, (cam_pos.size() + 1u) / 2u);
        if (cam_checked < min_checked)
            return false;
        const double cam_above_frac = static_cast<double>(cam_above) / static_cast<double>(cam_checked);
        const double cam_clr = sorted_percentile(clearances, 0.50);
        if (cam_above_frac < kMinCamAboveFrac || !(cam_clr > 0.0))
            return false;

        // Build final single-float local ground cutoff grid (NaN where unsupported/ambiguous).
        std::vector<float> h_cut(n_cells, kNaN);
        std::vector<double> sup_ground_h;
        sup_ground_h.reserve(sup_cells);
        for (size_t c = 0; c < n_cells; ++c) {
            if (!std::isfinite(h_min1[c]))
                continue;
            sup_ground_h.push_back(static_cast<double>(h_min1[c]));
            const double margin = std::max({0.5 * cell, 0.35 * static_cast<double>(relief1[c]), 0.015 * cam_clr});
            h_cut[c] = static_cast<float>(static_cast<double>(h_min1[c]) - margin);
        }

        // Conservative 1-pass interior hole fill: close isolated sparse NaN gaps surrounded on
        // >= 5 of 8 neighbors (e.g. parked-car or street-edge sparsity) using the lowest neighbor
        // cutoff minus an extra half-cell safety cushion. Never fill cells rejected as ambiguous
        // (multi-level / high vertical spread) so underpasses and cliffs stay strictly NaN.
        std::vector<float> h_cut_filled = h_cut;
        for (int ix = 1; ix + 1 < nx; ++ix) {
            for (int iy = 1; iy + 1 < ny; ++iy) {
                const size_t c = static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy);
                if (std::isfinite(h_cut[c]) || rejected_ambiguous[c] != 0u)
                    continue;
                int fin_n = 0;
                float min_nb = std::numeric_limits<float>::infinity();
                for (int dx = -1; dx <= 1; ++dx) {
                    const size_t row = static_cast<size_t>(ix + dx) * static_cast<size_t>(ny);
                    for (int dy = -1; dy <= 1; ++dy) {
                        if (dx == 0 && dy == 0)
                            continue;
                        const float nv = h_cut[row + static_cast<size_t>(iy + dy)];
                        if (std::isfinite(nv)) {
                            ++fin_n;
                            min_nb = std::min(min_nb, nv);
                        }
                    }
                }
                if (fin_n >= 5 && std::isfinite(min_nb)) {
                    h_cut_filled[c] = static_cast<float>(static_cast<double>(min_nb) - 0.5 * cell);
                }
            }
        }
        h_cut.swap(h_cut_filled);

        // Scale the unsupported-region floor margin from camera elevation spread and grid cell
        // size rather than elevated roof/structure heights in sup_ground_h, which otherwise push
        // the fallback cutoff far below actual underground blobs.
        std::vector<double> cam_h_sorted = cam_h;
        const double cam_h_span =
            cam_h_sorted.size() >= 2
                ? std::max(0.0, sorted_percentile(cam_h_sorted, 0.99) - sorted_percentile(cam_h_sorted, 0.01))
                : 0.0;
        const double floor_margin = std::max({0.30 * cam_clr, 2.0 * cell, 0.50 * cam_h_span});

        _grid = Tensor::from_vector(h_cut, {n_cells}, Device::CUDA);
        _host_grid = std::move(h_cut);
        _nx = nx;
        _ny = ny;
        for (int k = 0; k < 3; ++k) {
            _n[k] = static_cast<float>(n_hat[k]);
            _e1[k] = static_cast<float>(e1[k]);
            _e2[k] = static_cast<float>(e2[k]);
        }
        _u0 = static_cast<float>(u0);
        _v0 = static_cast<float>(v0);
        _inv_cell = static_cast<float>(inv_cell);
        _floor_h = static_cast<float>(h_p01);
        _floor_margin = static_cast<float>(std::max(floor_margin, 1e-4));

        // Retain up to kMaxObserverAnchors spatially well-distributed training camera positions in
        // envelope (u, v, h) coordinates via deterministic farthest-point sampling (seeded at the
        // camera closest to the horizontal centroid) so no portion of the trajectory is undersampled.
        _observer_uvh.clear();
        const size_t n_cams = cam_u.size();
        const size_t max_obs = static_cast<size_t>(mrnf_strategy::SupportEnvelopeParams::kMaxObserverAnchors);
        if (n_cams > 0) {
            std::vector<size_t> valid_cams;
            valid_cams.reserve(n_cams);
            double u_sum = 0.0, v_sum = 0.0;
            for (size_t i = 0; i < n_cams; ++i) {
                if (std::isfinite(cam_u[i]) && std::isfinite(cam_v[i]) && std::isfinite(cam_h[i])) {
                    valid_cams.push_back(i);
                    u_sum += cam_u[i];
                    v_sum += cam_v[i];
                }
            }
            if (!valid_cams.empty()) {
                const double u_c = u_sum / static_cast<double>(valid_cams.size());
                const double v_c = v_sum / static_cast<double>(valid_cams.size());
                const double min_sep = std::max(2.0 * cell, 0.04 * span);
                const double min_sep2 = min_sep * min_sep;
                _observer_uvh.reserve(std::min(valid_cams.size(), max_obs));

                size_t first_idx = valid_cams[0];
                double best_c2 = std::numeric_limits<double>::infinity();
                for (const size_t i : valid_cams) {
                    const double du = cam_u[i] - u_c;
                    const double dv = cam_v[i] - v_c;
                    const double d2 = du * du + dv * dv;
                    if (d2 < best_c2) {
                        best_c2 = d2;
                        first_idx = i;
                    }
                }
                _observer_uvh.push_back({static_cast<float>(cam_u[first_idx]),
                                         static_cast<float>(cam_v[first_idx]),
                                         static_cast<float>(cam_h[first_idx])});

                std::vector<double> min_dist2(valid_cams.size(), std::numeric_limits<double>::infinity());
                while (_observer_uvh.size() < max_obs) {
                    const auto& last = _observer_uvh.back();
                    size_t far_pos = 0;
                    double far_d2 = -1.0;
                    for (size_t k = 0; k < valid_cams.size(); ++k) {
                        const size_t ci = valid_cams[k];
                        const double du = cam_u[ci] - static_cast<double>(last[0]);
                        const double dv = cam_v[ci] - static_cast<double>(last[1]);
                        const double d2 = du * du + dv * dv;
                        if (d2 < min_dist2[k])
                            min_dist2[k] = d2;
                        if (min_dist2[k] > far_d2) {
                            far_d2 = min_dist2[k];
                            far_pos = k;
                        }
                    }
                    if (!(far_d2 >= min_sep2))
                        break;
                    const size_t pick = valid_cams[far_pos];
                    _observer_uvh.push_back({static_cast<float>(cam_u[pick]),
                                             static_cast<float>(cam_v[pick]),
                                             static_cast<float>(cam_h[pick])});
                }
            }
        }
        if (!_observer_uvh.empty()) {
            std::vector<float> flat;
            flat.reserve(_observer_uvh.size() * 3u);
            for (const auto& a : _observer_uvh) {
                flat.push_back(a[0]);
                flat.push_back(a[1]);
                flat.push_back(a[2]);
            }
            _observer_uvh_dev = Tensor::from_vector(flat, {flat.size()}, Device::CUDA);
        } else {
            _observer_uvh_dev = Tensor();
        }

        const std::string summary = std::format(
            "MRNF: ground support envelope active (grid={}x{} cell={:.3f} cells={}, cam_above={:.1f}%, clearance={:.2f})",
            nx, ny, cell, sup_cells, cam_above_frac * 100.0, cam_clr);
        if (last_logged_summary && *last_logged_summary == summary) {
            LOG_DEBUG("{} (unchanged)", summary);
        } else {
            LOG_INFO("{}", summary);
            if (last_logged_summary)
                *last_logged_summary = summary;
        }
        return true;
    }

    void SupportEnvelope::write(std::ostream& os) const {
        WireHeader hdr{
            .fmt = kFormatVersion,
            .nx = _nx,
            .ny = _ny,
            .n = {_n[0], _n[1], _n[2]},
            .e1 = {_e1[0], _e1[1], _e1[2]},
            .e2 = {_e2[0], _e2[1], _e2[2]},
            .u0 = _u0,
            .v0 = _v0,
            .inv_cell = _inv_cell,
            .floor_h = _floor_h,
            .floor_margin = _floor_margin,
        };
        os.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        const uint64_t grid_n = valid() ? static_cast<uint64_t>(_grid.numel()) : 0u;
        os.write(reinterpret_cast<const char*>(&grid_n), sizeof(grid_n));
        if (grid_n > 0u) {
            const auto grid_cpu = _grid.cpu().contiguous();
            os.write(reinterpret_cast<const char*>(grid_cpu.ptr<float>()),
                     static_cast<std::streamsize>(grid_n * sizeof(float)));
        }
        const uint32_t obs_n = static_cast<uint32_t>(
            std::min<size_t>(_observer_uvh.size(), mrnf_strategy::SupportEnvelopeParams::kMaxObserverAnchors));
        os.write(reinterpret_cast<const char*>(&obs_n), sizeof(obs_n));
        if (obs_n > 0u) {
            os.write(reinterpret_cast<const char*>(_observer_uvh.data()),
                     static_cast<std::streamsize>(obs_n * sizeof(std::array<float, 3>)));
        }
    }

    void SupportEnvelope::read(std::istream& is) {
        using namespace lfs::core;
        WireHeader hdr{};
        serialization_detail::read_exact(is, &hdr, sizeof(hdr), "support envelope header");
        if (hdr.fmt != 2u && hdr.fmt != kFormatVersion)
            throw std::runtime_error("Unsupported MRNF support envelope format version");
        if (hdr.nx <= 0 || hdr.ny <= 0 || hdr.nx > kGridCap || hdr.ny > kGridCap)
            throw std::runtime_error("Invalid MRNF support envelope dimensions");

        SupportEnvelope env;
        env._nx = hdr.nx;
        env._ny = hdr.ny;
        env._n = {hdr.n[0], hdr.n[1], hdr.n[2]};
        env._e1 = {hdr.e1[0], hdr.e1[1], hdr.e1[2]};
        env._e2 = {hdr.e2[0], hdr.e2[1], hdr.e2[2]};
        env._u0 = hdr.u0;
        env._v0 = hdr.v0;
        env._inv_cell = hdr.inv_cell;
        env._floor_h = hdr.floor_h;
        env._floor_margin = hdr.floor_margin;

        if (!is_finite_vec3(env._n) || !is_finite_vec3(env._e1) || !is_finite_vec3(env._e2) ||
            !std::isfinite(env._u0) || !std::isfinite(env._v0) ||
            !std::isfinite(env._inv_cell) || !(env._inv_cell > 0.0f) ||
            !std::isfinite(env._floor_h) || !std::isfinite(env._floor_margin) || !(env._floor_margin > 0.0f)) {
            throw std::runtime_error("Invalid MRNF support envelope parameters");
        }

        uint64_t grid_n = 0u;
        serialization_detail::read_exact(is, &grid_n, sizeof(grid_n), "support envelope grid size");
        const uint64_t expected_n = static_cast<uint64_t>(hdr.nx) * static_cast<uint64_t>(hdr.ny);
        if (grid_n != expected_n)
            throw std::runtime_error("Invalid MRNF support envelope grid payload");

        std::vector<float> grid_host(static_cast<size_t>(grid_n));
        serialization_detail::read_exact(
            is, grid_host.data(), static_cast<size_t>(grid_n * sizeof(float)), "support envelope grid data");
        if (hdr.fmt >= 3u) {
            uint32_t obs_n = 0u;
            serialization_detail::read_exact(is, &obs_n, sizeof(obs_n), "support envelope observer count");
            if (obs_n > static_cast<uint32_t>(mrnf_strategy::SupportEnvelopeParams::kMaxObserverAnchors))
                throw std::runtime_error("Invalid MRNF support envelope observer count");
            if (obs_n > 0u) {
                env._observer_uvh.resize(obs_n);
                serialization_detail::read_exact(
                    is, env._observer_uvh.data(),
                    static_cast<size_t>(obs_n) * sizeof(std::array<float, 3>),
                    "support envelope observer anchors");
                for (const auto& anchor : env._observer_uvh) {
                    if (!is_finite_vec3(anchor))
                        throw std::runtime_error("Invalid MRNF support envelope observer anchor");
                }
                std::vector<float> flat;
                flat.reserve(env._observer_uvh.size() * 3u);
                for (const auto& a : env._observer_uvh) {
                    flat.push_back(a[0]);
                    flat.push_back(a[1]);
                    flat.push_back(a[2]);
                }
                env._observer_uvh_dev = Tensor::from_vector(flat, {flat.size()}, Device::CUDA);
            }
        }
        env._grid = Tensor::from_vector(grid_host, {static_cast<size_t>(grid_n)}, Device::CUDA);
        env._host_grid = std::move(grid_host);
        *this = std::move(env);
    }

} // namespace lfs::training
