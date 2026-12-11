/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/skybox_shell.hpp"
#include "core/cuda/splat_transform.hpp"
#include "core/logger.hpp"
#include "core/scene.hpp"
#include "core/splat_data_transform.hpp"
#include "core/splat_transform_math.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <unordered_map>
#include <vector>

namespace lfs::core {
    namespace {

        constexpr float kShC0 = 0.28209479177387814f;
        constexpr float kNonBlackRadianceThreshold = 1e-4f;
        constexpr float kMinAutoRadius = 25.0f;
        constexpr float kMaxAutoRadius = 15000.0f;
        constexpr size_t kMaxBoundsSamples = 65536;

        struct IcosphereMesh {
            std::vector<glm::vec3> vertices;
            float mean_edge_length = 0.0f;
        };

        [[nodiscard]] IcosphereMesh build_unit_icosphere(int subdivisions) {
            subdivisions = std::clamp(subdivisions, 0, 6);
            const float p = 0.5f * (1.0f + std::sqrt(5.0f));
            std::vector<glm::vec3> verts = {
                glm::normalize(glm::vec3(-1, p, 0)),
                glm::normalize(glm::vec3(1, p, 0)),
                glm::normalize(glm::vec3(-1, -p, 0)),
                glm::normalize(glm::vec3(1, -p, 0)),
                glm::normalize(glm::vec3(0, -1, p)),
                glm::normalize(glm::vec3(0, 1, p)),
                glm::normalize(glm::vec3(0, -1, -p)),
                glm::normalize(glm::vec3(0, 1, -p)),
                glm::normalize(glm::vec3(p, 0, -1)),
                glm::normalize(glm::vec3(p, 0, 1)),
                glm::normalize(glm::vec3(-p, 0, -1)),
                glm::normalize(glm::vec3(-p, 0, 1)),
            };
            std::vector<std::array<uint32_t, 3>> faces = {
                {0, 11, 5},
                {0, 5, 1},
                {0, 1, 7},
                {0, 7, 10},
                {0, 10, 11},
                {1, 5, 9},
                {5, 11, 4},
                {11, 10, 2},
                {10, 7, 6},
                {7, 1, 8},
                {3, 9, 4},
                {3, 4, 2},
                {3, 2, 6},
                {3, 6, 8},
                {3, 8, 9},
                {4, 9, 5},
                {2, 4, 11},
                {6, 2, 10},
                {8, 6, 7},
                {9, 8, 1},
            };

            for (int level = 0; level < subdivisions; ++level) {
                std::unordered_map<uint64_t, uint32_t> midpoint_cache;
                midpoint_cache.reserve(faces.size() * 3 / 2);
                auto midpoint = [&](const uint32_t a, const uint32_t b) -> uint32_t {
                    const uint64_t key = (static_cast<uint64_t>(std::min(a, b)) << 32u) | std::max(a, b);
                    if (const auto it = midpoint_cache.find(key); it != midpoint_cache.end())
                        return it->second;
                    const uint32_t idx = static_cast<uint32_t>(verts.size());
                    verts.push_back(glm::normalize(verts[a] + verts[b]));
                    midpoint_cache.emplace(key, idx);
                    return idx;
                };

                std::vector<std::array<uint32_t, 3>> next_faces;
                next_faces.reserve(faces.size() * 4);
                for (const auto& f : faces) {
                    const uint32_t ab = midpoint(f[0], f[1]);
                    const uint32_t bc = midpoint(f[1], f[2]);
                    const uint32_t ca = midpoint(f[2], f[0]);
                    next_faces.push_back({f[0], ab, ca});
                    next_faces.push_back({f[1], bc, ab});
                    next_faces.push_back({f[2], ca, bc});
                    next_faces.push_back({ab, bc, ca});
                }
                faces = std::move(next_faces);
            }

            double edge_sum = 0.0;
            for (const auto& f : faces) {
                edge_sum += glm::length(verts[f[0]] - verts[f[1]]);
                edge_sum += glm::length(verts[f[1]] - verts[f[2]]);
                edge_sum += glm::length(verts[f[2]] - verts[f[0]]);
            }
            const float mean_edge = faces.empty() ? 1.0f : static_cast<float>(edge_sum / static_cast<double>(faces.size() * 3));
            return {.vertices = std::move(verts), .mean_edge_length = mean_edge};
        }

        [[nodiscard]] glm::quat tangent_frame_quaternion(const glm::vec3& normal_in) noexcept {
            const glm::vec3 n = glm::normalize(normal_in);
            const glm::vec3 ref = std::abs(n.y) < 0.9f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 t1 = glm::normalize(glm::cross(ref, n));
            return glm::normalize(glm::quat_cast(glm::mat3(t1, glm::cross(n, t1), n)));
        }

        [[nodiscard]] float fallback_auto_radius(const SplatData* ref) noexcept {
            const float scale = ref ? ref->get_scene_scale() : 10.0f;
            return std::clamp(std::max(scale * 8.0f, kMinAutoRadius), kMinAutoRadius, kMaxAutoRadius);
        }

        void compute_reference_bounds(const SplatData* ref, const SkyboxShellOptions& options,
                                      glm::vec3& out_center, float& out_radius) {
            out_center = glm::vec3(options.center[0], options.center[1], options.center[2]);
            out_radius = options.radius;
            if (!ref || ref->size() == 0 || !ref->means().is_valid()) {
                if (out_radius <= 0.0f)
                    out_radius = fallback_auto_radius(ref);
                return;
            }

            const Tensor means_cpu = ref->means().device() == Device::CPU ? ref->means().contiguous()
                                                                          : ref->means().cpu().contiguous();
            const size_t n = static_cast<size_t>(means_cpu.shape()[0]);
            const float* ptr = means_cpu.ptr<float>();
            Tensor deleted_cpu;
            const bool* deleted_ptr = nullptr;
            if (ref->has_deleted_mask()) {
                deleted_cpu = ref->deleted().device() == Device::CPU ? ref->deleted().contiguous()
                                                                     : ref->deleted().cpu().contiguous();
                if (deleted_cpu.numel() >= n)
                    deleted_ptr = deleted_cpu.ptr<bool>();
            }

            const size_t stride = std::max<size_t>(1, n / kMaxBoundsSamples);
            std::vector<glm::vec3> pts;
            pts.reserve((n + stride - 1) / stride);
            for (size_t i = 0; i < n; i += stride) {
                if (deleted_ptr && deleted_ptr[i])
                    continue;
                const glm::vec3 p(ptr[i * 3 + 0], ptr[i * 3 + 1], ptr[i * 3 + 2]);
                if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
                    pts.push_back(p);
            }
            if (pts.empty()) {
                if (out_radius <= 0.0f)
                    out_radius = fallback_auto_radius(ref);
                return;
            }

            auto percentile = [](std::vector<float>& vals, const double q) -> float {
                const size_t idx = std::min(vals.size() - 1,
                                            static_cast<size_t>(std::floor(q * static_cast<double>(vals.size() - 1))));
                std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(idx), vals.end());
                return vals[idx];
            };

            std::vector<float> buf(pts.size());
            if (options.auto_center) {
                for (int axis = 0; axis < 3; ++axis) {
                    for (size_t i = 0; i < pts.size(); ++i)
                        buf[i] = pts[i][axis];
                    out_center[axis] = percentile(buf, 0.5);
                }
            }
            if (out_radius <= 0.0f) {
                const float min_r = std::clamp(options.min_auto_radius, kMinAutoRadius, kMaxAutoRadius);
                for (size_t i = 0; i < pts.size(); ++i)
                    buf[i] = glm::length(pts[i] - out_center);
                const float p995 = percentile(buf, 0.995);
                const float p999 = percentile(buf, 0.999);
                const float raw_radius = std::max({p995 * 2.5f, p999 * 1.35f,
                                                   std::max(ref->get_scene_scale(), 0.0f) * 8.0f, min_r});
                out_radius = std::clamp(raw_radius, min_r, kMaxAutoRadius);
            }
        }

        [[nodiscard]] glm::vec3 normalized_up_axis(const std::array<float, 3>& raw_up) noexcept {
            const glm::dvec3 v(raw_up[0], raw_up[1], raw_up[2]);
            const double len = glm::length(v);
            if (std::isfinite(len) && len > 1e-8)
                return glm::vec3(v / len);
            return glm::vec3(0.0f, -1.0f, 0.0f);
        }

        [[nodiscard]] bool is_identity_transform(const glm::mat4& m) noexcept {
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    const float expected = (c == r) ? 1.0f : 0.0f;
                    if (std::abs(m[c][r] - expected) > 1e-6f)
                        return false;
                }
            }
            return true;
        }

        [[nodiscard]] bool extract_linear_transform_double(
            const glm::mat4& model_to_skybox,
            double out_linear[9],
            double out_trans[3],
            double out_linear_inv[9],
            double& out_max_scale) noexcept {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c)
                    out_linear[3 * r + c] = static_cast<double>(model_to_skybox[c][r]);
                out_trans[r] = static_cast<double>(model_to_skybox[3][r]);
            }
            const double* L = out_linear;
            const double c00 = L[4] * L[8] - L[5] * L[7];
            const double c01 = L[5] * L[6] - L[3] * L[8];
            const double c02 = L[3] * L[7] - L[4] * L[6];
            const double det = L[0] * c00 + L[1] * c01 + L[2] * c02;
            if (!std::isfinite(det) || std::abs(det) <= 1e-12)
                return false;
            const double inv_det = 1.0 / det;
            out_linear_inv[0] = c00 * inv_det;
            out_linear_inv[1] = (L[2] * L[7] - L[1] * L[8]) * inv_det;
            out_linear_inv[2] = (L[1] * L[5] - L[2] * L[4]) * inv_det;
            out_linear_inv[3] = c01 * inv_det;
            out_linear_inv[4] = (L[0] * L[8] - L[2] * L[6]) * inv_det;
            out_linear_inv[5] = (L[2] * L[3] - L[0] * L[5]) * inv_det;
            out_linear_inv[6] = c02 * inv_det;
            out_linear_inv[7] = (L[1] * L[6] - L[0] * L[7]) * inv_det;
            out_linear_inv[8] = (L[0] * L[4] - L[1] * L[3]) * inv_det;
            double max_col = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double n2 = L[c] * L[c] + L[3 + c] * L[3 + c] + L[6 + c] * L[6 + c];
                if (!std::isfinite(n2))
                    return false;
                max_col = std::max(max_col, std::sqrt(n2));
            }
            out_max_scale = max_col;
            return true;
        }

        void contract_splats_into_skybox_cpu(
            float* means,
            float* scales_raw,
            float* rotations_raw,
            const bool* deleted,
            bool* out_moved,
            const size_t count,
            const float center[3],
            const float r_c,
            const float r0,
            const double linear_m2s[9],
            const double trans_m2s[3],
            const double linear_s2m[9],
            const bool is_identity) {
            const double cx = static_cast<double>(center[0]);
            const double cy = static_cast<double>(center[1]);
            const double cz = static_cast<double>(center[2]);
            const double rc_d = static_cast<double>(r_c);
            const double r0_d = static_cast<double>(r0);
            const double delta = rc_d - r0_d;
            const double delta_sq = delta * delta;
            const double g_max = rc_d * (1.0 - 1.0e-6);

            for (size_t i = 0; i < count; ++i) {
                if (deleted && deleted[i]) {
                    if (out_moved)
                        out_moved[i] = false;
                    continue;
                }
                float* const mp = means + 3 * i;
                const double mx = mp[0];
                const double my = mp[1];
                const double mz = mp[2];
                if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
                    if (out_moved)
                        out_moved[i] = false;
                    continue;
                }
                double sx, sy, sz;
                if (is_identity) {
                    sx = mx;
                    sy = my;
                    sz = mz;
                } else {
                    sx = linear_m2s[0] * mx + linear_m2s[1] * my + linear_m2s[2] * mz + trans_m2s[0];
                    sy = linear_m2s[3] * mx + linear_m2s[4] * my + linear_m2s[5] * mz + trans_m2s[1];
                    sz = linear_m2s[6] * mx + linear_m2s[7] * my + linear_m2s[8] * mz + trans_m2s[2];
                }
                const double dx = sx - cx;
                const double dy = sy - cy;
                const double dz = sz - cz;
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (!std::isfinite(r) || r <= r0_d) {
                    if (out_moved)
                        out_moved[i] = false;
                    continue;
                }

                const double inv_r = 1.0 / r;
                const double ux = dx * inv_r;
                const double uy = dy * inv_r;
                const double uz = dz * inv_r;
                const double denom = (r - r0_d) + delta;
                const double g = std::min(rc_d - delta_sq / denom, g_max);
                const double a = g * inv_r;
                const double b = std::max(delta_sq / (denom * denom), 1.0e-12 * a);

                const double nx = cx + g * ux;
                const double ny = cy + g * uy;
                const double nz = cz + g * uz;
                if (is_identity) {
                    mp[0] = static_cast<float>(nx);
                    mp[1] = static_cast<float>(ny);
                    mp[2] = static_cast<float>(nz);
                } else {
                    const double tx = nx - trans_m2s[0];
                    const double ty = ny - trans_m2s[1];
                    const double tz = nz - trans_m2s[2];
                    mp[0] = static_cast<float>(linear_s2m[0] * tx + linear_s2m[1] * ty + linear_s2m[2] * tz);
                    mp[1] = static_cast<float>(linear_s2m[3] * tx + linear_s2m[4] * ty + linear_s2m[5] * tz);
                    mp[2] = static_cast<float>(linear_s2m[6] * tx + linear_s2m[7] * ty + linear_s2m[8] * tz);
                }

                const double ba = b - a;
                const double J[9] = {
                    a + ba * ux * ux,
                    ba * ux * uy,
                    ba * ux * uz,
                    ba * uy * ux,
                    a + ba * uy * uy,
                    ba * uy * uz,
                    ba * uz * ux,
                    ba * uz * uy,
                    a + ba * uz * uz,
                };
                splat_transform::LinearTransform linear{};
                if (is_identity) {
                    for (int k = 0; k < 9; ++k)
                        linear.rows[k] = static_cast<float>(J[k]);
                } else {
                    double JL[9];
                    for (int r_idx = 0; r_idx < 3; ++r_idx) {
                        for (int c_idx = 0; c_idx < 3; ++c_idx) {
                            JL[3 * r_idx + c_idx] =
                                J[3 * r_idx + 0] * linear_m2s[0 * 3 + c_idx] +
                                J[3 * r_idx + 1] * linear_m2s[1 * 3 + c_idx] +
                                J[3 * r_idx + 2] * linear_m2s[2 * 3 + c_idx];
                        }
                    }
                    for (int r_idx = 0; r_idx < 3; ++r_idx) {
                        for (int c_idx = 0; c_idx < 3; ++c_idx) {
                            const double v =
                                linear_s2m[3 * r_idx + 0] * JL[0 * 3 + c_idx] +
                                linear_s2m[3 * r_idx + 1] * JL[1 * 3 + c_idx] +
                                linear_s2m[3 * r_idx + 2] * JL[2 * 3 + c_idx];
                            linear.rows[3 * r_idx + c_idx] = static_cast<float>(v);
                        }
                    }
                }

                float* const sp = scales_raw + 3 * i;
                float* const qp = rotations_raw + 4 * i;
                float out_s[3];
                float out_q[4];
                splat_transform::affine_geometry(linear, sp, qp, out_s, out_q);
                sp[0] = out_s[0];
                sp[1] = out_s[1];
                sp[2] = out_s[2];
                qp[0] = out_q[0];
                qp[1] = out_q[1];
                qp[2] = out_q[2];
                qp[3] = out_q[3];
                if (out_moved)
                    out_moved[i] = true;
            }
        }

    } // namespace

    bool skybox_snapshot_is_non_black(const SkyboxSHSnapshot& snapshot) noexcept {
        constexpr int kSamples = 64;
        constexpr float kGoldenAngle = 2.39996322972865332f;
        for (int i = 0; i < kSamples; ++i) {
            const float y = 1.0f - (2.0f * (static_cast<float>(i) + 0.5f)) / static_cast<float>(kSamples);
            const float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
            const float theta = kGoldenAngle * static_cast<float>(i);
            const auto rgb = eval_skybox_sh_rgb(snapshot, r * std::cos(theta), y, r * std::sin(theta));
            if (rgb[0] > kNonBlackRadianceThreshold || rgb[1] > kNonBlackRadianceThreshold ||
                rgb[2] > kNonBlackRadianceThreshold)
                return true;
        }
        return false;
    }

    SkyboxShellBounds compute_skybox_shell_bounds(
        const SplatData* reference_model,
        const SkyboxShellOptions& options,
        const SkyboxSHSnapshot* snapshot) {
        if (options.radius <= 0.0f && snapshot &&
            std::isfinite(snapshot->shell_radius) && snapshot->shell_radius > 0.0f &&
            std::isfinite(snapshot->shell_center[0]) &&
            std::isfinite(snapshot->shell_center[1]) &&
            std::isfinite(snapshot->shell_center[2])) {
            return SkyboxShellBounds{
                .center = snapshot->shell_center,
                .radius = snapshot->shell_radius,
            };
        }
        glm::vec3 center(0.0f);
        float radius = 0.0f;
        compute_reference_bounds(reference_model, options, center, radius);
        return SkyboxShellBounds{
            .center = {center.x, center.y, center.z},
            .radius = radius,
        };
    }

    std::optional<SkyboxShellBounds> compute_skybox_shell_bounds_from_shell(const SplatData& skybox_shell) {
        if (skybox_shell.size() < 12 || !skybox_shell.means().is_valid())
            return std::nullopt;

        const Tensor means_cpu = skybox_shell.means().device() == Device::CPU
                                     ? skybox_shell.means().contiguous()
                                     : skybox_shell.means().cpu().contiguous();
        const size_t n = static_cast<size_t>(means_cpu.shape()[0]);
        const float* ptr = means_cpu.ptr<float>();
        Tensor deleted_cpu;
        const bool* deleted_ptr = nullptr;
        if (skybox_shell.has_deleted_mask()) {
            deleted_cpu = skybox_shell.deleted().device() == Device::CPU
                              ? skybox_shell.deleted().contiguous()
                              : skybox_shell.deleted().cpu().contiguous();
            if (deleted_cpu.numel() >= n && deleted_cpu.dtype() == DataType::Bool)
                deleted_ptr = deleted_cpu.ptr<bool>();
        }

        const size_t stride = std::max<size_t>(1, n / kMaxBoundsSamples);
        std::vector<glm::dvec3> pts;
        pts.reserve((n + stride - 1) / stride);
        glm::dvec3 mean_pt(0.0);
        for (size_t i = 0; i < n; i += stride) {
            if (deleted_ptr && deleted_ptr[i])
                continue;
            const glm::dvec3 p(ptr[i * 3 + 0], ptr[i * 3 + 1], ptr[i * 3 + 2]);
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
                pts.push_back(p);
                mean_pt += p;
            }
        }
        if (pts.size() < 12)
            return std::nullopt;
        mean_pt /= static_cast<double>(pts.size());

        // Algebraic least-squares sphere fit in centroid-shifted coordinates q = p - mean_pt:
        //   2 * d . q + w = |q|^2, where d = center - mean_pt and w = R^2 - |d|^2.
        // Recovers exact (center, radius) for both full geodesic spheres and upper hemispheres.
        double A[4][4]{};
        double b[4]{};
        for (const auto& p : pts) {
            const glm::dvec3 q = p - mean_pt;
            const double q2 = glm::dot(q, q);
            const double row[4] = {2.0 * q.x, 2.0 * q.y, 2.0 * q.z, 1.0};
            for (int r = 0; r < 4; ++r) {
                b[r] += row[r] * q2;
                for (int c = r; c < 4; ++c)
                    A[r][c] += row[r] * row[c];
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < r; ++c)
                A[r][c] = A[c][r];
        }

        // Gaussian elimination with partial pivoting.
        for (int p = 0; p < 4; ++p) {
            int best = p;
            double best_abs = std::abs(A[p][p]);
            for (int r = p + 1; r < 4; ++r) {
                const double v = std::abs(A[r][p]);
                if (v > best_abs) {
                    best_abs = v;
                    best = r;
                }
            }
            if (!std::isfinite(best_abs) || best_abs <= 1e-10)
                return std::nullopt;
            if (best != p) {
                for (int c = p; c < 4; ++c)
                    std::swap(A[p][c], A[best][c]);
                std::swap(b[p], b[best]);
            }
            const double inv_piv = 1.0 / A[p][p];
            for (int r = p + 1; r < 4; ++r) {
                const double f = A[r][p] * inv_piv;
                for (int c = p; c < 4; ++c)
                    A[r][c] -= f * A[p][c];
                b[r] -= f * b[p];
            }
        }
        double x[4]{};
        for (int r = 3; r >= 0; --r) {
            double s = b[r];
            for (int c = r + 1; c < 4; ++c)
                s -= A[r][c] * x[c];
            x[r] = s / A[r][r];
            if (!std::isfinite(x[r]))
                return std::nullopt;
        }

        const glm::dvec3 center = mean_pt + glm::dvec3(x[0], x[1], x[2]);
        const double r2 = x[3] + x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        if (!std::isfinite(r2) || r2 <= 1e-6)
            return std::nullopt;

        std::vector<double> dists(pts.size());
        for (size_t i = 0; i < pts.size(); ++i)
            dists[i] = glm::length(pts[i] - center);
        const size_t mid = dists.size() / 2;
        std::nth_element(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(mid), dists.end());
        const double radius = dists[mid];
        if (!std::isfinite(radius) || radius <= 1e-3)
            return std::nullopt;

        // Verify the points actually lie on a spherical shell (rejects arbitrary non-spherical splats).
        std::vector<double> rel_errs(pts.size());
        for (size_t i = 0; i < pts.size(); ++i)
            rel_errs[i] = std::abs(dists[i] - radius) / radius;
        const size_t q90 = static_cast<size_t>(std::floor(0.90 * static_cast<double>(rel_errs.size() - 1)));
        std::nth_element(rel_errs.begin(), rel_errs.begin() + static_cast<std::ptrdiff_t>(q90), rel_errs.end());
        if (rel_errs[q90] > 0.02)
            return std::nullopt;

        return SkyboxShellBounds{
            .center = {static_cast<float>(center.x), static_cast<float>(center.y), static_cast<float>(center.z)},
            .radius = static_cast<float>(radius),
        };
    }

    Tensor skybox_outside_mask(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox) {
        const auto& means = model.means();
        if (!means.is_valid() || means.ndim() != 2 || means.shape()[0] == 0 || means.shape()[1] < 3 ||
            !std::isfinite(bounds.radius) || bounds.radius <= 0.0f ||
            !std::isfinite(bounds.center[0]) || !std::isfinite(bounds.center[1]) ||
            !std::isfinite(bounds.center[2])) {
            return {};
        }

        const size_t n = static_cast<size_t>(means.shape()[0]);
        const Device device = means.device();
        Tensor pos = means;
        if (!is_identity_transform(model_to_skybox)) {
            const auto t_mat = Tensor::from_vector(
                {model_to_skybox[0][0], model_to_skybox[1][0], model_to_skybox[2][0], model_to_skybox[3][0],
                 model_to_skybox[0][1], model_to_skybox[1][1], model_to_skybox[2][1], model_to_skybox[3][1],
                 model_to_skybox[0][2], model_to_skybox[1][2], model_to_skybox[2][2], model_to_skybox[3][2],
                 model_to_skybox[0][3], model_to_skybox[1][3], model_to_skybox[2][3], model_to_skybox[3][3]},
                {4, 4}, device);
            const auto ones = Tensor::ones({n, 1}, device);
            pos = t_mat.mm(means.slice(1, 0, 3).cat(ones, 1).t()).t();
        }

        const auto dx = pos.slice(1, 0, 1).squeeze(1) - bounds.center[0];
        const auto dy = pos.slice(1, 1, 2).squeeze(1) - bounds.center[1];
        const auto dz = pos.slice(1, 2, 3).squeeze(1) - bounds.center[2];
        const auto dist_sq = dx * dx + dy * dy + dz * dz;
        // !(dist_sq <= r^2) marks both points strictly outside radius and any NaN/Inf coordinates.
        const float r2 = bounds.radius * bounds.radius;
        auto outside = (dist_sq <= r2).logical_not();

        if (model.has_deleted_mask() && model.deleted().ndim() == 1 &&
            static_cast<size_t>(model.deleted().numel()) == n &&
            model.deleted().dtype() == DataType::Bool) {
            Tensor del = model.deleted().device() == device ? model.deleted() : model.deleted().to(device);
            outside = outside.logical_and(del.logical_not());
        }
        return outside.contiguous();
    }

    Tensor skybox_nonfinite_mask(const SplatData& model) {
        const auto& means = model.means();
        if (!means.is_valid() || means.ndim() != 2 || means.shape()[0] == 0 || means.shape()[1] < 3) {
            return {};
        }
        const size_t n = static_cast<size_t>(means.shape()[0]);
        const Device device = means.device();
        const auto x = means.slice(1, 0, 1).squeeze(1);
        const auto y = means.slice(1, 1, 2).squeeze(1);
        const auto z = means.slice(1, 2, 3).squeeze(1);
        const auto sum_sq = x * x + y * y + z * z;
        // !(sum_sq >= 0 && sum_sq < inf) marks NaN and +/-Inf rows cleanly on CPU or CUDA.
        auto finite = (sum_sq >= 0.0f).logical_and(sum_sq < std::numeric_limits<float>::infinity());
        auto nonfinite = finite.logical_not();
        if (model.has_deleted_mask() && model.deleted().ndim() == 1 &&
            static_cast<size_t>(model.deleted().numel()) == n &&
            model.deleted().dtype() == DataType::Bool) {
            Tensor del = model.deleted().device() == device ? model.deleted() : model.deleted().to(device);
            nonfinite = nonfinite.logical_and(del.logical_not());
        }
        return nonfinite.contiguous();
    }

    bool skybox_contraction_is_safe(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox) noexcept {
        if (!bounds.valid() || !std::isfinite(bounds.radius) ||
            !std::isfinite(bounds.center[0]) || !std::isfinite(bounds.center[1]) ||
            !std::isfinite(bounds.center[2])) {
            return false;
        }
        if (model.has_temporal_motion()) {
            return false;
        }
        double linear_m2s[9]{};
        double trans_m2s[3]{};
        double linear_s2m[9]{};
        double max_scale = 1.0;
        if (!extract_linear_transform_double(model_to_skybox, linear_m2s, trans_m2s, linear_s2m, max_scale)) {
            return false;
        }
        const double r_c = static_cast<double>(kSkyboxContractionRadiusRatio) * static_cast<double>(bounds.radius);
        const double scene_scale = std::max(static_cast<double>(model.get_scene_scale()), 0.0) * max_scale;
        // Require the foreground capture volume to stay strictly inside the r0 = 0.5 * R_c identity core
        // and satisfy the view-space depth-order preservation bound (rho * tan(45 deg) < R_c / 4).
        if (scene_scale > 0.25 * r_c) {
            return false;
        }
        return true;
    }

    Tensor contract_splats_into_skybox(
        SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox) {
        if (model.size() == 0 || !model.means().is_valid() ||
            !model.scaling_raw().is_valid() || !model.rotation_raw().is_valid()) {
            return {};
        }
        if (!skybox_contraction_is_safe(model, bounds, model_to_skybox)) {
            return {};
        }
        const SkyboxShellBounds trigger_bounds{
            .center = bounds.center,
            .radius = bounds.radius * kSkyboxContractionTriggerRatio,
        };
        const auto outside = skybox_outside_mask(model, trigger_bounds, model_to_skybox);
        if (!outside.is_valid()) {
            return {};
        }
        const auto nonfinite = skybox_nonfinite_mask(model);
        const auto finite_outside =
            nonfinite.is_valid() ? outside.logical_and(nonfinite.logical_not()) : outside;
        const size_t finite_outside_count = finite_outside.count_nonzero();
        if (finite_outside_count == 0) {
            return {};
        }

        double linear_m2s[9]{};
        double trans_m2s[3]{};
        double linear_s2m[9]{};
        double max_scale = 1.0;
        if (!extract_linear_transform_double(model_to_skybox, linear_m2s, trans_m2s, linear_s2m, max_scale)) {
            return {};
        }
        const bool identity = is_identity_transform(model_to_skybox);
        // Detect an already-contracted model (e.g., resumed training) where most distant splats
        // already sit inside the primary band (inner, trigger] and only strays escaped past trigger.
        const SkyboxShellBounds inner_bounds{
            .center = bounds.center,
            .radius = bounds.radius * kSkyboxContractionInnerRatio,
        };
        const auto outside_inner = skybox_outside_mask(model, inner_bounds, model_to_skybox);
        size_t primary_band_count = 0;
        if (outside_inner.is_valid()) {
            const auto in_band = outside_inner.logical_and(outside.logical_not());
            primary_band_count = in_band.count_nonzero();
        }
        const bool stray_only_pass = primary_band_count > 4 * finite_outside_count;
        const float r0 = (stray_only_pass ? kSkyboxContractionRadiusRatio : kSkyboxContractionInnerRatio) * bounds.radius;
        const float r_c = (stray_only_pass ? kSkyboxContractionStrayCapRatio : kSkyboxContractionRadiusRatio) * bounds.radius;
        const size_t n = static_cast<size_t>(model.size());
        const Device device = model.means().device();

        if (!model.means().is_contiguous())
            model.means() = model.means().contiguous();
        if (!model.scaling_raw().is_contiguous())
            model.scaling_raw() = model.scaling_raw().contiguous();
        if (!model.rotation_raw().is_contiguous())
            model.rotation_raw() = model.rotation_raw().contiguous();

        Tensor deleted_on_dev;
        const bool has_del = model.has_deleted_mask() && model.deleted().ndim() == 1 &&
                             static_cast<size_t>(model.deleted().numel()) == n &&
                             model.deleted().dtype() == DataType::Bool;
        if (has_del) {
            deleted_on_dev = model.deleted().device() == device
                                 ? model.deleted().contiguous()
                                 : model.deleted().to(device).contiguous();
        }

        Tensor moved = Tensor::zeros_bool({n}, device);
        if (device == Device::CUDA) {
            const cudaStream_t stream = getCurrentCUDAStream();
            cuda::contract_splats_into_skybox_cuda(
                model.means().ptr<float>(),
                model.scaling_raw().ptr<float>(),
                model.rotation_raw().ptr<float>(),
                has_del ? reinterpret_cast<const unsigned char*>(deleted_on_dev.ptr<bool>()) : nullptr,
                reinterpret_cast<unsigned char*>(moved.ptr<bool>()),
                n,
                bounds.center.data(),
                r_c,
                r0,
                linear_m2s,
                trans_m2s,
                linear_s2m,
                identity,
                stream);
        } else {
            contract_splats_into_skybox_cpu(
                model.means().ptr<float>(),
                model.scaling_raw().ptr<float>(),
                model.rotation_raw().ptr<float>(),
                has_del ? deleted_on_dev.ptr<bool>() : nullptr,
                moved.ptr<bool>(),
                n,
                bounds.center.data(),
                r_c,
                r0,
                linear_m2s,
                trans_m2s,
                linear_s2m,
                identity);
        }
        return moved;
    }

    std::optional<SplatData> with_splats_inside_skybox(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox) {
        const SkyboxShellBounds trigger_bounds{
            .center = bounds.center,
            .radius = bounds.radius * kSkyboxContractionTriggerRatio,
        };
        const auto outside = skybox_outside_mask(model, trigger_bounds, model_to_skybox);
        if (!outside.is_valid())
            return std::nullopt;
        const size_t outside_count = outside.count_nonzero();
        if (outside_count == 0)
            return std::nullopt;

        if (!skybox_contraction_is_safe(model, bounds, model_to_skybox)) {
            LOG_WARN("Skybox contraction skipped (temporal model or shell radius {:.1f} too small for scene scale {:.2f}); falling back to pruning",
                     bounds.radius, model.get_scene_scale());
            return without_splats_outside_skybox(model, bounds, model_to_skybox);
        }

        const auto nonfinite = skybox_nonfinite_mask(model);
        const size_t nonfinite_count = nonfinite.is_valid() ? nonfinite.count_nonzero() : 0;
        const size_t visible = model.visible_count();
        if (nonfinite_count >= visible) {
            LOG_WARN("Skybox fit skipped: all {} visible splats are non-finite", visible);
            return std::nullopt;
        }

        const bool drop_rows = nonfinite_count > 0 || (model.has_deleted_mask() && model.deleted_count() > 0);
        SplatData result = [&]() {
            if (drop_rows) {
                Tensor keep = nonfinite.is_valid()
                                  ? nonfinite.logical_not()
                                  : Tensor::ones_bool({static_cast<size_t>(model.size())}, model.means().device());
                if (model.has_deleted_mask() && model.deleted().ndim() == 1 &&
                    static_cast<size_t>(model.deleted().numel()) == static_cast<size_t>(model.size()) &&
                    model.deleted().dtype() == DataType::Bool) {
                    Tensor del = model.deleted().device() == keep.device()
                                     ? model.deleted()
                                     : model.deleted().to(keep.device());
                    keep = keep.logical_and(del.logical_not());
                }
                return extract_by_mask(model, keep);
            }
            return model.clone();
        }();

        const auto moved = contract_splats_into_skybox(result, bounds, model_to_skybox);
        const size_t moved_count = moved.is_valid() ? moved.count_nonzero() : 0;
        LOG_INFO("Contracted {} far splats inside skybox sphere (radius={:.1f}, inner_cap={:.1f}, removed {} non-finite)",
                 moved_count, bounds.radius, kSkyboxContractionRadiusRatio * bounds.radius, nonfinite_count);
        return result;
    }

    std::optional<SplatData> without_splats_outside_skybox(
        const SplatData& model,
        const SkyboxShellBounds& bounds,
        const glm::mat4& model_to_skybox) {
        const auto outside = skybox_outside_mask(model, bounds, model_to_skybox);
        if (!outside.is_valid())
            return std::nullopt;
        const size_t outside_count = outside.count_nonzero();
        if (outside_count == 0)
            return std::nullopt;
        const size_t visible = model.visible_count();
        if (outside_count >= visible) {
            LOG_WARN("Skybox prune skipped: all {} visible splats lie outside skybox radius {:.1f}",
                     visible, bounds.radius);
            return std::nullopt;
        }
        auto keep = outside.logical_not();
        if (model.has_deleted_mask() && model.deleted().ndim() == 1 &&
            static_cast<size_t>(model.deleted().numel()) == static_cast<size_t>(model.size()) &&
            model.deleted().dtype() == DataType::Bool) {
            Tensor del = model.deleted().device() == keep.device()
                             ? model.deleted()
                             : model.deleted().to(keep.device());
            keep = keep.logical_and(del.logical_not());
        }
        LOG_INFO("Pruned {} splats outside skybox sphere (radius={:.1f})", outside_count, bounds.radius);
        return extract_by_mask(model, keep);
    }

    std::unique_ptr<SplatData> build_skybox_shell_splat_data(
        const SkyboxSHSnapshot& snapshot, const SplatData* reference_model, const SkyboxShellOptions& options) {
        if (!skybox_snapshot_is_non_black(snapshot))
            return nullptr;
        const bool has_res = snapshot.has_residual();
        const int eff_subdiv = (has_res && options.subdivisions == 5) ? 6 : options.subdivisions;
        const auto mesh = build_unit_icosphere(eff_subdiv);
        const glm::vec3 up = normalized_up_axis(snapshot.up_axis);
        std::vector<glm::vec3> vertices;
        if (options.min_elevation_sin > -1.0f) {
            vertices.reserve(mesh.vertices.size());
            for (const auto& v : mesh.vertices) {
                if (glm::dot(v, up) >= options.min_elevation_sin)
                    vertices.push_back(v);
            }
        } else {
            vertices = mesh.vertices;
        }
        const size_t n = vertices.size();
        if (n == 0)
            return nullptr;

        const SkyboxShellBounds bounds = compute_skybox_shell_bounds(reference_model, options, &snapshot);
        const glm::vec3 center(bounds.center[0], bounds.center[1], bounds.center[2]);
        const float radius = bounds.radius;

        const float sigma_t = std::max(std::max(options.overlap_scale, 0.25f) * radius * mesh.mean_edge_length, 1e-4f);
        const float sigma_n = std::max(std::clamp(options.normal_thickness, 1e-3f, 1.0f) * sigma_t, 1e-5f);
        const float log_st = std::log(sigma_t);
        const float log_sn = std::log(sigma_n);
        const float clamped_op = std::clamp(options.opacity, 1e-4f, 1.0f - 1e-4f);
        const float raw_opacity = std::log(clamped_op / (1.0f - clamped_op));

        const int sh_degree = std::clamp(reference_model ? reference_model->get_max_sh_degree() : options.max_sh_degree,
                                         0, kSkyboxShMaxDegree);
        const size_t sh_rest_coeffs = sh_degree > 0 ? static_cast<size_t>((sh_degree + 1) * (sh_degree + 1) - 1) : 0;

        std::vector<float> means_vec(n * 3), sh0_vec(n * 3), scaling_vec(n * 3), rotation_vec(n * 4);
        std::vector<float> opacity_vec(n, raw_opacity);

        for (size_t i = 0; i < n; ++i) {
            const glm::vec3 u = vertices[i];
            const glm::vec3 p = center + radius * u;
            means_vec[i * 3 + 0] = p.x;
            means_vec[i * 3 + 1] = p.y;
            means_vec[i * 3 + 2] = p.z;

            std::array<float, 3> rgb = eval_skybox_sh_rgb(snapshot, u.x, u.y, u.z);
            if (has_res) {
                const glm::vec3 ref = std::abs(u.y) < 0.9f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                const glm::vec3 t1 = glm::normalize(glm::cross(ref, u));
                const glm::vec3 t2 = glm::cross(u, t1);
                const float jitter = 0.35f * mesh.mean_edge_length;
                const glm::vec3 dirs[4] = {
                    glm::normalize(u + jitter * t1),
                    glm::normalize(u - jitter * t1),
                    glm::normalize(u + jitter * t2),
                    glm::normalize(u - jitter * t2),
                };
                for (int c = 0; c < 3; ++c)
                    rgb[c] *= 2.0f;
                for (const auto& d : dirs) {
                    const auto s = eval_skybox_sh_rgb(snapshot, d.x, d.y, d.z);
                    for (int c = 0; c < 3; ++c)
                        rgb[c] += s[c];
                }
                for (int c = 0; c < 3; ++c)
                    rgb[c] *= (1.0f / 6.0f);
            }
            for (int c = 0; c < 3; ++c) {
                const float cv = (std::isfinite(rgb[c]) && rgb[c] > 0.0f) ? rgb[c] : 0.0f;
                sh0_vec[i * 3 + c] = (cv - kSkyboxShColorOffset) / kShC0;
            }

            scaling_vec[i * 3 + 0] = log_st;
            scaling_vec[i * 3 + 1] = log_st;
            scaling_vec[i * 3 + 2] = log_sn;

            const glm::quat q = tangent_frame_quaternion(u);
            rotation_vec[i * 4 + 0] = q.w;
            rotation_vec[i * 4 + 1] = q.x;
            rotation_vec[i * 4 + 2] = q.y;
            rotation_vec[i * 4 + 3] = q.z;
        }

        const float scene_scale = reference_model ? reference_model->get_scene_scale() : radius;
        return std::make_unique<SplatData>(
            sh_degree,
            Tensor::from_vector(means_vec, TensorShape({n, 3}), options.device),
            Tensor::from_vector(sh0_vec, TensorShape({n, 1, 3}), options.device),
            Tensor::zeros(TensorShape({n, sh_rest_coeffs, 3}), options.device),
            Tensor::from_vector(scaling_vec, TensorShape({n, 3}), options.device),
            Tensor::from_vector(rotation_vec, TensorShape({n, 4}), options.device),
            Tensor::from_vector(opacity_vec, TensorShape({n, 1}), options.device),
            scene_scale,
            SplatData::ShNLayout::Canonical);
    }

    const SceneNode* find_skybox_background_node(const Scene& scene) noexcept {
        if (const auto* node = scene.getNode(std::string(kSkysphereNodeName)))
            return node;
        return scene.getNode(std::string(kLegacySkyboxBackgroundNodeName));
    }

    bool is_skybox_handle(const SceneNode& node) noexcept {
        return node.type == NodeType::SPLAT &&
               is_skybox_background_node_name(node.name) &&
               node.transient &&
               !node.model;
    }

    NodeId upsert_skybox_handle_node(Scene& scene) {
        const SceneNode* anchor = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
        if (!anchor || anchor->type != NodeType::SPLAT || !anchor->model) {
            anchor = nullptr;
            for (const auto* node : scene.getNodes()) {
                if (node && node->type == NodeType::SPLAT && node->model &&
                    !is_skybox_background_node_name(node->name)) {
                    anchor = node;
                    break;
                }
            }
        }
        if (!anchor)
            return NULL_NODE;

        const NodeId parent_id = anchor->parent_id;
        const glm::mat4 anchor_local = anchor->local_transform.get();

        bool visible = true;
        bool locked = false;
        if (const auto* existing = find_skybox_background_node(scene)) {
            if (is_skybox_handle(*existing) && existing->name == kSkysphereNodeName &&
                existing->parent_id == parent_id) {
                return existing->id;
            }
            visible = existing->visible;
            locked = existing->locked;
            scene.removeNodeById(existing->id, false);
        }

        const NodeId id = scene.addSplatPlaceholder(std::string(kSkysphereNodeName), parent_id);
        if (id == NULL_NODE)
            return NULL_NODE;
        if (auto* created = scene.getNodeById(id)) {
            created->transient = true;
            created->payload_hydration = PayloadHydrationState::NotApplicable;
            created->visible = visible;
            created->locked = locked;
            created->local_transform = anchor_local;
        }
        return id;
    }

    NodeId upsert_skybox_background_node(Scene& scene, const SkyboxSHSnapshot& snapshot,
                                         const SkyboxShellOptions& options) {
        if (!skybox_snapshot_is_non_black(snapshot))
            return NULL_NODE;

        const SceneNode* anchor = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
        if (!anchor || anchor->type != NodeType::SPLAT || !anchor->model) {
            anchor = nullptr;
            for (const auto* node : scene.getNodes()) {
                if (node && node->type == NodeType::SPLAT && node->model &&
                    !is_skybox_background_node_name(node->name)) {
                    anchor = node;
                    break;
                }
            }
        }
        if (!anchor || !anchor->model)
            return NULL_NODE;

        const NodeId parent_id = anchor->parent_id;
        const SkyboxShellBounds bounds = compute_skybox_shell_bounds(anchor->model.get(), options, &snapshot);
        SkyboxShellOptions pinned_opts = options;
        pinned_opts.center = bounds.center;
        pinned_opts.radius = bounds.radius;
        pinned_opts.auto_center = false;

        auto shell = build_skybox_shell_splat_data(snapshot, anchor->model.get(), pinned_opts);
        if (!shell)
            return NULL_NODE;

        bool visible = true;
        bool locked = false;
        glm::mat4 transform = anchor->local_transform.get();

        if (const auto* existing = find_skybox_background_node(scene);
            existing && existing->type == NodeType::SPLAT) {
            visible = existing->visible;
            locked = existing->locked;
            transform = existing->local_transform.get();
            scene.removeNodeById(existing->id, false);
        }

        const NodeId bg_id = scene.addSplat(std::string(kSkysphereNodeName), std::move(shell), parent_id);
        if (bg_id != NULL_NODE) {
            scene.setNodeTransform(bg_id, transform);
            if (!visible)
                scene.setNodeVisibility(bg_id, false);
            if (locked)
                scene.setNodeLocked(std::string(kSkysphereNodeName), true);
        }
        return bg_id;
    }

} // namespace lfs::core
