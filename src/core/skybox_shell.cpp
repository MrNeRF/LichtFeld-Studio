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
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace lfs::core {
    namespace {

        constexpr float kShC0 = 0.28209479177387814f;
        constexpr float kNonBlackRadianceThreshold = 1e-4f;
        constexpr float kMinAutoRadius = 25.0f;
        constexpr float kMaxAutoRadius = 15000.0f;
        constexpr size_t kMaxBoundsSamples = 65536;
        constexpr double kMaxLowParallaxRadius = 2500.0;

        constexpr int kAdaptiveBaseSide = 32;
        constexpr int kAdaptiveMaxSide = 512;
        constexpr size_t kAdaptiveLeafBudget = 140000;
        constexpr float kAdaptiveDetailThreshold = 0.004f;
        // Tangent sigmas in half-cell units. The leaves stay tight to keep their detail and let up
        // to 6 % through where cells meet (9 % at the cube corners). The base lattice behind them
        // is wide enough to be watertight by itself, also across level changes and cube seams.
        constexpr double kAdaptiveOverlap = 1.3;
        constexpr double kAdaptiveBackingOverlap = 2.1;
        // Splats blend by view depth, not by distance. The backing lattice sits far enough out to
        // sort behind every leaf it overlaps for fields of view up to about 100 degrees.
        constexpr double kAdaptiveBackingRadius = 1.25;
        constexpr double kAdaptiveNormalRatio = 0.02;
        // Three cells meet at a cube corner instead of four; a small cap closes that vertex.
        constexpr double kAdaptiveCornerCapScale = 0.6;
        constexpr float kAdaptiveSkyWeight = 1.25f;
        constexpr float kAdaptiveNadirWeight = 0.5f;
        constexpr float kAdaptiveSkyElevationSin = -0.17f;
        constexpr float kAdaptiveNadirElevationSin = -0.25f;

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

        [[nodiscard]] glm::vec3 compute_reference_center(const SplatData* ref, const SkyboxShellOptions& options) {
            glm::vec3 out_center(options.center[0], options.center[1], options.center[2]);
            if (!options.auto_center || !ref || ref->size() == 0 || !ref->means().is_valid())
                return out_center;

            const Tensor means_cpu = ref->means().device() == Device::CPU ? ref->means().contiguous()
                                                                          : ref->means().cpu().contiguous();
            const size_t n = static_cast<size_t>(means_cpu.shape()[0]);
            const float* ptr = means_cpu.ptr<float>();
            Tensor deleted_cpu;
            const bool* deleted_ptr = nullptr;
            if (ref->has_deleted_mask()) {
                deleted_cpu = ref->deleted().device() == Device::CPU ? ref->deleted().contiguous()
                                                                     : ref->deleted().cpu().contiguous();
                if (deleted_cpu.numel() >= n && deleted_cpu.dtype() == DataType::Bool)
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
            if (pts.empty())
                return out_center;

            std::vector<float> buf(pts.size());
            const size_t mid = pts.size() / 2;
            for (int axis = 0; axis < 3; ++axis) {
                for (size_t i = 0; i < pts.size(); ++i)
                    buf[i] = pts[i][axis];
                std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(mid), buf.end());
                out_center[axis] = buf[mid];
            }
            return out_center;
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

        namespace cube_math {
            struct Dir {
                float x, y, z;
            };
            struct Face {
                int f;
                float u, v;
            };
            struct Taps {
                int count = 0;
                int index[4]{};
                float weight[4]{};
                void add(const int i, const float w) noexcept {
                    if (w <= 0.0f)
                        return;
                    for (int j = 0; j < count; ++j) {
                        if (index[j] == i) {
                            weight[j] += w;
                            return;
                        }
                    }
                    index[count] = i;
                    weight[count++] = w;
                }
            };

            [[nodiscard]] Dir unit(const Dir d) noexcept {
                const float a = 1.0f / std::sqrt(std::max(1.0e-30f, d.x * d.x + d.y * d.y + d.z * d.z));
                return {a * d.x, a * d.y, a * d.z};
            }
            [[nodiscard]] Dir direction(const int f, const float s, const float t) noexcept {
                switch (f) {
                case 0: return {1.0f, -t, -s};
                case 1: return {-1.0f, -t, s};
                case 2: return {s, 1.0f, t};
                case 3: return {s, -1.0f, -t};
                case 4: return {s, -t, 1.0f};
                default: return {-s, -t, -1.0f};
                }
            }
            [[nodiscard]] float st(const int x, const int n) noexcept {
                return (2.0f * static_cast<float>(x) + 1.0f) / static_cast<float>(n) - 1.0f;
            }
            [[nodiscard]] Dir texel(const int i, const int n) noexcept {
                return unit(direction(i / (n * n), st(i % n, n), st((i / n) % n, n)));
            }
            [[nodiscard]] Face project_on(const Dir d, const int f) noexcept {
                float s = 0.0f, t = 0.0f, a = 0.0f;
                switch (f) {
                case 0:
                    s = -d.z;
                    t = -d.y;
                    a = d.x;
                    break;
                case 1:
                    s = d.z;
                    t = -d.y;
                    a = -d.x;
                    break;
                case 2:
                    s = d.x;
                    t = d.z;
                    a = d.y;
                    break;
                case 3:
                    s = d.x;
                    t = -d.z;
                    a = -d.y;
                    break;
                case 4:
                    s = d.x;
                    t = -d.y;
                    a = d.z;
                    break;
                default:
                    s = -d.x;
                    t = -d.y;
                    a = -d.z;
                    break;
                }
                const float k = 0.5f / std::max(1.0e-12f, a);
                return {f, 0.5f + k * s, 0.5f + k * t};
            }
            [[nodiscard]] Face project(const Dir d) noexcept {
                const float x = std::fabs(d.x), y = std::fabs(d.y), z = std::fabs(d.z);
                return project_on(d, x >= y && x >= z ? (d.x < 0.0f) : y >= z ? 2 + (d.y < 0.0f)
                                                                              : 4 + (d.z < 0.0f));
            }
            [[nodiscard]] int coord(const float u, const int n) noexcept {
                return u <= 0.0f ? 0 : (u >= 1.0f ? n - 1 : static_cast<int>(u * static_cast<float>(n)));
            }
            [[nodiscard]] int nearest(const Face p, const int n) noexcept {
                return (p.f * n + coord(p.v, n)) * n + coord(p.u, n);
            }
            [[nodiscard]] float solid_angle(const float s, const float t) noexcept {
                const float r = 1.0f + s * s + t * t;
                return 1.0f / (r * std::sqrt(r));
            }
            [[nodiscard]] Taps reduction(const int parent, const int n) noexcept {
                const int m = n / 2;
                const int x = 2 * (parent % m);
                const int y = 2 * (parent / m);
                Taps taps{};
                float sum = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int u = x + (j & 1);
                    const int v = y + (j >> 1);
                    const float w = solid_angle(st(u, n), st(v, n));
                    taps.add(v * n + u, w);
                    sum += w;
                }
                for (int j = 0; j < taps.count; ++j)
                    taps.weight[j] /= sum;
                return taps;
            }
        } // namespace cube_math

        struct SkyPyramid {
            int base = 0;
            // rgb[l][3 * ((face * n + y) * n + x)] with n = base << l.
            std::vector<std::vector<float>> rgb;

            [[nodiscard]] int side(const size_t level) const noexcept { return base << level; }
            [[nodiscard]] size_t finest() const noexcept { return rgb.size() - 1; }
        };

        [[nodiscard]] glm::dvec3 cube_direction(const int face, const double s, const double t) noexcept {
            const auto d = cube_math::direction(face, static_cast<float>(s), static_cast<float>(t));
            return glm::normalize(glm::dvec3(d.x, d.y, d.z));
        }

        // Resamples a residual sky onto a solid-angle-weighted cube mip pyramid for quadtree refinement.
        [[nodiscard]] std::optional<SkyPyramid> make_sky_pyramid(const SkyboxSHSnapshot& snapshot) {
            if (!snapshot.has_residual())
                return std::nullopt;

            const int source_side =
                static_cast<int>(std::bit_ceil(static_cast<unsigned>(std::max(snapshot.res_width / 4, 1))));
            const int max_side = std::clamp(source_side, 64, kAdaptiveMaxSide);
            SkyPyramid pyramid{.base = kAdaptiveBaseSide};
            for (int n = kAdaptiveBaseSide; n <= max_side; n *= 2)
                pyramid.rgb.emplace_back(18ull * n * n);

            auto& top = pyramid.rgb.back();
            for (int i = 0; i < 6 * max_side * max_side; ++i) {
                const auto d = cube_math::texel(i, max_side);
                const auto rgb = eval_skybox_sh_rgb(snapshot, d.x, d.y, d.z);
                std::copy(rgb.begin(), rgb.end(), top.begin() + 3 * static_cast<size_t>(i));
            }
            for (size_t l = pyramid.finest(); l-- > 0;) {
                const int n = pyramid.side(l);
                const int child_n = 2 * n;
                const auto& fine = pyramid.rgb[l + 1];
                auto& coarse = pyramid.rgb[l];
                for (int f = 0; f < 6; ++f) {
                    for (int cell = 0; cell < n * n; ++cell) {
                        const auto taps = cube_math::reduction(cell, child_n);
                        float* const out = coarse.data() + 3 * (static_cast<size_t>(f) * n * n + cell);
                        for (int j = 0; j < taps.count; ++j) {
                            const float* const in =
                                fine.data() + 3 * (static_cast<size_t>(f) * child_n * child_n + taps.index[j]);
                            for (int c = 0; c < 3; ++c)
                                out[c] += taps.weight[j] * in[c];
                        }
                    }
                }
            }
            return pyramid;
        }

        struct ShellSplat {
            glm::dvec3 direction{0.0};
            glm::dvec3 axis1{0.0};
            double extent1 = 0.0; // tangent half-extents on the unit sphere
            double extent2 = 0.0;
            bool backing = false;
            std::array<float, 3> rgb{};
        };

        // Detail-adaptive cube quadtree over the sky pyramid. Leaves differ by at most one level
        // from every edge and corner neighbor, also across cube seams.
        class ShellQuadtree {
        public:
            ShellQuadtree(const SkyPyramid& pyramid, const glm::vec3& up, const float min_elevation_sin)
                : pyramid_(pyramid),
                  up_(up),
                  min_elevation_sin_(min_elevation_sin),
                  leaves_(6ull * pyramid.base * pyramid.base) {
                const size_t finest = pyramid_.finest();
                split_.resize(finest);
                detail_.resize(finest);
                for (size_t l = 0; l < finest; ++l) {
                    const size_t cells = 6ull * pyramid_.side(l) * pyramid_.side(l);
                    split_[l].assign(cells, 0);
                    detail_[l].assign(cells, 0.0f);
                }
                compute_detail();
            }

            void refine(const size_t leaf_budget) {
                for (int i = 0; !split_.empty() && i < 6 * pyramid_.base * pyramid_.base; ++i)
                    enqueue(0, i);
                while (!queue_.empty() && leaves_ < leaf_budget) {
                    const auto [priority, level_key, cell_key] = queue_.top();
                    queue_.pop();
                    const size_t l = static_cast<size_t>(-level_key);
                    const int cell = -cell_key;
                    if (split_[l][cell])
                        continue;
                    split_node(l, cell);
                    // A level change next to detail would let the coarser neighbor bleed over it,
                    // so the ring around each detailed cell is refined with it.
                    const int n = pyramid_.side(l);
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int m = neighbor(n, cell, dx, dy);
                            if (m >= 0 && m != cell && !split_[l][m] && !below_cutoff(l, m))
                                split_node(l, m);
                        }
                    }
                }
            }

            [[nodiscard]] std::vector<ShellSplat> splats() const {
                std::vector<ShellSplat> out;
                out.reserve(leaves_ + 6ull * pyramid_.base * pyramid_.base + 8);
                for (size_t l = 0; l <= pyramid_.finest(); ++l) {
                    const int n = pyramid_.side(l);
                    for (int cell = 0; cell < 6 * n * n; ++cell) {
                        if (below_cutoff(l, cell))
                            continue;
                        if (is_leaf(l, cell))
                            out.push_back(leaf_splat(l, cell));
                    }
                }
                const int base = pyramid_.side(0);
                for (int cell = 0; cell < 6 * base * base; ++cell) {
                    if (below_cutoff(0, cell))
                        continue;
                    out.push_back(leaf_splat(0, cell));
                    out.back().backing = true;
                }
                append_corner_caps(out);
                return out;
            }

        private:
            using QueueEntry = std::tuple<float, int, int>;

            [[nodiscard]] static int neighbor(const int n, const int cell, const int dx, const int dy) noexcept {
                const int f = cell / (n * n), y = (cell / n) % n, x = cell % n;
                const int nx = x + dx, ny = y + dy;
                const bool out_x = nx < 0 || nx >= n, out_y = ny < 0 || ny >= n;
                if (!out_x && !out_y)
                    return (f * n + ny) * n + nx;
                if (out_x && out_y)
                    return -1; // Three faces meet at a cube corner: no diagonal neighbor exists.
                return cube_math::nearest(cube_math::project(cube_math::direction(f, cube_math::st(nx, n), cube_math::st(ny, n))), n);
            }

            [[nodiscard]] static int parent(const int n, const int cell) noexcept {
                const int f = cell / (n * n), y = (cell / n) % n, x = cell % n, m = n / 2;
                return (f * m + y / 2) * m + x / 2;
            }

            [[nodiscard]] static int child(const int n, const int cell, const int j) noexcept {
                const int f = cell / (n * n), y = (cell / n) % n, x = cell % n, m = 2 * n;
                return (f * m + 2 * y + (j >> 1)) * m + 2 * x + (j & 1);
            }

            [[nodiscard]] bool exists(const size_t l, const int cell) const noexcept {
                return l == 0 || split_[l - 1][parent(pyramid_.side(l), cell)];
            }

            [[nodiscard]] bool is_leaf(const size_t l, const int cell) const noexcept {
                return exists(l, cell) && (l == pyramid_.finest() || !split_[l][cell]);
            }

            [[nodiscard]] bool below_cutoff(const size_t l, const int cell) const noexcept {
                if (min_elevation_sin_ <= -1.0f)
                    return false;
                const int n = pyramid_.side(l);
                const int f = cell / (n * n), y = (cell / n) % n, x = cell % n;
                const double h = 1.0 / n, sc = (2 * x + 1) * h - 1.0, tc = (2 * y + 1) * h - 1.0;
                const glm::dvec3 up(up_);
                double highest = glm::dot(cube_direction(f, sc, tc), up);
                for (int j = 0; j < 4; ++j)
                    highest = std::max(highest, glm::dot(cube_direction(f, sc + ((j & 1) ? h : -h),
                                                                        tc + ((j >> 1) ? h : -h)),
                                                         up));
                return highest < min_elevation_sin_;
            }

            // Largest displayed color step between a node and anything it averages.
            void compute_detail() {
                for (size_t l = pyramid_.finest(); l-- > 0;) {
                    const int n = pyramid_.side(l);
                    const auto& own = pyramid_.rgb[l];
                    const auto& fine = pyramid_.rgb[l + 1];
                    for (int cell = 0; cell < 6 * n * n; ++cell) {
                        float detail = 0.0f;
                        for (int j = 0; j < 4; ++j) {
                            const int c = child(n, cell, j);
                            for (int ch = 0; ch < 3; ++ch)
                                detail = std::max(detail, std::abs(std::clamp(own[3 * cell + ch], 0.0f, 1.0f) -
                                                                   std::clamp(fine[3 * c + ch], 0.0f, 1.0f)));
                            if (l + 1 < pyramid_.finest())
                                detail = std::max(detail, detail_[l + 1][c]);
                        }
                        detail_[l][cell] = std::isfinite(detail) ? detail : 0.0f;
                    }
                }
            }

            void enqueue(const size_t l, const int cell) {
                const float detail = detail_[l][cell];
                if (detail < kAdaptiveDetailThreshold || below_cutoff(l, cell))
                    return;
                const int n = pyramid_.side(l);
                const int f = cell / (n * n), y = (cell / n) % n, x = cell % n;
                const float s = cube_math::st(x, n), t = cube_math::st(y, n);
                const float elevation = static_cast<float>(glm::dot(cube_direction(f, s, t), glm::dvec3(up_)));
                const float weight = elevation >= kAdaptiveSkyElevationSin
                                         ? kAdaptiveSkyWeight
                                         : (elevation < kAdaptiveNadirElevationSin ? kAdaptiveNadirWeight : 1.0f);
                const float area = cube_math::solid_angle(s, t) * 4.0f / (static_cast<float>(n) * static_cast<float>(n));
                // Negated keys make the max-heap pop equal priorities coarse-first in index order.
                queue_.emplace(detail * weight * area, -static_cast<int>(l), -cell);
            }

            void split_node(const size_t l, const int cell) {
                assert(exists(l, cell) && !split_[l][cell]);
                split_[l][cell] = 1;
                leaves_ += 3;
                const int n = pyramid_.side(l);
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (const int m = neighbor(n, cell, dx, dy); m >= 0 && m != cell)
                            ensure_exists(l, m);
                    }
                }
                if (l + 1 < pyramid_.finest()) {
                    for (int j = 0; j < 4; ++j)
                        enqueue(l + 1, child(n, cell, j));
                }
            }

            void ensure_exists(const size_t l, const int cell) {
                if (l == 0)
                    return;
                const int p = parent(pyramid_.side(l), cell);
                if (split_[l - 1][p])
                    return;
                ensure_exists(l - 1, p);
                split_node(l - 1, p);
            }

            [[nodiscard]] ShellSplat leaf_splat(const size_t l, const int cell) const {
                const int n = pyramid_.side(l);
                const int f = cell / (n * n), y = (cell / n) % n, x = cell % n;
                const double h = 1.0 / n, sc = (2 * x + 1) * h - 1.0, tc = (2 * y + 1) * h - 1.0;
                const glm::dvec3 u = cube_direction(f, sc, tc);
                glm::dvec3 vs = 0.5 * (cube_direction(f, sc + h, tc) - cube_direction(f, sc - h, tc));
                glm::dvec3 vt = 0.5 * (cube_direction(f, sc, tc + h) - cube_direction(f, sc, tc - h));
                vs -= glm::dot(vs, u) * u;
                vt -= glm::dot(vt, u) * u;

                // The cell is the parallelogram +-vs +-vt. Its covariance vs vs^T + vt vt^T, taken in
                // the tangent basis (b1, b2), gives the ellipse axes even where the cell is skewed.
                const glm::dvec3 b1 = glm::normalize(vs);
                const glm::dvec3 b2 = glm::cross(u, b1);
                const double sx = glm::length(vs), tx = glm::dot(vt, b1), ty = glm::dot(vt, b2);
                const double a = sx * sx + tx * tx, b = tx * ty, c = ty * ty;
                const double mean = 0.5 * (a + c), spread = std::hypot(0.5 * (a - c), b);
                const double angle = 0.5 * std::atan2(2.0 * b, a - c);

                ShellSplat splat;
                splat.direction = u;
                splat.axis1 = std::cos(angle) * b1 + std::sin(angle) * b2;
                splat.extent1 = std::sqrt(mean + spread);
                splat.extent2 = std::sqrt(std::max(mean - spread, 0.0));
                const float* const rgb = pyramid_.rgb[l].data() + 3 * static_cast<size_t>(cell);
                splat.rgb = {rgb[0], rgb[1], rgb[2]};
                return splat;
            }

            void append_corner_caps(std::vector<ShellSplat>& out) const {
                for (int corner = 0; corner < 8; ++corner) {
                    const cube_math::Dir d{(corner & 1) ? 1.0f : -1.0f, (corner & 2) ? 1.0f : -1.0f, (corner & 4) ? 1.0f : -1.0f};
                    const glm::dvec3 u = glm::normalize(glm::dvec3(d.x, d.y, d.z));
                    if (glm::dot(u, glm::dvec3(up_)) < min_elevation_sin_)
                        continue;
                    ShellSplat cap;
                    for (int axis = 0; axis < 3; ++axis) {
                        const float along = axis == 0 ? d.x : (axis == 1 ? d.y : d.z);
                        const int cell = cube_math::nearest(cube_math::project_on(d, axis * 2 + (along < 0.0f)), pyramid_.side(0));
                        const ShellSplat base = leaf_splat(0, cell);
                        for (int c = 0; c < 3; ++c)
                            cap.rgb[c] += base.rgb[c] / 3.0f;
                        cap.extent1 = cap.extent2 = kAdaptiveCornerCapScale * base.extent2;
                    }
                    cap.backing = true;
                    cap.direction = u;
                    cap.axis1 = glm::normalize(glm::cross(u, glm::dvec3(0.0, 0.0, 1.0)));
                    out.push_back(cap);
                }
            }

            const SkyPyramid& pyramid_;
            glm::vec3 up_;
            float min_elevation_sin_;
            size_t leaves_;
            std::vector<std::vector<uint8_t>> split_;
            std::vector<std::vector<float>> detail_;
            std::priority_queue<QueueEntry> queue_;
        };

        // Algebraic least-squares sphere fit in centroid-shifted coordinates q = p - mean_pt:
        //   2 * d . q + w = |q|^2, where d = center - mean_pt and w = R^2 - |d|^2.
        // Recovers the exact center for both full geodesic spheres and upper hemispheres.
        [[nodiscard]] std::optional<glm::dvec3> fit_sphere_center(const std::vector<glm::dvec3>& pts) {
            glm::dvec3 mean_pt(0.0);
            for (const auto& p : pts)
                mean_pt += p;
            mean_pt /= static_cast<double>(pts.size());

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

            const double r2 = x[3] + x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
            if (!std::isfinite(r2) || r2 <= 1e-6)
                return std::nullopt;
            return mean_pt + glm::dvec3(x[0], x[1], x[2]);
        }

        // Robust foreground reach from `center`: every ordinary row plus its 3-sigma footprint,
        // with isolated floaters limited by the same tail margin as the reference bounds.
        [[nodiscard]] std::optional<double> foreground_reach(const SplatData* reference_model, const glm::vec3& center) {
            if (!reference_model || !reference_model->size())
                return 0.0;
            const auto means = reference_model->means().cpu().contiguous();
            const auto scales = reference_model->scaling_raw().cpu().contiguous();
            if (reference_model->has_deleted_mask()) {
                const auto& del = reference_model->deleted();
                if (!del.is_valid() || del.dtype() != DataType::Bool || del.ndim() != 1 ||
                    static_cast<size_t>(del.numel()) != static_cast<size_t>(reference_model->size())) {
                    LOG_WARN("Cannot export sky shell with an invalid deletion mask");
                    return std::nullopt;
                }
            }
            std::vector<double> reaches;
            reaches.reserve(reference_model->size());
            const auto deleted = reference_model->has_deleted_mask() ? reference_model->deleted().cpu().contiguous() : Tensor{};
            for (size_t i = 0; i < size_t(reference_model->size()); ++i) {
                if (deleted.is_valid() && deleted.ptr<bool>()[i])
                    continue;
                const float* p = means.ptr<float>() + 3 * i;
                const float* s = scales.ptr<float>() + 3 * i;
                if (!std::isfinite(s[0]) || !std::isfinite(s[1]) || !std::isfinite(s[2]))
                    continue;
                const double sigma = std::exp(double(std::max({s[0], s[1], s[2]})));
                const double reach = std::hypot(double(p[0]) - center.x, double(p[1]) - center.y,
                                                double(p[2]) - center.z) +
                                     3. * sigma;
                if (std::isfinite(reach))
                    reaches.push_back(reach);
            }
            if (reaches.empty())
                return 0.0;
            const double maximum = *std::max_element(reaches.begin(), reaches.end());
            const auto tail = reaches.begin() + static_cast<std::ptrdiff_t>(.999 * (reaches.size() - 1));
            std::nth_element(reaches.begin(), tail, reaches.end());
            return std::min(maximum, 1.35 * *tail);
        }

        // Shell radius outside every camera and the foreground reach. `normal_reach` is the radial
        // 1-sigma thickness of the shell splats as a fraction of the radius. An automatic radius
        // also moves far enough from the capture path to keep the sky's parallax low, and stays
        // within kMaxAutoRadius so one misregistered camera cannot push the sky past the far plane.
        [[nodiscard]] std::optional<float> shell_radius(const SkyboxShellOptions& options, const double extent,
                                                        const double normal_reach) {
            if (!(3. * normal_reach < 1.) || !std::isfinite(extent) || !std::isfinite(options.radius) ||
                !std::isfinite(options.camera_extent) || options.camera_extent < 0.f ||
                !std::isfinite(options.min_auto_radius))
                return std::nullopt;
            const double margin = 1.1 / (1. - 3. * normal_reach);
            const double auto_radius = std::clamp(margin * std::max(extent, double(options.camera_extent)),
                                                  double(kMinAutoRadius), double(kMaxAutoRadius));
            float radius = std::max({options.radius, options.min_auto_radius, float(auto_radius)});
            if (!(options.radius > 0.f)) {
                // Keep low-parallax sky push bounded by kMaxLowParallaxRadius while preserving the
                // 1.35 * extent clearance up to kMaxAutoRadius so the 0.82 R contraction trigger
                // stays outside ordinary far geometry on large scenes.
                const double low_parallax = std::min(20. * double(options.camera_extent), kMaxLowParallaxRadius);
                const double fg_clearance = std::clamp(1.35 * extent, double(kMinAutoRadius), double(kMaxAutoRadius));
                radius = std::max({radius, float(low_parallax), float(fg_clearance)});
            }
            if (!std::isfinite(radius) || radius <= 0.f)
                return std::nullopt;
            return radius;
        }

        [[nodiscard]] std::unique_ptr<SplatData> make_shell_splat_data(
            const std::vector<float>& means, const std::vector<float>& sh0, const std::vector<float>& scaling,
            const std::vector<float>& rotation, const float raw_opacity, const float radius,
            const SplatData* reference_model, const SkyboxShellOptions& options) {
            const size_t n = means.size() / 3;
            const int sh_degree = std::clamp(reference_model ? reference_model->get_max_sh_degree() : options.max_sh_degree,
                                             0, kSkyboxShMaxDegree);
            const size_t sh_rest_coeffs = sh_degree > 0 ? static_cast<size_t>((sh_degree + 1) * (sh_degree + 1) - 1) : 0;
            return std::make_unique<SplatData>(
                sh_degree,
                Tensor::from_vector(means, TensorShape({n, 3}), options.device),
                Tensor::from_vector(sh0, TensorShape({n, 1, 3}), options.device),
                Tensor::zeros(TensorShape({n, sh_rest_coeffs, 3}), options.device),
                Tensor::from_vector(scaling, TensorShape({n, 3}), options.device),
                Tensor::from_vector(rotation, TensorShape({n, 4}), options.device),
                Tensor::full(TensorShape({n, 1}), raw_opacity, options.device),
                reference_model ? reference_model->get_scene_scale() : radius,
                SplatData::ShNLayout::Canonical);
        }

        [[nodiscard]] std::unique_ptr<SplatData> build_adaptive_shell(
            const SkyPyramid& pyramid, const SkyboxSHSnapshot& snapshot, const SplatData* reference_model,
            const SkyboxShellOptions& options, const glm::vec3& center, const double extent) {
            ShellQuadtree tree(pyramid, normalized_up_axis(snapshot.up_axis), options.min_elevation_sin);
            tree.refine(kAdaptiveLeafBudget);
            const auto splats = tree.splats();
            if (splats.empty())
                return nullptr;

            double widest = 0.0;
            for (const auto& splat : splats)
                widest = std::max(widest, splat.extent2);
            const auto radius = shell_radius(options, extent, kAdaptiveNormalRatio * kAdaptiveOverlap * widest);
            if (!radius)
                return nullptr;

            const size_t n = splats.size();
            std::vector<float> means(n * 3), sh0(n * 3), scaling(n * 3), rotation(n * 4);
            for (size_t i = 0; i < n; ++i) {
                const auto& splat = splats[i];
                const double r = *radius * (splat.backing ? kAdaptiveBackingRadius : 1.0);
                const double overlap = splat.backing ? kAdaptiveBackingOverlap : kAdaptiveOverlap;
                const glm::dvec3 p = glm::dvec3(center) + r * splat.direction;
                const double sigma1 = std::max(overlap * r * splat.extent1, 1e-4);
                const double sigma2 = std::max(overlap * r * splat.extent2, 1e-4);
                const double sigma_n = std::max(kAdaptiveNormalRatio * std::min(sigma1, sigma2), 1e-5);
                const glm::dvec3 axis2 = glm::cross(splat.direction, splat.axis1);
                const glm::quat q = glm::normalize(glm::quat_cast(
                    glm::mat3(glm::vec3(splat.axis1), glm::vec3(axis2), glm::vec3(splat.direction))));
                for (int c = 0; c < 3; ++c) {
                    means[i * 3 + c] = static_cast<float>(p[c]);
                    const float cv = (std::isfinite(splat.rgb[c]) && splat.rgb[c] > 0.0f) ? splat.rgb[c] : 0.0f;
                    sh0[i * 3 + c] = (cv - kSkyboxShColorOffset) / kShC0;
                }
                scaling[i * 3 + 0] = static_cast<float>(std::log(sigma1));
                scaling[i * 3 + 1] = static_cast<float>(std::log(sigma2));
                scaling[i * 3 + 2] = static_cast<float>(std::log(sigma_n));
                rotation[i * 4 + 0] = q.w;
                rotation[i * 4 + 1] = q.x;
                rotation[i * 4 + 2] = q.y;
                rotation[i * 4 + 3] = q.z;
            }
            const float clamped_op = std::clamp(options.opacity, 1e-4f, 1.0f - 1e-4f);
            return make_shell_splat_data(means, sh0, scaling, rotation, std::log(clamped_op / (1.0f - clamped_op)),
                                         *radius, reference_model, options);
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
        const glm::vec3 center = compute_reference_center(reference_model, options);
        if (!std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z))
            return {};
        const auto extent = foreground_reach(reference_model, center);
        if (!extent)
            return {};
        const bool adaptive = options.adaptive && options.subdivisions > 4 && snapshot && snapshot->has_residual();
        double normal_reach = 0.0;
        if (adaptive) {
            normal_reach = kAdaptiveNormalRatio * kAdaptiveOverlap / static_cast<double>(kAdaptiveBaseSide);
        } else {
            const int eff_subdiv = (snapshot && snapshot->has_residual() && options.subdivisions == 5)
                                       ? 6
                                       : options.subdivisions;
            constexpr double kUnitIcosahedronEdge = 1.0514622242382672;
            const double est_edge = kUnitIcosahedronEdge / static_cast<double>(1 << std::clamp(eff_subdiv, 0, 7));
            normal_reach = std::clamp(options.normal_thickness, .001f, 1.f) *
                           std::max(options.overlap_scale, .25f) * est_edge;
        }
        const auto fitted_radius = shell_radius(options, *extent, normal_reach);
        if (!fitted_radius)
            return {};
        return SkyboxShellBounds{
            .center = {center.x, center.y, center.z},
            .radius = *fitted_radius,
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
        for (size_t i = 0; i < n; i += stride) {
            if (deleted_ptr && deleted_ptr[i])
                continue;
            const glm::dvec3 p(ptr[i * 3 + 0], ptr[i * 3 + 1], ptr[i * 3 + 2]);
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
                pts.push_back(p);
        }
        if (pts.size() < 12)
            return std::nullopt;

        auto center = fit_sphere_center(pts);
        if (!center)
            return std::nullopt;

        std::vector<double> dists(pts.size());
        const auto lower_quartile_distance = [&] {
            for (size_t i = 0; i < pts.size(); ++i)
                dists[i] = glm::length(pts[i] - *center);
            std::vector<double> sorted = dists;
            const auto quartile = sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 4);
            std::nth_element(sorted.begin(), quartile, sorted.end());
            return *quartile;
        };
        // An adaptive shell keeps its base lattice on a second, wider sphere, which biases the fit
        // wherever the inner sphere is refined unevenly. The inner sphere holds at least half of
        // the rows, so the fit is repeated on the rows around the lower-quartile radius.
        double radius = lower_quartile_distance();
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<glm::dvec3> inner;
            inner.reserve(pts.size());
            for (size_t i = 0; i < pts.size(); ++i)
                if (std::abs(dists[i] - radius) <= 0.1 * radius)
                    inner.push_back(pts[i]);
            if (inner.size() == pts.size())
                break;
            if (inner.size() < 12)
                return std::nullopt;
            center = fit_sphere_center(inner);
            if (!center)
                return std::nullopt;
            radius = lower_quartile_distance();
        }
        if (!std::isfinite(radius) || radius <= 1e-3)
            return std::nullopt;

        // Verify the points actually lie on a spherical shell (rejects arbitrary non-spherical splats).
        std::vector<double> rel_errs(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) {
            rel_errs[i] = std::min(std::abs(dists[i] - radius),
                                   std::abs(dists[i] / kAdaptiveBackingRadius - radius)) /
                          radius;
        }
        const size_t q90 = static_cast<size_t>(std::floor(0.90 * static_cast<double>(rel_errs.size() - 1)));
        std::nth_element(rel_errs.begin(), rel_errs.begin() + static_cast<std::ptrdiff_t>(q90), rel_errs.end());
        if (rel_errs[q90] > 0.02)
            return std::nullopt;

        return SkyboxShellBounds{
            .center = {static_cast<float>(center->x), static_cast<float>(center->y), static_cast<float>(center->z)},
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
        const auto pyramid = options.adaptive && options.subdivisions > 4 ? make_sky_pyramid(snapshot) : std::nullopt;
        const bool has_res = snapshot.has_residual();
        const int eff_subdiv = (has_res && options.subdivisions == 5) ? 6 : options.subdivisions;
        const auto mesh = pyramid ? IcosphereMesh{} : build_unit_icosphere(eff_subdiv);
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
        if (n == 0 && !pyramid)
            return nullptr;

        // The camera volume is a hard bound. Estimate foreground reach
        // robustly so isolated floaters cannot ruin shell precision.
        const glm::vec3 center = compute_reference_center(reference_model, options);
        if (!std::isfinite(options.camera_extent) || options.camera_extent < 0.f || !std::isfinite(options.min_auto_radius) ||
            !std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z))
            return nullptr;
        const auto extent = foreground_reach(reference_model, center);
        if (!extent)
            return nullptr;
        if (pyramid)
            return build_adaptive_shell(*pyramid, snapshot, reference_model, options, center, *extent);

        const double k = std::clamp(options.normal_thickness, .001f, 1.f) *
                         std::max(options.overlap_scale, .25f) * mesh.mean_edge_length;
        const auto fitted_radius = shell_radius(options, *extent, k);
        if (!fitted_radius)
            return nullptr;
        const float radius = *fitted_radius;

        const float sigma_t = std::max(std::max(options.overlap_scale, 0.25f) * radius * mesh.mean_edge_length, 1e-4f);
        const float sigma_n = std::max(std::clamp(options.normal_thickness, 1e-3f, 1.0f) * sigma_t, 1e-5f);
        if (!std::isfinite(sigma_t) || !std::isfinite(sigma_n) || radius <= 3.f * sigma_n)
            return nullptr;
        const float log_st = std::log(sigma_t);
        const float log_sn = std::log(sigma_n);
        const float clamped_op = std::clamp(options.opacity, 1e-4f, 1.0f - 1e-4f);
        const float raw_opacity = std::log(clamped_op / (1.0f - clamped_op));

        std::vector<float> means_vec(n * 3), sh0_vec(n * 3), scaling_vec(n * 3), rotation_vec(n * 4);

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

        return make_shell_splat_data(means_vec, sh0_vec, scaling_vec, rotation_vec, raw_opacity, radius,
                                     reference_model, options);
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
