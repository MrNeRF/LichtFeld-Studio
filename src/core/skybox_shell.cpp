/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/skybox_shell.hpp"
#include "core/scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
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
            return std::clamp(std::max(scale * 5.0f, kMinAutoRadius), kMinAutoRadius, kMaxAutoRadius);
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
                for (size_t i = 0; i < pts.size(); ++i)
                    buf[i] = glm::length(pts[i] - out_center);
                const float p995 = percentile(buf, 0.995);
                const float p999 = percentile(buf, 0.999);
                const float raw_radius = std::max({p995 * 2.5f, p999 * 1.35f,
                                                   std::max(ref->get_scene_scale(), 0.0f) * 5.0f, kMinAutoRadius});
                out_radius = std::clamp(raw_radius, kMinAutoRadius, kMaxAutoRadius);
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

    std::unique_ptr<SplatData> build_skybox_shell_splat_data(
        const SkyboxSHSnapshot& snapshot, const SplatData* reference_model, const SkyboxShellOptions& options) {
        if (!skybox_snapshot_is_non_black(snapshot))
            return nullptr;
        const auto mesh = build_unit_icosphere(options.subdivisions);
        const size_t n = mesh.vertices.size();
        if (n == 0)
            return nullptr;

        glm::vec3 center(0.0f);
        float radius = 0.0f;
        compute_reference_bounds(reference_model, options, center, radius);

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
            const glm::vec3 u = mesh.vertices[i];
            const glm::vec3 p = center + radius * u;
            means_vec[i * 3 + 0] = p.x;
            means_vec[i * 3 + 1] = p.y;
            means_vec[i * 3 + 2] = p.z;

            const auto rgb = eval_skybox_sh_rgb(snapshot, u.x, u.y, u.z);
            for (int c = 0; c < 3; ++c)
                sh0_vec[i * 3 + c] = (std::max(rgb[c], 0.0f) - kSkyboxShColorOffset) / kShC0;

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

    NodeId upsert_skybox_background_node(Scene& scene, const SkyboxSHSnapshot& snapshot,
                                         const SkyboxShellOptions& options) {
        if (!skybox_snapshot_is_non_black(snapshot))
            return NULL_NODE;

        const SceneNode* anchor = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
        if (!anchor || anchor->type != NodeType::SPLAT || !anchor->model) {
            anchor = nullptr;
            for (const auto* node : scene.getNodes()) {
                if (node && node->type == NodeType::SPLAT && node->model &&
                    node->name != kSkyboxBackgroundNodeName) {
                    anchor = node;
                    break;
                }
            }
        }
        if (!anchor || !anchor->model)
            return NULL_NODE;

        auto shell = build_skybox_shell_splat_data(snapshot, anchor->model.get(), options);
        if (!shell)
            return NULL_NODE;

        const NodeId parent_id = anchor->parent_id;
        bool visible = true;
        bool locked = false;
        glm::mat4 transform = anchor->local_transform.get();

        if (const auto* existing = scene.getNode(std::string(kSkyboxBackgroundNodeName));
            existing && existing->type == NodeType::SPLAT) {
            visible = existing->visible;
            locked = existing->locked;
            transform = existing->local_transform.get();
            scene.removeNodeById(existing->id, false);
        }

        const NodeId bg_id = scene.addSplat(std::string(kSkyboxBackgroundNodeName), std::move(shell), parent_id);
        if (bg_id != NULL_NODE) {
            scene.setNodeTransform(bg_id, transform);
            if (!visible)
                scene.setNodeVisibility(bg_id, false);
            if (locked)
                scene.setNodeLocked(std::string(kSkyboxBackgroundNodeName), true);
        }
        return bg_id;
    }

} // namespace lfs::core
