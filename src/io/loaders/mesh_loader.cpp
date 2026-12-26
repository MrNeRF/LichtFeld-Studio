/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh_loader.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/logger.hpp"
#include "core/mesh_data.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "formats/ply.hpp"
#include "formats/spz.hpp"
#include "io/error.hpp"
#include "io/mesh/texture_loader.hpp"
#include <algorithm>
#include <array>
#include <assimp/Importer.hpp>
#include <assimp/ProgressHandler.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <future>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace lfs::io {

    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Material;
    using lfs::core::MeshData;
    using lfs::core::Tensor;

    constexpr std::array MESH_EXTENSIONS = {".obj", ".fbx", ".gltf", ".glb", ".stl", ".dae", ".3ds", ".mesh", ".ply"};

    namespace {

        Material extract_material(const aiMaterial* ai_mat) {
            Material mat;

            aiColor4D color;
            if (ai_mat->Get(AI_MATKEY_BASE_COLOR, color) == AI_SUCCESS ||
                ai_mat->Get(AI_MATKEY_COLOR_DIFFUSE, color) == AI_SUCCESS) {
                mat.base_color = {color.r, color.g, color.b, color.a};
            }

            ai_mat->Get("$mat.gltf.alphaCutoff", 0, 0, mat.alpha_cutoff);
            if (!std::isfinite(mat.alpha_cutoff)) {
                mat.alpha_cutoff = 0.5f;
            }
            mat.alpha_cutoff = std::clamp(mat.alpha_cutoff, 0.0f, 1.0f);

            aiString alpha_mode;
            if (ai_mat->Get("$mat.gltf.alphaMode", 0, 0, alpha_mode) == AI_SUCCESS) {
                const std::string_view mode = alpha_mode.C_Str();
                if (mode == "MASK") {
                    mat.alpha_mode = lfs::core::AlphaMode::Mask;
                } else if (mode == "BLEND") {
                    mat.alpha_mode = lfs::core::AlphaMode::Blend;
                }
            }

            aiColor3D emissive;
            if (ai_mat->Get(AI_MATKEY_COLOR_EMISSIVE, emissive) == AI_SUCCESS) {
                aiString emissive_tex_path;
                bool has_emissive_tex = ai_mat->GetTexture(aiTextureType_EMISSIVE, 0, &emissive_tex_path) == AI_SUCCESS;
                if (!has_emissive_tex) {
                    mat.emissive = {emissive.r, emissive.g, emissive.b};
                }
            }

            ai_mat->Get(AI_MATKEY_METALLIC_FACTOR, mat.metallic);
            ai_mat->Get(AI_MATKEY_ROUGHNESS_FACTOR, mat.roughness);

            int two_sided = 0;
            if (ai_mat->Get(AI_MATKEY_TWOSIDED, two_sided) == AI_SUCCESS) {
                mat.double_sided = (two_sided != 0);
            }

            aiString ai_name;
            if (ai_mat->Get(AI_MATKEY_NAME, ai_name) == AI_SUCCESS) {
                mat.name = ai_name.C_Str();
            }

            aiString tex_path;
            if (ai_mat->GetTexture(aiTextureType_BASE_COLOR, 0, &tex_path) == AI_SUCCESS ||
                ai_mat->GetTexture(aiTextureType_DIFFUSE, 0, &tex_path) == AI_SUCCESS) {
                mat.albedo_tex_path = tex_path.C_Str();
            }

            if (ai_mat->GetTexture(aiTextureType_NORMALS, 0, &tex_path) == AI_SUCCESS) {
                mat.normal_tex_path = tex_path.C_Str();
            }

            if (ai_mat->GetTexture(aiTextureType_UNKNOWN, 0, &tex_path) == AI_SUCCESS ||
                ai_mat->GetTexture(aiTextureType_METALNESS, 0, &tex_path) == AI_SUCCESS) {
                mat.metallic_roughness_tex_path = tex_path.C_Str();
            }

            return mat;
        }

        // glTF defines COLOR_0 as linear; other formats store vertex colors as display values.
        bool vertex_colors_are_srgb(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            return ext != ".gltf" && ext != ".glb";
        }

        MeshData convert_ai_mesh(const aiMesh* ai_mesh, const bool geometry_only, const bool srgb_colors,
                                 const aiMatrix4x4& transform) {
            assert(ai_mesh);
            const int nv = static_cast<int>(ai_mesh->mNumVertices);
            assert(nv > 0);

            const bool transform_positions = transform != aiMatrix4x4();
            const aiMatrix3x3 linear(transform);
            const bool transform_directions = linear != aiMatrix3x3();
            const float determinant = linear.Determinant();
            const bool mirrored = determinant < 0.0f;
            const bool singular = determinant == 0.0f;
            aiMatrix3x3 normal_transform;
            if (!singular) {
                normal_transform = aiMatrix3x3(linear).Inverse().Transpose();
            } else {
                // Cofactor columns transform oriented areas even when no inverse exists.
                const aiVector3D x(linear.a1, linear.b1, linear.c1);
                const aiVector3D y(linear.a2, linear.b2, linear.c2);
                const aiVector3D z(linear.a3, linear.b3, linear.c3);
                const auto cx = y ^ z;
                const auto cy = z ^ x;
                const auto cz = x ^ y;
                normal_transform = aiMatrix3x3(cx.x, cy.x, cz.x,
                                               cx.y, cy.y, cz.y,
                                               cx.z, cy.z, cz.z);
            }

            auto vertices = Tensor::empty({static_cast<size_t>(nv), size_t{3}}, Device::CPU, DataType::Float32);
            auto vacc = vertices.accessor<float, 2>();
            for (int i = 0; i < nv; ++i) {
                const auto v = transform_positions ? transform * ai_mesh->mVertices[i] : ai_mesh->mVertices[i];
                vacc(i, 0) = v.x;
                vacc(i, 1) = v.y;
                vacc(i, 2) = v.z;
            }

            const int nf = static_cast<int>(ai_mesh->mNumFaces);
            int tri_count = 0;
            for (int i = 0; i < nf; ++i) {
                const auto& face = ai_mesh->mFaces[i];
                if (face.mNumIndices == 3 &&
                    face.mIndices[0] < ai_mesh->mNumVertices &&
                    face.mIndices[1] < ai_mesh->mNumVertices &&
                    face.mIndices[2] < ai_mesh->mNumVertices) {
                    ++tri_count;
                }
            }
            if (tri_count < nf) {
                LOG_WARN("Mesh has {} non-triangle or out-of-bounds faces (skipped), {} triangles kept",
                         nf - tri_count, tri_count);
            }

            auto indices = Tensor::empty({static_cast<size_t>(tri_count), size_t{3}}, Device::CPU, DataType::Int32);
            auto iacc = indices.accessor<int32_t, 2>();
            int ti = 0;
            for (int i = 0; i < nf; ++i) {
                const auto& face = ai_mesh->mFaces[i];
                if (face.mNumIndices != 3 ||
                    face.mIndices[0] >= ai_mesh->mNumVertices ||
                    face.mIndices[1] >= ai_mesh->mNumVertices ||
                    face.mIndices[2] >= ai_mesh->mNumVertices)
                    continue;
                iacc(ti, 0) = static_cast<int32_t>(face.mIndices[0]);
                iacc(ti, 1) = static_cast<int32_t>(face.mIndices[mirrored ? 2 : 1]);
                iacc(ti, 2) = static_cast<int32_t>(face.mIndices[mirrored ? 1 : 2]);
                ++ti;
            }
            assert(ti == tri_count);

            MeshData mesh(std::move(vertices), std::move(indices));

            // Only build geometric fallbacks if a singular transform erases a normal.
            std::vector<aiVector3D> geometric_normals;
            const auto geometric_normal = [&](const int vertex) {
                if (geometric_normals.empty()) {
                    geometric_normals.resize(nv);
                    for (int face = 0; face < tri_count; ++face) {
                        const auto a = iacc(face, 0);
                        const auto b = iacc(face, 1);
                        const auto c = iacc(face, 2);
                        const aiVector3D p(vacc(a, 0), vacc(a, 1), vacc(a, 2));
                        const aiVector3D q(vacc(b, 0), vacc(b, 1), vacc(b, 2));
                        const aiVector3D r(vacc(c, 0), vacc(c, 1), vacc(c, 2));
                        const auto normal = (q - p) ^ (r - p);
                        for (const auto index : {a, b, c}) {
                            if (geometric_normals[index].SquareLength() == 0.0f)
                                geometric_normals[index] = normal;
                        }
                    }
                }
                return geometric_normals[vertex];
            };

            if (!geometry_only && ai_mesh->HasNormals()) {
                mesh.normals = Tensor::empty({static_cast<size_t>(nv), size_t{3}}, Device::CPU, DataType::Float32);
                auto nacc = mesh.normals.accessor<float, 2>();
                for (int i = 0; i < nv; ++i) {
                    auto n = transform_directions ? normal_transform * ai_mesh->mNormals[i] : ai_mesh->mNormals[i];
                    if (singular && n.SquareLength() == 0.0f) {
                        n = geometric_normal(i);
                        if (n.SquareLength() == 0.0f)
                            n = ai_mesh->mNormals[i];
                    }
                    if (transform_directions)
                        n.NormalizeSafe();
                    nacc(i, 0) = n.x;
                    nacc(i, 1) = n.y;
                    nacc(i, 2) = n.z;
                }
            }

            if (!geometry_only && ai_mesh->HasTangentsAndBitangents() && mesh.normals.is_valid()) {
                mesh.tangents = Tensor::empty({static_cast<size_t>(nv), size_t{4}}, Device::CPU, DataType::Float32);
                auto tacc = mesh.tangents.accessor<float, 2>();
                const auto* normals = mesh.normals.ptr<float>();
                for (int i = 0; i < nv; ++i) {
                    auto t = transform_directions ? (linear * ai_mesh->mTangents[i]).NormalizeSafe() : ai_mesh->mTangents[i];
                    auto b = transform_directions ? (linear * ai_mesh->mBitangents[i]).NormalizeSafe() : ai_mesh->mBitangents[i];
                    const aiVector3D n(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]);
                    if (singular) {
                        const float orientation = (ai_mesh->mNormals[i] * (ai_mesh->mTangents[i] ^ ai_mesh->mBitangents[i])) < 0.0f ? -1.0f : 1.0f;
                        if (t.SquareLength() == 0.0f) {
                            t = geometric_normal(i).SquareLength() != 0.0f ? (b ^ n) * orientation : ai_mesh->mTangents[i];
                            if (t.SquareLength() == 0.0f)
                                t = ai_mesh->mTangents[i];
                            t.NormalizeSafe();
                        }
                        if (b.SquareLength() == 0.0f) {
                            b = geometric_normal(i).SquareLength() != 0.0f ? (n ^ t) * orientation : ai_mesh->mBitangents[i];
                            if (b.SquareLength() == 0.0f)
                                b = ai_mesh->mBitangents[i];
                            b.NormalizeSafe();
                        }
                    }
                    float orientation = n.x * (t.y * b.z - t.z * b.y) -
                                        n.y * (t.x * b.z - t.z * b.x) +
                                        n.z * (t.x * b.y - t.y * b.x);
                    if (singular && orientation == 0.0f)
                        orientation = ai_mesh->mNormals[i] * (ai_mesh->mTangents[i] ^ ai_mesh->mBitangents[i]);
                    const float handedness = orientation < 0.0f ? -1.0f : 1.0f;
                    tacc(i, 0) = t.x;
                    tacc(i, 1) = t.y;
                    tacc(i, 2) = t.z;
                    tacc(i, 3) = handedness;
                }
            }

            if (!geometry_only && ai_mesh->HasTextureCoords(0)) {
                mesh.texcoords = Tensor::empty({static_cast<size_t>(nv), size_t{2}}, Device::CPU, DataType::Float32);
                auto tcacc = mesh.texcoords.accessor<float, 2>();
                for (int i = 0; i < nv; ++i) {
                    const auto& tc = ai_mesh->mTextureCoords[0][i];
                    tcacc(i, 0) = tc.x;
                    tcacc(i, 1) = tc.y;
                }
            }

            if (!geometry_only && ai_mesh->HasVertexColors(0)) {
                mesh.colors = Tensor::empty({static_cast<size_t>(nv), size_t{4}}, Device::CPU, DataType::Float32);
                auto cacc = mesh.colors.accessor<float, 2>();
                // Renderers and Mesh2Splat encode with a 2.2 power, so decode with the same curve.
                const auto linear = [srgb_colors](const float value) {
                    return srgb_colors ? std::pow(std::clamp(value, 0.0f, 1.0f), 2.2f) : value;
                };
                for (int i = 0; i < nv; ++i) {
                    const auto& c = ai_mesh->mColors[0][i];
                    cacc(i, 0) = linear(c.r);
                    cacc(i, 1) = linear(c.g);
                    cacc(i, 2) = linear(c.b);
                    cacc(i, 3) = c.a;
                }
            }

            return mesh;
        }

        constexpr size_t kMaxSceneNodeDepth = 64u;
        constexpr size_t kMaxSceneVisitedNodes = 2'000'000u;
        constexpr size_t kMaxSceneTraversedEdges = 2'000'000u;
        constexpr size_t kMaxMeshInstances = 1'000'000u;
        constexpr uint64_t kMaxTotalMeshVertices = 200'000'000ULL;
        constexpr uint64_t kMaxTotalMeshFaces = 400'000'000ULL;
        constexpr uint64_t kMaxPlyMeshTriangles = 150'000'000ULL;

        MeshData merge_meshes(std::vector<MeshData> meshes, const std::vector<unsigned int>& material_indices) {
            assert(!meshes.empty());
            assert(meshes.size() == material_indices.size());
            if (meshes.size() == 1) {
                auto& m = meshes[0];
                if (m.submeshes.empty()) {
                    m.submeshes.push_back({0, static_cast<size_t>(m.face_count() * 3), material_indices[0]});
                }
                return std::move(m);
            }

            uint64_t total_verts = 0;
            uint64_t total_faces = 0;
            bool any_normals = false;
            bool any_tangents = false;
            bool any_texcoords = false;
            bool any_colors = false;

            for (const auto& m : meshes) {
                const uint64_t nv = static_cast<uint64_t>(m.vertex_count());
                const uint64_t nf = static_cast<uint64_t>(m.face_count());
                if (nv > kMaxTotalMeshVertices - total_verts ||
                    nf > kMaxTotalMeshFaces - total_faces ||
                    total_verts + nv > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                    throw std::runtime_error("Merged mesh geometry exceeds safety limits");
                }
                total_verts += nv;
                total_faces += nf;
                any_normals |= m.has_normals();
                any_tangents |= m.has_tangents();
                any_texcoords |= m.has_texcoords();
                any_colors |= m.has_colors();
            }

            auto vertices = Tensor::empty({static_cast<size_t>(total_verts), size_t{3}}, Device::CPU, DataType::Float32);
            auto indices = Tensor::empty({static_cast<size_t>(total_faces), size_t{3}}, Device::CPU, DataType::Int32);

            Tensor normals, tangents, texcoords, colors;
            if (any_normals)
                normals = Tensor::zeros({static_cast<size_t>(total_verts), size_t{3}}, Device::CPU, DataType::Float32);
            if (any_tangents)
                tangents = Tensor::zeros({static_cast<size_t>(total_verts), size_t{4}}, Device::CPU, DataType::Float32);
            if (any_texcoords)
                texcoords = Tensor::zeros({static_cast<size_t>(total_verts), size_t{2}}, Device::CPU, DataType::Float32);
            if (any_colors)
                colors = Tensor::ones({static_cast<size_t>(total_verts), size_t{4}}, Device::CPU, DataType::Float32);

            auto vacc = vertices.accessor<float, 2>();
            auto iacc = indices.accessor<int32_t, 2>();

            int64_t v_offset = 0;
            int64_t f_offset = 0;

            MeshData result;

            for (auto& m : meshes) {
                const int64_t nv = m.vertex_count();
                const int64_t nf = m.face_count();

                auto src_vacc = m.vertices.accessor<float, 2>();
                for (int64_t i = 0; i < nv; ++i) {
                    vacc(v_offset + i, 0) = src_vacc(i, 0);
                    vacc(v_offset + i, 1) = src_vacc(i, 1);
                    vacc(v_offset + i, 2) = src_vacc(i, 2);
                }

                auto src_iacc = m.indices.accessor<int32_t, 2>();
                for (int64_t i = 0; i < nf; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        assert(src_iacc(i, j) >= 0 && src_iacc(i, j) < nv);
                    }
                    iacc(f_offset + i, 0) = src_iacc(i, 0) + static_cast<int32_t>(v_offset);
                    iacc(f_offset + i, 1) = src_iacc(i, 1) + static_cast<int32_t>(v_offset);
                    iacc(f_offset + i, 2) = src_iacc(i, 2) + static_cast<int32_t>(v_offset);
                }

                if (any_normals && m.has_normals()) {
                    auto dst = normals.accessor<float, 2>();
                    auto src = m.normals.accessor<float, 2>();
                    for (int64_t i = 0; i < nv; ++i) {
                        dst(v_offset + i, 0) = src(i, 0);
                        dst(v_offset + i, 1) = src(i, 1);
                        dst(v_offset + i, 2) = src(i, 2);
                    }
                }

                if (any_tangents && m.has_tangents()) {
                    auto dst = tangents.accessor<float, 2>();
                    auto src = m.tangents.accessor<float, 2>();
                    for (int64_t i = 0; i < nv; ++i) {
                        dst(v_offset + i, 0) = src(i, 0);
                        dst(v_offset + i, 1) = src(i, 1);
                        dst(v_offset + i, 2) = src(i, 2);
                        dst(v_offset + i, 3) = src(i, 3);
                    }
                }

                if (any_texcoords && m.has_texcoords()) {
                    auto dst = texcoords.accessor<float, 2>();
                    auto src = m.texcoords.accessor<float, 2>();
                    for (int64_t i = 0; i < nv; ++i) {
                        dst(v_offset + i, 0) = src(i, 0);
                        dst(v_offset + i, 1) = src(i, 1);
                    }
                }

                if (any_colors && m.has_colors()) {
                    auto dst = colors.accessor<float, 2>();
                    auto src = m.colors.accessor<float, 2>();
                    for (int64_t i = 0; i < nv; ++i) {
                        dst(v_offset + i, 0) = src(i, 0);
                        dst(v_offset + i, 1) = src(i, 1);
                        dst(v_offset + i, 2) = src(i, 2);
                        dst(v_offset + i, 3) = src(i, 3);
                    }
                }

                const size_t sub_idx = static_cast<size_t>(&m - &meshes[0]);
                result.submeshes.push_back({static_cast<size_t>(f_offset * 3),
                                            static_cast<size_t>(nf * 3),
                                            material_indices[sub_idx]});

                v_offset += nv;
                f_offset += nf;
            }

            result.vertices = std::move(vertices);
            result.indices = std::move(indices);
            if (any_normals)
                result.normals = std::move(normals);
            if (any_tangents)
                result.tangents = std::move(tangents);
            if (any_texcoords)
                result.texcoords = std::move(texcoords);
            if (any_colors)
                result.colors = std::move(colors);

            return result;
        }

        bool is_cancelled(const LoadOptions& options) {
            return options.cancel_requested && options.cancel_requested();
        }

        class AssimpProgressAdapter final : public Assimp::ProgressHandler {
        public:
            explicit AssimpProgressAdapter(const LoadOptions& options)
                : options_(options) {}

            bool Update(const float percentage = -1.f) override {
                if (is_cancelled(options_)) {
                    cancelled_ = true;
                    return false;
                }
                if (options_.progress && percentage >= 0.0f && percentage <= 1.0f) {
                    options_.progress(percentage * 30.0f, "Loading mesh file...");
                }
                return true;
            }

            [[nodiscard]] bool cancelled() const { return cancelled_; }

        private:
            const LoadOptions& options_;
            bool cancelled_ = false;
        };

        std::string nonfinite_vertices_message() {
            const auto& localization = lfs::event::LocalizationManager::getInstance();
            return localization.hasKey("io.mesh_nonfinite_vertices")
                       ? LOC("io.mesh_nonfinite_vertices")
                       : "Mesh contains non-finite vertex coordinates.";
        }

        std::string no_triangle_faces_message() {
            const auto& localization = lfs::event::LocalizationManager::getInstance();
            return localization.hasKey("io.mesh_no_triangle_faces")
                       ? LOC("io.mesh_no_triangle_faces")
                       : "The mesh file contains no triangle faces.";
        }

        bool is_identity_mat4(const glm::mat4& m) {
            constexpr float kEps = 1e-7f;
            const float* ptr = glm::value_ptr(m);
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    const float expected = (c == r) ? 1.0f : 0.0f;
                    if (std::abs(ptr[c * 4 + r] - expected) > kEps)
                        return false;
                }
            }
            return true;
        }

        glm::mat4 parse_gltf_node_transform(const nlohmann::json& node) {
            if (const auto it = node.find("matrix"); it != node.end() && it->is_array() && it->size() == 16) {
                glm::mat4 m(1.0f);
                float* ptr = glm::value_ptr(m);
                for (size_t i = 0; i < 16; ++i)
                    ptr[i] = (*it)[i].get<float>();
                return m;
            }
            glm::vec3 t(0.0f);
            if (const auto it = node.find("translation"); it != node.end() && it->is_array() && it->size() == 3) {
                t = {(*it)[0].get<float>(), (*it)[1].get<float>(), (*it)[2].get<float>()};
            }
            glm::quat q(1.0f, 0.0f, 0.0f, 0.0f);
            if (const auto it = node.find("rotation"); it != node.end() && it->is_array() && it->size() == 4) {
                // glTF stores quaternions as [x, y, z, w].
                q = glm::quat((*it)[3].get<float>(), (*it)[0].get<float>(), (*it)[1].get<float>(), (*it)[2].get<float>());
            }
            glm::vec3 s(1.0f);
            if (const auto it = node.find("scale"); it != node.end() && it->is_array() && it->size() == 3) {
                s = {(*it)[0].get<float>(), (*it)[1].get<float>(), (*it)[2].get<float>()};
            }
            glm::mat4 m = glm::mat4_cast(q);
            m[0] *= s.x;
            m[1] *= s.y;
            m[2] *= s.z;
            m[3] = glm::vec4(t, 1.0f);
            return m;
        }

        // Fast zero-Assimp streaming loader for standard binary glTF 2.0 (.glb) meshes.
        // Returns false to fall back to Assimp for unsupported extensions or features (e.g. Draco, normal maps).
        bool try_load_glb_fast(const std::filesystem::path& path,
                               const LoadOptions& options,
                               const std::chrono::high_resolution_clock::time_point start_time,
                               Result<LoadResult>& out_result) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext != ".glb")
                return false;

            std::error_code sz_ec;
            const auto file_size_u = lfs::core::native_fs::file_size(path, sz_ec);
            if (sz_ec || file_size_u < 20)
                return false;
            const uint64_t file_size = static_cast<uint64_t>(file_size_u);

            std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!file)
                return false;

            uint32_t header[3] = {};
            if (!file.read(reinterpret_cast<char*>(header), sizeof(header)))
                return false;
            constexpr uint32_t kGlbMagic = 0x46546C67u;  // "glTF"
            constexpr uint32_t kJsonChunk = 0x4E4F534Au; // "JSON"
            constexpr uint32_t kBinChunk = 0x004E4942u;  // "BIN\0"
            constexpr uint32_t kMaxGlbJsonBytes = 128u * 1024u * 1024u;
            if (header[0] != kGlbMagic || header[1] != 2u)
                return false;

            uint32_t json_hdr[2] = {};
            if (!file.read(reinterpret_cast<char*>(json_hdr), sizeof(json_hdr)) ||
                json_hdr[1] != kJsonChunk || json_hdr[0] == 0 ||
                json_hdr[0] > kMaxGlbJsonBytes || uint64_t(20) + json_hdr[0] > file_size)
                return false;

            std::string json_text(json_hdr[0], '\0');
            if (!file.read(json_text.data(), static_cast<std::streamsize>(json_hdr[0])))
                return false;

            const auto doc = nlohmann::json::parse(json_text, nullptr, false);
            if (doc.is_discarded() || !doc.is_object())
                return false;

            // Always validate the glTF 2.0 node hierarchy (strict forest, no cycles, depth/edge caps)
            // BEFORE any early Assimp fallback (extensionsRequired, normalTexture, etc.) so
            // structurally invalid GLBs fail terminally with CORRUPTED_DATA and never reach Assimp.
            std::vector<uint8_t> parent_count;
            if (const auto nodes_it = doc.find("nodes"); nodes_it != doc.end()) {
                if (!nodes_it->is_array()) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                            "GLB 'nodes' must be an array", path);
                    return true;
                }
                const auto& nodes = *nodes_it;
                if (nodes.size() > kMaxSceneVisitedNodes) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                            "GLB node count exceeds safety limit", path);
                    return true;
                }
                parent_count.assign(nodes.size(), 0);
                size_t total_edges = 0;
                for (size_t i = 0; i < nodes.size(); ++i) {
                    const auto& node = nodes[i];
                    if (!node.is_object()) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                "GLB node entry is not an object", path);
                        return true;
                    }
                    if (const auto ch_it = node.find("children"); ch_it != node.end()) {
                        if (!ch_it->is_array()) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                    "GLB node children must be an array", path);
                            return true;
                        }
                        for (const auto& child : *ch_it) {
                            if (!child.is_number_unsigned()) {
                                out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                        "GLB child node index is invalid", path);
                                return true;
                            }
                            const size_t child_idx = child.get<size_t>();
                            if (child_idx >= nodes.size() || child_idx == i) {
                                out_result = make_error(
                                    ErrorCode::CORRUPTED_DATA,
                                    "GLB node hierarchy contains out-of-range or self-referencing child",
                                    path);
                                return true;
                            }
                            if (++total_edges > kMaxSceneTraversedEdges) {
                                out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                        "GLB node hierarchy exceeds edge limit", path);
                                return true;
                            }
                            if (++parent_count[child_idx] > 1) {
                                out_result = make_error(
                                    ErrorCode::CORRUPTED_DATA,
                                    "GLB node hierarchy contains multiple parents (illegal DAG)",
                                    path);
                                return true;
                            }
                        }
                    }
                }
                // Detect cycles (including disconnected pure cycles where every node has parent_count == 1)
                // and enforce maximum nesting depth regardless of node array order (e.g. child-before-parent)
                // via O(V+E) post-order memoized subtree height before any fallback path.
                std::vector<uint8_t> color(nodes.size(), 0); // 0=unvisited, 1=visiting, 2=done
                std::vector<size_t> subtree_height(nodes.size(), 0);
                for (size_t start = 0; start < nodes.size(); ++start) {
                    if (color[start] != 0)
                        continue;
                    std::vector<std::pair<size_t, size_t>> stack;
                    stack.emplace_back(start, 0);
                    color[start] = 1;
                    while (!stack.empty()) {
                        if (stack.size() > kMaxSceneNodeDepth + 1) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                    "GLB node hierarchy exceeds maximum nesting depth",
                                                    path);
                            return true;
                        }
                        auto& [u, next_child] = stack.back();
                        const auto ch_it = nodes[u].find("children");
                        if (ch_it == nodes[u].end() || next_child >= ch_it->size()) {
                            const size_t finished_node = u;
                            const size_t finished_h = subtree_height[finished_node];
                            color[finished_node] = 2;
                            stack.pop_back();
                            if (!stack.empty()) {
                                const size_t parent_node = stack.back().first;
                                subtree_height[parent_node] =
                                    std::max(subtree_height[parent_node], finished_h + 1);
                                if ((stack.size() - 1) + subtree_height[parent_node] > kMaxSceneNodeDepth) {
                                    out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                            "GLB node hierarchy exceeds maximum nesting depth",
                                                            path);
                                    return true;
                                }
                            }
                            continue;
                        }
                        const size_t v = (*ch_it)[next_child++].get<size_t>();
                        if (color[v] == 1) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                    "GLB node hierarchy contains a cycle", path);
                            return true;
                        }
                        if (color[v] == 2) {
                            subtree_height[u] = std::max(subtree_height[u], subtree_height[v] + 1);
                            if ((stack.size() - 1) + subtree_height[u] > kMaxSceneNodeDepth) {
                                out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                        "GLB node hierarchy exceeds maximum nesting depth",
                                                        path);
                                return true;
                            }
                        } else {
                            color[v] = 1;
                            stack.emplace_back(v, 0);
                        }
                    }
                }
            }

            if (const auto req_it = doc.find("extensionsRequired"); req_it != doc.end() && req_it->is_array()) {
                for (const auto& req : *req_it) {
                    if (!req.is_string() || req.get<std::string>() != "KHR_materials_unlit")
                        return false;
                }
            }

            uint64_t bin_file_offset = 0;
            uint64_t bin_byte_length = 0;
            uint32_t bin_hdr[2] = {};
            if (file.read(reinterpret_cast<char*>(bin_hdr), sizeof(bin_hdr))) {
                if (bin_hdr[1] == kBinChunk) {
                    bin_file_offset = static_cast<uint64_t>(file.tellg());
                    bin_byte_length = bin_hdr[0];
                }
            }
            if (bin_byte_length == 0 || bin_file_offset > file_size || bin_byte_length > file_size - bin_file_offset)
                return false;

            const auto buffers_it = doc.find("buffers");
            const auto views_it = doc.find("bufferViews");
            const auto accessors_it = doc.find("accessors");
            const auto meshes_it = doc.find("meshes");
            if (buffers_it == doc.end() || !buffers_it->is_array() || buffers_it->size() != 1 ||
                (*buffers_it)[0].contains("uri") ||
                views_it == doc.end() || !views_it->is_array() ||
                accessors_it == doc.end() || !accessors_it->is_array() ||
                meshes_it == doc.end() || !meshes_it->is_array() || meshes_it->empty()) {
                return false;
            }

            const auto& buffer_views = *views_it;
            const auto& accessors = *accessors_it;
            const auto& meshes_json = *meshes_it;

            // Fall back to Assimp if any material needs normal-map tangent generation.
            if (!options.mesh_geometry_only) {
                if (const auto mats_it = doc.find("materials"); mats_it != doc.end() && mats_it->is_array()) {
                    for (const auto& m : *mats_it) {
                        if (m.contains("normalTexture"))
                            return false;
                    }
                }
            }

            struct AccessorInfo {
                uint64_t file_offset = 0;
                uint64_t count = 0;
                uint32_t component_type = 0;
                uint32_t num_components = 0;
                uint32_t elem_size = 0;
                uint32_t stride = 0;
            };

            const auto resolve_accessor = [&](const size_t idx, AccessorInfo& out) -> bool {
                if (idx >= accessors.size())
                    return false;
                const auto& acc = accessors[idx];
                if (!acc.is_object() || acc.contains("sparse") || !acc.contains("bufferView"))
                    return false;
                const size_t bv_idx = acc["bufferView"].get<size_t>();
                if (bv_idx >= buffer_views.size())
                    return false;
                const auto& bv = buffer_views[bv_idx];
                if (!bv.is_object() || bv.value("buffer", 0) != 0)
                    return false;

                const std::string type = acc.value("type", "");
                uint32_t ncomp = 0;
                if (type == "SCALAR")
                    ncomp = 1;
                else if (type == "VEC2")
                    ncomp = 2;
                else if (type == "VEC3")
                    ncomp = 3;
                else if (type == "VEC4")
                    ncomp = 4;
                else
                    return false;

                const uint32_t ctype = acc.value("componentType", 0u);
                uint32_t csize = 0;
                if (ctype == 5121u)
                    csize = 1; // UNSIGNED_BYTE
                else if (ctype == 5123u)
                    csize = 2; // UNSIGNED_SHORT
                else if (ctype == 5125u)
                    csize = 4; // UNSIGNED_INT
                else if (ctype == 5126u)
                    csize = 4; // FLOAT
                else
                    return false;

                const uint64_t count = acc.value("count", uint64_t{0});
                const uint64_t bv_offset = bv.value("byteOffset", uint64_t{0});
                const uint64_t bv_length = bv.value("byteLength", uint64_t{0});
                const uint64_t acc_offset = acc.value("byteOffset", uint64_t{0});
                const uint32_t elem_size = ncomp * csize;
                const uint32_t stride = bv.value("byteStride", uint32_t{0});
                const uint32_t eff_stride = stride ? stride : elem_size;
                if (eff_stride < elem_size)
                    return false;
                if (bv_offset > bin_byte_length || bv_length > bin_byte_length - bv_offset)
                    return false;
                if (acc_offset > bv_length)
                    return false;
                const uint64_t max_avail = bv_length - acc_offset;
                if (count > 0) {
                    if (elem_size > max_avail)
                        return false;
                    if (count - 1 > (max_avail - elem_size) / eff_stride)
                        return false;
                }

                out = AccessorInfo{
                    .file_offset = bin_file_offset + bv_offset + acc_offset,
                    .count = count,
                    .component_type = ctype,
                    .num_components = ncomp,
                    .elem_size = elem_size,
                    .stride = eff_stride};
                return true;
            };

            struct PrimInstance {
                AccessorInfo pos;
                std::optional<AccessorInfo> nrm;
                std::optional<AccessorInfo> uv;
                std::optional<AccessorInfo> col;
                std::optional<AccessorInfo> idx;
                glm::mat4 world{1.0f};
                bool identity = true;
                size_t material_index = 0;
            };

            std::vector<PrimInstance> instances;
            bool unsupported_primitive = false;

            const auto collect_mesh = [&](const size_t mesh_idx, const glm::mat4& world) {
                if (mesh_idx >= meshes_json.size()) {
                    unsupported_primitive = true;
                    return;
                }
                const auto& mesh_j = meshes_json[mesh_idx];
                const auto prims_it = mesh_j.find("primitives");
                if (prims_it == mesh_j.end() || !prims_it->is_array()) {
                    unsupported_primitive = true;
                    return;
                }
                for (const auto& prim : *prims_it) {
                    if (prim.value("mode", 4) != 4 || prim.contains("targets") || prim.contains("extensions")) {
                        unsupported_primitive = true;
                        return;
                    }
                    const auto attrs_it = prim.find("attributes");
                    if (attrs_it == prim.end() || !attrs_it->is_object() || !attrs_it->contains("POSITION")) {
                        unsupported_primitive = true;
                        return;
                    }
                    PrimInstance inst;
                    if (!resolve_accessor((*attrs_it)["POSITION"].get<size_t>(), inst.pos) ||
                        inst.pos.component_type != 5126u || inst.pos.num_components != 3u) {
                        unsupported_primitive = true;
                        return;
                    }
                    if (inst.pos.count == 0)
                        continue;

                    if (prim.contains("indices")) {
                        AccessorInfo idx_info;
                        if (!resolve_accessor(prim["indices"].get<size_t>(), idx_info) ||
                            idx_info.num_components != 1u ||
                            (idx_info.component_type != 5121u && idx_info.component_type != 5123u && idx_info.component_type != 5125u) ||
                            (idx_info.count % 3) != 0) {
                            unsupported_primitive = true;
                            return;
                        }
                        inst.idx = idx_info;
                    } else if ((inst.pos.count % 3) != 0) {
                        unsupported_primitive = true;
                        return;
                    }

                    if (!options.mesh_geometry_only) {
                        if (attrs_it->contains("NORMAL")) {
                            AccessorInfo nrm_info;
                            if (!resolve_accessor((*attrs_it)["NORMAL"].get<size_t>(), nrm_info) ||
                                nrm_info.component_type != 5126u || nrm_info.num_components != 3u ||
                                nrm_info.count != inst.pos.count) {
                                unsupported_primitive = true;
                                return;
                            }
                            inst.nrm = nrm_info;
                        }
                        if (attrs_it->contains("TEXCOORD_0")) {
                            AccessorInfo uv_info;
                            if (!resolve_accessor((*attrs_it)["TEXCOORD_0"].get<size_t>(), uv_info) ||
                                uv_info.component_type != 5126u || uv_info.num_components != 2u ||
                                uv_info.count != inst.pos.count) {
                                unsupported_primitive = true;
                                return;
                            }
                            inst.uv = uv_info;
                        }
                        if (attrs_it->contains("COLOR_0")) {
                            AccessorInfo col_info;
                            if (!resolve_accessor((*attrs_it)["COLOR_0"].get<size_t>(), col_info) ||
                                (col_info.num_components != 3u && col_info.num_components != 4u) ||
                                (col_info.component_type != 5126u && col_info.component_type != 5121u && col_info.component_type != 5123u) ||
                                col_info.count != inst.pos.count) {
                                unsupported_primitive = true;
                                return;
                            }
                            inst.col = col_info;
                        }
                    }

                    inst.world = world;
                    inst.identity = is_identity_mat4(world);
                    inst.material_index = prim.value("material", size_t{0});
                    instances.push_back(inst);
                }
            };

            std::string structural_error;
            if (const auto nodes_it = doc.find("nodes"); nodes_it != doc.end() && nodes_it->is_array() && !nodes_it->empty()) {
                const auto& nodes = *nodes_it;
                size_t visited_nodes = 0;
                size_t traversed_edges = 0;
                const auto visit = [&](auto&& self, const size_t node_idx, const glm::mat4& parent,
                                       const size_t depth) -> void {
                    if (unsupported_primitive || !structural_error.empty())
                        return;
                    if (node_idx >= nodes.size()) {
                        structural_error = "GLB node index out of range";
                        return;
                    }
                    if (depth > kMaxSceneNodeDepth) {
                        structural_error = "GLB node hierarchy exceeds maximum nesting depth";
                        return;
                    }
                    if (++visited_nodes > kMaxSceneVisitedNodes) {
                        structural_error = "GLB traversal exceeds maximum visited node budget";
                        return;
                    }
                    if (instances.size() >= kMaxMeshInstances) {
                        structural_error = "GLB traversal exceeds maximum mesh instance budget";
                        return;
                    }
                    const auto& node = nodes[node_idx];
                    if (node.contains("skin")) {
                        unsupported_primitive = true;
                        return;
                    }
                    const glm::mat4 world = parent * parse_gltf_node_transform(node);
                    if (node.contains("mesh")) {
                        if (!node["mesh"].is_number_unsigned()) {
                            structural_error = "GLB node mesh index is invalid";
                            return;
                        }
                        collect_mesh(node["mesh"].get<size_t>(), world);
                        if (instances.size() > kMaxMeshInstances) {
                            structural_error = "GLB traversal exceeds maximum mesh instance budget";
                            return;
                        }
                    }
                    if (!unsupported_primitive && structural_error.empty()) {
                        if (const auto ch_it = node.find("children"); ch_it != node.end() && ch_it->is_array()) {
                            for (const auto& child : *ch_it) {
                                if (++traversed_edges > kMaxSceneTraversedEdges) {
                                    structural_error = "GLB traversal exceeds maximum edge budget";
                                    break;
                                }
                                self(self, child.get<size_t>(), world, depth + 1);
                                if (unsupported_primitive || !structural_error.empty())
                                    break;
                            }
                        }
                    }
                };
                if (const auto scenes_it = doc.find("scenes"); scenes_it != doc.end() && scenes_it->is_array() && !scenes_it->empty()) {
                    const size_t scene_idx = doc.value("scene", size_t{0});
                    if (scene_idx >= scenes_it->size()) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA, "GLB active scene index out of range", path);
                        return true;
                    }
                    const auto& scene_j = (*scenes_it)[scene_idx];
                    if (const auto roots_it = scene_j.find("nodes"); roots_it != scene_j.end() && roots_it->is_array()) {
                        std::vector<uint8_t> seen_root(nodes.size(), 0);
                        for (const auto& r : *roots_it) {
                            if (!r.is_number_unsigned()) {
                                out_result = make_error(ErrorCode::CORRUPTED_DATA, "GLB scene root node index is invalid", path);
                                return true;
                            }
                            const size_t ridx = r.get<size_t>();
                            if (ridx >= nodes.size() || parent_count[ridx] != 0 || seen_root[ridx] != 0) {
                                out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                        "GLB scene contains invalid, duplicate, or non-root node reference", path);
                                return true;
                            }
                            seen_root[ridx] = 1;
                            visit(visit, ridx, glm::mat4(1.0f), 0);
                            if (!structural_error.empty() || unsupported_primitive)
                                break;
                        }
                    }
                } else {
                    for (size_t i = 0; i < nodes.size(); ++i) {
                        if (parent_count[i] == 0)
                            visit(visit, i, glm::mat4(1.0f), 0);
                        if (!structural_error.empty() || unsupported_primitive)
                            break;
                    }
                }
            } else {
                for (size_t i = 0; i < meshes_json.size(); ++i) {
                    collect_mesh(i, glm::mat4(1.0f));
                    if (instances.size() > kMaxMeshInstances) {
                        structural_error = "GLB exceeds maximum mesh instance budget";
                        break;
                    }
                }
            }

            if (!structural_error.empty()) {
                out_result = make_error(ErrorCode::CORRUPTED_DATA, structural_error, path);
                return true;
            }
            if (unsupported_primitive)
                return false;

            if (instances.empty()) {
                out_result = make_error(ErrorCode::CORRUPTED_DATA, no_triangle_faces_message(), path);
                return true;
            }

            uint64_t total_verts = 0;
            uint64_t total_faces = 0;
            bool any_normals = false;
            bool any_texcoords = false;
            bool any_colors = false;
            for (const auto& inst : instances) {
                const uint64_t icount = inst.idx ? inst.idx->count : inst.pos.count;
                if (inst.pos.count > kMaxTotalMeshVertices - total_verts ||
                    icount / 3 > kMaxTotalMeshFaces - total_faces ||
                    total_verts + inst.pos.count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA, "GLB geometry exceeds safety limits", path);
                    return true;
                }
                total_verts += inst.pos.count;
                total_faces += icount / 3;
                any_normals |= inst.nrm.has_value();
                any_texcoords |= inst.uv.has_value();
                any_colors |= inst.col.has_value();
            }

            if (total_faces == 0) {
                out_result = make_error(ErrorCode::CORRUPTED_DATA, no_triangle_faces_message(), path);
                return true;
            }
            if (total_verts > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
                return false;

            // Validate texture image sources before allocating giant tensors so external/exotic URIs fall back cleanly.
            struct MaterialTexRefs {
                std::optional<size_t> albedo_img;
                std::optional<size_t> mr_img;
            };
            std::vector<Material> materials;
            std::vector<MaterialTexRefs> mat_tex_refs;
            if (const auto mats_it = doc.find("materials"); mats_it != doc.end() && mats_it->is_array() && !mats_it->empty()) {
                const auto textures_it = doc.find("textures");
                const auto images_it = doc.find("images");
                const auto resolve_image_idx = [&](const nlohmann::json& tex_info) -> std::optional<size_t> {
                    if (!tex_info.is_object() || !tex_info.contains("index"))
                        return std::nullopt;
                    const size_t tex_idx = tex_info["index"].get<size_t>();
                    if (textures_it == doc.end() || !textures_it->is_array() || tex_idx >= textures_it->size())
                        return std::nullopt;
                    const auto& tex = (*textures_it)[tex_idx];
                    if (!tex.contains("source"))
                        return std::nullopt;
                    const size_t img_idx = tex["source"].get<size_t>();
                    if (images_it == doc.end() || !images_it->is_array() || img_idx >= images_it->size())
                        return std::nullopt;
                    return img_idx;
                };

                materials.reserve(mats_it->size());
                mat_tex_refs.reserve(mats_it->size());
                for (const auto& mj : *mats_it) {
                    Material mat;
                    mat.name = mj.value("name", "");
                    mat.metallic = 1.0f;
                    mat.roughness = 1.0f;
                    mat.double_sided = mj.value("doubleSided", false);
                    const std::string alpha_mode = mj.value("alphaMode", "OPAQUE");
                    if (alpha_mode == "MASK")
                        mat.alpha_mode = lfs::core::AlphaMode::Mask;
                    else if (alpha_mode == "BLEND")
                        mat.alpha_mode = lfs::core::AlphaMode::Blend;
                    mat.alpha_cutoff = std::clamp(mj.value("alphaCutoff", 0.5f), 0.0f, 1.0f);
                    if (!std::isfinite(mat.alpha_cutoff))
                        mat.alpha_cutoff = 0.5f;

                    MaterialTexRefs refs;
                    if (const auto pbr_it = mj.find("pbrMetallicRoughness"); pbr_it != mj.end() && pbr_it->is_object()) {
                        if (const auto bcf_it = pbr_it->find("baseColorFactor"); bcf_it != pbr_it->end() && bcf_it->is_array() && bcf_it->size() == 4) {
                            mat.base_color = {(*bcf_it)[0].get<float>(), (*bcf_it)[1].get<float>(),
                                              (*bcf_it)[2].get<float>(), (*bcf_it)[3].get<float>()};
                        }
                        mat.metallic = pbr_it->value("metallicFactor", 1.0f);
                        mat.roughness = pbr_it->value("roughnessFactor", 1.0f);
                        if (pbr_it->contains("baseColorTexture")) {
                            refs.albedo_img = resolve_image_idx((*pbr_it)["baseColorTexture"]);
                        }
                        if (pbr_it->contains("metallicRoughnessTexture")) {
                            refs.mr_img = resolve_image_idx((*pbr_it)["metallicRoughnessTexture"]);
                        }
                    }
                    if (!mj.contains("emissiveTexture")) {
                        if (const auto em_it = mj.find("emissiveFactor"); em_it != mj.end() && em_it->is_array() && em_it->size() == 3) {
                            mat.emissive = {(*em_it)[0].get<float>(), (*em_it)[1].get<float>(), (*em_it)[2].get<float>()};
                        }
                    }
                    if (!options.mesh_geometry_only) {
                        for (const auto opt_img : {refs.albedo_img, refs.mr_img}) {
                            if (opt_img) {
                                const auto& img_j = (*images_it)[*opt_img];
                                if (!img_j.contains("bufferView"))
                                    return false; // External URI texture: fall back cleanly to Assimp.
                                const size_t bv_idx = img_j["bufferView"].get<size_t>();
                                if (bv_idx >= buffer_views.size())
                                    return false;
                            }
                        }
                    }
                    materials.push_back(std::move(mat));
                    mat_tex_refs.push_back(refs);
                }
            }
            if (materials.empty()) {
                materials.emplace_back();
                mat_tex_refs.emplace_back();
            }

            if (is_cancelled(options)) {
                out_result = make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
                return true;
            }
            if (options.progress) {
                options.progress(10.0f, "Streaming GLB geometry...");
            }

            auto vertices = Tensor::empty({static_cast<size_t>(total_verts), size_t{3}}, Device::CPU, DataType::Float32);
            auto indices = Tensor::empty({static_cast<size_t>(total_faces), size_t{3}}, Device::CPU, DataType::Int32);
            Tensor normals, texcoords, colors;
            if (any_normals)
                normals = Tensor::zeros({static_cast<size_t>(total_verts), size_t{3}}, Device::CPU, DataType::Float32);
            if (any_texcoords)
                texcoords = Tensor::zeros({static_cast<size_t>(total_verts), size_t{2}}, Device::CPU, DataType::Float32);
            if (any_colors)
                colors = Tensor::ones({static_cast<size_t>(total_verts), size_t{4}}, Device::CPU, DataType::Float32);

            auto checked_accessor_span = [&](const AccessorInfo& acc, const uint64_t count,
                                             uint64_t& span_bytes_out) -> bool {
                span_bytes_out = 0;
                if (count == 0)
                    return true;
                if (acc.stride < acc.elem_size || acc.file_offset > file_size)
                    return false;
                const uint64_t remaining = file_size - acc.file_offset;
                if (acc.elem_size > remaining || count - 1 > (remaining - acc.elem_size) / acc.stride)
                    return false;
                const uint64_t span_bytes = (count - 1) * acc.stride + acc.elem_size;
                constexpr uint64_t kMaxGlbReadSpan = 2ULL * 1024ULL * 1024ULL * 1024ULL;
                if (span_bytes > kMaxGlbReadSpan)
                    return false;
                span_bytes_out = span_bytes;
                return true;
            };

            auto read_tight_or_strided = [&](const AccessorInfo& acc, char* dst, const size_t dst_stride) -> bool {
                if (acc.count == 0)
                    return true;
                if (acc.elem_size > dst_stride)
                    return false;
                uint64_t span_bytes = 0;
                if (!checked_accessor_span(acc, acc.count, span_bytes))
                    return false;
                file.seekg(static_cast<std::streamoff>(acc.file_offset), std::ios::beg);
                if (!file)
                    return false;
                if (acc.stride == dst_stride && acc.elem_size == dst_stride) {
                    const uint64_t tight_bytes = acc.count * dst_stride;
                    if (tight_bytes > file_size - acc.file_offset)
                        return false;
                    return static_cast<bool>(file.read(dst, static_cast<std::streamsize>(tight_bytes)));
                }
                std::vector<char> raw(static_cast<size_t>(span_bytes));
                if (!file.read(raw.data(), static_cast<std::streamsize>(span_bytes)))
                    return false;
                for (uint64_t i = 0; i < acc.count; ++i) {
                    std::memcpy(dst + i * dst_stride, raw.data() + i * acc.stride, acc.elem_size);
                }
                return true;
            };

            float* vptr = vertices.ptr<float>();
            int32_t* iptr = indices.ptr<int32_t>();
            float* nptr = any_normals ? normals.ptr<float>() : nullptr;
            float* uvptr = any_texcoords ? texcoords.ptr<float>() : nullptr;
            float* cptr = any_colors ? colors.ptr<float>() : nullptr;

            std::vector<lfs::core::Submesh> submeshes;
            submeshes.reserve(instances.size());

            uint64_t v_offset = 0;
            uint64_t f_offset = 0;

            for (size_t inst_idx = 0; inst_idx < instances.size(); ++inst_idx) {
                if (is_cancelled(options)) {
                    out_result = make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
                    return true;
                }
                const auto& inst = instances[inst_idx];
                const uint64_t nv = inst.pos.count;
                const uint64_t icount = inst.idx ? inst.idx->count : nv;
                const uint64_t nf = icount / 3;

                // Positions
                float* dst_v = vptr + v_offset * 3;
                if (!read_tight_or_strided(inst.pos, reinterpret_cast<char*>(dst_v), 3 * sizeof(float))) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated GLB vertex buffer", path);
                    return true;
                }
                const glm::mat3 linear(inst.world);
                const float det = glm::determinant(linear);
                const bool mirrored = !inst.identity && det < 0.0f;
                if (!inst.identity) {
                    for (uint64_t i = 0; i < nv; ++i) {
                        const glm::vec4 p = inst.world * glm::vec4(dst_v[i * 3 + 0], dst_v[i * 3 + 1], dst_v[i * 3 + 2], 1.0f);
                        dst_v[i * 3 + 0] = p.x;
                        dst_v[i * 3 + 1] = p.y;
                        dst_v[i * 3 + 2] = p.z;
                    }
                }
                for (uint64_t i = 0; i < nv * 3; ++i) {
                    if (!std::isfinite(dst_v[i])) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA, nonfinite_vertices_message(), path);
                        return true;
                    }
                }

                // Indices
                int32_t* dst_i = iptr + f_offset * 3;
                if (inst.idx) {
                    const auto& idx_acc = *inst.idx;
                    if (idx_acc.component_type == 5125u && idx_acc.stride == 4u) {
                        if (!read_tight_or_strided(idx_acc, reinterpret_cast<char*>(dst_i), sizeof(uint32_t))) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated GLB index buffer", path);
                            return true;
                        }
                        for (uint64_t k = 0; k < icount; ++k) {
                            const uint32_t raw_idx = static_cast<uint32_t>(dst_i[k]);
                            if (raw_idx >= nv) {
                                out_result = make_error(ErrorCode::CORRUPTED_DATA, "GLB index out of vertex bounds", path);
                                return true;
                            }
                            dst_i[k] = static_cast<int32_t>(raw_idx + v_offset);
                        }
                    } else {
                        uint64_t idx_span = 0;
                        if (!checked_accessor_span(idx_acc, icount, idx_span)) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA, "GLB index buffer span exceeds bounds", path);
                            return true;
                        }
                        std::vector<uint8_t> raw_idx(static_cast<size_t>(idx_span));
                        file.seekg(static_cast<std::streamoff>(idx_acc.file_offset), std::ios::beg);
                        if (!file.read(reinterpret_cast<char*>(raw_idx.data()), static_cast<std::streamsize>(raw_idx.size()))) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated GLB index buffer", path);
                            return true;
                        }
                        for (uint64_t k = 0; k < icount; ++k) {
                            uint32_t val = 0;
                            const uint8_t* ptr = raw_idx.data() + k * idx_acc.stride;
                            if (idx_acc.component_type == 5121u) {
                                val = ptr[0];
                            } else if (idx_acc.component_type == 5123u) {
                                uint16_t u16 = 0;
                                std::memcpy(&u16, ptr, sizeof(u16));
                                val = u16;
                            } else {
                                std::memcpy(&val, ptr, sizeof(val));
                            }
                            if (val >= nv) {
                                out_result = make_error(ErrorCode::CORRUPTED_DATA, "GLB index out of vertex bounds", path);
                                return true;
                            }
                            dst_i[k] = static_cast<int32_t>(val + v_offset);
                        }
                    }
                } else {
                    for (uint64_t k = 0; k < icount; ++k) {
                        dst_i[k] = static_cast<int32_t>(k + v_offset);
                    }
                }
                if (mirrored) {
                    for (uint64_t f = 0; f < nf; ++f) {
                        std::swap(dst_i[f * 3 + 1], dst_i[f * 3 + 2]);
                    }
                }

                // Normals
                if (inst.nrm && nptr) {
                    float* dst_n = nptr + v_offset * 3;
                    if (!read_tight_or_strided(*inst.nrm, reinterpret_cast<char*>(dst_n), 3 * sizeof(float))) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated GLB normal buffer", path);
                        return true;
                    }
                    if (!inst.identity && det != 0.0f) {
                        const glm::mat3 nmat = glm::transpose(glm::inverse(linear));
                        for (uint64_t i = 0; i < nv; ++i) {
                            glm::vec3 n = nmat * glm::vec3(dst_n[i * 3 + 0], dst_n[i * 3 + 1], dst_n[i * 3 + 2]);
                            const float len = glm::length(n);
                            if (len > 0.0f)
                                n /= len;
                            dst_n[i * 3 + 0] = n.x;
                            dst_n[i * 3 + 1] = n.y;
                            dst_n[i * 3 + 2] = n.z;
                        }
                    }
                }

                // Texcoords (glTF UV top-left matches Assimp + aiProcess_FlipUVs directly).
                if (inst.uv && uvptr) {
                    float* dst_uv = uvptr + v_offset * 2;
                    if (!read_tight_or_strided(*inst.uv, reinterpret_cast<char*>(dst_uv), 2 * sizeof(float))) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated GLB texcoord buffer", path);
                        return true;
                    }
                }

                // Vertex colors (glTF COLOR_0 is already linear).
                if (inst.col && cptr) {
                    const auto& col_acc = *inst.col;
                    float* dst_c = cptr + v_offset * 4;
                    if (col_acc.component_type == 5126u && col_acc.num_components == 4u && col_acc.stride == 16u) {
                        if (!read_tight_or_strided(col_acc, reinterpret_cast<char*>(dst_c), 4 * sizeof(float))) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated GLB color buffer", path);
                            return true;
                        }
                    } else {
                        uint64_t col_span = 0;
                        if (!checked_accessor_span(col_acc, nv, col_span)) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA, "GLB color buffer span exceeds bounds", path);
                            return true;
                        }
                        std::vector<uint8_t> raw_c(static_cast<size_t>(col_span));
                        file.seekg(static_cast<std::streamoff>(col_acc.file_offset), std::ios::beg);
                        if (!file.read(reinterpret_cast<char*>(raw_c.data()), static_cast<std::streamsize>(raw_c.size()))) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated GLB color buffer", path);
                            return true;
                        }
                        for (uint64_t i = 0; i < nv; ++i) {
                            const uint8_t* src = raw_c.data() + i * col_acc.stride;
                            float rgba[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                            for (uint32_t c = 0; c < col_acc.num_components; ++c) {
                                if (col_acc.component_type == 5126u) {
                                    std::memcpy(&rgba[c], src + c * 4, 4);
                                } else if (col_acc.component_type == 5121u) {
                                    rgba[c] = static_cast<float>(src[c]) / 255.0f;
                                } else {
                                    uint16_t u16 = 0;
                                    std::memcpy(&u16, src + c * 2, 2);
                                    rgba[c] = static_cast<float>(u16) / 65535.0f;
                                }
                            }
                            std::memcpy(dst_c + i * 4, rgba, sizeof(rgba));
                        }
                    }
                }

                submeshes.push_back({static_cast<size_t>(f_offset * 3),
                                     static_cast<size_t>(nf * 3),
                                     std::min(inst.material_index, materials.size() - 1)});
                v_offset += nv;
                f_offset += nf;

                if (options.progress) {
                    const float frac = static_cast<float>(inst_idx + 1) / static_cast<float>(instances.size());
                    options.progress(10.0f + frac * 40.0f, "Streaming GLB geometry...");
                }
            }

            // Decode embedded textures in parallel.
            std::vector<lfs::core::TextureImage> texture_images;
            if (!options.mesh_geometry_only) {
                if (options.progress) {
                    options.progress(55.0f, "Decoding embedded textures...");
                }
                const auto images_it = doc.find("images");
                std::unordered_map<size_t, uint32_t> img_to_slot;
                std::vector<std::vector<uint8_t>> encoded_blobs;
                const auto queue_image = [&](const std::optional<size_t> img_idx) -> uint32_t {
                    if (!img_idx || images_it == doc.end())
                        return 0;
                    if (const auto it = img_to_slot.find(*img_idx); it != img_to_slot.end())
                        return it->second;
                    const auto& img_j = (*images_it)[*img_idx];
                    const size_t bv_idx = img_j["bufferView"].get<size_t>();
                    const auto& bv = buffer_views[bv_idx];
                    const uint64_t bv_off = bv.value("byteOffset", uint64_t{0});
                    const uint64_t bv_len = bv.value("byteLength", uint64_t{0});
                    constexpr uint64_t kMaxEmbeddedTexBytes = 256ULL * 1024ULL * 1024ULL;
                    if (bv_len == 0 || bv_len > kMaxEmbeddedTexBytes ||
                        bv_off > bin_byte_length || bv_len > bin_byte_length - bv_off)
                        return 0;
                    std::vector<uint8_t> blob(static_cast<size_t>(bv_len));
                    file.seekg(static_cast<std::streamoff>(bin_file_offset + bv_off), std::ios::beg);
                    if (!file.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(bv_len)))
                        return 0;
                    encoded_blobs.push_back(std::move(blob));
                    const uint32_t slot = static_cast<uint32_t>(encoded_blobs.size());
                    img_to_slot[*img_idx] = slot;
                    return slot;
                };
                for (size_t mi = 0; mi < materials.size(); ++mi) {
                    materials[mi].albedo_tex = queue_image(mat_tex_refs[mi].albedo_img);
                    materials[mi].metallic_roughness_tex = queue_image(mat_tex_refs[mi].mr_img);
                }

                if (!encoded_blobs.empty()) {
                    if (is_cancelled(options)) {
                        out_result = make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
                        return true;
                    }
                    std::vector<std::future<lfs::core::TextureImage>> futures;
                    futures.reserve(encoded_blobs.size());
                    for (auto& blob : encoded_blobs) {
                        futures.push_back(std::async(std::launch::async, [blob = std::move(blob)]() {
                            mesh::TextureLoader loader;
                            auto td = loader.load_from_memory(blob.data(), blob.size());
                            lfs::core::TextureImage img;
                            img.pixels = std::move(td.pixels);
                            img.width = td.width;
                            img.height = td.height;
                            img.channels = td.channels;
                            return img;
                        }));
                    }
                    texture_images.reserve(futures.size());
                    for (auto& fut : futures) {
                        texture_images.push_back(fut.get());
                    }
                }
            }

            if (is_cancelled(options)) {
                out_result = make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
                return true;
            }

            auto mesh_data = std::make_shared<MeshData>();
            mesh_data->vertices = std::move(vertices);
            mesh_data->indices = std::move(indices);
            if (any_normals)
                mesh_data->normals = std::move(normals);
            if (any_texcoords)
                mesh_data->texcoords = std::move(texcoords);
            if (any_colors)
                mesh_data->colors = std::move(colors);
            mesh_data->materials = std::move(materials);
            mesh_data->submeshes = std::move(submeshes);
            mesh_data->texture_images = std::move(texture_images);

            if (!options.mesh_geometry_only && !mesh_data->has_normals()) {
                if (options.progress) {
                    options.progress(85.0f, "Computing mesh normals...");
                }
                mesh_data->compute_normals();
            }

            if (options.progress) {
                options.progress(100.0f, "Mesh loading complete");
            }

            const auto end_time = std::chrono::high_resolution_clock::now();
            const auto load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

            LOG_INFO("Loaded GLB mesh (fast path): {} vertices, {} faces, {} textures in {}ms",
                     mesh_data->vertex_count(), mesh_data->face_count(),
                     mesh_data->texture_images.size(), load_time.count());

            out_result = LoadResult{
                .data = std::move(mesh_data),
                .scene_center = Tensor::zeros({3}, Device::CPU),
                .loader_used = "Mesh",
                .load_time = load_time,
                .warnings = {},
                .georeference = std::nullopt};
            return true;
        }

        // Fast zero-Assimp streaming loader for standard binary_little_endian .ply triangle/polygon meshes.
        // Returns false to fall back to Assimp for ASCII or non-standard PLY layouts.
        bool try_load_binary_ply_mesh_fast(const std::filesystem::path& path,
                                           const LoadOptions& options,
                                           const std::chrono::high_resolution_clock::time_point start_time,
                                           Result<LoadResult>& out_result) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext != ".ply")
                return false;

            std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!file)
                return false;

            auto ply_type_size = [](const std::string& t) -> int {
                if (t == "char" || t == "uchar" || t == "int8" || t == "uint8")
                    return 1;
                if (t == "short" || t == "ushort" || t == "int16" || t == "uint16")
                    return 2;
                if (t == "int" || t == "uint" || t == "int32" || t == "uint32" || t == "float" || t == "float32")
                    return 4;
                if (t == "double" || t == "float64")
                    return 8;
                return 0;
            };

            std::string line;
            if (!std::getline(file, line))
                return false;
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (line != "ply")
                return false;

            bool binary_le = false;
            std::string current_element;
            uint64_t vertex_count = 0;
            uint64_t face_count = 0;
            size_t vertex_stride = 0;
            int x_off = -1, y_off = -1, z_off = -1;
            int nx_off = -1, ny_off = -1, nz_off = -1;
            int r_off = -1, g_off = -1, b_off = -1, a_off = -1;
            bool color_is_float = false;
            bool color_is_uchar = false;
            bool alpha_is_float = false;
            bool alpha_is_uchar = false;
            int face_prop_count = 0;
            int face_cnt_size = 0;
            int face_idx_size = 0;
            bool face_idx_unsigned = false;
            bool saw_vertex = false;
            bool saw_face = false;

            while (std::getline(file, line)) {
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line == "end_header")
                    break;
                if (line.empty() || line.starts_with("comment ") || line.starts_with("obj_info "))
                    continue;
                std::istringstream iss(line);
                std::string tok;
                iss >> tok;
                if (tok == "format") {
                    std::string fmt;
                    iss >> fmt;
                    if (fmt != "binary_little_endian")
                        return false;
                    binary_le = true;
                } else if (tok == "element") {
                    std::string name;
                    uint64_t count = 0;
                    iss >> name >> count;
                    current_element = name;
                    if (name == "vertex") {
                        if (saw_face)
                            return false;
                        saw_vertex = true;
                        vertex_count = count;
                    } else if (name == "face") {
                        if (!saw_vertex)
                            return false;
                        saw_face = true;
                        face_count = count;
                    } else if (!saw_face) {
                        return false; // Unknown element before face changes byte offset.
                    }
                } else if (tok == "property") {
                    if (current_element == "vertex") {
                        std::string type, name;
                        iss >> type;
                        if (type == "list")
                            return false;
                        iss >> name;
                        const int sz = ply_type_size(type);
                        if (sz == 0)
                            return false;
                        const bool is_f32 = (type == "float" || type == "float32");
                        const bool is_u8 = (type == "uchar" || type == "uint8");
                        if (name == "x" && is_f32)
                            x_off = static_cast<int>(vertex_stride);
                        else if (name == "y" && is_f32)
                            y_off = static_cast<int>(vertex_stride);
                        else if (name == "z" && is_f32)
                            z_off = static_cast<int>(vertex_stride);
                        else if (name == "nx" && is_f32)
                            nx_off = static_cast<int>(vertex_stride);
                        else if (name == "ny" && is_f32)
                            ny_off = static_cast<int>(vertex_stride);
                        else if (name == "nz" && is_f32)
                            nz_off = static_cast<int>(vertex_stride);
                        else if ((name == "red" || name == "r") && (is_u8 || is_f32)) {
                            r_off = static_cast<int>(vertex_stride);
                            color_is_float |= is_f32;
                            color_is_uchar |= is_u8;
                        } else if ((name == "green" || name == "g") && (is_u8 || is_f32)) {
                            g_off = static_cast<int>(vertex_stride);
                            color_is_float |= is_f32;
                            color_is_uchar |= is_u8;
                        } else if ((name == "blue" || name == "b") && (is_u8 || is_f32)) {
                            b_off = static_cast<int>(vertex_stride);
                            color_is_float |= is_f32;
                            color_is_uchar |= is_u8;
                        } else if ((name == "alpha" || name == "a") && (is_u8 || is_f32)) {
                            a_off = static_cast<int>(vertex_stride);
                            alpha_is_float = is_f32;
                            alpha_is_uchar = is_u8;
                        }
                        vertex_stride += static_cast<size_t>(sz);
                    } else if (current_element == "face") {
                        ++face_prop_count;
                        if (face_prop_count > 1)
                            return false; // Extra per-face properties: fall back to Assimp.
                        std::string list_kw, cnt_type, idx_type, name;
                        iss >> list_kw >> cnt_type >> idx_type >> name;
                        if (list_kw != "list" || (name != "vertex_indices" && name != "vertex_index"))
                            return false;
                        face_cnt_size = ply_type_size(cnt_type);
                        face_idx_size = ply_type_size(idx_type);
                        if ((face_cnt_size != 1 && face_cnt_size != 2 && face_cnt_size != 4) ||
                            (face_idx_size != 2 && face_idx_size != 4))
                            return false;
                        face_idx_unsigned = (idx_type == "uint" || idx_type == "uint32" || idx_type == "ushort" || idx_type == "uint16");
                    }
                }
            }

            if (!binary_le || !saw_vertex || !saw_face ||
                vertex_count == 0 || vertex_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
                face_count == 0 || x_off < 0 || y_off < 0 || z_off < 0 || face_prop_count != 1 ||
                vertex_stride == 0) {
                return false;
            }
            const auto header_end_pos = file.tellg();
            std::error_code ply_sz_ec;
            const auto ply_file_size = lfs::core::native_fs::file_size(path, ply_sz_ec);
            if (ply_sz_ec || header_end_pos < 0 || static_cast<uint64_t>(header_end_pos) > ply_file_size)
                return false;
            const uint64_t remaining_bytes = static_cast<uint64_t>(ply_file_size) - static_cast<uint64_t>(header_end_pos);
            if (vertex_count > remaining_bytes / vertex_stride) {
                out_result = make_error(ErrorCode::CORRUPTED_DATA, "PLY vertex count exceeds file payload size", path);
                return true;
            }
            const uint64_t vertex_bytes = vertex_count * vertex_stride;
            const uint64_t min_face_bytes = static_cast<uint64_t>(face_cnt_size);
            if (face_count > (remaining_bytes - vertex_bytes) / min_face_bytes) {
                out_result = make_error(ErrorCode::CORRUPTED_DATA, "PLY face count exceeds remaining file payload size", path);
                return true;
            }
            constexpr uint64_t kMaxPlyFastVerts = 200'000'000ULL;
            constexpr uint64_t kMaxPlyFastFaces = 400'000'000ULL;
            if (vertex_count > kMaxPlyFastVerts || face_count > kMaxPlyFastFaces) {
                out_result = make_error(ErrorCode::CORRUPTED_DATA, "PLY mesh dimensions exceed safety limits", path);
                return true;
            }
            const bool has_normals = !options.mesh_geometry_only && nx_off >= 0 && ny_off >= 0 && nz_off >= 0;
            const bool has_colors = !options.mesh_geometry_only && r_off >= 0 && g_off >= 0 && b_off >= 0 &&
                                    !(color_is_float && color_is_uchar);
            const bool has_alpha = has_colors && a_off >= 0 &&
                                   ((color_is_float && alpha_is_float) || (color_is_uchar && alpha_is_uchar));

            if (is_cancelled(options)) {
                out_result = make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
                return true;
            }
            if (options.progress) {
                options.progress(10.0f, "Streaming PLY vertices...");
            }

            auto vertices = Tensor::empty({static_cast<size_t>(vertex_count), size_t{3}}, Device::CPU, DataType::Float32);
            Tensor normals, colors;
            if (has_normals)
                normals = Tensor::empty({static_cast<size_t>(vertex_count), size_t{3}}, Device::CPU, DataType::Float32);
            if (has_colors)
                colors = Tensor::empty({static_cast<size_t>(vertex_count), size_t{4}}, Device::CPU, DataType::Float32);

            float* vptr = vertices.ptr<float>();
            float* nptr = has_normals ? normals.ptr<float>() : nullptr;
            float* cptr = has_colors ? colors.ptr<float>() : nullptr;

            // Precompute sRGB -> linear LUT matching vertex_colors_are_srgb() for uchar colors.
            std::array<float, 256> srgb_lut{};
            for (int i = 0; i < 256; ++i) {
                srgb_lut[i] = std::pow(static_cast<float>(i) / 255.0f, 2.2f);
            }

            constexpr size_t kChunkBytes = 4 * 1024 * 1024;
            const size_t verts_per_chunk = std::max<size_t>(1, kChunkBytes / vertex_stride);
            std::vector<uint8_t> vbuf(verts_per_chunk * vertex_stride);

            uint64_t v_read = 0;
            while (v_read < vertex_count) {
                if (is_cancelled(options)) {
                    out_result = make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
                    return true;
                }
                const uint64_t batch = std::min<uint64_t>(verts_per_chunk, vertex_count - v_read);
                if (!file.read(reinterpret_cast<char*>(vbuf.data()), static_cast<std::streamsize>(batch * vertex_stride))) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated PLY vertex data", path);
                    return true;
                }
                for (uint64_t i = 0; i < batch; ++i) {
                    const uint8_t* rec = vbuf.data() + i * vertex_stride;
                    float xyz[3];
                    std::memcpy(&xyz[0], rec + x_off, 4);
                    std::memcpy(&xyz[1], rec + y_off, 4);
                    std::memcpy(&xyz[2], rec + z_off, 4);
                    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA, nonfinite_vertices_message(), path);
                        return true;
                    }
                    const uint64_t dst_idx = v_read + i;
                    vptr[dst_idx * 3 + 0] = xyz[0];
                    vptr[dst_idx * 3 + 1] = xyz[1];
                    vptr[dst_idx * 3 + 2] = xyz[2];

                    if (nptr) {
                        std::memcpy(&nptr[dst_idx * 3 + 0], rec + nx_off, 4);
                        std::memcpy(&nptr[dst_idx * 3 + 1], rec + ny_off, 4);
                        std::memcpy(&nptr[dst_idx * 3 + 2], rec + nz_off, 4);
                    }
                    if (cptr) {
                        if (color_is_uchar) {
                            cptr[dst_idx * 4 + 0] = srgb_lut[rec[r_off]];
                            cptr[dst_idx * 4 + 1] = srgb_lut[rec[g_off]];
                            cptr[dst_idx * 4 + 2] = srgb_lut[rec[b_off]];
                            cptr[dst_idx * 4 + 3] = has_alpha ? (static_cast<float>(rec[a_off]) / 255.0f) : 1.0f;
                        } else {
                            float rgb[3];
                            std::memcpy(&rgb[0], rec + r_off, 4);
                            std::memcpy(&rgb[1], rec + g_off, 4);
                            std::memcpy(&rgb[2], rec + b_off, 4);
                            cptr[dst_idx * 4 + 0] = std::pow(std::clamp(rgb[0], 0.0f, 1.0f), 2.2f);
                            cptr[dst_idx * 4 + 1] = std::pow(std::clamp(rgb[1], 0.0f, 1.0f), 2.2f);
                            cptr[dst_idx * 4 + 2] = std::pow(std::clamp(rgb[2], 0.0f, 1.0f), 2.2f);
                            float alpha = 1.0f;
                            if (has_alpha)
                                std::memcpy(&alpha, rec + a_off, 4);
                            cptr[dst_idx * 4 + 3] = alpha;
                        }
                    }
                }
                v_read += batch;
                if (options.progress) {
                    options.progress(10.0f + 35.0f * static_cast<float>(v_read) / static_cast<float>(vertex_count),
                                     "Streaming PLY vertices...");
                }
            }

            // Stream face lists using a 4 MB buffered reader.
            std::vector<uint8_t> fbuf(kChunkBytes);
            size_t fpos = 0;
            size_t flen = 0;
            auto ensure_bytes = [&](const size_t need) -> bool {
                if (flen - fpos >= need)
                    return true;
                const size_t rem = flen - fpos;
                if (rem > 0 && fpos > 0)
                    std::memmove(fbuf.data(), fbuf.data() + fpos, rem);
                fpos = 0;
                flen = rem;
                if (need > fbuf.size())
                    fbuf.resize(need);
                while (flen < need) {
                    file.read(reinterpret_cast<char*>(fbuf.data() + flen),
                              static_cast<std::streamsize>(fbuf.size() - flen));
                    const auto got = static_cast<size_t>(file.gcount());
                    if (got == 0)
                        return false;
                    flen += got;
                }
                return true;
            };

            std::vector<int32_t> tri_indices;
            tri_indices.reserve(static_cast<size_t>(face_count) * 3);
            std::vector<int32_t> poly_scratch;

            for (uint64_t f = 0; f < face_count; ++f) {
                if ((f & 0xFFFFu) == 0) {
                    if (is_cancelled(options)) {
                        out_result = make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
                        return true;
                    }
                    if (options.progress) {
                        options.progress(45.0f + 35.0f * static_cast<float>(f) / static_cast<float>(face_count),
                                         "Streaming PLY faces...");
                    }
                }
                if (!ensure_bytes(static_cast<size_t>(face_cnt_size))) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated PLY face count", path);
                    return true;
                }
                uint32_t nverts = 0;
                if (face_cnt_size == 1) {
                    nverts = fbuf[fpos];
                } else if (face_cnt_size == 2) {
                    uint16_t u16 = 0;
                    std::memcpy(&u16, fbuf.data() + fpos, 2);
                    nverts = u16;
                } else {
                    std::memcpy(&nverts, fbuf.data() + fpos, 4);
                }
                fpos += static_cast<size_t>(face_cnt_size);

                constexpr uint32_t kMaxPlyPolygonVerts = 65536u;
                if (nverts > kMaxPlyPolygonVerts) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA, "PLY face polygon vertex count exceeds limit", path);
                    return true;
                }
                const size_t idx_bytes = static_cast<size_t>(nverts) * static_cast<size_t>(face_idx_size);
                if (!ensure_bytes(idx_bytes)) {
                    out_result = make_error(ErrorCode::CORRUPTED_DATA, "Truncated PLY face indices", path);
                    return true;
                }

                auto read_index = [&](const uint32_t k) -> int64_t {
                    const uint8_t* ptr = fbuf.data() + fpos + static_cast<size_t>(k) * static_cast<size_t>(face_idx_size);
                    if (face_idx_size == 4) {
                        if (face_idx_unsigned) {
                            uint32_t u32 = 0;
                            std::memcpy(&u32, ptr, 4);
                            return static_cast<int64_t>(u32);
                        }
                        int32_t i32 = 0;
                        std::memcpy(&i32, ptr, 4);
                        return static_cast<int64_t>(i32);
                    }
                    if (face_idx_unsigned) {
                        uint16_t u16 = 0;
                        std::memcpy(&u16, ptr, 2);
                        return static_cast<int64_t>(u16);
                    }
                    int16_t i16 = 0;
                    std::memcpy(&i16, ptr, 2);
                    return static_cast<int64_t>(i16);
                };

                if (nverts == 3) {
                    const uint64_t current_tris = static_cast<uint64_t>(tri_indices.size() / 3);
                    if (current_tris >= kMaxPlyMeshTriangles) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                "PLY mesh exceeds maximum triangulated face budget", path);
                        return true;
                    }
                    const int64_t i0 = read_index(0);
                    const int64_t i1 = read_index(1);
                    const int64_t i2 = read_index(2);
                    if (i0 < 0 || i1 < 0 || i2 < 0 ||
                        static_cast<uint64_t>(i0) >= vertex_count ||
                        static_cast<uint64_t>(i1) >= vertex_count ||
                        static_cast<uint64_t>(i2) >= vertex_count) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA, "PLY face index out of bounds", path);
                        return true;
                    }
                    tri_indices.push_back(static_cast<int32_t>(i0));
                    tri_indices.push_back(static_cast<int32_t>(i1));
                    tri_indices.push_back(static_cast<int32_t>(i2));
                } else if (nverts > 3) {
                    const uint64_t current_tris = static_cast<uint64_t>(tri_indices.size() / 3);
                    const uint64_t added_tris = static_cast<uint64_t>(nverts - 2);
                    if (added_tris > kMaxPlyMeshTriangles - current_tris) {
                        out_result = make_error(ErrorCode::CORRUPTED_DATA,
                                                "PLY mesh exceeds maximum triangulated face budget", path);
                        return true;
                    }
                    poly_scratch.resize(nverts);
                    for (uint32_t k = 0; k < nverts; ++k) {
                        const int64_t v = read_index(k);
                        if (v < 0 || static_cast<uint64_t>(v) >= vertex_count) {
                            out_result = make_error(ErrorCode::CORRUPTED_DATA, "PLY face index out of bounds", path);
                            return true;
                        }
                        poly_scratch[k] = static_cast<int32_t>(v);
                    }
                    for (uint32_t k = 1; k + 1 < nverts; ++k) {
                        tri_indices.push_back(poly_scratch[0]);
                        tri_indices.push_back(poly_scratch[k]);
                        tri_indices.push_back(poly_scratch[k + 1]);
                    }
                }
                fpos += idx_bytes;
            }

            if (tri_indices.empty()) {
                out_result = make_error(ErrorCode::CORRUPTED_DATA, no_triangle_faces_message(), path);
                return true;
            }

            const size_t tri_count = tri_indices.size() / 3;
            auto indices = Tensor::empty({tri_count, size_t{3}}, Device::CPU, DataType::Int32);
            std::memcpy(indices.ptr<int32_t>(), tri_indices.data(), tri_indices.size() * sizeof(int32_t));
            tri_indices.clear();
            tri_indices.shrink_to_fit();

            auto mesh_data = std::make_shared<MeshData>();
            mesh_data->vertices = std::move(vertices);
            mesh_data->indices = std::move(indices);
            if (has_normals)
                mesh_data->normals = std::move(normals);
            if (has_colors)
                mesh_data->colors = std::move(colors);
            mesh_data->materials.emplace_back();
            mesh_data->submeshes.push_back({0, tri_count * 3, 0});

            if (!options.mesh_geometry_only && !mesh_data->has_normals()) {
                if (options.progress) {
                    options.progress(85.0f, "Computing mesh normals...");
                }
                mesh_data->compute_normals();
            }

            if (options.progress) {
                options.progress(100.0f, "Mesh loading complete");
            }

            const auto end_time = std::chrono::high_resolution_clock::now();
            const auto load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

            LOG_INFO("Loaded PLY mesh (fast path): {} vertices, {} faces in {}ms",
                     mesh_data->vertex_count(), mesh_data->face_count(), load_time.count());

            out_result = LoadResult{
                .data = std::move(mesh_data),
                .scene_center = Tensor::zeros({3}, Device::CPU),
                .loader_used = "Mesh",
                .load_time = load_time,
                .warnings = {},
                .georeference = std::nullopt};
            return true;
        }

    } // namespace

    Result<LoadResult> MeshLoader::load(
        const std::filesystem::path& path,
        const LoadOptions& options) {

        const auto start_time = std::chrono::high_resolution_clock::now();
        const auto path_str = lfs::core::path_to_utf8(path);

        if (options.progress) {
            options.progress(0.0f, "Loading mesh file...");
        }

        if (!lfs::core::native_fs::exists(path)) {
            return make_error(ErrorCode::PATH_NOT_FOUND, "Mesh file does not exist", path);
        }

        if (is_cancelled(options)) {
            return make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
        }

        {
            Result<LoadResult> fast_result;
            if (try_load_glb_fast(path, options, start_time, fast_result) ||
                try_load_binary_ply_mesh_fast(path, options, start_time, fast_result)) {
                return fast_result;
            }
        }

        constexpr unsigned int IMPORT_FLAGS =
            aiProcess_Triangulate |
            aiProcess_GenSmoothNormals |
            aiProcess_CalcTangentSpace |
            aiProcess_JoinIdenticalVertices |
            aiProcess_FlipUVs |
            aiProcess_SortByPType;
        constexpr unsigned int GEOMETRY_IMPORT_FLAGS =
            aiProcess_Triangulate |
            aiProcess_JoinIdenticalVertices |
            aiProcess_SortByPType;

        Assimp::Importer importer;
        auto* progress_handler = new AssimpProgressAdapter(options);
        importer.SetProgressHandler(progress_handler);
        const aiScene* scene = importer.ReadFile(
            lfs::core::path_to_native_utf8(path), options.mesh_geometry_only ? GEOMETRY_IMPORT_FLAGS : IMPORT_FLAGS);

        if (progress_handler->cancelled() || is_cancelled(options)) {
            return make_error(ErrorCode::CANCELLED, "Mesh loading cancelled", path);
        }

        if (!scene || (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) || !scene->mRootNode) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Assimp failed: {}", importer.GetErrorString()), path);
        }

        // Pre-validate Assimp node hierarchy and aggregate geometry budgets BEFORE allocating
        // materials, sub-meshes, or transformed vertex buffers.
        {
            std::string precheck_error;
            size_t pre_nodes = 0;
            size_t pre_edges = 0;
            size_t pre_instances = 0;
            uint64_t pre_verts = 0;
            uint64_t pre_faces = 0;
            const auto precheck = [&](auto&& self, const aiNode* node, const size_t depth) -> void {
                if (!node || !precheck_error.empty())
                    return;
                if (depth > kMaxSceneNodeDepth) {
                    precheck_error = "Mesh node hierarchy exceeds maximum nesting depth";
                    return;
                }
                if (++pre_nodes > kMaxSceneVisitedNodes) {
                    precheck_error = "Mesh node hierarchy exceeds maximum visited node budget";
                    return;
                }
                for (unsigned int i = 0; i < node->mNumMeshes; ++i) {
                    const unsigned int midx = node->mMeshes[i];
                    if (midx >= scene->mNumMeshes || !scene->mMeshes[midx]) {
                        precheck_error = "Assimp scene references invalid mesh index";
                        return;
                    }
                    const aiMesh* am = scene->mMeshes[midx];
                    if (am->mNumVertices == 0)
                        continue;
                    if (++pre_instances > kMaxMeshInstances) {
                        precheck_error = "Mesh exceeds maximum instance count limit";
                        return;
                    }
                    if (am->mNumVertices > kMaxTotalMeshVertices - pre_verts ||
                        am->mNumFaces > kMaxTotalMeshFaces - pre_faces ||
                        pre_verts + am->mNumVertices > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                        precheck_error = "Mesh aggregate geometry exceeds safety limits";
                        return;
                    }
                    pre_verts += am->mNumVertices;
                    pre_faces += am->mNumFaces;
                }
                for (unsigned int i = 0; i < node->mNumChildren; ++i) {
                    if (++pre_edges > kMaxSceneTraversedEdges) {
                        precheck_error = "Mesh node hierarchy exceeds maximum edge budget";
                        return;
                    }
                    self(self, node->mChildren[i], depth + 1);
                    if (!precheck_error.empty())
                        return;
                }
            };
            precheck(precheck, scene->mRootNode, 0);
            if (!precheck_error.empty()) {
                return make_error(ErrorCode::CORRUPTED_DATA, precheck_error, path);
            }
        }

        if (options.progress) {
            options.progress(30.0f, "Processing meshes...");
        }

        LOG_INFO("Mesh file: {} meshes, {} materials, {} embedded textures",
                 scene->mNumMeshes, scene->mNumMaterials, scene->mNumTextures);

        std::vector<Material> materials;
        materials.reserve(scene->mNumMaterials);
        for (unsigned int i = 0; i < scene->mNumMaterials; ++i) {
            materials.push_back(extract_material(scene->mMaterials[i]));
            LOG_DEBUG("  material[{}]: name='{}', albedo_path='{}', normal_path='{}', mr_path='{}'",
                      i, materials.back().name, materials.back().albedo_tex_path,
                      materials.back().normal_tex_path, materials.back().metallic_roughness_tex_path);
        }

        std::vector<MeshData> sub_meshes;
        std::vector<unsigned int> mesh_material_indices;
        sub_meshes.reserve(std::min<size_t>(scene->mNumMeshes, kMaxMeshInstances));
        mesh_material_indices.reserve(std::min<size_t>(scene->mNumMeshes, kMaxMeshInstances));
        const bool srgb_colors = vertex_colors_are_srgb(path);
        std::string assimp_limit_error;
        uint64_t assimp_total_verts = 0;
        uint64_t assimp_total_faces = 0;
        const auto append_mesh = [&](const unsigned int i, const aiMatrix4x4& transform) -> bool {
            if (i >= scene->mNumMeshes || !scene->mMeshes[i]) {
                assimp_limit_error = "Assimp scene references invalid mesh index";
                return false;
            }
            const aiMesh* am = scene->mMeshes[i];
            if (am->mNumVertices == 0)
                return true;
            if (sub_meshes.size() >= kMaxMeshInstances) {
                assimp_limit_error = "Mesh exceeds maximum instance count limit";
                return false;
            }
            if (am->mNumVertices > kMaxTotalMeshVertices - assimp_total_verts ||
                am->mNumFaces > kMaxTotalMeshFaces - assimp_total_faces ||
                assimp_total_verts + am->mNumVertices > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                assimp_limit_error = "Mesh aggregate geometry exceeds safety limits";
                return false;
            }
            assimp_total_verts += am->mNumVertices;
            assimp_total_faces += am->mNumFaces;
            sub_meshes.push_back(convert_ai_mesh(am, options.mesh_geometry_only, srgb_colors, transform));
            mesh_material_indices.push_back(am->mMaterialIndex);
            LOG_DEBUG("  mesh[{}]: {} verts, {} faces, material_index={}",
                      i, am->mNumVertices, am->mNumFaces, am->mMaterialIndex);
            return true;
        };
        // Traverse the validated node hierarchy and bake each instance's world placement
        // into the merged mesh in both full and geometry-only modes (never letting Assimp's
        // PreTransformVertices expand unbounded DAGs prior to validation).
        {
            size_t visited_nodes = 0;
            size_t traversed_edges = 0;
            const auto visit = [&](auto&& self, const aiNode* node, const aiMatrix4x4& parent,
                                   const size_t depth) -> void {
                if (!node || !assimp_limit_error.empty())
                    return;
                if (depth > kMaxSceneNodeDepth) {
                    assimp_limit_error = "Mesh node hierarchy exceeds maximum nesting depth";
                    return;
                }
                if (++visited_nodes > kMaxSceneVisitedNodes) {
                    assimp_limit_error = "Mesh node hierarchy exceeds maximum visited node budget";
                    return;
                }
                const aiMatrix4x4 world = parent * node->mTransformation;
                for (unsigned int i = 0; i < node->mNumMeshes; ++i) {
                    if (!append_mesh(node->mMeshes[i], world))
                        return;
                }
                for (unsigned int i = 0; i < node->mNumChildren; ++i) {
                    if (++traversed_edges > kMaxSceneTraversedEdges) {
                        assimp_limit_error = "Mesh node hierarchy exceeds maximum edge budget";
                        return;
                    }
                    self(self, node->mChildren[i], world, depth + 1);
                    if (!assimp_limit_error.empty())
                        return;
                }
            };
            visit(visit, scene->mRootNode, aiMatrix4x4(), 0);
        }
        if (!assimp_limit_error.empty()) {
            return make_error(ErrorCode::CORRUPTED_DATA, assimp_limit_error, path);
        }

        if (std::none_of(sub_meshes.begin(), sub_meshes.end(),
                         [](const MeshData& mesh) { return mesh.face_count() > 0; })) {
            const auto& localization = lfs::event::LocalizationManager::getInstance();
            return make_error(ErrorCode::CORRUPTED_DATA,
                              localization.hasKey("io.mesh_no_triangle_faces")
                                  ? LOC("io.mesh_no_triangle_faces")
                                  : "The mesh file contains no triangle faces.",
                              path);
        }

        for (auto& mesh : sub_meshes) {
            auto vertices = mesh.vertices.accessor<float, 2>();
            for (int64_t i = 0; i < mesh.vertex_count(); ++i) {
                if (!std::isfinite(vertices(i, 0)) || !std::isfinite(vertices(i, 1)) ||
                    !std::isfinite(vertices(i, 2))) {
                    const auto& localization = lfs::event::LocalizationManager::getInstance();
                    return make_error(ErrorCode::CORRUPTED_DATA,
                                      localization.hasKey("io.mesh_nonfinite_vertices")
                                          ? LOC("io.mesh_nonfinite_vertices")
                                          : "Mesh contains non-finite vertex coordinates.",
                                      path);
                }
            }
        }

        if (options.progress) {
            options.progress(50.0f, "Loading textures...");
        }

        const auto model_dir = path.parent_path();
        mesh::TextureLoader tex_loader;
        std::vector<lfs::core::TextureImage> texture_images;

        auto load_texture = [&](const std::string& tex_path) -> uint32_t {
            if (tex_path.empty())
                return 0;

            if (tex_path[0] == '*') {
                unsigned int embed_idx = 0;
                const char* begin = tex_path.data() + 1;
                const char* end = tex_path.data() + tex_path.size();
                const auto parsed = std::from_chars(begin, end, embed_idx);
                if (parsed.ec != std::errc{} || parsed.ptr != end)
                    return 0;
                if (embed_idx < scene->mNumTextures) {
                    const auto* ai_tex = scene->mTextures[embed_idx];
                    constexpr unsigned int kMaxEmbeddedTexBytes = 256u * 1024u * 1024u;
                    if (!ai_tex || !ai_tex->pcData || ai_tex->mHeight != 0 ||
                        ai_tex->mWidth == 0 || ai_tex->mWidth > kMaxEmbeddedTexBytes) {
                        return 0;
                    }
                    auto td = tex_loader.load_from_memory(
                        reinterpret_cast<const uint8_t*>(ai_tex->pcData), ai_tex->mWidth);
                    if (!td.pixels.empty()) {
                        lfs::core::TextureImage img;
                        img.pixels = std::move(td.pixels);
                        img.width = td.width;
                        img.height = td.height;
                        img.channels = td.channels;
                        texture_images.push_back(std::move(img));
                        return static_cast<uint32_t>(texture_images.size());
                    }
                }
                return 0;
            }

            const auto full_path = model_dir / tex_path;
            const auto* td = tex_loader.load_from_file(full_path);
            if (td) {
                lfs::core::TextureImage img;
                img.pixels = td->pixels;
                img.width = td->width;
                img.height = td->height;
                img.channels = td->channels;
                texture_images.push_back(std::move(img));
                return static_cast<uint32_t>(texture_images.size());
            }
            return 0;
        };

        for (size_t mi = 0; mi < materials.size() && !options.mesh_geometry_only; ++mi) {
            auto& mat = materials[mi];
            mat.albedo_tex = load_texture(mat.albedo_tex_path);
            mat.normal_tex = load_texture(mat.normal_tex_path);
            mat.metallic_roughness_tex = load_texture(mat.metallic_roughness_tex_path);
            LOG_DEBUG("  material[{}] textures: albedo={}, normal={}, mr={}",
                      mi, mat.albedo_tex, mat.normal_tex, mat.metallic_roughness_tex);
        }

        if (options.progress) {
            options.progress(70.0f, "Merging mesh data...");
        }

        auto mesh_data = std::make_shared<MeshData>(merge_meshes(std::move(sub_meshes), mesh_material_indices));
        mesh_data->materials = std::move(materials);
        mesh_data->texture_images = std::move(texture_images);

        if (!options.mesh_geometry_only && !mesh_data->has_normals()) {
            mesh_data->compute_normals();
        }

        if (options.progress) {
            options.progress(100.0f, "Mesh loading complete");
        }

        const auto end_time = std::chrono::high_resolution_clock::now();
        const auto load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

        LOG_INFO("Loaded mesh: {} vertices, {} faces in {}ms",
                 mesh_data->vertex_count(), mesh_data->face_count(), load_time.count());

        LoadResult result{
            .data = std::move(mesh_data),
            .scene_center = Tensor::zeros({3}, Device::CPU),
            .loader_used = name(),
            .load_time = load_time,
            .warnings = {},
            .georeference = std::nullopt};

        return result;
    }

    bool MeshLoader::canLoad(const std::filesystem::path& path) const {
        if (!lfs::core::native_fs::exists(path) || lfs::core::native_fs::is_directory(path)) {
            return false;
        }

        auto ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        for (const auto& e : MESH_EXTENSIONS) {
            if (ext == e)
                return true;
        }
        return false;
    }

    std::string MeshLoader::name() const {
        return "Mesh";
    }

    std::vector<std::string> MeshLoader::supportedExtensions() const {
        std::vector<std::string> result;
        result.reserve(MESH_EXTENSIONS.size() * 2);
        for (const auto& ext : MESH_EXTENSIONS) {
            result.emplace_back(ext);
            std::string upper(ext);
            std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
            result.push_back(std::move(upper));
        }
        return result;
    }

    int MeshLoader::priority() const {
        return 5;
    }

    bool is_mesh_file(const std::filesystem::path& filepath) {
        auto ext = lfs::core::path_to_utf8(filepath.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".ply")
            return ply_has_faces(filepath);
        if (ext == ".glb")
            return lfs::core::native_fs::exists(filepath) && !is_spz_glb(filepath);
        return lfs::core::native_fs::exists(filepath) && std::ranges::find(MESH_EXTENSIONS, ext) != MESH_EXTENSIONS.end();
    }

} // namespace lfs::io
