/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_mesh.hpp"
#include "openmesh/circulator.hpp"
#include "openmesh/decimater.hpp"
#include "openmesh/handles.hpp"
#include "openmesh/io.hpp"
#include "openmesh/iterator.hpp"
#include "openmesh/mesh.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <tuple>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace lfs::python {

    using namespace openmesh_bindings;
    namespace OM = OpenMesh;

    namespace {

        void validate_mesh_tensor(const core::Tensor& tensor, const char* field, core::DataType dtype,
                                  int64_t columns, const char* shape, bool optional, int64_t rows = -1) {
            if (optional && (!tensor.is_valid() || tensor.numel() == 0)) {
                return;
            }
            if (!tensor.is_valid() || tensor.ndim() != 2 || tensor.shape()[1] != columns || tensor.dtype() != dtype ||
                (rows >= 0 && tensor.shape()[0] != rows)) {
                const char* type = dtype == core::DataType::Float32 ? "float32" : "int32";
                throw std::invalid_argument(std::format("MeshData {} must be a {} tensor with shape {}", field, type,
                                                        shape));
            }
        }

        void validate_unit_float(float value, const char* field) {
            if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
                throw std::invalid_argument(std::format("Material {} must be finite and in [0, 1]", field));
            }
        }

        void validate_non_negative_vec3(const glm::vec3& v, const char* field) {
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) ||
                v.x < 0.0f || v.y < 0.0f || v.z < 0.0f) {
                throw std::invalid_argument(std::format("Material {} components must be finite and >= 0", field));
            }
        }

        void validate_finite_vec4(const glm::vec4& v, const char* field) {
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) || !std::isfinite(v.w) ||
                v.x < 0.0f || v.y < 0.0f || v.z < 0.0f || v.w < 0.0f) {
                throw std::invalid_argument(std::format("Material {} components must be finite and >= 0", field));
            }
        }

        glm::vec4 parse_color4(const nb::sequence& seq, const char* field) {
            const size_t n = nb::len(seq);
            if (n != 3 && n != 4) {
                throw std::invalid_argument(std::format("Material {} must have 3 (RGB) or 4 (RGBA) elements", field));
            }
            const glm::vec4 v(
                nb::cast<float>(seq[0]),
                nb::cast<float>(seq[1]),
                nb::cast<float>(seq[2]),
                n == 4 ? nb::cast<float>(seq[3]) : 1.0f);
            validate_finite_vec4(v, field);
            return v;
        }

        glm::vec3 parse_vec3(const nb::sequence& seq, const char* field) {
            if (nb::len(seq) != 3) {
                throw std::invalid_argument(std::format("Material {} must have 3 elements", field));
            }
            const glm::vec3 v(
                nb::cast<float>(seq[0]),
                nb::cast<float>(seq[1]),
                nb::cast<float>(seq[2]));
            validate_non_negative_vec3(v, field);
            return v;
        }

        void validate_material_values(const core::Material& mat) {
            validate_finite_vec4(mat.base_color, "base_color");
            validate_non_negative_vec3(mat.emissive, "emissive");
            validate_unit_float(mat.metallic, "metallic");
            validate_unit_float(mat.roughness, "roughness");
            validate_unit_float(mat.ao, "ao");
            validate_unit_float(mat.alpha_cutoff, "alpha_cutoff");
        }

        void validate_submesh_entry(const core::Submesh& sm, size_t total_indices, size_t max_materials) {
            if (sm.index_count == 0 || (sm.index_count % 3) != 0) {
                throw std::invalid_argument("Submesh index_count must be a positive multiple of 3");
            }
            if (sm.start_index > total_indices || sm.index_count > total_indices - sm.start_index) {
                throw std::invalid_argument(std::format(
                    "Submesh range [{}, {}) exceeds total index count {}",
                    sm.start_index, sm.start_index + sm.index_count, total_indices));
            }
            if (sm.material_index >= max_materials) {
                throw std::invalid_argument(std::format(
                    "Submesh material_index {} out of range for {} material(s)",
                    sm.material_index, max_materials));
            }
        }

    } // namespace

    core::TextureImage tensor_to_texture_image(const core::Tensor& tensor, const char* field_name) {
        if (!tensor.is_valid() || (tensor.ndim() != 2 && tensor.ndim() != 3)) {
            throw std::invalid_argument(std::format(
                "{} must be a uint8 or float32 tensor with shape [H, W] or [H, W, C] (C in 1..4)",
                field_name));
        }

        const size_t height = tensor.shape()[0];
        const size_t width = tensor.shape()[1];
        const size_t channels = tensor.ndim() == 2 ? 1 : tensor.shape()[2];

        constexpr size_t kMaxTextureDim = 16384;
        if (height == 0 || width == 0 || height > kMaxTextureDim || width > kMaxTextureDim ||
            channels < 1 || channels > 4) {
            throw std::invalid_argument(std::format(
                "{} must have shape [H, W] or [H, W, C] with 1 <= H, W <= {} and C in 1..4",
                field_name, kMaxTextureDim));
        }

        if (tensor.dtype() != core::DataType::UInt8 && tensor.dtype() != core::DataType::Float32) {
            throw std::invalid_argument(std::format("{} must have dtype uint8 or float32", field_name));
        }

        auto cpu = tensor.to(core::Device::CPU).contiguous();
        const size_t total = height * width * channels;
        core::TextureImage image;
        image.width = static_cast<int>(width);
        image.height = static_cast<int>(height);
        image.channels = static_cast<int>(channels);
        image.pixels.resize(total);

        if (cpu.dtype() == core::DataType::UInt8) {
            std::memcpy(image.pixels.data(), cpu.ptr<uint8_t>(), total);
        } else {
            const float* src = cpu.ptr<float>();
            for (size_t i = 0; i < total; ++i) {
                const float v = src[i];
                if (!std::isfinite(v)) {
                    image.pixels[i] = 0;
                } else {
                    const float clamped = std::clamp(v, 0.0f, 1.0f);
                    image.pixels[i] = static_cast<uint8_t>(std::lround(clamped * 255.0f));
                }
            }
        }

        return image;
    }

    void validate_mesh_pbr_metadata(const core::MeshData& mesh) {
        const size_t tex_count = mesh.texture_images.size();
        for (size_t i = 0; i < mesh.materials.size(); ++i) {
            const auto& mat = mesh.materials[i];
            validate_material_values(mat);
            const auto check_tex = [i, tex_count](uint32_t id, const char* slot) {
                if (id > tex_count) {
                    throw std::invalid_argument(std::format(
                        "Material {} {} texture ID {} out of range (mesh has {} texture(s))",
                        i, slot, id, tex_count));
                }
            };
            check_tex(mat.albedo_tex, "albedo_tex");
            check_tex(mat.normal_tex, "normal_tex");
            check_tex(mat.metallic_roughness_tex, "metallic_roughness_tex");
        }

        const size_t total_indices = static_cast<size_t>(mesh.face_count()) * 3u;
        const size_t max_materials = std::max<size_t>(mesh.materials.size(), 1u);
        for (const auto& sm : mesh.submeshes) {
            validate_submesh_entry(sm, total_indices, max_materials);
        }
    }

    void PyMeshData::set_vertices(const PyTensor& t) {
        validate_mesh_tensor(t.tensor(), "vertices", core::DataType::Float32, 3, "[V, 3]", false);
        data_->vertices = t.tensor();
        data_->mark_dirty();
    }

    void PyMeshData::set_normals(const PyTensor& t) {
        validate_mesh_tensor(t.tensor(), "normals", core::DataType::Float32, 3, "[V, 3]", true,
                             data_->vertex_count());
        data_->normals = t.tensor();
        data_->mark_dirty();
    }

    void PyMeshData::set_tangents(const PyTensor& t) {
        validate_mesh_tensor(t.tensor(), "tangents", core::DataType::Float32, 4, "[V, 4]", true,
                             data_->vertex_count());
        data_->tangents = t.tensor();
        data_->mark_dirty();
    }

    void PyMeshData::set_indices(const PyTensor& t) {
        validate_mesh_tensor(t.tensor(), "indices", core::DataType::Int32, 3, "[F, 3]", false);
        data_->indices = t.tensor();
        data_->mark_dirty();
    }

    void PyMeshData::set_texcoords(const PyTensor& t) {
        validate_mesh_tensor(t.tensor(), "texcoords", core::DataType::Float32, 2, "[V, 2]", true,
                             data_->vertex_count());
        data_->texcoords = t.tensor();
        data_->mark_dirty();
    }

    void PyMeshData::set_colors(const PyTensor& t) {
        validate_mesh_tensor(t.tensor(), "colors", core::DataType::Float32, 4, "[V, 4]", true,
                             data_->vertex_count());
        data_->colors = t.tensor();
        data_->mark_dirty();
    }

    uint32_t PyMeshData::add_texture(const PyTensor& t) {
        auto image = tensor_to_texture_image(t.tensor(), "MeshData texture");
        data_->texture_images.push_back(std::move(image));
        data_->mark_dirty();
        return static_cast<uint32_t>(data_->texture_images.size());
    }

    PyTensor PyMeshData::get_texture(uint32_t tex_id) const {
        if (tex_id == 0 || tex_id > data_->texture_images.size()) {
            throw nb::index_error(std::format(
                                      "Texture ID {} out of range (valid 1..{})",
                                      tex_id, data_->texture_images.size())
                                      .c_str());
        }
        const auto& img = data_->texture_images[static_cast<size_t>(tex_id) - 1u];
        const size_t expected =
            static_cast<size_t>(img.height) * static_cast<size_t>(img.width) * static_cast<size_t>(img.channels);
        if (img.width <= 0 || img.height <= 0 || img.channels <= 0 || img.pixels.size() != expected) {
            throw std::runtime_error(std::format("Texture ID {} has inconsistent image buffer dimensions", tex_id));
        }
        auto out = core::Tensor::empty(
            {static_cast<size_t>(img.height), static_cast<size_t>(img.width), static_cast<size_t>(img.channels)},
            core::Device::CPU, core::DataType::UInt8);
        std::memcpy(out.ptr<uint8_t>(), img.pixels.data(), expected);
        return PyTensor(std::move(out), false);
    }

    void PyMeshData::clear_textures() {
        data_->texture_images.clear();
        data_->mark_dirty();
    }

    size_t PyMeshData::add_material(const core::Material& material) {
        validate_material_values(material);
        data_->materials.push_back(material);
        data_->mark_dirty();
        return data_->materials.size() - 1u;
    }

    void PyMeshData::set_materials(std::vector<core::Material> materials) {
        for (const auto& mat : materials) {
            validate_material_values(mat);
        }
        data_->materials = std::move(materials);
        data_->mark_dirty();
    }

    void PyMeshData::clear_materials() {
        data_->materials.clear();
        data_->mark_dirty();
    }

    void PyMeshData::add_submesh(size_t start_index, size_t index_count, size_t material_index) {
        const core::Submesh sm{start_index, index_count, material_index};
        const size_t total_indices = static_cast<size_t>(data_->face_count()) * 3u;
        const size_t max_materials = std::max<size_t>(data_->materials.size(), 1u);
        validate_submesh_entry(sm, total_indices, max_materials);
        data_->submeshes.push_back(sm);
        data_->mark_dirty();
    }

    void PyMeshData::set_submeshes(std::vector<core::Submesh> submeshes) {
        const size_t total_indices = static_cast<size_t>(data_->face_count()) * 3u;
        const size_t max_materials = std::max<size_t>(data_->materials.size(), 1u);
        for (const auto& sm : submeshes) {
            validate_submesh_entry(sm, total_indices, max_materials);
        }
        data_->submeshes = std::move(submeshes);
        data_->mark_dirty();
    }

    void PyMeshData::clear_submeshes() {
        data_->submeshes.clear();
        data_->mark_dirty();
    }

    PyMeshData PyMeshData::to_device(const std::string& device) const {
        core::Device target;
        if (device == "cuda" || device == "gpu") {
            target = core::Device::GPU;
        } else if (device == "cpu") {
            target = core::Device::CPU;
        } else {
            throw std::invalid_argument("Unknown device: " + device);
        }
        return PyMeshData(std::make_shared<core::MeshData>(data_->to(target)));
    }

    std::string PyMeshData::repr() const {
        return std::format("MeshData(vertices={}, faces={}, normals={}, texcoords={}, materials={}, textures={})",
                           vertex_count(), face_count(), has_normals(), has_texcoords(),
                           material_count(), texture_count());
    }

    namespace {

        PyMeshData trimesh_to_mesh_data(const TriMesh& mesh) {
            using core::DataType;
            using core::Device;
            using core::Tensor;

            const auto nv = static_cast<int64_t>(mesh.n_vertices());
            const auto nf = static_cast<int64_t>(mesh.n_faces());

            auto verts = Tensor::empty({size_t(nv), size_t(3)}, Device::CPU, DataType::Float32);
            auto vacc = verts.accessor<float, 2>();
            for (auto vh : mesh.all_vertices()) {
                const auto p = mesh.point(vh);
                vacc(vh.idx(), 0) = static_cast<float>(p[0]);
                vacc(vh.idx(), 1) = static_cast<float>(p[1]);
                vacc(vh.idx(), 2) = static_cast<float>(p[2]);
            }

            auto idx = Tensor::empty({size_t(nf), size_t(3)}, Device::CPU, DataType::Int32);
            auto iacc = idx.accessor<int32_t, 2>();
            for (auto fh : mesh.all_faces()) {
                auto fv = mesh.cfv_iter(fh);
                iacc(fh.idx(), 0) = fv->idx();
                ++fv;
                iacc(fh.idx(), 1) = fv->idx();
                ++fv;
                iacc(fh.idx(), 2) = fv->idx();
            }

            auto data = std::make_shared<core::MeshData>(std::move(verts), std::move(idx));

            if (mesh.has_vertex_normals()) {
                data->normals =
                    Tensor::empty({size_t(nv), size_t(3)}, Device::CPU, DataType::Float32);
                auto nacc = data->normals.accessor<float, 2>();
                for (auto vh : mesh.all_vertices()) {
                    const auto n = mesh.normal(vh);
                    nacc(vh.idx(), 0) = static_cast<float>(n[0]);
                    nacc(vh.idx(), 1) = static_cast<float>(n[1]);
                    nacc(vh.idx(), 2) = static_cast<float>(n[2]);
                }
            }

            if (mesh.has_vertex_texcoords2D()) {
                data->texcoords =
                    Tensor::empty({size_t(nv), size_t(2)}, Device::CPU, DataType::Float32);
                auto tacc = data->texcoords.accessor<float, 2>();
                for (auto vh : mesh.all_vertices()) {
                    const auto t = mesh.texcoord2D(vh);
                    tacc(vh.idx(), 0) = static_cast<float>(t[0]);
                    tacc(vh.idx(), 1) = static_cast<float>(t[1]);
                }
            }

            if (mesh.has_vertex_colors()) {
                data->colors =
                    Tensor::empty({size_t(nv), size_t(4)}, Device::CPU, DataType::Float32);
                auto cacc = data->colors.accessor<float, 2>();
                for (auto vh : mesh.all_vertices()) {
                    const auto c = mesh.color(vh);
                    cacc(vh.idx(), 0) = c[0];
                    cacc(vh.idx(), 1) = c[1];
                    cacc(vh.idx(), 2) = c[2];
                    cacc(vh.idx(), 3) = c[3];
                }
            }

            return PyMeshData(std::move(data));
        }

        TriMesh mesh_data_to_trimesh(const PyMeshData& md) {
            TriMesh mesh;
            const auto& d = *md.data();
            d.validate_indices();

            auto cpu_verts = d.vertices.to(core::Device::CPU).contiguous();
            auto vacc = cpu_verts.accessor<float, 2>();
            const int64_t nv = d.vertex_count();

            for (int64_t i = 0; i < nv; ++i) {
                mesh.add_vertex(TriMesh::Point(static_cast<double>(vacc(i, 0)),
                                               static_cast<double>(vacc(i, 1)),
                                               static_cast<double>(vacc(i, 2))));
            }

            if (d.face_count() > 0) {
                assert(d.indices.shape()[1] == 3);
                auto cpu_idx = d.indices.to(core::Device::CPU).contiguous();
                auto iacc = cpu_idx.accessor<int32_t, 2>();
                const int64_t nf = d.face_count();

                for (int64_t i = 0; i < nf; ++i) {
                    assert(iacc(i, 0) >= 0 && iacc(i, 0) < nv);
                    assert(iacc(i, 1) >= 0 && iacc(i, 1) < nv);
                    assert(iacc(i, 2) >= 0 && iacc(i, 2) < nv);
                    mesh.add_face(OM::VertexHandle(iacc(i, 0)), OM::VertexHandle(iacc(i, 1)),
                                  OM::VertexHandle(iacc(i, 2)));
                }
            }

            if (d.has_normals()) {
                mesh.request_vertex_normals();
                auto cpu_norms = d.normals.to(core::Device::CPU).contiguous();
                auto nacc = cpu_norms.accessor<float, 2>();
                for (auto vh : mesh.vertices()) {
                    mesh.set_normal(vh,
                                    TriMesh::Normal(static_cast<double>(nacc(vh.idx(), 0)),
                                                    static_cast<double>(nacc(vh.idx(), 1)),
                                                    static_cast<double>(nacc(vh.idx(), 2))));
                }
            }

            if (d.has_texcoords()) {
                mesh.request_vertex_texcoords2D();
                auto cpu_tc = d.texcoords.to(core::Device::CPU).contiguous();
                auto tacc = cpu_tc.accessor<float, 2>();
                for (auto vh : mesh.vertices()) {
                    mesh.set_texcoord2D(
                        vh, TriMesh::TexCoord2D(static_cast<double>(tacc(vh.idx(), 0)),
                                                static_cast<double>(tacc(vh.idx(), 1))));
                }
            }

            if (d.has_colors()) {
                mesh.request_vertex_colors();
                auto cpu_colors = d.colors.to(core::Device::CPU).contiguous();
                auto cacc = cpu_colors.accessor<float, 2>();
                for (auto vh : mesh.vertices()) {
                    mesh.set_color(vh, TriMesh::Color(cacc(vh.idx(), 0), cacc(vh.idx(), 1),
                                                      cacc(vh.idx(), 2), cacc(vh.idx(), 3)));
                }
            }

            return mesh;
        }

        PyMeshData read_mesh_data(const std::string& path) {
            TriMesh mesh;
            mesh.request_vertex_normals();
            mesh.request_vertex_texcoords2D();
            mesh.request_vertex_colors();

            OM::IO::Options opts;
            opts += OM::IO::Options::VertexNormal;
            opts += OM::IO::Options::VertexTexCoord;
            opts += OM::IO::Options::VertexColor;

            if (!OM::IO::read_mesh(mesh, path, opts)) {
                throw std::runtime_error("Failed to read mesh: " + path);
            }

            if (!opts.check(OM::IO::Options::VertexNormal)) {
                mesh.request_face_normals();
                mesh.update_normals();
                mesh.release_face_normals();
            }

            return trimesh_to_mesh_data(mesh);
        }

        void write_mesh_data(const PyMeshData& md, const std::string& path) {
            auto mesh = mesh_data_to_trimesh(md);
            if (!OM::IO::write_mesh(mesh, path)) {
                throw std::runtime_error("Failed to write mesh: " + path);
            }
        }

    } // namespace

    void register_mesh(nb::module_& m) {
        nb::enum_<core::AlphaMode>(m, "AlphaMode", "Material alpha blending mode")
            .value("Opaque", core::AlphaMode::Opaque)
            .value("Mask", core::AlphaMode::Mask)
            .value("Blend", core::AlphaMode::Blend);

        nb::class_<core::Material>(m, "Material", "PBR metallic-roughness material for MeshData")
            .def(
                "__init__",
                [](core::Material* self,
                   std::string name,
                   std::optional<nb::sequence> base_color,
                   std::optional<nb::sequence> emissive,
                   float metallic,
                   float roughness,
                   float ao,
                   uint32_t albedo_tex,
                   uint32_t normal_tex,
                   uint32_t metallic_roughness_tex,
                   bool double_sided,
                   core::AlphaMode alpha_mode,
                   float alpha_cutoff) {
                    core::Material mat;
                    mat.name = std::move(name);
                    if (base_color) {
                        mat.base_color = parse_color4(*base_color, "base_color");
                    }
                    if (emissive) {
                        mat.emissive = parse_vec3(*emissive, "emissive");
                    }
                    mat.metallic = metallic;
                    mat.roughness = roughness;
                    mat.ao = ao;
                    mat.albedo_tex = albedo_tex;
                    mat.normal_tex = normal_tex;
                    mat.metallic_roughness_tex = metallic_roughness_tex;
                    mat.double_sided = double_sided;
                    mat.alpha_mode = alpha_mode;
                    mat.alpha_cutoff = alpha_cutoff;
                    validate_material_values(mat);
                    new (self) core::Material(std::move(mat));
                },
                nb::arg("name") = "",
                nb::arg("base_color") = nb::none(),
                nb::arg("emissive") = nb::none(),
                nb::arg("metallic") = 0.0f,
                nb::arg("roughness") = 1.0f,
                nb::arg("ao") = 1.0f,
                nb::arg("albedo_tex") = uint32_t{0},
                nb::arg("normal_tex") = uint32_t{0},
                nb::arg("metallic_roughness_tex") = uint32_t{0},
                nb::arg("double_sided") = false,
                nb::arg("alpha_mode") = core::AlphaMode::Opaque,
                nb::arg("alpha_cutoff") = 0.5f)
            .def_rw("name", &core::Material::name)
            .def_prop_rw(
                "base_color",
                [](const core::Material& mat) {
                    return std::make_tuple(mat.base_color.r, mat.base_color.g, mat.base_color.b, mat.base_color.a);
                },
                [](core::Material& mat, nb::sequence c) {
                    mat.base_color = parse_color4(c, "base_color");
                },
                "Linear RGB or RGBA base color factor (3-tuple defaults alpha to 1.0)")
            .def_prop_rw(
                "emissive",
                [](const core::Material& mat) {
                    return std::make_tuple(mat.emissive.r, mat.emissive.g, mat.emissive.b);
                },
                [](core::Material& mat, nb::sequence e) {
                    mat.emissive = parse_vec3(e, "emissive");
                },
                "Linear RGB emissive factor (r, g, b)")
            .def_prop_rw(
                "metallic",
                [](const core::Material& mat) { return mat.metallic; },
                [](core::Material& mat, float v) {
                    validate_unit_float(v, "metallic");
                    mat.metallic = v;
                },
                "Metallic factor in [0, 1]")
            .def_prop_rw(
                "roughness",
                [](const core::Material& mat) { return mat.roughness; },
                [](core::Material& mat, float v) {
                    validate_unit_float(v, "roughness");
                    mat.roughness = v;
                },
                "Roughness factor in [0, 1]")
            .def_prop_rw(
                "ao",
                [](const core::Material& mat) { return mat.ao; },
                [](core::Material& mat, float v) {
                    validate_unit_float(v, "ao");
                    mat.ao = v;
                },
                "Ambient occlusion factor in [0, 1]")
            .def_rw("albedo_tex", &core::Material::albedo_tex, "1-based texture ID in MeshData (0 = none)")
            .def_rw("normal_tex", &core::Material::normal_tex, "1-based tangent-space normal map ID in MeshData (0 = none)")
            .def_rw("metallic_roughness_tex", &core::Material::metallic_roughness_tex,
                    "1-based ORM texture ID in MeshData (R=AO, G=Roughness, B=Metallic; 0 = none)")
            .def_rw("double_sided", &core::Material::double_sided)
            .def_rw("alpha_mode", &core::Material::alpha_mode)
            .def_prop_rw(
                "alpha_cutoff",
                [](const core::Material& mat) { return mat.alpha_cutoff; },
                [](core::Material& mat, float v) {
                    validate_unit_float(v, "alpha_cutoff");
                    mat.alpha_cutoff = v;
                },
                "Alpha cutoff threshold for AlphaMode.Mask in [0, 1]")
            .def_prop_ro("has_albedo_texture", &core::Material::has_albedo_texture)
            .def_prop_ro("has_normal_texture", &core::Material::has_normal_texture)
            .def_prop_ro("has_metallic_roughness_texture", &core::Material::has_metallic_roughness_texture)
            .def("__repr__", [](const core::Material& mat) {
                return std::format(
                    "Material(name='{}', metallic={:.3g}, roughness={:.3g}, albedo_tex={}, normal_tex={}, metallic_roughness_tex={})",
                    mat.name, mat.metallic, mat.roughness,
                    mat.albedo_tex, mat.normal_tex, mat.metallic_roughness_tex);
            });

        nb::class_<core::Submesh>(m, "Submesh", "Index range within a MeshData bound to a material index")
            .def(nb::init<size_t, size_t, size_t>(),
                 nb::arg("start_index") = size_t{0},
                 nb::arg("index_count") = size_t{0},
                 nb::arg("material_index") = size_t{0})
            .def_rw("start_index", &core::Submesh::start_index)
            .def_rw("index_count", &core::Submesh::index_count)
            .def_rw("material_index", &core::Submesh::material_index)
            .def("__repr__", [](const core::Submesh& sm) {
                return std::format("Submesh(start_index={}, index_count={}, material_index={})",
                                   sm.start_index, sm.index_count, sm.material_index);
            });

        nb::class_<PyMeshData>(m, "MeshData")
            .def(
                "__init__",
                [](PyMeshData* self, const PyTensor& verts, const PyTensor& idx) {
                    new (self)
                        PyMeshData(std::make_shared<core::MeshData>(verts.tensor(), idx.tensor()));
                },
                nb::arg("vertices"), nb::arg("indices"))
            .def_prop_ro("vertices", &PyMeshData::vertices)
            .def_prop_ro("normals", &PyMeshData::normals)
            .def_prop_ro("tangents", &PyMeshData::tangents)
            .def_prop_ro("texcoords", &PyMeshData::texcoords)
            .def_prop_ro("colors", &PyMeshData::colors)
            .def_prop_ro("indices", &PyMeshData::indices)
            .def_prop_ro("vertex_count", &PyMeshData::vertex_count)
            .def_prop_ro("face_count", &PyMeshData::face_count)
            .def_prop_ro("has_normals", &PyMeshData::has_normals)
            .def_prop_ro("has_tangents", &PyMeshData::has_tangents)
            .def_prop_ro("has_texcoords", &PyMeshData::has_texcoords)
            .def_prop_ro("has_colors", &PyMeshData::has_colors)
            .def_prop_ro("texture_count", &PyMeshData::texture_count)
            .def_prop_ro("material_count", &PyMeshData::material_count)
            .def_prop_ro("submesh_count", &PyMeshData::submesh_count)
            .def_prop_rw("materials", &PyMeshData::materials, &PyMeshData::set_materials,
                         "List of PBR Material objects used by this mesh")
            .def_prop_rw("submeshes", &PyMeshData::submeshes, &PyMeshData::set_submeshes,
                         "List of Submesh index ranges assigning materials to triangle ranges")
            .def("set_vertices", &PyMeshData::set_vertices, nb::arg("tensor"))
            .def("set_normals", &PyMeshData::set_normals, nb::arg("tensor"))
            .def("set_tangents", &PyMeshData::set_tangents, nb::arg("tensor"))
            .def("set_indices", &PyMeshData::set_indices, nb::arg("tensor"))
            .def("set_texcoords", &PyMeshData::set_texcoords, nb::arg("tensor"))
            .def("set_colors", &PyMeshData::set_colors, nb::arg("tensor"))
            .def("compute_normals", &PyMeshData::compute_normals)
            .def("compute_tangents", &PyMeshData::compute_tangents,
                 "Compute [V, 4] tangent-space basis (xyz + handedness w) from vertices, normals, and texcoords")
            .def("add_texture", &PyMeshData::add_texture, nb::arg("tensor"),
                 "Attach a [H, W] or [H, W, C] (C in 1..4) uint8 or float32 [0, 1] tensor texture; returns 1-based texture ID")
            .def("get_texture", &PyMeshData::get_texture, nb::arg("tex_id"),
                 "Return the [H, W, C] uint8 CPU tensor for a 1-based texture ID")
            .def("clear_textures", &PyMeshData::clear_textures)
            .def("add_material", &PyMeshData::add_material, nb::arg("material"),
                 "Append a Material and return its 0-based material index")
            .def("clear_materials", &PyMeshData::clear_materials)
            .def("add_submesh", &PyMeshData::add_submesh,
                 nb::arg("start_index"), nb::arg("index_count"), nb::arg("material_index") = size_t{0},
                 "Append a Submesh range (index_count must be a positive multiple of 3)")
            .def("clear_submeshes", &PyMeshData::clear_submeshes)
            .def("to", &PyMeshData::to_device, nb::arg("device"))
            .def(
                "to_trimesh", [](const PyMeshData& md) { return mesh_data_to_trimesh(md); },
                "Convert to OpenMesh TriMesh for topology operations")
            .def("__repr__", &PyMeshData::repr);

        expose_handles(m);

        expose_mesh<TriMesh>(m, "TriMesh");
        expose_mesh<PolyMesh>(m, "PolyMesh");

        expose_iterator<OM::PolyConnectivity::VertexIter, &OM::ArrayKernel::n_vertices>(
            m, "VertexIter");
        expose_iterator<OM::PolyConnectivity::HalfedgeIter, &OM::ArrayKernel::n_halfedges>(
            m, "HalfedgeIter");
        expose_iterator<OM::PolyConnectivity::EdgeIter, &OM::ArrayKernel::n_edges>(m, "EdgeIter");
        expose_iterator<OM::PolyConnectivity::FaceIter, &OM::ArrayKernel::n_faces>(m, "FaceIter");

        expose_circulator<OM::PolyConnectivity::VertexVertexIter, OM::VertexHandle>(
            m, "VertexVertexIter");
        expose_circulator<OM::PolyConnectivity::VertexIHalfedgeIter, OM::VertexHandle>(
            m, "VertexIHalfedgeIter");
        expose_circulator<OM::PolyConnectivity::VertexOHalfedgeIter, OM::VertexHandle>(
            m, "VertexOHalfedgeIter");
        expose_circulator<OM::PolyConnectivity::VertexEdgeIter, OM::VertexHandle>(
            m, "VertexEdgeIter");
        expose_circulator<OM::PolyConnectivity::VertexFaceIter, OM::VertexHandle>(
            m, "VertexFaceIter");
        expose_circulator<OM::PolyConnectivity::FaceVertexIter, OM::FaceHandle>(
            m, "FaceVertexIter");
        expose_circulator<OM::PolyConnectivity::FaceHalfedgeIter, OM::FaceHandle>(
            m, "FaceHalfedgeIter");
        expose_circulator<OM::PolyConnectivity::FaceEdgeIter, OM::FaceHandle>(m, "FaceEdgeIter");
        expose_circulator<OM::PolyConnectivity::FaceFaceIter, OM::FaceHandle>(m, "FaceFaceIter");
        expose_circulator<OM::PolyConnectivity::HalfedgeLoopIter, OM::HalfedgeHandle>(
            m, "HalfedgeLoopIter");

        expose_io(m);

        expose_decimater<TriMesh>(m, "TriMesh");
        expose_decimater<PolyMesh>(m, "PolyMesh");

        m.def("to_mesh_data", &trimesh_to_mesh_data, nb::arg("trimesh"),
              "Convert TriMesh to tensor-backed MeshData");
        m.def("from_mesh_data", &mesh_data_to_trimesh, nb::arg("mesh_data"),
              "Convert MeshData to TriMesh");

        m.def("read_mesh", &read_mesh_data, nb::arg("path"),
              "Read a mesh file into MeshData (auto-computes normals if missing)");
        m.def("write_mesh", &write_mesh_data, nb::arg("mesh_data"), nb::arg("path"),
              "Write MeshData to a mesh file");
    }

} // namespace lfs::python
