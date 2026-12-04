/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/mesh_data.hpp"
#include "py_tensor.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <nanobind/nanobind.h>
#include <vector>

namespace nb = nanobind;

namespace lfs::python {

    core::TextureImage tensor_to_texture_image(const core::Tensor& tensor, const char* field_name = "texture");
    void validate_mesh_pbr_metadata(const core::MeshData& mesh);

    class PyMeshData {
    public:
        explicit PyMeshData(std::shared_ptr<core::MeshData> data)
            : data_(std::move(data)) {
            assert(data_);
        }

        PyTensor vertices() const { return PyTensor(data_->vertices, false); }
        PyTensor normals() const { return PyTensor(data_->normals, false); }
        PyTensor tangents() const { return PyTensor(data_->tangents, false); }
        PyTensor texcoords() const { return PyTensor(data_->texcoords, false); }
        PyTensor colors() const { return PyTensor(data_->colors, false); }
        PyTensor indices() const { return PyTensor(data_->indices, false); }

        int64_t vertex_count() const { return data_->vertex_count(); }
        int64_t face_count() const { return data_->face_count(); }
        bool has_normals() const { return data_->has_normals(); }
        bool has_tangents() const { return data_->has_tangents(); }
        bool has_texcoords() const { return data_->has_texcoords(); }
        bool has_colors() const { return data_->has_colors(); }

        void compute_normals() { data_->compute_normals(); }
        void compute_tangents() { data_->compute_tangents(); }

        PyMeshData to_device(const std::string& device) const;

        void set_vertices(const PyTensor& t);
        void set_normals(const PyTensor& t);
        void set_tangents(const PyTensor& t);
        void set_indices(const PyTensor& t);
        void set_texcoords(const PyTensor& t);
        void set_colors(const PyTensor& t);

        uint32_t add_texture(const PyTensor& t);
        PyTensor get_texture(uint32_t tex_id) const;
        void clear_textures();
        size_t texture_count() const { return data_->texture_images.size(); }

        size_t add_material(const core::Material& material);
        std::vector<core::Material> materials() const { return data_->materials; }
        void set_materials(std::vector<core::Material> materials);
        void clear_materials();
        size_t material_count() const { return data_->materials.size(); }

        void add_submesh(size_t start_index, size_t index_count, size_t material_index = 0);
        std::vector<core::Submesh> submeshes() const { return data_->submeshes; }
        void set_submeshes(std::vector<core::Submesh> submeshes);
        void clear_submeshes();
        size_t submesh_count() const { return data_->submeshes.size(); }

        std::shared_ptr<core::MeshData> data() const { return data_; }

        std::string repr() const;

    private:
        std::shared_ptr<core::MeshData> data_;
    };

    void register_mesh(nb::module_& m);

} // namespace lfs::python
