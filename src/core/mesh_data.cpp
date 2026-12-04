/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/mesh_data.hpp"
#include <OpenMesh/Core/Mesh/TriMesh_ArrayKernelT.hh>
#include <cassert>
#include <cmath>
#include <glm/glm.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lfs::core {

    using TriMesh = OpenMesh::TriMesh_ArrayKernelT<>;

    uint64_t MeshData::next_id() {
        static std::atomic<uint64_t> counter{0};
        return counter.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    MeshData::MeshData(Tensor verts, Tensor idx)
        : vertices(std::move(verts)),
          indices(std::move(idx)) {
        validate_indices();
    }

    void MeshData::validate_indices() const {
        if (!vertices.is_valid() || vertices.ndim() != 2 || vertices.shape()[1] != 3 ||
            vertices.dtype() != DataType::Float32) {
            throw std::invalid_argument("MeshData vertices must be a float32 tensor with shape [V, 3]");
        }
        if (!indices.is_valid() || indices.ndim() != 2 || indices.shape()[1] != 3 ||
            indices.dtype() != DataType::Int32) {
            throw std::invalid_argument("MeshData indices must be an int32 tensor with shape [F, 3]");
        }

        const int64_t vertex_count = vertices.shape()[0];
        auto cpu_indices = indices.to(Device::CPU).contiguous();
        auto accessor = cpu_indices.accessor<int32_t, 2>();
        for (int64_t face = 0; face < cpu_indices.shape()[0]; ++face) {
            const int32_t i0 = accessor(face, 0);
            const int32_t i1 = accessor(face, 1);
            const int32_t i2 = accessor(face, 2);
            if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count)
                throw std::invalid_argument("MeshData face index is outside the vertex range");
        }
    }

    void MeshData::compute_normals() {
        validate_indices();

        auto cpu_verts = vertices.to(Device::CPU).contiguous();
        auto cpu_idx = indices.to(Device::CPU).contiguous();
        const int64_t nv = vertex_count();
        const int64_t nf = face_count();

        TriMesh mesh;
        mesh.request_vertex_normals();
        mesh.request_face_normals();

        auto vacc = cpu_verts.accessor<float, 2>();
        std::vector<TriMesh::VertexHandle> vhandles(nv);
        for (int64_t i = 0; i < nv; ++i) {
            vhandles[i] = mesh.add_vertex(TriMesh::Point(vacc(i, 0), vacc(i, 1), vacc(i, 2)));
        }

        auto iacc = cpu_idx.accessor<int32_t, 2>();
        for (int64_t i = 0; i < nf; ++i) {
            const int32_t i0 = iacc(i, 0), i1 = iacc(i, 1), i2 = iacc(i, 2);
            mesh.add_face(vhandles[i0], vhandles[i1], vhandles[i2]);
        }

        mesh.update_normals();

        const size_t n = static_cast<size_t>(nv);
        normals = Tensor::empty({n, 3}, Device::CPU, DataType::Float32);
        auto nacc = normals.accessor<float, 2>();
        for (int64_t i = 0; i < nv; ++i) {
            const auto n = mesh.normal(vhandles[i]);
            nacc(i, 0) = n[0];
            nacc(i, 1) = n[1];
            nacc(i, 2) = n[2];
        }

        if (vertices.device() == Device::GPU) {
            normals = normals.to(Device::GPU);
        }

        mark_dirty();
    }

    void MeshData::compute_tangents() {
        validate_indices();

        const int64_t nv = vertex_count();
        const int64_t nf = face_count();
        if (!has_texcoords() || texcoords.ndim() != 2 || texcoords.shape()[0] != nv ||
            texcoords.shape()[1] != 2 || texcoords.dtype() != DataType::Float32) {
            throw std::invalid_argument("MeshData::compute_tangents requires float32 texcoords with shape [V, 2]");
        }

        if (!has_normals()) {
            compute_normals();
        } else if (normals.ndim() != 2 || normals.shape()[0] != nv ||
                   normals.shape()[1] != 3 || normals.dtype() != DataType::Float32) {
            throw std::invalid_argument("MeshData::compute_tangents requires float32 normals with shape [V, 3]");
        }

        auto cpu_verts = vertices.to(Device::CPU).contiguous();
        auto cpu_norms = normals.to(Device::CPU).contiguous();
        auto cpu_uvs = texcoords.to(Device::CPU).contiguous();
        auto cpu_idx = indices.to(Device::CPU).contiguous();

        auto vacc = cpu_verts.accessor<float, 2>();
        auto nacc = cpu_norms.accessor<float, 2>();
        auto uacc = cpu_uvs.accessor<float, 2>();
        auto iacc = cpu_idx.accessor<int32_t, 2>();

        std::vector<glm::vec3> tan1(static_cast<size_t>(nv), glm::vec3(0.0f));
        std::vector<glm::vec3> tan2(static_cast<size_t>(nv), glm::vec3(0.0f));

        for (int64_t f = 0; f < nf; ++f) {
            const int32_t i0 = iacc(f, 0);
            const int32_t i1 = iacc(f, 1);
            const int32_t i2 = iacc(f, 2);

            const glm::vec3 p0(vacc(i0, 0), vacc(i0, 1), vacc(i0, 2));
            const glm::vec3 p1(vacc(i1, 0), vacc(i1, 1), vacc(i1, 2));
            const glm::vec3 p2(vacc(i2, 0), vacc(i2, 1), vacc(i2, 2));

            const float du1 = uacc(i1, 0) - uacc(i0, 0);
            const float dv1 = uacc(i1, 1) - uacc(i0, 1);
            const float du2 = uacc(i2, 0) - uacc(i0, 0);
            const float dv2 = uacc(i2, 1) - uacc(i0, 1);

            const float det = du1 * dv2 - du2 * dv1;
            if (std::abs(det) <= 1e-12f)
                continue;

            const float inv_det = 1.0f / det;
            const glm::vec3 e1 = p1 - p0;
            const glm::vec3 e2 = p2 - p0;
            const glm::vec3 sdir = (e1 * dv2 - e2 * dv1) * inv_det;
            const glm::vec3 tdir = (e2 * du1 - e1 * du2) * inv_det;

            tan1[static_cast<size_t>(i0)] += sdir;
            tan1[static_cast<size_t>(i1)] += sdir;
            tan1[static_cast<size_t>(i2)] += sdir;

            tan2[static_cast<size_t>(i0)] += tdir;
            tan2[static_cast<size_t>(i1)] += tdir;
            tan2[static_cast<size_t>(i2)] += tdir;
        }

        const size_t n = static_cast<size_t>(nv);
        tangents = Tensor::empty({n, 4}, Device::CPU, DataType::Float32);
        auto tacc = tangents.accessor<float, 2>();

        for (int64_t i = 0; i < nv; ++i) {
            glm::vec3 normal(nacc(i, 0), nacc(i, 1), nacc(i, 2));
            const float nlen = glm::length(normal);
            normal = nlen > 1e-8f ? normal / nlen : glm::vec3(0.0f, 1.0f, 0.0f);

            const glm::vec3& t = tan1[static_cast<size_t>(i)];
            glm::vec3 ortho = t - normal * glm::dot(normal, t);
            const float tlen = glm::length(ortho);

            float handedness = 1.0f;
            if (tlen > 1e-8f) {
                ortho /= tlen;
                handedness = glm::dot(glm::cross(normal, ortho), tan2[static_cast<size_t>(i)]) < 0.0f ? -1.0f : 1.0f;
            } else {
                const glm::vec3 axis = std::abs(normal.x) < 0.9f ? glm::vec3(1.0f, 0.0f, 0.0f)
                                                                 : glm::vec3(0.0f, 1.0f, 0.0f);
                ortho = glm::normalize(glm::cross(axis, normal));
            }

            tacc(i, 0) = ortho.x;
            tacc(i, 1) = ortho.y;
            tacc(i, 2) = ortho.z;
            tacc(i, 3) = handedness;
        }

        if (vertices.device() == Device::GPU) {
            tangents = tangents.to(Device::GPU);
        }

        mark_dirty();
    }

} // namespace lfs::core
