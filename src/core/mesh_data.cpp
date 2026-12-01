/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/mesh_data.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace lfs::core {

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
        const Tensor cpu_indices = (indices.device() == Device::CPU && indices.is_contiguous())
                                       ? indices
                                       : indices.to(Device::CPU).contiguous();
        const int32_t* idx_ptr = cpu_indices.ptr<int32_t>();
        const int64_t total_indices = cpu_indices.shape()[0] * 3;
        for (int64_t k = 0; k < total_indices; ++k) {
            const int32_t v = idx_ptr[k];
            if (v < 0 || v >= vertex_count)
                throw std::invalid_argument("MeshData face index is outside the vertex range");
        }
    }

    void MeshData::compute_normals() {
        validate_indices();

        const Tensor cpu_verts = (vertices.device() == Device::CPU && vertices.is_contiguous())
                                     ? vertices
                                     : vertices.to(Device::CPU).contiguous();
        const Tensor cpu_idx = (indices.device() == Device::CPU && indices.is_contiguous())
                                   ? indices
                                   : indices.to(Device::CPU).contiguous();
        const int64_t nv = vertex_count();
        const int64_t nf = face_count();

        const float* vptr = cpu_verts.ptr<float>();
        const int32_t* iptr = cpu_idx.ptr<int32_t>();

        normals = Tensor::zeros({static_cast<size_t>(nv), size_t{3}}, Device::CPU, DataType::Float32);
        float* nptr = normals.ptr<float>();

        for (int64_t f = 0; f < nf; ++f) {
            const int64_t i0 = iptr[f * 3 + 0];
            const int64_t i1 = iptr[f * 3 + 1];
            const int64_t i2 = iptr[f * 3 + 2];

            const float x0 = vptr[i0 * 3 + 0], y0 = vptr[i0 * 3 + 1], z0 = vptr[i0 * 3 + 2];
            const float e1x = vptr[i1 * 3 + 0] - x0;
            const float e1y = vptr[i1 * 3 + 1] - y0;
            const float e1z = vptr[i1 * 3 + 2] - z0;
            const float e2x = vptr[i2 * 3 + 0] - x0;
            const float e2y = vptr[i2 * 3 + 1] - y0;
            const float e2z = vptr[i2 * 3 + 2] - z0;

            float nx = e1y * e2z - e1z * e2y;
            float ny = e1z * e2x - e1x * e2z;
            float nz = e1x * e2y - e1y * e2x;
            const float len_sq = nx * nx + ny * ny + nz * nz;
            if (len_sq > 0.0f) {
                const float inv_len = 1.0f / std::sqrt(len_sq);
                nx *= inv_len;
                ny *= inv_len;
                nz *= inv_len;
                nptr[i0 * 3 + 0] += nx;
                nptr[i0 * 3 + 1] += ny;
                nptr[i0 * 3 + 2] += nz;
                nptr[i1 * 3 + 0] += nx;
                nptr[i1 * 3 + 1] += ny;
                nptr[i1 * 3 + 2] += nz;
                nptr[i2 * 3 + 0] += nx;
                nptr[i2 * 3 + 1] += ny;
                nptr[i2 * 3 + 2] += nz;
            }
        }

#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < nv; ++i) {
            float& nx = nptr[i * 3 + 0];
            float& ny = nptr[i * 3 + 1];
            float& nz = nptr[i * 3 + 2];
            const float len_sq = nx * nx + ny * ny + nz * nz;
            if (len_sq > 0.0f) {
                const float inv_len = 1.0f / std::sqrt(len_sq);
                nx *= inv_len;
                ny *= inv_len;
                nz *= inv_len;
            }
        }

        if (vertices.device() == Device::CUDA) {
            normals = normals.to(Device::CUDA);
        }

        mark_dirty();
    }

} // namespace lfs::core
