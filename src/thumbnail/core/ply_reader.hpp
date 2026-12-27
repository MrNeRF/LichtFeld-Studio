/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "limits.hpp"
#include "stream.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lfs::thumbnail {

    enum class PlyFormatKind {
        Unknown,
        Standard3DGS,
        Compressed3DGS,
    };

    enum class PlyReadStatus {
        Ok,
        NotGaussianPly,
        InvalidFormat,
        OutOfMemory,
        Timeout,
        IoError,
    };

    struct GaussianSplat {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float qw = 1.0f; // WXYZ unit quaternion
        float qx = 0.0f;
        float qy = 0.0f;
        float qz = 0.0f;
        float sx = 0.01f; // linear positive scale
        float sy = 0.01f;
        float sz = 0.01f;
        float r = 0.5f;       // linear color [0, 1]
        float g = 0.5f;       // linear color [0, 1]
        float b = 0.5f;       // linear color [0, 1]
        float opacity = 1.0f; // linear opacity [0, 1]
    };

    struct PlyHeaderInfo {
        PlyFormatKind kind = PlyFormatKind::Unknown;
        uint64_t data_offset = 0;
        uint64_t vertex_offset = 0;
        uint64_t vertex_count = 0;
        uint32_t vertex_stride = 0;
        uint64_t chunk_offset = 0;
        uint64_t chunk_count = 0;
        uint32_t chunk_float_count = 0; // 12 (legacy) or 18 (with color ranges)
        bool has_sh_element = false;
        uint32_t sh_coeff_count = 0; // 0, 9, 24, or 45

        // Standard 3DGS field byte offsets + float64 flags within vertex record.
        uint32_t pos_offset[3] = {};
        bool pos_is_f64[3] = {};
        uint32_t scale_offset[3] = {};
        bool scale_is_f64[3] = {};
        uint32_t rot_offset[4] = {};
        bool rot_is_f64[4] = {};
        uint32_t dc_offset[3] = {};
        bool dc_is_f64[3] = {};
        uint32_t opacity_offset = 0;
        bool opacity_is_f64 = false;
        bool opacity_is_linear = false;
    };

    struct PlySampleOptions {
        uint64_t max_candidate_vertices = kMaxPlyCandidateVertices;
        uint32_t max_retained_splats = kMaxPlyRetainedSplats;
    };

    // Parses and classifies the PLY header within the first 64 KiB, verifying exact
    // `binary_little_endian 1.0`, valid schema, and declared binary ranges against
    // file size. Rejects ASCII, big-endian, meshes, and ordinary point clouds.
    // Accounts for header allocations in `budget` and checks `deadline` when provided.
    [[nodiscard]] PlyReadStatus parsePlyHeader(ByteReader& reader,
                                               PlyHeaderInfo& out_header,
                                               std::string* out_error = nullptr,
                                               MemoryBudget* budget = nullptr,
                                               const Deadline* deadline = nullptr);

    // Streams stratified candidate blocks (<= 1 MiB read buffer, <= 2M candidates)
    // and retains up to `max_retained_splats` (default 131,072) valid splats using
    // deterministic spatial coverage + importance selection, strictly enforcing
    // `budget` and `deadline`.
    [[nodiscard]] PlyReadStatus loadPlySplats(ByteReader& reader,
                                              const PlyHeaderInfo& header,
                                              std::vector<GaussianSplat>& out_splats,
                                              ScopedMemoryCharge& out_splats_charge,
                                              MemoryBudget& budget,
                                              const Deadline& deadline,
                                              const PlySampleOptions& options = {},
                                              std::string* out_error = nullptr);

} // namespace lfs::thumbnail
