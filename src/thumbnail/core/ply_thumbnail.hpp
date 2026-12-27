/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "image.hpp"
#include "limits.hpp"
#include "stream.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace lfs::thumbnail {

    enum class ThumbnailInputFormat {
        Unknown,
        Licht,
        Ply,
    };

    enum class PlyRenderStatus {
        Ok,
        NotGaussianPly,
        InvalidFormat,
        OutOfMemory,
        Timeout,
        IoError,
    };

    struct PlyRenderOptions {
        uint32_t min_side = 1u;
        uint32_t max_side_cap = kMaxOutputSide;
        size_t max_working_memory_bytes = kPlyMaxWorkingMemoryBytes;
        uint32_t deadline_ms = kPlyDefaultDeadlineMs;
        uint64_t max_candidate_vertices = kMaxPlyCandidateVertices;
        uint32_t max_retained_splats = kMaxPlyRetainedSplats;
        // Optional shared monotonic deadline (e.g. shared with IStreamByteReader).
        // When non-null, overrides deadline_ms.
        const Deadline* external_deadline = nullptr;
    };

    // Inspects leading bytes (independent of filename) to dispatch .licht vs .ply.
    [[nodiscard]] ThumbnailInputFormat detectThumbnailFormat(ByteReader& reader);

    // Parses, samples (<= 2M candidates -> <= 131,072 retained), auto-frames (-Y up),
    // and CPU EWA-rasterizes a standard 3DGS .ply or .compressed.ply into straight
    // RGBA8 (square side clamped to [min_side, min(max_side_cap, kMaxOutputSide)]).
    [[nodiscard]] PlyRenderStatus renderPlyThumbnail(ByteReader& reader,
                                                     uint32_t requested_side,
                                                     RgbaImage& out_image,
                                                     const PlyRenderOptions& options = {},
                                                     std::string* out_error = nullptr);

    // Overload that charges all working buffers and retains `out_image_charge` in
    // caller-owned `budget` for continuous accounting across render -> encode handoff.
    [[nodiscard]] PlyRenderStatus renderPlyThumbnail(ByteReader& reader,
                                                     uint32_t requested_side,
                                                     RgbaImage& out_image,
                                                     ScopedMemoryCharge& out_image_charge,
                                                     MemoryBudget& budget,
                                                     const PlyRenderOptions& options = {},
                                                     std::string* out_error = nullptr);

} // namespace lfs::thumbnail
