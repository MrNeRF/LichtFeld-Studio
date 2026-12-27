/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "ply_thumbnail.hpp"

#include "ply_reader.hpp"
#include "splat_rasterizer.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <new>

namespace lfs::thumbnail {

    namespace {

        constexpr std::array<uint8_t, 8> kLichtMagic = {
            0x89u, 'L', 'F', 'S', '\r', '\n', 0x1Au, '\n'};

        void setError(std::string* out_error, const char* msg) noexcept {
            if (out_error != nullptr) {
                try {
                    out_error->assign(msg != nullptr ? msg : "");
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): noexcept error-output helper in zero-dep core
                    out_error->clear();
                }
            }
        }

        PlyRenderStatus mapReadStatus(const PlyReadStatus s) noexcept {
            switch (s) {
            case PlyReadStatus::Ok:
                return PlyRenderStatus::Ok;
            case PlyReadStatus::NotGaussianPly:
                return PlyRenderStatus::NotGaussianPly;
            case PlyReadStatus::InvalidFormat:
                return PlyRenderStatus::InvalidFormat;
            case PlyReadStatus::OutOfMemory:
                return PlyRenderStatus::OutOfMemory;
            case PlyReadStatus::Timeout:
                return PlyRenderStatus::Timeout;
            case PlyReadStatus::IoError:
            default:
                return PlyRenderStatus::IoError;
            }
        }

        PlyRenderStatus mapRasterStatus(const RasterStatus s) noexcept {
            switch (s) {
            case RasterStatus::Ok:
                return PlyRenderStatus::Ok;
            case RasterStatus::EmptyScene:
            case RasterStatus::InvalidParams:
                return PlyRenderStatus::InvalidFormat;
            case RasterStatus::OutOfMemory:
                return PlyRenderStatus::OutOfMemory;
            case RasterStatus::Timeout:
            default:
                return PlyRenderStatus::Timeout;
            }
        }

    } // namespace

    ThumbnailInputFormat detectThumbnailFormat(ByteReader& reader) {
        uint64_t file_size = 0;
        if (!reader.size(file_size) || file_size < 4u) {
            return ThumbnailInputFormat::Unknown;
        }
        const size_t peek_len = static_cast<size_t>(std::min<uint64_t>(file_size, 8ull));
        uint8_t magic[8] = {};
        if (!reader.readAt(0, magic, peek_len)) {
            return ThumbnailInputFormat::Unknown;
        }
        if (peek_len == 8u && std::memcmp(magic, kLichtMagic.data(), 8) == 0) {
            return ThumbnailInputFormat::Licht;
        }
        if (peek_len >= 4u && std::memcmp(magic, "ply\n", 4) == 0) {
            return ThumbnailInputFormat::Ply;
        }
        if (peek_len >= 5u && std::memcmp(magic, "ply\r\n", 5) == 0) {
            return ThumbnailInputFormat::Ply;
        }
        return ThumbnailInputFormat::Unknown;
    }

    PlyRenderStatus renderPlyThumbnail(ByteReader& reader,
                                       const uint32_t requested_side,
                                       RgbaImage& out_image,
                                       ScopedMemoryCharge& out_image_charge,
                                       MemoryBudget& budget,
                                       const PlyRenderOptions& options,
                                       std::string* out_error) {
        releaseVectorWithCharge(out_image.rgba, out_image_charge);
        out_image.width = 0u;
        out_image.height = 0u;
        if (out_error != nullptr) {
            out_error->clear();
        }

        try {
            if (requested_side == 0u) {
                setError(out_error, "requested thumbnail size must be positive");
                return PlyRenderStatus::InvalidFormat;
            }

            const uint32_t min_side = std::clamp(options.min_side, 1u, kMaxOutputSide);
            const uint32_t max_side = std::clamp(options.max_side_cap, min_side, kMaxOutputSide);
            const uint32_t side = std::clamp(requested_side, min_side, max_side);

            const Deadline local_deadline(options.deadline_ms);
            const Deadline& deadline =
                (options.external_deadline != nullptr) ? *options.external_deadline : local_deadline;
            if (deadline.expired()) {
                setError(out_error, "PLY thumbnail render timed out");
                return PlyRenderStatus::Timeout;
            }

            PlyHeaderInfo header{};
            const PlyReadStatus header_status =
                parsePlyHeader(reader, header, out_error, &budget, &deadline);
            if (header_status != PlyReadStatus::Ok) {
                return mapReadStatus(header_status);
            }

            // Declare ScopedMemoryCharge BEFORE splats so reverse destruction frees storage first.
            ScopedMemoryCharge splats_charge;
            std::vector<GaussianSplat> splats;
            PlySampleOptions sample_opts{};
            sample_opts.max_candidate_vertices = options.max_candidate_vertices;
            sample_opts.max_retained_splats = options.max_retained_splats;

            const PlyReadStatus load_status = loadPlySplats(
                reader, header, splats, splats_charge, budget, deadline, sample_opts, out_error);
            if (load_status != PlyReadStatus::Ok) {
                return mapReadStatus(load_status);
            }

            const RasterStatus raster_status = rasterizeGaussianSplats(
                splats, side, side, out_image, out_image_charge, budget, deadline, out_error);
            releaseVectorWithCharge(splats, splats_charge);
            if (raster_status != RasterStatus::Ok) {
                return mapRasterStatus(raster_status);
            }

            if (deadline.expired()) {
                releaseVectorWithCharge(out_image.rgba, out_image_charge);
                out_image.width = 0u;
                out_image.height = 0u;
                setError(out_error, "PLY thumbnail render timed out");
                return PlyRenderStatus::Timeout;
            }
            return PlyRenderStatus::Ok;
        } catch (const std::bad_alloc&) {
            releaseVectorWithCharge(out_image.rgba, out_image_charge);
            out_image.width = 0u;
            out_image.height = 0u;
            setError(out_error, "PLY thumbnail render out of memory");
            return PlyRenderStatus::OutOfMemory;
        }
    }

    PlyRenderStatus renderPlyThumbnail(ByteReader& reader,
                                       const uint32_t requested_side,
                                       RgbaImage& out_image,
                                       const PlyRenderOptions& options,
                                       std::string* out_error) {
        const size_t budget_bytes = std::min(options.max_working_memory_bytes, kPlyMaxWorkingMemoryBytes);
        MemoryBudget budget(budget_bytes);
        ScopedMemoryCharge local_out_charge;
        return renderPlyThumbnail(reader, requested_side, out_image, local_out_charge,
                                  budget, options, out_error);
    }

} // namespace lfs::thumbnail
