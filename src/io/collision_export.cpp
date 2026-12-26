/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "io/collision_export.hpp"
#include "collision_blocks.hpp"
#include "core/collision.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "io/atomic_output.hpp"
#include "io/loader.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <new>
#include <nlohmann/json.hpp>
namespace lfs::io {
    namespace {
        namespace fs = core::native_fs;
        using I3 = glm::ivec3;
        lfs::Exception exportError(std::string_view key, const Error& error, std::string details) {
            return lfs::Exception(to_lfs_error(error, LFS_SOURCE_SITE_CURRENT())
                                      .with_context("export collision voxels", LFS_SOURCE_SITE_CURRENT(),
                                                    lfs::SmallFields{}.add("message_key", key).add("message_details", std::move(details))));
        }
        struct Cursor {
            uint32_t index;
            I3 p;
            int size;
            Cursor child(uint32_t base, int c) const {
                return {base + c, p + I3(c & 1, (c >> 1) & 1, c >> 2) * (size / 2), size / 2};
            }
            void descend(const core::CollisionVolume& v, I3 lo, I3 hi) {
                // Reflected logical bounds need not align with native octants.
                while (v.words[index] > 1 && !(v.words[index] & core::CollisionVolume::brick_tag)) {
                    const auto mid = p + size / 2;
                    const auto lower = glm::greaterThanEqual(lo, mid);
                    if (lower != glm::greaterThanEqual(hi - 1, mid))
                        break;
                    *this = child(v.words[index] - 2, int(lower.x) + 2 * int(lower.y) + 4 * int(lower.z));
                }
            }
        };
        // Classify only the intersecting region; stop as soon as it is mixed.
        int classify(const core::CollisionVolume& v, Cursor cursor,
                     I3 lo, I3 hi, const std::stop_token& stop) {
            core::reportProgress(stop, {}, 0, "");
            lo = glm::max(lo, cursor.p);
            hi = glm::min(hi, cursor.p + cursor.size);
            if (glm::any(glm::greaterThanEqual(lo, hi)))
                return 0;
            const auto value = v.words[cursor.index];
            if (value <= 1)
                return 1 << value;
            int result = 0; // Bit 0: empty cells; bit 1: occupied cells.
            if (value & core::CollisionVolume::brick_tag) {
                const auto base = value & ~core::CollisionVolume::brick_tag;
                const uint64_t mask = v.words[base] | (uint64_t(v.words[base + 1]) << 32);
                for (int z = lo.z; z < hi.z; ++z)
                    for (int y = lo.y; y < hi.y; ++y)
                        for (int x = lo.x; x < hi.x; ++x)
                            if ((result |= 1 << ((mask >> ((x - cursor.p.x) + 4 * (y - cursor.p.y) + 16 * (z - cursor.p.z))) & 1)) == 3)
                                return result;
            } else {
                for (int c = 0; c < 8; ++c)
                    if ((result |= classify(v, cursor.child(value - 2, c), lo, hi, stop)) == 3)
                        return result;
            }
            return result;
        }
        void write(const std::filesystem::path& path, const std::function<void(std::ostream&)>& body) {
            errno = 0;
            std::ofstream out(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::trunc);
            if (out)
                body(out);
            out.close();
            if (!out)
                throw exportError("collision.export_write",
                                  Error{ErrorCode::WRITE_FAILURE, std::format("Cannot write voxel output: {}", std::strerror(errno ? errno : EIO)), path},
                                  core::path_to_utf8(path));
        }
        // Grid corners are linear indices: dimensions reach 2^21, so three packed corner
        // coordinates would need 66 bits.
        struct SurfaceQuads {
            uint64_t row, layer;
            std::vector<std::array<uint64_t, 4>> quads;
            explicit SurfaceQuads(I3 dimensions) : row(uint64_t(dimensions.x) + 1), layer(row * (uint64_t(dimensions.y) + 1)) {}
            uint64_t corner(I3 p) const { return p.x + row * p.y + layer * p.z; }
            I3 position(uint64_t i) const { return {int(i % row), int(i % layer / row), int(i / layer)}; }
        };
        // Faces between an occupied cell and an empty one on side +1 or -1 of an axis, as sorted
        // (slice, row, column) keys. Row and column follow the axis cyclically.
        std::vector<uint64_t> exposedFaces(const core::CollisionVolume& v, int axis, int side, const std::stop_token& stop) {
            constexpr std::array<uint64_t, 3> first_layer{0x1111111111111111u, 0x000f000f000f000fu, 0xffffu};
            const int column = (axis + 1) % 3, row = (axis + 2) % 3, stride = 1 << (2 * axis);
            const auto first = first_layer[axis], last = first << (3 * stride);
            std::vector<uint64_t> faces;
            auto visit = [&](auto&& self, uint32_t index, I3 lo, int size) -> void {
                const auto value = v.words[index];
                const auto hi = glm::min(lo + size, v.dimensions);
                if (!value || glm::any(glm::greaterThanEqual(lo, hi)))
                    return;
                core::reportProgress(stop, {}, 0, "");
                if (value > 1 && !(value & core::CollisionVolume::brick_tag)) {
                    for (int c = 0; c < 8; ++c)
                        self(self, value - 2 + c, lo + I3(c & 1, (c >> 1) & 1, c >> 2) * (size / 2), size / 2);
                    return;
                }
                // A solid node can only be exposed in its outermost blocks.
                I3 p = lo, step(0);
                p[axis] = side > 0 ? (hi[axis] - 1) / 4 * 4 : lo[axis];
                step[axis] = 4 * side;
                for (p[row] = lo[row]; p[row] < hi[row]; p[row] += 4)
                    for (p[column] = lo[column]; p[column] < hi[column]; p[column] += 4) {
                        const auto cells = blockCells(v, p), beyond = blockCells(v, p + step);
                        const auto covered = side > 0 ? ((cells & ~first) >> stride) | ((beyond & first) << (3 * stride))
                                                      : ((cells & ~last) << stride) | ((beyond & last) >> (3 * stride));
                        for (auto open = cells & ~covered; open; open &= open - 1) {
                            const int b = std::countr_zero(open);
                            const auto cell = p + I3(b & 3, (b >> 2) & 3, b >> 4);
                            faces.push_back(uint64_t(cell[axis]) << 42 | uint64_t(cell[row]) << 21 | uint64_t(cell[column]));
                        }
                    }
            };
            visit(visit, 0, {}, v.edge);
            std::ranges::sort(faces);
            return faces;
        }
        // Join coplanar faces: runs along a row first, then equal runs of consecutive rows.
        void mergeFaces(const std::vector<uint64_t>& faces, int axis, int side, bool mirrored, SurfaceQuads& surface, const std::stop_token& stop) {
            struct Rectangle {
                int begin, end, row;
            };
            const int column_axis = (axis + 1) % 3, row_axis = (axis + 2) % 3;
            std::vector<Rectangle> open, extended;
            uint64_t line = 0; // Slice and row of the open rectangles.
            auto close = [&](const Rectangle& r) {
                auto corner = [&](int column, int row) {
                    I3 p;
                    p[axis] = int(line >> 21) + (side > 0);
                    p[column_axis] = column;
                    p[row_axis] = row;
                    return surface.corner(p);
                };
                const int end_row = int(line & 0x1fffff) + 1;
                std::array quad{corner(r.begin, r.row), corner(r.end, r.row), corner(r.end, end_row), corner(r.begin, end_row)};
                if ((side < 0) != mirrored)
                    std::swap(quad[1], quad[3]);
                surface.quads.push_back(quad);
            };
            for (size_t i = 0; i < faces.size();) {
                core::reportProgress(stop, {}, 0, "");
                const auto next_line = faces[i] >> 21;
                if (next_line != line + 1 || next_line >> 21 != line >> 21) {
                    std::ranges::for_each(open, close);
                    open.clear();
                }
                size_t previous = 0;
                extended.clear();
                while (i < faces.size() && faces[i] >> 21 == next_line) {
                    const int begin = int(faces[i] & 0x1fffff);
                    int end = begin + 1;
                    for (++i; i < faces.size() && faces[i] == (next_line << 21 | uint64_t(end)) && end < (1 << 21); ++i)
                        ++end;
                    while (previous < open.size() && open[previous].begin < begin)
                        close(open[previous++]);
                    if (previous < open.size() && open[previous].begin == begin && open[previous].end == end)
                        extended.push_back(open[previous++]);
                    else
                        extended.push_back({begin, end, int(next_line & 0x1fffff)});
                }
                for (; previous < open.size(); ++previous)
                    close(open[previous]);
                std::swap(open, extended);
                line = next_line;
            }
            std::ranges::for_each(open, close);
        }
        void appendVertex(std::string& text, const glm::dmat4& transform, glm::dvec3 local) {
            // Ten digits keep cells apart far from the origin; adding zero drops negative zeros.
            const auto p = glm::dvec3(transform * glm::dvec4(local, 1)) + 0.;
            std::format_to(std::back_inserter(text), "v {:.10g} {:.10g} {:.10g}\n", p.x, p.y, p.z);
        }
        // body appends to the given text; its second argument, lines(count, line), writes long lists in batches.
        void writeObj(const std::filesystem::path& path, const std::stop_token& stop, const ExportProgressCallback& progress, float begin, auto&& body) {
            if (auto result = ensure_output_parent_directory(path); !result)
                throw exportError("collision.export_write", result.error(), core::path_to_utf8(path));
            ScopedAtomicOutputFile file(path);
            write(file.temp_path(), [&](std::ostream& out) {
                std::string text = "# LichtFeld Studio collision mesh\no collision\n";
                float done = begin;
                body(text, [&](size_t count, auto&& line) {
                    // Vertices first, then faces: half of the remaining bar each.
                    const float start = done;
                    done += (.95f - begin) / 2;
                    for (size_t i = 0; i < count; ++i) {
                        line(i);
                        if (i % 16384 == 16383 || i + 1 == count) {
                            core::reportProgress(stop, progress, start + (done - start) * float(i + 1) / float(count),
                                                 core::collisionStage("export.export", "Writing collision mesh"));
                            out.write(text.data(), std::streamsize(text.size()));
                            text.clear();
                        }
                    }
                });
            });
            if (auto result = file.commit(); !result)
                throw exportError("collision.export_write", result.error(), core::path_to_utf8(path));
        }
        // Unlike the voxel pair, a mesh can carry any invertible affine transform. Coordinates stay in
        // data-world axes, the ones splat PLY files use, so that both line up in other software.
        void exportVoxelFaces(const core::CollisionVolume& v, const std::filesystem::path& path, const glm::mat4& world,
                              const std::stop_token& stop, const ExportProgressCallback& progress) {
            core::collisionInverse(world);
            if (!v.occupied_count)
                throw core::collisionError("collision.empty", "The collision volume has no occupied cells to export", lfs::ErrorCode::InvalidArgument);
            const glm::dmat4 transform(world);
            const bool mirrored = glm::determinant(glm::dmat3(transform)) < 0;
            SurfaceQuads surface(v.dimensions);
            // Without normals, importers may smooth across the shared corners and round the voxels off.
            std::array<glm::dvec3, 6> normals;
            std::array<size_t, 6> quads_end;
            for (int i = 0; i < 6; ++i) {
                core::reportProgress(stop, progress, .1f * float(i + 1), core::collisionStage("export.export", "Building collision mesh"));
                const int axis = i / 2, side = i % 2 ? 1 : -1;
                mergeFaces(exposedFaces(v, axis, side, stop), axis, side, mirrored, surface, stop);
                normals[i] = glm::normalize(glm::cross(glm::dvec3(transform[(axis + 1) % 3]), glm::dvec3(transform[(axis + 2) % 3]))) *
                             double(mirrored ? -side : side);
                quads_end[i] = surface.quads.size();
            }
            std::vector<uint64_t> corners;
            corners.reserve(surface.quads.size() * 4);
            for (const auto& quad : surface.quads)
                corners.insert(corners.end(), quad.begin(), quad.end());
            std::ranges::sort(corners);
            corners.erase(std::ranges::unique(corners).begin(), corners.end());
            writeObj(path, stop, progress, .6f, [&](std::string& text, auto&& lines) {
                for (const auto& normal : normals) {
                    const auto n = normal + 0.;
                    std::format_to(std::back_inserter(text), "vn {:.10g} {:.10g} {:.10g}\n", n.x, n.y, n.z);
                }
                lines(corners.size(), [&](size_t i) {
                    const auto local = glm::dvec3(v.origin) + double(v.settings.voxel_size) * glm::dvec3(surface.position(corners[i]));
                    appendVertex(text, transform, local);
                });
                lines(surface.quads.size(), [&](size_t i) {
                    const auto normal = std::ranges::upper_bound(quads_end, i) - quads_end.begin() + 1;
                    text += 'f';
                    for (const auto corner : surface.quads[i])
                        std::format_to(std::back_inserter(text), " {}//{}", std::ranges::lower_bound(corners, corner) - corners.begin() + 1, normal);
                    text += '\n';
                });
            });
        }
    } // namespace
    std::vector<std::filesystem::path> collisionOutputFiles(const std::filesystem::path& path) {
        if (core::has_extension(path, ".obj"))
            return {path};
        return {path, std::filesystem::path(path).replace_extension(".bin")};
    }
    void checkCollisionExportMixedBlocks(uint64_t mixed) {
        constexpr uint64_t limit = uint64_t(1) << 24;
        if (mixed > limit || (mixed && mixed + (mixed + 5) / 7 > limit))
            throw core::collisionError("collision.output_limit",
                                       "SuperSplat v1.1 cannot represent these mixed blocks in its 24-bit node index range. Increase the export cell size; native generation uses its separate record limit",
                                       lfs::ErrorCode::ResourceExhausted, std::format("{} / {}", mixed, limit));
    }
    core::CollisionSource loadCollisionSource(const std::filesystem::path& path, std::stop_token stop,
                                              ExportProgressCallback progress) {
        if (path.filename() != "meta.json" && Loader::isDatasetPath(path))
            throw core::collisionError("collision.source_unsupported", "Input is a dataset; train and export Gaussian splats first", lfs::ErrorCode::InvalidArgument, core::path_to_utf8(path));
        auto loaded = Loader::create()->load(path, {.progress = [&](float p, const std::string& stage) { core::reportProgress(stop, progress, p / 100.f, stage); },
                                                    .cancel_requested = [&] { return stop.stop_requested(); }});
        if (!loaded)
            throw lfs::Exception(to_lfs_error(loaded.error(), LFS_SOURCE_SITE_CURRENT())
                                     .with_context("load collision source", LFS_SOURCE_SITE_CURRENT(),
                                                   lfs::SmallFields{}.add("message_key", std::string_view("collision.source_load_failed")).add("message_details", core::path_to_utf8(path))));
        const auto* model = std::get_if<std::shared_ptr<core::SplatData>>(&loaded->data);
        if (!model || !*model || loaded->point_cloud_source)
            throw core::collisionError("collision.source_unsupported", "Input must contain Gaussian splats, not a mesh, point cloud or dataset", lfs::ErrorCode::InvalidArgument, core::path_to_utf8(path));
        auto source = core::captureCollisionSource(**model);
        core::reportProgress(stop, progress, 1, "Captured full-detail splats");
        return source;
    }
    void exportCollisionMesh(const core::CollisionVolume& v, const CollisionMesh& mesh, const std::filesystem::path& path,
                             const glm::mat4& world, std::stop_token stop, ExportProgressCallback progress) {
        if (!core::has_extension(path, ".obj"))
            throw core::collisionError("collision.low_poly_obj", "A low-poly collision mesh needs an .obj path: " + core::path_to_utf8(path),
                                       lfs::ErrorCode::InvalidArgument, core::path_to_utf8(path));
        core::collisionInverse(world);
        const glm::dmat4 transform(world);
        const bool mirrored = glm::determinant(glm::dmat3(transform)) < 0;
        writeObj(path, stop, progress, 0, [&](std::string& text, auto&& lines) {
            lines(mesh.vertices.size(), [&](size_t i) { appendVertex(text, transform, collisionMeshPosition(v, mesh.vertices[i])); });
            lines(mesh.triangles.size(), [&](size_t i) {
                auto t = mesh.triangles[i];
                if (mirrored)
                    std::swap(t[1], t[2]);
                std::format_to(std::back_inserter(text), "f {} {} {}\n", uint64_t(t[0]) + 1, uint64_t(t[1]) + 1, uint64_t(t[2]) + 1);
            });
        });
    }
    void exportCollision(const core::CollisionVolume& v, const std::filesystem::path& path,
                         const glm::mat4& world, std::stop_token stop, ExportProgressCallback progress,
                         const std::optional<CollisionMeshSettings>& low_poly) try {
        if (low_poly) {
            // Reject bad input before spending minutes on the mesh.
            if (!core::has_extension(path, ".obj"))
                throw core::collisionError("collision.low_poly_obj", "A low-poly collision mesh needs an .obj path: " + core::path_to_utf8(path),
                                           lfs::ErrorCode::InvalidArgument, core::path_to_utf8(path));
            core::collisionInverse(world);
            const auto mesh = buildCollisionMesh(v, *low_poly, stop, scale_export_progress(progress, 0, .9f));
            return exportCollisionMesh(v, mesh, path, world, stop, scale_export_progress(progress, .9f, 1));
        }
        core::reportProgress(stop, progress, 0, core::collisionStage("runtime.export_preparing_data", "Preparing voxel export"));
        if (core::has_extension(path, ".obj"))
            try {
                return exportVoxelFaces(v, path, world, stop, progress);
            } catch (const std::bad_alloc&) {
                throw core::collisionError("collision.output_limit", "Not enough memory to build the collision mesh; increase cell size and regenerate", lfs::ErrorCode::ResourceExhausted);
            }
        if (!core::path_to_utf8(path.filename()).ends_with(".voxel.json"))
            throw core::collisionError("collision.export_suffix", "Collision output must end in .voxel.json or .obj: " + core::path_to_utf8(path),
                                       lfs::ErrorCode::InvalidArgument, core::path_to_utf8(path));
        const auto binary = std::filesystem::path(path).replace_extension(".bin");
        glm::mat4 flip(1);
        flip[0][0] = flip[1][1] = -1;
        const auto transform = flip * world;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                if (!std::isfinite(transform[c][r]))
                    throw core::collisionError("collision.export_transform", "Collision transform must be finite", lfs::ErrorCode::InvalidArgument);
        const float scale = glm::length(glm::vec3(transform[0]));
        std::array<int, 3> axis{}, sign{};
        unsigned used = 0;
        for (int s = 0; s < 3; ++s) {
            int d = 0;
            for (int k = 1; k < 3; ++k)
                if (std::abs(transform[s][k]) > std::abs(transform[s][d]))
                    d = k;
            if (!(scale > 0) || !std::isfinite(scale) || (used & (1u << d)) ||
                std::abs(std::abs(transform[s][d]) - scale) > scale * 1e-5f)
                throw core::collisionError("collision.export_transform", "Voxel export requires uniform scale and signed axis alignment; align the source and regenerate collision", lfs::ErrorCode::Unsupported);
            for (int k = 0; k < 3; ++k)
                if (k != d && std::abs(transform[s][k]) > scale * 1e-5f)
                    throw core::collisionError("collision.export_transform", "Voxel export cannot represent rotation or shear; align the source and regenerate collision", lfs::ErrorCode::Unsupported);
            axis[s] = d;
            sign[s] = transform[s][d] > 0 ? 1 : -1;
            used |= 1u << d;
        }
        if (transform[0][3] != 0 || transform[1][3] != 0 || transform[2][3] != 0 || transform[3][3] != 1)
            throw core::collisionError("collision.export_transform", "Voxel export requires an affine grid transform", lfs::ErrorCode::Unsupported);
        const auto padded = ((v.dimensions + 3) / 4) * 4;
        I3 dims{0}, logical_dims{0};
        glm::vec3 lo(transform * glm::vec4(v.origin, 1)), scene_lo = lo;
        for (int s = 0; s < 3; ++s) {
            dims[axis[s]] = padded[s];
            logical_dims[axis[s]] = v.dimensions[s];
            if (sign[s] < 0) {
                lo[axis[s]] -= scale * v.settings.voxel_size * padded[s];
                scene_lo[axis[s]] -= scale * v.settings.voxel_size * v.dimensions[s];
            }
        }
        const float resolution = scale * v.settings.voxel_size;
        const auto hi = lo + glm::vec3(dims) * resolution;
        const auto scene_hi = scene_lo + glm::vec3(logical_dims) * resolution;
        for (int k = 0; k < 3; ++k)
            if (!std::isfinite(lo[k]) || !std::isfinite(hi[k]) || !(hi[k] > lo[k]) ||
                !std::isfinite(scene_lo[k]) || !std::isfinite(scene_hi[k]) || !(scene_hi[k] > scene_lo[k]) || !(resolution > 0))
                throw core::collisionError("collision.export_transform", "Transformed grid bounds are not representable; reduce translation or scale and regenerate", lfs::ErrorCode::BoundsViolation);
        auto source_min = [&](I3 p, int size) {
            I3 q;
            for (int s = 0; s < 3; ++s)
                q[s] = sign[s] > 0 ? p[axis[s]] : padded[s] - p[axis[s]] - size;
            return q;
        };
        int edge = 8, depth = 1;
        while (edge < std::max({dims.x, dims.y, dims.z}))
            edge *= 2, ++depth;
        auto region = [&](I3 p, int size, Cursor& cursor) {
            const auto q = source_min(p, size);
            const auto lo = glm::max(q, I3(0)), hi = glm::min(q + size, v.dimensions);
            if (glm::any(glm::greaterThanEqual(lo, hi)))
                return 0;
            cursor.descend(v, lo, hi);
            const auto state = classify(v, cursor, lo, hi, stop);
            return state & 2 ? (state == 2 && lo == q && hi == q + size ? 1 : 2) : 0;
        };
        struct Pending {
            I3 p;
            int size;
            int state;
            Cursor source;
        };
        std::vector<uint32_t> nodes(v.occupied_count ? 1 : 0), leaves;
        std::vector<Pending> queue;
        if (v.occupied_count) {
            Cursor source{0, {}, v.edge};
            const auto state = region({}, edge, source);
            queue.push_back({{}, edge, state, source});
        }
        uint32_t interiors = 0;
        float completed = .1f;
        for (size_t i = 0; i < queue.size(); ++i) {
            const auto item = queue[i];
            completed = std::max(completed, .1f + .6f * float(i) / queue.size());
            core::reportProgress(stop, progress, completed, core::collisionStage("export.export", "Packing voxel tree"));
            if (item.state == 1) {
                nodes[i] = 0xff000000u;
            } else if (item.size == 4) {
                uint64_t mask = 0;
                // Block-aligned reflection leaves exactly one native brick or a uniform subtree.
                const auto value = v.words[item.source.index];
                const auto base = value & ~core::CollisionVolume::brick_tag;
                const uint64_t source_mask = value <= 1 ? (value ? UINT64_MAX : 0)
                                                        : v.words[base] | (uint64_t(v.words[base + 1]) << 32);
                for (int b = 0; b < 64; ++b) {
                    const auto p = source_min(item.p + I3(b & 3, (b >> 2) & 3, b >> 4), 1);
                    if (glm::any(glm::lessThan(p, I3(0))) || glm::any(glm::greaterThanEqual(p, v.dimensions)))
                        continue;
                    if ((source_mask >> ((p.x & 3) + 4 * (p.y & 3) + 16 * (p.z & 3))) & 1)
                        mask |= uint64_t(1) << b;
                }
                if (leaves.size() / 2 >= (1u << 24))
                    throw core::collisionError("collision.output_limit", "Voxel leaf limit exceeded; increase cell size and regenerate", lfs::ErrorCode::ResourceExhausted,
                                               std::format("{} / {}", leaves.size() / 2, 1u << 24));
                nodes[i] = uint32_t(leaves.size() / 2);
                leaves.insert(leaves.end(), {uint32_t(mask), uint32_t(mask >> 32)});
            } else {
                uint32_t mask = 0;
                const auto base = uint32_t(nodes.size());
                for (int c = 0; c < 8; ++c) {
                    const auto p = item.p + I3(c & 1, (c >> 1) & 1, c >> 2) * (item.size / 2);
                    auto source = item.source;
                    const auto state = region(p, item.size / 2, source);
                    if (state) {
                        mask |= 1u << c;
                        queue.push_back({p, item.size / 2, state, source});
                        nodes.push_back(0);
                    }
                }
                if (nodes.size() > (1u << 24))
                    throw core::collisionError("collision.output_limit", "SuperSplat v1.1 export exceeds its 24-bit node index range", lfs::ErrorCode::ResourceExhausted,
                                               std::format("{} / {}", nodes.size(), 1u << 24));
                nodes[i] = (mask << 24) | base;
                ++interiors;
            }
        }
        auto xyz = [](glm::vec3 p) { return nlohmann::json::array({p.x, p.y, p.z}); };
        const nlohmann::json bounds{{"min", xyz(lo)}, {"max", xyz(hi)}};
        const nlohmann::json scene_bounds{{"min", xyz(scene_lo)}, {"max", xyz(scene_hi)}};
        const nlohmann::json metadata{{"version", "1.1"}, {"asset", {{"generator", "LichtFeld Studio"}}}, {"gridBounds", bounds}, {"sceneBounds", scene_bounds}, {"voxelResolution", resolution}, {"leafSize", 4}, {"treeDepth", depth}, {"numInteriorNodes", interiors}, {"numMixedLeaves", leaves.size() / 2}, {"nodeCount", nodes.size()}, {"leafDataCount", leaves.size()}};
        if (auto result = ensure_output_parent_directory(path); !result)
            throw exportError("collision.export_write", result.error(), core::path_to_utf8(path));
        ScopedAtomicOutputFile bin(binary), json(path);
        write(bin.temp_path(), [&](std::ostream& out) {
            for (const auto* values : {&nodes, &leaves})
                for (size_t i = 0; i < values->size(); ++i) {
                    if (!(i % 16384))
                        core::reportProgress(stop, progress, .8f, core::collisionStage("export.export", "Writing voxel binary"));
                    const auto w = (*values)[i];
                    const std::array<char, 4> bytes{char(w), char(w >> 8), char(w >> 16), char(w >> 24)};
                    out.write(bytes.data(), bytes.size());
                }
        });
        write(json.temp_path(), [&](std::ostream& out) { out << metadata.dump(2) << '\n'; });
        const std::array outputs{&bin, &json};
        std::array<std::filesystem::path, 2> backups;
        std::array<bool, 2> installed{};
        core::reportProgress(stop, progress, .9f, core::collisionStage("export.export", "Publishing voxel pair"));
        try {
            for (int i = 0; i < 2; ++i)
                if (const auto& target = outputs[i]->output_path(); fs::exists(target)) {
                    if (!fs::is_regular_file(target))
                        throw exportError("collision.export_publish", Error{ErrorCode::NOT_A_FILE, "Not a regular voxel output file", target},
                                          core::path_to_utf8(target));
                    const auto backup = make_atomic_temp_output_path(target);
                    fs::rename(target, backup);
                    backups[i] = backup;
                }
            for (int i = 0; i < 2; ++i) {
                if (i)
                    core::reportProgress(stop, progress, .95f, core::collisionStage("export.export", "Publishing voxel metadata"));
                if (auto result = outputs[i]->commit(); !result)
                    throw exportError("collision.export_publish", result.error(), core::path_to_utf8(outputs[i]->output_path()));
                installed[i] = true;
            }
        } catch (...) {
            std::string recovery_paths;
            for (int i = 0; i < 2; ++i) {
                const auto& target = outputs[i]->output_path();
                std::error_code ec;
                if (installed[i])
                    fs::remove(target, ec);
                if (!ec && !backups[i].empty())
                    fs::rename(backups[i], target, ec);
                if (ec)
                    recovery_paths += std::format("\n{} <- {} ({}: {})", core::path_to_utf8(target), core::path_to_utf8(backups[i]), ec.value(), ec.message());
            }
            if (!recovery_paths.empty()) {
                try {
                    throw;
                } catch (const std::exception& error) {
                    LOG_ERROR("Original voxel publication failure before rollback error: {}", error.what());
                } catch (...) {
                    LOG_ERROR("Original voxel publication failure was a non-standard exception");
                }
                throw exportError("collision.export_publish",
                                  Error{ErrorCode::WRITE_FAILURE, "Voxel publication failed; recovery files retained." + recovery_paths},
                                  recovery_paths);
            }
            throw;
        }
        for (const auto& backup : backups)
            if (!backup.empty()) {
                std::error_code ec;
                fs::remove(backup, ec);
                if (ec)
                    LOG_WARN("Voxel pair saved; cannot remove backup '{}': {}", core::path_to_utf8(backup), ec.message());
            }
    } catch (const std::filesystem::filesystem_error& error) {
        throw exportError("collision.export_publish", Error{ErrorCode::WRITE_FAILURE, error.what()},
                          std::format("{}\n{} ({})", core::path_to_utf8(error.path1()), core::path_to_utf8(error.path2()), error.code().value()));
    }
} // namespace lfs::io
