/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "io/collision_mesh.hpp"
#include "collision_blocks.hpp"
// clang-format off: QuadricT.hh relies on headers that the mesh kernel includes.
#include <OpenMesh/Core/Mesh/TriMesh_ArrayKernelT.hh>
#include <OpenMesh/Core/Geometry/QuadricT.hh>
// clang-format on
#include <OpenMesh/Tools/Decimater/DecimaterT.hh>
#include <OpenMesh/Tools/Decimater/ModBaseT.hh>
#include <OpenMesh/Tools/Decimater/Observer.hh>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <span>
#include <tbb/parallel_for.h>
#include <thread>
#include <unordered_map>
#include <utility>
namespace lfs::io {
    namespace {
        using I3 = glm::ivec3;
        using D3 = glm::dvec3;
        using Quadric = OpenMesh::Geometry::Quadricd;
        using HalfEdgeMesh = OpenMesh::TriMesh_ArrayKernelT<>;
        using Triangle = std::array<uint32_t, 3>;
        constexpr int chunk_cells = 64;
        constexpr uint32_t none = UINT32_MAX;

        // Progress callbacks run on the calling thread only; workers just check for cancellation.
        struct Reporter {
            std::stop_token stop;
            const ExportProgressCallback& callback;
            std::string stage;
            std::thread::id caller = std::this_thread::get_id();
            void operator()(float value) const {
                const bool report = std::this_thread::get_id() == caller;
                core::reportProgress(stop, report ? callback : ExportProgressCallback{}, value, stage);
            }
        };

        // Marching cubes on yes/no cells. Crossings sit midway between cell centers, so flat voxel
        // walls stay flat and in place. Corners are numbered x + 2y + 4z. Diagonal occupied corners
        // of a cube face are always separated; both cubes sharing the face agree, so no cracks open.
        struct Polygon {
            int size = 0;
            std::array<std::array<uint8_t, 2>, 12> edges{}; // Occupied corner and empty corner.
        };
        std::array<std::vector<Polygon>, 256> buildPolygons() {
            constexpr int faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
            const auto share_face = [](std::array<uint8_t, 2> a, std::array<uint8_t, 2> b) {
                return (a[0] & a[1] & b[0] & b[1]) || (a[0] | a[1] | b[0] | b[1]) != 7;
            };
            std::array<std::vector<Polygon>, 256> table;
            for (int config = 1; config < 255; ++config) {
                std::array<int, 64> next;
                next.fill(-1);
                const auto occupied = [&](int corner) { return (config >> corner) & 1; };
                for (const auto& face : faces)
                    for (int i = 0; i < 4; ++i) {
                        if (!occupied(face[i]) || occupied(face[(i + 1) % 4]))
                            continue;
                        int entry = i; // First corner of the occupied run that ends at i.
                        while (occupied(face[(entry + 3) % 4]))
                            entry = (entry + 3) % 4;
                        next[face[i] * 8 + face[(i + 1) % 4]] = face[entry] * 8 + face[(entry + 3) % 4];
                    }
                for (int start = 0; start < 64; ++start) {
                    if (next[start] < 0)
                        continue;
                    Polygon loop;
                    for (int edge = start; next[edge] >= 0;) {
                        loop.edges[loop.size++] = {uint8_t(edge / 8), uint8_t(edge % 8)};
                        edge = std::exchange(next[edge], -1);
                    }
                    // Fan from a vertex whose diagonals leave the cube faces, where the neighboring
                    // cube could add the same diagonal.
                    for (int turn = 0; turn < loop.size; ++turn) {
                        bool inside = true;
                        for (int i = 2; i + 1 < loop.size; ++i)
                            inside &= !share_face(loop.edges[0], loop.edges[i]);
                        if (inside)
                            break;
                        std::rotate(loop.edges.begin(), loop.edges.begin() + 1, loop.edges.begin() + loop.size);
                    }
                    table[config].push_back(loop);
                }
            }
            return table;
        }

        const std::array<std::vector<Polygon>, 256>& polygons() {
            static const auto table = buildPolygons();
            return table;
        }

        // Vertices use half-cell coordinates: cell centers are odd, voxel corners even.
        struct Surface {
            std::vector<I3> vertices;
            std::vector<Triangle> triangles;
            std::vector<Quadric> quadrics; // Area-weighted planes merged into each vertex, and their area.
            std::vector<double> areas;
            std::vector<uint8_t> border; // Set by simplify: vertices on the open edge of a partial surface.
        };

        // Whether a cell center satisfies dot(normal, p - origin) >= 0 for every given half-space. All
        // integer: with spans up to max_span, even the edge planes of a triangle stay below 2^63.
        constexpr int max_span = 4096;
        struct HalfSpace {
            glm::i64vec3 normal;
            I3 origin;
        };
        bool containsCellCenter(I3 lo, I3 hi, std::span<const HalfSpace> spaces) {
            const auto size = hi - lo;
            const int along = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1
                                                                                          : 2;
            const int u = (along + 1) % 3, w = (along + 2) % 3;
            const auto floor_div = [](int64_t a, int64_t b) { return a / b - (a % b != 0 && (a < 0) != (b < 0)); };
            I3 p;
            for (p[u] = lo[u] | 1; p[u] <= hi[u]; p[u] += 2)
                for (p[w] = lo[w] | 1; p[w] <= hi[w]; p[w] += 2) {
                    int64_t begin = lo[along], end = hi[along];
                    for (const auto& space : spaces) {
                        const int64_t slope = space.normal[along];
                        const int64_t rest = space.normal[u] * (p[u] - space.origin[u]) + space.normal[w] * (p[w] - space.origin[w]);
                        if (slope > 0)
                            begin = std::max(begin, space.origin[along] - floor_div(rest, slope));
                        else if (slope < 0)
                            end = std::min(end, space.origin[along] + floor_div(rest, -slope));
                        else if (rest < 0)
                            end = begin - 1;
                    }
                    if ((begin | 1) <= end)
                        return true;
                }
            return false;
        }
        // GLM's own versions accept floating point only.
        glm::i64vec3 cross64(glm::i64vec3 a, glm::i64vec3 b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        int64_t dot64(glm::i64vec3 a, glm::i64vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        // Whether moving triangle (from, a, b) to (to, a, b) sweeps over a cell center or puts one on the surface.
        bool sweepsCellCenter(I3 from, I3 to, I3 a, I3 b) {
            const auto lo = glm::min(glm::min(from, to), glm::min(a, b)), hi = glm::max(glm::max(from, to), glm::max(a, b));
            for (int axis = 0; axis < 3; ++axis)
                if ((lo[axis] | 1) > hi[axis])
                    return false;
            const std::array p{from, to, a, b};
            std::array<HalfSpace, 5> spaces;
            if (dot64(cross64(to - from, a - from), b - from) == 0) {
                const auto normal = cross64(a - to, b - to);
                spaces[0] = {normal, to};
                spaces[1] = {-normal, to};
                const std::array corner{to, a, b};
                for (int i = 0; i < 3; ++i)
                    spaces[2 + i] = {cross64(normal, corner[(i + 1) % 3] - corner[i]), corner[i]};
                return containsCellCenter(glm::min(to, glm::min(a, b)), glm::max(to, glm::max(a, b)), spaces);
            }
            for (int i = 0; i < 4; ++i) {
                const auto &o = p[(i + 1) % 4], &q = p[(i + 2) % 4], &r = p[(i + 3) % 4];
                const auto normal = cross64(q - o, r - o);
                spaces[i] = {dot64(normal, p[i] - o) > 0 ? normal : -normal, o};
            }
            return containsCellCenter(lo, hi, std::span(spaces).first(4));
        }

        struct SimplifyOptions {
            double tolerance = 0; // Half cells.
            bool keep_cells = true;
            size_t target = 0;
        };
        template <class MeshT>
        class CollapseRules : public OpenMesh::Decimater::ModBaseT<MeshT> {
        public:
            DECIMATING_MODULE(CollapseRules, MeshT, CollapseRules);
            explicit CollapseRules(Mesh& mesh) : Base(mesh, false) {}
            float collapse_priority(const CollapseInfo& c) override {
                constexpr float illegal = float(Base::ILLEGAL_COLLAPSE);
                const auto& mesh = Base::mesh();
                // An open edge belongs to a neighboring part as well, so it must stay as it is.
                if (mesh.is_boundary(c.v0))
                    return illegal;
                const auto from = surface->vertices[c.v0.idx()], to = surface->vertices[c.v1.idx()];
                auto planes = surface->quadrics[c.v0.idx()];
                planes += surface->quadrics[c.v1.idx()];
                const double area = surface->areas[c.v0.idx()] + surface->areas[c.v1.idx()];
                const double error = std::sqrt(std::max(0., planes(OpenMesh::Vec3d(to.x, to.y, to.z))) / area);
                if (error > options.tolerance)
                    return illegal;
                const bool open_target = mesh.is_boundary(c.v1);
                for (const auto h : mesh.voh_range(c.v0)) {
                    const auto a = mesh.to_vertex_handle(h), b = mesh.to_vertex_handle(mesh.next_halfedge_handle(h));
                    // The neighboring part may already connect two of its open vertices.
                    if (open_target && a != c.v1 && a != c.vl && a != c.vr && mesh.is_boundary(a))
                        return illegal;
                    if (a == c.v1 || b == c.v1)
                        continue;
                    const auto pa = surface->vertices[a.idx()], pb = surface->vertices[b.idx()];
                    const auto span = glm::max(glm::max(from, to), glm::max(pa, pb)) - glm::min(glm::min(from, to), glm::min(pa, pb));
                    if (std::max({span.x, span.y, span.z}) > max_span)
                        return illegal;
                    const auto before = glm::cross(D3(pa - from), D3(pb - from)), after = glm::cross(D3(pa - to), D3(pb - to));
                    // At most 60 degrees of turn; also rejects triangles without an area.
                    if (glm::dot(before, after) <= .5 * glm::length(before) * glm::length(after))
                        return illegal;
                    if (options.keep_cells && sweepsCellCenter(from, to, pa, pb))
                        return illegal;
                }
                // Short edges first among equals, which avoids needles on flat ground.
                return float(error + 1e-4 * glm::length(D3(to - from)));
            }
            void postprocess_collapse(const CollapseInfo& c) override {
                surface->quadrics[c.v1.idx()] += surface->quadrics[c.v0.idx()];
                surface->areas[c.v1.idx()] += surface->areas[c.v0.idx()];
            }
            Surface* surface = nullptr;
            SimplifyOptions options;
        };
        struct CancelObserver : OpenMesh::Decimater::Observer {
            explicit CancelObserver(std::function<void(size_t)> notify) : Observer(1024), notify_(std::move(notify)) {}
            void notify(size_t collapses) override { notify_(collapses); }
            std::function<void(size_t)> notify_;
        };
        // OpenMesh stores vertex, edge, face, and halfedge handles as signed 32-bit ints, with two
        // halfedges per edge and up to three edges per triangle on open partial surfaces.
        constexpr size_t max_openmesh_vertices = size_t(std::numeric_limits<int>::max());
        constexpr size_t max_openmesh_triangles = size_t(std::numeric_limits<int>::max()) / 6;

        // Simplifies in place. Vertices on an open edge never move; vertices keep their indices, used or not.
        void simplify(Surface& surface, const SimplifyOptions& options, const std::function<void(size_t)>& notify) {
            if (surface.vertices.size() >= max_openmesh_vertices || surface.triangles.size() > max_openmesh_triangles)
                throw core::collisionError("collision.output_limit", "Collision mesh exceeds the OpenMesh handle limit; increase cell size and regenerate", lfs::ErrorCode::ResourceExhausted);
            surface.border.assign(surface.vertices.size(), 0);
            HalfEdgeMesh mesh;
            mesh.request_vertex_status();
            mesh.request_edge_status();
            mesh.request_halfedge_status();
            mesh.request_face_status();
            mesh.reserve(surface.vertices.size(), surface.triangles.size() * 3 / 2, surface.triangles.size());
            for (size_t i = 0; i < surface.vertices.size(); ++i)
                mesh.add_vertex({0, 0, 0}); // Positions stay in the surface, as exact integers.
            using Vertex = HalfEdgeMesh::VertexHandle;
            for (const auto& t : surface.triangles)
                if (!mesh.add_face(Vertex(int(t[0])), Vertex(int(t[1])), Vertex(int(t[2]))).is_valid()) {
                    // A part whose open edge touches itself may not be representable. Leave it to the next pass.
                    surface.border.assign(surface.vertices.size(), 1);
                    return;
                }
            for (const auto v : mesh.vertices())
                surface.border[v.idx()] = mesh.is_boundary(v);
            OpenMesh::Decimater::DecimaterT<HalfEdgeMesh> decimater(mesh);
            CollapseRules<HalfEdgeMesh>::Handle rules;
            decimater.add(rules);
            decimater.module(rules).surface = &surface;
            decimater.module(rules).options = options;
            CancelObserver observer(notify);
            decimater.set_observer(&observer);
            if (!decimater.initialize())
                throw core::collisionError("selection.operation_failed_generic", "Cannot initialize the mesh decimater", lfs::ErrorCode::Internal);
            options.target ? decimater.decimate_to_faces(0, options.target) : decimater.decimate();
            surface.triangles.clear();
            for (const auto f : mesh.faces()) {
                if (mesh.status(f).deleted())
                    continue;
                auto& t = surface.triangles.emplace_back();
                auto v = mesh.cfv_iter(f);
                for (auto& index : t)
                    index = uint32_t((v++)->idx());
            }
        }

        // Chunks of cubes that can contain surface. Cube c joins cells c - 1 and c on every axis.
        std::vector<I3> surfaceChunks(const core::CollisionVolume& v, const std::stop_token& stop) {
            std::vector<uint64_t> keys;
            // A memory budget: the list takes 8 bytes per chunk, and extraction another surface record for each.
            constexpr size_t max_chunks = size_t(1) << 24;
            size_t compact_at = size_t(1) << 20;
            const auto require = [&](size_t count) {
                if (count > max_chunks)
                    throw core::collisionError("collision.output_limit", "Collision mesh covers too many blocks; increase cell size and regenerate", lfs::ErrorCode::ResourceExhausted);
            };
            const auto compact = [&] {
                std::ranges::sort(keys);
                keys.erase(std::ranges::unique(keys).begin(), keys.end());
                require(keys.size());
                compact_at = std::max(compact_at, keys.size() * 2); // Do not sort again until it doubles.
            };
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
                const auto first = lo / chunk_cells, last = hi / chunk_cells;
                const auto span = glm::i64vec3(last - first) + int64_t(1), inner = glm::max(span - int64_t(2), int64_t(0));
                require(size_t(span.x * span.y * span.z - inner.x * inner.y * inner.z)); // Before a large solid node lists them.
                for (int z = first.z; z <= last.z; ++z)
                    for (int y = first.y; y <= last.y; ++y) {
                        // Chunks strictly inside a solid node have no surface.
                        const bool shell = z == first.z || z == last.z || y == first.y || y == last.y;
                        for (int x = first.x; x <= last.x; x += shell ? 1 : std::max(1, last.x - first.x))
                            keys.push_back(uint64_t(z) << 42 | uint64_t(y) << 21 | uint64_t(x));
                    }
                if (keys.size() > compact_at)
                    compact();
            };
            visit(visit, 0, {}, v.edge);
            compact();
            std::vector<I3> chunks;
            chunks.reserve(keys.size());
            for (const auto key : keys)
                chunks.emplace_back(int(key & 0x1fffff), int(key >> 21 & 0x1fffff), int(key >> 42));
            return chunks;
        }

        Surface extractChunk(const core::CollisionVolume& v, I3 chunk) {
            constexpr int side = chunk_cells + 4; // One extra block below, for the cells at chunk * 64 - 1.
            const auto base = chunk * chunk_cells - 4;
            std::vector<uint8_t> cells(size_t(side) * side * side);
            const auto at = [](I3 p) { return size_t(p.x) + side * (size_t(p.y) + side * size_t(p.z)); };
            I3 block;
            for (block.z = 0; block.z < side; block.z += 4)
                for (block.y = 0; block.y < side; block.y += 4)
                    for (block.x = 0; block.x < side; block.x += 4)
                        for (auto mask = blockCells(v, base + block); mask; mask &= mask - 1) {
                            const int b = std::countr_zero(mask);
                            cells[at(block + I3(b & 3, (b >> 2) & 3, b >> 4))] = 1;
                        }
            Surface surface;
            std::vector<uint32_t> index(cells.size() * 3, none); // By the lower cell of a crossing, and its axis.
            I3 cube;
            for (cube.z = 4; cube.z < side; ++cube.z)
                for (cube.y = 4; cube.y < side; ++cube.y) {
                    const auto column = [&](int x) {
                        int result = 0;
                        for (int i = 0; i < 4; ++i)
                            result |= cells[at({x, cube.y - 1 + (i & 1), cube.z - 1 + (i >> 1)})] << (2 * i);
                        return result;
                    };
                    int lower = column(3);
                    for (cube.x = 4; cube.x < side; ++cube.x) {
                        const int upper = column(cube.x), config = lower | upper << 1;
                        lower = upper;
                        for (const auto& polygon : polygons()[config]) {
                            std::array<uint32_t, 12> ring;
                            for (int i = 0; i < polygon.size; ++i) {
                                const auto cell = [&](int corner) { return cube - 1 + I3(corner & 1, (corner >> 1) & 1, corner >> 2); };
                                const auto inside = cell(polygon.edges[i][0]), outside = cell(polygon.edges[i][1]);
                                const int axis = inside.x != outside.x ? 0 : inside.y != outside.y ? 1
                                                                                                   : 2;
                                auto& slot = index[at(glm::min(inside, outside)) * 3 + axis];
                                if (slot == none) {
                                    slot = uint32_t(surface.vertices.size());
                                    surface.vertices.push_back(2 * base + inside + outside + 1);
                                }
                                ring[i] = slot;
                            }
                            for (int i = 1; i + 1 < polygon.size; ++i)
                                surface.triangles.push_back({ring[0], ring[i], ring[i + 1]});
                        }
                    }
                }
            surface.quadrics.resize(surface.vertices.size());
            surface.areas.resize(surface.vertices.size());
            for (const auto& t : surface.triangles) {
                const D3 a(surface.vertices[t[0]]), b(surface.vertices[t[1]]), c(surface.vertices[t[2]]);
                auto normal = glm::cross(b - a, c - a);
                const double length = glm::length(normal);
                normal /= length;
                Quadric plane(normal.x, normal.y, normal.z, -glm::dot(normal, a));
                plane *= length / 2;
                for (const auto i : t) {
                    surface.quadrics[i] += plane;
                    surface.areas[i] += length / 2;
                }
            }
            return surface;
        }

        struct Hash {
            size_t operator()(I3 p) const {
                auto h = uint64_t(uint32_t(p.x)) * 0x9e3779b97f4a7c15u ^ uint64_t(uint32_t(p.y)) * 0xc2b2ae3d27d4eb4fu ^ uint64_t(uint32_t(p.z)) * 0x165667b19e3779f9u;
                return size_t(h ^ h >> 29);
            }
        };
        Surface join(std::vector<Surface>& parts, const Reporter& report) {
            Surface result;
            std::unordered_map<I3, uint32_t, Hash> border;
            std::vector<uint32_t> index;
            for (auto& part : parts) {
                report(.55f);
                index.assign(part.vertices.size(), none);
                for (auto t : part.triangles) {
                    for (auto& i : t) {
                        auto& slot = index[i];
                        if (slot == none) {
                            const auto next = uint32_t(result.vertices.size());
                            slot = part.border[i] ? border.try_emplace(part.vertices[i], next).first->second : next;
                            if (slot == next) {
                                if (result.vertices.size() >= max_openmesh_triangles)
                                    throw core::collisionError("collision.output_limit", "Collision mesh exceeds the vertex limit; increase cell size and regenerate", lfs::ErrorCode::ResourceExhausted);
                                result.vertices.push_back(part.vertices[i]);
                                result.quadrics.push_back(part.quadrics[i]);
                                result.areas.push_back(part.areas[i]);
                            } else {
                                result.quadrics[slot] += part.quadrics[i];
                                result.areas[slot] += part.areas[i];
                            }
                        }
                        i = slot;
                    }
                    if (result.triangles.size() >= max_openmesh_triangles)
                        throw core::collisionError("collision.output_limit", "Collision mesh exceeds the triangle limit; increase cell size and regenerate", lfs::ErrorCode::ResourceExhausted);
                    result.triangles.push_back(t);
                }
                part = {};
            }
            return result;
        }

        void dropSmallPieces(Surface& surface, double min_half_cells) {
            std::vector<uint32_t> parent(surface.vertices.size());
            std::iota(parent.begin(), parent.end(), 0u);
            const auto root = [&](uint32_t i) {
                while (parent[i] != i)
                    i = parent[i] = parent[parent[i]];
                return i;
            };
            for (const auto& t : surface.triangles)
                for (int i = 1; i < 3; ++i)
                    parent[root(t[i])] = root(t[0]);
            std::vector<std::array<I3, 2>> bounds(surface.vertices.size(), {I3(std::numeric_limits<int>::max()), I3(0)});
            for (size_t i = 0; i < surface.vertices.size(); ++i) {
                auto& [lo, hi] = bounds[root(uint32_t(i))];
                lo = glm::min(lo, surface.vertices[i]);
                hi = glm::max(hi, surface.vertices[i]);
            }
            std::erase_if(surface.triangles, [&](const Triangle& t) {
                const auto& [lo, hi] = bounds[root(t[0])];
                const auto size = hi - lo;
                return std::max({size.x, size.y, size.z}) < min_half_cells;
            });
        }

        // Simplifies cubic groups of triangles in parallel. Each pass uses larger, shifted groups, so the
        // seams that one pass had to leave alone lie inside the groups of the next.
        void simplifyGroups(Surface& surface, int cells, int shift, const SimplifyOptions& options,
                            const Reporter& report, float begin, float end) {
            struct Keyed {
                uint64_t key;
                Triangle triangle;
            };
            std::vector<Keyed> keyed;
            keyed.reserve(surface.triangles.size());
            for (const auto& t : surface.triangles) {
                const auto center = (glm::i64vec3(surface.vertices[t[0]]) + glm::i64vec3(surface.vertices[t[1]]) + glm::i64vec3(surface.vertices[t[2]])) / int64_t(3);
                const auto group = (center + int64_t(2 * shift)) / int64_t(2 * cells);
                keyed.push_back({uint64_t(group.z) << 42 | uint64_t(group.y) << 21 | uint64_t(group.x), t});
            }
            std::ranges::stable_sort(keyed, {}, &Keyed::key);
            std::vector<size_t> starts;
            for (size_t i = 0; i < keyed.size(); ++i)
                if (!i || keyed[i].key != keyed[i - 1].key)
                    starts.push_back(i);
            starts.push_back(keyed.size());
            struct Seam {
                uint32_t vertex;
                Quadric quadric;
                double area;
            };
            struct Result {
                std::vector<Triangle> triangles;
                std::vector<Seam> seams;
            };
            std::vector<Result> results(starts.size() - 1);
            std::atomic<size_t> done = 0;
            const auto progress = [&] { report(begin + (end - begin) * float(done.load(std::memory_order_relaxed)) / float(keyed.size())); };
            tbb::parallel_for(size_t(0), results.size(), [&](size_t g) {
                progress();
                Surface local;
                std::vector<uint32_t> global;
                std::unordered_map<uint32_t, uint32_t> index;
                index.reserve(starts[g + 1] - starts[g]);
                for (size_t i = starts[g]; i < starts[g + 1]; ++i) {
                    auto t = keyed[i].triangle;
                    for (auto& v : t) {
                        const auto [slot, added] = index.try_emplace(v, uint32_t(global.size()));
                        if (added) {
                            global.push_back(v);
                            local.vertices.push_back(surface.vertices[v]);
                            local.quadrics.push_back(surface.quadrics[v]);
                            local.areas.push_back(surface.areas[v]);
                        }
                        v = slot->second;
                    }
                    local.triangles.push_back(t);
                }
                simplify(local, options, [&](size_t) { progress(); });
                auto& result = results[g];
                result.triangles = std::move(local.triangles);
                for (auto& t : result.triangles)
                    for (auto& v : t)
                        v = global[v];
                // Only this group touches its inner vertices. Seam vertices are shared, so keep what this
                // group added and sum it up afterwards.
                for (size_t i = 0; i < global.size(); ++i)
                    if (!local.border[i]) {
                        surface.quadrics[global[i]] = local.quadrics[i];
                        surface.areas[global[i]] = local.areas[i];
                    } else if (local.areas[i] != surface.areas[global[i]]) {
                        auto before = surface.quadrics[global[i]];
                        before *= -1;
                        local.quadrics[i] += before;
                        result.seams.push_back({global[i], local.quadrics[i], local.areas[i] - surface.areas[global[i]]});
                    }
                done += starts[g + 1] - starts[g];
            });
            surface.triangles.clear();
            for (const auto& result : results) {
                surface.triangles.insert(surface.triangles.end(), result.triangles.begin(), result.triangles.end());
                for (const auto& seam : result.seams) {
                    surface.quadrics[seam.vertex] += seam.quadric;
                    surface.areas[seam.vertex] += seam.area;
                }
            }
        }
    } // namespace

    CollisionMesh buildCollisionMesh(const core::CollisionVolume& v, const CollisionMeshSettings& settings,
                                     std::stop_token stop, ExportProgressCallback progress) try {
        settings.validate();
        if (!v.occupied_count)
            throw core::collisionError("collision.empty", "The collision volume has no occupied cells to export", lfs::ErrorCode::InvalidArgument);
        const Reporter report{stop, progress, core::collisionStage("collision.simplifying", "Simplifying collision mesh")};
        SimplifyOptions options{.tolerance = 2. * settings.tolerance, .keep_cells = settings.keep_cells};
        const auto chunks = surfaceChunks(v, stop);
        std::vector<Surface> parts(chunks.size());
        std::atomic<size_t> done = 0;
        const auto chunk_progress = [&] { report(.5f * float(done.load(std::memory_order_relaxed)) / float(chunks.size())); };
        tbb::parallel_for(size_t(0), chunks.size(), [&](size_t i) {
            chunk_progress();
            parts[i] = extractChunk(v, chunks[i]);
            simplify(parts[i], options, [&](size_t) { chunk_progress(); });
            ++done;
        });
        auto surface = join(parts, report);
        if (settings.min_piece > 0)
            dropSmallPieces(surface, 2. * settings.min_piece / v.settings.voxel_size);
        // One pass over everything has no seams, but runs on a single thread.
        constexpr size_t single_pass = 100000;
        if (surface.triangles.size() > single_pass) {
            simplifyGroups(surface, 2 * chunk_cells, chunk_cells / 2, options, report, .6f, .75f);
            simplifyGroups(surface, 8 * chunk_cells, 5 * chunk_cells / 2, options, report, .75f, .9f);
        }
        if (surface.triangles.size() <= single_pass)
            simplify(surface, options, [&](size_t) { report(.9f); });
        if (settings.target_triangles && surface.triangles.size() > settings.target_triangles) {
            const auto excess = float(surface.triangles.size() - settings.target_triangles) / 2;
            simplify(surface, {.tolerance = std::numeric_limits<double>::infinity(), .keep_cells = false, .target = size_t(settings.target_triangles)},
                     [&](size_t collapses) { report(.9f + .09f * std::min(1.f, float(collapses) / excess)); });
        }
        CollisionMesh mesh{.triangles = std::move(surface.triangles)};
        std::vector<uint32_t> index(surface.vertices.size(), none);
        for (auto& t : mesh.triangles)
            for (auto& i : t) {
                if (index[i] == none) {
                    index[i] = uint32_t(mesh.vertices.size());
                    mesh.vertices.push_back(surface.vertices[i]);
                }
                i = index[i];
            }
        if (mesh.triangles.empty())
            throw core::collisionError("collision.pieces_empty", "Every piece of the collision mesh is smaller than the minimum piece size", lfs::ErrorCode::InvalidArgument);
        report(1);
        return mesh;
    } catch (const std::bad_alloc&) {
        throw core::collisionError("collision.output_limit", "Not enough memory to build the collision mesh; increase cell size and regenerate", lfs::ErrorCode::ResourceExhausted);
    }
} // namespace lfs::io
