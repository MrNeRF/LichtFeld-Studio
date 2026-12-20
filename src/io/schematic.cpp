/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "io/schematic.hpp"
#include "core/file_extensions.hpp"
#include "core/splat_data.hpp"
#include "io/atomic_output.hpp"
#include "io/loader.hpp"
#include <array>
#include <cmath>
#include <format>
#include <zlib.h>

namespace lfs::io {
    namespace {
        // Clean-room sRGB swatches authored from general material knowledge.
        // Identifiers are interoperability data. No game textures were sampled.
        constexpr BlockMaterial materials[] = {
            {"minecraft:stone", 0x828180, true, "minecraft:stone_slab[type=bottom]"},
            {"minecraft:smooth_stone", 0xa09f9e, false, "minecraft:smooth_stone_slab[type=bottom]"},
            {"minecraft:stone_bricks", 0x858483, true, "minecraft:stone_brick_slab[type=bottom]"},
            {"minecraft:cracked_stone_bricks", 0x797874, true},
            {"minecraft:cobblestone", 0x777674, true, "minecraft:cobblestone_slab[type=bottom]"},
            {"minecraft:mossy_cobblestone", 0x687259, true, "minecraft:mossy_cobblestone_slab[type=bottom]"},
            {"minecraft:mossy_stone_bricks", 0x747960, true, "minecraft:mossy_stone_brick_slab[type=bottom]"},
            {"minecraft:andesite", 0x898886, true, "minecraft:andesite_slab[type=bottom]"},
            {"minecraft:polished_andesite", 0x908f8e, false, "minecraft:polished_andesite_slab[type=bottom]"},
            {"minecraft:granite", 0x996e60, true, "minecraft:granite_slab[type=bottom]"},
            {"minecraft:polished_granite", 0xa57566, false, "minecraft:polished_granite_slab[type=bottom]"},
            {"minecraft:tuff", 0x676a61, true, "minecraft:tuff_slab[type=bottom]"},
            {"minecraft:polished_tuff", 0x60615a, false, "minecraft:polished_tuff_slab[type=bottom]"},
            {"minecraft:tuff_bricks", 0x5b6058, true, "minecraft:tuff_brick_slab[type=bottom]"},
            {"minecraft:deepslate", 0x4a4a50, true},
            {"minecraft:cobbled_deepslate", 0x47464b, true, "minecraft:cobbled_deepslate_slab[type=bottom]"},
            {"minecraft:polished_deepslate", 0x515055, false, "minecraft:polished_deepslate_slab[type=bottom]"},
            {"minecraft:deepslate_bricks", 0x414045, true, "minecraft:deepslate_brick_slab[type=bottom]"},
            {"minecraft:deepslate_tiles", 0x36363a, true, "minecraft:deepslate_tile_slab[type=bottom]"},
            {"minecraft:blackstone", 0x2e282e, true, "minecraft:blackstone_slab[type=bottom]"},
            {"minecraft:polished_blackstone", 0x383039, false, "minecraft:polished_blackstone_slab[type=bottom]"},
            {"minecraft:polished_blackstone_bricks", 0x312c34, true, "minecraft:polished_blackstone_brick_slab[type=bottom]"},
            {"minecraft:basalt", 0x514c53, true},
            {"minecraft:smooth_basalt", 0x49474b, false},
            {"minecraft:calcite", 0xe1dfdc, false},
            {"minecraft:quartz_block", 0xece8e1, false, "minecraft:quartz_slab[type=bottom]"},
            {"minecraft:smooth_quartz", 0xf1ede7, false, "minecraft:smooth_quartz_slab[type=bottom]"},
            {"minecraft:quartz_bricks", 0xe7e3db, true},
            {"minecraft:sandstone", 0xdfce98, true, "minecraft:sandstone_slab[type=bottom]"},
            {"minecraft:smooth_sandstone", 0xe6d6a5, false, "minecraft:smooth_sandstone_slab[type=bottom]"},
            {"minecraft:cut_sandstone", 0xdac993, false, "minecraft:cut_sandstone_slab[type=bottom]"},
            {"minecraft:red_sandstone", 0xb85b21, true, "minecraft:red_sandstone_slab[type=bottom]"},
            {"minecraft:smooth_red_sandstone", 0xc4672c, false, "minecraft:smooth_red_sandstone_slab[type=bottom]"},
            {"minecraft:cut_red_sandstone", 0xb2612b, false, "minecraft:cut_red_sandstone_slab[type=bottom]"},
            {"minecraft:bricks", 0x9d5647, true, "minecraft:brick_slab[type=bottom]"},
            {"minecraft:mud_bricks", 0x8b654e, true, "minecraft:mud_brick_slab[type=bottom]"},
            {"minecraft:packed_mud", 0x906b4d, true},
            {"minecraft:clay", 0xa2a8b5, false},
            {"minecraft:dripstone_block", 0x886c5b, true},
            {"minecraft:terracotta", 0xa25e42, false},
            {"minecraft:brown_terracotta", 0x503326, false},
            {"minecraft:red_terracotta", 0x913e2f, false},
            {"minecraft:orange_terracotta", 0xa9552a, false},
            {"minecraft:yellow_terracotta", 0xb68131, false},
            {"minecraft:white_concrete", 0xd9dce0, false},
            {"minecraft:light_gray_concrete", 0x83857f, false},
            {"minecraft:gray_concrete", 0x393e40, false},
            {"minecraft:black_concrete", 0x17191c, false},
            {"minecraft:brown_concrete", 0x61412d, false},
            {"minecraft:red_concrete", 0x922d24, false},
            {"minecraft:yellow_concrete", 0xdb9e23, false},
            {"minecraft:green_concrete", 0x475725, false},
            {"minecraft:cyan_concrete", 0x196c78, false},
            {"minecraft:blue_concrete", 0x34497c, false},
            {"minecraft:oak_planks", 0xb48d56, true, "minecraft:oak_slab[type=bottom]"},
            {"minecraft:spruce_planks", 0x765536, true, "minecraft:spruce_slab[type=bottom]"},
            {"minecraft:birch_planks", 0xceaf76, true, "minecraft:birch_slab[type=bottom]"},
            {"minecraft:jungle_planks", 0xac7552, true, "minecraft:jungle_slab[type=bottom]"},
            {"minecraft:dark_oak_planks", 0x49301b, true, "minecraft:dark_oak_slab[type=bottom]"},
            {"minecraft:acacia_planks", 0xaf5f39, true, "minecraft:acacia_slab[type=bottom]"},
            {"minecraft:mangrove_planks", 0x813b31, true, "minecraft:mangrove_slab[type=bottom]"},
            {"minecraft:cherry_planks", 0xdeb2aa, true, "minecraft:cherry_slab[type=bottom]"},
            {"minecraft:stripped_oak_log", 0xb18a52, true},
            {"minecraft:stripped_spruce_log", 0x795734, true},
            {"minecraft:stripped_birch_log", 0xd1bb86, true},
            {"minecraft:stripped_dark_oak_log", 0x493322, true},
            {"minecraft:stripped_jungle_log", 0xae8053, true},
            {"minecraft:stripped_mangrove_log", 0x78372b, true},
            {"minecraft:oak_log", 0x674e30, true},
            {"minecraft:spruce_log", 0x423122, true},
            {"minecraft:dark_oak_log", 0x382617, true},
            {"minecraft:waxed_cut_copper", 0xc67a54, true, "minecraft:waxed_cut_copper_slab[type=bottom]"},
            {"minecraft:waxed_exposed_cut_copper", 0xa37c66, true, "minecraft:waxed_exposed_cut_copper_slab[type=bottom]"},
            {"minecraft:waxed_weathered_cut_copper", 0x658d77, true, "minecraft:waxed_weathered_cut_copper_slab[type=bottom]"},
            {"minecraft:waxed_oxidized_cut_copper", 0x449c88, true, "minecraft:waxed_oxidized_cut_copper_slab[type=bottom]"},
            {"minecraft:prismarine_bricks", 0x609c93, true, "minecraft:prismarine_brick_slab[type=bottom]"},
            {"minecraft:dark_prismarine", 0x355c55, true, "minecraft:dark_prismarine_slab[type=bottom]"},
            {"minecraft:moss_block", 0x586d32, true},
            {"minecraft:rooted_dirt", 0x855e46, true},
            {"minecraft:coarse_dirt", 0x78553d, true},
            {"minecraft:oak_leaves[persistent=true]", 0x527631, true},
            {"minecraft:spruce_leaves[persistent=true]", 0x375b3a, true},
            {"minecraft:birch_leaves[persistent=true]", 0x76954c, true},
            {"minecraft:azalea_leaves[persistent=true]", 0x638337, true},
        };
        static_assert(2 * std::size(materials) < 16384); // Two VarInt bytes including air.
        glm::vec3 lab(glm::vec3 c) {
            float l = std::cbrt(glm::dot(c, glm::vec3(.41222147, .53633254, .05144599)));
            float m = std::cbrt(glm::dot(c, glm::vec3(.2119035, .6806995, .107397)));
            float s = std::cbrt(glm::dot(c, glm::vec3(.08830246, .28171884, .6299787)));
            return {.21045426f * l + .7936178f * m - .00407205f * s, 1.9779985f * l - 2.4285922f * m + .4505937f * s, .02590404f * l + .78277177f * m - .80867577f * s};
        }
        size_t match(glm::vec3 color, float roughness, bool low_top, bool foliage) {
            static const auto swatches = [] {
                std::array<glm::vec3, std::size(materials)> table;
                for (size_t i = 0; i < table.size(); ++i) {
                    const auto c = materials[i].srgb;
                    auto channel = [&](int shift) { return core::voxel::linear(float((c >> shift) & 255) / 255); };
                    table[i] = lab({channel(16), channel(8), channel(0)});
                }
                return table;
            }();
            const auto target = lab(color);
            const bool neutral = glm::length(glm::vec2(target.y, target.z)) < .045f;
            size_t best = 0;
            float distance = INFINITY;
            for (size_t i = 0; i < swatches.size(); ++i) {
                const auto& material = materials[i];
                const auto swatch = swatches[i];
                if (foliage && !material.state.ends_with("_leaves[persistent=true]"))
                    continue;
                if (!foliage && neutral && glm::length(glm::vec2(swatch.y, swatch.z)) > .025f)
                    continue;
                if (material.state.ends_with("terracotta") && (neutral || target.y < .015f || target.z < .03f))
                    continue;
                auto d = target - swatch;
                const float texture = material.textured ? 1.f - roughness : roughness;
                // A close slab is preferable to a full cube on a low ledge.
                float score = glm::dot(d, d) + .005f * texture + (low_top && material.slab.empty() ? .0025f : 0.f);
                if (score < distance) {
                    distance = score;
                    best = i;
                }
            }
            return best;
        }
        struct Nbt {
            std::vector<uint8_t> bytes;
            void integer(uint32_t v, int count = 4) {
                while (count)
                    bytes.push_back(uint8_t(v >> (8 * --count)));
            }
            void string(std::string_view s) {
                integer(s.size(), 2);
                bytes.insert(bytes.end(), s.begin(), s.end());
            }
            void tag(uint8_t type, std::string_view name) {
                bytes.push_back(type);
                string(name);
            }
            void number(std::string_view name, int v) {
                tag(3, name);
                integer(v);
            }
            void text(std::string_view name, std::string_view s) {
                tag(8, name);
                string(s);
            }
            void end() { bytes.push_back(0); }
        };
        void save(const std::filesystem::path& path, const Nbt& header, std::span<const uint8_t> data, std::stop_token stop, const core::ProgressCallback& progress) {
            if (auto r = ensure_output_parent_directory(path); !r)
                throw lfs::Exception(to_lfs_error(r.error(), LFS_SOURCE_SITE_CURRENT()));
            ScopedAtomicOutputFile output(path);
            auto tmp = core::native_fs::native_path(output.temp_path());
#ifdef _WIN32
            auto file = gzopen_w(tmp.c_str(), "wb");
#else
            auto file = gzopen(tmp.c_str(), "wb");
#endif
            std::unique_ptr<gzFile_s, decltype(&gzclose)> handle(file, gzclose);
            auto fail = [&] { return core::collisionError("collision.export_write", "Cannot write compressed schematic", lfs::ErrorCode::Internal, core::path_to_utf8(path)); };
            if (!file)
                throw fail();
            auto write = [&](std::span<const uint8_t> bytes) {
                if (gzwrite(file, bytes.data(), unsigned(bytes.size())) != int(bytes.size()))
                    throw fail();
            };
            write(header.bytes);
            for (size_t i = 0; i < data.size(); i += 65536) {
                core::reportProgress(stop, progress, .85f + .14f * i / data.size(), "Compressing schematic");
                write(data.subspan(i, std::min<size_t>(65536, data.size() - i)));
            }
            const uint8_t end = 0;
            write({&end, 1});
            if (gzclose(handle.release()) != Z_OK)
                throw fail();
            core::reportProgress(stop, progress, 1, "Publishing schematic");
            if (auto r = output.commit(); !r)
                throw lfs::Exception(to_lfs_error(r.error(), LFS_SOURCE_SITE_CURRENT()));
        }
    } // namespace
    std::span<const BlockMaterial> architecturalPalette() { return materials; }

    SchematicStats writeSchematic(const core::ColoredVoxels& volume, const std::filesystem::path& path, core::CollisionSettings settings,
                                  std::stop_token stop, core::ProgressCallback progress, core::SurfaceOptions options) {
        settings.validate();
        const auto dims = volume.grid.dims;
        if (!core::has_extension(path, ".schem") || !glm::all(glm::greaterThan(dims, glm::ivec3(0))) ||
            !glm::all(glm::lessThanEqual(dims, glm::ivec3(32767))) || volume.grid.count() != volume.cells.size() || volume.grid.count() > core::max_schematic_cells ||
            (!volume.heights.empty() && volume.heights.size() != volume.cells.size()))
            throw core::collisionError("collision.geometry_invalid", "Expected .schem output and valid colored grid", lfs::ErrorCode::InvalidArgument);
        const float threshold = -std::log1p(-settings.opacity);
        auto index = [&](glm::ivec3 p) { return (size_t(p.y) * dims.z + p.z) * dims.x + p.x; };
        auto center = [&](glm::ivec3 p) { return volume.grid.origin + volume.grid.size * (glm::vec3(p) + .5f); };
        core::preflightSurfaceMemory(volume.grid.count() * core::schematicScratchPerCell(options));
        std::vector<uint8_t> mask(volume.grid.count());
        for (size_t i = 0; i < mask.size(); ++i) {
            if (!(i % 65536))
                core::reportProgress(stop, progress, .1f * i / mask.size(), "Filtering surfaces");
            const auto c = volume.cells[i];
            if (!(c.w > 0 && c.w >= threshold))
                continue;
            auto pos = center(glm::ivec3(i % dims.x, i / dims.x / dims.z, (i / dims.x) % dims.z));
            mask[i] = glm::all(glm::greaterThanEqual(pos, options.low)) && glm::all(glm::lessThan(pos, options.high));
        }
        constexpr glm::ivec3 down(0, 1, 0);
        auto occupied = [&](glm::ivec3 p) {
            if (glm::any(glm::lessThan(p, glm::ivec3(0))) || glm::any(glm::greaterThanEqual(p, dims)))
                return false;
            return mask[index(p)] != 0;
        };
        // Estimate scatter once per four-block tile. A 13-cube must contain
        // more bright samples than a face and gaps in all three directions.
        // Require additional green evidence in the midtones for foliage.
        enum class Region : uint8_t { Unknown,
                                      Surface,
                                      Scatter,
                                      Foliage };
        const auto tiles = (dims + 3) / 4;
        std::vector<Region> regions(options.reject_white ? size_t(tiles.x) * tiles.y * tiles.z : 0);
        auto regionAt = [&](glm::ivec3 p) -> Region& {
            const auto t = p / 4;
            return regions[(size_t(t.y) * tiles.z + t.z) * tiles.x + t.x];
        };
        auto classify = [&](glm::ivec3 p) {
            auto& result = regionAt(p);
            if (result != Region::Unknown)
                return result;
            const auto mid = (p / 4) * 4 + 2;
            constexpr int radius = 6, side = 2 * radius + 1;
            int bright = 0, midtones = 0, green = 0;
            glm::ivec3 gaps(0);
            for (int y = -radius; y <= radius; ++y)
                for (int z = -radius; z <= radius; ++z)
                    for (int x = -radius; x <= radius; ++x) {
                        const auto q = mid + glm::ivec3(x, y, z);
                        if (!occupied(q))
                            continue;
                        const auto c = volume.cells[index(q)];
                        if (c.g > .05f && c.g < .55f) {
                            ++midtones;
                            green += c.g > c.r * 1.025f && c.g > c.b * .8f;
                        }
                        if (std::min({c.r, c.g, c.b}) < .68f)
                            continue;
                        ++bright;
                        for (int i = 0; i < 3; ++i) {
                            glm::ivec3 axis(0);
                            axis[i] = 1;
                            gaps[i] += !occupied(q + axis) && !occupied(q - axis);
                        }
                    }
            result = Region::Surface;
            const bool foliage = green >= 8 && green * 5 > midtones;
            if (glm::all(glm::greaterThan(gaps, glm::ivec3(5)))) {
                if (bright > side * side)
                    result = Region::Scatter;
                if (foliage && bright > side * side / 2)
                    result = Region::Foliage;
            }
            return result;
        };
        // A single ambiguous tile is insufficient evidence for a tree.
        auto foliageCluster = [&](glm::ivec3 p) {
            if (regionAt(p) != Region::Foliage)
                return false;
            int nearby = 0;
            for (int axis = 0; axis < 3; ++axis)
                for (int step : {-4, 4}) {
                    auto q = p;
                    q[axis] += step;
                    if (q[axis] >= 0 && q[axis] < dims[axis] && regionAt(q) == Region::Foliage)
                        ++nearby;
                }
            return nearby >= 3;
        };
        auto solidSheet = [&](glm::ivec3 p) {
            for (int axis = 0; axis < 3; ++axis) {
                glm::ivec3 u(0), v(0);
                u[axis] = v[(axis + 1) % 3] = 1;
                // Accept a nearly complete face with up to two missing samples.
                // A small cross alone occurs frequently inside volumetric noise.
                int missing = 0;
                for (int a = -2; a <= 2 && missing <= 2; ++a)
                    for (int b = -2; b <= 2; ++b)
                        missing += !occupied(p + a * u + b * v);
                if (missing <= 2)
                    return true;
            }
            return false;
        };
        if (options.reject_white || settings.cleanup) {
            // Defer removal so neighborhood tests are independent of scan order.
            for (size_t i = 0; i < mask.size(); ++i) {
                if (!(i % 65536))
                    core::reportProgress(stop, {}, 0, "");
                if (!mask[i])
                    continue;
                const auto c = volume.cells[i];
                const glm::ivec3 p(i % dims.x, i / dims.x / dims.z, (i / dims.x) % dims.z);
                int support = 0;
                bool through = false;
                float peak = 0;
                for (const auto axis : {glm::ivec3(1, 0, 0), down, glm::ivec3(0, 0, 1)}) {
                    const bool a = occupied(p + axis), b = occupied(p - axis);
                    through |= a && b;
                    support += a + b;
                    if (a)
                        peak = std::max(peak, volume.cells[index(p + axis)].w);
                    if (b)
                        peak = std::max(peak, volume.cells[index(p - axis)].w);
                }
                // Remove weak protrusions on dense sheets, preserving lines and ridges.
                if (settings.cleanup && !through && support <= 3 && peak > c.w * 12.f)
                    mask[i] = 2;
                if (options.reject_white && std::min({c.r, c.g, c.b}) > .68f) {
                    const bool isolated = c.w < .7f && support < 2 && !occupied(p + down);
                    // Keep solid sheets and dense returns within a scatter tile.
                    // Six fully opaque contributions already exceed this depth.
                    const auto kind = classify(p);
                    const bool scattered = c.w < 80.f && kind != Region::Surface && !solidSheet(p);
                    if (isolated || scattered)
                        mask[i] = 2;
                }
            }
            std::replace(mask.begin(), mask.end(), uint8_t(2), uint8_t(0));
        }
        if (options.largest_component) {
            std::vector<uint32_t> best, queue;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (!(i % 65536))
                    core::reportProgress(stop, progress, .1f, "Finding connected surfaces");
                if (mask[i] != 1)
                    continue;
                queue.clear();
                queue.push_back(i);
                mask[i] = 2;
                for (size_t j = 0; j < queue.size(); ++j) {
                    if (!(j % 4096))
                        core::reportProgress(stop, {}, 0, "");
                    const auto k = queue[j];
                    const glm::ivec3 p(k % dims.x, k / dims.x / dims.z, (k / dims.x) % dims.z);
                    for (int y = -1; y <= 1; ++y)
                        for (int z = -1; z <= 1; ++z)
                            for (int x = -1; x <= 1; ++x) {
                                const auto q = p + glm::ivec3(x, y, z);
                                if (glm::any(glm::lessThan(q, glm::ivec3(0))) || glm::any(glm::greaterThanEqual(q, dims)))
                                    continue;
                                const auto next = index(q);
                                if (mask[next] == 1) {
                                    mask[next] = 2;
                                    queue.push_back(next);
                                }
                            }
                }
                if (queue.size() > best.size())
                    best.swap(queue);
            }
            std::fill(mask.begin(), mask.end(), 0);
            for (auto i : best)
                mask[i] = 1;
        }
        // Probe at most two hops. Remove entire isolated components of size 1 or 2
        // using 26-connectivity, so diagonal roof lines and thin branches survive.
        auto supported = [&](glm::ivec3 p) {
            auto neighbor = [&](glm::ivec3 center, glm::ivec3 skip) {
                for (int y = -1; y <= 1; ++y)
                    for (int z = -1; z <= 1; ++z)
                        for (int x = -1; x <= 1; ++x) {
                            auto q = center + glm::ivec3(x, y, z);
                            if (q != center && q != skip && occupied(q))
                                return q;
                        }
                return center;
            };
            auto q = neighbor(p, p);
            return q != p && (neighbor(p, q) != p || neighbor(q, p) != q);
        };
        std::array<std::array<uint16_t, 2>, std::size(materials)> ids{};
        std::vector<std::string_view> palette{"minecraft:air"};
        std::vector<uint16_t> cells(volume.grid.count());
        auto lo = dims, hi = glm::ivec3(-1);
        size_t count = 0;
        for (int y = 0; y < dims.y; ++y) {
            core::reportProgress(stop, progress, .1f + .6f * y / dims.y, "Matching architectural materials");
            for (int z = 0; z < dims.z; ++z)
                for (int x = 0; x < dims.x; ++x) {
                    glm::ivec3 p(x, y, z);
                    if (!occupied(p) || (settings.cleanup && !supported(p)))
                        continue;
                    // Edge-aware smoothing reduces material chatter on continuous masonry.
                    const glm::vec3 base(volume.cells[index(p)]);
                    glm::vec3 sum = base * 2.f;
                    float weight = 2;
                    float contrast = 0, peak = 0;
                    int neighbors = 0;
                    for (int axis = 0; axis < 3; ++axis)
                        for (int step : {-1, 1}) {
                            auto q = p;
                            q[axis] += step;
                            if (!occupied(q))
                                continue;
                            glm::vec3 sample(volume.cells[index(q)]);
                            const auto delta = sample - base;
                            const float difference = glm::length(delta) * .57735027f;
                            contrast += difference;
                            peak = std::max(peak, difference);
                            ++neighbors;
                            const float w = 1.f / (1.f + 70.f * glm::dot(delta, delta));
                            sum += sample * w;
                            weight += w;
                        }
                    // Ignore a single strong edge (e.g. a window next to plaster).
                    const float mean = neighbors > 1 ? (contrast - peak) / (neighbors - 1) : 0;
                    const float roughness = glm::smoothstep(.055f, .16f, mean);
                    const bool low_top = !volume.heights.empty() && volume.heights[index(p)] < .45f &&
                                         !occupied(p - down) && occupied(p + down);
                    const auto color = sum / weight;
                    const bool foliage = options.reject_white && color.g > .065f && color.g < .68f &&
                                         color.g > color.r * .92f && color.g > color.b * .70f &&
                                         foliageCluster(p);
                    const auto material = match(color, roughness, low_top, foliage);
                    const auto& block = materials[material];
                    const bool slab = low_top && !block.slab.empty();
                    auto& id = ids[material][slab];
                    if (!id) {
                        id = uint16_t(palette.size());
                        palette.push_back(slab ? block.slab : block.state);
                    }
                    cells[index(p)] = id;
                    ++count;
                    lo = glm::min(lo, p);
                    hi = glm::max(hi, p);
                }
        }
        if (!count)
            throw core::collisionError("collision.empty", "No occupied surfaces");
        auto size = hi - lo + 1;
        if (size.y > 384)
            throw core::collisionError("collision.output_limit", "Schematic exceeds 384 blocks in height. Increase voxel size or crop.", lfs::ErrorCode::BoundsViolation);
        Nbt nbt;
        nbt.tag(10, "Schematic");
        nbt.number("Version", 2);
        nbt.number("DataVersion", 3953);
        nbt.tag(2, "Width");
        nbt.integer(size.x, 2);
        nbt.tag(2, "Height");
        nbt.integer(size.y, 2);
        nbt.tag(2, "Length");
        nbt.integer(size.z, 2);
        nbt.tag(11, "Offset");
        nbt.integer(3);
        for (int i = 0; i < 3; ++i)
            nbt.integer(0);
        nbt.tag(10, "Metadata");
        nbt.text("Name", "Voxel Schematic");
        nbt.text("Author", "LichtFeld Studio");
        nbt.text("Generator", "LichtFeld Studio");
        nbt.end();
        nbt.number("PaletteMax", palette.size());
        nbt.tag(10, "Palette");
        for (size_t i = 0; i < palette.size(); ++i)
            nbt.number(palette[i], i);
        nbt.end();
        nbt.tag(9, "BlockEntities");
        nbt.integer(10, 1);
        nbt.integer(0);
        nbt.tag(7, "BlockData");
        // Rotate 180 degrees around X to convert Y-down to Y-up without mirroring.
        std::vector<uint8_t> data;
        data.reserve(size_t(size.x) * size.y * size.z * (palette.size() > 128 ? 2 : 1));
        for (int y = hi.y; y >= lo.y; --y) {
            core::reportProgress(stop, progress, .7f + .15f * (hi.y - y) / size.y, "Packing schematic");
            for (int z = hi.z; z >= lo.z; --z) {
                auto start = cells.begin() + index({lo.x, y, z});
                for (int x = 0; x < size.x; ++x)
                    detail::appendSchematicVarInt(data, start[x]);
            }
        }
        nbt.integer(data.size());
        save(path, nbt, data, stop, progress);
        return {size, count, palette.size() - 1, volume.grid.size};
    }

    SchematicStats exportSchematic(const std::filesystem::path& input, const std::filesystem::path& output, core::CollisionSettings settings, std::stop_token stop, core::ProgressCallback progress, core::SurfaceOptions options) {
        std::error_code ec;
        if (input == output || core::native_fs::equivalent(input, output, ec) || !core::has_extension(output, ".schem"))
            throw core::collisionError("collision.export_suffix", "Expected distinct .schem destination", lfs::ErrorCode::InvalidArgument);
        core::reportProgress(stop, progress, 0, "Loading splats");
        auto loaded = Loader::create()->load(input, {.progress = [&](float p, const std::string& stage) { core::reportProgress(stop, progress, p * .002f, stage); }, .cancel_requested = [&] { return stop.stop_requested(); }});
        if (!loaded)
            throw lfs::Exception(to_lfs_error(loaded.error(), LFS_SOURCE_SITE_CURRENT()));
        auto model = std::get_if<std::shared_ptr<core::SplatData>>(&loaded->data);
        if (!model || !*model || loaded->point_cloud_source)
            throw core::collisionError("collision.source_unsupported", "Expected Gaussian splats");
        auto volume = core::voxelizeColors(**model, settings, glm::mat4(1), stop, scale_export_progress(progress, .2f, .65f), options);
        return writeSchematic(volume, output, settings, stop, scale_export_progress(progress, .65f, 1), options);
    }
} // namespace lfs::io
