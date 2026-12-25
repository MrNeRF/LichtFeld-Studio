/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/splat_data.hpp"
#include "io/schematic.hpp"
#include <chrono>
#include <cstdlib>
#include <cuda_runtime.h>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <set>
#include <zlib.h>

namespace {
    using namespace lfs;
    struct Schematic : testing::Test {
        std::filesystem::path dir = std::filesystem::temp_directory_path() / ("lfs-schematic-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::path path = dir / "test.schem";
        void TearDown() override { std::filesystem::remove_all(dir); }
        std::string unpack() const {
            auto file = gzopen(path.string().c_str(), "rb");
            if (!file)
                return {};
            std::string raw(65536, '\0');
            int size = gzread(file, raw.data(), raw.size());
            EXPECT_EQ(gzclose(file), Z_OK);
            EXPECT_GT(size, 0);
            return raw.substr(0, std::max(0, size));
        }
        static core::ColoredVoxels grid(int x, int y, int z) {
            return {{{0, 0, 0}, {x, y, z}, 1}, std::vector<glm::vec4>(x * y * z, glm::vec4(0)), {}};
        }
    };

    TEST_F(Schematic, GzipNbtVarintsUseXThenReversedZThenReversedY) {
        auto v = grid(3, 2, 2);
        // Source top front left, bottom back right and one asymmetric marker.
        v.cells[0] = {1, 1, 1, 2};
        v.cells[11] = {0, 0, 0, 2};
        v.cells[4] = {1, 1, 1, 2};
        auto result = io::writeSchematic(v, path, {.cleanup = false});
        EXPECT_EQ(result.occupied, 3);
        EXPECT_EQ(result.materials, 2);
        auto file = gzopen(path.string().c_str(), "rb");
        ASSERT_NE(file, nullptr);
        EXPECT_FALSE(gzdirect(file));
        std::string raw(4096, '\0');
        int size = gzread(file, raw.data(), raw.size());
        EXPECT_EQ(gzclose(file), Z_OK);
        ASSERT_GT(size, 0);
        raw.resize(size);
        EXPECT_TRUE(raw.starts_with(std::string("\012\0\011Schematic", 12)));
        auto field = [&](std::string key, int length) {
            auto pos = raw.find(key);
            EXPECT_NE(pos, std::string::npos);
            uint32_t value = 0;
            for (int i = 0; i < length; ++i)
                value = value * 256 + uint8_t(raw.at(pos + key.size() + i));
            return value;
        };
        EXPECT_EQ(field("Version", 4), 2);
        EXPECT_EQ(field("DataVersion", 4), 3953);
        EXPECT_EQ(field("Width", 2), 3);
        EXPECT_EQ(field("Height", 2), 2);
        EXPECT_EQ(field("Length", 2), 2);
        EXPECT_EQ(field("PaletteMax", 4), 3);
        EXPECT_EQ(field("minecraft:air", 4), 0);
        EXPECT_EQ(field("BlockData", 4), 12);
        size_t cursor = raw.find("BlockData") + 13;
        for (int expected : {0, 0, 2, 0, 0, 0, 0, 1, 0, 1, 0, 0}) {
            unsigned value = 0, shift = 0;
            uint8_t b;
            do {
                ASSERT_LT(shift, 32);
                b = raw.at(cursor++);
                value |= unsigned(b & 127) << shift;
                shift += 7;
            } while (b & 128);
            EXPECT_EQ(value, expected);
        }
        ASSERT_EQ(cursor + 1, raw.size());
        EXPECT_EQ(raw[cursor], 0);
    }
    TEST_F(Schematic, DespeckleKeepsThinDiagonalsAndTrimsPadding) {
        auto v = grid(10, 3, 1);
        for (int i : {0, 3, 4, 7, 18, 29})
            v.cells[i] = glm::vec4(1);
        auto stats = io::writeSchematic(v, path, {});
        EXPECT_EQ(stats.occupied, 3);
        EXPECT_EQ(stats.dimensions, glm::ivec3(3, 3, 1));
    }
    TEST_F(Schematic, FailedOrCancelledPublicationKeepsPreviousFile) {
        auto v = grid(1, 385, 1);
        std::fill(v.cells.begin(), v.cells.end(), glm::vec4(1));
        EXPECT_THROW(io::writeSchematic(v, path, {}), lfs::Exception);
        EXPECT_FALSE(std::filesystem::exists(path));
        std::filesystem::create_directories(dir);
        std::ofstream(path) << "old";
        v.cells[0] = {};
        EXPECT_THROW(io::writeSchematic(v, path, {}, {}, [](float p, const auto&) { return p < 1; }), core::OperationCancelled);
        std::stop_source cancel;
        cancel.request_stop();
        EXPECT_THROW(io::writeSchematic(v, path, {}, cancel.get_token()), core::OperationCancelled);
        EXPECT_THROW(io::writeSchematic(v, path / "bad.schem", {}), lfs::Exception);
        EXPECT_EQ(std::filesystem::file_size(path), 3);
        EXPECT_EQ(std::distance(std::filesystem::directory_iterator(dir), {}), 1);
    }
    TEST_F(Schematic, PaletteIsUniquePersistentAndGravitySafe) {
        std::set<std::string_view> states;
        for (auto m : io::architecturalPalette()) {
            EXPECT_TRUE(states.insert(m.state).second);
            if (!m.slab.empty()) {
                EXPECT_TRUE(states.insert(m.slab).second) << m.slab;
                EXPECT_TRUE(m.slab.ends_with("_slab[type=bottom]"));
            }
            EXPECT_TRUE(m.state.starts_with("minecraft:"));
            EXPECT_EQ(m.state.find_first_not_of("abcdefghijklmnopqrstuvwxyz_:[]="), std::string::npos);
            if (m.state.contains("leaves"))
                EXPECT_TRUE(m.state.ends_with("[persistent=true]"));
            for (auto suffix : {"sand", "gravel", "powder", "anvil", "dragon_egg", "scaffolding", "pointed_dripstone", "tnt", "ore", "bedrock"})
                EXPECT_FALSE(m.state.ends_with(suffix)) << m.state;
        }
        EXPECT_GT(states.size(), 127);
    }
    TEST_F(Schematic, MatchesLocalBlockRegistry) {
        const auto* report = std::getenv("LFS_TEST_BLOCK_REGISTRY");
        if (!report)
            GTEST_SKIP() << "Set LFS_TEST_BLOCK_REGISTRY to the local blocks.json report";
        const auto blocks = nlohmann::json::parse(std::ifstream(report));
        for (auto m : io::architecturalPalette()) {
            for (const auto key : {m.state, m.slab}) {
                if (key.empty())
                    continue;
                const auto id = std::string(key.substr(0, key.find('[')));
                ASSERT_TRUE(blocks.contains(id)) << id;
                const auto& states = blocks.at(id).at("states");
                auto def = std::ranges::find_if(states, [](const auto& st) { return st.value("default", false); });
                ASSERT_NE(def, states.end()) << id;
                auto properties = def->value("properties", nlohmann::json::object());
                if (key == m.slab) {
                    properties["type"] = "bottom";
                    EXPECT_EQ(properties.value("waterlogged", ""), "false");
                } else if (key.contains('[')) {
                    ASSERT_TRUE(key.ends_with("[persistent=true]"));
                    properties["persistent"] = "true";
                }
                EXPECT_TRUE(std::ranges::any_of(states, [&](const auto& st) {
                    return st.value("properties", nlohmann::json::object()) == properties;
                })) << key;
            }
        }
    }
    TEST_F(Schematic, VarIntBoundaries) {
        std::vector<uint8_t> data;
        for (auto id : {0, 127, 128, 255, 256, 16383, 16384})
            io::detail::appendSchematicVarInt(data, id);
        EXPECT_EQ(data, (std::vector<uint8_t>{0, 127, 128, 1, 255, 1, 128, 2, 255, 127, 128, 128, 1}));
    }
    TEST_F(Schematic, LowExposedSupportedTopOnly) {
        auto v = grid(1, 3, 1);
        std::fill(v.cells.begin(), v.cells.end(), glm::vec4(.35f, .35f, .35f, 1));
        v.heights = {.25f, .2f, .1f};
        auto result = io::writeSchematic(v, path, {.cleanup = false});
        EXPECT_EQ(result.materials, 2);
        auto raw = unpack();
        EXPECT_TRUE(raw.contains("minecraft:smooth_stone_slab[type=bottom]"));
        EXPECT_TRUE(raw.ends_with(std::string("\2\2\1\0", 4)));
        v.heights[0] = .45f;
        io::writeSchematic(v, path, {.cleanup = false});
        EXPECT_FALSE(unpack().contains("_slab"));
        v.heights[0] = .2f;
        v.cells[1] = {};
        io::writeSchematic(v, path, {.cleanup = false});
        EXPECT_FALSE(unpack().contains("_slab"));
    }
    TEST_F(Schematic, SmoothAndRoughNeutralMatching) {
        auto v = grid(5, 1, 1);
        std::fill(v.cells.begin(), v.cells.end(), glm::vec4(.23f, .23f, .23f, 2));
        io::writeSchematic(v, path, {});
        auto raw = unpack();
        EXPECT_TRUE(raw.contains("minecraft:light_gray_concrete"));
        EXPECT_FALSE(raw.contains("terracotta"));
        EXPECT_FALSE(raw.contains("diorite"));
        v.cells[1] = v.cells[3] = glm::vec4(1);
        io::writeSchematic(v, path, {});
        EXPECT_TRUE(unpack().contains("minecraft:stone_bricks"));
    }
    TEST_F(Schematic, WhiteFilterPreservesHighlightsAndSheets) {
        auto v = grid(9, 1, 1);
        v.cells[0] = v.cells[4] = v.cells[5] = v.cells[6] = glm::vec4(1, 1, 1, .3f);
        v.cells[2] = glm::vec4(1, 1, 1, 2);
        v.cells[3] = v.cells[7] = glm::vec4(.2f, .2f, .2f, 2);
        EXPECT_EQ(io::writeSchematic(v, path, {.cleanup = false}, {}, {}, {.reject_white = true}).occupied, 6);
    }
    TEST_F(Schematic, ScatterFilterKeepsSolidWhiteAndDenseReturns) {
        auto v = grid(16, 16, 16);
        auto at = [&](int x, int y, int z) -> glm::vec4& { return v.cells[(y * 16 + z) * 16 + x]; };
        // Separated bright points throughout a volume, around a white panel.
        for (int x = 0; x < 16; ++x)
            for (int y = 0; y < 16; ++y)
                for (int z = 0; z < 16; ++z)
                    if ((x + y + z) % 2 == 0 || y == 6)
                        at(x, y, z) = glm::vec4(1, 1, 1, y == 6 ? 100.f : 2.f);
        at(6, 6, 6).w = 2.f;
        at(6, 4, 6).w = 100.f;
        auto result = io::writeSchematic(v, path, {.cleanup = false}, {}, {}, {.reject_white = true});
        EXPECT_EQ(result.occupied, 16 * 16 + 1);
        EXPECT_FALSE(unpack().contains("_leaves"));
    }
    TEST_F(Schematic, SubVoxelDetailsAndQuadraturePreserveOpticalDepth) {
        for (float r : {.02f, .05f, .08f, .31f}) {
            auto v = grid(11, 1, 11);
            v.grid.size = .16f;
            v.heights.resize(v.cells.size());
            core::voxel::Surface s{{.88f, .12f, .88f}, {r, 0, 0}, {0, 0, r}, {1, 1, 1}, .5f};
            core::voxel::deposit(s, v.grid, v.cells.data(), v.heights.data());
            float total = 0;
            for (size_t i = 0; i < v.cells.size(); ++i) {
                total += v.cells[i].w;
                EXPECT_NEAR(v.heights[i], .25f * v.cells[i].w, 1e-6f);
            }
            EXPECT_NEAR(total, std::log(2.f), 1e-5f);
            if (r < .06f)
                EXPECT_GT(v.cells[60].w, -std::log1p(-.32f));
        }
    }
    TEST_F(Schematic, RejectImpossibleGridsBeforeAllocation) {
        EXPECT_THROW(core::surfaceGrid(glm::vec3(0), glm::vec3(2000), {.voxel_size = 1}), lfs::Exception);
        EXPECT_THROW(core::preflightSurfaceMemory(SIZE_MAX), lfs::Exception);
        auto g = core::surfaceGrid(glm::vec3(0), {58, 38, 30}, {.voxel_size = .16f});
        EXPECT_EQ(g.dims, glm::ivec3(363, 238, 188));
    }
    TEST_F(Schematic, CropAndLargestComponentAreExplicit) {
        auto v = grid(12, 1, 1);
        for (int i : {0, 1, 2, 4, 5, 6, 7, 9, 10, 11})
            v.cells[i] = glm::vec4(1);
        core::SurfaceOptions options{.low = {0, 0, 0}, .high = {8, 1, 1}};
        EXPECT_EQ(io::writeSchematic(v, path, {}, {}, {}, options).occupied, 7);
        options.largest_component = true;
        auto result = io::writeSchematic(v, path, {}, {}, {}, options);
        EXPECT_EQ(result.occupied, 4);
        EXPECT_EQ(result.dimensions, glm::ivec3(4, 1, 1));
    }
    TEST_F(Schematic, CpuSurfaceLinearizesAndWeightsDC) {
        glm::vec4 c(0);
        auto sample = core::voxel::surface(glm::vec3(.5f), glm::vec3(.2f), glm::quat(1, 0, 0, 0), .5f, {2, 0, -2}, glm::mat4(1), INFINITY);
        float h = 0;
        core::voxel::deposit(sample, {{0, 0, 0}, {1, 1, 1}, 1}, &c, &h);
        ASSERT_GT(c.w, 0);
        EXPECT_NEAR(c.x / c.w, 1, 1e-5);
        EXPECT_NEAR(c.y / c.w, .214041f, 1e-5);
        EXPECT_NEAR(c.z, 0, 1e-5);
    }
    TEST_F(Schematic, GpuBlendsTwoCoincidentGaussians) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
            GTEST_SKIP() << "CUDA device unavailable";
        using namespace core;
        auto tensor = [](std::vector<float> values, int width) { return Tensor::from_vector(values, {2, size_t(width)}, Device::CUDA); };
        SplatData model{0, Tensor::full({2, 3}, .5f, Device::CUDA), tensor({2, 0, -2, -2, 0, 2}, 3).reshape({2, 1, 3}), {}, Tensor::full({2, 3}, std::log(.2f), Device::CUDA), tensor({1, 0, 0, 0, 1, 0, 0, 0}, 4), tensor({0, -std::log(3.f)}, 1), 1};
        auto v = voxelizeColors(model, {.voxel_size = 1});
        ASSERT_EQ(v.cells.size(), 1);
        ASSERT_EQ(v.heights.size(), 1);
        EXPECT_NEAR(v.heights[0], .5f, 1e-4);
        EXPECT_NEAR(v.cells[0].x, std::log(2.f) / std::log(8.f / 3), 1e-4);
        EXPECT_NEAR(v.cells[0].y, .214041f, 1e-4);
        EXPECT_NEAR(v.cells[0].z, std::log(4.f / 3) / std::log(8.f / 3), 1e-4);
    }
    TEST_F(Schematic, GpuCleanupRejectsOutliersFromAutoBounds) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
            GTEST_SKIP() << "CUDA device unavailable";
        using namespace core;
        constexpr size_t n = 22;
        std::vector<float> means(3 * n, 0.f), scales(3 * n, std::log(.1f)), rots(4 * n, 0.f);
        for (size_t i = 0; i < n; ++i) {
            means[3 * i] = float(i % 5);
            rots[4 * i] = 1.f;
        }
        // Giant-area outlier plus a normal-sized far-away spatial outlier.
        means[3 * (n - 2)] = 500.f;
        scales[3 * (n - 2)] = scales[3 * (n - 2) + 1] = scales[3 * (n - 2) + 2] = std::log(25.f);
        means[3 * (n - 1)] = 5000.f;
        SplatData model{0, Tensor::from_vector(means, {n, 3}, Device::CUDA), Tensor::zeros({n, 1, 3}, Device::CUDA), {}, Tensor::from_vector(scales, {n, 3}, Device::CUDA), Tensor::from_vector(rots, {n, 4}, Device::CUDA), Tensor::full({n, 1}, 2.f, Device::CUDA), 1};
        auto v = voxelizeColors(model, {.auto_resolution = true, .cleanup = true});
        EXPECT_LT(v.grid.size, .05f);
        EXPECT_LT(v.grid.origin.x + v.grid.dims.x * v.grid.size, 10.f);
    }
} // namespace
