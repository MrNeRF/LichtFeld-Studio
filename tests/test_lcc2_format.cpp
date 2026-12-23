/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "io/exporter.hpp"
#include "io/formats/lcc2.hpp"
#include "io/loader.hpp"
#include "io/splat_path.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace {
    namespace fs = std::filesystem;
    using Json = nlohmann::json;
    using namespace lfs::core;
    using namespace lfs::io;
    using Vec3 = std::array<float, 3>;

    struct ScopedDirectory {
        fs::path path;
        ScopedDirectory() {
            static std::atomic_uint64_t sequence{0};
            path = fs::temp_directory_path() /
                   std::format("lichtfeld_lcc2_{}_{}", std::chrono::steady_clock::now().time_since_epoch().count(), sequence++);
            fs::create_directories(path / "data" / "3dgs");
        }
        ~ScopedDirectory() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    // Identity rotation, unit-ish scale, fixed opacity; one splat per position.
    SplatData splats(const std::vector<Vec3>& positions, const int degree = 0) {
        const size_t n = positions.size();
        const size_t k = (degree + 1) * (degree + 1) - 1;
        std::vector<float> means, scales(n * 3, -1.0f), quats, sh0(n * 3, 0.1f), shN(n * k * 3, 0.05f), opacity(n, 0.5f);
        for (const auto& p : positions) {
            means.insert(means.end(), p.begin(), p.end());
            quats.insert(quats.end(), {1.0f, 0.0f, 0.0f, 0.0f});
        }
        return SplatData(degree, Tensor::from_vector(means, {n, 3}), Tensor::from_vector(sh0, {n, 1, 3}),
                         Tensor::from_vector(shN, {n, k, 3}), Tensor::from_vector(scales, {n, 3}),
                         Tensor::from_vector(quats, {n, 4}), Tensor::from_vector(opacity, {n, 1}), 1);
    }

    void write_ply(const fs::path& path, const std::vector<Vec3>& positions) {
        PlySaveOptions options;
        options.output_path = path;
        ASSERT_TRUE(save_ply(splats(positions), options));
    }

    void write_text(const fs::path& path, const std::string& text) {
        std::ofstream out(path, std::ios::binary);
        out << text;
    }

    Json node(const std::string& id, const std::optional<int> file, const std::optional<int> count = std::nullopt) {
        Json n{{"id", id}, {"childNum", 0}};
        if (file) {
            n["data"]["3dgs"] = {{"name", *file}, {"start", 0}};
            if (count)
                n["data"]["3dgs"]["count"] = *count;
        }
        return n;
    }

    // Two levels: two coarse nodes share file 0; their leaves hold files 1 and 2. File 3 is the environment.
    Json two_level_manifest() {
        Json coarse_a = node("0-0", 0, 1);
        Json coarse_b = node("0-1", 0, 1);
        coarse_a["childNum"] = 1;
        coarse_a["child"] = Json::array({node("0-0-0", 1, 2)});
        coarse_b["childNum"] = 1;
        coarse_b["child"] = {{"0", node("0-1-0", 2, 3)}};
        Json root{{"id", "0"}, {"childNum", 2}, {"child", {{"0", coarse_a}, {"1", coarse_b}}}};
        root["splatFiles"] = {"data/3dgs/coarse.ply", "data/3dgs/a.ply", "data/3dgs/b.ply", "data/3dgs/env.ply"};
        root["data"] = {{"env", {{"name", 3}}}};
        return {{"version", "0.0.3"}, {"totalSplats", 7}, {"lodSplats", {5, 2}}, {"totalLevels", 2}, {"splatType", ".ply"}, {"fileType", "portable"}, {"root", root}};
    }

    void write_scene(const fs::path& dir, const Json& manifest, const bool environment = true) {
        write_ply(dir / "data/3dgs/coarse.ply", {{0, 0, 0}, {1, 1, 1}});
        write_ply(dir / "data/3dgs/a.ply", {{1, 2, 3}, {4, 5, 6}});
        write_ply(dir / "data/3dgs/b.ply", {{-1, -2, -3}, {7, 8, 9}, {0, 0, 1}});
        if (environment)
            write_ply(dir / "data/3dgs/env.ply", {{100, 0, 0}});
        write_text(dir / "scene.lcc2", manifest.dump(2));
    }

    std::vector<float> host(const Tensor& t) {
        const auto cpu = t.cpu();
        return {cpu.ptr<float>(), cpu.ptr<float>() + cpu.numel()};
    }
} // namespace

TEST(Lcc2Format, ParsesLevelsSharedFilesAndEnvironment) {
    ScopedDirectory dir;
    write_scene(dir.path, two_level_manifest());
    const auto m = parse_lcc2(dir.path); // the folder resolves to its one manifest
    ASSERT_TRUE(m) << m.error().format();
    EXPECT_EQ(m->manifest.filename(), "scene.lcc2");
    EXPECT_EQ(m->total_levels, 2);
    EXPECT_EQ(m->splat_type, ".ply");
    ASSERT_EQ(m->levels.size(), 2u);
    ASSERT_EQ(m->levels[0].size(), 2u); // the leaves are the finest level
    EXPECT_EQ(m->levels[0][0].path.filename(), "a.ply");
    EXPECT_EQ(m->levels[0][0].count, 2u);
    EXPECT_EQ(m->levels[0][1].path.filename(), "b.ply");
    ASSERT_EQ(m->levels[1].size(), 1u); // one file shared by two nodes
    EXPECT_EQ(m->levels[1][0].count, 2u);
    ASSERT_TRUE(m->environment);
    EXPECT_EQ(m->environment->filename(), "env.ply");
}

TEST(Lcc2Format, ParsesLegacyProtocolAndTrailingCommas) {
    ScopedDirectory dir;
    Json leaf = node("0-0", 0);
    Json root{{"id", "0"}, {"child", Json::array({leaf})}, {"files", {"/data/3dgs/0_0"}}};
    Json legacy{{"total_splats", 4}, {"lod_3dgs_info", {4}}, {"lod_level", 1}, {"root", root}};
    auto text = legacy.dump(2);
    text.insert(text.rfind('}'), ",\n"); // exporter-style trailing comma
    write_text(dir.path / "legacy.lcc2", "\xEF\xBB\xBF" + text);
    const auto m = parse_lcc2(dir.path / "legacy.lcc2");
    ASSERT_TRUE(m) << m.error().format();
    EXPECT_EQ(m->splat_type, ".sog");
    ASSERT_EQ(m->levels.size(), 1u);
    ASSERT_EQ(m->levels[0].size(), 1u);
    EXPECT_EQ(m->levels[0][0].path, dir.path / "data" / "3dgs" / "0_0.sog");
    EXPECT_FALSE(m->levels[0][0].count);
}

TEST(Lcc2Format, RejectsUnsafeOrInvalidManifests) {
    ScopedDirectory dir;
    const auto rejects = [&](Json manifest) {
        write_text(dir.path / "scene.lcc2", manifest.dump());
        return !parse_lcc2(dir.path / "scene.lcc2");
    };
    auto escape = two_level_manifest();
    escape["root"]["splatFiles"][1] = "../outside.ply";
    EXPECT_TRUE(rejects(escape));
    auto backslash_escape = two_level_manifest();
    backslash_escape["root"]["splatFiles"][1] = "..\\outside.ply";
    EXPECT_TRUE(rejects(backslash_escape));
    auto absolute = two_level_manifest();
    absolute["root"]["splatFiles"][1] = lfs::core::path_to_utf8(fs::absolute(dir.path / "a.ply"));
    EXPECT_TRUE(rejects(absolute));
    auto drive_absolute = two_level_manifest();
    drive_absolute["root"]["splatFiles"][1] = "C:/outside.ply";
    EXPECT_TRUE(rejects(drive_absolute));
    auto out_of_range = two_level_manifest();
    out_of_range["root"]["child"]["0"]["data"]["3dgs"]["name"] = 9;
    EXPECT_TRUE(rejects(out_of_range));
    auto unsupported = two_level_manifest();
    unsupported["splatType"] = ".lcc";
    EXPECT_TRUE(rejects(unsupported));
    auto too_deep = two_level_manifest();
    too_deep["totalLevels"] = 1;
    EXPECT_TRUE(rejects(too_deep));
    auto no_root = two_level_manifest();
    no_root.erase("root");
    EXPECT_TRUE(rejects(no_root));
    write_text(dir.path / "scene.lcc2", "{ not json");
    EXPECT_FALSE(parse_lcc2(dir.path / "scene.lcc2"));
}

TEST(Lcc2Format, LoadsTheFinestLevelInLichtFeldAxes) {
    ScopedDirectory dir;
    write_scene(dir.path, two_level_manifest(), false);
    const auto loaded = load_lcc2(dir.path / "scene.lcc2");
    ASSERT_TRUE(loaded) << loaded.error().format();
    ASSERT_EQ(loaded->size(), 5u);
    // LCC Z-up (x, y, z) becomes (x, -z, y); chunks are concatenated by file index.
    const std::vector<Vec3> expected{{1, -3, 2}, {4, -6, 5}, {-1, 3, -2}, {7, -9, 8}, {0, -1, 0}};
    const auto means = host(loaded->means());
    for (size_t i = 0; i < expected.size(); ++i)
        for (int a = 0; a < 3; ++a)
            EXPECT_NEAR(means[i * 3 + a], expected[i][a], 1e-5f) << "splat " << i << " axis " << a;
    // An identity orientation picks up the same +90 degree turn about X.
    const auto rotation = host(loaded->get_rotation());
    const float half = std::sqrt(0.5f);
    EXPECT_NEAR(std::abs(rotation[0]), half, 1e-5f);
    EXPECT_NEAR(std::abs(rotation[1]), half, 1e-5f);
    EXPECT_NEAR(rotation[2], 0.0f, 1e-5f);
    EXPECT_NEAR(rotation[3], 0.0f, 1e-5f);
    EXPECT_GT(rotation[0] * rotation[1], 0.0f); // +90, not -90
    const auto opacity = host(loaded->opacity_raw());
    EXPECT_NEAR(opacity[0], 0.5f, 1e-6f);
}

TEST(Lcc2Format, SelectsLevelsAndKeepsTheEnvironmentSeparate) {
    ScopedDirectory dir;
    write_scene(dir.path, two_level_manifest());
    write_ply(dir.path / "data/3dgs/env.ply", {{100, 20, 3}});
    const auto finest = load_lcc2(dir.path); // the skybox never joins the scan
    ASSERT_TRUE(finest) << finest.error().format();
    EXPECT_EQ(finest->size(), 5u);
    const auto environment = load_lcc2_environment(dir.path);
    ASSERT_TRUE(environment);
    ASSERT_EQ(environment->size(), 1u);
    const auto means = host(environment->means()); // turned like the scan: (x, -z, y)
    EXPECT_NEAR(means[0], 100.0f, 1e-4f);
    EXPECT_NEAR(means[1], -3.0f, 1e-4f);
    EXPECT_NEAR(means[2], 20.0f, 1e-4f);
    const auto coarsest = load_lcc2(dir.path, {.lod_level = -1});
    ASSERT_TRUE(coarsest);
    EXPECT_EQ(coarsest->size(), 2u);
    EXPECT_FALSE(load_lcc2(dir.path, {.lod_level = 2}));
    // A missing environment file is the usual no-skybox case.
    fs::remove(dir.path / "data/3dgs/env.ply");
    EXPECT_FALSE(load_lcc2_environment(dir.path));
    write_text(dir.path / "data/3dgs/env.ply", "not a splat file");
    EXPECT_FALSE(load_lcc2_environment(dir.path));
    EXPECT_TRUE(load_lcc2(dir.path)); // a broken skybox does not fail the scan
}

TEST(Lcc2Format, RejectsCountMismatchAndMissingChunks) {
    ScopedDirectory dir;
    auto manifest = two_level_manifest();
    manifest["root"]["child"]["0"]["child"][0]["data"]["3dgs"]["count"] = 5;
    write_scene(dir.path, manifest);
    EXPECT_FALSE(load_lcc2(dir.path));
    write_text(dir.path / "scene.lcc2", two_level_manifest().dump());
    EXPECT_TRUE(load_lcc2(dir.path));
    EXPECT_TRUE(validate_lcc2(dir.path));
    fs::remove(dir.path / "data/3dgs/b.ply");
    EXPECT_FALSE(load_lcc2(dir.path));
    EXPECT_FALSE(validate_lcc2(dir.path));
}

// SPZ chunks are read raw like splat-transform does, so LichtFeld's RUB-to-RDF conversion is undone.
TEST(Lcc2Format, SpzChunksAreReadInTheRawLccFrame) {
    ScopedDirectory dir;
    SpzSaveOptions options;
    options.output_path = dir.path / "data/3dgs/0.spz";
    ASSERT_TRUE(save_spz(splats({{1, 2, 3}}), options));
    Json root{{"child", Json::array({node("0-0", 0, 1)})}, {"splatFiles", {"data/3dgs/0.spz"}}};
    write_text(dir.path / "scene.lcc2", Json{{"totalLevels", 1}, {"splatType", ".spz"}, {"root", root}}.dump());
    const auto loaded = load_lcc2(dir.path);
    ASSERT_TRUE(loaded) << loaded.error().format();
    ASSERT_EQ(loaded->size(), 1u);
    // save_spz stores (1, -2, -3); raw LCC (1, -2, -3) becomes (1, 3, -2).
    const auto means = host(loaded->means());
    EXPECT_NEAR(means[0], 1.0f, 1e-2f);
    EXPECT_NEAR(means[1], 3.0f, 1e-2f);
    EXPECT_NEAR(means[2], -2.0f, 1e-2f);
}

TEST(Lcc2Format, LoaderRoutesManifestsAndSceneFolders) {
    ScopedDirectory dir;
    write_scene(dir.path, two_level_manifest());
    EXPECT_TRUE(is_lcc2_path(dir.path));
    EXPECT_TRUE(is_lcc2_path(dir.path / "scene.lcc2"));
    EXPECT_FALSE(is_lcc2_path(dir.path / "data"));
    EXPECT_FALSE(Loader::isDatasetPath(dir.path));
    const auto loader = Loader::create();
    EXPECT_TRUE(loader->canLoad(dir.path));
    const auto result = loader->load(dir.path / "scene.lcc2");
    ASSERT_TRUE(result) << result.error().format();
    EXPECT_EQ(result->loader_used, "LCC2");
    ASSERT_TRUE(result->environment);
    EXPECT_EQ(result->environment->size(), 1u);
    // Two manifests in one folder are ambiguous.
    write_text(dir.path / "other.lcc2", two_level_manifest().dump());
    EXPECT_FALSE(is_lcc2_path(dir.path));
    EXPECT_TRUE(is_lcc2_path(dir.path / "other.lcc2"));
}

// Real LCC2 exports mostly hold SOG chunks; the environment may carry fewer SH bands.
TEST(Lcc2Format, LoadsSogChunksBesideALowerDegreeEnvironment) {
    ScopedDirectory dir;
    std::vector<Vec3> positions;
    for (int i = 0; i < 64; ++i)
        positions.push_back({float(i % 4), float(i / 4 % 4), float(i / 16)});
    SogSaveOptions sog;
    sog.output_path = dir.path / "data/3dgs/0.sog";
    sog.use_gpu = false;
    ASSERT_TRUE(save_sog(splats(positions, 1), sog));
    write_ply(dir.path / "data/3dgs/env.ply", {{50, 0, 0}, {-50, 0, 0}});
    Json root{{"child", Json::array({node("0-0", 0, 64)})},
              {"splatFiles", {"data/3dgs/0.sog", "data/3dgs/env.ply"}},
              {"data", {{"env", {{"name", 1}}}}}};
    write_text(dir.path / "scene.lcc2", Json{{"totalLevels", 1}, {"root", root}}.dump());
    const auto loaded = load_lcc2(dir.path);
    ASSERT_TRUE(loaded) << loaded.error().format();
    EXPECT_EQ(loaded->size(), 64u);
    EXPECT_EQ(loaded->get_max_sh_degree(), 1);
    const auto environment = load_lcc2_environment(dir.path);
    ASSERT_TRUE(environment);
    EXPECT_EQ(environment->size(), 2u);
    EXPECT_EQ(environment->get_max_sh_degree(), 0);
}

// The shape a PortalCam export writes (version 0.0.3): keyed children, "_" ids, splats on every
// level rather than only on leaves, one file per node, mesh/bvh entries and unlisted extra fields.
TEST(Lcc2Format, ParsesThePortalCamManifestShape) {
    ScopedDirectory dir;
    const auto branch = [](const std::string& id, int coarse, int mid, int fine) {
        Json leaf{{"id", id + "_0_0"}, {"childNum", 0}, {"data", {{"3dgs", {{"name", fine}, {"start", 0}, {"count", fine == 4 ? 87593 : 95830}}}}}};
        Json middle{{"id", id + "_0"}, {"childNum", 1}, {"child", {{"0", leaf}}}, {"data", {{"3dgs", {{"name", mid}, {"start", 0}, {"count", mid == 2 ? 59321 : 60324}}}}}};
        return Json{{"id", id}, {"childNum", 1}, {"child", {{"0", middle}}}, {"data", {{"3dgs", {{"name", coarse}, {"start", 0}, {"count", 34265}}}, {"mesh", {{"name", coarse}, {"vertex", 1269}, {"face", 631}}}, {"bvh", {{"name", coarse}}}}}};
    };
    Json root{{"id", "0"}, {"childNum", 2}, {"child", {{"0", branch("0_0", 0, 2, 4)}, {"1", branch("0_1", 1, 3, 5)}}}, {"data", {{"env", {{"name", 6}}}}}, {"splatFiles", {"data/3dgs/0_0.sog", "data/3dgs/0_1.sog", "data/3dgs/0_0_0.sog", "data/3dgs/0_1_0.sog", "data/3dgs/0_0_0_0.sog", "data/3dgs/0_1_0_0.sog", "data/3dgs/env.sog"}}, {"meshFiles", {"data/mesh/0_0.ply", "data/mesh/0_1.ply"}}, {"bvhFiles", {"data/mesh/0_0.btree", "data/mesh/0_1.btree"}}};
    Json manifest{{"version", "0.0.3"}, {"epsg", 0}, {"offset", {0, 0, 0}}, {"fileType", "quality"}, {"totalSplats", 371598}, {"lodSplats", {183423, 119645, 68530}}, {"totalLevels", 3}, {"virtualLoD", nullptr}, {"splatType", ".sog"}, {"splatExtraAttributes", nullptr}, {"env", {{"type", "splats"}, {"splatsCount", 5402}}}, {"root", root}, {"renderingHints", {{"colorSpace", "srgb_rec709_display"}}}};
    write_text(dir.path / "S588.lcc2", manifest.dump());
    const auto m = parse_lcc2(dir.path);
    ASSERT_TRUE(m) << m.error().format();
    ASSERT_EQ(m->levels.size(), 3u);
    const std::array<size_t, 3> lod_splats{183423, 119645, 68530};
    for (int level = 0; level < 3; ++level) {
        size_t total = 0;
        for (const auto& chunk : m->levels[level])
            total += chunk.count.value_or(0);
        EXPECT_EQ(total, lod_splats[level]) << "level " << level;
    }
    EXPECT_EQ(m->levels[0][0].path.filename(), "0_0_0_0.sog");
    ASSERT_TRUE(m->environment);
    EXPECT_EQ(m->environment->filename(), "env.sog");
    EXPECT_TRUE(validate_lcc2(dir.path).error().is(ErrorCode::MISSING_REQUIRED_FILES)); // only the manifest exists
}

// Several chunks go through the multi-part merge; one goes through the single-part transform.
// Both must turn the SH the same way.
TEST(Lcc2Format, MergedChunksRotateShLikeASingleChunk) {
    const auto chunk = [](const std::vector<Vec3>& positions, const float bias) {
        const size_t n = positions.size();
        auto data = splats(positions, 1);
        std::vector<float> shN(n * 3 * 3);
        for (size_t i = 0; i < shN.size(); ++i)
            shN[i] = bias + 0.01f * float(i % 9) - 0.03f * float(i / 9);
        return SplatData(1, data.means().cpu(), data.sh0().cpu(), Tensor::from_vector(shN, {n, 3, 3}),
                         data.scaling_raw().cpu(), data.rotation_raw().cpu(), data.opacity_raw().cpu(), 1);
    };
    const auto scene = [&](const fs::path& dir, const bool second) {
        PlySaveOptions options;
        options.output_path = dir / "data/3dgs/a.ply";
        ASSERT_TRUE(save_ply(chunk({{1, 2, 3}}, 0.1f), options));
        Json files{"data/3dgs/a.ply"};
        Json children = Json::array({node("0-0", 0, 1)});
        if (second) {
            options.output_path = dir / "data/3dgs/b.ply";
            ASSERT_TRUE(save_ply(chunk({{4, 5, 6}, {7, 8, 9}}, -0.2f), options));
            files.push_back("data/3dgs/b.ply");
            children.push_back(node("0-1", 1, 2));
        }
        write_text(dir / "scene.lcc2",
                   Json{{"totalLevels", 1}, {"root", {{"child", children}, {"splatFiles", files}}}}.dump());
    };
    ScopedDirectory one, two;
    scene(one.path, false);
    scene(two.path, true);
    const auto single = load_lcc2(one.path);
    const auto merged = load_lcc2(two.path);
    ASSERT_TRUE(single) << single.error().format();
    ASSERT_TRUE(merged) << merged.error().format();
    ASSERT_EQ(merged->size(), 3u);
    const auto a = single->shN_canonical_cpu(), b = merged->shN_canonical_cpu();
    const size_t k = 3 * 3;
    ASSERT_GE(a.numel(), k);
    ASSERT_GE(b.numel(), 3 * k);
    bool rotated = false;
    for (size_t i = 0; i < k; ++i) {
        EXPECT_NEAR(a.ptr<float>()[i], b.ptr<float>()[i], 1e-5f) << "coefficient " << i;
        rotated |= std::abs(a.ptr<float>()[i] - (0.1f + 0.01f * float(i % 9))) > 1e-4f;
    }
    EXPECT_TRUE(rotated); // degree-1 SH changes under a 90 degree turn
}
