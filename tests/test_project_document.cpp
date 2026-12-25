/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "app/headless_recovery_document.hpp"
#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/utc_time.hpp"
#include "cuda_backend_test.hpp"
#include "io/cache_image_loader.hpp"
#include "io/embedded_dataset.hpp"
#include "io/formats/transforms.hpp"
#include "io/loaders/loader_utils.hpp"
#include "io/project/collision_serialization.hpp"
#include "io/project/project_container_internal.hpp"
#include "io/project/span_streambuf.hpp"
#include "io/project_document.hpp"
#include "io/project_operations.hpp"
#include "io/project_recovery.hpp"
#include "io/sfm_observation_chapter.hpp"
#include "licht_test_support.hpp"
#include "project/session_state.hpp"
#include "training/checkpoint.hpp"
#include "training/project_snapshot_chapters.hpp"
#include "training/strategies/mcmc.hpp"
#include "training/training_setup.hpp"
#include "user_shader_sources.hpp"
#include "visualizer/core/parameter_manager.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <csignal>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
    TEST(ProjectDocumentFormat, SequencerAllowsMultipleNumberedClipsWithOnePrimary) {
        using lfs::io::project::SequencerSessionChapter;
        const auto make_chapter = [](nlohmann::json clips) {
            return SequencerSessionChapter::parse(nlohmann::json{
                {"version", 1},
                {"timeline", nlohmann::json::object()},
                {"ply_sequences", std::move(clips)},
                {"playhead", 0.0},
                {"loop_mode", "once"},
                {"playback_speed", 1.0},
                {"preferences", nlohmann::json::object()}}
                                                      .dump());
        };
        const nlohmann::json clips = {{{"fps", 18.0}, {"primary", true}},
                                      {{"fps", 24.0}, {"primary", false}}};
        const auto chapter = make_chapter(clips);
        ASSERT_TRUE(chapter);
        const auto restored = SequencerSessionChapter::from_bytes(chapter->to_bytes());
        ASSERT_TRUE(restored);
        EXPECT_EQ(restored->dom().get_json("ply_sequences")->dump(), clips.dump());

        auto duplicate = clips;
        duplicate[1]["primary"] = true;
        EXPECT_FALSE(make_chapter(duplicate));
        duplicate[0].erase("primary");
        EXPECT_FALSE(make_chapter(duplicate));
        EXPECT_TRUE(make_chapter(nlohmann::json::array({{{"fps", 18.0}}})));

        auto frame_clips = clips;
        frame_clips[0]["frames"] = {{{"locator", "frame:01.ply"}, {"node_name", "frame 1"}, {"node_uuid", "00000000-0000-4000-8000-000000000001"}}};
        ASSERT_TRUE(make_chapter(frame_clips)); // Legacy embedded frames need not have portable names.
        frame_clips[0]["frames"][0]["locator"] = 5;
        EXPECT_FALSE(make_chapter(frame_clips));
        frame_clips[0]["frames"][0] = 5;
        EXPECT_FALSE(make_chapter(frame_clips));
        frame_clips = clips;
        frame_clips[0]["directory_hint"] = 5;
        EXPECT_FALSE(make_chapter(frame_clips));
    }

    TEST(ProjectDocumentTime, FileClockConversionPreservesUnixEpochAndSubseconds) {
        for (const auto seconds : {-1LL, 0LL, 1'700'000'000LL}) {
            const auto expected = std::chrono::sys_seconds{std::chrono::seconds{seconds}} +
                                  std::chrono::microseconds{123456};
#if defined(_MSC_VER)
            const auto file_time = std::chrono::clock_cast<std::filesystem::file_time_type::clock>(expected);
#else
            const auto file_time = std::filesystem::file_time_type::clock::from_sys(expected);
#endif
            EXPECT_EQ(lfs::core::file_time_to_system_clock(file_time), expected);
        }
    }

    namespace fs = std::filesystem;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::NodeType;
    using lfs::core::Scene;
    using lfs::core::Tensor;
    using lfs::core::Uuid;
    using namespace lfs::io::project;
    using lfs::test::licht::json_root;
    using lfs::test::licht::make_empty_document;
    using lfs::test::licht::make_point_cloud;
    using lfs::test::licht::make_splat;
    using lfs::test::licht::make_triangle_mesh;
    using lfs::test::licht::one_pixel_png;
    using lfs::test::licht::read_file_bytes;
    using lfs::test::licht::require_result;
    using lfs::test::licht::require_result_ptr;
    using lfs::test::licht::require_status;
    using lfs::test::licht::TemporaryDirectory;
    using lfs::test::licht::write_file_bytes;

    Uuid fixed_uuid(const std::uint64_t tag) {
        return lfs::test::licht::fixed_uuid_in_namespace(0x70000000, tag);
    }

    Tensor selection_tensor(
        const std::initializer_list<std::uint8_t> values) {
        auto result = Tensor::empty({values.size()}, Device::CPU,
                                    DataType::UInt8);
        std::ranges::copy(values, result.ptr<std::uint8_t>());
        return result;
    }

    ReferenceFingerprint fake_fingerprint(const std::uint8_t tag) {
        return lfs::test::licht::fingerprint(tag);
    }

    EmbeddedPayloadProvenance provenance(
        const Uuid& node_uuid, const std::string& fourcc,
        const std::string& locator, const std::uint8_t tag) {
        return EmbeddedPayloadProvenance{
            .uuid = node_uuid,
            .node_uuid = node_uuid,
            .fourcc = fourcc,
            .import_locator =
                {.preferred = locator, .base = LocatorBase::Project},
            .import_fingerprint = fake_fingerprint(tag),
            .content_xxh3_128 = {},
        };
    }

    ProjectDocumentSaveOptions save_options(
        const std::uint64_t identity_tag, const std::uint64_t wallclock) {
        return lfs::test::licht::deterministic_document_save_options(
            0x70000000, identity_tag, wallclock);
    }

    void write_solid_png(const fs::path& path, const int width, const int height) {
        auto image = Tensor::empty(
            {static_cast<std::size_t>(height),
             static_cast<std::size_t>(width), 3},
            Device::CPU, DataType::UInt8);
        auto* pixels = image.ptr<std::uint8_t>();
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto offset =
                    (static_cast<std::size_t>(y) * width + x) * 3;
                pixels[offset] = static_cast<std::uint8_t>(x & 0xff);
                pixels[offset + 1] = static_cast<std::uint8_t>(y & 0xff);
                pixels[offset + 2] = 160;
            }
        }
        lfs::core::save_image_u8(path, image);
    }

    // A project without node graphs stores no NODE chapter, so saving an older project keeps its
    // chunks; graphs are stored, and clearing them rewrites the stored chapter.
    TEST(ProjectDocumentTest, NodeChapterIsStoredOnlyForGraphs) {
        using Json = lfs::io::JsonChapterDom::Json;
        TemporaryDirectory temporary;
        const auto path = temporary.path / "nodes.licht";
        const auto stored = [&] {
            auto reader = require_result(ProjectReader::open(path));
            return reader.find(FOURCC_NODE, reader.superblock().project_uuid) != nullptr;
        };
        const auto trees = [&] {
            auto reopened = require_result(ProjectDocument::open(path));
            return reopened.nodes().dom().get_json("trees").value_or(Json());
        };

        auto document = make_empty_document(fixed_uuid(19'160), 100);
        ASSERT_TRUE(document->save(path, save_options(19'161, 200)));
        EXPECT_FALSE(stored());

        const auto graphs = Json::array({Json{{"uuid", "graph"}, {"name", "Graph"}}});
        auto with_graph = require_result(ProjectDocument::open(path));
        require_status(with_graph.edit_nodes().dom().set_json("trees", graphs));
        ASSERT_TRUE(with_graph.save(path, save_options(19'162, 300)));
        EXPECT_TRUE(stored());
        EXPECT_EQ(trees(), graphs);

        auto cleared = require_result(ProjectDocument::open(path));
        require_status(cleared.edit_nodes().dom().set_json("trees", Json::array()));
        ASSERT_TRUE(cleared.save(path, save_options(19'163, 400)));
        EXPECT_TRUE(stored());
        EXPECT_EQ(trees(), Json::array());
    }

    auto make_camera_mask_document() {
        const auto asset = fixed_uuid(19501);
        auto document = make_empty_document(fixed_uuid(19500), 100);
        CameraRecord camera;
        camera.mask_asset_uuid = asset;
        camera.image_name = "frame.png";
        camera.mask_path = "";
        camera.rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        camera.focal_x = camera.focal_y = 1;
        camera.camera_width = camera.camera_height = camera.image_width = camera.image_height = 1;
        require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = fixed_uuid(19502),
            .type = "camera",
            .name = "frame.png",
            .camera = camera}));
        require_status(document->set_dataset_source(asset, require_result(LazyChunkValue::from_owned(one_pixel_png(), asset))));
        return document;
    }

    TEST(CameraMaskAssetTest, PngSurvivesSaveReopenAndCopyWithoutItsSource) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "mask.licht";
        const auto asset = fixed_uuid(19501);
        const auto png = one_pixel_png();
        auto document = make_camera_mask_document();
        ASSERT_TRUE(document->save(path, save_options(19503, 200)));
        auto reader = require_result(ProjectReader::open(path));
        EXPECT_TRUE(reader.commit().required_reader_capabilities.contains(CAMERA_MASK_ASSETS_V1));
        EXPECT_TRUE(reader.commit().required_writer_capabilities.contains(CAMERA_MASK_ASSETS_V1));
        ReaderOptions old;
        old.reader_capabilities.set(CAMERA_MASK_ASSETS_V1, false);
        EXPECT_FALSE(ProjectReader::open(path, old));
        auto reopened = require_result_ptr(ProjectDocument::open(path));
        auto nodes = require_result(reopened->scene_graph().nodes());
        ASSERT_EQ(nodes.size(), 1);
        ASSERT_TRUE(nodes[0].camera);
        EXPECT_EQ(nodes[0].camera->mask_asset_uuid, asset);
        EXPECT_TRUE(nodes[0].camera->mask_path.empty());
        auto materialized = require_result(reopened->materialize_embedded_asset(asset, "png"));
        EXPECT_EQ(read_file_bytes(materialized), png);
        const auto copy = temporary.path / "copy.licht";
        ASSERT_TRUE(reopened->save_as(copy, save_options(19504, 300)));
        reopened.reset();
        EXPECT_FALSE(lfs::core::native_fs::exists(materialized));
        auto copied = require_result_ptr(ProjectDocument::open(copy));
        EXPECT_EQ(read_file_bytes(require_result(copied->materialize_embedded_asset(asset, "png"))), png);
        ASSERT_TRUE(copied->remove_dataset_source(asset));
        EXPECT_FALSE(copied->save(copy, save_options(19505, 400)));
        EXPECT_TRUE(ProjectDocument::open(copy));
    }

    TEST(CameraMaskAssetTest, PruningRetainsUndoStorageAndUnrelatedDatasetSources) {
        TemporaryDirectory temporary;
        auto document = make_empty_document(fixed_uuid(19510), 100);
        const auto mask = fixed_uuid(19511);
        const auto other = fixed_uuid(19512);
        const auto png = one_pixel_png();
        ASSERT_TRUE(document->set_dataset_source(mask, require_result(LazyChunkValue::from_owned(png, mask))));
        ASSERT_TRUE(document->set_dataset_source(other, require_result(LazyChunkValue::from_owned(png, other))));
        // A snapshot shares payload ownership before the cache file exists.
        std::optional<LazyChunkValue> retained;
        retained.emplace(require_result(document->find_dataset_source(mask)->share()));
        const auto cached = require_result(document->resolve_camera_mask(mask)).path;
        document->remove_geometry_payloads_not_bound_by_scene();
        EXPECT_EQ(document->find_dataset_source(mask), nullptr);
        EXPECT_NE(document->find_dataset_source(other), nullptr);
        EXPECT_TRUE(lfs::core::native_fs::exists(cached));
        const auto path = temporary.path / "pruned-mask.licht";
        ASSERT_TRUE(document->save(path, save_options(19513, 200)));
        const auto reopened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_EQ(reopened->find_dataset_source(mask), nullptr);
        EXPECT_NE(reopened->find_dataset_source(other), nullptr);
        retained.reset();
        EXPECT_FALSE(lfs::core::native_fs::exists(cached));
    }

    TEST(ProjectDocumentTest, ShaderCapabilitiesFollowEffectiveChaptersAcrossSaveAndCopy) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "shaders.licht";
        auto document = make_empty_document(fixed_uuid(19100), 100);
        ASSERT_TRUE(document->save(path, save_options(19101, 200)));
        auto reader = require_result(ProjectReader::open(path));
        ASSERT_EQ(reader.commit().generation, 1);
        EXPECT_FALSE(reader.find(FOURCC_SHDR, document->project_uuid()));
        EXPECT_FALSE(reader.commit().required_writer_capabilities.contains(USER_SHADERS_V1));
        const auto id = fixed_uuid(19102).to_string();
        ASSERT_TRUE(document->edit_shaders().dom().set_json("assets", lfs::io::JsonChapterDom::Json::array({{{"uuid", id}, {"name", "Generated"}, {"language", "slang"}, {"source", lfs::test::kIdentity}, {"parameters", {{"gain", 2}}}, {"extension", {{"retained", true}}}}})));
        ASSERT_TRUE(document->save(path, save_options(19103, 300)));
        reader = require_result(ProjectReader::open(path));
        EXPECT_TRUE(reader.find(FOURCC_SHDR, document->project_uuid()));
        EXPECT_TRUE(reader.commit().required_writer_capabilities.contains(USER_SHADERS_V1));
        EXPECT_TRUE(reader.commit().required_writer_capabilities.contains(OPAQUE_CHUNK_PRESERVATION));
        EXPECT_FALSE(reader.commit().required_reader_capabilities.contains(USER_SHADERS_V1));
        ProjectDocumentOpenOptions old;
        old.reader.reader_capabilities.set(USER_SHADERS_V1, false);
        old.reader.writer_capabilities.set(USER_SHADERS_V1, false);
        auto legacy = ProjectDocument::open(path, old);
        ASSERT_TRUE(legacy);
        EXPECT_FALSE(legacy->source_reader()->write_compatibility().safe);
        const auto before = read_file_bytes(path);
        EXPECT_FALSE(legacy->save(path));
        EXPECT_EQ(read_file_bytes(path), before);
        ASSERT_TRUE(document->edit_sequencer().dom().set_json("timeline.reveal_clip",
                                                              {{"effect", 12}, {"shader_id", id}, {"start", 0}, {"end", 1}, {"softness", 0.1}}));
        ASSERT_TRUE(document->save(path, save_options(19104, 400)));
        auto unsupported = ProjectReader::open(path, old.reader);
        ASSERT_FALSE(unsupported);
        // A newer unsupported head beside a supported head must not roll back.
        EXPECT_EQ(unsupported.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_NE(lfs::format_for_developer(unsupported.error()).find("heads.newer_unsupported_head"), std::string::npos);
        const auto copy = temporary.path / "copy.licht";
        ASSERT_TRUE(document->save_as(copy, save_options(19105, 500)));
        auto unsupported_copy = ProjectReader::open(copy, old.reader);
        ASSERT_FALSE(unsupported_copy);
        EXPECT_EQ(unsupported_copy.error().code(), lfs::ErrorCode::Unsupported);
        auto reopened = require_result(ProjectDocument::open(copy));
        EXPECT_EQ(reopened.shaders().to_bytes(), document->shaders().to_bytes());
        auto copy_reader = require_result(ProjectReader::open(copy));
        const auto shader_offset = copy_reader.find(FOURCC_SHDR, reopened.project_uuid())->payload_offset;
        ASSERT_TRUE(reopened.save(copy, save_options(19107, 510)));
        EXPECT_EQ(require_result(ProjectReader::open(copy)).find(FOURCC_SHDR, reopened.project_uuid())->payload_offset, shader_offset);
        const auto restored_copy = temporary.path / "restored-copy.licht";
        const auto selected = require_result(restore_save(path, 2, restored_copy));
        auto restored = require_result(ProjectDocument::open(restored_copy));
        EXPECT_NE(restored.project_uuid(), document->project_uuid());
        EXPECT_EQ(restored.shaders().to_bytes(), document->shaders().to_bytes());
        EXPECT_TRUE(restored.source_reader()->find(FOURCC_SHDR, selected.project_uuid));
        ASSERT_TRUE(ProjectWriter::compact(restored_copy, CompactionOptions{.disk_reserve_bytes = 0}));
        EXPECT_EQ(require_result(ProjectDocument::open(restored_copy)).shaders().to_bytes(), document->shaders().to_bytes());
        static_cast<void>(require_result(restore_save(path, 1, path)));
        auto restored_empty = require_result(ProjectReader::open(path, old.reader));
        EXPECT_TRUE(restored_empty.write_compatibility().safe);
        const auto* restored_deleted = restored_empty.find(FOURCC_SHDR, document->project_uuid());
        ASSERT_NE(restored_deleted, nullptr);
        EXPECT_EQ(restored_deleted->row_kind, RowKind::Tombstone);
        EXPECT_FALSE(restored_empty.commit().required_writer_capabilities.contains(USER_SHADERS_V1));
        EXPECT_FALSE(restored_empty.commit().required_reader_capabilities.contains(USER_SHADERS_V1));
        auto restored_legacy = require_result(ProjectDocument::open(path, old));
        ASSERT_TRUE(restored_legacy.save(path));
        ASSERT_TRUE(ProjectWriter::compact(path, CompactionOptions{.disk_reserve_bytes = 0}));
        restored_empty = require_result(ProjectReader::open(path, old.reader));
        EXPECT_FALSE(restored_empty.find(FOURCC_SHDR, document->project_uuid()));
        ASSERT_TRUE(reopened.edit_sequencer().dom().remove("timeline.reveal_clip"));
        reopened.edit_shaders() = ShaderLibraryChapter{};
        ASSERT_TRUE(reopened.save(copy, save_options(19106, 600)));
        auto downgraded = ProjectReader::open(copy, old.reader);
        ASSERT_TRUE(downgraded) << lfs::format_for_developer(downgraded.error());
        EXPECT_TRUE(downgraded->write_compatibility().safe);
        const auto* deleted = downgraded->find(FOURCC_SHDR, reopened.project_uuid());
        ASSERT_NE(deleted, nullptr);
        EXPECT_EQ(deleted->row_kind, RowKind::Tombstone);
        EXPECT_FALSE(downgraded->commit().required_writer_capabilities.contains(USER_SHADERS_V1));
        EXPECT_FALSE(downgraded->commit().required_reader_capabilities.contains(USER_SHADERS_V1));
        auto downgraded_legacy = require_result(ProjectDocument::open(copy, old));
        ASSERT_TRUE(downgraded_legacy.save(copy));
        ASSERT_TRUE(ProjectWriter::compact(copy, CompactionOptions{.disk_reserve_bytes = 0}));
        EXPECT_FALSE(require_result(ProjectReader::open(copy, old.reader)).find(FOURCC_SHDR, reopened.project_uuid()));
    }

    TEST(ProjectDocumentTest, ShaderCapabilitiesAreRecomputedWhenSaveRewritesContainer) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "rewrite.licht";
        auto document = make_empty_document(fixed_uuid(19120), 100);
        const auto id = fixed_uuid(19121).to_string();
        ASSERT_TRUE(document->edit_shaders().dom().set_json("assets", lfs::io::JsonChapterDom::Json::array({{{"uuid", id}, {"name", "Generated"}, {"language", "slang"}, {"source", lfs::test::kIdentity}, {"parameters", lfs::io::JsonChapterDom::Json::object()}}})));
        ASSERT_TRUE(document->edit_sequencer().dom().set_json("timeline.reveal_clip",
                                                              {{"effect", 12}, {"shader_id", id}, {"start", 0}, {"end", 1}, {"softness", 0.1}}));
        ASSERT_TRUE(document->save(path, save_options(19122, 200)));
        const auto shaded = require_result(ProjectReader::open(path));
        ASSERT_TRUE(shaded.commit().required_reader_capabilities.contains(USER_SHADERS_V1));
        ASSERT_TRUE(shaded.commit().required_writer_capabilities.contains(USER_SHADERS_V1));
        ASSERT_TRUE(document->edit_sequencer().dom().remove("timeline.reveal_clip"));
        document->edit_shaders() = ShaderLibraryChapter{};
        // A missing destination is recreated from the source reader.
        ASSERT_TRUE(lfs::core::native_fs::remove(path));
        EXPECT_TRUE(require_result(document->save(path, save_options(19123, 300))).rewrote_container);
        ReaderOptions old;
        old.reader_capabilities.set(USER_SHADERS_V1, false);
        old.writer_capabilities.set(USER_SHADERS_V1, false);
        const auto rewritten = require_result(ProjectReader::open(path, old));
        EXPECT_TRUE(rewritten.write_compatibility().safe);
        EXPECT_FALSE(rewritten.commit().required_reader_capabilities.contains(USER_SHADERS_V1));
        EXPECT_FALSE(rewritten.commit().required_writer_capabilities.contains(USER_SHADERS_V1));
    }

    TEST(ProjectDocumentTest, ShaderAutosaveCarriesOverridesAndDraftOnlyNeedsRetainedFields) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "draft.licht";
        auto document = make_empty_document(fixed_uuid(19110), 100);
        ASSERT_TRUE(document->edit_editor().dom().set_json("open_files", lfs::io::JsonChapterDom::Json::array({{{"locator", "untitled://shader"}, {"kind", "shader"}, {"target", {{"kind", "global"}}}, {"modified", true}, {"embedded_buffer", "draft"}, {"share_warning", true}}})));
        ASSERT_TRUE(document->edit_editor().dom().set("contains_embedded_secrets", true));
        ASSERT_TRUE(document->save(path, save_options(19111, 200)));
        auto base = require_result(ProjectReader::open(path));
        EXPECT_TRUE(base.commit().required_writer_capabilities.contains(RETAINED_JSON_FIELDS));
        EXPECT_FALSE(base.commit().required_writer_capabilities.contains(USER_SHADERS_V1));
        ASSERT_TRUE(document->edit_shaders().dom().set_json("assets", lfs::io::JsonChapterDom::Json::array({{{"uuid", fixed_uuid(19112).to_string()}, {"name", "Generated"}, {"language", "future"}, {"source", "not compiled"}, {"parameters", {{"pending", lfs::io::JsonChapterDom::Json::array({1, 2, 3})}}}}})));
        const auto sidecar = autosave_sidecar_path(path);
        ASSERT_TRUE(document->save_autosave(sidecar, ProjectDocumentAutosaveOptions{
                                                         .file_uuid = fixed_uuid(19113),
                                                         .base_explicit_commit_uuid = base.commit().commit_uuid,
                                                         .autosave_sequence = 1,
                                                         .snapshot_uuid = {},
                                                         .index_compression = IndexCompression::StoredForDeterministicTests,
                                                         .disk_reserve_bytes = 0}));
        auto overlay = require_result(ProjectReader::open(sidecar));
        const auto* row = overlay.find(FOURCC_SHDR, document->project_uuid());
        ASSERT_NE(row, nullptr);
        auto chapter = require_result(ShaderLibraryChapter::from_bytes(require_result(overlay.read_chunk(*row))));
        EXPECT_EQ(chapter.to_bytes(), document->shaders().to_bytes());
        EXPECT_TRUE(document->dirty());
        EXPECT_FALSE(base.find(FOURCC_SHDR, document->project_uuid()));
    }

    TEST(ProjectDocumentTest, SaveAsAcceptsLongDestinationFilename) {
        TemporaryDirectory temporary;
        const auto source = temporary.path / "source.licht";
        auto document = make_empty_document(fixed_uuid(19'180), 100);
        const ProjectLicense license{"CC BY", "Preserve this notice"};
        ASSERT_TRUE(document->set_license(license));
        ASSERT_TRUE(document->save(source, save_options(19'181, 200)));
        for (const size_t length : {size_t{173}, size_t{174}, size_t{240}}) {
            SCOPED_TRACE(length);
            const auto destination = temporary.path / (std::string(length - 6, 'x') + ".licht");
            const auto start = std::chrono::steady_clock::now();
            auto saved = document->save_as(destination, save_options(19'182 + length, 300));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
            RecordProperty("save_as_" + std::to_string(length) + "_us",
                           std::to_string(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()));
            auto original = ProjectDocument::open(source);
            ASSERT_TRUE(original) << lfs::format_for_developer(original.error());
            auto overwritten = original->save_as(destination, save_options(19'582 + length, 400));
            ASSERT_TRUE(overwritten) << lfs::format_for_developer(overwritten.error());
            auto reopened = ProjectDocument::open(destination);
            ASSERT_TRUE(reopened) << lfs::format_for_developer(reopened.error());
            const auto saved_license = require_result(reopened->project().license());
            ASSERT_TRUE(saved_license);
            EXPECT_EQ(*saved_license, license);
            EXPECT_TRUE(fs::is_regular_file(source));
        }
    }

    TEST(ProjectDocumentTest, LicensePersistsAcrossSaveAsAndCompaction) {
        TemporaryDirectory temporary;
        const auto source = temporary.path / "license-source.licht";
        const auto destination = temporary.path / "license-destination.licht";

        auto document = make_empty_document(fixed_uuid(19'150), 100);
        ASSERT_TRUE(document->set_license(ProjectLicense{
            .identifier = "CC BY-NC",
            .notice = "Use with attribution",
        }));
        ASSERT_TRUE(document->save(source, save_options(19'151, 200)));

        auto source_reader = require_result(ProjectReader::open(source));
        EXPECT_TRUE(source_reader.commit().required_writer_capabilities.contains(
            RETAINED_JSON_FIELDS));
        auto source_project = require_result(ProjectDocument::open(source));
        auto source_license = require_result(source_project.project().license());
        ASSERT_TRUE(source_license.has_value());
        EXPECT_EQ(*source_license, (ProjectLicense{
                                       .identifier = "CC BY-NC",
                                       .notice = "Use with attribution",
                                   }));

        ASSERT_TRUE(source_project.save_as(destination, save_options(19'152, 300)));
        auto destination_reader = require_result(ProjectReader::open(destination));
        const auto* destination_project_row = destination_reader.find(
            FOURCC_PROJ, destination_reader.superblock().project_uuid);
        ASSERT_NE(destination_project_row, nullptr);
        const auto before_compaction =
            require_result(destination_reader.read_chunk(*destination_project_row));
        auto destination_project = require_result(ProjectDocument::open(destination));
        auto destination_license = require_result(destination_project.project().license());
        ASSERT_TRUE(destination_license.has_value());
        EXPECT_EQ(*destination_license, *source_license);

        ASSERT_TRUE(ProjectWriter::compact(
            destination,
            CompactionOptions{
                .new_file_uuid = fixed_uuid(19'153),
                .commit_uuid = fixed_uuid(19'154),
                .snapshot_uuid = destination_reader.commit().snapshot_uuid,
                .creation_time_unix_ns = 400,
                .wallclock_unix_ns = 500,
                .disk_reserve_bytes = 0,
            }));
        auto compacted_reader = require_result(ProjectReader::open(destination));
        const auto* compacted_project_row = compacted_reader.find(
            FOURCC_PROJ, compacted_reader.superblock().project_uuid);
        ASSERT_NE(compacted_project_row, nullptr);
        EXPECT_EQ(require_result(compacted_reader.read_chunk(*compacted_project_row)),
                  before_compaction);

        destination_project = require_result(ProjectDocument::open(destination));
        ASSERT_TRUE(destination_project.clear_license());
        auto cleared_save = destination_project.save(destination, save_options(19'155, 600));
        ASSERT_TRUE(cleared_save) << lfs::format_for_developer(cleared_save.error());
        auto cleared = require_result(ProjectDocument::open(destination));
        auto cleared_license = require_result(cleared.project().license());
        EXPECT_FALSE(cleared_license.has_value());

        auto plain = make_empty_document(fixed_uuid(19'156), 100);
        ASSERT_TRUE(plain->save(temporary.path / "license-absent.licht",
                                save_options(19'157, 700)));
        auto plain_reader = require_result(ProjectReader::open(
            temporary.path / "license-absent.licht"));
        EXPECT_FALSE(plain_reader.commit().required_writer_capabilities.contains(
            RETAINED_JSON_FIELDS));
    }

    lfs::core::Uuid bind_dataset(ProjectDocument& document,
                                 const fs::path& dataset_root) {
        const auto uuid = require_result(upsert_path_reference(
            document.edit_references(), {}, dataset_root, "dataset.root",
            "dataset"));
        require_status(document.edit_project().set_dataset_reference(uuid));
        return uuid;
    }

    void inject_legacy_gui_window(
        const fs::path& path,
        const std::uint64_t identity_tag,
        const std::uint64_t wallclock) {
        auto reader = require_result(ProjectReader::open(path));
        const auto* gui_row = reader.find(
            FOURCC_GUIL, reader.superblock().project_uuid);
        if (!gui_row) {
            throw std::runtime_error("missing GUIL chapter");
        }
        auto gui_bytes = require_result(reader.read_chunk(*gui_row));
        auto gui_dom = require_result(lfs::io::JsonChapterDom::from_bytes(gui_bytes));
        auto gui = json_root(gui_dom);
        gui["layouts"][0]["areas"][0]["spaces"][0]
           ["opaque_payload"]["window"] = {
               {"x", 120},
               {"y", 80},
               {"width", 1920},
               {"height", 1080},
               {"maximized", false},
               {"fullscreen", false},
           };
        auto legacy_dom = require_result(lfs::io::JsonChapterDom::parse(gui.dump(2)));
        const auto legacy_bytes = legacy_dom.to_bytes();

        auto writer = require_result(ProjectWriter::append(
            path,
            AppendOptions{
                .compatibility = {},
                .index_compression =
                    IndexCompression::StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
                .boundary_observer = {},
            }));
        require_status(writer.plan_commit(CommitOptions{
            .kind = CommitKind::Explicit,
            .commit_uuid = fixed_uuid(identity_tag),
            .snapshot_uuid = reader.commit().snapshot_uuid,
            .wallclock_unix_ns = wallclock,
        }));
        require_status(writer.preflight(legacy_bytes.size()));
        for (const auto& row : reader.chunks()) {
            if (!row.is_live()) {
                continue;
            }
            if (row.key == gui_row->key) {
                require_status(writer.write_chunk(
                    row.key, legacy_bytes,
                    ChunkWriteOptions{
                        .chunk_version = row.chunk_version,
                        .compression = Compression::Stored,
                    }));
                continue;
            }
            auto proof = require_result(
                reader.make_clean_proof(row, 1));
            require_status(writer.reuse_if_clean(proof, 1));
        }
        require_status(writer.commit());
    }

    std::vector<std::byte> tensor_bytes(
        const Tensor& tensor) {
        if (!tensor.is_valid()) {
            return {};
        }
        const auto cpu = tensor.cpu().contiguous();
        std::vector<std::byte> result(cpu.bytes());
        if (!result.empty()) {
            std::memcpy(
                result.data(), cpu.data_ptr(), result.size());
        }
        return result;
    }

    struct LiveSceneWitness {
        std::vector<std::string> metadata;
        std::vector<std::vector<std::byte>> tensor_payloads;

        friend bool operator==(const LiveSceneWitness&,
                               const LiveSceneWitness&) = default;
    };

    LiveSceneWitness witness_scene(
        const Scene& scene) {
        LiveSceneWitness result;
        result.metadata.push_back(std::format(
            "training={}", scene.getTrainingModelNodeUuid().to_string()));
        for (const auto* node : scene.getNodes()) {
            std::string transform_bits;
            for (const float value :
                 std::span(
                     glm::value_ptr(
                         node->local_transform.get()),
                     std::size_t{16})) {
                transform_bits += std::format(
                    "{:08x}",
                    std::bit_cast<std::uint32_t>(value));
            }
            std::string children;
            for (const auto child : node->children) {
                children += std::format("{},", child);
            }
            result.metadata.push_back(std::format(
                "node={} id={} parent={} type={} name={} visible={} "
                "locked={} training={} diverged={} count={} ptr={} "
                "model={} point={} mesh={} children={} transform={}",
                node->uuid.to_string(), node->id,
                node->parent_id,
                static_cast<unsigned>(node->type), node->name,
                node->visible.get(), node->locked.get(),
                node->training_enabled, node->payload_diverged,
                node->gaussian_count.load(
                    std::memory_order_acquire),
                reinterpret_cast<std::uintptr_t>(node),
                reinterpret_cast<std::uintptr_t>(
                    node->model.get()),
                reinterpret_cast<std::uintptr_t>(
                    node->point_cloud.get()),
                reinterpret_cast<std::uintptr_t>(
                    node->mesh.get()),
                children, transform_bits));
            if (node->model) {
                result.tensor_payloads.push_back(
                    tensor_bytes(node->model->means_raw()));
            }
            if (node->point_cloud) {
                result.tensor_payloads.push_back(
                    tensor_bytes(node->point_cloud->means));
                result.tensor_payloads.push_back(
                    tensor_bytes(node->point_cloud->colors));
            }
            if (node->mesh) {
                result.tensor_payloads.push_back(
                    tensor_bytes(node->mesh->vertices));
                result.tensor_payloads.push_back(
                    tensor_bytes(node->mesh->indices));
            }
        }
        for (const auto& group :
             scene.getSelectionGroups()) {
            result.metadata.push_back(std::format(
                "group={} name={} color={:08x}{:08x}{:08x} "
                "count={} locked={}",
                group.id, group.name,
                std::bit_cast<std::uint32_t>(group.color.x),
                std::bit_cast<std::uint32_t>(group.color.y),
                std::bit_cast<std::uint32_t>(group.color.z),
                group.count, group.locked));
        }
        result.metadata.push_back(std::format(
            "active-group={}", scene.getActiveSelectionGroup()));
        for (const auto domain :
             {lfs::core::SelectionDomain::Splat,
              lfs::core::SelectionDomain::PointCloud}) {
            const auto mask =
                scene.getSelectionMask(domain);
            result.metadata.push_back(std::format(
                "mask-{}={}",
                static_cast<unsigned>(domain),
                mask ? "present" : "absent"));
            if (mask) {
                result.tensor_payloads.push_back(
                    tensor_bytes(*mask));
            }
        }
        return result;
    }

    void write_phase_a_fixture(const fs::path& path, Scene* collision_scene = nullptr) {
        const Uuid project_uuid = fixed_uuid(950);
        const Uuid root_uuid = fixed_uuid(951);
        const Uuid splat_uuid = fixed_uuid(952);
        const Uuid point_uuid = fixed_uuid(953);
        const Uuid mesh_uuid = fixed_uuid(954);
        const Uuid reference_uuid = fixed_uuid(955);

        auto document = make_empty_document(project_uuid, 100);
        require_status(
            document->edit_references().upsert(
                ReferenceRecord{
                    .uuid = reference_uuid,
                    .key = "phase-a.reference",
                    .kind = "dataset",
                    .locator =
                        {
                            .preferred = "../dataset",
                            .base = LocatorBase::Project,
                        },
                    .fingerprint = fake_fingerprint(40),
                    .unresolved = true,
                }));
        auto& scene = document->edit_scene_graph();
        require_status(scene.upsert_node(SceneNodeRecord{
            .uuid = root_uuid,
            .type = "group",
            .name = "Root",
            .child_order = 0,
        }));
        require_status(scene.upsert_node(SceneNodeRecord{
            .uuid = splat_uuid,
            .type = "splat",
            .name = "Splat",
            .parent_uuid = root_uuid,
            .child_order = 0,
            .payload =
                PayloadBinding{
                    .fourcc = "SPLT",
                    .instance_uuid = splat_uuid,
                    .source_kind = "ply",
                },
        }));
        require_status(scene.upsert_node(SceneNodeRecord{
            .uuid = point_uuid,
            .type = "pointcloud",
            .name = "Points",
            .parent_uuid = root_uuid,
            .child_order = 1,
            .payload =
                PayloadBinding{
                    .fourcc = "PCLD",
                    .instance_uuid = point_uuid,
                    .source_kind = "ply",
                },
        }));
        require_status(scene.upsert_node(SceneNodeRecord{
            .uuid = mesh_uuid,
            .type = "mesh",
            .name = "Mesh",
            .parent_uuid = root_uuid,
            .child_order = 2,
            .payload =
                PayloadBinding{
                    .fourcc = "MESH",
                    .instance_uuid = mesh_uuid,
                    .source_kind = "obj",
                },
        }));

        auto splat = SplatChapterPayload::capture(
            *make_splat(3), SplatSourceKind::ImportedPly,
            false);
        ASSERT_TRUE(splat)
            << lfs::format_for_developer(splat.error());
        require_status(
            document->set_splat(
                splat_uuid, std::move(*splat)));
        require_status(document->set_point_cloud(
            point_uuid,
            PointCloudPayload(make_point_cloud(2))));
        require_status(document->set_mesh(
            mesh_uuid, MeshPayload(make_triangle_mesh())));
        auto& project = document->edit_project();
        for (const auto& [uuid, fourcc, tag] :
             std::array{
                 std::tuple{splat_uuid, std::string{"SPLT"},
                            std::uint8_t{41}},
                 std::tuple{point_uuid, std::string{"PCLD"},
                            std::uint8_t{42}},
                 std::tuple{mesh_uuid, std::string{"MESH"},
                            std::uint8_t{43}},
             }) {
            require_status(project.upsert_embed_decision(
                EmbedDecision{
                    .uuid = uuid,
                    .node_uuid = uuid,
                    .payload_fourcc = fourcc,
                    .decision = "embedded",
                    .reason = "Phase-A fixture",
                }));
            require_status(
                project
                    .upsert_embedded_payload_provenance(
                        provenance(
                            uuid, fourcc,
                            std::format(
                                "assets/{}.bin", fourcc),
                            tag)));
        }
        require_status(
            document->edit_selection().set_groups(
                {
                    lfs::core::SelectionGroup{
                        .id = 4,
                        .name = "Fixture",
                        .color = {0.2f, 0.3f, 0.4f},
                    },
                },
                4, 5));
        require_status(
            document->edit_selection().upsert_slice(
                SelectionMaskSlice{
                    .node_uuid = point_uuid,
                    .domain =
                        lfs::core::SelectionDomain::
                            PointCloud,
                    .mask = {4, 0},
                }));
        if (collision_scene) {
            require_status(hydrate_scene_graph(scene, *collision_scene, {.splat = [](const auto&) { return make_splat(3); }, .point_cloud = [](const auto&) { return make_point_cloud(2); }, .mesh = [](const auto&) { return make_triangle_mesh(); }}));
            const auto parent = collision_scene->addGroup("Parent");
            collision_scene->setNodeTransform(parent, glm::translate(glm::mat4(1), {4, 5, 6}));
            auto volume = std::make_shared<lfs::core::CollisionVolume>(*collision_test::box({1, 2, 3}, {3, 1, 2}, .0125f));
            volume->settings = {.0125f, .35f, 2.5f, true, true};
            for (int i = 0; i < 13; ++i) {
                const auto id = collision_scene->addCollision(std::to_string(i), i < 12 ? volume : collision_test::box({}, {1, 1, 1}), parent);
                collision_scene->setNodeTransform(id, glm::translate(glm::mat4(1), {float(i), 2, 3}));
                collision_scene->setNodeVisibility(id, i != 0);
            }
            ScenePayloadBindings bindings;
            for (const auto& node : require_result(document->scene_graph().nodes()))
                if (node.payload)
                    bindings.emplace(node.uuid, *node.payload);
            auto captured = require_result(capture_scene_graph_state(*collision_scene, bindings));
            for (const auto& [uuid, volume] : captured.collisions)
                require_status(document->set_collision(uuid, volume));
            document->edit_scene_graph() = require_result(materialize_scene_graph_chapter(std::move(captured)));
        }
        const auto saved =
            document->save(path, save_options(960, 200));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
    }

    void add_fixture_splat(ProjectDocument& document, const lfs::core::SplatData& model,
                           const Uuid& splat_uuid, const TemporalSplatPlayback* playback, uint32_t order) {
        require_status(document.edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = splat_uuid,
                .type = "splat",
                .name = "Splat",
                .child_order = order,
                .payload =
                    PayloadBinding{
                        .fourcc = "SPLT",
                        .instance_uuid = splat_uuid,
                        .source_kind = "ply",
                    },
            }));
        auto splat = require_result(playback ? SplatChapterPayload::capture_temporal(model, *playback) : SplatChapterPayload::capture(model, SplatSourceKind::ImportedPly, false));
        require_status(document.set_splat(splat_uuid, std::move(splat)));
        require_status(document.edit_project().upsert_embed_decision(
            EmbedDecision{
                .uuid = splat_uuid,
                .node_uuid = splat_uuid,
                .payload_fourcc = "SPLT",
                .decision = "embedded",
                .reason = "stream-hydrate fixture",
            }));
        require_status(document.edit_project().upsert_embedded_payload_provenance(
            provenance(splat_uuid, "SPLT", "assets/SPLT.bin", 41)));
    }

    void write_one_splat_document(
        const fs::path& path, const lfs::core::SplatData& model,
        const Uuid& project_uuid, const Uuid& splat_uuid,
        const std::uint64_t save_tag, const TemporalSplatPlayback* playback = nullptr) {
        auto document = make_empty_document(project_uuid, 100);
        add_fixture_splat(*document, model, splat_uuid, playback, 0);
        (void)require_result(document->save(path, save_options(save_tag, 200)));
    }

    void rewrite_splat_chunk(const fs::path& path, const Uuid& splat_uuid,
                             const Compression compression,
                             const std::uint64_t commit_tag,
                             const bool block_crcs = false) {
        ProjectReader seed = require_result(ProjectReader::open(path));
        const ChunkInfo* row = seed.find(FOURCC_SPLT, splat_uuid);
        ASSERT_NE(row, nullptr);
        auto bytes = require_result(seed.read_chunk(*row));
        ProjectWriter writer = require_result(ProjectWriter::append(
            path,
            AppendOptions{
                .index_compression =
                    IndexCompression::StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            }));
        require_status(writer.plan_commit(CommitOptions{
            .kind = CommitKind::Explicit,
            .commit_uuid = fixed_uuid(commit_tag),
            .snapshot_uuid = seed.commit().snapshot_uuid,
            .wallclock_unix_ns = 300,
        }));
        require_status(writer.preflight(bytes.size()));
        for (const auto& chunk : seed.chunks()) {
            if (!chunk.is_live()) {
                continue;
            }
            if (chunk.key.fourcc == FOURCC_SPLT &&
                chunk.key.instance_uuid == splat_uuid) {
                require_status(writer.write_chunk(
                    chunk.key, bytes,
                    ChunkWriteOptions{
                        .chunk_version = chunk.chunk_version,
                        .compression = compression,
                        .tensor_payload = true,
                        .block_crcs = block_crcs ||
                                      chunk.block_crc_table.has_value(),
                    }));
                continue;
            }
            auto proof = require_result(seed.make_clean_proof(chunk, 1));
            require_status(writer.reuse_if_clean(proof, 1));
        }
        require_status(writer.commit());
    }

    void expect_splats_bit_equal(const lfs::core::SplatData& lhs,
                                 const lfs::core::SplatData& rhs) {
        EXPECT_EQ(lhs.get_active_sh_degree(), rhs.get_active_sh_degree());
        EXPECT_EQ(lhs.get_max_sh_degree(), rhs.get_max_sh_degree());
        EXPECT_EQ(lhs.get_scene_scale(), rhs.get_scene_scale());
        EXPECT_EQ(lhs.size(), rhs.size());
        EXPECT_EQ(tensor_bytes(lhs.means()), tensor_bytes(rhs.means()));
        EXPECT_EQ(tensor_bytes(lhs.scaling_raw()),
                  tensor_bytes(rhs.scaling_raw()));
        EXPECT_EQ(tensor_bytes(lhs.rotation_raw()),
                  tensor_bytes(rhs.rotation_raw()));
        EXPECT_EQ(tensor_bytes(lhs.opacity_raw()),
                  tensor_bytes(rhs.opacity_raw()));
        EXPECT_EQ(tensor_bytes(lhs.sh0()), tensor_bytes(rhs.sh0()));
        EXPECT_EQ(tensor_bytes(lhs.shN()), tensor_bytes(rhs.shN()));
        EXPECT_EQ(lhs.has_deleted_mask(), rhs.has_deleted_mask());
        if (lhs.has_deleted_mask() && rhs.has_deleted_mask()) {
            EXPECT_EQ(tensor_bytes(lhs.deleted()), tensor_bytes(rhs.deleted()));
        }
        ASSERT_EQ(lhs.frozen_ranges().size(), rhs.frozen_ranges().size());
        for (std::size_t i = 0; i < lhs.frozen_ranges().size(); ++i) {
            EXPECT_EQ(lhs.frozen_ranges()[i].start, rhs.frozen_ranges()[i].start);
            EXPECT_EQ(lhs.frozen_ranges()[i].count, rhs.frozen_ranges()[i].count);
        }
    }

    Hash128 splat_provenance_hash(const ProjectDocument& document,
                                  const Uuid& splat_uuid) {
        const auto records =
            require_result(document.project().embedded_payload_provenance());
        for (const auto& record : records) {
            if (record.node_uuid == splat_uuid && record.fourcc == "SPLT") {
                return record.content_xxh3_128;
            }
        }
        ADD_FAILURE() << "missing SPLT provenance for " << splat_uuid.to_string();
        return {};
    }

    struct PayloadCapGuard {
        explicit PayloadCapGuard(const std::uint64_t value) {
            detail::set_max_payload_materialized_bytes_for_testing(value);
        }
        PayloadCapGuard(const PayloadCapGuard&) = delete;
        PayloadCapGuard& operator=(const PayloadCapGuard&) = delete;
        ~PayloadCapGuard() {
            detail::set_max_payload_materialized_bytes_for_testing(std::nullopt);
        }
    };

    TEST(SplatChapterTest, TemporalProjectRestoresMotionAndRequiresReaderAndWriterSupport) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "motion.licht";
        const auto node = fixed_uuid(12991);
        auto model = make_splat(3);
        TemporalSplatPlayback playback{.first_seconds = .25, .last_seconds = 1.75};
        playback.rows.resize(model->size());
        for (size_t i = 0; i < playback.rows.size(); ++i)
            playback.rows[i][10] = .3 + i;
        write_one_splat_document(path, *model, fixed_uuid(12990), node, 12992, &playback);

        const auto reader = require_result(ProjectReader::open(path));
        EXPECT_TRUE(reader.commit().required_reader_capabilities.contains(TEMPORAL_SPLATS_V1));
        EXPECT_TRUE(reader.commit().required_writer_capabilities.contains(TEMPORAL_SPLATS_V1));
        ReaderOptions old;
        old.reader_capabilities.set(TEMPORAL_SPLATS_V1, false);
        EXPECT_FALSE(ProjectReader::open(path, old));

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        const auto* saved = reopened->find_splat(node);
        ASSERT_NE(saved, nullptr);
        EXPECT_FALSE(saved->hydrate());
        for (const bool remove_reader : {false, true}) {
            auto missing = reader.commit();
            (remove_reader ? missing.required_reader_capabilities : missing.required_writer_capabilities).set(TEMPORAL_SPLATS_V1, false);
            auto bytes = saved->bytes();
            EXPECT_FALSE(SplatChapterPayload::from_lfsp(std::vector<std::byte>(bytes.begin(), bytes.end()), &missing));
        }
        auto animated = require_result(saved->hydrate({}, true));
        ASSERT_TRUE(animated->has_temporal_motion());
        EXPECT_EQ(*animated->temporal_rows, playback.rows);
        animated->soft_delete(Tensor::from_vector(std::vector<bool>{false, true, false}, {3}, animated->means_raw().device()));
        const auto masked = require_result(SplatChapterPayload::capture(*animated, SplatSourceKind::Generated, false));
        auto editable = require_result(masked.hydrate({}, true));
        EXPECT_EQ(editable->visible_count(), 2u);
        EXPECT_EQ(*editable->temporal_rows, playback.rows);
        ASSERT_EQ(editable->apply_deleted(), 1);
        ASSERT_TRUE(editable->has_temporal_motion());
        EXPECT_EQ(*editable->temporal_rows, (std::vector{playback.rows.front(), playback.rows.back()}));
        const auto snapshot = require_result(SplatChapterPayload::capture(*animated, SplatSourceKind::Generated, false));
        EXPECT_TRUE(snapshot.is_temporal());
        auto restored = require_result(saved->hydrate_temporal());
        EXPECT_EQ(restored.playback.rows, playback.rows);
        EXPECT_EQ(restored.playback.first_seconds, playback.first_seconds);
        EXPECT_EQ(restored.playback.last_seconds, playback.last_seconds);
        EXPECT_EQ(restored.canonical->size(), model->size());
    }

    TEST(SplatChapterTest, ClipPlaybackRoundTripsWithItsOwnCapability) {
        TemporaryDirectory temp;
        const auto path = temp.path / "clips.licht";
        const auto node = fixed_uuid(12981);
        auto model = make_splat(3);
        auto timeline = std::make_shared<lfs::core::TemporalPlaybackTimeline>();
        timeline->fps = 2;
        timeline->frames = 4;
        timeline->opacity_cutoff = .05;
        timeline->clips = {{1, 4, 2, 4, 1, 1, 0}};
        timeline->groups = {{1, -1}, {model->size() - 1, 0}};
        TemporalSplatPlayback playback{.first_seconds = 0, .last_seconds = 1.5};
        playback.timeline = timeline;
        playback.rows.resize(model->size());
        playback.rows.front()[2] = 1;
        write_one_splat_document(path, *model, fixed_uuid(12980), node, 12982, &playback);
        const auto reader = require_result(ProjectReader::open(path));
        EXPECT_TRUE(reader.commit().required_writer_capabilities.contains(TEMPORAL_PLAYBACK_TIMELINE_V1));
        ReaderOptions old;
        old.reader_capabilities.set(TEMPORAL_PLAYBACK_TIMELINE_V1, false);
        EXPECT_FALSE(ProjectReader::open(path, old));
        auto document = require_result_ptr(ProjectDocument::open(path));
        const auto* payload = document->find_splat(node);
        ASSERT_NE(payload, nullptr);
        const auto hydrated = require_result(payload->hydrate({}, true));
        const auto& restored = hydrated->playback_timeline;
        ASSERT_TRUE(restored);
        EXPECT_EQ(restored->fps, 2);
        EXPECT_EQ(restored->frames, 4);
        EXPECT_DOUBLE_EQ(restored->opacity_cutoff, .05);
        ASSERT_EQ(restored->groups.size(), 2u);
        EXPECT_EQ(restored->groups.front().clip, -1);
        ASSERT_EQ(restored->clips.size(), 1u);
        EXPECT_DOUBLE_EQ(restored->clips.front().opacity(1.5), .5);
    }

    TEST(SplatChapterTest, TemporalPlyProjectRoundTripPreservesMotionAndInterval) {
        TemporaryDirectory temp;
        const auto source = temp.path / "original.licht";
        const auto ply = temp.path / "motion.ply";
        const auto dest = temp.path / "restored.licht";
        auto model = make_splat(3);
        TemporalSplatPlayback playback{.first_seconds = .25, .last_seconds = 1.75};
        playback.rows.resize(model->size());
        for (size_t i = 0; i < playback.rows.size(); ++i)
            playback.rows[i][10] = .25 + i;
        write_one_splat_document(source, *model, fixed_uuid(12970), fixed_uuid(12971), 12972, &playback);
        (void)require_result(export_project_as(source, ProjectExportFormat::Ply, ply));
        require_status(create_splat_project(ply, dest, false, true));
        auto scene = require_result(load_project_splats(dest, false, {}, ProjectSplatMotion::Preserve));
        ASSERT_TRUE(scene.splats->has_temporal_motion());
        EXPECT_EQ(scene.splats->size(), model->size());
        EXPECT_EQ(scene.splats->temporal_time_range->first_seconds, playback.first_seconds);
        EXPECT_EQ(scene.splats->temporal_time_range->last_seconds, playback.last_seconds);
        EXPECT_EQ(*scene.splats->temporal_rows, playback.rows);
    }

    TEST(SplatChapterTest, TemporalExportAppliesTranslationAndRejectsUnsupportedOperationsBeforeWriting) {
        TemporaryDirectory temp;
        const auto input = temp.path / "source.licht";
        const auto output = temp.path / "export.ply";
        const auto protected_file = temp.path / "existing.licht";
        write_file_bytes(protected_file, lfs::test::licht::byte_vector("keep"));
        const auto no_provenance = create_splat_project(temp.path / "private.ply", protected_file, true, false);
        ASSERT_FALSE(no_provenance);
        EXPECT_NE(no_provenance.error().user_message().find("--no-provenance"), std::string::npos);
        EXPECT_EQ(read_file_bytes(protected_file), lfs::test::licht::byte_vector("keep"));
        const auto id = fixed_uuid(12981);
        auto model = make_splat(3);
        TemporalSplatPlayback motion{.first_seconds = 0, .last_seconds = 1};
        motion.rows.resize(model->size());
        write_one_splat_document(input, *model, fixed_uuid(12980), id, 12982, &motion);

        const auto rejected = [&](auto edit) {
            auto document = require_result_ptr(ProjectDocument::open(input));
            edit(*document);
            const auto copy = temp.path / (lfs::core::generate_uuid_v4().to_string() + ".licht");
            (void)require_result(document->save_as(copy, save_options(12983, 300)));
            auto result = export_project_as(copy, ProjectExportFormat::Ply, output);
            ASSERT_FALSE(result);
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::Unsupported);
            EXPECT_FALSE(fs::exists(output));
        };
        {
            auto document = require_result_ptr(ProjectDocument::open(input));
            auto node = require_result(document->scene_graph().nodes()).front();
            node.local_transform[12] = 2;
            require_status(document->edit_scene_graph().upsert_node(node));
            const auto translated = temp.path / "translated.licht";
            (void)require_result(document->save_as(translated, save_options(12983, 300)));
            const auto ply = temp.path / "translated.ply";
            (void)require_result(export_project_as(translated, ProjectExportFormat::Ply, ply));
            const auto roundtrip = temp.path / "roundtrip.licht";
            require_status(create_splat_project(ply, roundtrip, false, true));
            auto loaded = require_result(load_project_splats(roundtrip, false, {}, ProjectSplatMotion::Preserve));
            ASSERT_TRUE(loaded.splats->has_temporal_motion());
            ASSERT_EQ(loaded.splats->temporal_rows->size(), motion.rows.size());
            EXPECT_EQ(loaded.splats->temporal_time_range->first_seconds, motion.first_seconds);
            EXPECT_EQ(loaded.splats->temporal_time_range->last_seconds, motion.last_seconds);
            for (const auto& row : *loaded.splats->temporal_rows)
                EXPECT_DOUBLE_EQ(row[3], 2.0);
            const auto before = model->means_raw().to_vector();
            const auto after = loaded.splats->means_raw().to_vector();
            ASSERT_EQ(before.size(), after.size());
            for (size_t i = 0; i < before.size(); ++i)
                EXPECT_NEAR(after[i], before[i] + (i % 3 == 0 ? 2.0f : 0.0f), 1e-5f);
        }
        rejected([&](ProjectDocument& document) {
            auto node = require_result(document.scene_graph().nodes()).front();
            node.local_transform[0] = 2;
            require_status(document.edit_scene_graph().upsert_node(node));
        });
        rejected([&](ProjectDocument& document) {
            require_status(document.edit_scene_graph().upsert_node({.uuid = fixed_uuid(12984), .type = "cropbox", .name = "Crop", .parent_uuid = id, .cropbox = CropBoxRecord{.enabled = true}}));
        });
        rejected([&](ProjectDocument& document) {
            add_fixture_splat(document, *model, fixed_uuid(12985), nullptr, 1);
        });
        auto deferred = require_result_ptr(ProjectDocument::open(input, {.defer_geometry_payloads = true}));
        const auto copy = temp.path / "deferred.licht";
        (void)require_result(deferred->save_as(copy, save_options(12986, 400)));
        auto saved = require_result_ptr(ProjectDocument::open(copy));
        ASSERT_NE(saved->find_splat(id), nullptr);
        EXPECT_EQ(require_result(saved->find_splat(id)->hydrate_temporal()).playback.rows, motion.rows);
    }

    TEST(SplatChapterTest,
         ImportedBytesRoundTripAndTrainingOrLiveRadEmbeddingIsRefused) {
        auto model = make_splat(3);
        auto imported = SplatChapterPayload::capture(
            *model, SplatSourceKind::ImportedPly, false);
        ASSERT_TRUE(imported)
            << lfs::format_for_developer(imported.error());
        EXPECT_EQ(imported->lfsp_version(), 2u);

        // SPZ imports use ImportedSpz (not ImportedPly); embed is allowed.
        auto imported_spz = SplatChapterPayload::capture(
            *model, SplatSourceKind::ImportedSpz, false);
        ASSERT_TRUE(imported_spz)
            << lfs::format_for_developer(imported_spz.error());
        EXPECT_EQ(imported_spz->lfsp_version(), 2u);
        EXPECT_TRUE(std::ranges::equal(imported_spz->bytes(),
                                       imported->bytes()));

        auto reparsed =
            SplatChapterPayload::from_lfsp(imported->bytes());
        ASSERT_TRUE(reparsed)
            << lfs::format_for_developer(reparsed.error());
        EXPECT_TRUE(std::ranges::equal(reparsed->bytes(),
                                       imported->bytes()));
        auto hydrated = reparsed->hydrate();
        ASSERT_TRUE(hydrated)
            << lfs::format_for_developer(hydrated.error());
        EXPECT_EQ((*hydrated)->size(), 3u);

        auto training = SplatChapterPayload::capture(
            *model, SplatSourceKind::ImportedPly, true);
        EXPECT_FALSE(training);
        EXPECT_EQ(training.error().code(),
                  lfs::ErrorCode::FailedPrecondition);
        auto live_rad = SplatChapterPayload::capture(
            *model, SplatSourceKind::LiveRad, false);
        EXPECT_FALSE(live_rad);
        EXPECT_EQ(live_rad.error().code(),
                  lfs::ErrorCode::FailedPrecondition);
    }

    TEST(SpanStreambufTest, WindowedReadsAndSeeks) {
        constexpr std::size_t n = 1000;
        std::vector<std::byte> pattern(n);
        for (std::size_t i = 0; i < n; ++i) {
            pattern[i] = static_cast<std::byte>((i * 131u) & 0xffu);
        }
        SpanStreambuf buffer(
            std::span<const std::byte>(pattern.data(),
                                       pattern.size()),
            7);
        std::istream stream(&buffer);

        for (std::size_t i = 0; i < n; ++i) {
            const int ch = stream.get();
            ASSERT_NE(ch, std::char_traits<char>::eof()) << i;
            EXPECT_EQ(static_cast<unsigned char>(ch),
                      static_cast<unsigned char>(pattern[i]))
                << i;
        }
        EXPECT_EQ(stream.get(), std::char_traits<char>::eof());

        stream.clear();
        stream.seekg(0);
        ASSERT_TRUE(stream);
        std::array<char, 64> chunk{};
        stream.read(chunk.data(), 64);
        ASSERT_EQ(stream.gcount(), 64);
        ASSERT_TRUE(stream);
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            EXPECT_EQ(static_cast<unsigned char>(chunk[i]),
                      static_cast<unsigned char>(pattern[i]))
                << i;
        }

        stream.clear();
        stream.seekg(333, std::ios::beg);
        EXPECT_EQ(stream.tellg(), std::streampos(333));
        ASSERT_TRUE(stream);
        {
            const int ch = stream.get();
            ASSERT_NE(ch, std::char_traits<char>::eof());
            EXPECT_EQ(static_cast<unsigned char>(ch),
                      static_cast<unsigned char>(pattern[333]));
        }

        stream.seekg(17, std::ios::cur);
        EXPECT_EQ(stream.tellg(), std::streampos(351));
        ASSERT_TRUE(stream);
        {
            const int ch = stream.get();
            ASSERT_NE(ch, std::char_traits<char>::eof());
            EXPECT_EQ(static_cast<unsigned char>(ch),
                      static_cast<unsigned char>(pattern[351]));
        }

        stream.seekg(-12, std::ios::cur);
        EXPECT_EQ(stream.tellg(), std::streampos(340));
        ASSERT_TRUE(stream);
        {
            const int ch = stream.get();
            ASSERT_NE(ch, std::char_traits<char>::eof());
            EXPECT_EQ(static_cast<unsigned char>(ch),
                      static_cast<unsigned char>(pattern[340]));
        }

        stream.seekg(-80, std::ios::end);
        EXPECT_EQ(stream.tellg(), std::streampos(920));
        ASSERT_TRUE(stream);
        {
            const int ch = stream.get();
            ASSERT_NE(ch, std::char_traits<char>::eof());
            EXPECT_EQ(static_cast<unsigned char>(ch),
                      static_cast<unsigned char>(pattern[920]));
        }

        stream.clear();
        stream.seekg(static_cast<std::streamoff>(n),
                     std::ios::beg);
        ASSERT_TRUE(stream);
        EXPECT_EQ(stream.tellg(), std::streampos(n));
        EXPECT_EQ(stream.get(), std::char_traits<char>::eof());
        EXPECT_TRUE(stream.eof());

        stream.clear();
        stream.seekg(static_cast<std::streamoff>(n + 1),
                     std::ios::beg);
        EXPECT_TRUE(stream.fail());

        stream.clear();
        stream.seekg(0);
        ASSERT_TRUE(stream);
        stream.seekg(-1, std::ios::beg);
        EXPECT_TRUE(stream.fail());

        stream.clear();
        stream.seekg(static_cast<std::streamoff>(n - 10));
        ASSERT_TRUE(stream);
        std::array<char, 32> tail{};
        stream.read(tail.data(), 32);
        EXPECT_EQ(stream.gcount(), 10);
        EXPECT_TRUE(stream.eof());
        for (std::size_t i = 0; i < 10; ++i) {
            EXPECT_EQ(static_cast<unsigned char>(tail[i]),
                      static_cast<unsigned char>(
                          pattern[n - 10 + i]))
                << i;
        }
    }

    TEST(ProjectDocumentTest, VisitStreamOwnedSeekableRoundTrip) {
        constexpr std::size_t n = 512;
        std::vector<std::byte> pattern(n);
        for (std::size_t i = 0; i < n; ++i) {
            pattern[i] = static_cast<std::byte>((i * 131u) & 0xffu);
        }
        const auto expected = pattern;
        auto chunk = require_result(LazyChunkValue::from_owned(
            std::move(pattern), fixed_uuid(1679)));
        auto visited = chunk.visit_stream(
            [&](std::istream& stream,
                const std::uint64_t bytes) -> lfs::Result<void> {
                EXPECT_EQ(bytes, n);
                std::array<char, 32> head{};
                stream.read(
                    head.data(),
                    static_cast<std::streamsize>(head.size()));
                EXPECT_TRUE(stream.good());
                EXPECT_EQ(stream.gcount(), 32);
                for (std::size_t i = 0; i < head.size(); ++i) {
                    EXPECT_EQ(
                        static_cast<unsigned char>(head[i]),
                        static_cast<unsigned char>(expected[i]))
                        << i;
                }
                const auto tail_offset =
                    static_cast<std::streamoff>(bytes - 16);
                stream.seekg(tail_offset);
                EXPECT_TRUE(stream.good());
                EXPECT_EQ(stream.tellg(),
                          std::streampos(tail_offset));
                std::array<char, 16> tail{};
                stream.read(
                    tail.data(),
                    static_cast<std::streamsize>(tail.size()));
                EXPECT_TRUE(stream.good());
                EXPECT_EQ(stream.gcount(), 16);
                for (std::size_t i = 0; i < tail.size(); ++i) {
                    EXPECT_EQ(
                        static_cast<unsigned char>(tail[i]),
                        static_cast<unsigned char>(
                            expected[expected.size() - 16 + i]))
                        << i;
                }
                return {};
            });
        ASSERT_TRUE(visited)
            << lfs::format_for_developer(visited.error());
    }

    TEST(SpanStreambufTest, SpanStreambufServesBuffersOver2GiB) {
        const auto int_max = static_cast<std::size_t>(
            std::numeric_limits<int>::max());
        const std::size_t size = int_max + 4096;
        std::vector<std::byte> bytes(size, std::byte{0});
        for (std::size_t i = 0; i < 40; ++i) {
            bytes[i] = static_cast<std::byte>(0xA0 + i);
        }
        for (std::size_t i = 0; i < 16; ++i) {
            bytes[int_max - 8 + i] =
                static_cast<std::byte>(0xB0 + i);
        }
        for (std::size_t i = 0; i < 16; ++i) {
            bytes[size - 16 + i] =
                static_cast<std::byte>(0xC0 + i);
        }

        SpanStreambuf buffer(
            std::span<const std::byte>(bytes.data(),
                                       bytes.size()));
        std::istream stream(&buffer);

        std::array<char, 40> head{};
        stream.read(head.data(), 40);
        ASSERT_TRUE(stream.good());
        ASSERT_EQ(stream.gcount(), 40);
        for (std::size_t i = 0; i < head.size(); ++i) {
            EXPECT_EQ(static_cast<unsigned char>(head[i]),
                      static_cast<unsigned char>(bytes[i]))
                << i;
        }

        stream.seekg(static_cast<std::streamoff>(int_max - 8));
        ASSERT_TRUE(stream.good());
        std::array<char, 16> mid{};
        stream.read(mid.data(), 16);
        ASSERT_TRUE(stream.good());
        ASSERT_EQ(stream.gcount(), 16);
        for (std::size_t i = 0; i < mid.size(); ++i) {
            EXPECT_EQ(
                static_cast<unsigned char>(mid[i]),
                static_cast<unsigned char>(bytes[int_max - 8 + i]))
                << i;
        }

        stream.seekg(-16, std::ios::end);
        ASSERT_TRUE(stream.good());
        std::array<char, 16> tail{};
        stream.read(tail.data(), 16);
        ASSERT_TRUE(stream.good());
        ASSERT_EQ(stream.gcount(), 16);
        for (std::size_t i = 0; i < tail.size(); ++i) {
            EXPECT_EQ(
                static_cast<unsigned char>(tail[i]),
                static_cast<unsigned char>(bytes[size - 16 + i]))
                << i;
        }
    }

    TEST(LoaderGeoreferenceTest,
         CentralizedOriginNeverRoundTripsThroughFloat) {
        const float lower = 1.0f;
        const float upper =
            std::nextafter(lower, 2.0f);
        auto points =
            std::make_shared<lfs::core::PointCloud>(
                Tensor::from_vector(
                    std::vector<float>{
                        lower,
                        0.0f,
                        0.0f,
                        upper,
                        0.0f,
                        0.0f,
                    },
                    {std::size_t{2}, std::size_t{3}},
                    Device::CPU),
                Tensor::zeros(
                    {std::size_t{2}, std::size_t{3}},
                    Device::CPU, DataType::Float32));
        std::vector<std::shared_ptr<lfs::core::Camera>>
            cameras;
        auto centralized = lfs::io::centralize_scene(
            cameras, points,
            lfs::io::CentralizeDataset::ByPointCloud,
            Tensor::zeros(
                {std::size_t{3}}, Device::CPU,
                DataType::Float32));
        ASSERT_TRUE(centralized.georeference);
        const double expected =
            (static_cast<double>(lower) +
             static_cast<double>(upper)) /
            2.0;
        EXPECT_DOUBLE_EQ(
            centralized.georeference->world_origin[0],
            expected);
        EXPECT_NE(
            centralized.georeference->world_origin[0],
            static_cast<double>(
                static_cast<float>(expected)));
    }

    TEST(SceneChapterAdapterTest, EncodedSplatBindingsCaptureAndRejectWrongOwners) {
        Scene scene;
        const auto id = scene.addSplat("Encoded", make_splat(2));
        const auto uuid = scene.getNodeUuid(id);
        for (const auto* format : {"ply", "sog", "ssog", "spz"}) {
            ScenePayloadBindings bindings{{uuid, PayloadBinding{
                                                     .fourcc = "DSRC",
                                                     .instance_uuid = uuid,
                                                     .reference_uuid = std::nullopt,
                                                     .source_kind = format}}};
            auto captured = capture_scene_graph(scene, bindings);
            ASSERT_TRUE(captured) << lfs::format_for_developer(captured.error());
            auto nodes = captured->nodes();
            ASSERT_TRUE(nodes);
            ASSERT_EQ(nodes->size(), 1u);
            EXPECT_EQ(nodes->front().payload->fourcc, "DSRC");
            EXPECT_EQ(nodes->front().payload->source_kind, format);
            bindings.at(uuid).instance_uuid = fixed_uuid(9876);
            EXPECT_FALSE(capture_scene_graph(scene, bindings));
            bindings.at(uuid).instance_uuid = uuid;
            bindings.at(uuid).reference_uuid = fixed_uuid(9876);
            EXPECT_FALSE(capture_scene_graph(scene, bindings));
        }
    }

    TEST(SceneChapterAdapterTest,
         DuplicateNamesHydrateWithDistinctStableUuids) {
        SceneGraphChapter chapter;
        const Uuid first_uuid = fixed_uuid(900);
        const Uuid second_uuid = fixed_uuid(901);
        require_status(chapter.upsert_node(SceneNodeRecord{
            .uuid = first_uuid,
            .type = "group",
            .name = "Duplicate",
            .child_order = 0,
        }));
        require_status(chapter.upsert_node(SceneNodeRecord{
            .uuid = second_uuid,
            .type = "group",
            .name = "Duplicate",
            .child_order = 1,
        }));

        Scene live;
        ASSERT_NE(live.addGroup("Existing"), lfs::core::NULL_NODE);
        auto restored =
            hydrate_scene_graph(chapter, live, ScenePayloadResolver{});
        ASSERT_TRUE(restored)
            << lfs::format_for_developer(restored.error());
        EXPECT_EQ(live.getNodeCount(), 2u);
        ASSERT_NE(live.getNodeByUuid(first_uuid), nullptr);
        ASSERT_NE(live.getNodeByUuid(second_uuid), nullptr);
        EXPECT_EQ(live.getNodeByUuid(first_uuid)->name, "Duplicate");
        EXPECT_EQ(live.getNodeByUuid(second_uuid)->name, "Duplicate");
        ASSERT_EQ(
            live.getNodeIdByName("Duplicate"),
            live.getNodeIdByUuid(first_uuid));
        live.removeNodeById(live.getNodeIdByUuid(first_uuid));
        EXPECT_EQ(live.getNodeCount(), 1u);
        EXPECT_EQ(
            live.getNodeIdByName("Duplicate"),
            live.getNodeIdByUuid(second_uuid));
    }

    TEST(SceneChapterAdapterTest,
         MismatchedTypeSpecificStateRefusesHydrationBeforeClearingLiveScene) {
        SceneGraphChapter chapter;
        require_status(chapter.upsert_node(SceneNodeRecord{
            .uuid = fixed_uuid(902),
            .type = "group",
            .name = "Malformed group",
            .child_order = 0,
            .cropbox = CropBoxRecord{},
        }));

        Scene live;
        ASSERT_NE(live.addGroup("Existing"), lfs::core::NULL_NODE);
        auto restored =
            hydrate_scene_graph(chapter, live, ScenePayloadResolver{});
        ASSERT_FALSE(restored);
        EXPECT_EQ(restored.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(live.getNodeCount(), 1u);
        EXPECT_NE(live.getNode("Existing"), nullptr);
    }

    TEST(SceneChapterAdapterTest, CropPolygonSurvivesCaptureAndHydrationUnderItsSplat) {
        Scene scene;
        const auto splat = scene.addSplat("Model", make_splat(3));
        lfs::core::CropPolygonData data;
        data.vertices = {{-1.0f, -0.5f}, {1.0f, -0.5f}, {1.0f, 0.5f}, {0.25f, 0.5f}, {0.25f, 0.0f}, {-1.0f, 0.0f}};
        data.half_depth = 2.5f;
        data.inverse = true;
        data.color = {0.2f, 0.4f, 0.6f};
        data.line_width = 3.0f;
        const glm::mat4 transform =
            glm::scale(glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)),
                                   glm::radians(30.0f), glm::vec3(0.0f, 1.0f, 0.0f)),
                       glm::vec3(1.0f, 2.0f, 0.5f));
        const auto polygon = scene.addCropPolygon("Model_crop_polygon", splat, data, transform);
        ASSERT_NE(polygon, lfs::core::NULL_NODE);
        const auto splat_uuid = scene.getNodeUuid(splat);
        const auto polygon_uuid = scene.getNodeUuid(polygon);

        const ScenePayloadBindings bindings{{splat_uuid, PayloadBinding{.fourcc = "DSRC",
                                                                        .instance_uuid = splat_uuid,
                                                                        .reference_uuid = std::nullopt,
                                                                        .source_kind = "ply"}}};
        auto captured = capture_scene_graph(scene, bindings);
        ASSERT_TRUE(captured) << lfs::format_for_developer(captured.error());
        auto decoded = SceneGraphChapter::from_bytes(captured->to_bytes());
        ASSERT_TRUE(decoded) << lfs::format_for_developer(decoded.error());
        const auto record = require_result(decoded->find(polygon_uuid));
        ASSERT_TRUE(record && record->crop_polygon);
        EXPECT_EQ(record->type, "crop_polygon");

        Scene restored;
        const ScenePayloadResolver resolver{
            .splat = [](const PayloadBinding&) -> lfs::Result<std::unique_ptr<lfs::core::SplatData>> {
                return make_splat(3);
            }};
        auto hydrated = hydrate_scene_graph(*decoded, restored, resolver);
        ASSERT_TRUE(hydrated) << lfs::format_for_developer(hydrated.error());
        const auto* node = restored.getNodeByUuid(polygon_uuid);
        ASSERT_NE(node, nullptr);
        EXPECT_EQ(node->type, NodeType::CROP_POLYGON);
        EXPECT_EQ(node->parent_id, restored.getNodeIdByUuid(splat_uuid));
        EXPECT_EQ(node->local_transform.get(), transform);
        ASSERT_TRUE(node->crop_polygon);
        EXPECT_EQ(node->crop_polygon->vertices, data.vertices);
        EXPECT_EQ(node->crop_polygon->half_depth, data.half_depth);
        EXPECT_TRUE(node->crop_polygon->inverse);
        EXPECT_TRUE(node->crop_polygon->enabled);
        EXPECT_EQ(node->crop_polygon->color, data.color);
        EXPECT_EQ(node->crop_polygon->line_width, data.line_width);

        // A polygon record on any other node type is refused before the live scene changes.
        SceneGraphChapter mismatched;
        require_status(mismatched.upsert_node(SceneNodeRecord{
            .uuid = fixed_uuid(940),
            .type = "group",
            .name = "Malformed group",
            .child_order = 0,
            .crop_polygon = *record->crop_polygon,
        }));
        Scene live;
        ASSERT_NE(live.addGroup("Existing"), lfs::core::NULL_NODE);
        auto refused = hydrate_scene_graph(mismatched, live, ScenePayloadResolver{});
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_NE(live.getNode("Existing"), nullptr);
    }

    TEST(SceneChapterAdapterTest,
         ChildOrderSortsSiblingsWhenDomArrayIsShuffled) {
        SceneGraphChapter chapter;
        const Uuid root = fixed_uuid(930);
        const Uuid first = fixed_uuid(931);
        const Uuid second = fixed_uuid(932);
        const Uuid third = fixed_uuid(933);
        // Intentionally upsert in reverse sibling order; child_order is
        // authoritative for restore insertion order.
        require_status(chapter.upsert_node(SceneNodeRecord{
            .uuid = root,
            .type = "group",
            .name = "Root",
            .child_order = 0,
        }));
        require_status(chapter.upsert_node(SceneNodeRecord{
            .uuid = third,
            .type = "group",
            .name = "Third",
            .parent_uuid = root,
            .child_order = 2,
        }));
        require_status(chapter.upsert_node(SceneNodeRecord{
            .uuid = first,
            .type = "group",
            .name = "First",
            .parent_uuid = root,
            .child_order = 0,
        }));
        require_status(chapter.upsert_node(SceneNodeRecord{
            .uuid = second,
            .type = "group",
            .name = "Second",
            .parent_uuid = root,
            .child_order = 1,
        }));

        Scene live;
        auto restored =
            hydrate_scene_graph(chapter, live, ScenePayloadResolver{});
        ASSERT_TRUE(restored)
            << lfs::format_for_developer(restored.error());
        const auto* root_node = live.getNodeByUuid(root);
        ASSERT_NE(root_node, nullptr);
        ASSERT_EQ(root_node->children.size(), 3u);
        EXPECT_EQ(live.getNodeUuid(root_node->children[0]), first);
        EXPECT_EQ(live.getNodeUuid(root_node->children[1]), second);
        EXPECT_EQ(live.getNodeUuid(root_node->children[2]), third);
    }

    class SceneChapterAdapterGpuTest : public lfs::test::CudaBackendTest {
        void SetUp() override { LFS_CUDA_BACKEND_OR_RETURN(); }
    };

    TEST_F(SceneChapterAdapterGpuTest, HydratedMaskCacheOutlivesItsDocumentUntilLastCameraRelease) {
        TemporaryDirectory temporary;
        auto document = make_camera_mask_document();
        const auto path = temporary.path / "camera-lease.licht";
        ASSERT_TRUE(document->save(path, save_options(19506, 200)));
        std::filesystem::path leased;
        {
            Scene live;
            auto staged = document->stage_hydration(live);
            ASSERT_TRUE(staged) << lfs::format_for_developer(staged.error());
            static_cast<void>(ProjectDocument::commit_hydration(live, std::move(*staged)));
            const auto cameras = live.getAllCameras();
            ASSERT_EQ(cameras.size(), 1u);
            leased = cameras.front()->mask_path();
            EXPECT_TRUE(cameras.front()->mask_asset_owner());
            document.reset();
            EXPECT_EQ(read_file_bytes(leased), one_pixel_png());
        }
        EXPECT_FALSE(lfs::core::native_fs::exists(leased));
    }

    std::shared_ptr<lfs::core::Camera> make_adapter_test_camera(
        const std::string& image_name, const int uid, const bool distorted = false) {
        const auto empty_distortion = Tensor::zeros(
            {0}, Device::CPU, DataType::Float32);
        const auto radial = distorted
                                ? Tensor::from_vector({0.5f}, {1}, Device::CPU)
                                : empty_distortion;
        const int size = distorted ? 100 : 64;
        return std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            100.0f, 100.0f, size / 2.0f, size / 2.0f,
            radial, empty_distortion,
            lfs::core::CameraModelType::PINHOLE,
            image_name, std::filesystem::path{},
            std::filesystem::path{}, size, size, uid);
    }

    class CameraCreationSchemaTest : public lfs::test::CudaDeviceTest {};

    TEST_F(CameraCreationSchemaTest, MissingDistortionCapturesAndHydratesExactly) {
        Scene scene;
        const auto camera = std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::from_vector({1.25f, -2.5f, 3.75f}, {3}, Device::CPU),
            50.0f, 55.0f, 50.0f, 60.0f, Tensor{}, Tensor{},
            lfs::core::CameraModelType::PINHOLE, "camera", std::filesystem::path{},
            std::filesystem::path{}, 100, 120, 7);
        for (const auto& distortion : {camera->radial_distortion(), camera->tangential_distortion()}) {
            ASSERT_TRUE(distortion.is_valid());
            EXPECT_EQ(distortion.dtype(), DataType::Float32);
            EXPECT_EQ(distortion.ndim(), 1u);
            EXPECT_EQ(distortion.numel(), 0u);
        }
        ASSERT_NE(scene.addCamera("camera", scene.addGroup("Cameras"), camera), lfs::core::NULL_NODE);
        auto chapter = capture_scene_graph(scene, ScenePayloadBindings{});
        ASSERT_TRUE(chapter) << lfs::format_for_developer(chapter.error());
        Scene restored;
        ASSERT_TRUE(hydrate_scene_graph(*chapter, restored, ScenePayloadResolver{}));
        const auto* node = restored.getNode("camera");
        ASSERT_NE(node, nullptr);
        ASSERT_NE(node->camera, nullptr);
        EXPECT_EQ(node->camera->R().to_vector(), camera->R().to_vector());
        EXPECT_EQ(node->camera->T().to_vector(), camera->T().to_vector());
        EXPECT_EQ(node->camera->focal_x(), camera->focal_x());
        EXPECT_EQ(node->camera->focal_y(), camera->focal_y());
        EXPECT_EQ(node->camera->camera_width(), camera->camera_width());
        EXPECT_EQ(node->camera->camera_height(), camera->camera_height());
        EXPECT_EQ(node->camera->uid(), camera->uid());
        EXPECT_TRUE(capture_scene_graph(restored, ScenePayloadBindings{}));
    }

    TEST_F(CameraCreationSchemaTest, ExistingCalibrationAndCreationTiming) {
        const auto r = Tensor::eye(3, Device::CPU);
        const auto t = Tensor::from_vector({1.25f, -2.5f, 3.75f}, {3}, Device::CPU);
        const auto radial = Tensor::from_vector({0.125f, -0.25f}, {2}, Device::CPU);
        const auto tangential = Tensor::from_vector({0.03125f, -0.0625f}, {2}, Device::CPU);
        for (int sample = 0; sample < 6; ++sample) {
            const auto start = std::chrono::steady_clock::now();
            for (int iteration = 0; iteration < 200; ++iteration) {
                lfs::core::Camera camera(r, t, 50.0f, 55.0f, 49.0f, 59.0f, radial, tangential,
                                         lfs::core::CameraModelType::PINHOLE, "camera",
                                         std::filesystem::path{}, std::filesystem::path{}, 100, 120, 7);
                EXPECT_EQ(camera.R().to_vector(), r.to_vector());
                EXPECT_EQ(camera.T().to_vector(), t.to_vector());
                EXPECT_EQ(camera.radial_distortion().to_vector(), radial.to_vector());
                EXPECT_EQ(camera.tangential_distortion().to_vector(), tangential.to_vector());
                EXPECT_EQ(camera.center_x(), 49.0f);
                EXPECT_EQ(camera.center_y(), 59.0f);
            }
            const double micros = std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() - start)
                                      .count() /
                                  200;
            std::cout << "camera_creation_us sample=" << sample << " value=" << micros << '\n';
        }
    }

    TEST_F(CameraCreationSchemaTest, ConstructorKeepsAcceptingLoaderInputs) {
        // Dataset loaders build cameras through this constructor; normalizing missing
        // distortion must never turn a previously loadable camera into an error.
        const auto rotation = Tensor::eye(3, Device::CPU);
        const auto create = [&](const Tensor& t, const Tensor& radial, float fx, float fy, int width, int height) {
            return lfs::core::Camera(rotation, t, fx, fy, 0.0f, 0.0f, radial, Tensor{},
                                     lfs::core::CameraModelType::PINHOLE, "camera",
                                     std::filesystem::path{}, std::filesystem::path{}, width, height, 0);
        };
        const auto t3 = Tensor::zeros({3}, Device::CPU);
        const auto twelve = Tensor::zeros({12}, Device::CPU);
        EXPECT_NO_THROW(create(t3, Tensor{}, 0.0f, 0.0f, 0, 0));
        EXPECT_NO_THROW(create(t3, twelve, 525.0f, 525.0f, 640, 480));
        const auto with_coefficients = create(t3, twelve, 525.0f, 525.0f, 640, 480);
        EXPECT_EQ(with_coefficients.radial_distortion().numel(), 12u);
        EXPECT_EQ(with_coefficients.T().shape(), t3.shape());
        const auto without = create(t3, Tensor{}, 525.0f, 525.0f, 640, 480);
        ASSERT_TRUE(without.radial_distortion().is_valid());
        EXPECT_EQ(without.radial_distortion().dtype(), DataType::Float32);
        EXPECT_EQ(without.radial_distortion().numel(), 0u);
        EXPECT_EQ(without.tangential_distortion().numel(), 0u);
    }

    using lfs::core::Camera;
    using lfs::io::project::SfmObservationTable;

    void expect_sfm_observations_exact(const std::span<const Camera::SfmObservation> expected,
                                       const std::span<const Camera::SfmObservation> actual) {
        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.size_bytes()), 0);
    }

    std::shared_ptr<Camera> add_observed_camera(Scene& scene, const lfs::core::NodeId group,
                                                const std::string& name, const int uid,
                                                std::vector<Camera::SfmObservation> observations) {
        auto camera = make_adapter_test_camera(name, uid);
        camera->set_sfm_observations(std::move(observations));
        EXPECT_NE(scene.addCamera(name, group, camera), lfs::core::NULL_NODE);
        return camera;
    }

    // Catches a layout that is not the documented little-endian header, sorted index and raw
    // float32 data, and an index reader that accepts truncated, foreign or unsorted chapters.
    TEST(SfmObservationChapterTest, EncodesTheDocumentedLayoutAndRejectsMalformedChapters) {
        const std::vector<Camera::SfmObservation> first{{.u = 1.5f, .v = 2.0f, .x = -3.0f, .y = 4.0f, .z = 5.0f}};
        const std::vector<Camera::SfmObservation> second{{.u = 6.0f, .v = 7.0f, .x = 8.0f, .y = 9.0f, .z = 10.0f},
                                                         {.u = -0.0f, .v = 0.25f, .x = 0.5f, .y = 0.75f, .z = 1.0f}};
        const auto low = fixed_uuid(19'300);
        const auto high = fixed_uuid(19'301);
        ASSERT_TRUE(lfs::io::project::UuidLess{}(low, high));
        const auto bytes = lfs::io::project::encode_sfm_observations(SfmObservationTable{{high, &second}, {low, &first}});
        ASSERT_EQ(bytes.size(), 32u + 2 * 24u + 3 * 20u);
        const auto u32 = [&](const std::size_t offset) {
            return std::to_integer<std::uint32_t>(bytes[offset]) |
                   std::to_integer<std::uint32_t>(bytes[offset + 1]) << 8 |
                   std::to_integer<std::uint32_t>(bytes[offset + 2]) << 16 |
                   std::to_integer<std::uint32_t>(bytes[offset + 3]) << 24;
        };
        EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes.data()), 4), "SFMO");
        EXPECT_EQ(u32(4), 1u);
        EXPECT_EQ(u32(8), 2u);
        EXPECT_EQ(u32(16), 3u);
        EXPECT_EQ(std::memcmp(bytes.data() + 32, low.bytes.data(), 16), 0);
        EXPECT_EQ(u32(32 + 16), 1u);
        EXPECT_EQ(std::memcmp(bytes.data() + 56, high.bytes.data(), 16), 0);
        EXPECT_EQ(u32(56 + 16), 2u);
        EXPECT_EQ(u32(80), std::bit_cast<std::uint32_t>(1.5f));
        EXPECT_EQ(u32(100), std::bit_cast<std::uint32_t>(6.0f));

        const auto index_of = [](std::vector<std::byte> chapter) {
            auto value = LazyChunkValue::from_owned(std::move(chapter), fixed_uuid(19'302));
            EXPECT_TRUE(value);
            return lfs::io::project::read_sfm_observation_index(*value);
        };
        const auto index = index_of(bytes);
        ASSERT_TRUE(index) << lfs::format_for_developer(index.error());
        EXPECT_EQ(index->observation_count, 3u);
        EXPECT_EQ(index->cameras.at(low).first, 0u);
        EXPECT_EQ(index->cameras.at(high).first, 1u);
        EXPECT_EQ(index->cameras.at(high).count, 2u);

        auto truncated = bytes;
        truncated.resize(bytes.size() - 4);
        EXPECT_FALSE(index_of(truncated));
        auto foreign = bytes;
        foreign[0] = std::byte{'X'};
        EXPECT_FALSE(index_of(foreign));
        auto unsorted = bytes;
        std::swap_ranges(unsorted.begin() + 32, unsorted.begin() + 48, unsorted.begin() + 56);
        EXPECT_FALSE(index_of(unsorted));
    }

    // Catches observations written into the size-limited JSON scene chapter, decoded when the
    // project opens, rewritten on every save, or altered on the way back.
    TEST_F(SceneChapterAdapterGpuTest, SfmObservationsLiveInTheirOwnChapterAndLoadOnFirstUse) {
        std::vector<Camera::SfmObservation> dense(200'000);
        for (std::size_t i = 0; i < dense.size(); ++i) {
            const auto value = static_cast<float>(i);
            dense[i] = {.u = value, .v = -value, .x = 0.5f * value, .y = 1.0f, .z = -0.0f};
        }
        const std::vector<Camera::SfmObservation> sparse{{.u = 12.5f, .v = 2160.125f, .x = -0.03125f, .y = 64.5f, .z = 0.125f}};
        Scene source;
        const auto group = source.addCameraGroup("Training", source.addDataset("Dataset"), 2);
        add_observed_camera(source, group, "dense.png", 7, dense);
        add_observed_camera(source, group, "sparse.png", 8, sparse);
        add_observed_camera(source, group, "none.png", 9, {});

        auto chapter = capture_scene_graph(source, ScenePayloadBindings{});
        ASSERT_TRUE(chapter) << lfs::format_for_developer(chapter.error());
        EXPECT_LT(chapter->to_bytes().size(), 16u * 1024u);
        auto document = make_empty_document(fixed_uuid(19'310), 100);
        document->edit_scene_graph() = std::move(*chapter);
        ASSERT_TRUE(lfs::io::project::sync_sfm_observations(
            *document, lfs::io::project::capture_sfm_observation_cameras(source)));
        TemporaryDirectory temporary;
        const auto path = temporary.path / "observed.licht";
        (void)require_result(document->save(path, save_options(19'311, 200)));

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        const auto root = json_root(reopened->scene_graph().dom());
        std::map<std::string, std::uint64_t> counts;
        for (const auto& node : root["nodes"]) {
            if (node.value("type", "") == "camera")
                counts[node["name"]] = node["camera"].value("sfm_observations", std::uint64_t{0});
        }
        EXPECT_EQ(counts, (std::map<std::string, std::uint64_t>{{"dense.png", dense.size()}, {"none.png", 0}, {"sparse.png", 1}}));
        const auto* stored = reopened->find_sfm_observations();
        ASSERT_NE(stored, nullptr);
        const auto stored_uuid = stored->snapshot_uuid();

        Scene restored;
        ASSERT_TRUE(reopened->hydrate(restored));
        const auto camera_of = [&](const std::string& name) { return restored.getNode(name)->camera; };
        ASSERT_NE(camera_of("dense.png")->sfm_observation_source(), nullptr);
        EXPECT_EQ(camera_of("dense.png")->sfm_observation_count(), dense.size());
        EXPECT_EQ(camera_of("none.png")->sfm_observation_source(), nullptr);
        expect_sfm_observations_exact(dense, camera_of("dense.png")->sfm_observations());
        expect_sfm_observations_exact(sparse, camera_of("sparse.png")->sfm_observations());
        EXPECT_TRUE(camera_of("none.png")->sfm_observations().empty());

        ASSERT_TRUE(lfs::io::project::sync_sfm_observations(
            *reopened, lfs::io::project::capture_sfm_observation_cameras(restored)));
        reopened->edit_metrics();
        (void)require_result(reopened->save(path, save_options(19'312, 300)));
        auto resaved = require_result_ptr(ProjectDocument::open(path));
        ASSERT_NE(resaved->find_sfm_observations(), nullptr);
        EXPECT_EQ(resaved->find_sfm_observations()->snapshot_uuid(), stored_uuid);

        const auto copy = temporary.path / "copy.licht";
        (void)require_result(resaved->save_as(copy, save_options(19'313, 400)));
        auto copied = require_result_ptr(ProjectDocument::open(copy));
        Scene from_copy;
        ASSERT_TRUE(copied->hydrate(from_copy));
        expect_sfm_observations_exact(sparse, from_copy.getNode("sparse.png")->camera->sfm_observations());
    }

    // Catches a reader that requires the observation reference and so rejects projects written
    // before it existed, or that invents observations for them.
    TEST_F(SceneChapterAdapterGpuTest, CamerasWithoutStoredObservationsStillHydrate) {
        Scene source;
        const auto group = source.addCameraGroup("Training", source.addDataset("Dataset"), 1);
        add_observed_camera(source, group, "legacy.png", 8, {});
        auto chapter = capture_scene_graph(source, ScenePayloadBindings{});
        ASSERT_TRUE(chapter) << lfs::format_for_developer(chapter.error());
        auto document = make_empty_document(fixed_uuid(19'320), 100);
        document->edit_scene_graph() = std::move(*chapter);
        ASSERT_TRUE(lfs::io::project::sync_sfm_observations(
            *document, lfs::io::project::capture_sfm_observation_cameras(source)));
        EXPECT_EQ(document->find_sfm_observations(), nullptr);
        TemporaryDirectory temporary;
        const auto path = temporary.path / "legacy.licht";
        (void)require_result(document->save(path, save_options(19'321, 200)));

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        Scene restored;
        ASSERT_TRUE(reopened->hydrate(restored));
        EXPECT_TRUE(restored.getNode("legacy.png")->camera->sfm_observations().empty());
    }

    TEST_F(SceneChapterAdapterGpuTest,
           CameraVisibleTrainingEnabledAndHasImageRoundTripIndependently) {

        Scene source;
        const auto dataset = source.addDataset("Dataset");
        const auto group =
            source.addCameraGroup("Training", dataset, 3);
        ASSERT_NE(dataset, lfs::core::NULL_NODE);
        ASSERT_NE(group, lfs::core::NULL_NODE);

        auto disabled = make_adapter_test_camera("frame_0001.png", 1);
        auto missing = make_adapter_test_camera("frame_0002.png", 2);
        missing->set_has_image(false);
        auto hidden = make_adapter_test_camera("frame_0003.png", 3);

        const auto disabled_id =
            source.addCamera("frame_0001.png", group, disabled);
        const auto missing_id =
            source.addCamera("frame_0002.png", group, missing);
        const auto hidden_id =
            source.addCamera("frame_0003.png", group, hidden);
        ASSERT_NE(disabled_id, lfs::core::NULL_NODE);
        ASSERT_NE(missing_id, lfs::core::NULL_NODE);
        ASSERT_NE(hidden_id, lfs::core::NULL_NODE);

        source.setCameraTrainingEnabled(disabled_id, false);
        source.setNodeVisibility(hidden_id, false);

        auto chapter = capture_scene_graph(source, ScenePayloadBindings{});
        ASSERT_TRUE(chapter)
            << lfs::format_for_developer(chapter.error());
        auto captured_nodes = chapter->nodes();
        ASSERT_TRUE(captured_nodes)
            << lfs::format_for_developer(captured_nodes.error());
        const auto captured_disabled = std::ranges::find_if(
            *captured_nodes, [](const auto& node) {
                return node.name == "frame_0001.png";
            });
        const auto captured_missing = std::ranges::find_if(
            *captured_nodes, [](const auto& node) {
                return node.name == "frame_0002.png";
            });
        const auto captured_hidden = std::ranges::find_if(
            *captured_nodes, [](const auto& node) {
                return node.name == "frame_0003.png";
            });
        ASSERT_NE(captured_disabled, captured_nodes->end());
        ASSERT_NE(captured_missing, captured_nodes->end());
        ASSERT_NE(captured_hidden, captured_nodes->end());
        EXPECT_TRUE(captured_disabled->visible);
        EXPECT_FALSE(captured_disabled->training_enabled);
        ASSERT_TRUE(captured_disabled->camera);
        EXPECT_TRUE(captured_disabled->camera->has_image);
        EXPECT_TRUE(captured_missing->visible);
        EXPECT_TRUE(captured_missing->training_enabled);
        ASSERT_TRUE(captured_missing->camera);
        EXPECT_FALSE(captured_missing->camera->has_image);
        EXPECT_FALSE(captured_hidden->visible);
        EXPECT_TRUE(captured_hidden->training_enabled);
        ASSERT_TRUE(captured_hidden->camera);
        EXPECT_TRUE(captured_hidden->camera->has_image);

        Scene live;
        auto restored =
            hydrate_scene_graph(*chapter, live, ScenePayloadResolver{});
        ASSERT_TRUE(restored)
            << lfs::format_for_developer(restored.error());

        const auto* live_disabled = live.getNode("frame_0001.png");
        const auto* live_missing = live.getNode("frame_0002.png");
        const auto* live_hidden = live.getNode("frame_0003.png");
        ASSERT_NE(live_disabled, nullptr);
        ASSERT_NE(live_missing, nullptr);
        ASSERT_NE(live_hidden, nullptr);
        EXPECT_TRUE(live_disabled->visible.get());
        EXPECT_FALSE(live_disabled->training_enabled);
        ASSERT_NE(live_disabled->camera, nullptr);
        EXPECT_TRUE(live_disabled->camera->has_image());
        EXPECT_TRUE(live_missing->visible.get());
        EXPECT_TRUE(live_missing->training_enabled);
        ASSERT_NE(live_missing->camera, nullptr);
        EXPECT_FALSE(live_missing->camera->has_image());
        EXPECT_FALSE(live_hidden->visible.get());
        EXPECT_TRUE(live_hidden->training_enabled);
        ASSERT_NE(live_hidden->camera, nullptr);
        EXPECT_TRUE(live_hidden->camera->has_image());

        const auto active = live.getActiveCameras();
        ASSERT_EQ(active.size(), 2u);
        EXPECT_TRUE(std::ranges::none_of(active, [](const auto& camera) {
            return camera && camera->uid() == 1;
        }));
        EXPECT_TRUE(std::ranges::any_of(active, [](const auto& camera) {
            return camera && camera->uid() == 2;
        }));
        EXPECT_TRUE(std::ranges::any_of(active, [](const auto& camera) {
            return camera && camera->uid() == 3;
        }));
    }

    TEST_F(SceneChapterAdapterGpuTest, FileMaskReplacesMemoryMaskAndSurvivesTrainingDecodeAfterReopen) {
        lfs::io::CacheLoader::getInstance(false);
        lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
            return lfs::io::CacheLoader::getInstance().load_cached_image(p.path,
                                                                         {.resize_factor = p.resize_factor, .max_width = p.max_width, .cuda_stream = p.stream, .output_uint8 = p.output_uint8, .skip_blob_cache = p.skip_blob_cache, .mask_grayscale = p.mask_grayscale});
        });
        TemporaryDirectory temporary;
        const auto png_path = temporary.path / "source-mask.png";
        std::vector<std::uint8_t> pixels(64 * 64);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = i % 64 < 32 ? 0 : 255;
        ASSERT_TRUE(lfs::core::save_png(png_path, pixels.data(), 64, 64, 1, 8, 1));
        Scene source;
        const auto camera = make_adapter_test_camera("frame.png", 1);
        camera->set_image_dimensions(64, 64);
        camera->set_mask_tensor(Tensor::ones({64, 64}, Device::CPU));
        const auto asset = fixed_uuid(19511);
        camera->set_mask_path(png_path, asset);
        EXPECT_FALSE(camera->has_in_memory_mask());
        EXPECT_EQ(camera->mask_asset_uuid(), asset);
        source.addCamera("frame.png", source.addGroup("Cameras"), camera);
        auto document = make_empty_document(fixed_uuid(19510), 100);
        auto png = LazyChunkValue::from_owned(read_file_bytes(png_path), asset);
        ASSERT_TRUE(png);
        ASSERT_TRUE(document->set_dataset_source(asset, std::move(*png)));
        document->edit_scene_graph() = require_result(capture_scene_graph(source, {}));
        const auto path = temporary.path / "mask.licht";
        ASSERT_TRUE(document->save(path, save_options(19512, 200)));
        ASSERT_TRUE(lfs::core::native_fs::remove(png_path));
        auto reopened = require_result_ptr(ProjectDocument::open(path));
        Scene restored;
        ASSERT_TRUE(reopened->hydrate(restored));
        const auto& mask_camera = restored.getNode("frame.png")->camera;
        ASSERT_TRUE(mask_camera->has_mask());
        EXPECT_EQ(mask_camera->mask_asset_uuid(), asset);
        EXPECT_NE(mask_camera->mask_path(), png_path);
        const auto decoded = mask_camera->load_and_get_mask(-1, 0, false, 0.5f, true, false).cpu().to_vector_uint8();
        ASSERT_EQ(decoded.size(), pixels.size());
        for (size_t i = 0; i < pixels.size(); ++i)
            ASSERT_EQ(decoded[i], pixels[i] ? 1 : 0) << i;
        auto shell = reopened->stage_shell(restored);
        ASSERT_TRUE(shell);
        EXPECT_EQ((*shell)->getNode("frame.png")->camera->mask_asset_uuid(), asset);
    }

    TEST_F(SceneChapterAdapterGpuTest, PreparedCameraRoundTripPreservesSourceCalibration) {

        auto source = std::make_unique<Scene>();
        const auto dataset = source->addDataset("Dataset");
        const auto group = source->addCameraGroup("Training", dataset, 2);
        ASSERT_NE(dataset, lfs::core::NULL_NODE);
        ASSERT_NE(group, lfs::core::NULL_NODE);
        auto prepared = make_adapter_test_camera("prepared.png", 1, true);
        auto unprepared = make_adapter_test_camera("unprepared.png", 2, true);
        ASSERT_NE(source->addCamera("prepared.png", group, prepared), lfs::core::NULL_NODE);
        ASSERT_NE(source->addCamera("unprepared.png", group, unprepared), lfs::core::NULL_NODE);

        prepared->prepare_undistortion();
        const auto destination = prepared->undistort_params();
        ASSERT_EQ(destination.dst_width, 84);
        ASSERT_EQ(destination.dst_height, 84);
        EXPECT_FLOAT_EQ(destination.dst_fx, 100.0f);
        EXPECT_FLOAT_EQ(destination.dst_fy, 100.0f);
        EXPECT_FLOAT_EQ(destination.dst_cx, 42.0f);
        EXPECT_FLOAT_EQ(destination.dst_cy, 42.0f);
        prepared->set_image_dimensions(destination.dst_width, destination.dst_height);

        const auto expect_destination = [&](const lfs::core::Camera& camera) {
            EXPECT_TRUE(camera.is_undistort_precomputed());
            EXPECT_TRUE(camera.is_undistort_prepared());
            EXPECT_FLOAT_EQ(camera.focal_x(), destination.dst_fx);
            EXPECT_FLOAT_EQ(camera.focal_y(), destination.dst_fy);
            EXPECT_FLOAT_EQ(camera.center_x(), destination.dst_cx);
            EXPECT_FLOAT_EQ(camera.center_y(), destination.dst_cy);
            EXPECT_EQ(camera.camera_width(), destination.dst_width);
            EXPECT_EQ(camera.camera_height(), destination.dst_height);
        };

        for (int cycle = 0; cycle < 2; ++cycle) {
            SCOPED_TRACE(cycle);
            auto chapter = capture_scene_graph(*source, ScenePayloadBindings{});
            ASSERT_TRUE(chapter) << lfs::format_for_developer(chapter.error());
            auto nodes = chapter->nodes();
            ASSERT_TRUE(nodes) << lfs::format_for_developer(nodes.error());
            size_t camera_count = 0;
            for (const auto& node : *nodes) {
                if (!node.camera) {
                    continue;
                }
                ++camera_count;
                const auto& record = *node.camera;
                // Both the prepared camera and the unprepared control store source calibration.
                EXPECT_FLOAT_EQ(record.focal_x, 100.0f);
                EXPECT_FLOAT_EQ(record.focal_y, 100.0f);
                EXPECT_FLOAT_EQ(record.center_x, 50.0f);
                EXPECT_FLOAT_EQ(record.center_y, 50.0f);
                EXPECT_EQ(record.camera_width, 100);
                EXPECT_EQ(record.camera_height, 100);
                EXPECT_EQ(record.radial_distortion, std::vector<float>{0.5f});
                EXPECT_TRUE(record.tangential_distortion.empty());
                EXPECT_EQ(record.camera_model_type,
                          static_cast<std::int32_t>(lfs::core::CameraModelType::PINHOLE));
                EXPECT_EQ(record.image_width, node.name == "prepared.png" ? 84 : 100);
                EXPECT_EQ(record.image_height, node.name == "prepared.png" ? 84 : 100);
            }
            ASSERT_EQ(camera_count, 2u);
            expect_destination(*prepared);
            EXPECT_EQ(prepared->image_width(), 84);
            EXPECT_EQ(prepared->image_height(), 84);
            EXPECT_TRUE(prepared->has_distortion());
            EXPECT_FALSE(unprepared->is_undistort_prepared());
            EXPECT_FLOAT_EQ(unprepared->center_x(), 50.0f);
            EXPECT_EQ(unprepared->camera_width(), 100);

            const auto bytes = chapter->to_bytes();
            auto decoded = SceneGraphChapter::from_bytes(bytes);
            ASSERT_TRUE(decoded) << lfs::format_for_developer(decoded.error());
            auto restored = std::make_unique<Scene>();
            auto hydrated = hydrate_scene_graph(*decoded, *restored, ScenePayloadResolver{});
            ASSERT_TRUE(hydrated) << lfs::format_for_developer(hydrated.error());
            for (const auto* name : {"prepared.png", "unprepared.png"}) {
                const auto* node = restored->getNode(name);
                ASSERT_NE(node, nullptr);
                ASSERT_NE(node->camera, nullptr);
                const auto& camera = *node->camera;
                EXPECT_TRUE(camera.has_distortion());
                EXPECT_TRUE(camera.is_undistort_precomputed());
                if (node->name == "prepared.png") {
                    expect_destination(camera);
                } else {
                    EXPECT_FALSE(camera.is_undistort_prepared());
                    EXPECT_FLOAT_EQ(camera.focal_x(), 100.0f);
                    EXPECT_FLOAT_EQ(camera.focal_y(), 100.0f);
                    EXPECT_FLOAT_EQ(camera.center_x(), 50.0f);
                    EXPECT_FLOAT_EQ(camera.center_y(), 50.0f);
                    EXPECT_EQ(camera.camera_width(), 100);
                    EXPECT_EQ(camera.camera_height(), 100);
                }
                EXPECT_FLOAT_EQ(camera.undistort_params().src_fx, destination.src_fx);
                EXPECT_FLOAT_EQ(camera.undistort_params().src_fy, destination.src_fy);
                EXPECT_FLOAT_EQ(camera.undistort_params().src_cx, destination.src_cx);
                EXPECT_FLOAT_EQ(camera.undistort_params().src_cy, destination.src_cy);
                EXPECT_EQ(camera.undistort_params().src_width, destination.src_width);
                EXPECT_EQ(camera.undistort_params().src_height, destination.src_height);
            }
            // Legacy records have no saved state and still recover from source calibration.
            auto legacy_json = lfs::io::JsonChapterDom::Json::parse(chapter->dom().dump());
            for (auto& node : legacy_json["nodes"]) {
                if (node.contains("camera")) {
                    node["camera"].erase("undistortion");
                }
            }
            auto legacy_chapter = SceneGraphChapter::parse(legacy_json.dump());
            ASSERT_TRUE(legacy_chapter)
                << lfs::format_for_developer(legacy_chapter.error());
            Scene legacy_restored;
            auto legacy_hydrated =
                hydrate_scene_graph(*legacy_chapter, legacy_restored, ScenePayloadResolver{});
            ASSERT_TRUE(legacy_hydrated)
                << lfs::format_for_developer(legacy_hydrated.error());
            for (const auto* name : {"prepared.png", "unprepared.png"}) {
                const auto* node = legacy_restored.getNode(name);
                ASSERT_NE(node, nullptr);
                ASSERT_NE(node->camera, nullptr);
                EXPECT_TRUE(node->camera->is_undistort_precomputed());
                EXPECT_FALSE(node->camera->is_undistort_prepared());
                EXPECT_FLOAT_EQ(node->camera->center_x(), 50.0f);
                EXPECT_EQ(node->camera->camera_width(), 100);
                node->camera->prepare_undistortion();
                expect_destination(*node->camera);
            }

            prepared = restored->getNode("prepared.png")->camera;
            unprepared = restored->getNode("unprepared.png")->camera;
            prepared->prepare_undistortion();
            expect_destination(*prepared);
            source = std::move(restored);
        }
    }

    TEST(ProjectDocumentTest,
         SaveReportReusesRefreshedSourceReader) {
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "save-report-reader.licht";
        auto document =
            make_empty_document(fixed_uuid(911), 100);
        const auto report = require_result(
            document->save(path, save_options(911, 200)));
        ASSERT_NE(document->source_reader(), nullptr);
        ASSERT_TRUE(document->source_commit_uuid());
        EXPECT_EQ(
            *document->source_commit_uuid(),
            report.commit_uuid);
        EXPECT_EQ(
            document->generation(),
            report.generation);
        EXPECT_EQ(
            document->source_reader()->commit().generation,
            report.generation);
        EXPECT_EQ(
            document->source_reader()->commit().snapshot_uuid,
            report.snapshot_uuid);
    }

    TEST(ProjectDocumentTest,
         LegacyGuiWindowIsDiscardedWithoutDirtyingAndRemovedOnSave) {
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "legacy-gui-window.licht";
        auto document =
            make_empty_document(fixed_uuid(912), 100);
        require_status(document->edit_view().dom().set(
            "tools.active_tool_id",
            std::string{"builtin.select"}));
        (void)require_result(
            document->save(path, save_options(1912, 200)));
        inject_legacy_gui_window(path, 1913, 300);

        auto reopened = require_result_ptr(
            ProjectDocument::open(path));
        EXPECT_FALSE(reopened->dirty());
        EXPECT_TRUE(reopened->dirty_chapters().empty());
        const auto loaded_tool =
            reopened->view().dom().get<std::string>(
                "tools.active_tool_id");
        ASSERT_TRUE(loaded_tool.has_value());
        EXPECT_EQ(*loaded_tool, "builtin.select");
        const auto sanitized_gui =
            json_root(reopened->gui_layout().dom());
        EXPECT_FALSE(
            sanitized_gui["layouts"][0]["areas"][0]
                         ["spaces"][0]["opaque_payload"]
                             .contains("window"));

        (void)require_result(
            reopened->save(path, save_options(1914, 400)));
        auto reader = require_result(
            ProjectReader::open(path));
        const auto* gui_row = reader.find(
            FOURCC_GUIL, reader.superblock().project_uuid);
        ASSERT_NE(gui_row, nullptr);
        auto raw_gui = require_result(
            reader.read_chunk(*gui_row));
        auto raw_gui_dom = require_result(lfs::io::JsonChapterDom::from_bytes(raw_gui));
        const auto persisted_gui = json_root(raw_gui_dom);
        EXPECT_FALSE(
            persisted_gui["layouts"][0]["areas"][0]
                         ["spaces"][0]["opaque_payload"]
                             .contains("window"));

        auto saved_again = require_result_ptr(
            ProjectDocument::open(path));
        const auto saved_tool =
            saved_again->view().dom().get<std::string>(
                "tools.active_tool_id");
        ASSERT_TRUE(saved_tool.has_value());
        EXPECT_EQ(*saved_tool, "builtin.select");
    }

    TEST(ProjectDocumentTest,
         LegacyGuiWindowNormalizationSurvivesSaveAsRebind) {
        TemporaryDirectory temporary;
        const auto source =
            temporary.path / "legacy-gui-window-source.licht";
        const auto destination =
            temporary.path / "legacy-gui-window-save-as.licht";
        auto document =
            make_empty_document(fixed_uuid(913), 100);
        require_status(document->edit_view().dom().set(
            "tools.active_tool_id",
            std::string{"builtin.select"}));
        (void)require_result(
            document->save(source, save_options(1915, 200)));
        inject_legacy_gui_window(source, 1916, 300);

        auto reopened = require_result_ptr(
            ProjectDocument::open(source));
        EXPECT_FALSE(reopened->dirty());
        EXPECT_TRUE(reopened->dirty_chapters().empty());

        auto saved = reopened->save_as(
            destination, save_options(1917, 400));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        ASSERT_TRUE(reopened->source_path().has_value());
        EXPECT_EQ(
            *reopened->source_path(),
            std::filesystem::absolute(destination)
                .lexically_normal());

        auto saved_as = require_result_ptr(
            ProjectDocument::open(destination));
        EXPECT_FALSE(saved_as->dirty());
        EXPECT_TRUE(saved_as->dirty_chapters().empty());
        const auto saved_tool =
            saved_as->view().dom().get<std::string>(
                "tools.active_tool_id");
        ASSERT_TRUE(saved_tool.has_value());
        EXPECT_EQ(*saved_tool, "builtin.select");
        const auto persisted_gui =
            json_root(saved_as->gui_layout().dom());
        EXPECT_FALSE(
            persisted_gui["layouts"][0]["areas"][0]
                         ["spaces"][0]["opaque_payload"]
                             .contains("window"));
    }

    TEST(ProjectDocumentTest,
         InvalidPendingParametersRefuseHydrationBeforeSceneMutation) {
        auto document = make_empty_document(fixed_uuid(910), 100);
        require_status(document->edit_parameters().dom().set(
            "active_strategy", std::string{"not-a-strategy"}));

        Scene live;
        ASSERT_NE(live.addGroup("Existing"), lfs::core::NULL_NODE);
        auto restored = document->hydrate(live);
        ASSERT_FALSE(restored);
        EXPECT_EQ(restored.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(live.getNodeCount(), 1u);
        EXPECT_NE(live.getNode("Existing"), nullptr);
    }

    TEST(ProjectDocumentTest,
         SelectionReferencingMissingSceneNodeRefusesHydration) {
        auto document = make_empty_document(fixed_uuid(920), 100);
        require_status(document->edit_selection().set_selected_node_uuids(
            {fixed_uuid(921)}));

        Scene live;
        ASSERT_NE(live.addGroup("Existing"), lfs::core::NULL_NODE);
        const auto before = witness_scene(live);
        auto staged = document->stage_hydration(live);
        ASSERT_FALSE(staged);
        EXPECT_EQ(staged.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(witness_scene(live), before);
    }

    TEST(ProjectDocumentTest,
         SelectedGeneratedKeyframeNodesDoNotSurviveSaveAndReopen) {
        Scene source;
        const auto group_id = source.addGroup("Persistent group");
        const auto keyframe_group_id =
            source.addKeyframeGroup("Generated keyframes");
        const auto keyframe_id = source.addKeyframe(
            "Generated keyframe", keyframe_group_id,
            std::make_unique<lfs::core::KeyframeData>());
        ASSERT_NE(group_id, lfs::core::NULL_NODE);
        ASSERT_NE(keyframe_group_id, lfs::core::NULL_NODE);
        ASSERT_NE(keyframe_id, lfs::core::NULL_NODE);

        const auto group_uuid = source.getNodeUuid(group_id);
        const auto keyframe_group_uuid =
            source.getNodeUuid(keyframe_group_id);
        const auto keyframe_uuid = source.getNodeUuid(keyframe_id);
        auto scene_chapter =
            capture_scene_graph(source, ScenePayloadBindings{});
        ASSERT_TRUE(scene_chapter)
            << lfs::format_for_developer(scene_chapter.error());
        const std::array selected{
            group_uuid, keyframe_group_uuid, keyframe_uuid};
        auto selection_chapter =
            capture_selection_chapter(source, selected);
        ASSERT_TRUE(selection_chapter)
            << lfs::format_for_developer(selection_chapter.error());
        EXPECT_EQ(selection_chapter->selected_node_uuids(),
                  (std::vector<Uuid>{group_uuid}));

        auto document = make_empty_document(fixed_uuid(923), 100);
        document->edit_scene_graph() = std::move(*scene_chapter);
        document->edit_selection() = std::move(*selection_chapter);
        TemporaryDirectory temporary;
        const auto path = temporary.path / "keyframe-selection.licht";
        (void)require_result(document->save(path, save_options(923, 200)));

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_EQ(reopened->selection().selected_node_uuids(),
                  (std::vector<Uuid>{group_uuid}));
        Scene restored;
        auto report = reopened->hydrate(restored);
        ASSERT_TRUE(report)
            << lfs::format_for_developer(report.error());
        EXPECT_EQ(report->selection.selected_node_uuids,
                  (std::vector<Uuid>{group_uuid}));
        EXPECT_NE(restored.getNodeByUuid(group_uuid), nullptr);
        EXPECT_EQ(restored.getNodeByUuid(keyframe_group_uuid), nullptr);
        EXPECT_EQ(restored.getNodeByUuid(keyframe_uuid), nullptr);
    }

    TEST(ProjectDocumentTest,
         TruncatedStandalonePpispRefusesHydrationBeforeSceneMutation) {
        const auto payload_uuid = fixed_uuid(925);
        auto document = make_empty_document(fixed_uuid(924), 100);
        auto bytes = std::make_shared<const std::vector<std::byte>>(
            std::vector<std::byte>{std::byte{0x50}, std::byte{0x50}});
        auto payload = LazyChunkValue::from_owned(bytes, payload_uuid);
        ASSERT_TRUE(payload)
            << lfs::format_for_developer(payload.error());
        require_status(document->set_ppisp(
            payload_uuid, std::move(*payload)));

        Scene live;
        ASSERT_NE(live.addGroup("Existing"), lfs::core::NULL_NODE);
        const auto before = witness_scene(live);
        auto staged = document->stage_hydration(live);
        ASSERT_FALSE(staged);
        EXPECT_EQ(staged.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(witness_scene(live), before);
    }

    class ProjectDocumentCudaTest : public lfs::test::CudaBackendTest {};

    TEST_F(ProjectDocumentCudaTest,
           CheckpointWindowPastStoredPayloadRefusesHydrationBeforeSceneMutation) {
        const auto training_uuid = fixed_uuid(926);
        const auto checkpoint_uuid = fixed_uuid(927);
        auto model = make_splat(2);
        lfs::training::MCMC strategy(*model);
        lfs::core::param::TrainingParameters parameters;
        parameters.optimization =
            lfs::core::param::OptimizationParameters::mcmc_defaults();
        parameters.optimization.sh_degree = 0;
        parameters.optimization.max_cap = 2;
        strategy.initialize(parameters.optimization);

        std::ostringstream stream(std::ios::binary | std::ios::out);
        auto serialized = lfs::training::serialize_checkpoint(
            stream, 11, strategy, parameters, nullptr, nullptr, nullptr);
        ASSERT_TRUE(serialized)
            << lfs::format_for_developer(serialized.error());
        const auto encoded = stream.str();
        ASSERT_GT(encoded.size(), 32u);
        std::vector<std::byte> truncated(encoded.size() - 1);
        std::memcpy(truncated.data(), encoded.data(), truncated.size());

        auto document = make_empty_document(fixed_uuid(928), 100);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload = PayloadBinding{
                    .fourcc = "CKPT",
                    .instance_uuid = checkpoint_uuid,
                    .source_kind = "training",
                },
            }));
        require_status(document->edit_scene_graph().set_training_model_uuid(
            training_uuid));
        auto payload = LazyChunkValue::from_owned(
            std::move(truncated), checkpoint_uuid);
        ASSERT_TRUE(payload)
            << lfs::format_for_developer(payload.error());
        require_status(document->set_checkpoint(
            checkpoint_uuid, std::move(*payload)));

        Scene live;
        ASSERT_NE(live.addGroup("Existing"), lfs::core::NULL_NODE);
        const auto before = witness_scene(live);
        auto staged = document->stage_hydration(live);
        ASSERT_FALSE(staged);
        EXPECT_EQ(staged.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(witness_scene(live), before);
    }

    TEST(ProjectDocumentTest,
         PhaseAFailureInjectionLeavesEveryLiveSceneByteUntouched) {
        TemporaryDirectory temporary;
        const fs::path path =
            temporary.path / "phase-a-fixture.licht";
        Scene collision_scene;
        write_phase_a_fixture(path, &collision_scene);

        enum class Injection {
            Proj,
            Refs,
            Prms,
            Scng,
            Splt,
            Pcld,
            Mesh,
            SelmMismatch,
            MissingPayload,
        };
        const std::array injections{
            std::pair{Injection::Proj, "hostile PROJ"},
            std::pair{Injection::Refs, "hostile REFS"},
            std::pair{Injection::Prms, "hostile PRMS"},
            std::pair{Injection::Scng, "hostile SCNG"},
            std::pair{Injection::Splt, "hostile SPLT"},
            std::pair{Injection::Pcld, "hostile PCLD"},
            std::pair{Injection::Mesh, "hostile MESH"},
            std::pair{Injection::SelmMismatch,
                      "SELM topology mismatch"},
            std::pair{Injection::MissingPayload,
                      "missing embedded payload"},
        };
        const Uuid root_uuid = fixed_uuid(951);
        const Uuid splat_uuid = fixed_uuid(952);
        const Uuid point_uuid = fixed_uuid(953);
        const Uuid mesh_uuid = fixed_uuid(954);
        const Uuid reference_uuid = fixed_uuid(955);

        for (const auto& [injection, name] :
             injections) {
            SCOPED_TRACE(name);
            auto document = require_result_ptr(ProjectDocument::open(path));
            switch (injection) {
            case Injection::Proj:
                require_status(
                    document->edit_project().dom().set_json(
                        "georeference.world_origin",
                        lfs::io::JsonChapterDom::Json::
                            array({1.0, 2.0})));
                break;
            case Injection::Refs: {
                auto row =
                    document->edit_references()
                        .dom()
                        .array_find(
                            "references",
                            reference_uuid.to_string());
                ASSERT_TRUE(row);
                require_status(row->set(
                    "fingerprint.size",
                    std::string{"not-a-size"}));
                break;
            }
            case Injection::Prms:
                require_status(
                    document->edit_parameters().dom().set(
                        "active_strategy",
                        std::string{"hostile"}));
                break;
            case Injection::Scng: {
                auto row =
                    document->edit_scene_graph()
                        .dom()
                        .array_find(
                            "nodes",
                            root_uuid.to_string());
                ASSERT_TRUE(row);
                require_status(row->set(
                    "type",
                    std::string{"hostile-node"}));
                break;
            }
            case Injection::Splt: {
                auto* payload =
                    document->edit_splat(splat_uuid);
                ASSERT_NE(payload, nullptr);
                *payload = SplatChapterPayload{};
                break;
            }
            case Injection::Pcld: {
                auto* payload =
                    document->edit_point_cloud(point_uuid);
                ASSERT_NE(payload, nullptr);
                payload->point_cloud().reset();
                break;
            }
            case Injection::Mesh: {
                auto* payload =
                    document->edit_mesh(mesh_uuid);
                ASSERT_NE(payload, nullptr);
                payload->mesh().reset();
                break;
            }
            case Injection::SelmMismatch:
                require_status(
                    document->edit_selection().upsert_slice(
                        SelectionMaskSlice{
                            .node_uuid = point_uuid,
                            .domain =
                                lfs::core::
                                    SelectionDomain::
                                        PointCloud,
                            .mask = {4},
                        }));
                break;
            case Injection::MissingPayload:
                EXPECT_TRUE(
                    document->remove_point_cloud(point_uuid));
                break;
            }

            Scene live;
            const auto live_root =
                live.restoreNodeWithUuid(
                    Scene::RestoreNodeDesc{
                        .uuid = fixed_uuid(970),
                        .type = NodeType::GROUP,
                        .name = "Live sentinel",
                    });
            ASSERT_NE(live_root, lfs::core::NULL_NODE);
            const Uuid live_point_uuid = fixed_uuid(971);
            ASSERT_NE(
                live.restoreNodeWithUuid(
                    Scene::RestoreNodeDesc{
                        .uuid = live_point_uuid,
                        .type = NodeType::POINTCLOUD,
                        .name = "Live points",
                        .parent = live_root,
                        .point_cloud =
                            make_point_cloud(3),
                    }),
                lfs::core::NULL_NODE);
            const auto live_group =
                live.addSelectionGroup(
                    "Live selection",
                    {0.8f, 0.4f, 0.2f});
            live.setActiveSelectionGroup(live_group);
            live.applyPerNodeSelectionSlices(
                lfs::core::SelectionDomain::PointCloud,
                {{live_point_uuid,
                  selection_tensor(
                      {live_group, 0, live_group})}});
            live.updateSelectionGroupCounts();

            const auto before = witness_scene(live);
            auto staged =
                document->stage_hydration(live);
            ASSERT_FALSE(staged);
            EXPECT_TRUE(witness_scene(live) == before);
        }
        auto document = require_result(ProjectDocument::open(path));
        const auto baseline = read_file_bytes(path);
        {
            const PayloadCapGuard cap(1);
            auto limited = ProjectDocument::open(path);
            ASSERT_FALSE(limited);
            EXPECT_EQ(limited.error().code(), lfs::ErrorCode::ResourceExhausted);
        }
        const auto volume = collision_scene.getNode("0")->collision;
        const auto bytes = encodeCollision(*volume);
        collision_test::expectError([&] { decodeCollision(std::span(bytes).first(bytes.size() - 1)); }, "collision.data_invalid");
        lfs::core::CollisionVolume padded{.dimensions = {1, 3, 3}, .edge = 4, .occupied_count = 4, .words = {lfs::core::CollisionVolume::brick_tag | 1, 0x00110011, 0}};
        ASSERT_NO_THROW(padded.validate());
        padded.words[1] |= 2;
        collision_test::expectError([&] { padded.validate(); }, "collision.data_invalid");
        auto invalid = std::make_shared<lfs::core::CollisionVolume>(*volume);
        invalid->words.front() = 0xffffffff;
        const auto rejected = document.set_collision(collision_scene.getNode("0")->uuid, invalid);
        ASSERT_FALSE(rejected);
        EXPECT_EQ(lfs::core::collisionErrorField(rejected.error(), "message_key"), "collision.data_invalid");
        EXPECT_NE(rejected.error().detail().find("Invalid collision"), std::string_view::npos);
        fs::create_directory(temporary.path / "directory");
        EXPECT_FALSE(document.save(temporary.path / "directory"));
        EXPECT_EQ(read_file_bytes(path), baseline);
        for (const bool erase : {false, true}) {
            auto reader = require_result(ProjectReader::open(path));
            auto writer = require_result(ProjectWriter::append(path));
            require_status(writer.plan_commit());
            auto corrupt = bytes;
            corrupt[0] = std::byte{0};
            require_status(writer.preflight(corrupt.size()));
            for (const auto& row : reader.chunks()) {
                if (!row.is_live())
                    continue;
                if (row.key.fourcc == FOURCC_COLV)
                    require_status(erase ? writer.erase(row.key) : writer.write_chunk(row.key, corrupt));
                else
                    require_status(writer.reuse_if_clean(require_result(reader.make_clean_proof(row, 1)), 1));
            }
            require_status(writer.commit());
            auto failed = ProjectDocument::open(path);
            ASSERT_FALSE(failed);
            EXPECT_EQ(failed.error().code(), lfs::ErrorCode::DataLoss);
        }
        Scene unchanged;
        const auto retained = unchanged.addGroup("Retained");
        const std::array omitted{fixed_uuid(951), fixed_uuid(952), fixed_uuid(953), fixed_uuid(954)};
        EXPECT_FALSE(hydrate_scene_graph(require_result(capture_scene_graph(collision_scene, {}, omitted)), unchanged, {}));
        EXPECT_EQ(unchanged.getNodes().size(), 1);
        EXPECT_NE(unchanged.getNodeById(retained), nullptr);
    }

    TEST(ProjectDocumentTest,
         ShellRestoredProjectHydratesWithNonGeometryNodeSelected) {
        Scene source;
        const auto group = source.addGroup("Empty group");
        ASSERT_NE(group, lfs::core::NULL_NODE);
        const auto group_uuid = source.getNodeUuid(group);
        const auto point_uuid = fixed_uuid(949);
        auto points = make_point_cloud(2);
        ASSERT_NE(source.restoreNodeWithUuid(Scene::RestoreNodeDesc{
                      .uuid = point_uuid,
                      .type = NodeType::POINTCLOUD,
                      .name = "Points",
                      .point_cloud = points,
                  }),
                  lfs::core::NULL_NODE);
        const ScenePayloadBindings bindings{
            {point_uuid, PayloadBinding{
                             .fourcc = "PCLD",
                             .instance_uuid = point_uuid,
                             .source_kind = "ply",
                         }}};
        const auto make_document = [&] {
            auto document = make_empty_document(fixed_uuid(948), 100);
            document->edit_scene_graph() =
                require_result(capture_scene_graph(source, bindings));
            require_status(document->set_point_cloud(
                point_uuid, PointCloudPayload(points)));
            require_status(document->edit_project().upsert_embed_decision(
                EmbedDecision{
                    .uuid = point_uuid,
                    .node_uuid = point_uuid,
                    .payload_fourcc = "PCLD",
                    .decision = "embedded",
                    .reason = "selection regression",
                }));
            require_status(document->edit_project().upsert_embedded_payload_provenance(
                provenance(point_uuid, "PCLD", "assets/points.ply", 39)));
            return document;
        };

        TemporaryDirectory temporary;
        for (const auto& selected_uuid : {point_uuid, group_uuid}) {
            SCOPED_TRACE(selected_uuid == point_uuid ? "point cloud selected" : "empty group selected");
            const auto path = temporary.path / (selected_uuid.to_string() + ".licht");
            auto document = make_document();
            require_status(document->edit_selection().set_selected_node_uuids(
                {selected_uuid}));
            const auto saved = document->save(path, save_options(948, 200));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
            auto reopened = require_result_ptr(ProjectDocument::open(
                path, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
            Scene live;
            auto shell = reopened->stage_shell(live);
            ASSERT_TRUE(shell) << lfs::format_for_developer(shell.error());
            live.commitRestoreStage(std::move(*shell));
            ASSERT_NE(live.getNodeByUuid(group_uuid), nullptr);
            auto staged = reopened->stage_hydration(live);
            ASSERT_TRUE(staged) << lfs::format_for_developer(staged.error());
            EXPECT_EQ(staged->report().selection.selected_node_uuids,
                      (std::vector<Uuid>{selected_uuid}));
            const auto report = ProjectDocument::commit_partial_hydration(
                live, std::move(*staged), true);
            EXPECT_EQ(report.hydrated_payload_units, 1u);
            EXPECT_EQ(report.invalidated_payload_units, 0u);
            EXPECT_TRUE(report.selection_installed);
            EXPECT_NE(live.getNodeByUuid(group_uuid), nullptr);
            const auto* point = live.getNodeByUuid(point_uuid);
            ASSERT_NE(point, nullptr);
            ASSERT_NE(point->point_cloud, nullptr);
            EXPECT_EQ(point->point_cloud->size(), 2u);
        }
    }

    TEST(ProjectDocumentTest, EmptySelectionChapterRestoresDefaultGroupWithoutDirty) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "empty-selection.licht";
        auto created = make_empty_document(fixed_uuid(156001), 100);
        const auto saved = created->save(path, save_options(156001, 200));
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_FALSE(reopened->dirty());
        auto reader = require_result(ProjectReader::open(path));
        const auto* row = reader.find(FOURCC_SELM, reopened->project_uuid());
        ASSERT_NE(row, nullptr);
        auto decoded = require_result(decode_selection_chapter(
            require_result(reader.read_chunk(*row))));
        EXPECT_TRUE(decoded.groups().empty());
        EXPECT_EQ(decoded.active_group_id(), 0);

        Scene live;
        auto shell = reopened->stage_shell(live);
        ASSERT_TRUE(shell) << lfs::format_for_developer(shell.error());
        live.commitRestoreStage(std::move(*shell));
        const Scene fresh;
        ASSERT_EQ(live.getSelectionGroups().size(), fresh.getSelectionGroups().size());
        ASSERT_FALSE(live.getSelectionGroups().empty());
        EXPECT_EQ(live.getActiveSelectionGroup(), fresh.getActiveSelectionGroup());
        EXPECT_EQ(live.getSelectionGroups().front().id, fresh.getSelectionGroups().front().id);
        EXPECT_EQ(live.getSelectionGroups().front().name, fresh.getSelectionGroups().front().name);
        EXPECT_FLOAT_EQ(live.getSelectionGroups().front().color.x, fresh.getSelectionGroups().front().color.x);
        EXPECT_FLOAT_EQ(live.getSelectionGroups().front().color.y, fresh.getSelectionGroups().front().color.y);
        EXPECT_FLOAT_EQ(live.getSelectionGroups().front().color.z, fresh.getSelectionGroups().front().color.z);
        EXPECT_FALSE(reopened->dirty());

        auto captured = require_result(capture_selection_chapter(live, {}));
        EXPECT_EQ(
            require_result(encode_selection_chapter(captured)),
            require_result(encode_selection_chapter(reopened->selection())));

        auto again = reopened->save(path, save_options(156002, 300));
        ASSERT_TRUE(again) << lfs::format_for_developer(again.error());
        EXPECT_EQ(again->rewritten_chunks, 1u);
        EXPECT_FALSE(reopened->dirty());
    }

    TEST(ProjectDocumentTest,
         DeferredShellExposesUnloadedUnitsAndCommitsHydrationPerNodeUuid) {
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "partial-hydration.licht";
        write_phase_a_fixture(path);

        auto document = require_result_ptr(ProjectDocument::open(
            path,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        ASSERT_EQ(document->payload_states().size(), 3u);
        EXPECT_TRUE(std::ranges::all_of(
            document->payload_states(),
            [](const auto& state) {
                return !state.loaded;
            }));

        Scene live;
        auto shell = document->stage_shell(live);
        ASSERT_TRUE(shell)
            << lfs::format_for_developer(
                   shell.error());
        live.commitRestoreStage(std::move(*shell));
        ASSERT_EQ(live.getSelectionGroups().size(), 1u);
        EXPECT_EQ(live.getSelectionGroups().front().id, 4u);
        EXPECT_EQ(
            live.getSelectionGroups().front().name,
            "Fixture");
        EXPECT_EQ(live.getActiveSelectionGroup(), 4u);
        EXPECT_EQ(live.getSelectionMask(), nullptr);
        for (const auto uuid :
             {fixed_uuid(952), fixed_uuid(953),
              fixed_uuid(954)}) {
            const auto* node =
                live.getNodeByUuid(uuid);
            ASSERT_NE(node, nullptr);
            EXPECT_EQ(
                node->payload_hydration,
                lfs::core::
                    PayloadHydrationState::
                        Unloaded);
        }

        auto staged =
            document->stage_hydration(live);
        ASSERT_TRUE(staged)
            << lfs::format_for_developer(
                   staged.error());

        glm::mat4 edited_transform{1.0f};
        edited_transform[3] =
            glm::vec4(7.0f, 8.0f, 9.0f, 1.0f);
        live.setNodeTransform(
            live.getNodeIdByUuid(fixed_uuid(952)),
            edited_transform);
        live.removeNodeById(
            live.getNodeIdByUuid(fixed_uuid(953)));

        const auto report =
            ProjectDocument::commit_partial_hydration(
                live, std::move(*staged), true);
        EXPECT_EQ(report.hydrated_payload_units, 2u);
        EXPECT_EQ(report.invalidated_payload_units, 1u);
        EXPECT_FALSE(report.selection_installed);
        EXPECT_EQ(
            live.getNodeIdByUuid(fixed_uuid(953)),
            lfs::core::NULL_NODE);

        const auto* splat =
            live.getNodeByUuid(fixed_uuid(952));
        ASSERT_NE(splat, nullptr);
        ASSERT_NE(splat->model, nullptr);
        EXPECT_EQ(splat->model->size(), 3);
        EXPECT_EQ(
            splat->payload_hydration,
            lfs::core::PayloadHydrationState::Loaded);
        EXPECT_EQ(
            splat->local_transform.get(),
            edited_transform);

        const auto* mesh =
            live.getNodeByUuid(fixed_uuid(954));
        ASSERT_NE(mesh, nullptr);
        ASSERT_NE(mesh->mesh, nullptr);
        EXPECT_EQ(
            mesh->payload_hydration,
            lfs::core::PayloadHydrationState::Loaded);
    }

    TEST(ProjectDocumentTest,
         SaveBeforeHydrationCarriesEveryUnloadedPayloadSpanForward) {
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "partial-save.licht";
        write_phase_a_fixture(path);

        auto first_reader =
            ProjectReader::open(path);
        ASSERT_TRUE(first_reader)
            << lfs::format_for_developer(
                   first_reader.error());
        const std::array payload_keys{
            ChunkKey{FOURCC_SPLT, fixed_uuid(952)},
            ChunkKey{FOURCC_PCLD, fixed_uuid(953)},
            ChunkKey{FOURCC_MESH, fixed_uuid(954)},
        };
        std::array<ChunkInfo, 3> first_rows;
        std::array<std::vector<std::byte>, 3>
            first_payloads;
        for (std::size_t index = 0;
             index < payload_keys.size(); ++index) {
            const auto* row = first_reader->find(
                payload_keys[index].fourcc,
                payload_keys[index].instance_uuid);
            ASSERT_NE(row, nullptr);
            first_rows[index] = *row;
            auto bytes =
                first_reader->read_chunk(*row);
            ASSERT_TRUE(bytes);
            first_payloads[index] =
                std::move(*bytes);
        }

        auto document = require_result_ptr(ProjectDocument::open(
            path,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        document->edit_metrics()
            .accumulated_training_seconds = 1.0;
        auto saved =
            document->save(
                path, save_options(980, 300));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(
                   saved.error());
        EXPECT_EQ(saved->generation, 2u);

        auto second_reader =
            ProjectReader::open(path);
        ASSERT_TRUE(second_reader)
            << lfs::format_for_developer(
                   second_reader.error());
        for (std::size_t index = 0;
             index < payload_keys.size(); ++index) {
            const auto* row = second_reader->find(
                payload_keys[index].fourcc,
                payload_keys[index].instance_uuid);
            ASSERT_NE(row, nullptr);
            EXPECT_EQ(
                row->header_offset,
                first_rows[index].header_offset);
            EXPECT_EQ(row->source_generation, 1u);
            auto bytes =
                second_reader->read_chunk(*row);
            ASSERT_TRUE(bytes);
            EXPECT_EQ(*bytes, first_payloads[index]);
        }
    }

    TEST(ProjectDocumentTest,
         ExplicitPreviewRegeneratesWhileAutomaticSaveCarriesItForward) {
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "preview-policy.licht";
        auto document = make_empty_document(fixed_uuid(990), 100);
        const auto preview = one_pixel_png();
        auto first_options =
            save_options(991, 200);
        first_options.preview_png =
            std::span<const std::byte>(preview);
        auto first =
            document->save(path, first_options);
        ASSERT_TRUE(first)
            << lfs::format_for_developer(
                   first.error());

        auto first_reader =
            ProjectReader::open(path);
        ASSERT_TRUE(first_reader);
        ASSERT_TRUE(first_reader->preview());
        const auto first_locator =
            *first_reader->preview();
        auto first_bytes =
            first_reader->read_preview();
        ASSERT_TRUE(first_bytes);
        EXPECT_EQ(*first_bytes, preview);

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        reopened->edit_metrics()
            .accumulated_training_seconds = 1.0;
        auto second =
            reopened->save(
                path, save_options(994, 300));
        ASSERT_TRUE(second)
            << lfs::format_for_developer(
                   second.error());
        auto second_reader =
            ProjectReader::open(path);
        ASSERT_TRUE(second_reader);
        ASSERT_TRUE(second_reader->preview());
        EXPECT_EQ(
            *second_reader->preview(),
            first_locator);
        auto second_bytes =
            second_reader->read_preview();
        ASSERT_TRUE(second_bytes);
        EXPECT_EQ(*second_bytes, preview);

        auto invalid_options =
            save_options(997, 400);
        invalid_options.commit.kind =
            CommitKind::Autosave;
        invalid_options.preview_png =
            std::span<const std::byte>(preview);
        auto invalid =
            reopened->save(
                path, invalid_options);
        ASSERT_FALSE(invalid);
        EXPECT_EQ(
            invalid.error().code(),
            lfs::ErrorCode::
                FailedPrecondition);

        invalid_options.commit.kind =
            CommitKind::Compaction;
        auto compaction =
            reopened->save(
                path, invalid_options);
        ASSERT_FALSE(compaction);
        EXPECT_EQ(
            compaction.error().code(),
            lfs::ErrorCode::
                FailedPrecondition);
    }

    TEST(ProjectDocumentTest,
         RecoveredSaveAsRegeneratesPreviewOnDifferentDestination) {
        TemporaryDirectory temporary;
        const auto source =
            temporary.path / "recovered-preview-source.licht";
        const auto destination =
            temporary.path / "recovered-preview-dest.licht";
        auto document = make_empty_document(fixed_uuid(1990), 100);
        auto first =
            document->save(source, save_options(1991, 200));
        ASSERT_TRUE(first)
            << lfs::format_for_developer(
                   first.error());

        const auto preview = one_pixel_png();
        auto recovered_options =
            save_options(1994, 300);
        recovered_options.commit.kind =
            CommitKind::Recovered;
        recovered_options.preview_png =
            std::span<const std::byte>(preview);
        auto saved = document->save_as(
            destination, recovered_options);
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(
                   saved.error());

        auto reader = ProjectReader::open(destination);
        ASSERT_TRUE(reader);
        EXPECT_EQ(
            reader->commit().kind,
            CommitKind::Recovered);
        ASSERT_TRUE(reader->preview());
        auto bytes = reader->read_preview();
        ASSERT_TRUE(bytes);
        EXPECT_EQ(*bytes, preview);
    }

    TEST(ProjectDocumentTest, FirstDatasetImageOrdersLexicographically) {
        TemporaryDirectory temporary;
        const auto images = temporary.path / "images";
        fs::create_directories(images / "nested");
        std::ofstream(images / "zebra.png") << "z";
        std::ofstream(images / "mango.jpg") << "m";
        std::ofstream(images / "apple.png") << "a";
        std::ofstream(images / "notes.txt") << "ignore";
        std::ofstream(images / "nested" / "aardvark.png") << "nested";

        lfs::core::param::DatasetConfig dataset;
        dataset.data_path = temporary.path;
        dataset.images = "images";
        const auto first = first_dataset_image(dataset);
        ASSERT_TRUE(first);
        EXPECT_EQ(first->filename(), "apple.png");
    }

    TEST(ProjectDocumentTest, FirstDatasetImageMissingDirectoryIsEmpty) {
        lfs::core::param::DatasetConfig dataset;
        dataset.data_path = fs::path("/definitely/missing/lfs-dataset-preview");
        dataset.images = "images";
        EXPECT_FALSE(first_dataset_image(dataset));

        TemporaryDirectory temporary;
        dataset.data_path = temporary.path;
        fs::create_directories(temporary.path / "images");
        EXPECT_FALSE(first_dataset_image(dataset));
    }

    TEST(ProjectDocumentTest, SaveEmbedsDatasetImageWhenPreviewEmpty) {
        TemporaryDirectory temporary;
        const auto images = temporary.path / "images";
        fs::create_directories(images);
        write_solid_png(images / "scene.png", 800, 400);

        auto document = make_empty_document(fixed_uuid(2100), 100);
        auto snapshot = require_result(document->parameters().snapshot());
        snapshot.dataset.images = "images";
        require_status(document->edit_parameters().set_snapshot(snapshot));
        bind_dataset(*document, temporary.path);

        const auto path = temporary.path / "dataset-preview.licht";
        auto saved = document->save(path, save_options(2101, 200));
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader);
        ASSERT_TRUE(reader->preview());
        auto png = reader->read_preview();
        ASSERT_TRUE(png);
        ASSERT_FALSE(png->empty());
        const auto [pixels, width, height, channels] =
            lfs::core::load_image_from_memory(
                reinterpret_cast<const std::uint8_t*>(png->data()),
                png->size());
        ASSERT_NE(pixels, nullptr);
        EXPECT_LE(std::max(width, height), 512);
        EXPECT_GT(width, 0);
        EXPECT_GT(height, 0);
        EXPECT_GE(channels, 1);
        lfs::core::free_image(pixels);
    }

    TEST(ProjectDocumentTest, CallerPreviewWinsOverAutomaticDatasetPreview) {
        TemporaryDirectory temporary;
        const auto images = temporary.path / "images";
        fs::create_directories(images);
        write_solid_png(images / "scene.png", 800, 400);

        auto document = make_empty_document(fixed_uuid(2110), 100);
        auto snapshot = require_result(document->parameters().snapshot());
        snapshot.dataset.images = "images";
        require_status(document->edit_parameters().set_snapshot(snapshot));
        bind_dataset(*document, temporary.path);

        const auto caller_preview_path = temporary.path / "caller-preview.png";
        write_solid_png(caller_preview_path, 1, 1);
        const auto preview = read_file_bytes(caller_preview_path);
        auto options = save_options(2111, 200);
        options.preview_png = std::span<const std::byte>(preview);
        const auto path = temporary.path / "caller-preview-wins.licht";
        auto saved = document->save(path, options);
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader);
        auto png = reader->read_preview();
        ASSERT_TRUE(png);
        ASSERT_FALSE(png->empty());
        EXPECT_EQ(*png, preview);
        const auto [pixels, width, height, channels] =
            lfs::core::load_image_from_memory(
                reinterpret_cast<const std::uint8_t*>(png->data()),
                png->size());
        ASSERT_NE(pixels, nullptr);
        EXPECT_EQ(width, 1);
        EXPECT_EQ(height, 1);
        EXPECT_GE(channels, 1);
        lfs::core::free_image(pixels);
    }

    TEST(ProjectDocumentTest, CallerPreviewUsedWhenNoDatasetImage) {
        TemporaryDirectory temporary;
        fs::create_directories(temporary.path / "images");

        auto document = make_empty_document(fixed_uuid(2130), 100);
        auto snapshot = require_result(document->parameters().snapshot());
        snapshot.dataset.images = "images";
        require_status(document->edit_parameters().set_snapshot(snapshot));
        bind_dataset(*document, temporary.path);

        const auto preview = one_pixel_png();
        auto options = save_options(2131, 200);
        options.preview_png = std::span<const std::byte>(preview);
        const auto path = temporary.path / "caller-preview.licht";
        auto saved = document->save(path, options);
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader);
        auto bytes = reader->read_preview();
        ASSERT_TRUE(bytes);
        EXPECT_EQ(*bytes, preview);
    }

    TEST(ProjectDocumentTest,
         ExplicitSavePreservesExistingCustomThumbnailWhenDatasetImageAppears) {
        TemporaryDirectory temporary;
        const auto images = temporary.path / "images";
        fs::create_directories(images);

        auto document = make_empty_document(fixed_uuid(2150), 100);
        auto snapshot = require_result(document->parameters().snapshot());
        snapshot.dataset.images = "images";
        require_status(document->edit_parameters().set_snapshot(snapshot));
        bind_dataset(*document, temporary.path);

        const auto preview = one_pixel_png();
        auto first_options = save_options(2151, 200);
        first_options.preview_png = std::span<const std::byte>(preview);
        const auto path = temporary.path / "replace-thumb.licht";
        auto first_saved = document->save(path, first_options);
        ASSERT_TRUE(first_saved)
            << lfs::format_for_developer(first_saved.error());

        auto first_reader = ProjectReader::open(path);
        ASSERT_TRUE(first_reader);
        auto first_bytes = first_reader->read_preview();
        ASSERT_TRUE(first_bytes);
        EXPECT_EQ(*first_bytes, preview);

        write_solid_png(images / "scene.png", 800, 400);

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        auto second_saved = reopened->save(path, save_options(2152, 300));
        ASSERT_TRUE(second_saved)
            << lfs::format_for_developer(second_saved.error());

        auto second_reader = ProjectReader::open(path);
        ASSERT_TRUE(second_reader);
        auto png = second_reader->read_preview();
        ASSERT_TRUE(png);
        ASSERT_FALSE(png->empty());
        EXPECT_EQ(*png, preview);
    }

    TEST(ProjectDocumentTest,
         ReopenedDocumentPreservesContentsThumbnailOnSaveAndSaveAs) {
        TemporaryDirectory temporary;
        const auto images = temporary.path / "images";
        fs::create_directories(images);

        auto document = make_empty_document(fixed_uuid(2170), 100);
        auto snapshot = require_result(document->parameters().snapshot());
        snapshot.dataset.images = "images";
        require_status(document->edit_parameters().set_snapshot(snapshot));
        bind_dataset(*document, temporary.path);

        auto first_options = save_options(2171, 200);
        const auto path = temporary.path / "contents-thumbnail.licht";
        auto first_saved = document->save(path, first_options);
        ASSERT_TRUE(first_saved)
            << lfs::format_for_developer(first_saved.error());

        const auto external_image_path = temporary.path / "external-preview.png";
        write_solid_png(external_image_path, 2, 2);
        const auto external_preview = read_file_bytes(external_image_path);
        require_result(lfs::io::project::set_project_preview(path, external_preview));

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        const auto unsaved_node_uuid = fixed_uuid(2174);
        require_status(reopened->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = unsaved_node_uuid,
                .type = "group",
                .name = "Unsaved scene edit",
                .child_order = 0,
            }));
        write_solid_png(images / "scene.png", 800, 400);
        auto saved = reopened->save(path, save_options(2172, 300));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader);
        auto png = reader->read_preview();
        ASSERT_TRUE(png);
        EXPECT_EQ(*png, external_preview);
        auto saved_document = require_result_ptr(ProjectDocument::open(path));
        const auto saved_node = require_result(
            saved_document->scene_graph().find(unsaved_node_uuid));
        ASSERT_TRUE(saved_node);
        EXPECT_EQ(saved_node->name, "Unsaved scene edit");

        const auto destination = temporary.path / "contents-thumbnail-copy.licht";
        auto save_as = saved_document->save_as(
            destination, save_options(2173, 400));
        ASSERT_TRUE(save_as)
            << lfs::format_for_developer(save_as.error());
        auto copied_reader = ProjectReader::open(destination);
        ASSERT_TRUE(copied_reader);
        auto copied_preview = copied_reader->read_preview();
        ASSERT_TRUE(copied_preview);
        EXPECT_EQ(*copied_preview, external_preview);
    }

    TEST(ProjectDocumentTest,
         RecoveredSaveRegeneratesPreviewOnSamePath) {
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "recovered-preview-same.licht";
        auto document = make_empty_document(fixed_uuid(2000), 100);
        const auto preview = one_pixel_png();
        auto options = save_options(2001, 200);
        options.commit.kind = CommitKind::Recovered;
        options.preview_png =
            std::span<const std::byte>(preview);
        auto saved = document->save(path, options);
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(
                   saved.error());

        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader);
        EXPECT_EQ(
            reader->commit().kind,
            CommitKind::Recovered);
        ASSERT_TRUE(reader->preview());
        auto bytes = reader->read_preview();
        ASSERT_TRUE(bytes);
        EXPECT_EQ(*bytes, preview);
    }

    TEST(ProjectDocumentTest,
         RemovingUnloadedNodePayloadCreatesADeletionTombstone) {
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "partial-delete.licht";
        write_phase_a_fixture(path);
        auto document = require_result_ptr(ProjectDocument::open(
            path,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));

        EXPECT_TRUE(
            document->remove_splat(
                fixed_uuid(952)));
        auto removed_node =
            document->edit_scene_graph()
                .remove_node(fixed_uuid(952));
        ASSERT_TRUE(removed_node);
        EXPECT_TRUE(*removed_node);
        auto point_node =
            document->edit_scene_graph().find(
                fixed_uuid(953));
        ASSERT_TRUE(point_node);
        ASSERT_TRUE(*point_node);
        point_node->value().child_order = 0;
        require_status(
            document->edit_scene_graph().upsert_node(
                point_node->value()));
        auto mesh_node =
            document->edit_scene_graph().find(
                fixed_uuid(954));
        ASSERT_TRUE(mesh_node);
        ASSERT_TRUE(*mesh_node);
        mesh_node->value().child_order = 1;
        require_status(
            document->edit_scene_graph().upsert_node(
                mesh_node->value()));
        EXPECT_TRUE(document->dirty());
        const auto dirty_chapters =
            document->dirty_chapters();
        EXPECT_NE(
            std::ranges::find(
                dirty_chapters,
                "SPLT"),
            dirty_chapters.end());
        auto saved =
            document->save(
                path, save_options(1000, 500));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(
                   saved.error());
        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader);
        const auto* deleted =
            reader->find(
                FOURCC_SPLT, fixed_uuid(952));
        ASSERT_NE(deleted, nullptr);
        EXPECT_EQ(
            deleted->row_kind,
            RowKind::Tombstone);
        EXPECT_NE(
            reader->find(
                FOURCC_PCLD, fixed_uuid(953)),
            nullptr);
        auto reopened = require_result_ptr(ProjectDocument::open(path));
        const auto reopened_splats =
            reopened->splat_uuids();
        EXPECT_EQ(
            std::ranges::find(
                reopened_splats,
                fixed_uuid(952)),
            reopened_splats.end());
    }

    TEST(ProjectDocumentTest,
         WholesaleSceneReplaceDropsOrphanDeferredPcldOnReconcile) {
        // Catches trainer snapshot append: wholesale SCNG assignment leaves
        // a deferred PCLD key unbound. Without
        // remove_geometry_payloads_not_bound_by_scene(), save fails DataLoss
        // at the deferred-key owner check.
        TemporaryDirectory temporary;
        const auto path = temporary.path / "orphan-pcld.licht";
        const Uuid project_uuid = fixed_uuid(4401);
        const Uuid point_uuid = fixed_uuid(4402);
        const Uuid replacement_uuid = fixed_uuid(4403);

        auto document = make_empty_document(project_uuid, 100);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = point_uuid,
                .type = "pointcloud",
                .name = "Initial points",
                .child_order = 0,
                .payload =
                    PayloadBinding{
                        .fourcc = "PCLD",
                        .instance_uuid = point_uuid,
                        .source_kind = "ply",
                    },
            }));
        require_status(document->set_point_cloud(
            point_uuid, PointCloudPayload(make_point_cloud(2))));
        require_status(document->edit_project().upsert_embed_decision(
            EmbedDecision{
                .uuid = point_uuid,
                .node_uuid = point_uuid,
                .payload_fourcc = "PCLD",
                .decision = "embedded",
                .reason = "initial cloud",
            }));
        require_status(
            document->edit_project().upsert_embedded_payload_provenance(
                provenance(
                    point_uuid, "PCLD", "assets/points.ply", 44)));
        ASSERT_TRUE(document->save(path, save_options(4404, 200)));

        auto opened = require_result_ptr(ProjectDocument::open(
            path,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        ASSERT_EQ(opened->point_cloud_uuids().size(), 1u);

        opened->edit_scene_graph() = SceneGraphChapter();
        require_status(opened->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = replacement_uuid,
                .type = "group",
                .name = "Training root",
                .child_order = 0,
            }));

        auto refused = opened->save(path, save_options(4405, 300));
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), lfs::ErrorCode::DataLoss);

        opened->remove_geometry_payloads_not_bound_by_scene();
        auto saved = opened->save(path, save_options(4406, 400));
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_TRUE(reopened->point_cloud_uuids().empty());
        EXPECT_EQ(reopened->find_point_cloud(point_uuid), nullptr);
        auto nodes = reopened->scene_graph().nodes();
        ASSERT_TRUE(nodes);
        EXPECT_TRUE(std::ranges::none_of(
            *nodes, [](const SceneNodeRecord& node) {
                return node.payload && node.payload->fourcc == "PCLD";
            }));
        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader);
        const auto* pcld = reader->find(FOURCC_PCLD, point_uuid);
        if (pcld != nullptr) {
            EXPECT_EQ(pcld->row_kind, RowKind::Tombstone);
        }
    }

    TEST(ProjectDocumentTest,
         WholesaleSceneReplaceConvergesDirtyEpochAfterReconcileSaveAndAdopt) {
        // GUI close-save loop: wholesale SCNG replace (training
        // removed the point-cloud node) plus reconcile+save must
        // clear PCLD dirty. An adopt-equivalent reopen and a
        // second unbound-scene replace+reconcile must not mark
        // PCLD dirty again.
        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "orphan-pcld-converge.licht";
        const Uuid project_uuid = fixed_uuid(4411);
        const Uuid point_uuid = fixed_uuid(4412);
        const Uuid replacement_uuid = fixed_uuid(4413);

        const auto install_unbound_scene =
            [&](ProjectDocument& document) {
                document.edit_scene_graph() = SceneGraphChapter();
                require_status(document.edit_scene_graph().upsert_node(
                    SceneNodeRecord{
                        .uuid = replacement_uuid,
                        .type = "group",
                        .name = "Training root",
                        .child_order = 0,
                    }));
            };
        const auto dirty_has = [](const ProjectDocument& document,
                                  const std::string_view fourcc) {
            const auto chapters = document.dirty_chapters();
            return std::ranges::find(chapters, fourcc) != chapters.end();
        };

        auto document = make_empty_document(project_uuid, 100);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = point_uuid,
                .type = "pointcloud",
                .name = "Initial points",
                .child_order = 0,
                .payload =
                    PayloadBinding{
                        .fourcc = "PCLD",
                        .instance_uuid = point_uuid,
                        .source_kind = "ply",
                    },
            }));
        require_status(document->set_point_cloud(
            point_uuid, PointCloudPayload(make_point_cloud(2))));
        require_status(document->edit_project().upsert_embed_decision(
            EmbedDecision{
                .uuid = point_uuid,
                .node_uuid = point_uuid,
                .payload_fourcc = "PCLD",
                .decision = "embedded",
                .reason = "initial cloud",
            }));
        require_status(
            document->edit_project().upsert_embedded_payload_provenance(
                provenance(
                    point_uuid, "PCLD", "assets/points.ply", 45)));
        ASSERT_TRUE(document->save(path, save_options(4414, 200)));
        EXPECT_FALSE(document->dirty());

        auto opened = require_result_ptr(ProjectDocument::open(
            path,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        ASSERT_EQ(opened->point_cloud_uuids().size(), 1u);
        install_unbound_scene(*opened);
        opened->remove_geometry_payloads_not_bound_by_scene();
        EXPECT_TRUE(dirty_has(*opened, "PCLD"));
        auto first_save = opened->save(path, save_options(4415, 300));
        ASSERT_TRUE(first_save)
            << lfs::format_for_developer(first_save.error());
        EXPECT_FALSE(opened->dirty());
        EXPECT_FALSE(dirty_has(*opened, "PCLD"));
        EXPECT_FALSE(dirty_has(*opened, "SCNG"));

        auto adopted = require_result_ptr(ProjectDocument::open(
            path,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        EXPECT_FALSE(adopted->dirty());
        EXPECT_TRUE(adopted->point_cloud_uuids().empty());
        EXPECT_EQ(adopted->find_point_cloud(point_uuid), nullptr);

        install_unbound_scene(*adopted);
        adopted->remove_geometry_payloads_not_bound_by_scene();
        EXPECT_FALSE(dirty_has(*adopted, "PCLD"));
        auto second_save = adopted->save(path, save_options(4416, 400));
        ASSERT_TRUE(second_save)
            << lfs::format_for_developer(second_save.error());
        EXPECT_FALSE(adopted->dirty());
        EXPECT_TRUE(adopted->dirty_chapters().empty());
    }

    TEST(ProjectDocumentTest,
         SaveAsAtomicallyRebindsAndPreservesUnloadedPayloads) {
        TemporaryDirectory temporary;
        const auto source =
            temporary.path / "source.licht";
        const auto destination =
            temporary.path / "destination.licht";
        Scene collision_scene;
        write_phase_a_fixture(source, &collision_scene);
        {
            std::ofstream existing(
                destination,
                std::ios::binary |
                    std::ios::trunc);
            existing << "replace me";
        }

        auto pinned = require_result(ProjectReader::open(source));
        const auto verify_capabilities = [](const ProjectReader& reader) {
            for (const auto& bits : {reader.commit().required_reader_capabilities, reader.commit().required_writer_capabilities}) {
                EXPECT_TRUE(bits.contains(11));
                EXPECT_FALSE(bits.contains(10));
            }
        };
        verify_capabilities(pinned);
        ReaderOptions old_reader;
        old_reader.reader_capabilities.set(11, false);
        auto incompatible = ProjectReader::open(source, old_reader);
        ASSERT_FALSE(incompatible);
        EXPECT_EQ(incompatible.error().code(), lfs::ErrorCode::Unsupported) << lfs::format_for_developer(incompatible.error());
        EXPECT_NE(incompatible.error().user_message().find("newer LichtFeld"), std::string_view::npos);
        ASSERT_TRUE(pinned.validate_source_identity());
        auto newer = require_result(ProjectDocument::open(source));
        ASSERT_TRUE(newer.set_collision(collision_scene.getNode("0")->uuid, collision_test::box({}, {1, 1, 1})));
        ASSERT_TRUE(newer.save(source));
        EXPECT_FALSE(pinned.validate_source_identity());
        const auto retained = temporary.path / "retained.licht";
        fs::rename(source, retained);
        auto document = require_result_ptr(ProjectDocument::open(
            source, {.defer_geometry_payloads = true, .retained_source = &pinned}));
        EXPECT_EQ(document->source_commit_uuid(), pinned.commit().commit_uuid);
        ScenePayloadBindings bindings;
        for (const auto& node : require_result(document->scene_graph().nodes()))
            if (node.payload)
                bindings.emplace(node.uuid, *node.payload);
        const auto expected = require_result(capture_scene_graph(collision_scene, bindings)).to_bytes();
        const auto project_uuid =
            document->project_uuid();
        auto saved = document->save_as(
            destination, save_options(1010, 600));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(
                   saved.error());
        ASSERT_TRUE(document->source_path());
        EXPECT_EQ(
            *document->source_path(),
            std::filesystem::weakly_canonical(
                std::filesystem::absolute(destination)));

        auto reader =
            ProjectReader::open(destination);
        ASSERT_TRUE(reader)
            << lfs::format_for_developer(
                   reader.error());
        EXPECT_EQ(
            reader->superblock().project_uuid,
            project_uuid);
        EXPECT_NE(
            reader->find(
                FOURCC_SPLT, fixed_uuid(952)),
            nullptr);
        EXPECT_NE(
            reader->find(
                FOURCC_PCLD, fixed_uuid(953)),
            nullptr);
        EXPECT_NE(
            reader->find(
                FOURCC_MESH, fixed_uuid(954)),
            nullptr);
        for (const bool deferred : {true, false}) {
            SCOPED_TRACE(deferred);
            if (!deferred)
                ASSERT_TRUE(document->save_as(destination));
            const auto saved_reader = require_result(ProjectReader::open(destination));
            verify_capabilities(saved_reader);
            EXPECT_EQ(std::ranges::count_if(saved_reader.chunks(), [](const auto& row) {
                          return row.is_live() && row.key.fourcc == FOURCC_COLV;
                      }),
                      2);
            for (const auto& state : document->payload_states())
                if (state.fourcc == FOURCC_COLV)
                    EXPECT_EQ(state.loaded, !deferred);
            document = require_result_ptr(ProjectDocument::open(destination, {.defer_geometry_payloads = deferred}));
            EXPECT_EQ(document->has_deferred_collision_payloads(), deferred);
            if (deferred) {
                const auto canceled = document->preload_collision_payloads([] { return true; });
                ASSERT_FALSE(canceled);
                EXPECT_EQ(canceled.error().code(), lfs::ErrorCode::Cancelled);
                EXPECT_TRUE(document->has_deferred_collision_payloads());
            }
            ASSERT_TRUE(document->preload_collision_payloads());
            EXPECT_FALSE(document->has_deferred_collision_payloads());
            EXPECT_FALSE(document->dirty());
            Scene target;
            auto shell = require_result(document->stage_shell(target));
            ASSERT_TRUE(document->hydrate(target));
            for (const auto* restored : {shell.get(), &target}) {
                EXPECT_EQ(require_result(capture_scene_graph(*restored, bindings)).to_bytes(), expected);
                const auto* first = restored->getNode("0");
                ASSERT_NE(first, nullptr);
                for (const auto* node : restored->getNodes()) {
                    if (!node->collision)
                        continue;
                    if (node->name != "12")
                        EXPECT_EQ(node->collision, first->collision);
                    EXPECT_EQ(encodeCollision(*node->collision), encodeCollision(*collision_scene.getNodeByUuid(node->uuid)->collision));
                }
            }
        }
        fs::rename(retained, source);
        EXPECT_TRUE(
            std::filesystem::is_regular_file(
                source));
    }

    struct CurrentPathGuard {
        explicit CurrentPathGuard(const fs::path& path) : previous(fs::current_path()) {
            fs::current_path(path);
        }
        CurrentPathGuard(const CurrentPathGuard&) = delete;
        CurrentPathGuard& operator=(const CurrentPathGuard&) = delete;
        ~CurrentPathGuard() {
            std::error_code ignored;
            fs::current_path(previous, ignored);
        }

        fs::path previous;
    };

    TEST(ProjectDocumentTest, RetainedSourceOpenedByRelativePathSavesRepeatedly) {
        TemporaryDirectory temporary;
        const fs::path relative_path = "relative.licht";
        const auto absolute_path = fs::canonical(temporary.path) / relative_path;
        ASSERT_TRUE(make_empty_document(fixed_uuid(19520), 100)->save(absolute_path, save_options(19521, 200)));

        // Declared after the directory, so the working directory is restored before the directory is removed.
        const CurrentPathGuard working_directory(temporary.path);
        const auto reader = require_result(ProjectReader::open(relative_path));
        ASSERT_TRUE(reader.path().is_relative());
        ASSERT_EQ(reader.commit().generation, 1u);
        auto document = require_result_ptr(ProjectDocument::open(
            relative_path, {.defer_geometry_payloads = true, .retained_source = &reader}));
        ASSERT_TRUE(document->source_path());
        EXPECT_EQ(*document->source_path(), absolute_path);

        require_status(document->set_license(ProjectLicense{"CC BY", "First save"}));
        const auto first = document->save(relative_path, save_options(19524, 300));
        ASSERT_TRUE(first) << lfs::format_for_developer(first.error());
        EXPECT_EQ(first->generation, 2u);

        require_status(document->set_license(ProjectLicense{"CC BY", "Second save"}));
        const auto second = document->save(relative_path, save_options(19527, 400));
        ASSERT_TRUE(second) << lfs::format_for_developer(second.error());
        EXPECT_EQ(second->generation, 3u);
        ASSERT_TRUE(document->source_path());
        EXPECT_EQ(*document->source_path(), absolute_path);
        EXPECT_FALSE(document->dirty());

        const auto saved_reader = require_result(ProjectReader::open(absolute_path));
        EXPECT_EQ(saved_reader.commit().generation, 3u);
        EXPECT_EQ(saved_reader.commit().commit_uuid, second->commit_uuid);
        require_status(saved_reader.verify_all());
        const auto reopened = require_result_ptr(ProjectDocument::open(absolute_path));
        EXPECT_EQ(reopened->project_uuid(), fixed_uuid(19520));
        EXPECT_EQ(require_result(reopened->project().license()),
                  (std::optional{ProjectLicense{"CC BY", "Second save"}}));
    }

#ifndef _WIN32
    TEST(ProjectDocumentTest, RetainedSourceOpenedThroughSymlinkedDirectorySaves) {
        TemporaryDirectory temporary;
        const auto directory = temporary.path / "projects";
        const auto link = temporary.path / "projects-link";
        fs::create_directory(directory);
        fs::create_directory_symlink(directory, link);
        const auto real_path = fs::canonical(directory) / "linked.licht";
        const auto symlink_path = link / "linked.licht";
        ASSERT_TRUE(make_empty_document(fixed_uuid(19530), 100)->save(real_path, save_options(19531, 200)));

        const auto reader = require_result(ProjectReader::open(symlink_path));
        ASSERT_EQ(reader.path(), symlink_path);
        ASSERT_EQ(reader.commit().generation, 1u);
        auto document = require_result_ptr(ProjectDocument::open(
            symlink_path, {.defer_geometry_payloads = true, .retained_source = &reader}));
        ASSERT_TRUE(document->source_path());
        EXPECT_EQ(*document->source_path(), real_path);

        require_status(document->set_license(ProjectLicense{"CC BY", "Saved through a link"}));
        const auto saved = document->save(symlink_path, save_options(19534, 300));
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        EXPECT_EQ(saved->generation, 2u);
        EXPECT_FALSE(document->dirty());
        EXPECT_TRUE(fs::is_symlink(link));

        const auto saved_reader = require_result(ProjectReader::open(real_path));
        EXPECT_EQ(saved_reader.commit().commit_uuid, saved->commit_uuid);
        require_status(saved_reader.verify_all());
        const auto reopened = require_result_ptr(ProjectDocument::open(symlink_path));
        EXPECT_EQ(reopened->project_uuid(), fixed_uuid(19530));
        EXPECT_EQ(require_result(reopened->project().license()),
                  (std::optional{ProjectLicense{"CC BY", "Saved through a link"}}));
    }
#endif

    TEST(ProjectDocumentTest,
         SaveAsCanAssignNewProjectIdentityAndRekeySingletons) {
        TemporaryDirectory temporary;
        const auto source =
            temporary.path / "identity-source.licht";
        const auto destination =
            temporary.path / "identity-destination.licht";
        write_phase_a_fixture(source);

        auto document = require_result_ptr(ProjectDocument::open(
            source,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        const auto original_project_uuid =
            document->project_uuid();
        const auto new_project_uuid =
            fixed_uuid(1011);
        ASSERT_NE(
            original_project_uuid,
            new_project_uuid);
        auto options = save_options(1010, 600);
        options.save_as_project_uuid =
            new_project_uuid;

        auto saved = document->save_as(
            destination, options);
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(
                   saved.error());
        EXPECT_EQ(
            document->project_uuid(),
            new_project_uuid);

        auto source_reader = require_result(
            ProjectReader::open(source));
        auto destination_reader = require_result(
            ProjectReader::open(destination));
        EXPECT_EQ(
            source_reader.superblock().project_uuid,
            original_project_uuid);
        EXPECT_EQ(
            destination_reader.superblock().project_uuid,
            new_project_uuid);

        const std::array singleton_fourccs{
            FOURCC_PROJ,
            FOURCC_REFS,
            FOURCC_SCNG,
            FOURCC_SELM,
            FOURCC_PRMS,
            FOURCC_GUIL,
            FOURCC_VIEW,
            FOURCC_EDTR,
            FOURCC_SEQR,
            FOURCC_METR,
        };
        for (const auto fourcc : singleton_fourccs) {
            const auto* rekeyed = destination_reader.find(
                fourcc, new_project_uuid);
            ASSERT_NE(rekeyed, nullptr) << fourcc.to_string();
            EXPECT_TRUE(rekeyed->is_live()) << fourcc.to_string();
            const auto* stale = destination_reader.find(
                fourcc, original_project_uuid);
            EXPECT_TRUE(!stale || !stale->is_live())
                << fourcc.to_string();
        }
        EXPECT_NE(
            destination_reader.find(
                FOURCC_SPLT, fixed_uuid(952)),
            nullptr);
        EXPECT_NE(
            destination_reader.find(
                FOURCC_PCLD, fixed_uuid(953)),
            nullptr);
        EXPECT_NE(
            destination_reader.find(
                FOURCC_MESH, fixed_uuid(954)),
            nullptr);

        auto reopened = require_result_ptr(
            ProjectDocument::open(destination));
        EXPECT_EQ(
            reopened->project_uuid(),
            new_project_uuid);
        auto chapter_uuid =
            reopened->project().project_uuid();
        ASSERT_TRUE(chapter_uuid);
        EXPECT_EQ(*chapter_uuid, new_project_uuid);
    }

    TEST(ProjectDocumentTest,
         FirstSaveExplicitlyReplacesForeignDestinationAtomically) {
        TemporaryDirectory temporary;
        const auto destination = temporary.path / "destination.licht";
        auto existing = make_empty_document(fixed_uuid(970), 100);
        auto existing_options = save_options(1970, 1000);
        ASSERT_TRUE(existing->save(destination, existing_options));

        auto document = make_empty_document(fixed_uuid(971), 100);
        auto options = save_options(1971, 1100);
        options.allow_existing_destination_replacement = true;
        ASSERT_TRUE(document->save(destination, options));

        auto reader = ProjectReader::open(destination);
        ASSERT_TRUE(reader);
        EXPECT_EQ(reader->superblock().project_uuid, fixed_uuid(971));
    }

    TEST(ProjectDocumentTest,
         PreflightFirstSaveDestinationLeavesExistingFileUntouched) {
        TemporaryDirectory temporary;
        const auto destination = temporary.path / "destination.licht";
        auto existing = make_empty_document(fixed_uuid(9720), 100);
        ASSERT_TRUE(existing->save(destination, save_options(19720, 1200)));

        auto refused = preflight_first_save_destination(destination, false);
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), lfs::ErrorCode::AlreadyExists);
        auto reader = ProjectReader::open(destination);
        ASSERT_TRUE(reader);
        EXPECT_EQ(reader->superblock().project_uuid, fixed_uuid(9720));

        auto allowed = preflight_first_save_destination(destination, true);
        ASSERT_TRUE(allowed) << lfs::format_for_developer(allowed.error());
        auto after_allow = ProjectReader::open(destination);
        ASSERT_TRUE(after_allow);
        EXPECT_EQ(
            after_allow->superblock().project_uuid, fixed_uuid(9720));

        const auto missing = temporary.path / "missing.licht";
        auto missing_ok = preflight_first_save_destination(missing, false);
        ASSERT_TRUE(missing_ok)
            << lfs::format_for_developer(missing_ok.error());
        EXPECT_FALSE(std::filesystem::exists(missing));
    }

    TEST(ProjectDocumentTest,
         AuthorizedFirstSaveLeavesUnreadableDestinationBytes) {
        TemporaryDirectory temporary;
        const auto destination = temporary.path / "garbage.licht";
        {
            std::ofstream stream(destination, std::ios::binary);
            ASSERT_TRUE(stream);
            stream << "not-a-project";
        }
        auto document = make_empty_document(fixed_uuid(9721), 100);
        auto options = save_options(19721, 1300);
        options.allow_existing_destination_replacement = true;
        auto refused = document->save(destination, options);
        ASSERT_FALSE(refused);
        std::ifstream stream(destination, std::ios::binary);
        ASSERT_TRUE(stream);
        const std::string remaining(
            (std::istreambuf_iterator<char>(stream)),
            std::istreambuf_iterator<char>());
        EXPECT_EQ(remaining, "not-a-project");
    }

    TEST(ProjectDocumentTest,
         FirstSaveImplicitReplacementRemainsRefused) {
        TemporaryDirectory temporary;
        const auto destination = temporary.path / "destination.licht";
        auto existing = make_empty_document(fixed_uuid(972), 100);
        ASSERT_TRUE(existing->save(destination, save_options(1972, 1200)));

        auto document = make_empty_document(fixed_uuid(973), 100);
        auto refused = document->save(destination, save_options(1973, 1300));
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), lfs::ErrorCode::AlreadyExists);

        auto reader = ProjectReader::open(destination);
        ASSERT_TRUE(reader);
        EXPECT_EQ(reader->superblock().project_uuid, fixed_uuid(972));

        // Non-default nested destinations keep the same P3 refusal.
        const auto nested =
            temporary.path / "nested" / "other.licht";
        std::filesystem::create_directories(nested.parent_path());
        auto nested_existing =
            make_empty_document(fixed_uuid(975), 100);
        ASSERT_TRUE(nested_existing->save(
            nested, save_options(1975, 1400)));
        auto nested_document =
            make_empty_document(fixed_uuid(976), 100);
        auto nested_refused = nested_document->save(
            nested, save_options(1976, 1500));
        ASSERT_FALSE(nested_refused);
        EXPECT_EQ(
            nested_refused.error().code(),
            lfs::ErrorCode::AlreadyExists);
        auto nested_reader = ProjectReader::open(nested);
        ASSERT_TRUE(nested_reader);
        EXPECT_EQ(
            nested_reader->superblock().project_uuid,
            fixed_uuid(975));
    }

    TEST(ProjectDocumentTest,
         AppendIntoForeignContainerPreservesIdentity) {
        // Missing uuid restore after overwriting PROJ with a
        // foreign chapter is refused at project_document.cpp:838
        // (DataLoss: PROJ UUID != container superblock UUID).
        TemporaryDirectory temporary;
        const auto path = temporary.path / "foreign.licht";
        const Uuid container_uuid = fixed_uuid(9801);
        const Uuid foreign_uuid = fixed_uuid(9802);
        const Uuid checkpoint_uuid = fixed_uuid(9803);
        const Uuid adopted_node = fixed_uuid(9804);

        auto existing = make_empty_document(container_uuid, 100);
        require_status(existing->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = fixed_uuid(9800),
                .type = "group",
                .name = "Original",
                .child_order = 0,
            }));
        ASSERT_TRUE(existing->save(path, save_options(1980, 1000)));

        auto opened = require_result_ptr(ProjectDocument::open(path));
        const auto generation_before = opened->generation();
        ASSERT_EQ(opened->project_uuid(), container_uuid);
        auto created_at = opened->project().created_at_unix_ns();
        ASSERT_TRUE(created_at);
        const auto original_created_at = *created_at;

        auto foreign = make_empty_document(foreign_uuid, 999);
        opened->edit_project() = foreign->project();
        ASSERT_TRUE(opened->edit_project().set_project_uuid(
            container_uuid));
        ASSERT_TRUE(opened->edit_project().set_created_at_unix_ns(
            original_created_at));

        opened->edit_scene_graph() = SceneGraphChapter();
        require_status(opened->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = adopted_node,
                .type = "splat",
                .name = "AdoptedHead",
                .child_order = 0,
                .payload = PayloadBinding{
                    .fourcc = "CKPT",
                    .instance_uuid = checkpoint_uuid,
                    .source_kind = "training",
                },
            }));
        require_status(
            opened->edit_scene_graph().set_training_model_uuid(
                adopted_node));
        for (const auto& uuid : opened->checkpoint_uuids()) {
            static_cast<void>(opened->remove_checkpoint(uuid));
        }
        lfs::core::CheckpointHeader header;
        header.iteration = 11;
        header.num_gaussians = 2;
        std::vector<std::byte> checkpoint_bytes(sizeof(header));
        std::memcpy(
            checkpoint_bytes.data(), &header, sizeof(header));
        auto payload = LazyChunkValue::from_owned(
            std::move(checkpoint_bytes), checkpoint_uuid);
        ASSERT_TRUE(payload)
            << lfs::format_for_developer(payload.error());
        require_status(opened->set_checkpoint(
            checkpoint_uuid, std::move(*payload)));

        auto options = save_options(1981, 1100);
        options.commit.snapshot_uuid = checkpoint_uuid;
        auto saved = opened->save(path, options);
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_EQ(reopened->project_uuid(), container_uuid);
        EXPECT_GT(reopened->generation(), generation_before);
        auto head = reopened->scene_graph().find(adopted_node);
        ASSERT_TRUE(head);
        ASSERT_TRUE(*head);
        EXPECT_EQ((*head)->name, "AdoptedHead");
        const auto bound = reopened->checkpoint_uuids();
        ASSERT_EQ(bound.size(), 1u);
        EXPECT_EQ(bound.front(), checkpoint_uuid);
        EXPECT_NE(reopened->find_checkpoint(checkpoint_uuid), nullptr);
    }

    TEST(ProjectDocumentTest,
         SaveAsToCurrentMasterPathRemainsSupported) {
        TemporaryDirectory temporary;
        const auto destination = temporary.path / "master.licht";
        auto document = make_empty_document(fixed_uuid(974), 100);
        ASSERT_TRUE(document->save(destination, save_options(1974, 1400)));
        auto opened = require_result_ptr(ProjectDocument::open(destination));

        ASSERT_TRUE(opened->save_as(destination, save_options(1975, 1500)));
        auto reader = ProjectReader::open(destination);
        ASSERT_TRUE(reader);
        EXPECT_EQ(reader->superblock().project_uuid, fixed_uuid(974));
    }

    TEST(ProjectDocumentPerformanceGate,
         MultiGigabyteCkptColdShellRestoreAndPartialSave) {
        const char* source_text = std::getenv("LFS_P6_P4_PROJECT_FIXTURE");
        const char* output_text = std::getenv("LFS_P6_LARGE_PROJECT_PATH");
        if (!source_text || !output_text) {
            GTEST_SKIP()
                << "Set LFS_P6_P4_PROJECT_FIXTURE and "
                   "LFS_P6_LARGE_PROJECT_PATH to run the P6 "
                   "multi-gigabyte shell-restore gate.";
        }

        const fs::path source(source_text);
        const fs::path output(output_text);
        const bool reuse_large_project = std::getenv("LFS_P6_REUSE_LARGE_PROJECT") != nullptr;
        ASSERT_TRUE(fs::is_regular_file(source));
        if (!reuse_large_project) {
            std::error_code filesystem_error;
            fs::create_directories(output.parent_path(), filesystem_error);
            ASSERT_FALSE(filesystem_error) << filesystem_error.message();
            fs::copy_file(source, output, fs::copy_options::overwrite_existing,
                          filesystem_error);
            ASSERT_FALSE(filesystem_error) << filesystem_error.message();
        } else {
            ASSERT_TRUE(fs::is_regular_file(output));
        }

        ChunkInfo source_checkpoint;
        std::vector<CleanProof> carry_proofs;
        {
            auto reader = ProjectReader::open(output);
            ASSERT_TRUE(reader) << lfs::format_for_developer(reader.error());
            const auto row = std::ranges::find_if(reader->chunks(), [](const ChunkInfo& candidate) {
                return candidate.key.fourcc == FOURCC_CKPT && candidate.row_kind == RowKind::Live;
            });
            ASSERT_NE(row, reader->chunks().end());
            ASSERT_EQ(row->compression, Compression::Stored);
            source_checkpoint = *row;
            for (const auto& candidate : reader->chunks()) {
                if (!candidate.is_live() || candidate.key == source_checkpoint.key) {
                    continue;
                }
                auto proof = reader->make_clean_proof(candidate, 1);
                ASSERT_TRUE(proof) << lfs::format_for_developer(proof.error());
                carry_proofs.push_back(std::move(*proof));
            }
        }

        constexpr std::uint64_t TARGET_CKPT_BYTES =
            2ull * 1024 * 1024 * 1024 + 256ull * 1024 * 1024;
        ASSERT_GT(source_checkpoint.stored_bytes, 0u);
        const std::uint64_t repeats =
            (TARGET_CKPT_BYTES + source_checkpoint.stored_bytes - 1) /
            source_checkpoint.stored_bytes;
        const std::uint64_t expanded_bytes = reuse_large_project
                                                 ? source_checkpoint.stored_bytes
                                                 : repeats * source_checkpoint.stored_bytes;
        ASSERT_GT(expanded_bytes, 2ull * 1024 * 1024 * 1024);

        double publish_ms = 0.0;
        if (!reuse_large_project) {
            const auto publish_started = std::chrono::steady_clock::now();
            auto writer = ProjectWriter::append(output, AppendOptions{
                                                            .compatibility = {},
                                                            .index_compression = IndexCompression::Zstd,
                                                            .disk_reserve_bytes = 0,
                                                            .boundary_observer = {},
                                                        });
            ASSERT_TRUE(writer) << lfs::format_for_developer(writer.error());
            require_status(writer->plan_commit(CommitOptions{
                .kind = CommitKind::Explicit,
                .commit_uuid = lfs::core::generate_uuid_v4(),
                .snapshot_uuid = source_checkpoint.key.instance_uuid,
                .wallclock_unix_ns = 1,
            }));
            require_status(writer->preflight(expanded_bytes));
            for (const auto& proof : carry_proofs) {
                require_status(writer->reuse_if_clean(proof, 1));
            }
            auto destination = writer->begin_chunk(source_checkpoint.key, ChunkWriteOptions{
                                                                              .chunk_version = source_checkpoint.chunk_version,
                                                                              .compression = Compression::Stored,
                                                                              .tensor_payload = true,
                                                                              .block_crcs = true,
                                                                              .expected_stream_bytes = expanded_bytes,
                                                                          });
            ASSERT_TRUE(destination) << lfs::format_for_developer(destination.error());

            std::ifstream source_stream(source, std::ios::binary);
            ASSERT_TRUE(source_stream);
            std::vector<char> buffer(8ull * 1024 * 1024);
            for (std::uint64_t repeat = 0; repeat < repeats; ++repeat) {
                source_stream.clear();
                source_stream.seekg(static_cast<std::streamoff>(source_checkpoint.payload_offset));
                ASSERT_TRUE(source_stream);
                std::uint64_t remaining = source_checkpoint.stored_bytes;
                while (remaining != 0) {
                    const auto requested = static_cast<std::streamsize>(
                        std::min<std::uint64_t>(remaining, buffer.size()));
                    source_stream.read(buffer.data(), requested);
                    ASSERT_EQ(source_stream.gcount(), requested);
                    (*destination)->write(buffer.data(), requested);
                    ASSERT_TRUE(**destination);
                    remaining -= static_cast<std::uint64_t>(requested);
                }
            }
            require_status(writer->end_chunk());
            require_status(writer->commit());
            publish_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - publish_started)
                             .count();
        }

        {
            auto reader = ProjectReader::open(output);
            ASSERT_TRUE(reader) << lfs::format_for_developer(reader.error());
            const auto* checkpoint = reader->find(source_checkpoint.key);
            ASSERT_NE(checkpoint, nullptr);
            EXPECT_EQ(checkpoint->stored_bytes, expanded_bytes);
            EXPECT_EQ(checkpoint->row_kind, RowKind::Live);
        }

        const auto drop_file_cache = [&output] {
#if defined(__linux__)
            const int file = ::open(output.c_str(), O_RDONLY);
            ASSERT_GE(file, 0);
            EXPECT_EQ(::posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED), 0);
            EXPECT_EQ(::close(file), 0);
#endif
        };

        std::vector<double> cold_shell_ms;
        std::vector<double> cold_open_ms;
        for (int sample = 0; sample < 5; ++sample) {
            drop_file_cache();
            const auto started = std::chrono::steady_clock::now();
            auto document = ProjectDocument::open(output, ProjectDocumentOpenOptions{
                                                              .reader = {},
                                                              .geometry = {},
                                                              .defer_geometry_payloads = true,
                                                          });
            ASSERT_TRUE(document) << lfs::format_for_developer(document.error());
            const auto elapsed_ms = [&] {
                return std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                    .count();
            };
            cold_open_ms.push_back(elapsed_ms());
            auto session = lfs::vis::project::prepareGuiSessionRestore({
                .gui_layout = document->gui_layout(),
                .editor = document->editor(),
                .view = document->view(),
                .sequencer = document->sequencer(),
                .metrics = document->metrics(),
            });
            ASSERT_TRUE(session) << lfs::format_for_developer(session.error());
            auto parameters = document->parameters().snapshot();
            ASSERT_TRUE(parameters) << lfs::format_for_developer(parameters.error());
            Scene shell_scene;
            auto shell = lfs::io::project::stage_scene_shell(
                document->scene_graph(), shell_scene);
            ASSERT_TRUE(shell) << lfs::format_for_developer(shell.error());
            cold_shell_ms.push_back(elapsed_ms());
        }
        std::ranges::sort(cold_shell_ms);
        std::ranges::sort(cold_open_ms);
        const double p50_shell_ms = cold_shell_ms[cold_shell_ms.size() / 2];
        const double max_shell_ms = cold_shell_ms.back();
        const auto join_samples = [](const std::vector<double>& samples) {
            std::ostringstream result;
            for (std::size_t index = 0; index < samples.size(); ++index) {
                if (index != 0) {
                    result << ',';
                }
                result << samples[index];
            }
            return result.str();
        };
        std::cout << "P6_SHELL_SAMPLES open_cold_ms=" << join_samples(cold_open_ms)
                  << " shell_cold_ms=" << join_samples(cold_shell_ms) << '\n';
        EXPECT_LT(max_shell_ms, 100.0);

        auto partial = ProjectDocument::open(output, ProjectDocumentOpenOptions{
                                                         .reader = {},
                                                         .geometry = {},
                                                         .defer_geometry_payloads = true,
                                                     });
        ASSERT_TRUE(partial) << lfs::format_for_developer(partial.error());
        partial->edit_metrics().accumulated_training_seconds += 1.0;
        const auto save_started = std::chrono::steady_clock::now();
        auto partial_save_options = save_options(1100, 600);
        partial_save_options.commit.commit_uuid = lfs::core::generate_uuid_v4();
        partial_save_options.commit.snapshot_uuid = source_checkpoint.key.instance_uuid;
        partial_save_options.commit.wallclock_unix_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
        auto saved = partial->save(output, partial_save_options);
        if (!saved) {
            for (const auto& suppressed : saved.error().suppressed()) {
                std::cerr << "P6_SAVE_SUPPRESSED\n"
                          << lfs::format_for_developer(suppressed);
            }
        }
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        const double partial_save_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - save_started)
                                           .count();
        EXPECT_LT(partial_save_ms, 250.0);
        EXPECT_GT(saved->reused_chunks, 0u);

        std::cout << "P6_PERF ckpt_bytes=" << expanded_bytes
                  << " publish_ms=" << publish_ms
                  << " open_cold_ms=" << join_samples(cold_open_ms)
                  << " shell_cold_ms=" << join_samples(cold_shell_ms)
                  << " shell_p50_ms=" << p50_shell_ms
                  << " shell_max_ms=" << max_shell_ms
                  << " partial_save_ms=" << partial_save_ms << '\n';
    }

    TEST_F(ProjectDocumentCudaTest,
           RepresentativeEditedSceneRoundTripsAndCleanRowsReuseSpans) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "representative.licht";

        const Uuid project_uuid = fixed_uuid(1);
        const Uuid root_uuid = fixed_uuid(2);
        const Uuid training_uuid = fixed_uuid(3);
        const Uuid imported_uuid = fixed_uuid(4);
        const Uuid point_uuid = fixed_uuid(5);
        const Uuid mesh_uuid = fixed_uuid(6);
        const Uuid checkpoint_uuid = fixed_uuid(7);

        Scene source;
        const auto root = source.restoreNodeWithUuid(Scene::RestoreNodeDesc{
            .uuid = root_uuid,
            .type = NodeType::GROUP,
            .name = "Assets",
        });
        ASSERT_NE(root, lfs::core::NULL_NODE);
        const auto training = source.restoreNodeWithUuid(
            Scene::RestoreNodeDesc{
                .uuid = training_uuid,
                .type = NodeType::SPLAT,
                .name = "Training model",
                .parent = root,
                .gaussian_count = 2,
                .model = make_splat(2),
            });
        ASSERT_NE(training, lfs::core::NULL_NODE);
        glm::mat4 edited_transform{1.0f};
        edited_transform[3] = glm::vec4(3.0f, 4.0f, 5.0f, 1.0f);
        const auto imported = source.restoreNodeWithUuid(
            Scene::RestoreNodeDesc{
                .uuid = imported_uuid,
                .type = NodeType::SPLAT,
                .name = "Edited import",
                .parent = root,
                .gaussian_count = 3,
                .local_transform = edited_transform,
                .visible = false,
                .locked = true,
                .payload_diverged = true,
                .model = make_splat(3),
            });
        ASSERT_NE(imported, lfs::core::NULL_NODE);
        auto point_cloud = make_point_cloud(2);
        const auto point = source.restoreNodeWithUuid(
            Scene::RestoreNodeDesc{
                .uuid = point_uuid,
                .type = NodeType::POINTCLOUD,
                .name = "Survey points",
                .parent = root,
                .georef_pose =
                    lfs::core::GeoreferencePose{
                        .translation = glm::dvec3(1.0, 2.0, 3.0),
                    },
                .point_cloud = point_cloud,
            });
        ASSERT_NE(point, lfs::core::NULL_NODE);
        auto mesh = make_triangle_mesh();
        const auto mesh_node = source.restoreNodeWithUuid(
            Scene::RestoreNodeDesc{
                .uuid = mesh_uuid,
                .type = NodeType::MESH,
                .name = "Reference mesh",
                .parent = root,
                .mesh = mesh,
            });
        ASSERT_NE(mesh_node, lfs::core::NULL_NODE);
        source.setTrainingModelNode(training_uuid);
        ASSERT_EQ(source.getTrainingModelNodeUuid(), training_uuid);

        const std::uint8_t group =
            source.addSelectionGroup("Review", {0.2f, 0.4f, 0.8f});
        source.setActiveSelectionGroup(group);
        source.applyPerNodeSelectionSlices(
            lfs::core::SelectionDomain::Splat,
            {{training_uuid, selection_tensor({0, 0})},
             {imported_uuid, selection_tensor({group, 0, group})}});
        source.applyPerNodeSelectionSlices(
            lfs::core::SelectionDomain::PointCloud,
            {{point_uuid, selection_tensor({0, group})}});

        ScenePayloadBindings bindings{
            {training_uuid,
             PayloadBinding{
                 .fourcc = "CKPT",
                 .instance_uuid = checkpoint_uuid,
                 .source_kind = "checkpoint",
             }},
            {imported_uuid,
             PayloadBinding{
                 .fourcc = "SPLT",
                 .instance_uuid = imported_uuid,
                 .source_kind = "ply",
             }},
            {point_uuid,
             PayloadBinding{
                 .fourcc = "PCLD",
                 .instance_uuid = point_uuid,
                 .source_kind = "ply",
             }},
            {mesh_uuid,
             PayloadBinding{
                 .fourcc = "MESH",
                 .instance_uuid = mesh_uuid,
                 .source_kind = "obj",
             }},
        };
        auto scene_chapter = capture_scene_graph(source, bindings);
        ASSERT_TRUE(scene_chapter)
            << lfs::format_for_developer(scene_chapter.error());
        const std::array selected_nodes{imported_uuid, point_uuid};
        auto selection_chapter =
            capture_selection_chapter(source, selected_nodes);
        ASSERT_TRUE(selection_chapter)
            << lfs::format_for_developer(selection_chapter.error());
        auto splat_payload = SplatChapterPayload::capture(
            *source.getNodeByUuid(imported_uuid)->model,
            SplatSourceKind::ImportedPly, false);
        ASSERT_TRUE(splat_payload)
            << lfs::format_for_developer(splat_payload.error());

        auto document = make_empty_document(project_uuid, 100);
        document->edit_scene_graph() = std::move(*scene_chapter);
        document->edit_selection() = std::move(*selection_chapter);
        require_status(document->set_splat(
            imported_uuid, std::move(*splat_payload)));
        require_status(document->set_point_cloud(
            point_uuid, PointCloudPayload(point_cloud)));
        require_status(
            document->set_mesh(mesh_uuid, MeshPayload(mesh)));
        auto checkpoint_model = make_splat(2);
        lfs::training::MCMC checkpoint_strategy(
            *checkpoint_model);
        lfs::core::param::TrainingParameters
            checkpoint_parameters;
        checkpoint_parameters.optimization =
            lfs::core::param::
                OptimizationParameters::
                    mcmc_defaults();
        checkpoint_parameters.optimization.sh_degree = 0;
        checkpoint_parameters.optimization.max_cap = 2;
        checkpoint_strategy.initialize(
            checkpoint_parameters.optimization);
        std::ostringstream checkpoint_stream(
            std::ios::binary | std::ios::out);
        const auto serialized_checkpoint =
            lfs::training::serialize_checkpoint(
                checkpoint_stream, 17,
                checkpoint_strategy,
                checkpoint_parameters,
                nullptr, nullptr, nullptr);
        ASSERT_TRUE(serialized_checkpoint)
            << lfs::format_for_developer(
                   serialized_checkpoint.error());
        const auto checkpoint_string =
            checkpoint_stream.str();
        std::vector<std::byte> checkpoint_bytes(
            checkpoint_string.size());
        std::memcpy(
            checkpoint_bytes.data(),
            checkpoint_string.data(),
            checkpoint_string.size());
        auto checkpoint_payload =
            LazyChunkValue::from_owned(
                std::make_shared<
                    const std::vector<std::byte>>(
                    std::move(checkpoint_bytes)),
                checkpoint_uuid);
        ASSERT_TRUE(checkpoint_payload)
            << lfs::format_for_developer(
                   checkpoint_payload.error());
        require_status(document->set_checkpoint(
            checkpoint_uuid,
            std::move(*checkpoint_payload)));

        auto& project = document->edit_project();
        for (const auto& [node, fourcc, reason, tag, locator] :
             std::array{
                 std::tuple{imported_uuid, std::string{"SPLT"},
                            std::string{"imported PLY"}, std::uint8_t{1},
                            std::string{"assets/source.ply"}},
                 std::tuple{point_uuid, std::string{"PCLD"},
                            std::string{"imported point cloud"},
                            std::uint8_t{2},
                            std::string{"assets/points.ply"}},
                 std::tuple{mesh_uuid, std::string{"MESH"},
                            std::string{"imported mesh"}, std::uint8_t{3},
                            std::string{"assets/mesh.obj"}},
             }) {
            require_status(project.upsert_embed_decision(EmbedDecision{
                .uuid = node,
                .node_uuid = node,
                .payload_fourcc = fourcc,
                .decision = "embedded",
                .reason = reason,
            }));
            require_status(project.upsert_embedded_payload_provenance(
                provenance(node, fourcc, locator, tag)));
        }
        require_status(project.set_georeference(ProjectGeoreference{
            .crs = "EPSG:2056",
            .world_origin = {2'600'000.25, 1'200'000.5, 450.0},
            .world_unit_scale = 1.0,
            .world_origin_provenance =
                WorldOriginProvenance::CentralizeByPointCloud,
        }));

        auto pending_parameters =
            require_result(document->parameters().snapshot());
        pending_parameters.active_strategy = "mcmc";
        pending_parameters.mcmc_session.iterations = 5;
        pending_parameters.mcmc_current.iterations = 5;
        require_status(document->edit_parameters().set_snapshot(
            pending_parameters));

        auto duplicate_training_payload = SplatChapterPayload::capture(
            *checkpoint_model, SplatSourceKind::ImportedPly, false);
        ASSERT_TRUE(duplicate_training_payload)
            << lfs::format_for_developer(
                   duplicate_training_payload.error());
        require_status(document->set_splat(
            training_uuid, std::move(*duplicate_training_payload)));
        require_status(project.upsert_embed_decision(EmbedDecision{
            .uuid = training_uuid,
            .node_uuid = training_uuid,
            .payload_fourcc = "SPLT",
            .decision = "embedded",
            .reason = "dual-authority validation case",
        }));
        require_status(project.upsert_embedded_payload_provenance(
            provenance(training_uuid, "SPLT",
                       "assets/dual-authority.ply", 9)));
        auto dual_authority_options = save_options(90, 190);
        dual_authority_options.commit.snapshot_uuid = checkpoint_uuid;
        auto dual_authority =
            document->save(path, dual_authority_options);
        ASSERT_FALSE(dual_authority);
        EXPECT_EQ(dual_authority.error().code(),
                  lfs::ErrorCode::DataLoss)
            << lfs::format_for_developer(dual_authority.error());
        EXPECT_FALSE(fs::exists(path));
        EXPECT_TRUE(document->remove_splat(training_uuid));
        auto removed_decision = project.dom().array_remove(
            "embed_decisions", training_uuid.to_string());
        ASSERT_TRUE(removed_decision && *removed_decision);
        auto removed_provenance = project.dom().array_remove(
            "embedded_payloads", training_uuid.to_string());
        ASSERT_TRUE(removed_provenance && *removed_provenance);

        auto first_options = save_options(100, 200);
        first_options.commit.snapshot_uuid =
            checkpoint_uuid;
        auto first =
            document->save(path, first_options);
        ASSERT_TRUE(first) << lfs::format_for_developer(first.error());
        EXPECT_EQ(first->generation, 1u);
        EXPECT_EQ(first->rewritten_chunks, 14u);

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_EQ(reopened->splat_uuids(),
                  (std::vector<Uuid>{imported_uuid}));
        EXPECT_EQ(reopened->point_cloud_uuids(),
                  (std::vector<Uuid>{point_uuid}));
        EXPECT_EQ(reopened->mesh_uuids(),
                  (std::vector<Uuid>{mesh_uuid}));

        Scene restored;
        ASSERT_NE(
            restored.addGroup("Pre-commit sentinel"),
            lfs::core::NULL_NODE);
        const auto before_commit = witness_scene(restored);
        ScenePayloadResolver external{
            .splat =
                [&](const PayloadBinding& binding)
                -> lfs::Result<std::unique_ptr<lfs::core::SplatData>> {
                EXPECT_EQ(binding.fourcc, "CKPT");
                EXPECT_EQ(binding.instance_uuid, checkpoint_uuid);
                return make_splat(2);
            },
        };
        auto staged =
            reopened->stage_hydration(restored, external);
        ASSERT_TRUE(staged)
            << lfs::format_for_developer(staged.error());
        EXPECT_TRUE(witness_scene(restored) == before_commit);
        auto hydrated =
            ProjectDocument::commit_hydration(
                restored, std::move(*staged));
        ASSERT_TRUE(hydrated.checkpoint_header);
        EXPECT_EQ(hydrated.checkpoint_header->iteration, 17);
        EXPECT_EQ(hydrated.pending_parameters.active_strategy, "mcmc");
        EXPECT_EQ(hydrated.pending_parameters.mcmc_current.iterations, 5u);
        EXPECT_EQ(restored.getNodeCount(), 5u);
        EXPECT_EQ(restored.getTrainingModelNodeUuid(), training_uuid);
        const auto* restored_import =
            restored.getNodeByUuid(imported_uuid);
        ASSERT_NE(restored_import, nullptr);
        EXPECT_EQ(restored_import->name, "Edited import");
        EXPECT_FALSE(restored_import->visible.get());
        EXPECT_TRUE(restored_import->locked.get());
        EXPECT_TRUE(restored_import->payload_diverged);
        EXPECT_FLOAT_EQ(restored_import->local_transform.get()[3].x,
                        3.0f);
        ASSERT_NE(restored.getNodeByUuid(point_uuid), nullptr);
        ASSERT_TRUE(restored.getNodeByUuid(point_uuid)->georef_pose);
        EXPECT_DOUBLE_EQ(
            restored.getNodeByUuid(point_uuid)->georef_pose->translation.y,
            2.0);
        EXPECT_EQ(hydrated.selection.selected_node_uuids,
                  (std::vector<Uuid>{imported_uuid, point_uuid}));
        EXPECT_EQ(
            restored.capturePerNodeSelectionSlices(
                        lfs::core::SelectionDomain::Splat)
                .at(imported_uuid)
                .cpu()
                .to_vector_uint8(),
            (std::vector<std::uint8_t>{group, 0, group}));
        EXPECT_EQ(
            restored.capturePerNodeSelectionSlices(
                        lfs::core::SelectionDomain::PointCloud)
                .at(point_uuid)
                .cpu()
                .to_vector_uint8(),
            (std::vector<std::uint8_t>{0, group}));

        auto second_options = save_options(110, 300);
        second_options.commit.snapshot_uuid =
            checkpoint_uuid;
        auto second =
            reopened->save(path, second_options);
        ASSERT_TRUE(second)
            << lfs::format_for_developer(second.error());
        EXPECT_EQ(second->generation, 2u);
        EXPECT_EQ(second->rewritten_chunks, 1u);
        EXPECT_EQ(second->reused_chunks, 13u);

        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader)
            << lfs::format_for_developer(reader.error());
        EXPECT_EQ(reader->find(FOURCC_PROJ, project_uuid)->source_generation,
                  2u);
        EXPECT_EQ(reader->find(FOURCC_REFS, project_uuid)->source_generation,
                  1u);
        EXPECT_EQ(reader->find(FOURCC_SPLT, imported_uuid)
                          ->payload_offset %
                      TENSOR_PAYLOAD_ALIGNMENT,
                  0u);
    }

    TEST(ProjectDocumentTest, TilesetReferencesRequireReaderCapability) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "tileset-reference.licht";
        const Uuid project_uuid = fixed_uuid(230);
        const Uuid tileset_uuid = fixed_uuid(231);
        const Uuid node_uuid = fixed_uuid(232);

        auto document = make_empty_document(project_uuid, 1000);
        require_status(document->edit_references().upsert(ReferenceRecord{
            .uuid = tileset_uuid,
            .key = "splat.tileset",
            .kind = "tiles3d",
            .locator = {.preferred = "tiles/tileset.json", .base = LocatorBase::Project},
            .fingerprint = fake_fingerprint(13),
            .unresolved = true,
        }));
        require_status(document->edit_project().upsert_embed_decision(EmbedDecision{
            .uuid = node_uuid,
            .node_uuid = node_uuid,
            .payload_fourcc = "REFS",
            .decision = "external",
            .reference_uuid = tileset_uuid,
            .reason = "streamed tileset remains external",
        }));
        require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = node_uuid,
            .type = "splat",
            .name = "Streamed tileset",
            .child_order = 0,
            .payload = PayloadBinding{.fourcc = "REFS",
                                      .instance_uuid = tileset_uuid,
                                      .reference_uuid = tileset_uuid,
                                      .source_kind = "tiles3d"},
        }));
        auto saved = document->save(path, save_options(230, 1100));
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader) << lfs::format_for_developer(reader.error());
        EXPECT_TRUE(reader->commit().required_reader_capabilities.contains(TILESET_REFERENCES));

        // A reader from before tileset references reports an unsupported feature
        // instead of failing on the scene binding as invalid geometry.
        ReaderOptions older;
        older.reader_capabilities = CapabilitySet{};
        for (std::uint8_t bit = 0; bit <= ENCODED_SCENE_ASSETS; ++bit)
            older.reader_capabilities.set(bit);
        auto refused = ProjectReader::open(path, older);
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), lfs::ErrorCode::Unsupported);
    }

    TEST(ProjectDocumentTest, ProjectsWithoutTilesetsDoNotRequireTilesetCapability) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "no-tileset.licht";
        auto document = make_empty_document(fixed_uuid(240), 1000);
        auto saved = document->save(path, save_options(240, 1100));
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        auto reader = ProjectReader::open(path);
        ASSERT_TRUE(reader) << lfs::format_for_developer(reader.error());
        EXPECT_FALSE(reader->commit().required_reader_capabilities.contains(TILESET_REFERENCES));
    }

    TEST(ProjectDocumentTest,
         MissingReferencesRemainVerbatimAndReverseOwnersInvert) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "missing-references.licht";
        const Uuid project_uuid = fixed_uuid(200);
        const Uuid dataset_uuid = fixed_uuid(201);
        const Uuid rad_reference_uuid = fixed_uuid(202);
        const Uuid environment_uuid = fixed_uuid(203);
        const Uuid dataset_node_uuid = fixed_uuid(204);
        const Uuid rad_node_uuid = fixed_uuid(205);

        auto document = make_empty_document(project_uuid, 1000);
        auto& references = document->edit_references();
        for (const auto& [uuid, key, kind, locator, tag] :
             std::array{
                 std::tuple{dataset_uuid, std::string{"dataset.root"},
                            std::string{"dataset"},
                            std::string{"../absent-dataset"},
                            std::uint8_t{10}},
                 std::tuple{rad_reference_uuid,
                            std::string{"splat.live_rad"},
                            std::string{"rad"},
                            std::string{"assets/absent.rad"},
                            std::uint8_t{11}},
                 std::tuple{environment_uuid,
                            std::string{"view.environment"},
                            std::string{"environment_map"},
                            std::string{"assets/absent.hdr"},
                            std::uint8_t{12}},
             }) {
            require_status(references.upsert(ReferenceRecord{
                .uuid = uuid,
                .key = key,
                .kind = kind,
                .locator =
                    {.preferred = locator,
                     .base = LocatorBase::Project,
                     .absolute_fallback =
                         std::format("/stale/{}", locator)},
                .fingerprint = fake_fingerprint(tag),
                .unresolved = true,
            }));
        }
        require_status(
            document->edit_project().set_dataset_reference(dataset_uuid));
        require_status(document->edit_project().upsert_embed_decision(
            EmbedDecision{
                .uuid = rad_node_uuid,
                .node_uuid = rad_node_uuid,
                .payload_fourcc = "REFS",
                .decision = "external",
                .reference_uuid = rad_reference_uuid,
                .reason = "live RAD remains external",
            }));

        auto& scene = document->edit_scene_graph();
        require_status(scene.upsert_node(SceneNodeRecord{
            .uuid = dataset_node_uuid,
            .type = "dataset",
            .name = "Missing dataset",
            .child_order = 0,
        }));
        require_status(scene.upsert_node(SceneNodeRecord{
            .uuid = rad_node_uuid,
            .type = "splat",
            .name = "Missing live RAD",
            .parent_uuid = dataset_node_uuid,
            .child_order = 0,
            .payload =
                PayloadBinding{
                    .fourcc = "REFS",
                    .instance_uuid = rad_reference_uuid,
                    .reference_uuid = rad_reference_uuid,
                    .source_kind = "rad",
                },
        }));

        auto first = document->save(path, save_options(210, 1100));
        ASSERT_TRUE(first) << lfs::format_for_developer(first.error());
        auto first_reader = ProjectReader::open(path);
        ASSERT_TRUE(first_reader);
        const ChunkInfo first_refs =
            *first_reader->find(FOURCC_REFS, project_uuid);
        auto first_bytes = first_reader->read_chunk(first_refs);
        ASSERT_TRUE(first_bytes);

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        auto records = reopened->references().records();
        ASSERT_TRUE(records);
        ASSERT_EQ(records->size(), 3u);
        EXPECT_TRUE(std::ranges::all_of(
            *records,
            [](const ReferenceRecord& record) {
                return record.unresolved;
            }));
        auto rad_node = reopened->scene_graph().find(rad_node_uuid);
        ASSERT_TRUE(rad_node);
        ASSERT_TRUE(*rad_node);
        ASSERT_TRUE((*rad_node)->payload);
        EXPECT_EQ((*rad_node)->payload->reference_uuid,
                  rad_reference_uuid);

        const std::array additional{
            ReferenceOwnerBinding{
                .reference_uuid = environment_uuid,
                .chapter = "VIEW",
                .owner_uuid = std::nullopt,
                .field = "environment_reference",
            },
        };
        auto reverse =
            reopened->reverse_reference_index(additional);
        ASSERT_TRUE(reverse)
            << lfs::format_for_developer(reverse.error());
        EXPECT_EQ(reverse->at(dataset_uuid).front().chapter, "PROJ");
        EXPECT_EQ(reverse->at(rad_reference_uuid).front().chapter, "SCNG");
        EXPECT_EQ(reverse->at(rad_reference_uuid).front().owner_uuid,
                  rad_node_uuid);
        EXPECT_EQ(reverse->at(environment_uuid).front().chapter, "VIEW");

        auto second = reopened->save(path, save_options(220, 1200));
        ASSERT_TRUE(second)
            << lfs::format_for_developer(second.error());
        EXPECT_EQ(second->rewritten_chunks, 1u);
        auto second_reader = ProjectReader::open(path);
        ASSERT_TRUE(second_reader);
        const ChunkInfo* second_refs =
            second_reader->find(FOURCC_REFS, project_uuid);
        ASSERT_NE(second_refs, nullptr);
        EXPECT_EQ(second_refs->source_generation, 1u);
        EXPECT_EQ(second_refs->header_offset, first_refs.header_offset);
        auto second_bytes = second_reader->read_chunk(*second_refs);
        ASSERT_TRUE(second_bytes);
        EXPECT_EQ(*second_bytes, *first_bytes);

        auto relink_document = require_result_ptr(ProjectDocument::open(path));
        const auto before =
            relink_document->references().find(dataset_uuid);
        ASSERT_TRUE(before);
        auto relink = relink_document->edit_references().relink(
            dataset_uuid,
            ReferenceLocator{
                .preferred = "../still-absent",
                .base = LocatorBase::Project,
            },
            temporary.path / "does-not-exist");
        EXPECT_FALSE(relink);
        const auto after =
            relink_document->references().find(dataset_uuid);
        ASSERT_TRUE(after);
        EXPECT_EQ(*after, *before);
    }

    TEST(ProjectDocumentTest, AutosaveWriterUsesBoundedNativeSidecarNames) {
        TemporaryDirectory temporary;
        std::vector<std::string> names;
        for (size_t length = 247; length <= 255; ++length)
            names.push_back(std::string(length - 6, 'x') + ".licht");
#ifndef _WIN32
        names.emplace_back("caf\xe9.licht");
        names.emplace_back("caf\xe8.licht");
        names.push_back(std::string(248, 'x') + "\xe9.licht");
        names.push_back(std::string(248, 'x') + "\xe8.licht");
#endif
        std::unordered_set<std::string> locks;
        std::unordered_set<std::string> sidecars;
        for (const auto& name : names) {
            SCOPED_TRACE(name.size());
            const auto master = temporary.path / fs::path(name);
            const auto sidecar = autosave_sidecar_path(master);
            EXPECT_TRUE(locks.insert(detail::project_lock_path(master).filename().string()).second);
            EXPECT_TRUE(sidecars.insert(sidecar.filename().string()).second);
            if (master.filename().native().size() + 9 <= 255) {
                auto expected = master;
                expected += ".autosave";
                EXPECT_EQ(sidecar, expected);
            }
            write_phase_a_fixture(master);
            auto base = require_result(ProjectReader::open(master));
            auto document = require_result_ptr(ProjectDocument::open(master));
            require_status(document->edit_view().dom().set("recovery_marker", std::string{"native-name"}));
            auto saved = document->save_autosave(sidecar, ProjectDocumentAutosaveOptions{
                                                              .file_uuid = fixed_uuid(981),
                                                              .base_explicit_commit_uuid = base.commit().commit_uuid,
                                                              .autosave_sequence = 1,
                                                              .snapshot_uuid = fixed_uuid(980),
                                                              .index_compression = IndexCompression::StoredForDeterministicTests,
                                                              .disk_reserve_bytes = 0,
                                                          });
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
            auto overlay = require_result(ProjectReader::open(sidecar));
            EXPECT_EQ(overlay.superblock().role, ContainerRole::AutosaveSidecar);
            EXPECT_EQ(overlay.superblock().base_explicit_commit_uuid, base.commit().commit_uuid);
            require_status(overlay.verify_all());
            auto unchanged = require_result(ProjectReader::open(master));
            EXPECT_EQ(unchanged.commit().commit_uuid, base.commit().commit_uuid);
        }
    }

    TEST(ProjectDocumentTest,
         AutosaveIsCompleteBoundOverlayAndDoesNotMutateMasterOrDirtyState) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "recovery.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        const fs::path recovered =
            temporary.path / "recovered.licht";
        write_phase_a_fixture(master);

        const auto master_before =
            read_file_bytes(master);
        ProjectReader base =
            ProjectReader::open(master).value();
        auto document = require_result_ptr(ProjectDocument::open(master));
        require_status(
            document->edit_view().dom().set(
                "recovery_marker",
                std::string{"autosaved"}));
        const auto dirty_epoch =
            document->dirty_epoch();
        ASSERT_GT(dirty_epoch, 0u);

        const Uuid snapshot_uuid =
            fixed_uuid(980);
        auto saved = document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(981),
                .base_explicit_commit_uuid =
                    base.commit().commit_uuid,
                .autosave_sequence = 7,
                .snapshot_uuid = snapshot_uuid,
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        EXPECT_EQ(read_file_bytes(master),
                  master_before);
        EXPECT_TRUE(document->dirty());
        EXPECT_EQ(document->dirty_epoch(),
                  dirty_epoch);

        ProjectReader overlay =
            ProjectReader::open(sidecar).value();
        EXPECT_EQ(
            overlay.superblock().role,
            ContainerRole::AutosaveSidecar);
        EXPECT_EQ(
            overlay.superblock()
                .base_explicit_commit_uuid,
            base.commit().commit_uuid);
        EXPECT_EQ(
            overlay.superblock().autosave_sequence,
            7u);
        EXPECT_EQ(
            overlay.superblock()
                .sidecar_snapshot_uuid,
            snapshot_uuid);
        EXPECT_EQ(
            overlay.commit().kind,
            CommitKind::Autosave);
        require_status(overlay.verify_all());

        for (const auto& base_row : base.chunks()) {
            if (base_row.row_kind != RowKind::Live) {
                continue;
            }
            const auto found = std::ranges::find(
                overlay.chunks(), base_row.key,
                &ChunkInfo::key);
            ASSERT_NE(found, overlay.chunks().end())
                << base_row.key_string();
            EXPECT_TRUE(
                found->row_kind == RowKind::Live ||
                found->row_kind ==
                    RowKind::SidecarBaseReference ||
                found->row_kind ==
                    RowKind::Tombstone);
        }

        auto inspection =
            inspect_autosave_recovery(master);
        ASSERT_TRUE(inspection)
            << lfs::format_for_developer(
                   inspection.error());
        EXPECT_EQ(
            inspection->disposition,
            RecoveryDisposition::Offer);
        EXPECT_EQ(
            inspection->selected_path,
            std::optional<fs::path>{sidecar});
        require_status(materialize_recovered_project(
            master, sidecar, recovered));
        ProjectReader materialized =
            ProjectReader::open(recovered).value();
        require_status(materialized.verify_all());
        const auto* overlay_view =
            overlay.find(FOURCC_VIEW,
                         base.superblock()
                             .project_uuid);
        const auto* recovered_view =
            materialized.find(
                FOURCC_VIEW,
                base.superblock().project_uuid);
        ASSERT_NE(overlay_view, nullptr);
        ASSERT_NE(recovered_view, nullptr);
        const auto overlay_view_bytes =
            overlay.read_chunk(*overlay_view);
        const auto recovered_view_bytes =
            materialized.read_chunk(
                *recovered_view);
        ASSERT_TRUE(overlay_view_bytes);
        ASSERT_TRUE(recovered_view_bytes);
        EXPECT_EQ(
            *overlay_view_bytes,
            *recovered_view_bytes);

        {
            auto held = ProjectWriter::append(
                master,
                AppendOptions{
                    .disk_reserve_bytes = 0,
                });
            ASSERT_TRUE(held)
                << lfs::format_for_developer(
                       held.error());
            auto locked_save =
                document->save_autosave(
                    sidecar,
                    ProjectDocumentAutosaveOptions{
                        .file_uuid =
                            fixed_uuid(982),
                        .base_explicit_commit_uuid =
                            base.commit()
                                .commit_uuid,
                        .autosave_sequence = 8,
                        .snapshot_uuid =
                            fixed_uuid(983),
                        .index_compression =
                            IndexCompression::
                                StoredForDeterministicTests,
                        .disk_reserve_bytes = 0,
                    });
            ASSERT_FALSE(locked_save);
            EXPECT_EQ(
                locked_save.error().code(),
                lfs::ErrorCode::Unavailable);
        }

        auto explicit_save =
            document->save(
                master, save_options(984, 300));
        ASSERT_TRUE(explicit_save)
            << lfs::format_for_developer(
                   explicit_save.error());
        auto stale =
            inspect_autosave_recovery(master);
        ASSERT_TRUE(stale)
            << lfs::format_for_developer(
                   stale.error());
        EXPECT_EQ(
            stale->disposition,
            RecoveryDisposition::StaleDeleted);
        EXPECT_FALSE(fs::exists(sidecar));
    }

    TEST(ProjectDocumentTest,
         AutosaveSidecarCreateRejectsStaleBaseAndAcceptsRefreshedBase) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "stale-base.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        write_phase_a_fixture(master);

        auto held = require_result_ptr(
            ProjectDocument::open(master));
        ASSERT_TRUE(held->source_commit_uuid());
        const auto stale_base =
            *held->source_commit_uuid();
        require_status(
            held->edit_view().dom().set(
                "stale_base_marker",
                std::string{"held"}));

        {
            auto advanced = require_result_ptr(
                ProjectDocument::open(master));
            require_status(
                advanced->edit_view().dom().set(
                    "trainer_append_marker",
                    std::string{"generation-2"}));
            auto advanced_save = advanced->save(
                master, save_options(9970, 1600));
            ASSERT_TRUE(advanced_save)
                << lfs::format_for_developer(
                       advanced_save.error());
        }
        ProjectReader disk =
            require_result(ProjectReader::open(master));
        EXPECT_NE(
            disk.commit().commit_uuid, stale_base);
        EXPECT_EQ(
            *held->source_commit_uuid(), stale_base);

        auto stale = held->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9971),
                .base_explicit_commit_uuid =
                    stale_base,
                .autosave_sequence = 1,
                .snapshot_uuid = fixed_uuid(9972),
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_FALSE(stale);
        EXPECT_EQ(
            stale.error().code(),
            lfs::ErrorCode::FailedPrecondition);
        const auto stale_formatted =
            lfs::format_for_developer(stale.error());
        EXPECT_NE(
            stale_formatted.find(
                "The autosave base changed before publication."),
            std::string::npos)
            << stale_formatted;

        auto refreshed = require_result_ptr(
            ProjectDocument::open(master));
        ASSERT_TRUE(refreshed->source_commit_uuid());
        EXPECT_EQ(
            *refreshed->source_commit_uuid(),
            disk.commit().commit_uuid);
        require_status(
            refreshed->edit_view().dom().set(
                "refreshed_base_marker",
                std::string{"ok"}));
        auto published = refreshed->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9973),
                .base_explicit_commit_uuid =
                    *refreshed->source_commit_uuid(),
                .autosave_sequence = 1,
                .snapshot_uuid = fixed_uuid(9974),
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(published)
            << lfs::format_for_developer(
                   published.error());
        EXPECT_TRUE(fs::is_regular_file(sidecar));
        ProjectReader overlay =
            require_result(ProjectReader::open(sidecar));
        EXPECT_EQ(
            overlay.superblock()
                .base_explicit_commit_uuid,
            disk.commit().commit_uuid);
    }

    LazyChunkValue make_autosave_checkpoint_payload_at(
        const Uuid& checkpoint_uuid,
        const int iteration,
        const std::size_t count = 2) {
        auto model = make_splat(count);
        if (count > 2) {
            // Deterministic, poorly compressible coordinates make CKPT larger
            // than the fixed container front matter in publication tests.
            std::vector<float> coordinates(count * 3);
            std::uint32_t state = 1234567;
            for (auto& value : coordinates) {
                state = state * 1664525u + 1013904223u;
                value = static_cast<float>(state >> 8) / 16777216.0f;
            }
            model->means() = Tensor::from_vector(coordinates, {count, std::size_t{3}}, Device::CPU);
        }
        lfs::training::MCMC strategy(*model);
        lfs::core::param::TrainingParameters parameters;
        parameters.optimization =
            lfs::core::param::OptimizationParameters::
                mcmc_defaults();
        parameters.optimization.sh_degree = 0;
        parameters.optimization.max_cap = static_cast<int>(count);
        strategy.initialize(parameters.optimization);
        std::ostringstream stream(
            std::ios::binary | std::ios::out);
        (void)require_result(
            lfs::training::serialize_checkpoint(
                stream, iteration, strategy, parameters,
                nullptr, nullptr, nullptr));
        const auto encoded = stream.str();
        std::vector<std::byte> bytes(encoded.size());
        std::memcpy(
            bytes.data(), encoded.data(), encoded.size());
        auto payload = LazyChunkValue::from_owned(
            std::move(bytes), checkpoint_uuid);
        return require_result(std::move(payload));
    }

    LazyChunkValue make_autosave_checkpoint_payload(
        const Uuid& checkpoint_uuid) {
        return make_autosave_checkpoint_payload_at(checkpoint_uuid, 11);
    }

    void install_bound_autosave_checkpoint(
        ProjectDocument& document,
        const Uuid& training_uuid,
        const Uuid& checkpoint_uuid) {
        const Uuid root_uuid = fixed_uuid(951);
        require_status(
            document.edit_scene_graph().upsert_node(
                SceneNodeRecord{
                    .uuid = training_uuid,
                    .type = "splat",
                    .name = "Training",
                    .parent_uuid = root_uuid,
                    .child_order = 3,
                    .payload =
                        PayloadBinding{
                            .fourcc = "CKPT",
                            .instance_uuid =
                                checkpoint_uuid,
                            .source_kind = "training",
                        },
                }));
        require_status(
            document.edit_scene_graph()
                .set_training_model_uuid(training_uuid));
        require_status(document.set_checkpoint(
            checkpoint_uuid,
            make_autosave_checkpoint_payload(
                checkpoint_uuid)));
    }

    TEST_F(ProjectDocumentCudaTest,
           AutosaveRejectsMismatchedSnapshotWhenCheckpointPresent) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "ckpt-mismatch.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        write_phase_a_fixture(master);
        ProjectReader base =
            require_result(ProjectReader::open(master));
        auto document =
            require_result_ptr(ProjectDocument::open(master));
        const Uuid checkpoint_uuid = fixed_uuid(9901);
        install_bound_autosave_checkpoint(
            *document, fixed_uuid(9900), checkpoint_uuid);
        require_status(
            document->edit_view().dom().set(
                "ckpt_mismatch_marker",
                std::string{"dirty"}));
        auto saved = document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9902),
                .base_explicit_commit_uuid =
                    base.commit().commit_uuid,
                .autosave_sequence = 1,
                .snapshot_uuid = fixed_uuid(9903),
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_FALSE(saved);
        EXPECT_EQ(
            saved.error().code(),
            lfs::ErrorCode::FailedPrecondition);
        const auto formatted =
            lfs::format_for_developer(saved.error());
        EXPECT_NE(
            formatted.find("commit.snapshot_uuid"),
            std::string::npos)
            << formatted;
    }

    TEST_F(ProjectDocumentCudaTest,
           AutosaveAdoptsCheckpointSnapshotWhenSnapshotUuidNil) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "ckpt-adopt.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        write_phase_a_fixture(master);
        ProjectReader base =
            require_result(ProjectReader::open(master));
        auto document =
            require_result_ptr(ProjectDocument::open(master));
        const Uuid checkpoint_uuid = fixed_uuid(9911);
        install_bound_autosave_checkpoint(
            *document, fixed_uuid(9910), checkpoint_uuid);
        require_status(
            document->edit_view().dom().set(
                "ckpt_adopt_marker",
                std::string{"dirty"}));
        auto saved = document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9912),
                .base_explicit_commit_uuid =
                    base.commit().commit_uuid,
                .autosave_sequence = 1,
                .snapshot_uuid = {},
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        ProjectReader overlay =
            require_result(ProjectReader::open(sidecar));
        EXPECT_EQ(
            overlay.commit().snapshot_uuid,
            checkpoint_uuid);
        EXPECT_EQ(
            overlay.superblock().sidecar_snapshot_uuid,
            checkpoint_uuid);
        EXPECT_EQ(
            saved->snapshot_uuid, checkpoint_uuid);
    }

    TEST(ProjectDocumentTest,
         AutosaveMintsSnapshotWhenNoCheckpointAndSnapshotUuidNil) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "mint-snapshot.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        write_phase_a_fixture(master);
        ProjectReader base =
            require_result(ProjectReader::open(master));
        auto document =
            require_result_ptr(ProjectDocument::open(master));
        require_status(
            document->edit_view().dom().set(
                "mint_snapshot_marker",
                std::string{"dirty"}));
        auto saved = document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9921),
                .base_explicit_commit_uuid =
                    base.commit().commit_uuid,
                .autosave_sequence = 1,
                .snapshot_uuid = {},
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        ProjectReader overlay =
            require_result(ProjectReader::open(sidecar));
        EXPECT_FALSE(
            overlay.commit().snapshot_uuid.is_nil());
        EXPECT_EQ(
            overlay.superblock().sidecar_snapshot_uuid,
            overlay.commit().snapshot_uuid);
        EXPECT_EQ(
            saved->snapshot_uuid,
            overlay.commit().snapshot_uuid);
    }

    TEST_F(ProjectDocumentCudaTest,
           UnboundCheckpointRemainsLiveWhenCapturedSceneHasNoBinding) {
        const auto training_uuid = fixed_uuid(9970);
        const auto checkpoint_uuid = fixed_uuid(9971);
        auto document = make_empty_document(fixed_uuid(9972), 100);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload = PayloadBinding{
                    .fourcc = "CKPT",
                    .instance_uuid = checkpoint_uuid,
                    .source_kind = "training",
                },
            }));
        require_status(
            document->edit_scene_graph().set_training_model_uuid(
                training_uuid));
        require_status(document->set_checkpoint(
            checkpoint_uuid,
            make_autosave_checkpoint_payload(checkpoint_uuid)));
        ASSERT_EQ(document->checkpoint_uuids().size(), 1u);

        document->edit_scene_graph() = SceneGraphChapter{};
        Scene live;
        auto before_prune = document->stage_hydration(live);
        ASSERT_TRUE(before_prune)
            << lfs::format_for_developer(before_prune.error());
        EXPECT_EQ(document->checkpoint_uuids().size(), 1u);
        const auto bound = document->bound_checkpoint_uuid();
        ASSERT_TRUE(bound);
        EXPECT_FALSE(*bound);

        TemporaryDirectory temporary;
        const auto path =
            temporary.path / "ckpt-omit-prune.licht";
        (void)require_result(
            document->save(path, save_options(9973, 200)));
        auto reopened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_EQ(reopened->checkpoint_uuids().size(), 1u);
        const auto reopened_bound = reopened->bound_checkpoint_uuid();
        ASSERT_TRUE(reopened_bound);
        EXPECT_FALSE(*reopened_bound);
    }

    TEST_F(ProjectDocumentCudaTest,
           BoundCheckpointSurvivesWhenCapturedSceneStillBindsIt) {
        const auto training_uuid = fixed_uuid(9974);
        const auto checkpoint_uuid = fixed_uuid(9975);
        auto document = make_empty_document(fixed_uuid(9976), 100);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload = PayloadBinding{
                    .fourcc = "CKPT",
                    .instance_uuid = checkpoint_uuid,
                    .source_kind = "training",
                },
            }));
        require_status(
            document->edit_scene_graph().set_training_model_uuid(
                training_uuid));
        require_status(document->set_checkpoint(
            checkpoint_uuid,
            make_autosave_checkpoint_payload(checkpoint_uuid)));

        std::unordered_set<Uuid> bound;
        if (const auto nodes = document->scene_graph().nodes();
            nodes) {
            for (const auto& node : *nodes) {
                if (node.payload && node.payload->fourcc == "CKPT") {
                    bound.insert(node.payload->instance_uuid);
                }
            }
        }
        for (const auto& uuid : document->checkpoint_uuids()) {
            if (!bound.contains(uuid)) {
                static_cast<void>(document->remove_checkpoint(uuid));
            }
        }
        ASSERT_EQ(document->checkpoint_uuids().size(), 1u);
        EXPECT_EQ(document->checkpoint_uuids().front(), checkpoint_uuid);
    }

    TEST_F(ProjectDocumentCudaTest,
           CheckpointHistorySurvivesSaveAsAndCompaction) {
        TemporaryDirectory temporary;
        const auto master = temporary.path / "history-master.licht";
        const auto copy = temporary.path / "history-copy.licht";
        const Uuid training_uuid = fixed_uuid(9980);
        const Uuid first_uuid = fixed_uuid(9981);
        const Uuid current_uuid = fixed_uuid(9982);
        auto document = make_empty_document(fixed_uuid(9983), 100);
        install_bound_autosave_checkpoint(
            *document, training_uuid, first_uuid);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload = PayloadBinding{
                    .fourcc = "CKPT",
                    .instance_uuid = current_uuid,
                    .source_kind = "training",
                },
            }));
        require_status(document->set_checkpoint(
            current_uuid,
            make_autosave_checkpoint_payload_at(current_uuid, 22)));
        auto master_options = save_options(9984, 200);
        master_options.commit.snapshot_uuid = current_uuid;
        ASSERT_TRUE(document->save(master, master_options));

        auto reopened = require_result_ptr(ProjectDocument::open(master));
        EXPECT_EQ(reopened->checkpoint_uuids().size(), 2u);
        const auto bound = require_result(reopened->bound_checkpoint_uuid());
        ASSERT_TRUE(bound);
        EXPECT_EQ(*bound, current_uuid);

        auto foreign = make_empty_document(fixed_uuid(9989), 250);
        ASSERT_TRUE(foreign->save(copy, save_options(9990, 250)));
        auto copy_options = save_options(9985, 300);
        copy_options.commit.snapshot_uuid = current_uuid;
        copy_options.allow_existing_destination_replacement = true;
        ASSERT_TRUE(reopened->save_as(copy, copy_options));
        ASSERT_TRUE(ProjectWriter::compact(
            copy,
            CompactionOptions{
                .new_file_uuid = fixed_uuid(9986),
                .commit_uuid = fixed_uuid(9987),
                .snapshot_uuid = current_uuid,
                .creation_time_unix_ns = 400,
                .wallclock_unix_ns = 500,
                .disk_reserve_bytes = 0,
            }));
        auto compacted = require_result_ptr(ProjectDocument::open(copy));
        EXPECT_EQ(compacted->checkpoint_uuids().size(), 2u);
        EXPECT_NE(compacted->find_checkpoint(first_uuid), nullptr);
        EXPECT_NE(compacted->find_checkpoint(current_uuid), nullptr);
        EXPECT_EQ(
            require_result(compacted->bound_checkpoint_uuid()),
            std::optional(current_uuid));
    }

    TEST_F(ProjectDocumentCudaTest, CheckpointHistoryHasNoImplicitLimit) {
        auto document = make_empty_document(fixed_uuid(9988), 100);
        for (int iteration = 1; iteration <= 24; ++iteration) {
            const auto uuid = fixed_uuid(9988 + iteration);
            require_status(document->set_checkpoint(uuid,
                                                    make_autosave_checkpoint_payload_at(uuid, iteration)));
        }
        EXPECT_EQ(document->checkpoint_uuids().size(), 24u);
        EXPECT_NE(document->find_checkpoint(fixed_uuid(9989)), nullptr);
    }

    std::unique_ptr<ProjectDocument> make_retention_document(const Uuid& uuid, const std::uint64_t created_at) {
        auto document = make_empty_document(uuid, created_at);
        require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = fixed_uuid(951),
            .type = "group",
            .name = "Scene",
            .child_order = 0}));
        return document;
    }

    void install_retention_checkpoint(ProjectDocument& document, const Uuid& model, const Uuid& checkpoint) {
        const auto nodes = require_result(document.scene_graph().nodes());
        const auto existing = std::ranges::find(nodes, model, &SceneNodeRecord::uuid);
        const auto root = fixed_uuid(951);
        const auto order = existing != nodes.end() ? existing->child_order : static_cast<int>(std::ranges::count_if(nodes, [&](const auto& node) { return node.parent_uuid == root; }));
        require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = model,
            .type = "splat",
            .name = "Training",
            .parent_uuid = root,
            .child_order = order,
            .payload = PayloadBinding{.fourcc = "CKPT", .instance_uuid = checkpoint, .source_kind = "training"}}));
        require_status(document.edit_scene_graph().set_training_model_uuid(model));
        require_status(document.set_checkpoint(checkpoint, make_autosave_checkpoint_payload(checkpoint)));
    }

    // Every assertion below reopens the durable file, so in-memory pruning alone
    // cannot satisfy the retention contract.
    TEST_F(ProjectDocumentCudaTest, CheckpointRetentionDefaultHistoryRebindAndModelChange) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "retention.licht";
        auto document = make_retention_document(fixed_uuid(22000), 100);
        const auto model = fixed_uuid(22001);
        const auto first = fixed_uuid(22002);
        const auto second = fixed_uuid(22003);
        const auto third = fixed_uuid(22004);
        const auto fourth = fixed_uuid(22005);
        const auto save = [&](const Uuid& checkpoint, int tag, bool keep = false) {
            auto options = save_options(tag, tag);
            options.commit.snapshot_uuid = checkpoint;
            options.keep_all_checkpoints = keep;
            return require_result(document->save(path, options));
        };
        install_retention_checkpoint(*document, model, first);
        save(first, 22100, true);
        install_retention_checkpoint(*document, model, second);
        save(second, 22101, true);
        auto preserved = require_result(ProjectReader::open(path));
        const auto first_bytes = require_result(preserved.read_chunk(*preserved.find(FOURCC_CKPT, first)));
        install_retention_checkpoint(*document, model, third);
        save(third, 22102);
        auto reopened = require_result(ProjectDocument::open(path));
        EXPECT_EQ(reopened.checkpoint_uuids().size(), 2u);
        EXPECT_NE(reopened.find_checkpoint(first), nullptr);
        EXPECT_EQ(reopened.find_checkpoint(second), nullptr);
        // An explicit rebind and a metadata-only save do not prune either CKPT.
        auto nodes = require_result(document->scene_graph().nodes());
        for (auto node : nodes) {
            if (node.uuid == model) {
                node.payload->instance_uuid = first;
                require_status(document->edit_scene_graph().upsert_node(node));
            }
        }
        save(first, 22103);
        EXPECT_EQ(require_result(ProjectDocument::open(path)).checkpoint_uuids().size(), 2u);
        install_retention_checkpoint(*document, model, fourth);
        save(fourth, 22104);
        reopened = require_result(ProjectDocument::open(path));
        EXPECT_EQ(reopened.find_checkpoint(first), nullptr);
        EXPECT_NE(reopened.find_checkpoint(third), nullptr);
        // Changing the training model does not establish supersession.
        const auto other = fixed_uuid(22006);
        (void)require_result(document->edit_scene_graph().remove_node(model));
        install_retention_checkpoint(*document, fixed_uuid(22007), other);
        save(other, 22105);
        reopened = require_result(ProjectDocument::open(path));
        EXPECT_EQ(reopened.checkpoint_uuids().size(), 3u);
        EXPECT_NE(reopened.find_checkpoint(fourth), nullptr);
        // The retained pre-rewrite reader still owns its original file bytes.
        EXPECT_EQ(require_result(preserved.read_chunk(*preserved.find(FOURCC_CKPT, first))), first_bytes);
        require_status(reopened.source_reader()->verify_all());
    }

    TEST_F(ProjectDocumentCudaTest, CheckpointRetentionPreservesSharedBinding) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "shared.licht";
        auto document = make_retention_document(fixed_uuid(22800), 100);
        const auto first = fixed_uuid(22801), next = fixed_uuid(22802), model = fixed_uuid(22803);
        install_retention_checkpoint(*document, model, first);
        auto options = save_options(22804, 200);
        options.commit.snapshot_uuid = first;
        (void)require_result(document->save(path, options));
        auto nodes = require_result(document->scene_graph().nodes());
        auto other = *std::ranges::find(nodes, model, &SceneNodeRecord::uuid);
        other.uuid = fixed_uuid(22805);
        other.name = "Retained instance";
        // A preserved non-geometry node can carry a forward-compatible binding.
        // Only the active training splat may use CKPT as geometry authority.
        other.type = "group";
        other.child_order = 1;
        require_status(document->edit_scene_graph().upsert_node(other));
        install_retention_checkpoint(*document, model, next);
        options = save_options(22806, 300);
        options.commit.snapshot_uuid = next;
        (void)require_result(document->save(path, options));
        auto reopened = require_result(ProjectDocument::open(path));
        EXPECT_EQ(reopened.checkpoint_uuids().size(), 2u);
        EXPECT_NE(reopened.find_checkpoint(first), nullptr);
    }

    TEST_F(ProjectDocumentCudaTest, CheckpointRetentionLargeEmbeddedPayloadDefersRewrite) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "embedded.licht";
        const auto asset = temporary.path / "frame.bin";
        const std::vector<std::byte> bytes(3 * 1024 * 1024, std::byte{0x42});
        write_file_bytes(asset, bytes);
        auto document = make_retention_document(fixed_uuid(22900), 100);
        bind_dataset(*document, temporary.path);
        (void)require_result(document->save(path, save_options(22901, 200)));
        const EmbeddedDatasetEntry entry{.rel_path = "images/frame.bin", .kind = "image", .chunk_uuid = fixed_uuid(22902), .bytes = bytes.size(), .xxh3_128 = xxh3_128(bytes)};
        const EmbeddedDatasetManifest manifest{.schema_version = 1, .images_folder = "images", .complete = false, .entries = {entry}};
        const std::array sources{DatasetEmbedSource{.entry = entry, .source_path = asset}};
        (void)require_result(document->embed_dataset_batch(manifest, sources, save_options(22903, 300)));
        const auto model = fixed_uuid(22904);
        for (int i = 0; i < 3; ++i) {
            const auto checkpoint = fixed_uuid(22910 + i);
            install_retention_checkpoint(*document, model, checkpoint);
            auto options = save_options(22920 + i, 400 + i);
            options.commit.snapshot_uuid = checkpoint;
            options.regenerate_dataset_preview = false;
            const auto result = require_result(document->save(path, options));
            EXPECT_FALSE(result.rewrote_container);
            auto reopened = require_result(ProjectDocument::open(path));
            EXPECT_EQ(reopened.checkpoint_uuids().size(), 1u);
            const auto* row = reopened.source_reader()->find(FOURCC_DSRC, entry.chunk_uuid);
            ASSERT_NE(row, nullptr);
            EXPECT_EQ(require_result(reopened.source_reader()->read_chunk(*row)), bytes);
        }
    }

    TEST_F(ProjectDocumentCudaTest, CheckpointRetentionDominantCheckpointRewritesAndPlateaus) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "plateau.licht";
        auto document = make_retention_document(fixed_uuid(23000), 100);
        const auto model = fixed_uuid(23001);
        std::uint64_t first_size = 0;
        for (int i = 0; i < 4; ++i) {
            const auto checkpoint = fixed_uuid(23010 + i);
            install_retention_checkpoint(*document, model, checkpoint);
            require_status(document->set_checkpoint(checkpoint,
                                                    make_autosave_checkpoint_payload_at(checkpoint, 11, 65536)));
            auto options = save_options(23020 + i, 200 + i);
            options.commit.snapshot_uuid = checkpoint;
            const auto result = require_result(document->save(path, options));
            auto reopened = require_result(ProjectDocument::open(path));
            const auto stats = require_result(project_storage_stats(*reopened.source_reader()));
            EXPECT_EQ(reopened.checkpoint_uuids().size(), 1u);
            if (i == 0) {
                first_size = stats.physical_bytes;
            } else {
                EXPECT_TRUE(result.rewrote_container);
                EXPECT_GE(result.superseded_checkpoint_bytes, result.resulting_live_bytes / 2);
                EXPECT_LE(stats.physical_bytes, first_size + 4096);
            }
            require_status(reopened.source_reader()->verify_all());
        }
    }

    TEST_F(ProjectDocumentCudaTest, CheckpointRetentionKeepAllPersistsBeyondSixteenSaves) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "all.licht";
        auto document = make_retention_document(fixed_uuid(22200), 100);
        auto parameters = require_result(document->parameters().snapshot());
        parameters.mcmc_current.keep_all_checkpoints = true;
        parameters.active_strategy = "mcmc";
        require_status(document->edit_parameters().set_snapshot(parameters));
        for (int i = 0; i < 22; ++i) {
            const auto checkpoint = fixed_uuid(22300 + i);
            install_retention_checkpoint(*document, fixed_uuid(22201), checkpoint);
            auto options = save_options(22400 + i, 200 + i);
            options.commit.snapshot_uuid = checkpoint;
            (void)require_result(document->save(path, options));
            document = require_result_ptr(ProjectDocument::open(path));
            EXPECT_EQ(document->checkpoint_uuids().size(), i + 1);
            EXPECT_TRUE(require_result(document->parameters().checkpoint_retention("mcmc")));
        }
        auto metadata = save_options(22450, 500);
        metadata.commit.snapshot_uuid = *require_result(document->bound_checkpoint_uuid());
        metadata.keep_all_checkpoints = false;
        require_status(document->set_license(ProjectLicense{"CC BY", "Retained history"}));
        (void)require_result(document->save(path, metadata));
        EXPECT_EQ(require_result(ProjectDocument::open(path)).checkpoint_uuids().size(), 22u);
    }

    void make_retention_dead_bytes(ProjectDocument& document, const fs::path& path, const Uuid& checkpoint) {
        // Valid retained JSON with low compressibility makes the next save select
        // rewriting without requiring a large GPU model in a publication test.
        std::string padding(256 * 1024, 'a');
        std::uint32_t state = 1234567;
        for (auto& value : padding) {
            state = state * 1664525u + 1013904223u;
            value = static_cast<char>('a' + ((state >> 16) % 26));
        }
        require_status(document.edit_view().dom().set("retention_test_padding", padding));
        auto options = save_options(22500, 300);
        options.commit.snapshot_uuid = checkpoint;
        (void)require_result(document.save(path, options));
        require_status(document.edit_view().dom().set("retention_test_padding", std::string{}));
        options = save_options(22501, 301);
        options.commit.snapshot_uuid = checkpoint;
        (void)require_result(document.save(path, options));
    }

    TEST_F(ProjectDocumentCudaTest, CheckpointRetentionPublicationThresholdAndConflict) {
        EXPECT_FALSE(checkpoint_rewrite_required(9, 40, 100));
        EXPECT_TRUE(checkpoint_rewrite_required(10, 40, 100));
        EXPECT_FALSE(checkpoint_rewrite_required(10, 40, 101));
        EXPECT_TRUE(checkpoint_rewrite_required(UINT64_MAX, UINT64_MAX, UINT64_MAX));
        for (const bool rewrite : {false, true}) {
            TemporaryDirectory temporary;
            const auto path = temporary.path / "choice.licht";
            auto document = make_retention_document(fixed_uuid(22600), 100);
            const auto first = fixed_uuid(22601), next = fixed_uuid(22602), model = fixed_uuid(22603);
            const auto historical = fixed_uuid(22604);
            install_retention_checkpoint(*document, model, first);
            require_status(document->set_checkpoint(historical, make_autosave_checkpoint_payload_at(historical, 3)));
            auto options = save_options(22610, 200);
            options.commit.snapshot_uuid = first;
            const auto preview = one_pixel_png();
            options.preview_png = preview;
            (void)require_result(document->save(path, options));
            if (rewrite)
                make_retention_dead_bytes(*document, path, first);
            auto held_reader = document->source_reader()->share();
            const auto history_before = require_result(held_reader.read_chunk(*held_reader.find(FOURCC_CKPT, historical)));
            const auto* thumbnail = held_reader.find(FOURCC_THMB, document->project_uuid());
            ASSERT_NE(thumbnail, nullptr);
            const auto stored_bytes = [&] {
                std::vector<std::byte> bytes(thumbnail->stored_bytes);
                require_status(held_reader.read_stored_at(*thumbnail, 0, bytes));
                return bytes;
            };
            const auto mapped_before = stored_bytes();
            install_retention_checkpoint(*document, model, next);
            options = save_options(22611, 400);
            options.commit.snapshot_uuid = next;
            const auto result = require_result(document->save(path, options));
            EXPECT_EQ(result.rewrote_container, rewrite);
            auto reopened = require_result(ProjectDocument::open(path));
            EXPECT_EQ(reopened.checkpoint_uuids().size(), 2u);
            EXPECT_EQ(reopened.find_checkpoint(first), nullptr);
            EXPECT_NE(reopened.find_checkpoint(next), nullptr);
            ASSERT_NE(reopened.find_checkpoint(historical), nullptr);
            EXPECT_EQ(require_result(reopened.source_reader()->read_chunk(*reopened.source_reader()->find(FOURCC_CKPT, historical))), history_before);
            require_status(held_reader.verify_all());
            EXPECT_EQ(stored_bytes(), mapped_before);
            require_status(reopened.source_reader()->verify_all());
            // A pathname removed between captures is recreated from the reader.
            ASSERT_TRUE(lfs::core::native_fs::remove(path));
            options = save_options(22612, 500);
            options.commit.snapshot_uuid = next;
            EXPECT_TRUE(require_result(document->save(path, options)).rewrote_container);
            auto unrelated = make_retention_document(fixed_uuid(22620), 100);
            ASSERT_TRUE(lfs::core::native_fs::remove(path));
            (void)require_result(unrelated->save(path, save_options(22621, 600)));
            const auto foreign = read_file_bytes(path);
            options = save_options(22613, 700);
            options.commit.snapshot_uuid = next;
            EXPECT_FALSE(document->save(path, options));
            EXPECT_EQ(read_file_bytes(path), foreign);
        }
    }

    // A save reads only the bound checkpoint's header, so the retention rules
    // can be tested without a GPU-made model: a valid header, then noise.
    void install_header_only_checkpoint(ProjectDocument& document, const Uuid& model, const Uuid& checkpoint,
                                        const std::size_t bytes, std::uint32_t seed) {
        std::vector<std::byte> payload(bytes);
        for (auto& value : payload) {
            seed = seed * 1664525u + 1013904223u;
            value = static_cast<std::byte>(seed >> 24);
        }
        const lfs::core::CheckpointHeader header{.iteration = 11, .num_gaussians = 1};
        std::memcpy(payload.data(), &header, sizeof(header));
        require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = model,
            .type = "splat",
            .name = "Training",
            .parent_uuid = fixed_uuid(951),
            .child_order = 0,
            .payload = PayloadBinding{.fourcc = "CKPT", .instance_uuid = checkpoint, .source_kind = "training"}}));
        require_status(document.edit_scene_graph().set_training_model_uuid(model));
        require_status(document.set_checkpoint(
            checkpoint, require_result(LazyChunkValue::from_owned(std::move(payload), checkpoint))));
    }

    // Save As stages the source under the copy's project UUID while the copied
    // rows keep their keys, as a headless training run saving to another file
    // does. A checkpoint captured since must still replace the one it supersedes,
    // and the copy must start without it so that the next save appends.
    TEST(ProjectDocumentTest, SaveAsReplacesSupersededCheckpointUnderNewProjectUuid) {
        const auto source_uuid = fixed_uuid(23100), copy_uuid = fixed_uuid(23101), model = fixed_uuid(23102);
        const auto first = fixed_uuid(23103), next = fixed_uuid(23104), last = fixed_uuid(23105);
        const auto image = fixed_uuid(23106);
        for (const bool new_identity : {false, true}) {
            for (const bool keep_all : {false, true}) {
                SCOPED_TRACE(std::format("new identity {}, keep all {}", new_identity, keep_all));
                TemporaryDirectory temporary;
                const auto source = temporary.path / "source.licht";
                const auto copy = temporary.path / "copy.licht";
                // An embedded image twice a checkpoint's size keeps one dropped
                // checkpoint below the rewrite threshold, but not two.
                std::vector<std::byte> bytes(512 * 1024);
                std::uint32_t state = 7;
                for (auto& value : bytes) {
                    state = state * 1664525u + 1013904223u;
                    value = static_cast<std::byte>(state >> 24);
                }
                const auto asset = temporary.path / "frame.bin";
                write_file_bytes(asset, bytes);
                {
                    auto document = make_retention_document(source_uuid, 100);
                    bind_dataset(*document, temporary.path);
                    (void)require_result(document->save(source, save_options(23110, 200)));
                    const EmbeddedDatasetEntry entry{.rel_path = "images/frame.bin", .kind = "image", .chunk_uuid = image, .bytes = bytes.size(), .xxh3_128 = xxh3_128(bytes)};
                    const EmbeddedDatasetManifest manifest{.schema_version = 1, .images_folder = "images", .complete = false, .entries = {entry}};
                    const std::array sources{DatasetEmbedSource{.entry = entry, .source_path = asset}};
                    (void)require_result(document->embed_dataset_batch(manifest, sources, save_options(23111, 300)));
                    install_header_only_checkpoint(*document, model, first, 256 * 1024, 1);
                    auto options = save_options(23112, 400);
                    options.commit.snapshot_uuid = first;
                    options.regenerate_dataset_preview = false;
                    (void)require_result(document->save(source, options));
                }
                auto document = require_result_ptr(ProjectDocument::open(source));
                install_header_only_checkpoint(*document, model, next, 256 * 1024, 2);
                auto options = save_options(23113, 500);
                options.commit.snapshot_uuid = next;
                options.keep_all_checkpoints = keep_all;
                options.regenerate_dataset_preview = false;
                if (new_identity)
                    options.save_as_project_uuid = copy_uuid;
                EXPECT_FALSE(require_result(document->save_as(copy, options)).rewrote_container);

                auto reopened = require_result(ProjectDocument::open(copy));
                const auto project_uuid = new_identity ? copy_uuid : source_uuid;
                EXPECT_EQ(reopened.project_uuid(), project_uuid);
                EXPECT_EQ(require_result(reopened.bound_checkpoint_uuid()), std::optional(next));
                EXPECT_NE(reopened.find_checkpoint(next), nullptr);
                EXPECT_EQ(reopened.find_checkpoint(first) != nullptr, keep_all);
                EXPECT_EQ(reopened.checkpoint_uuids().size(), keep_all ? 2u : 1u);
                ProjectReader reader = require_result(ProjectReader::open(copy));
                require_status(reader.verify_all());
                // The copy holds no row of the superseded checkpoint, not even a dropped one.
                EXPECT_EQ(std::ranges::count_if(reader.chunks(), [&](const ChunkInfo& row) {
                              return row.key.fourcc == FOURCC_CKPT && row.key.instance_uuid == first;
                          }),
                          keep_all ? 1 : 0);
                // The copy's chapters are live once each, under its project UUID.
                std::map<std::string, int> chapters;
                for (const auto& row : reader.chunks()) {
                    if (!row.is_live() || row.key.fourcc == FOURCC_CKPT || row.key.fourcc == FOURCC_THMB ||
                        row.key.fourcc == FOURCC_DSRC)
                        continue;
                    ++chapters[row.key.fourcc.to_string()];
                    EXPECT_EQ(row.key.instance_uuid, project_uuid) << row.key_string();
                }
                EXPECT_FALSE(chapters.empty());
                for (const auto& [fourcc, count] : chapters)
                    EXPECT_EQ(count, 1) << fourcc;
                // The source keeps everything it had.
                auto source_document = require_result(ProjectDocument::open(source));
                EXPECT_EQ(source_document.checkpoint_uuids(), std::vector<Uuid>{first});

                // The next capture, saved in place, appends and leaves the embedded image where it is.
                const auto* embedded = reader.find(FOURCC_DSRC, image);
                ASSERT_NE(embedded, nullptr);
                install_header_only_checkpoint(*document, model, last, 256 * 1024, 3);
                options = save_options(23114, 600);
                options.commit.snapshot_uuid = last;
                options.keep_all_checkpoints = keep_all;
                options.regenerate_dataset_preview = false;
                EXPECT_FALSE(require_result(document->save(copy, options)).rewrote_container);
                auto after = require_result(ProjectReader::open(copy));
                EXPECT_EQ(after.commit().generation, reader.commit().generation + 1);
                ASSERT_NE(after.find(FOURCC_DSRC, image), nullptr);
                EXPECT_EQ(after.find(FOURCC_DSRC, image)->payload_offset, embedded->payload_offset);
                EXPECT_EQ(require_result(ProjectDocument::open(copy)).checkpoint_uuids().size(), keep_all ? 3u : 1u);
            }
        }
    }

#if defined(__linux__)
    TEST_F(ProjectDocumentCudaTest, CheckpointRetentionSigkillAtEveryPublicationBoundary) {
        // Prepare the GPU-produced CKPT before forking. Children only perform I/O.
        const auto first = fixed_uuid(22701), next = fixed_uuid(22702), model = fixed_uuid(22703);
        auto payload = make_autosave_checkpoint_payload(next);
        std::vector<std::byte> checkpoint_bytes(payload.size());
        require_status(payload.read_at(0, checkpoint_bytes));
        for (const bool rewrite : {false, true}) {
            for (int boundary = 1; boundary <= 13; ++boundary) {
                if (!rewrite && boundary >= 10 && boundary <= 12)
                    continue;
                SCOPED_TRACE(std::format("rewrite={} boundary={}", rewrite, boundary));
                TemporaryDirectory temporary;
                const auto path = temporary.path / "crash.licht";
                {
                    auto document = make_retention_document(fixed_uuid(22700), 100);
                    install_retention_checkpoint(*document, model, first);
                    auto options = save_options(22710, 200);
                    options.commit.snapshot_uuid = first;
                    (void)require_result(document->save(path, options));
                    if (rewrite)
                        make_retention_dead_bytes(*document, path, first);
                }
                const pid_t child = ::fork();
                ASSERT_GE(child, 0);
                if (child == 0) {
                    auto document = require_result(ProjectDocument::open(path));
                    auto nodes = require_result(document.scene_graph().nodes());
                    for (auto node : nodes) {
                        if (node.uuid == model) {
                            node.payload->instance_uuid = next;
                            require_status(document.edit_scene_graph().upsert_node(node));
                        }
                    }
                    require_status(document.set_checkpoint(next, require_result(LazyChunkValue::from_owned(checkpoint_bytes, next))));
                    auto options = save_options(22711, 400);
                    options.commit.snapshot_uuid = next;
                    options.boundary_observer = [boundary](CommitBoundary reached) {
                        if (static_cast<int>(reached) == boundary)
                            ::kill(::getpid(), SIGKILL);
                    };
                    auto saved = document.save(path, options);
                    ::_exit(saved ? 101 : 102);
                }
                int status = 0;
                ASSERT_EQ(::waitpid(child, &status, 0), child);
                ASSERT_TRUE(WIFSIGNALED(status)) << status;
                EXPECT_EQ(WTERMSIG(status), SIGKILL);
                auto document = require_result(ProjectDocument::open(path));
                require_status(document.source_reader()->verify_all());
                const auto bound = require_result(document.bound_checkpoint_uuid());
                ASSERT_TRUE(bound);
                EXPECT_TRUE(*bound == first || *bound == next);
                EXPECT_EQ(document.checkpoint_uuids().size(), 1u);
                EXPECT_NE(document.find_checkpoint(*bound), nullptr);
            }
        }
    }
#endif

    TEST_F(ProjectDocumentCudaTest,
           LightweightAutosaveRefreshDoesNotGrowCheckpointHistory) {
        TemporaryDirectory temporary;
        const auto master = temporary.path / "autosave-master.licht";
        write_phase_a_fixture(master);
        auto document = require_result_ptr(ProjectDocument::open(master));
        const auto checkpoint_uuid = fixed_uuid(10010);
        install_bound_autosave_checkpoint(
            *document, fixed_uuid(10009), checkpoint_uuid);
        auto master_options = save_options(10011, 200);
        master_options.commit.snapshot_uuid = checkpoint_uuid;
        ASSERT_TRUE(document->save(master, master_options));
        const auto base = require_result(ProjectReader::open(master));
        const auto sidecar = autosave_sidecar_path(master);

        for (std::uint64_t sequence = 1; sequence <= 2; ++sequence) {
            auto saved = document->save_autosave(
                sidecar,
                ProjectDocumentAutosaveOptions{
                    .file_uuid = fixed_uuid(10011 + sequence),
                    .base_explicit_commit_uuid =
                        base.commit().commit_uuid,
                    .autosave_sequence = sequence,
                    .snapshot_uuid = checkpoint_uuid,
                    .index_compression =
                        IndexCompression::StoredForDeterministicTests,
                    .disk_reserve_bytes = 0,
                });
            ASSERT_TRUE(saved)
                << lfs::format_for_developer(saved.error());
            EXPECT_EQ(document->checkpoint_uuids().size(), 1u);
            EXPECT_EQ(
                require_result(document->bound_checkpoint_uuid()),
                std::optional(checkpoint_uuid));
        }
    }

    TEST(ProjectDocumentTest,
         TrainingNodeWithoutBoundCheckpointIsRejected) {
        auto document = make_empty_document(fixed_uuid(9995), 100);
        const Uuid training_uuid = fixed_uuid(9996);
        const Uuid checkpoint_uuid = fixed_uuid(9997);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload = PayloadBinding{
                    .fourcc = "CKPT",
                    .instance_uuid = checkpoint_uuid,
                    .source_kind = "training",
                },
            }));
        require_status(document->edit_scene_graph()
                           .set_training_model_uuid(training_uuid));
        TemporaryDirectory temporary;
        auto invalid_options = save_options(9998, 200);
        invalid_options.commit.snapshot_uuid = {};
        auto saved = document->save(
            temporary.path / "invalid-training.licht",
            invalid_options);
        ASSERT_FALSE(saved);
        EXPECT_EQ(saved.error().code(), lfs::ErrorCode::DataLoss);
    }

    TEST_F(ProjectDocumentCudaTest,
           TrainingNodeWithoutBoundCheckpointWithHistoryIsRejected) {
        auto document = make_empty_document(fixed_uuid(10002), 100);
        const Uuid training_uuid = fixed_uuid(10003);
        const Uuid checkpoint_uuid = fixed_uuid(10004);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "group",
                .name = "Training",
                .child_order = 0,
            }));
        require_status(document->edit_scene_graph()
                           .set_training_model_uuid(training_uuid));
        require_status(document->set_checkpoint(
            checkpoint_uuid,
            make_autosave_checkpoint_payload(checkpoint_uuid)));

        TemporaryDirectory temporary;
        auto saved = document->save(
            temporary.path / "unbound-training-history.licht",
            save_options(10005, 200));
        ASSERT_FALSE(saved);
        EXPECT_EQ(saved.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_NE(
            lfs::format_for_developer(saved.error()).find("historical CKPT"),
            std::string::npos);
    }

    TEST(ProjectDocumentTest,
         FreshTrainingNodeWithoutCheckpointHistoryLoads) {
        auto document = make_empty_document(fixed_uuid(9999), 100);
        const Uuid training_uuid = fixed_uuid(10000);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "group",
                .name = "Training",
                .child_order = 0,
            }));
        require_status(document->edit_scene_graph()
                           .set_training_model_uuid(training_uuid));

        TemporaryDirectory temporary;
        const auto path = temporary.path / "fresh-training.licht";
        auto saved = document->save(path, save_options(10001, 200));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());

        auto reopened = ProjectDocument::open(path);
        ASSERT_TRUE(reopened)
            << lfs::format_for_developer(reopened.error());
        EXPECT_TRUE(reopened->checkpoint_uuids().empty());
        const auto bound = reopened->bound_checkpoint_uuid();
        ASSERT_TRUE(bound);
        EXPECT_FALSE(*bound);
    }

    TEST_F(ProjectDocumentCudaTest,
           SaveAsDropsCheckpointRemovedBeforeRebind) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "ckpt-saveas-master.licht";
        const fs::path destination =
            temporary.path / "ckpt-saveas-copy.licht";
        write_phase_a_fixture(master);

        {
            auto document =
                require_result_ptr(ProjectDocument::open(master));
            install_bound_autosave_checkpoint(
                *document, fixed_uuid(9930), fixed_uuid(9931));
            auto options = save_options(9932, 300);
            options.commit.snapshot_uuid = fixed_uuid(9931);
            auto published = document->save(master, options);
            ASSERT_TRUE(published)
                << lfs::format_for_developer(
                       published.error());
        }

        auto document =
            require_result_ptr(ProjectDocument::open(master));
        const auto existing = document->checkpoint_uuids();
        ASSERT_EQ(existing.size(), 1u);
        EXPECT_EQ(existing.front(), fixed_uuid(9931));
        for (const auto& uuid : existing) {
            EXPECT_TRUE(document->remove_checkpoint(uuid));
        }
        install_bound_autosave_checkpoint(
            *document, fixed_uuid(9930), fixed_uuid(9933));

        auto options = save_options(9934, 400);
        options.commit.snapshot_uuid = fixed_uuid(9933);
        auto saved = document->save_as(destination, options);
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());

        const auto remaining = document->checkpoint_uuids();
        ASSERT_EQ(remaining.size(), 1u);
        EXPECT_EQ(remaining.front(), fixed_uuid(9933));

        auto reader =
            require_result(ProjectReader::open(destination));
        std::vector<Uuid> live_ckpts;
        for (const auto& row : reader.chunks()) {
            if (!row.is_live()) {
                continue;
            }
            if (row.key.fourcc == FOURCC_CKPT) {
                live_ckpts.push_back(row.key.instance_uuid);
            }
        }
        ASSERT_EQ(live_ckpts.size(), 1u);
        EXPECT_EQ(live_ckpts.front(), fixed_uuid(9933));

        static_cast<void>(require_result_ptr(
            ProjectDocument::open(destination)));
    }

    TEST_F(ProjectDocumentCudaTest,
           SaveAsToExistingForeignProjectSucceedsWithLazyCheckpoint) {
        TemporaryDirectory temporary;
        const fs::path source =
            temporary.path / "saveas-handles-source.licht";
        const fs::path destination =
            temporary.path / "saveas-handles-dest.licht";
        const Uuid checkpoint_uuid = fixed_uuid(9961);
        write_phase_a_fixture(source);
        {
            auto seeded =
                require_result_ptr(ProjectDocument::open(source));
            install_bound_autosave_checkpoint(
                *seeded, fixed_uuid(9960), checkpoint_uuid);
            auto options = save_options(9962, 300);
            options.commit.snapshot_uuid = checkpoint_uuid;
            auto published = seeded->save(source, options);
            ASSERT_TRUE(published)
                << lfs::format_for_developer(
                       published.error());
        }

        auto foreign = make_empty_document(fixed_uuid(9963), 100);
        ASSERT_TRUE(foreign->save(
            destination, save_options(9964, 400)));

        auto document =
            require_result_ptr(ProjectDocument::open(source));
        const auto* checkpoint =
            document->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(checkpoint, nullptr);
        EXPECT_TRUE(checkpoint->is_clean_reference());
        std::vector<std::byte> expected(
            static_cast<std::size_t>(checkpoint->size()));
        require_status(checkpoint->read_at(0, expected));
        require_status(
            document->edit_view().dom().set(
                "save_as_handle_marker",
                std::string{"dirty"}));
        EXPECT_TRUE(document->dirty());

        auto options = save_options(9965, 500);
        options.commit.snapshot_uuid = checkpoint_uuid;
        auto saved = document->save_as(destination, options);
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        EXPECT_FALSE(document->dirty());
        ASSERT_TRUE(document->source_path());
        EXPECT_EQ(
            *document->source_path(),
            std::filesystem::absolute(destination)
                .lexically_normal());

        auto published =
            require_result(ProjectReader::open(destination));
        require_status(published.verify_all());
        EXPECT_EQ(
            published.superblock().project_uuid,
            fixed_uuid(950));

        const auto* rebound =
            document->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(rebound, nullptr);
        std::vector<std::byte> actual(
            static_cast<std::size_t>(rebound->size()));
        require_status(rebound->read_at(0, actual));
        EXPECT_EQ(actual, expected);

        auto append_options = save_options(9966, 600);
        append_options.commit.snapshot_uuid = checkpoint_uuid;
        auto appended =
            document->save(destination, append_options);
        ASSERT_TRUE(appended)
            << lfs::format_for_developer(appended.error());
    }

    TEST_F(ProjectDocumentCudaTest,
           SaveAsToExistingForeignProjectSucceedsWithDirtyCheckpoint) {
        TemporaryDirectory temporary;
        const fs::path source =
            temporary.path / "saveas-dirty-ckpt-source.licht";
        const fs::path destination =
            temporary.path / "saveas-dirty-ckpt-dest.licht";
        const Uuid checkpoint_uuid = fixed_uuid(9981);
        write_phase_a_fixture(source);

        auto foreign = make_empty_document(fixed_uuid(9982), 100);
        ASSERT_TRUE(foreign->save(
            destination, save_options(9983, 400)));

        auto document =
            require_result_ptr(ProjectDocument::open(source));
        for (const auto& uuid : document->checkpoint_uuids()) {
            EXPECT_TRUE(document->remove_checkpoint(uuid));
        }
        install_bound_autosave_checkpoint(
            *document, fixed_uuid(9980), checkpoint_uuid);
        const auto* checkpoint =
            document->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(checkpoint, nullptr);
        EXPECT_FALSE(checkpoint->is_clean_reference());
        std::vector<std::byte> expected(
            static_cast<std::size_t>(checkpoint->size()));
        require_status(checkpoint->read_at(0, expected));
        EXPECT_TRUE(document->dirty());

        auto options = save_options(9984, 500);
        options.commit.snapshot_uuid = checkpoint_uuid;
        auto saved = document->save_as(destination, options);
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        EXPECT_FALSE(document->dirty());
        ASSERT_TRUE(document->source_path());
        EXPECT_EQ(
            *document->source_path(),
            std::filesystem::absolute(destination)
                .lexically_normal());

        for (const auto& entry :
             fs::directory_iterator(temporary.path)) {
            const auto name =
                entry.path().filename().string();
            EXPECT_EQ(name.find(".saveas-"), std::string::npos)
                << name;
        }

        auto published =
            require_result(ProjectReader::open(destination));
        require_status(published.verify_all());
        EXPECT_EQ(
            published.superblock().project_uuid,
            fixed_uuid(950));
        EXPECT_NE(
            published.find(FOURCC_CKPT, checkpoint_uuid),
            nullptr);

        const auto* rebound =
            document->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(rebound, nullptr);
        EXPECT_TRUE(rebound->is_clean_reference());
        std::vector<std::byte> actual(
            static_cast<std::size_t>(rebound->size()));
        require_status(rebound->read_at(0, actual));
        EXPECT_EQ(actual, expected);

        auto append_options = save_options(9985, 600);
        append_options.commit.snapshot_uuid = checkpoint_uuid;
        auto appended =
            document->save(destination, append_options);
        ASSERT_TRUE(appended)
            << lfs::format_for_developer(appended.error());
    }

    TEST(ProjectDocumentTest, SaveAfterSourceRemovalPreservesCompleteDocument) {
        for (const bool remove_source : {false, true}) {
            for (const int mode : {0, 1, 2}) {
                SCOPED_TRACE(std::format("removed={} mode={}", remove_source, mode));
                TemporaryDirectory temporary;
                const auto source = temporary.path / "source.licht";
                const auto destination = mode == 1 ? temporary.path / "copy.licht" : source;
                const auto checkpoint_uuid = fixed_uuid(19'701);
                write_phase_a_fixture(source);
                {
                    auto seeded = require_result_ptr(ProjectDocument::open(source));
                    install_bound_autosave_checkpoint(*seeded, fixed_uuid(19'700), checkpoint_uuid);
                    auto options = save_options(19'702, 300);
                    options.commit.snapshot_uuid = checkpoint_uuid;
                    const auto preview = one_pixel_png();
                    options.preview_png = preview;
                    static_cast<void>(require_result(seeded->save(source, options)));
                }
                auto document = require_result_ptr(ProjectDocument::open(source));
                auto before = require_result(ProjectReader::open(source));
                const auto original = read_file_bytes(source);
                require_status(document->set_license(ProjectLicense{"CC BY", "Unsaved notice"}));
                if (remove_source) {
                    ASSERT_TRUE(fs::remove(source));
                }
                auto options = save_options(19'703, 400);
                options.commit.snapshot_uuid = checkpoint_uuid;
                const auto started = std::chrono::steady_clock::now();
                auto saved = mode == 0 ? document->save(destination, options)
                                       : document->save_as(destination, options);
                RecordProperty(std::format("removed_{}_mode_{}_us", remove_source, mode),
                               std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count());
                ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
                EXPECT_FALSE(document->dirty());
                EXPECT_EQ(*document->source_path(), fs::absolute(destination));
                auto after = require_result(ProjectReader::open(destination));
                require_status(after.verify_all());
                EXPECT_EQ(require_result(after.read_preview()), require_result(before.read_preview()));
                for (const auto& row : before.chunks()) {
                    if (!row.is_live() || row.key.fourcc == FOURCC_PROJ) {
                        continue;
                    }
                    const auto* copied = after.find(row.key);
                    ASSERT_NE(copied, nullptr) << row.key.fourcc.to_string();
                    EXPECT_EQ(require_result(after.read_chunk(*copied)), require_result(before.read_chunk(row)))
                        << row.key.fourcc.to_string();
                }
                auto reopened = require_result_ptr(ProjectDocument::open(destination));
                EXPECT_EQ(require_result(reopened->project().license()),
                          (ProjectLicense{"CC BY", "Unsaved notice"}));
                EXPECT_NE(reopened->find_checkpoint(checkpoint_uuid), nullptr);
                if (mode == 1) {
                    EXPECT_EQ(fs::exists(source), !remove_source);
                    if (!remove_source) {
                        EXPECT_EQ(read_file_bytes(source), original);
                    }
                }
                auto append_options = save_options(19'704, 500);
                append_options.commit.snapshot_uuid = checkpoint_uuid;
                static_cast<void>(require_result(document->save(destination, append_options)));
            }
        }
    }

    TEST(ProjectDocumentTest, MissingSourceSaveAsFailurePreservesEditsAndDestination) {
        for (const bool cancel : {false, true}) {
            SCOPED_TRACE(cancel);
            TemporaryDirectory temporary;
            const auto source = temporary.path / "source.licht";
            const auto destination = temporary.path / "destination.licht";
            write_phase_a_fixture(source);
            const auto destination_bytes = one_pixel_png();
            write_file_bytes(destination, destination_bytes);
            auto document = require_result_ptr(ProjectDocument::open(source));
            const auto checkpoint_uuid = fixed_uuid(19'721);
            install_bound_autosave_checkpoint(*document, fixed_uuid(19'720), checkpoint_uuid);
            const auto* checkpoint = document->find_checkpoint(checkpoint_uuid);
            ASSERT_NE(checkpoint, nullptr);
            std::vector<std::byte> checkpoint_bytes(checkpoint->size());
            require_status(checkpoint->read_at(0, checkpoint_bytes));
            require_status(document->set_license(ProjectLicense{"CC BY", "Pending edit"}));
            ASSERT_TRUE(fs::remove(source));
            const std::vector<std::byte> invalid_preview(MAX_PREVIEW_BYTES + 1);
            auto options = save_options(19'722, 400);
            options.commit.snapshot_uuid = checkpoint_uuid;
            if (cancel) {
                options.save_as_cancel = [] { return true; };
            } else {
                options.preview_png = invalid_preview;
            }
            auto failed = document->save_as(destination, options);
            ASSERT_FALSE(failed);
            EXPECT_TRUE(document->dirty());
            EXPECT_EQ(*document->source_path(), fs::absolute(source));
            EXPECT_EQ(read_file_bytes(destination), destination_bytes);
            EXPECT_FALSE(fs::exists(source));
            options.save_as_cancel = {};
            options.preview_png = {};
            auto retried = document->save_as(destination, options);
            ASSERT_TRUE(retried) << lfs::format_for_developer(retried.error());
            auto reopened = require_result_ptr(ProjectDocument::open(destination));
            EXPECT_EQ(require_result(reopened->project().license()),
                      (ProjectLicense{"CC BY", "Pending edit"}));
            checkpoint = reopened->find_checkpoint(checkpoint_uuid);
            ASSERT_NE(checkpoint, nullptr);
            std::vector<std::byte> saved_bytes(checkpoint->size());
            require_status(checkpoint->read_at(0, saved_bytes));
            EXPECT_EQ(saved_bytes, checkpoint_bytes);
            for (const auto& entry : fs::directory_iterator(temporary.path)) {
                EXPECT_EQ(entry.path().filename().string().find(".saveas-"), std::string::npos);
            }
        }
    }

    TEST(ProjectDocumentTest, FirstSaveAsKeepsAdjacentDatasetPortable) {
        TemporaryDirectory temporary;
        const auto original = temporary.path / "original";
        const auto moved = temporary.path / "moved";
        const auto destination = original / "scene.licht";

        for (const bool adjacent : {true, false}) {
            SCOPED_TRACE(adjacent);
            const auto dataset = adjacent ? original / "images" : temporary.path / "external";
            fs::create_directories(original);
            fs::create_directories(dataset);
            std::ofstream(dataset / "frame.txt") << "dataset";

            auto document = make_empty_document(fixed_uuid(19'156), 100);
            const auto uuid = require_result(upsert_path_reference(
                document->edit_references(), {}, dataset, "dataset", "dataset"));
            require_status(document->edit_project().set_dataset_reference(uuid));
            auto element = document->edit_references().dom().array_find("references", uuid.to_string());
            ASSERT_TRUE(element);
            require_status(element->set("locator.future_path_flag", true));
            require_status(element->set("fingerprint.future_hash", "retained"));
            const auto original_reference = document->references().dom().array_get("references", uuid.to_string());
            ASSERT_TRUE(original_reference);

            if (adjacent) {
                auto fail_options = save_options(19'157, 200);
                bool reached_chunks = false;
                fail_options.boundary_observer = [&](CommitBoundary boundary) {
                    if (boundary == CommitBoundary::ChunksWritten) {
                        reached_chunks = true;
                        throw std::runtime_error("Injected save failure before publication");
                    }
                };
                EXPECT_FALSE(document->save_as(destination, fail_options));
                ASSERT_TRUE(reached_chunks);
                EXPECT_FALSE(document->source_path());
                EXPECT_FALSE(fs::exists(destination));
                EXPECT_EQ(document->references().dom().array_get("references", uuid.to_string()), original_reference);
            }

            ASSERT_TRUE(document->save_as(destination, save_options(19'158, 300)));
            const auto saved = require_result(document->references().find(uuid));
            ASSERT_TRUE(saved);
            EXPECT_EQ(saved->locator.base, adjacent ? LocatorBase::Project : LocatorBase::Absolute);
            EXPECT_EQ(saved->locator.absolute_fallback, lfs::core::path_to_utf8(dataset));
            document.reset();

            const auto relocated = moved / (adjacent ? "adjacent" : "outside");
            fs::create_directories(moved);
            fs::rename(original, relocated);
            auto reopened = require_result_ptr(ProjectDocument::open(relocated / destination.filename()));
            const auto persisted = reopened->references().dom().array_get("references", uuid.to_string());
            ASSERT_TRUE(persisted);
            auto expected = *original_reference;
            if (adjacent) {
                expected["locator"]["base"] = "project";
                expected["locator"]["preferred"] = "images";
            }
            EXPECT_EQ(*persisted, expected);
            const auto resolved = resolve_path_reference(reopened->references(), relocated, uuid);
            ASSERT_TRUE(resolved);
            EXPECT_EQ(*resolved, adjacent ? relocated / "images" : dataset);
            EXPECT_TRUE(fs::is_regular_file(*resolved / "frame.txt"));
        }
    }

    TEST(ProjectDocumentTest, SaveAsPreservesUnicodeSourceAndDestinationPaths) {
        TemporaryDirectory temporary;
        const fs::path source =
            temporary.path / lfs::core::utf8_to_path("源_项目.licht");
        const fs::path destination =
            temporary.path / lfs::core::utf8_to_path("保存_копия.licht");

        auto document = make_empty_document(fixed_uuid(19'160), 100);
        ASSERT_TRUE(document->save(source, save_options(19'161, 200)));
        auto reopened = require_result_ptr(ProjectDocument::open(source));

        auto saved = reopened->save_as(
            destination, save_options(19'162, 300));
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());
        ASSERT_TRUE(reopened->source_path());
        EXPECT_EQ(*reopened->source_path(),
                  fs::absolute(destination).lexically_normal());
        EXPECT_TRUE(fs::is_regular_file(destination));
        auto published = require_result(ProjectReader::open(destination));
        require_status(published.verify_all());
        static_cast<void>(require_result_ptr(
            ProjectDocument::open(destination)));

        for (const auto& entry : fs::directory_iterator(temporary.path)) {
            const auto name = lfs::core::path_to_utf8(
                entry.path().filename());
            EXPECT_EQ(name.find(".saveas-"), std::string::npos)
                << name;
        }
    }

    TEST(ProjectDocumentTest,
         SaveAsFailureRemovesStagingTempAndLock) {
        TemporaryDirectory temporary;
        const fs::path source =
            temporary.path / "saveas-fail-source.licht";
        const fs::path destination =
            temporary.path / "saveas-fail-dest.licht";
        write_phase_a_fixture(source);
        auto document =
            require_result_ptr(ProjectDocument::open(source));
        auto options = save_options(9970, 500);
        options.save_as_project_uuid =
            fixed_uuid(9971);
        options.disk_reserve_bytes =
            std::numeric_limits<std::uint64_t>::max() / 2;
        auto saved = document->save_as(destination, options);
        ASSERT_FALSE(saved);
        EXPECT_EQ(
            document->project_uuid(),
            fixed_uuid(950));
        ASSERT_TRUE(document->source_path());
        EXPECT_EQ(
            *document->source_path(),
            std::filesystem::absolute(source)
                .lexically_normal());
        EXPECT_FALSE(fs::exists(destination));
        auto destination_lock = destination;
        destination_lock += ".lock";
        EXPECT_FALSE(fs::exists(destination_lock));
        for (const auto& entry :
             fs::directory_iterator(temporary.path)) {
            const auto name =
                entry.path().filename().string();
            EXPECT_EQ(name.find(".saveas-"), std::string::npos)
                << name;
            EXPECT_FALSE(name.ends_with(".lock")) << name;
        }
        EXPECT_TRUE(fs::is_regular_file(source));
    }

    TEST(ProjectDocumentTest,
         OpenSweepsOwnedSaveasTempsAndSkipsForeignAndHeld) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "open-sweep.licht";
        write_phase_a_fixture(master);

        const fs::path owned =
            temporary.path /
            ".open-sweep.licht.saveas-aaaa.tmp";
        auto owned_lock = owned;
        owned_lock += ".lock";
        const std::array<std::byte, 1> owned_bytes{std::byte{'o'}};
        const std::array<std::byte, 1> owned_lock_bytes{std::byte{'l'}};
        write_file_bytes(owned, owned_bytes);
        write_file_bytes(owned_lock, owned_lock_bytes);

        const fs::path compact =
            temporary.path /
            "open-sweep.compact.1.2.3.tmp.licht";
        const std::array<std::byte, 1> compact_bytes{std::byte{'c'}};
        write_file_bytes(compact, compact_bytes);

        const fs::path other_master =
            temporary.path / "other.licht";
        const std::array<std::byte, 1> other_master_bytes{std::byte{'m'}};
        write_file_bytes(other_master, other_master_bytes);
        const fs::path foreign =
            temporary.path /
            ".other.licht.saveas-bbbb.tmp";
        const std::array<std::byte, 1> foreign_bytes{std::byte{'f'}};
        write_file_bytes(foreign, foreign_bytes);
        const fs::path foreign_compact =
            temporary.path /
            "other.compact.1.2.3.tmp.licht";
        const std::array<std::byte, 1> foreign_compact_bytes{std::byte{'n'}};
        write_file_bytes(foreign_compact, foreign_compact_bytes);

        const fs::path ghost =
            temporary.path /
            ".ghost.licht.saveas-xxxx.tmp";
        auto ghost_lock = ghost;
        ghost_lock += ".lock";
        const std::array<std::byte, 1> ghost_bytes{std::byte{'g'}};
        const std::array<std::byte, 1> ghost_lock_bytes{std::byte{'q'}};
        write_file_bytes(ghost, ghost_bytes);
        write_file_bytes(ghost_lock, ghost_lock_bytes);
        const fs::path ghost_compact =
            temporary.path /
            "ghost.compact.1.2.3.tmp.licht";
        const std::array<std::byte, 1> ghost_compact_bytes{std::byte{'w'}};
        write_file_bytes(ghost_compact, ghost_compact_bytes);

        const fs::path held =
            temporary.path /
            ".open-sweep.licht.saveas-held.tmp";
        auto held_lock = held;
        held_lock += ".lock";
        const std::array<std::byte, 1> held_bytes{std::byte{'h'}};
        const std::array<std::byte, 1> held_lock_bytes{std::byte{'k'}};
        write_file_bytes(held, held_bytes);
        write_file_bytes(held_lock, held_lock_bytes);
        auto held_lease = WriterLockLease::acquire(held);
        ASSERT_TRUE(held_lease)
            << lfs::format_for_developer(held_lease.error());

        const fs::path held_ghost =
            temporary.path /
            ".ghost.licht.saveas-held.tmp";
        auto held_ghost_lock = held_ghost;
        held_ghost_lock += ".lock";
        const std::array<std::byte, 1> held_ghost_bytes{std::byte{'j'}};
        const std::array<std::byte, 1> held_ghost_lock_bytes{std::byte{'p'}};
        write_file_bytes(held_ghost, held_ghost_bytes);
        write_file_bytes(held_ghost_lock, held_ghost_lock_bytes);
        auto held_ghost_lease = WriterLockLease::acquire(held_ghost);
        ASSERT_TRUE(held_ghost_lease)
            << lfs::format_for_developer(held_ghost_lease.error());

        auto opened =
            require_result_ptr(ProjectDocument::open(master));
        ASSERT_TRUE(opened->source_path());

        EXPECT_FALSE(fs::exists(owned));
        EXPECT_FALSE(fs::exists(owned_lock));
        EXPECT_FALSE(fs::exists(compact));
        EXPECT_FALSE(fs::exists(ghost));
        EXPECT_FALSE(fs::exists(ghost_lock));
        EXPECT_FALSE(fs::exists(ghost_compact));
        EXPECT_TRUE(fs::exists(other_master));
        EXPECT_TRUE(fs::exists(foreign));
        EXPECT_TRUE(fs::exists(foreign_compact));
        EXPECT_TRUE(fs::exists(held));
        EXPECT_TRUE(fs::exists(held_lock));
        EXPECT_TRUE(fs::exists(held_ghost));
        EXPECT_TRUE(fs::exists(held_ghost_lock));
        auto master_lock = master;
        master_lock += ".lock";
        EXPECT_FALSE(fs::exists(master_lock));
    }

    TEST(ProjectDocumentTest,
         AutosaveInheritsMasterCompatibilityFloorsAndRequiredCapabilities) {
        TemporaryDirectory temporary;
        const fs::path master = temporary.path / "compatibility-master.licht";
        const fs::path sidecar = autosave_sidecar_path(master);
        write_phase_a_fixture(master);

        ProjectReader base = require_result(ProjectReader::open(master));
        std::vector<CleanProof> proofs;
        proofs.reserve(base.chunks().size());
        for (std::size_t index = 0; index < base.chunks().size(); ++index) {
            proofs.push_back(require_result(base.make_clean_proof(
                base.chunks()[index], 20'000 + index)));
        }
        {
            ProjectWriter writer = require_result(
                ProjectWriter::append(master, AppendOptions{
                                                  .compatibility = {},
                                                  .index_compression =
                                                      IndexCompression::StoredForDeterministicTests,
                                                  .disk_reserve_bytes = 0,
                                              }));
            CommitOptions elevated{
                .kind = CommitKind::Explicit,
                .commit_uuid = fixed_uuid(9863),
                .snapshot_uuid = fixed_uuid(9864),
                .wallclock_unix_ns = 1300,
                .min_reader_version = Version{1, 1},
                .min_safe_writer_version = Version{1, 1},
            };
            elevated.extra_reader_capabilities.set(100);
            elevated.extra_writer_capabilities.set(101);
            require_status(writer.plan_commit(elevated));
            require_status(writer.preflight(0));
            for (std::size_t index = 0; index < proofs.size(); ++index) {
                require_status(writer.reuse_if_clean(
                    proofs[index], 20'000 + index));
            }
            require_status(writer.commit());
        }

        ReaderOptions compatibility;
        compatibility.reader_version = Version{1, 1};
        compatibility.writer_version = Version{1, 1};
        compatibility.reader_capabilities.set(100);
        compatibility.writer_capabilities.set(101);
        ProjectReader elevated_master = require_result(
            ProjectReader::open(master, compatibility));
        ASSERT_TRUE(elevated_master.commit()
                        .required_reader_capabilities.contains(100));
        ASSERT_TRUE(elevated_master.commit()
                        .required_writer_capabilities.contains(101));
        auto document = require_result_ptr(ProjectDocument::open(
            master, ProjectDocumentOpenOptions{.reader = compatibility}));
        require_status(document->edit_view().dom().set(
            "compatibility_marker", std::string{"autosaved"}));
        auto saved = document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9865),
                .base_explicit_commit_uuid =
                    elevated_master.commit().commit_uuid,
                .autosave_sequence = 1,
                .snapshot_uuid = fixed_uuid(9866),
                .index_compression =
                    IndexCompression::StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());

        ProjectReader overlay = require_result(
            ProjectReader::open(sidecar, compatibility));
        EXPECT_TRUE(overlay.commit().min_reader_version >=
                    elevated_master.commit().min_reader_version);
        EXPECT_TRUE(overlay.commit().min_safe_writer_version >=
                    elevated_master.commit().min_safe_writer_version);
        EXPECT_TRUE(overlay.commit().required_reader_capabilities.contains_all(
            elevated_master.commit().required_reader_capabilities));
        EXPECT_TRUE(overlay.commit().required_writer_capabilities.contains_all(
            elevated_master.commit().required_writer_capabilities));
    }

    TEST(ProjectDocumentTest, RecoveredAutosaveKeepsSplatAbsentFromMaster) {
        TemporaryDirectory temporary;
        const fs::path master = temporary.path / "recovered-new-splat.licht";
        const fs::path sidecar = autosave_sidecar_path(master);
        const Uuid project_uuid = fixed_uuid(9901);
        const Uuid master_splat = fixed_uuid(9902);
        const Uuid added_splat = fixed_uuid(9903);
        write_one_splat_document(master, *make_splat(2), project_uuid, master_splat, 9904);
        ProjectReader base = require_result(ProjectReader::open(master));
        const auto master_bytes = read_file_bytes(master);
        {
            auto session = require_result_ptr(ProjectDocument::open(master));
            require_status(session->edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = added_splat,
                .type = "splat",
                .name = "Added",
                .child_order = 1,
                .payload = PayloadBinding{
                    .fourcc = "SPLT",
                    .instance_uuid = added_splat,
                    .source_kind = "ply"},
            }));
            require_status(session->set_splat(
                added_splat, require_result(SplatChapterPayload::capture(
                                 *make_splat(1), SplatSourceKind::ImportedPly, false))));
            require_status(session->edit_project().upsert_embed_decision(EmbedDecision{
                .uuid = added_splat,
                .node_uuid = added_splat,
                .payload_fourcc = "SPLT",
                .decision = "embedded",
                .reason = "added after the explicit save"}));
            require_status(session->edit_project().upsert_embedded_payload_provenance(
                provenance(added_splat, "SPLT", "assets/added.bin", 44)));
            auto autosaved = session->save_autosave(sidecar, ProjectDocumentAutosaveOptions{
                                                                 .file_uuid = fixed_uuid(9905),
                                                                 .base_explicit_commit_uuid = base.commit().commit_uuid,
                                                                 .autosave_sequence = 1,
                                                                 .snapshot_uuid = fixed_uuid(9906),
                                                                 .index_compression = IndexCompression::StoredForDeterministicTests,
                                                                 .disk_reserve_bytes = 0});
            ASSERT_TRUE(autosaved) << lfs::format_for_developer(autosaved.error());
        }
        RecoverySession recovery = require_result(begin_recovery_session(master, sidecar));
        const fs::path staging = recovery_session_temp_path(master);
        require_status(materialize_recovered_project(master, sidecar, staging, recovery));
        auto recovered = require_result_ptr(ProjectDocument::open(
            staging, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
        require_status(recovered->prepare_recovery_autosave(sidecar));
        require_status(recovered->edit_view().dom().set("after_recover", std::string{"kept"}));
        auto next = recovered->save_autosave(sidecar, ProjectDocumentAutosaveOptions{
                                                          .file_uuid = fixed_uuid(9907),
                                                          .base_explicit_commit_uuid = base.commit().commit_uuid,
                                                          .autosave_sequence = 2,
                                                          .snapshot_uuid = fixed_uuid(9908),
                                                          .index_compression = IndexCompression::StoredForDeterministicTests,
                                                          .disk_reserve_bytes = 0,
                                                          .writer_lock_lease = recovery.writer_lock(),
                                                          .recovery_base_path = master});
        ASSERT_TRUE(next) << lfs::format_for_developer(next.error());
        EXPECT_EQ(read_file_bytes(master), master_bytes);
        ProjectReader overlay = require_result(ProjectReader::open(sidecar));
        EXPECT_EQ(overlay.superblock().autosave_sequence, 2u);
        const ChunkInfo* kept = overlay.find(FOURCC_SPLT, master_splat);
        const ChunkInfo* added = overlay.find(FOURCC_SPLT, added_splat);
        ASSERT_NE(kept, nullptr);
        ASSERT_NE(added, nullptr);
        EXPECT_EQ(kept->row_kind, RowKind::SidecarBaseReference);
        EXPECT_EQ(added->row_kind, RowKind::Live);
        EXPECT_GT(added->stored_bytes, 0u);
        recovered.reset();
        require_status(recovery.release());
        const fs::path again = temporary.path / "recovered-again.licht";
        require_status(materialize_recovered_project(master, sidecar, again));
        auto reopened = require_result_ptr(ProjectDocument::open(again));
        EXPECT_NE(reopened->find_splat(master_splat), nullptr);
        EXPECT_NE(reopened->find_splat(added_splat), nullptr);
        const auto marker = reopened->view().dom().get_json("after_recover");
        ASSERT_TRUE(marker.has_value());
        EXPECT_EQ(*marker, "kept");
    }

    TEST(ProjectDocumentTest,
         RecoveredDocumentMergeHoldsMasterLockAndPublishesRecoveredKind) {
        TemporaryDirectory temporary;
        const fs::path master = temporary.path / "held-recovery.licht";
        const fs::path sidecar = autosave_sidecar_path(master);
        write_phase_a_fixture(master);
        ProjectReader base = require_result(ProjectReader::open(master));
        auto autosave_document = require_result_ptr(ProjectDocument::open(master));
        require_status(autosave_document->edit_view().dom().set(
            "held_recovery_marker", std::string{"recovered"}));
        auto autosaved = autosave_document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9867),
                .base_explicit_commit_uuid = base.commit().commit_uuid,
                .autosave_sequence = 1,
                .snapshot_uuid = fixed_uuid(9868),
                .index_compression =
                    IndexCompression::StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(autosaved)
            << lfs::format_for_developer(autosaved.error());

        RecoverySession session =
            require_result(begin_recovery_session(master, sidecar));
        const fs::path staging = recovery_session_temp_path(master);
        require_status(materialize_recovered_project(
            master, sidecar, staging, session));
        auto recovered = require_result_ptr(ProjectDocument::open(staging));
        const auto recovered_marker =
            recovered->view().dom().get_json("held_recovery_marker");
        ASSERT_TRUE(recovered_marker.has_value());
        EXPECT_EQ(*recovered_marker, "recovered");
        auto competing = ProjectWriter::append(master);
        ASSERT_FALSE(competing);
        EXPECT_EQ(competing.error().code(), lfs::ErrorCode::Unavailable);

        // d1dac3cfa: WriterLockLease::release only drops the flock after
        // remaining copies are destroyed. Destroy the merge copy before
        // session.release() so inspect can acquire the master lock.
        {
            auto merge_options = save_options(9869, 1400);
            merge_options.commit.kind = CommitKind::Recovered;
            merge_options.writer_lock_lease = session.writer_lock();
            auto merged = recovered->save_as(master, merge_options);
            ASSERT_TRUE(merged)
                << lfs::format_for_developer(merged.error());
        }
        ProjectReader durable = require_result(ProjectReader::open(master));
        EXPECT_EQ(durable.commit().kind, CommitKind::Recovered);
        auto durable_document = require_result_ptr(ProjectDocument::open(master));
        const auto durable_marker =
            durable_document->view().dom().get_json("held_recovery_marker");
        ASSERT_TRUE(durable_marker.has_value());
        EXPECT_EQ(*durable_marker, "recovered");
        EXPECT_TRUE(fs::exists(staging));
        require_status(session.release());
        EXPECT_FALSE(fs::exists(staging));
        auto stale = inspect_autosave_recovery(master);
        ASSERT_TRUE(stale)
            << lfs::format_for_developer(stale.error());
        EXPECT_EQ(stale->disposition, RecoveryDisposition::StaleDeleted);
        EXPECT_FALSE(fs::exists(sidecar));
    }

    TEST(ProjectDocumentTest,
         HeadlessRecoveryRebindKeepsLazyPayloadReadableAfterDurableMerge) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "headless-recovery-merge.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        write_phase_a_fixture(master);
        ProjectReader base =
            require_result(ProjectReader::open(master));
        auto autosave_document = require_result_ptr(ProjectDocument::open(master));
        require_status(
            autosave_document->edit_view().dom().set(
                "headless_recovery_marker",
                std::string{"recovered"}));
        auto autosaved =
            autosave_document->save_autosave(
                sidecar,
                ProjectDocumentAutosaveOptions{
                    .file_uuid = fixed_uuid(9870),
                    .base_explicit_commit_uuid =
                        base.commit().commit_uuid,
                    .autosave_sequence = 1,
                    .snapshot_uuid = fixed_uuid(9871),
                    .index_compression =
                        IndexCompression::
                            StoredForDeterministicTests,
                    .disk_reserve_bytes = 0,
                });
        ASSERT_TRUE(autosaved)
            << lfs::format_for_developer(
                   autosaved.error());

        RecoverySession session = require_result(
            begin_recovery_session(master, sidecar));
        const fs::path staging =
            recovery_session_temp_path(master);
        require_status(materialize_recovered_project(
            master, sidecar, staging, session));
        auto recovered = require_result_ptr(ProjectDocument::open(
            staging,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        ASSERT_TRUE(std::ranges::all_of(
            recovered->payload_states(),
            [](const auto& state) {
                return !state.loaded;
            }));

        lfs::app::detail::HeadlessRecoveryDocument owner(
            std::move(*recovered), std::move(session));
        ASSERT_NE(owner.recovery_session(), nullptr);
        EXPECT_TRUE(owner.recovery_session()
                        ->document_attached());
        RecoverySession trainer_session =
            *owner.recovery_session();

        // Mirror the trainer's durable recovered publish with a separate
        // document: the owner must remain bound to the staging file until it
        // explicitly reopens the new master head.
        auto writer_document = require_result_ptr(ProjectDocument::open(
            staging,
            ProjectDocumentOpenOptions{
                .defer_geometry_payloads = true,
            }));
        auto merge_options = save_options(9872, 1500);
        merge_options.commit.kind =
            CommitKind::Recovered;
        merge_options.writer_lock_lease =
            trainer_session.writer_lock();
        auto merged = writer_document->save_as(
            master, merge_options);
        ASSERT_TRUE(merged)
            << lfs::format_for_developer(
                   merged.error());
        ASSERT_TRUE(fs::exists(staging));

        auto early_release = trainer_session.release();
        ASSERT_FALSE(early_release);
        EXPECT_EQ(early_release.error().code(),
                  lfs::ErrorCode::FailedPrecondition);
        EXPECT_TRUE(fs::exists(staging));

        require_status(
            owner.rebind_after_durable_merge());
        ASSERT_TRUE(owner.document().source_path());
        EXPECT_EQ(owner.document().source_path()->lexically_normal(),
                  master.lexically_normal());
        EXPECT_FALSE(fs::exists(staging));

        // The deferred geometry was untouched before the durable merge. Its
        // first read now comes from the rebound master and must not see ENOENT.
        Scene hydrated_scene;
        auto shell = owner.document().stage_shell(hydrated_scene);
        ASSERT_TRUE(shell)
            << lfs::format_for_developer(
                   shell.error());
        hydrated_scene.commitRestoreStage(std::move(*shell));
        auto staged =
            owner.document().stage_hydration(hydrated_scene);
        ASSERT_TRUE(staged)
            << lfs::format_for_developer(
                   staged.error());
        const auto report =
            ProjectDocument::commit_partial_hydration(
                hydrated_scene, std::move(*staged), true);
        EXPECT_EQ(report.hydrated_payload_units, 3u);
        EXPECT_EQ(report.invalidated_payload_units, 0u);
    }

    TEST(ProjectDocumentTest,
         HeadlessRecoveryTeardownDeletesTempOnlyAfterDocumentDestruction) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "headless-recovery-teardown.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        write_phase_a_fixture(master);
        ProjectReader base =
            require_result(ProjectReader::open(master));
        auto autosave_document = require_result_ptr(ProjectDocument::open(master));
        require_status(
            autosave_document->edit_view().dom().set(
                "headless_teardown_marker",
                std::string{"recovered"}));
        auto autosaved =
            autosave_document->save_autosave(
                sidecar,
                ProjectDocumentAutosaveOptions{
                    .file_uuid = fixed_uuid(9873),
                    .base_explicit_commit_uuid =
                        base.commit().commit_uuid,
                    .autosave_sequence = 1,
                    .snapshot_uuid = fixed_uuid(9874),
                    .index_compression =
                        IndexCompression::
                            StoredForDeterministicTests,
                    .disk_reserve_bytes = 0,
                });
        ASSERT_TRUE(autosaved)
            << lfs::format_for_developer(
                   autosaved.error());

        const fs::path staging =
            recovery_session_temp_path(master);
        {
            RecoverySession session =
                require_result(begin_recovery_session(
                    master, sidecar));
            require_status(materialize_recovered_project(
                master, sidecar, staging, session));
            auto recovered = require_result_ptr(ProjectDocument::open(
                staging,
                ProjectDocumentOpenOptions{
                    .defer_geometry_payloads = true,
                }));
            lfs::app::detail::HeadlessRecoveryDocument owner(
                std::move(*recovered),
                std::move(session));
            ASSERT_TRUE(fs::exists(staging));
            RecoverySession trainer_session =
                *owner.recovery_session();
            auto refused = trainer_session.release();
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(),
                      lfs::ErrorCode::
                          FailedPrecondition);
            EXPECT_TRUE(fs::exists(staging));
        }
        EXPECT_FALSE(fs::exists(staging));
    }

    TEST(ProjectDocumentTest,
         TrainingAutosaveRecoveryPreservesInactiveParameterSlotsAndBindings) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "training-params.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        const fs::path recovered =
            temporary.path / "training-params-recovered.licht";
        const Uuid project_uuid = fixed_uuid(9850);
        const Uuid background_reference =
            fixed_uuid(9851);
        const Uuid ppisp_reference =
            fixed_uuid(9852);

        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        auto configured =
            manager.capturePendingProjectState();
        ASSERT_TRUE(configured)
            << lfs::format_for_developer(
                   configured.error());
        configured->active_strategy = "mrnf";
        configured->mcmc_session.iterations = 111;
        configured->mcmc_current.iterations = 112;
        configured->igs_session.iterations = 331;
        configured->igs_current.iterations = 332;
        configured->mcmc_session_references
            .background_image_reference =
            background_reference;
        configured->mcmc_current_references
            .background_image_reference =
            background_reference;
        configured->igs_session_references
            .ppisp_reference = ppisp_reference;
        configured->igs_current_references
            .ppisp_reference = ppisp_reference;
        require_status(
            manager.restorePendingProjectState(
                *configured));
        auto live_parameters =
            manager.capturePendingProjectState();
        ASSERT_TRUE(live_parameters)
            << lfs::format_for_developer(
                   live_parameters.error());

        Scene scene;
        const auto parent = scene.addGroup("Parent");
        scene.setNodeTransform(parent, glm::scale(glm::mat4(1), glm::vec3(10)));
        const auto model_id = scene.addSplat(
            "training", make_splat(8), parent);
        ASSERT_NE(model_id, lfs::core::NULL_NODE);
        scene.setTrainingModelNode(model_id);
        scene.setNodeVisibility(model_id, false);
        const auto volume = collision_test::box({1, 2, 3}, {3, 1, 2});
        const auto first = scene.addCollision("First", volume, model_id);
        const auto second = scene.addCollision("Second", volume, model_id);
        const auto transform = glm::translate(glm::mat4(1), {-4, 5, -6});
        scene.setNodeTransform(model_id, transform);
        scene.setNodeTransform(first, transform);
        const auto captured_source = scene.captureCollisionSource(model_id);
        EXPECT_EQ(captured_source.transform, scene.getWorldTransform(model_id));
        const auto first_uuid = scene.getNodeUuid(first), second_uuid = scene.getNodeUuid(second);
        const auto model_uuid =
            scene.getNodeUuid(model_id);
        const std::array selected_nodes{model_uuid};
        lfs::training::ProjectSnapshotCpuState
            cpu_state;
        const auto snapshot_uuid = fixed_uuid(9853);
        auto captured = lfs::training::
            capture_project_snapshot_cpu_state(
                scene, *live_parameters,
                snapshot_uuid, 42, cpu_state,
                selected_nodes);
        ASSERT_TRUE(captured)
            << lfs::format_for_developer(
                   captured.error());
        scene.removeNodeById(model_id);
        EXPECT_EQ(captured_source.means.ptr<float>()[0], 0);
        EXPECT_THROW((void)scene.captureCollisionSource(model_id), lfs::Exception);
        lfs::training::ProjectSnapshotChapters
            chapters;
        // The writer reads the request's standalone flag after materializing.
        chapters.standalone = true;
        require_status(lfs::training::
                           materialize_project_snapshot_cpu_chapters(
                               std::move(cpu_state),
                               chapters));
        EXPECT_TRUE(chapters.standalone);
        ASSERT_EQ(chapters.collisions.size(), 1);
        EXPECT_EQ(chapters.collisions.begin()->second, volume);
        const auto one = chapters.scene_graph.find(first_uuid), two = chapters.scene_graph.find(second_uuid);
        ASSERT_TRUE(one && *one && two && *two);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_EQ((**one).local_transform[12 + axis], transform[3][axis]);
        EXPECT_EQ(
            chapters.selection
                .selected_node_uuids(),
            std::vector<Uuid>{model_uuid});

        auto document = make_empty_document(project_uuid, 1000);
        for (const auto& [uuid, key, kind] :
             std::array{
                 std::tuple{
                     background_reference,
                     std::string{"background"},
                     std::string{"image"}},
                 std::tuple{
                     ppisp_reference,
                     std::string{"ppisp"},
                     std::string{"ppisp"}},
             }) {
            require_status(
                document->edit_references().upsert(
                    ReferenceRecord{
                        .uuid = uuid,
                        .key = key,
                        .kind = kind,
                        .locator =
                            {
                                .preferred =
                                    "missing/" + key,
                                .base =
                                    LocatorBase::Project,
                            },
                        .fingerprint =
                            fake_fingerprint(42),
                        .unresolved = true,
                    }));
        }
        auto initial = save_options(9854, 1100);
        ASSERT_TRUE(document->save(master, initial));
        require_status(
            document->edit_parameters()
                .set_snapshot(
                    chapters.parameters));
        auto base = ProjectReader::open(master);
        ASSERT_TRUE(base);
        auto autosaved = document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9857),
                .base_explicit_commit_uuid =
                    base->commit().commit_uuid,
                .autosave_sequence = 1,
                .snapshot_uuid = snapshot_uuid,
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(autosaved)
            << lfs::format_for_developer(
                   autosaved.error());
        require_status(materialize_recovered_project(
            master, sidecar, recovered));
        auto reopened = require_result_ptr(ProjectDocument::open(recovered));
        auto restored =
            reopened->parameters().snapshot();
        ASSERT_TRUE(restored)
            << lfs::format_for_developer(
                   restored.error());
        EXPECT_EQ(restored->active_strategy,
                  "mrnf");
        EXPECT_EQ(restored->mcmc_session.iterations,
                  111u);
        EXPECT_EQ(restored->mcmc_current.iterations,
                  112u);
        EXPECT_EQ(restored->igs_session.iterations,
                  331u);
        EXPECT_EQ(restored->igs_current.iterations,
                  332u);
        EXPECT_EQ(
            restored->mcmc_session_references
                .background_image_reference,
            background_reference);
        EXPECT_EQ(
            restored->mcmc_current_references
                .background_image_reference,
            background_reference);
        EXPECT_EQ(
            restored->igs_session_references
                .ppisp_reference,
            ppisp_reference);
        EXPECT_EQ(
            restored->igs_current_references
                .ppisp_reference,
            ppisp_reference);
    }

    TEST_F(ProjectDocumentCudaTest,
           TrainingAutosaveCarryForwardCkptRecoversNewestLightAndSpecifiedCkpt) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "train-light-ckpt.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        const fs::path recovered =
            temporary.path / "train-light-ckpt-recovered.licht";
        write_phase_a_fixture(master);
        auto seeded =
            require_result_ptr(ProjectDocument::open(master));
        const Uuid checkpoint_uuid = fixed_uuid(9931);
        install_bound_autosave_checkpoint(
            *seeded, fixed_uuid(9930), checkpoint_uuid);
        auto options = save_options(9932, 1400);
        options.commit.snapshot_uuid = checkpoint_uuid;
        auto published = seeded->save(master, options);
        ASSERT_TRUE(published)
            << lfs::format_for_developer(
                   published.error());

        auto document =
            require_result_ptr(ProjectDocument::open(master));
        const auto* clean =
            document->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(clean, nullptr);
        EXPECT_TRUE(clean->is_clean_reference());
        require_status(
            document->edit_view().dom().set(
                "training_light_marker",
                std::string{"newest"}));
        auto base = require_result(ProjectReader::open(master));
        auto autosaved = document->save_autosave(
            sidecar,
            ProjectDocumentAutosaveOptions{
                .file_uuid = fixed_uuid(9933),
                .base_explicit_commit_uuid =
                    base.commit().commit_uuid,
                .autosave_sequence = 1,
                .snapshot_uuid = {},
                .index_compression =
                    IndexCompression::
                        StoredForDeterministicTests,
                .disk_reserve_bytes = 0,
            });
        ASSERT_TRUE(autosaved)
            << lfs::format_for_developer(
                   autosaved.error());

        ProjectReader overlay =
            require_result(ProjectReader::open(sidecar));
        const ChunkInfo* ckpt_row = overlay.find(
            FOURCC_CKPT, checkpoint_uuid);
        ASSERT_NE(ckpt_row, nullptr);
        EXPECT_EQ(
            ckpt_row->row_kind,
            RowKind::SidecarBaseReference);
        EXPECT_EQ(ckpt_row->payload_offset, 0u);
        for (const auto& row : overlay.chunks()) {
            if (row.key.fourcc == FOURCC_CKPT) {
                EXPECT_NE(
                    row.row_kind, RowKind::Live)
                    << row.key_string();
            }
        }

        auto offered = inspect_autosave_recovery(master);
        ASSERT_TRUE(offered)
            << lfs::format_for_developer(
                   offered.error());
        EXPECT_EQ(
            offered->disposition,
            RecoveryDisposition::Offer);

        require_status(materialize_recovered_project(
            master, sidecar, recovered));
        auto restored =
            require_result_ptr(ProjectDocument::open(recovered));
        const auto marker =
            restored->view().dom().get_json(
                "training_light_marker");
        ASSERT_TRUE(marker.has_value());
        EXPECT_EQ(*marker, "newest");
        const auto* recovered_ckpt =
            restored->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(recovered_ckpt, nullptr);
        std::optional<int> iteration;
        auto visited = recovered_ckpt->visit_stream(
            [&](std::istream& stream,
                const std::uint64_t bytes)
                -> lfs::Result<void> {
                auto header =
                    lfs::core::load_checkpoint_header(
                        stream, bytes);
                if (header) {
                    iteration = header->iteration;
                }
                return {};
            });
        ASSERT_TRUE(visited)
            << lfs::format_for_developer(
                   visited.error());
        ASSERT_TRUE(iteration.has_value());
        EXPECT_EQ(*iteration, 11);
        auto training =
            restored->scene_graph().training_model_uuid();
        ASSERT_TRUE(training)
            << lfs::format_for_developer(
                   training.error());
        ASSERT_TRUE(training->has_value());
        EXPECT_EQ(**training, fixed_uuid(9930));
    }

    TEST_F(ProjectDocumentCudaTest,
           OpenStreamsCkptWhenDecodedSizeExceedsMaterializeCap) {
        TemporaryDirectory temporary;
        const fs::path path =
            temporary.path / "ckpt-stream-cap.licht";
        const Uuid project_uuid = fixed_uuid(9940);
        const Uuid training_uuid = fixed_uuid(9941);
        const Uuid checkpoint_uuid = fixed_uuid(9942);
        auto document = make_empty_document(project_uuid, 100);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload =
                    PayloadBinding{
                        .fourcc = "CKPT",
                        .instance_uuid = checkpoint_uuid,
                        .source_kind = "training",
                    },
            }));
        require_status(
            document->edit_scene_graph().set_training_model_uuid(
                training_uuid));
        require_status(document->set_checkpoint(
            checkpoint_uuid,
            make_autosave_checkpoint_payload(checkpoint_uuid)));
        auto options = save_options(9943, 1600);
        options.commit.snapshot_uuid = checkpoint_uuid;
        auto saved = document->save(path, options);
        ASSERT_TRUE(saved)
            << lfs::format_for_developer(saved.error());

        {
            ProjectReader seed = require_result(ProjectReader::open(path));
            const ChunkInfo* ckpt =
                seed.find(FOURCC_CKPT, checkpoint_uuid);
            ASSERT_NE(ckpt, nullptr);
            auto ckpt_bytes = require_result(seed.read_chunk(*ckpt));
            ProjectWriter writer = require_result(
                ProjectWriter::append(
                    path,
                    AppendOptions{
                        .index_compression =
                            IndexCompression::
                                StoredForDeterministicTests,
                        .disk_reserve_bytes = 0,
                    }));
            require_status(writer.plan_commit(
                CommitOptions{
                    .kind = CommitKind::Explicit,
                    .commit_uuid = fixed_uuid(9944),
                    .snapshot_uuid = checkpoint_uuid,
                    .wallclock_unix_ns = 1700,
                }));
            require_status(writer.preflight(ckpt_bytes.size()));
            for (const auto& chunk : seed.chunks()) {
                if (!chunk.is_live()) {
                    continue;
                }
                if (chunk.key.fourcc == FOURCC_CKPT) {
                    require_status(writer.write_chunk(
                        chunk.key, ckpt_bytes,
                        ChunkWriteOptions{
                            .chunk_version = 1,
                            .compression = chunk.compression,
                            .tensor_payload = true,
                            .block_crcs = true,
                        }));
                    continue;
                }
                auto proof =
                    require_result(seed.make_clean_proof(chunk, 1));
                require_status(writer.reuse_if_clean(proof, 1));
            }
            require_status(writer.commit());
        }

        ProjectReader probe = require_result(ProjectReader::open(path));
        const ChunkInfo* row =
            probe.find(FOURCC_CKPT, checkpoint_uuid);
        ASSERT_NE(row, nullptr);
        ASSERT_GT(row->uncompressed_bytes, 1u);
        ASSERT_TRUE(row->block_crc_table.has_value());
        EXPECT_TRUE(row->compression == Compression::ZstdFramed ||
                    row->compression == Compression::ByteShuffleZstdFramed);

        struct PayloadCapGuard {
            explicit PayloadCapGuard(const std::uint64_t value) {
                detail::set_max_payload_materialized_bytes_for_testing(value);
            }
            PayloadCapGuard(const PayloadCapGuard&) = delete;
            PayloadCapGuard& operator=(const PayloadCapGuard&) = delete;
            ~PayloadCapGuard() {
                detail::set_max_payload_materialized_bytes_for_testing(
                    std::nullopt);
            }
        };
        const PayloadCapGuard cap(row->uncompressed_bytes - 1);
        auto materialized = probe.read_chunk(*row);
        ASSERT_FALSE(materialized);
        EXPECT_EQ(materialized.error().code(),
                  lfs::ErrorCode::ResourceExhausted);

        auto opened = require_result_ptr(ProjectDocument::open(path));
        const auto* checkpoint = opened->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(checkpoint, nullptr);
        std::optional<lfs::core::CheckpointHeader> header;
        std::optional<lfs::core::SplatData> splat;
        auto visited = checkpoint->visit_stream(
            [&](std::istream& stream, const std::uint64_t bytes)
                -> lfs::Result<void> {
                auto loaded_header =
                    lfs::core::load_checkpoint_header(stream, bytes);
                if (!loaded_header) {
                    return {};
                }
                header = *loaded_header;
                stream.clear();
                stream.seekg(0);
                if (!stream) {
                    return {};
                }
                auto loaded_splat =
                    lfs::core::load_checkpoint_splat_data(stream, bytes);
                if (loaded_splat) {
                    splat = std::move(*loaded_splat);
                }
                return {};
            });
        ASSERT_TRUE(visited)
            << lfs::format_for_developer(visited.error());
        ASSERT_TRUE(header.has_value());
        EXPECT_EQ(header->iteration, 11);
        EXPECT_EQ(header->num_gaussians, 2u);
        ASSERT_TRUE(splat.has_value());
        EXPECT_EQ(splat->size(), 2);
        EXPECT_EQ(splat->get_max_sh_degree(), 0);
        const auto expected = make_splat(2);
        EXPECT_EQ(tensor_bytes(splat->means_raw()),
                  tensor_bytes(expected->means_raw()));
    }

    TEST(ProjectDocumentTest,
         StreamHydrateDeferredSpltMatchesMaterializedAndContentHash) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "splat-stream.licht";
        const Uuid project_uuid = fixed_uuid(12100);
        const Uuid splat_uuid = fixed_uuid(12101);
        auto model = make_splat(8);
        model->set_frozen_ranges({{1, 2}, {5, 1}});
        write_one_splat_document(path, *model, project_uuid, splat_uuid, 12110);

        ProjectReader probe = require_result(ProjectReader::open(path));
        const ChunkInfo* row = probe.find(FOURCC_SPLT, splat_uuid);
        ASSERT_NE(row, nullptr);
        EXPECT_EQ(row->compression, Compression::ZstdFramed);
        auto raw_bytes = require_result(probe.read_chunk(*row));
        const auto raw_hash = xxh3_128(raw_bytes);

        auto materialized = require_result_ptr(ProjectDocument::open(path));
        ASSERT_NE(materialized->find_splat(splat_uuid), nullptr);
        Scene materialized_scene;
        auto materialized_report = materialized->hydrate(materialized_scene);
        ASSERT_TRUE(materialized_report)
            << lfs::format_for_developer(materialized_report.error());
        const auto* materialized_node =
            materialized_scene.getNodeByUuid(splat_uuid);
        ASSERT_NE(materialized_node, nullptr);
        ASSERT_NE(materialized_node->model, nullptr);

        auto deferred = require_result_ptr(ProjectDocument::open(
            path, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
        EXPECT_EQ(deferred->find_splat(splat_uuid), nullptr);
        ASSERT_EQ(deferred->payload_states().size(), 1u);
        EXPECT_FALSE(deferred->payload_states().front().loaded);
        EXPECT_EQ(splat_provenance_hash(*deferred, splat_uuid), raw_hash);
        Scene deferred_scene;
        auto deferred_report = deferred->hydrate(deferred_scene);
        ASSERT_TRUE(deferred_report)
            << lfs::format_for_developer(deferred_report.error());
        const auto* deferred_node = deferred_scene.getNodeByUuid(splat_uuid);
        ASSERT_NE(deferred_node, nullptr);
        ASSERT_NE(deferred_node->model, nullptr);
        expect_splats_bit_equal(*materialized_node->model, *deferred_node->model);

        rewrite_splat_chunk(path, splat_uuid,
                            Compression::ByteShuffleZstdFramed, 12120);
        ProjectReader shuffled = require_result(ProjectReader::open(path));
        const ChunkInfo* shuffled_row = shuffled.find(FOURCC_SPLT, splat_uuid);
        ASSERT_NE(shuffled_row, nullptr);
        ASSERT_EQ(raw_bytes.size() % 4, 0u);
        EXPECT_EQ(shuffled_row->compression, Compression::ByteShuffleZstdFramed);
        auto shuffled_bytes = require_result(shuffled.read_chunk(*shuffled_row));
        EXPECT_EQ(shuffled_bytes, raw_bytes);

        auto shuffled_deferred = require_result_ptr(ProjectDocument::open(
            path, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
        Scene shuffled_scene;
        auto shuffled_report = shuffled_deferred->hydrate(shuffled_scene);
        ASSERT_TRUE(shuffled_report)
            << lfs::format_for_developer(shuffled_report.error());
        const auto* shuffled_node = shuffled_scene.getNodeByUuid(splat_uuid);
        ASSERT_NE(shuffled_node, nullptr);
        ASSERT_NE(shuffled_node->model, nullptr);
        expect_splats_bit_equal(*materialized_node->model, *shuffled_node->model);
        EXPECT_EQ(splat_provenance_hash(*shuffled_deferred, splat_uuid),
                  xxh3_128(shuffled_bytes));
    }

    TEST(ProjectDocumentTest,
         HydrationPipelineTensorChecksumsMatchMaterialized) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "splat-checksum.licht";
        const Uuid project_uuid = fixed_uuid(12200);
        const Uuid splat_uuid = fixed_uuid(12201);
        auto model = make_splat(8);
        model->set_frozen_ranges({{1, 2}, {5, 1}});
        write_one_splat_document(path, *model, project_uuid, splat_uuid, 12210);
        rewrite_splat_chunk(path, splat_uuid,
                            Compression::ByteShuffleZstdFramed, 12220);

        auto materialized = require_result_ptr(ProjectDocument::open(path));
        Scene materialized_scene;
        auto materialized_report = materialized->hydrate(materialized_scene);
        ASSERT_TRUE(materialized_report)
            << lfs::format_for_developer(materialized_report.error());
        const auto* materialized_node =
            materialized_scene.getNodeByUuid(splat_uuid);
        ASSERT_NE(materialized_node, nullptr);
        ASSERT_NE(materialized_node->model, nullptr);

        auto deferred = require_result_ptr(ProjectDocument::open(
            path, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
        Scene deferred_scene;
        auto deferred_report = deferred->hydrate(deferred_scene);
        ASSERT_TRUE(deferred_report)
            << lfs::format_for_developer(deferred_report.error());
        const auto* deferred_node = deferred_scene.getNodeByUuid(splat_uuid);
        ASSERT_NE(deferred_node, nullptr);
        ASSERT_NE(deferred_node->model, nullptr);

        const auto checksum = [](const Tensor& tensor) {
            const auto bytes = tensor_bytes(tensor);
            return xxh3_128(bytes);
        };
        EXPECT_EQ(checksum(materialized_node->model->means()),
                  checksum(deferred_node->model->means()));
        EXPECT_EQ(checksum(materialized_node->model->sh0()),
                  checksum(deferred_node->model->sh0()));
        EXPECT_EQ(checksum(materialized_node->model->scaling_raw()),
                  checksum(deferred_node->model->scaling_raw()));
        EXPECT_EQ(checksum(materialized_node->model->rotation_raw()),
                  checksum(deferred_node->model->rotation_raw()));
        EXPECT_EQ(checksum(materialized_node->model->opacity_raw()),
                  checksum(deferred_node->model->opacity_raw()));
        expect_splats_bit_equal(*materialized_node->model, *deferred_node->model);
    }

    TEST(ProjectDocumentTest, StreamHydrateForwardsMonotonicPayloadProgress) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "splat-progress.licht";
        const Uuid project_uuid = fixed_uuid(12180);
        const Uuid splat_uuid = fixed_uuid(12181);
        auto model = make_splat(16);
        write_one_splat_document(path, *model, project_uuid, splat_uuid, 12190);

        struct WindowGuard {
            explicit WindowGuard(const std::size_t bytes) {
                detail::set_splat_stream_window_bytes_for_testing(bytes);
            }
            WindowGuard(const WindowGuard&) = delete;
            WindowGuard& operator=(const WindowGuard&) = delete;
            ~WindowGuard() {
                detail::set_splat_stream_window_bytes_for_testing(std::nullopt);
            }
        };
        const WindowGuard window(64);
        auto deferred = require_result_ptr(ProjectDocument::open(
            path, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
        std::vector<std::pair<std::size_t, std::size_t>> reports;
        Scene live;
        auto staged = deferred->stage_hydration(
            live, {}, {},
            [&](const std::size_t consumed, const std::size_t total) {
                reports.emplace_back(consumed, total);
            });
        ASSERT_TRUE(staged) << lfs::format_for_developer(staged.error());
        ASSERT_GE(reports.size(), 2u);
        EXPECT_EQ(reports.back().first, reports.back().second);
        for (std::size_t i = 0; i < reports.size(); ++i) {
            EXPECT_EQ(reports[i].second, reports.back().second);
            if (i > 0) {
                EXPECT_LE(reports[i - 1].first, reports[i].first);
            }
        }
        EXPECT_GT(reports.back().first, 0u);
    }

    TEST(ProjectDocumentTest, ScopedUndoHydrationLeavesSiblingPayloadsDeferred) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "scoped-undo-hydration.licht";
        write_phase_a_fixture(path);
        auto document = require_result_ptr(ProjectDocument::open(
            path, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
        const std::array payload_uuids{
            fixed_uuid(952), fixed_uuid(953), fixed_uuid(954)};

        for (const auto target_uuid : payload_uuids) {
            Scene live;
            auto shell = document->stage_shell(live);
            ASSERT_TRUE(shell) << lfs::format_for_developer(shell.error());
            live.commitRestoreStage(std::move(*shell));
            const std::array targets{target_uuid};
            auto staged = document->stage_payload_hydration_for_nodes(
                live, targets);
            ASSERT_TRUE(staged) << lfs::format_for_developer(staged.error());
            const auto report = ProjectDocument::commit_partial_hydration(
                live, std::move(*staged), false);
            EXPECT_EQ(report.hydrated_payload_units, 1u);
            EXPECT_EQ(report.invalidated_payload_units, 0u);

            for (const auto uuid : payload_uuids) {
                const auto* node = live.getNodeByUuid(uuid);
                ASSERT_NE(node, nullptr);
                const bool selected = uuid == target_uuid;
                EXPECT_EQ(node->payload_hydration,
                          selected ? lfs::core::PayloadHydrationState::Loaded
                                   : lfs::core::PayloadHydrationState::Unloaded);
                if (node->type == lfs::core::NodeType::SPLAT) {
                    EXPECT_EQ(static_cast<bool>(node->model), selected);
                } else if (node->type == lfs::core::NodeType::POINTCLOUD) {
                    EXPECT_EQ(static_cast<bool>(node->point_cloud), selected);
                } else if (node->type == lfs::core::NodeType::MESH) {
                    EXPECT_EQ(static_cast<bool>(node->mesh), selected);
                }
            }
        }
    }

    TEST(ProjectDocumentTest,
         OversizedSpltAutoDefersOnOpenAndStreamHydrates) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "splat-auto-defer.licht";
        const Uuid project_uuid = fixed_uuid(12130);
        const Uuid splat_uuid = fixed_uuid(12131);
        auto model = make_splat(6);
        model->set_frozen_ranges({{0, 2}});
        auto reference_payload = require_result(SplatChapterPayload::capture(
            *model, SplatSourceKind::ImportedPly, false));
        auto reference = require_result(reference_payload.hydrate());
        write_one_splat_document(path, *model, project_uuid, splat_uuid, 12140);
        rewrite_splat_chunk(path, splat_uuid, Compression::ByteShuffleZstdFramed,
                            12141, true);

        ProjectReader probe = require_result(ProjectReader::open(path));
        const ChunkInfo* row = probe.find(FOURCC_SPLT, splat_uuid);
        ASSERT_NE(row, nullptr);
        ASSERT_GT(row->uncompressed_bytes, 1u);
        const auto raw_bytes = require_result(probe.read_chunk(*row));

        const PayloadCapGuard cap(row->uncompressed_bytes - 1);
        auto exhausted = probe.read_chunk(*row);
        ASSERT_FALSE(exhausted);
        EXPECT_EQ(exhausted.error().code(), lfs::ErrorCode::ResourceExhausted);

        auto opened = require_result_ptr(ProjectDocument::open(path));
        EXPECT_EQ(opened->find_splat(splat_uuid), nullptr);
        ASSERT_EQ(opened->payload_states().size(), 1u);
        EXPECT_EQ(opened->payload_states().front().fourcc, FOURCC_SPLT);
        EXPECT_EQ(opened->payload_states().front().instance_uuid, splat_uuid);
        EXPECT_FALSE(opened->payload_states().front().loaded);
        EXPECT_EQ(splat_provenance_hash(*opened, splat_uuid), xxh3_128(raw_bytes));

        Scene live;
        auto report = opened->hydrate(live);
        ASSERT_TRUE(report) << lfs::format_for_developer(report.error());
        const auto* node = live.getNodeByUuid(splat_uuid);
        ASSERT_NE(node, nullptr);
        ASSERT_NE(node->model, nullptr);
        expect_splats_bit_equal(*reference, *node->model);
    }

    TEST(ProjectDocumentTest,
         ByteShuffleZstdFallsBackWhenSpltSizeIsNotMultipleOfFour) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "splat-zstd-fallback.licht";
        const Uuid project_uuid = fixed_uuid(12150);
        const Uuid splat_uuid = fixed_uuid(12151);
        auto model = make_splat(3);
        model->deleted() = Tensor::zeros({std::size_t{3}}, Device::CPU,
                                         DataType::Bool);
        auto reference_payload = require_result(SplatChapterPayload::capture(
            *model, SplatSourceKind::ImportedPly, false));
        auto reference = require_result(reference_payload.hydrate());
        write_one_splat_document(path, *model, project_uuid, splat_uuid, 12160);

        ProjectReader before = require_result(ProjectReader::open(path));
        const ChunkInfo* source = before.find(FOURCC_SPLT, splat_uuid);
        ASSERT_NE(source, nullptr);
        auto raw_bytes = require_result(before.read_chunk(*source));
        ASSERT_NE(raw_bytes.size() % 4, 0u);

        rewrite_splat_chunk(path, splat_uuid,
                            Compression::ByteShuffleZstdFramed, 12170);
        ProjectReader after = require_result(ProjectReader::open(path));
        const ChunkInfo* row = after.find(FOURCC_SPLT, splat_uuid);
        ASSERT_NE(row, nullptr);
        EXPECT_EQ(row->compression, Compression::ZstdFramed);

        auto deferred = require_result_ptr(ProjectDocument::open(
            path, ProjectDocumentOpenOptions{.defer_geometry_payloads = true}));
        Scene live;
        auto report = deferred->hydrate(live);
        ASSERT_TRUE(report) << lfs::format_for_developer(report.error());
        const auto* node = live.getNodeByUuid(splat_uuid);
        ASSERT_NE(node, nullptr);
        ASSERT_NE(node->model, nullptr);
        expect_splats_bit_equal(*reference, *node->model);
        EXPECT_EQ(splat_provenance_hash(*deferred, splat_uuid),
                  xxh3_128(raw_bytes));
    }

    TEST_F(ProjectDocumentCudaTest,
           SaveCopiesFileBackedCkptVerbatimWhenCleanProofIsLost) {
        TemporaryDirectory temporary;
        const fs::path path =
            temporary.path / "ckpt-verbatim-no-proof.licht";
        const Uuid project_uuid = fixed_uuid(9950);
        const Uuid training_uuid = fixed_uuid(9951);
        const Uuid checkpoint_uuid = fixed_uuid(9952);
        auto document = make_empty_document(project_uuid, 100);
        require_status(document->edit_scene_graph().upsert_node(
            SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload =
                    PayloadBinding{
                        .fourcc = "CKPT",
                        .instance_uuid = checkpoint_uuid,
                        .source_kind = "training",
                    },
            }));
        require_status(
            document->edit_scene_graph().set_training_model_uuid(
                training_uuid));
        require_status(document->set_checkpoint(
            checkpoint_uuid,
            make_autosave_checkpoint_payload(checkpoint_uuid)));
        auto seed_options = save_options(9953, 1600);
        seed_options.commit.snapshot_uuid = checkpoint_uuid;
        auto seeded = document->save(path, seed_options);
        ASSERT_TRUE(seeded)
            << lfs::format_for_developer(seeded.error());

        std::vector<std::byte> logical_payload;
        {
            ProjectReader seed = require_result(ProjectReader::open(path));
            const ChunkInfo* ckpt =
                seed.find(FOURCC_CKPT, checkpoint_uuid);
            ASSERT_NE(ckpt, nullptr);
            logical_payload = require_result(seed.read_chunk(*ckpt));
            ProjectWriter writer = require_result(
                ProjectWriter::append(
                    path,
                    AppendOptions{
                        .index_compression =
                            IndexCompression::
                                StoredForDeterministicTests,
                        .disk_reserve_bytes = 0,
                    }));
            require_status(writer.plan_commit(
                CommitOptions{
                    .kind = CommitKind::Explicit,
                    .commit_uuid = fixed_uuid(9954),
                    .snapshot_uuid = checkpoint_uuid,
                    .wallclock_unix_ns = 1700,
                }));
            require_status(writer.preflight(logical_payload.size()));
            for (const auto& chunk : seed.chunks()) {
                if (!chunk.is_live()) {
                    continue;
                }
                if (chunk.key.fourcc == FOURCC_CKPT) {
                    require_status(writer.write_chunk(
                        chunk.key, logical_payload,
                        ChunkWriteOptions{
                            .chunk_version = 1,
                            .compression = chunk.compression,
                            .tensor_payload = true,
                            .block_crcs = true,
                        }));
                    continue;
                }
                auto proof =
                    require_result(seed.make_clean_proof(chunk, 1));
                require_status(writer.reuse_if_clean(proof, 1));
            }
            require_status(writer.commit());
        }

        ProjectReader probe = require_result(ProjectReader::open(path));
        const ChunkInfo* source_row =
            probe.find(FOURCC_CKPT, checkpoint_uuid);
        ASSERT_NE(source_row, nullptr);
        ASSERT_GT(source_row->uncompressed_bytes, 1u);
        ASSERT_TRUE(source_row->block_crc_table.has_value());
        EXPECT_TRUE(source_row->compression == Compression::ZstdFramed ||
                    source_row->compression ==
                        Compression::ByteShuffleZstdFramed);
        const auto source_compression = source_row->compression;
        const auto source_uncompressed = source_row->uncompressed_bytes;
        const auto source_version = source_row->chunk_version;
        const auto source_block_crc_count =
            source_row->block_crc_table->entries.size();
        const auto source_payload_offset = source_row->payload_offset;
        const auto source_generation = probe.commit().generation;

        auto opened = require_result_ptr(ProjectDocument::open(path));
        const auto* checkpoint = opened->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(checkpoint, nullptr);
        EXPECT_TRUE(checkpoint->is_clean_reference());
        opened->drop_checkpoint_clean_proof_for_testing(checkpoint_uuid);
        EXPECT_FALSE(checkpoint->is_clean_reference());

        struct PayloadCapGuard {
            explicit PayloadCapGuard(const std::uint64_t value) {
                detail::set_max_payload_materialized_bytes_for_testing(value);
            }
            PayloadCapGuard(const PayloadCapGuard&) = delete;
            PayloadCapGuard& operator=(const PayloadCapGuard&) = delete;
            ~PayloadCapGuard() {
                detail::set_max_payload_materialized_bytes_for_testing(
                    std::nullopt);
            }
        };
        const PayloadCapGuard cap(source_uncompressed - 1);
        auto materialized = probe.read_chunk(*source_row);
        ASSERT_FALSE(materialized);
        EXPECT_EQ(materialized.error().code(),
                  lfs::ErrorCode::ResourceExhausted);

        auto rewrite_options = save_options(9955, 1800);
        rewrite_options.commit.snapshot_uuid = checkpoint_uuid;
        auto rewritten = opened->save(path, rewrite_options);
        ASSERT_TRUE(rewritten)
            << lfs::format_for_developer(rewritten.error());
        EXPECT_GE(rewritten->rewritten_chunks, 1u);
        EXPECT_GT(rewritten->generation, source_generation);

        auto reopened = require_result_ptr(ProjectDocument::open(path));
        const auto* restored = reopened->find_checkpoint(checkpoint_uuid);
        ASSERT_NE(restored, nullptr);

        std::vector<std::byte> restored_logical;
        std::optional<lfs::core::CheckpointHeader> header;
        bool restored_read_ok = false;
        auto visited = restored->visit_stream(
            [&](std::istream& stream, const std::uint64_t bytes)
                -> lfs::Result<void> {
                auto loaded_header =
                    lfs::core::load_checkpoint_header(stream, bytes);
                if (loaded_header) {
                    header = *loaded_header;
                }
                stream.clear();
                stream.seekg(0);
                restored_logical.resize(static_cast<std::size_t>(bytes));
                if (bytes != 0) {
                    stream.read(
                        reinterpret_cast<char*>(restored_logical.data()),
                        static_cast<std::streamsize>(bytes));
                }
                restored_read_ok =
                    static_cast<bool>(stream) &&
                    static_cast<std::uint64_t>(stream.gcount()) == bytes;
                return {};
            });
        ASSERT_TRUE(visited)
            << lfs::format_for_developer(visited.error());
        ASSERT_TRUE(header.has_value());
        EXPECT_EQ(header->iteration, 11);
        EXPECT_EQ(header->num_gaussians, 2u);
        ASSERT_TRUE(restored_read_ok);
        EXPECT_EQ(restored_logical, logical_payload);

        ProjectReader after = require_result(ProjectReader::open(path));
        const ChunkInfo* copied =
            after.find(FOURCC_CKPT, checkpoint_uuid);
        ASSERT_NE(copied, nullptr);
        EXPECT_EQ(copied->uncompressed_bytes, source_uncompressed);
        EXPECT_EQ(copied->compression, source_compression);
        EXPECT_EQ(copied->chunk_version, source_version);
        ASSERT_TRUE(copied->block_crc_table.has_value());
        EXPECT_EQ(copied->block_crc_table->entries.size(),
                  source_block_crc_count);
        EXPECT_NE(copied->payload_offset, source_payload_offset);
    }

    // Saves that verify the file they wrote (an unbound save, Save As, an
    // autosave) check a checkpoint record by record, so they succeed when it is
    // larger than any payload the reader may decode into one buffer.
    TEST(ProjectDocumentTest, VerifiedSavesKeepCheckpointLargerThanMaterializeCap) {
        TemporaryDirectory temporary;
        const fs::path unbound = temporary.path / "large-ckpt-unbound.licht";
        const fs::path source = temporary.path / "large-ckpt.licht";
        const fs::path copy = temporary.path / "large-ckpt-copy.licht";
        const Uuid project_uuid = fixed_uuid(19'700);
        const Uuid training_uuid = fixed_uuid(19'701);
        const std::array checkpoint_uuids{fixed_uuid(19'702), fixed_uuid(19'703),
                                          fixed_uuid(19'704)};
        // A save reads only the bound checkpoint's header. The rest is half
        // noise and half zeros, so the stored chunk is smaller than the cap
        // and only its decoded size is above it, as in a real checkpoint.
        std::vector<std::vector<std::byte>> payloads;
        for (std::uint32_t state = 1; const auto& uuid : checkpoint_uuids) {
            (void)uuid;
            auto& bytes = payloads.emplace_back(256 * 1024);
            for (std::size_t index = 0; index < bytes.size() / 2; ++index) {
                state = state * 1664525u + 1013904223u;
                bytes[index] = static_cast<std::byte>(state >> 24);
            }
            const lfs::core::CheckpointHeader header{
                .iteration = static_cast<std::int32_t>(100 * payloads.size()),
                .num_gaussians = 1,
            };
            std::memcpy(bytes.data(), &header, sizeof(header));
        }
        const auto bind_checkpoint = [&](ProjectDocument& document, const std::size_t index) {
            require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .child_order = 0,
                .payload = PayloadBinding{
                    .fourcc = "CKPT",
                    .instance_uuid = checkpoint_uuids[index],
                    .source_kind = "training",
                },
            }));
            require_status(document.edit_scene_graph().set_training_model_uuid(training_uuid));
            require_status(document.set_checkpoint(
                checkpoint_uuids[index],
                require_result(LazyChunkValue::from_owned(payloads[index], checkpoint_uuids[index]))));
        };
        const auto options_for = [&](const std::size_t index, const std::uint64_t tag) {
            auto options = save_options(tag, 1000 + tag);
            options.commit.snapshot_uuid = checkpoint_uuids[index];
            return options;
        };
        const auto expect_checkpoint = [&](const fs::path& path, const std::size_t index) {
            ProjectReader reader = require_result(ProjectReader::open(path));
            require_status(reader.verify_all());
            const ChunkInfo* row = reader.find(FOURCC_CKPT, checkpoint_uuids[index]);
            ASSERT_NE(row, nullptr) << lfs::core::path_to_utf8(path);
            auto whole = reader.read_chunk(*row);
            ASSERT_FALSE(whole) << "the lowered cap must refuse a whole-payload read";
            EXPECT_EQ(whole.error().code(), lfs::ErrorCode::ResourceExhausted);
            auto bounded = require_result(reader.open_bounded_stream(*row));
            std::vector<std::byte> read(static_cast<std::size_t>(bounded.size()));
            bounded.stream().read(reinterpret_cast<char*>(read.data()),
                                  static_cast<std::streamsize>(read.size()));
            EXPECT_EQ(bounded.stream().gcount(), static_cast<std::streamsize>(read.size()));
            EXPECT_EQ(read, payloads[index]);
        };
        const PayloadCapGuard cap(payloads.front().size() - 1);

        {
            auto document = make_empty_document(project_uuid, 100);
            bind_checkpoint(*document, 0);
            auto options = options_for(0, 19'710);
            options.leave_unbound = true;
            auto saved = document->save(unbound, options);
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }
        expect_checkpoint(unbound, 0);

        {
            auto document = make_empty_document(project_uuid, 100);
            bind_checkpoint(*document, 0);
            auto saved = document->save(source, options_for(0, 19'711));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }
        auto document = require_result_ptr(ProjectDocument::open(source));
        bind_checkpoint(*document, 1);
        auto saved_as = document->save_as(copy, options_for(1, 19'712));
        ASSERT_TRUE(saved_as) << lfs::format_for_developer(saved_as.error());
        expect_checkpoint(copy, 1);

        bind_checkpoint(*document, 2);
        const fs::path sidecar = autosave_sidecar_path(copy);
        auto autosaved = document->save_autosave(
            sidecar, ProjectDocumentAutosaveOptions{
                         .file_uuid = fixed_uuid(19'713),
                         .base_explicit_commit_uuid = saved_as->commit_uuid,
                         .autosave_sequence = 1,
                         .snapshot_uuid = checkpoint_uuids[2],
                         .index_compression = IndexCompression::StoredForDeterministicTests,
                         .disk_reserve_bytes = 0,
                     });
        ASSERT_TRUE(autosaved) << lfs::format_for_developer(autosaved.error());
        expect_checkpoint(sidecar, 2);
    }

    TEST(ProjectDocumentTest,
         HeadlessOpenWithoutRecoverKeepsSidecarUntilExplicitHeadAdvances) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "headless-decline.licht";
        const fs::path sidecar =
            autosave_sidecar_path(master);
        write_phase_a_fixture(master);
        auto base = ProjectReader::open(master);
        ASSERT_TRUE(base);
        auto autosave_document = require_result_ptr(ProjectDocument::open(master));
        require_status(
            autosave_document->edit_view().dom().set(
                "headless_recovery_marker",
                std::string{"autosaved"}));
        auto autosaved =
            autosave_document->save_autosave(
                sidecar,
                ProjectDocumentAutosaveOptions{
                    .file_uuid = fixed_uuid(9860),
                    .base_explicit_commit_uuid =
                        base->commit().commit_uuid,
                    .autosave_sequence = 9,
                    .snapshot_uuid =
                        fixed_uuid(9861),
                    .index_compression =
                        IndexCompression::
                            StoredForDeterministicTests,
                    .disk_reserve_bytes = 0,
                });
        ASSERT_TRUE(autosaved)
            << lfs::format_for_developer(
                   autosaved.error());
        auto offered =
            inspect_autosave_recovery(master);
        ASSERT_TRUE(offered);
        EXPECT_EQ(offered->disposition,
                  RecoveryDisposition::Offer);

        // This low-level document test opens the durable
        // master and leave the valid offer untouched.
        auto opened_master = require_result_ptr(ProjectDocument::open(master));
        EXPECT_TRUE(fs::is_regular_file(sidecar));
        EXPECT_FALSE(
            opened_master->view().dom().get_json(
                                           "headless_recovery_marker")
                .has_value());
        require_status(
            opened_master->edit_view().dom().set(
                "explicit_marker",
                std::string{"saved"}));
        auto options = save_options(9862, 1200);
        auto explicit_save =
            opened_master->save(master, options);
        ASSERT_TRUE(explicit_save)
            << lfs::format_for_developer(
                   explicit_save.error());
        EXPECT_TRUE(fs::is_regular_file(sidecar));
        auto stale =
            inspect_autosave_recovery(master);
        ASSERT_TRUE(stale);
        EXPECT_EQ(stale->disposition,
                  RecoveryDisposition::StaleDeleted);
        EXPECT_FALSE(fs::exists(sidecar));
    }

    TEST(ProjectDocumentTest,
         OpenInspectionDeletesOwnedOrphanCompactionTemps) {
        TemporaryDirectory temporary;
        const fs::path master =
            temporary.path / "stale-temp.licht";
        write_phase_a_fixture(master);
        const fs::path orphan =
            temporary.path /
            "stale-temp.compact.killed.1.0.tmp.licht";
        {
            std::ofstream output(
                orphan,
                std::ios::binary |
                    std::ios::trunc);
            output << "partial compaction";
        }
        ASSERT_TRUE(fs::exists(orphan));
        auto inspection =
            inspect_autosave_recovery(master);
        ASSERT_TRUE(inspection)
            << lfs::format_for_developer(
                   inspection.error());
        EXPECT_EQ(
            inspection->disposition,
            RecoveryDisposition::StaleDeleted);
        EXPECT_FALSE(fs::exists(orphan));
        EXPECT_NE(
            std::ranges::find(
                inspection->deleted_paths,
                orphan),
            inspection->deleted_paths.end());
    }

#if defined(__linux__)
    TEST(ProjectDocumentTest,
         AutosaveSigkillAtEveryBoundaryLeavesCompleteOldOrNewSidecar) {
        TemporaryDirectory temporary;
        for (int boundary_value =
                 static_cast<int>(
                     CommitBoundary::
                         CurrentHeadValidated);
             boundary_value <=
             static_cast<int>(
                 CommitBoundary::Committed);
             ++boundary_value) {
            const auto boundary =
                static_cast<CommitBoundary>(
                    boundary_value);
            SCOPED_TRACE(std::format(
                "autosave boundary {}",
                boundary_value));
            const fs::path master =
                temporary.path /
                std::format(
                    "autosave-crash-{}.licht",
                    boundary_value);
            const fs::path sidecar =
                autosave_sidecar_path(master);
            write_phase_a_fixture(master);
            const auto master_before =
                read_file_bytes(master);
            const auto base =
                ProjectReader::open(master);
            ASSERT_TRUE(base);
            {
                auto document = require_result_ptr(ProjectDocument::open(master));
                require_status(
                    document->edit_view()
                        .dom()
                        .set(
                            "crash_marker",
                            std::string{"old"}));
                auto saved =
                    document->save_autosave(
                        sidecar,
                        ProjectDocumentAutosaveOptions{
                            .file_uuid =
                                fixed_uuid(
                                    1100 +
                                    boundary_value *
                                        10),
                            .base_explicit_commit_uuid =
                                base->commit()
                                    .commit_uuid,
                            .autosave_sequence =
                                1,
                            .snapshot_uuid =
                                fixed_uuid(
                                    1101 +
                                    boundary_value *
                                        10),
                            .index_compression =
                                IndexCompression::
                                    StoredForDeterministicTests,
                            .disk_reserve_bytes =
                                0,
                            .boundary_observer =
                                {},
                        });
                ASSERT_TRUE(saved)
                    << lfs::format_for_developer(
                           saved.error());
            }

            const pid_t child = ::fork();
            ASSERT_GE(child, 0);
            if (child == 0) {
                try {
                    auto document =
                        ProjectDocument::open(
                            master);
                    if (!document) {
                        ::_exit(101);
                    }
                    auto edited =
                        document->edit_view()
                            .dom()
                            .set(
                                "crash_marker",
                                std::string{"new"});
                    if (!edited) {
                        ::_exit(102);
                    }
                    auto saved =
                        document->save_autosave(
                            sidecar,
                            ProjectDocumentAutosaveOptions{
                                .file_uuid =
                                    fixed_uuid(
                                        1102 +
                                        boundary_value *
                                            10),
                                .base_explicit_commit_uuid =
                                    base->commit()
                                        .commit_uuid,
                                .autosave_sequence =
                                    2,
                                .snapshot_uuid =
                                    fixed_uuid(
                                        1103 +
                                        boundary_value *
                                            10),
                                .index_compression =
                                    IndexCompression::
                                        StoredForDeterministicTests,
                                .disk_reserve_bytes =
                                    0,
                                .boundary_observer =
                                    [boundary](
                                        const CommitBoundary
                                            reached) {
                                        if (reached ==
                                            boundary) {
                                            ::kill(
                                                ::getpid(),
                                                SIGKILL);
                                        }
                                    },
                            });
                    (void)saved;
                } catch (...) {
                    ::_exit(103);
                }
                ::_exit(104);
            }
            int status = 0;
            ASSERT_EQ(
                ::waitpid(child, &status, 0),
                child);
            ASSERT_TRUE(WIFSIGNALED(status));
            EXPECT_EQ(
                WTERMSIG(status), SIGKILL);
            EXPECT_EQ(
                read_file_bytes(master),
                master_before);

            auto inspection =
                inspect_autosave_recovery(
                    master);
            ASSERT_TRUE(inspection)
                << lfs::format_for_developer(
                       inspection.error());
            ASSERT_EQ(
                inspection->disposition,
                RecoveryDisposition::Offer);
            ASSERT_TRUE(
                inspection->selected_path);
            EXPECT_TRUE(
                inspection
                        ->autosave_sequence ==
                    1 ||
                inspection
                        ->autosave_sequence ==
                    2);
            const fs::path materialized =
                temporary.path /
                std::format(
                    "autosave-recovered-{}.licht",
                    boundary_value);
            require_status(
                materialize_recovered_project(
                    master,
                    *inspection
                         ->selected_path,
                    materialized));
            auto recovered =
                ProjectReader::open(
                    materialized);
            ASSERT_TRUE(recovered);
            require_status(
                recovered->verify_all());
            auto recovered_document =
                require_result_ptr(ProjectDocument::open(materialized));
            const auto payload_marker =
                recovered_document->view()
                    .dom()
                    .get<std::string>(
                        "crash_marker");
            ASSERT_TRUE(payload_marker);
            EXPECT_EQ(
                *payload_marker,
                inspection->autosave_sequence == 1
                    ? "old"
                    : "new");
        }
    }
#endif

    TEST(ProjectDocumentTest, HeadlessAdoptionResolvesCurrentPresetPathReferences) {
        TemporaryDirectory temporary;
        const auto project_path = temporary.path / "training.licht";
        const auto dataset = temporary.path / "dataset";
        fs::create_directories(dataset / "images");
        write_solid_png(dataset / "images" / "frame.png", 1, 1);
        std::ofstream(dataset / "transforms.json") << R"({
            "w":1,"h":1,"fl_x":1,"fl_y":1,"cx":0.5,"cy":0.5,
            "frames":[{"file_path":"images/frame.png","transform_matrix":
                [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]})";
        const auto background = temporary.path / "background.png";
        const auto sidecar = temporary.path / "appearance.ppisp";
        write_solid_png(background, 1, 1);
        write_file_bytes(sidecar, lfs::test::licht::byte_vector("generated-sidecar"));

        auto document = make_empty_document(fixed_uuid(2390), 100);
        bind_dataset(*document, dataset);
        auto snapshot = require_result(document->parameters().snapshot());
        snapshot.active_strategy = "mcmc";
        snapshot.mcmc_current.bg_image_path = background;
        snapshot.mcmc_current.ppisp_sidecar_path = sidecar;
        snapshot.mcmc_current_references.background_image_reference = require_result(
            upsert_path_reference(document->edit_references(), temporary.path, background,
                                  "presets.mcmc.current.background_image", "background_image"));
        snapshot.mcmc_current_references.ppisp_reference = require_result(
            upsert_path_reference(document->edit_references(), temporary.path, sidecar,
                                  "presets.mcmc.current.ppisp_sidecar", "ppisp_sidecar"));
        require_status(document->edit_parameters().set_snapshot(snapshot));
        (void)require_result(document->save(project_path, save_options(2391, 200)));

        auto reopened = require_result_ptr(ProjectDocument::open(project_path));
        snapshot = require_result(reopened->parameters().snapshot());
        ASSERT_TRUE(snapshot.mcmc_current.bg_image_path.empty());
        ASSERT_TRUE(snapshot.mcmc_current.ppisp_sidecar_path.empty());
        lfs::core::param::TrainingParameters params;
        params.dataset_project = project_path;
        params.optimization.headless = true;
        const auto adopt = [&](const fs::path& root) {
            adopt_project_training_parameters(params, snapshot, dataset, "images",
                                              reopened->references(), root);
        };
        adopt(project_path.parent_path());

        // Headless adoption used to drop the background image and PPISP sidecar stored in REFS.
        EXPECT_EQ(params.optimization.bg_image_path, background);
        EXPECT_EQ(params.optimization.ppisp_sidecar_path, sidecar);
        EXPECT_EQ(params.optimization.strategy, "mcmc");
        EXPECT_TRUE(params.optimization.headless);

        const auto relocated = temporary.path / "relocated";
        fs::create_directories(relocated);
        fs::copy_file(background, relocated / background.filename());
        fs::copy_file(sidecar, relocated / sidecar.filename());
        adopt(relocated);
        EXPECT_EQ(params.optimization.bg_image_path, relocated / background.filename());
        EXPECT_EQ(params.optimization.ppisp_sidecar_path, relocated / sidecar.filename());

        write_file_bytes(relocated / background.filename(), lfs::test::licht::byte_vector("mismatch"));
        fs::remove(relocated / sidecar.filename());
        adopt(relocated);
        EXPECT_EQ(params.optimization.bg_image_path, background);
        EXPECT_EQ(params.optimization.ppisp_sidecar_path, sidecar);

        fs::remove(background);
        fs::remove(sidecar);
        adopt(relocated);
        EXPECT_EQ(params.optimization.bg_image_path, relocated / background.filename());
        EXPECT_EQ(params.optimization.ppisp_sidecar_path, relocated / sidecar.filename());

        params.overrides.optimization_json = R"({"bg_image_path":"cli-background.png","ppisp_sidecar_path":"cli.ppisp"})";
        adopt(relocated);
        EXPECT_EQ(params.optimization.bg_image_path, fs::path("cli-background.png"));
        EXPECT_EQ(params.optimization.ppisp_sidecar_path, fs::path("cli.ppisp"));
    }

    TEST(ProjectDocumentTest, HeadlessDatasetRunSkipsCamerasDisabledInTheProject) {
        if (!lfs::core::gpu_backend_available(lfs::core::default_gpu_backend()))
            GTEST_SKIP() << "GPU tensor backend unavailable";
        TemporaryDirectory temporary;
        const auto project_path = temporary.path / "training.licht";
        const auto dataset = temporary.path / "dataset";
        fs::create_directories(dataset / "images");
        for (const auto* name : {"a.png", "b.png", "c.png"})
            write_solid_png(dataset / "images" / name, 1, 1);
        std::ofstream(dataset / "transforms.json") << R"({
            "w":1,"h":1,"fl_x":1,"fl_y":1,"cx":0.5,"cy":0.5,"frames":[
            {"file_path":"images/a.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
            {"file_path":"images/b.png","transform_matrix":[[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
            {"file_path":"images/c.png","transform_matrix":[[1,0,0,2],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]})";

        // The project as saved after loading the dataset and disabling one camera.
        lfs::core::param::TrainingParameters loaded_params;
        loaded_params.dataset.data_path = dataset;
        loaded_params.dataset.images = "images";
        Scene edited;
        ASSERT_TRUE(lfs::training::loadTrainingDataIntoScene(loaded_params, edited));
        edited.setCameraTrainingEnabled(std::string("b.png"), false);
        edited.removeNode("PointCloud", false);
        auto document = make_empty_document(fixed_uuid(2392), 100);
        bind_dataset(*document, dataset);
        document->edit_scene_graph() = require_result(capture_scene_graph(edited, ScenePayloadBindings{}));
        (void)require_result(document->save(project_path, save_options(2393, 200)));

        // `--data-path training.licht --headless` adopts the project, then loads its dataset.
        auto reopened = require_result_ptr(ProjectDocument::open(project_path));
        lfs::core::param::TrainingParameters params;
        params.dataset_project = project_path;
        params.optimization.headless = true;
        adopt_project_training_parameters(params, require_result(reopened->parameters().snapshot()), dataset,
                                          "images", reopened->references(), temporary.path);
        params.disabled_camera_uids = require_result(disabled_camera_uids(reopened->scene_graph()));
        Scene scene;
        ASSERT_TRUE(lfs::training::loadTrainingDataIntoScene(params, scene));

        const auto active = scene.getActiveCameras();
        EXPECT_EQ(active.size(), 2u);
        EXPECT_TRUE(std::ranges::none_of(active, [](const auto& camera) { return camera->image_name() == "b.png"; }));
    }

    TEST(ProjectDocumentTest, EmbeddedDatasetRoundTripAndCompaction) {
        TemporaryDirectory temporary;
        const auto dataset = temporary.path / "dataset";
        const auto image = dataset / "images" / "frame.bin";
        const auto sparse = dataset / "sparse" / "0" / "cameras.bin";
        std::filesystem::create_directories(image.parent_path());
        std::filesystem::create_directories(sparse.parent_path());
        const std::vector<std::byte> image_bytes{
            std::byte{0x10}, std::byte{0x20}, std::byte{0x30}, std::byte{0x40}};
        const std::vector<std::byte> sparse_bytes{
            std::byte{0x01}, std::byte{0x03}, std::byte{0x05}};
        write_file_bytes(image, image_bytes);
        write_file_bytes(sparse, sparse_bytes);

        auto document = require_result_ptr(ProjectDocument::create(
            fixed_uuid(2401), 100));
        bind_dataset(*document, dataset);
        const auto project_path = temporary.path / "embedded.licht";
        (void)require_result(document->save(project_path, save_options(2402, 200)));

        const auto entry_for = [](const fs::path& path,
                                  const std::string& rel,
                                  const std::string& kind,
                                  const Uuid& uuid) {
            const auto bytes = read_file_bytes(path);
            return EmbeddedDatasetEntry{
                .rel_path = rel,
                .kind = kind,
                .chunk_uuid = uuid,
                .bytes = bytes.size(),
                .xxh3_128 = xxh3_128(bytes),
            };
        };
        const auto image_entry = entry_for(
            image, "images/frame.bin", "image", fixed_uuid(2403));
        const auto sparse_entry = entry_for(
            sparse, "sparse/0/cameras.bin", "sparse", fixed_uuid(2404));
        const EmbeddedDatasetManifest manifest{
            .schema_version = 1,
            .images_folder = "images",
            .complete = true,
            .entries = {image_entry, sparse_entry},
        };
        const std::array sources{
            DatasetEmbedSource{.entry = image_entry, .source_path = image},
            DatasetEmbedSource{.entry = sparse_entry, .source_path = sparse},
        };
        const EmbeddedDatasetManifest partial_manifest{
            .schema_version = 1,
            .images_folder = "images",
            .complete = false,
            .entries = {image_entry},
        };
        (void)require_result(document->embed_dataset_batch(
            partial_manifest, std::span(sources).first(1),
            save_options(2405, 300)));
        const auto partial = require_result(
            document->parameters().embedded_dataset());
        ASSERT_TRUE(partial);
        EXPECT_FALSE(partial->complete);
        (void)require_result(document->embed_dataset_batch(
            manifest, std::span(sources).subspan(1),
            save_options(2406, 400)));

        auto reopened = require_result_ptr(ProjectDocument::open(project_path));
        const auto reopened_manifest =
            require_result(reopened->parameters().embedded_dataset());
        ASSERT_TRUE(reopened_manifest);
        EXPECT_EQ(*reopened_manifest, manifest);
        auto reader = require_result(ProjectReader::open(project_path));
        ASSERT_TRUE(reader.commit().required_writer_capabilities.contains(
            OPAQUE_CHUNK_PRESERVATION));
        for (const auto& entry : manifest.entries) {
            const auto* row = reader.find(FOURCC_DSRC, entry.chunk_uuid);
            ASSERT_NE(row, nullptr);
            EXPECT_EQ(row->compression,
                      entry.kind == "sparse" ? Compression::ZstdFramed
                                             : Compression::Stored);
            const auto expected = read_file_bytes(dataset / entry.rel_path);
            const auto actual = require_result(reader.read_chunk(*row));
            EXPECT_EQ(actual, expected);
            const auto* lazy = reopened->find_dataset_source(entry.chunk_uuid);
            ASSERT_NE(lazy, nullptr);
            auto streamed = lazy->visit_stream(
                [&](std::istream& input, const std::uint64_t size) -> lfs::Result<void> {
                    std::vector<std::byte> bytes(size);
                    input.read(reinterpret_cast<char*>(bytes.data()),
                               static_cast<std::streamsize>(bytes.size()));
                    EXPECT_EQ(input.gcount(),
                              static_cast<std::streamsize>(bytes.size()));
                    EXPECT_EQ(bytes, expected);
                    return {};
                });
            require_status(std::move(streamed));
        }

        const auto before_save = require_result(ProjectReader::open(project_path));
        const auto before_image = require_result(before_save.read_chunk(
            *before_save.find(FOURCC_DSRC, image_entry.chunk_uuid)));
        (void)require_result(reopened->save(project_path, save_options(2407, 500)));
        const auto after_save = require_result(ProjectReader::open(project_path));
        const auto after_image = require_result(after_save.read_chunk(
            *after_save.find(FOURCC_DSRC, image_entry.chunk_uuid)));
        EXPECT_EQ(after_image, before_image);
        ASSERT_TRUE(after_save.commit().required_writer_capabilities.contains(
            OPAQUE_CHUNK_PRESERVATION));

        require_status(ProjectWriter::compact(
            project_path,
            CompactionOptions{.disk_reserve_bytes = 0}));
        auto compacted = require_result_ptr(ProjectDocument::open(project_path));
        const auto compacted_manifest =
            require_result(compacted->parameters().embedded_dataset());
        ASSERT_TRUE(compacted_manifest);
        EXPECT_EQ(*compacted_manifest, manifest);
        auto compacted_reader = require_result(ProjectReader::open(project_path));
        for (const auto& entry : manifest.entries) {
            const auto* row = compacted_reader.find(
                FOURCC_DSRC, entry.chunk_uuid);
            ASSERT_NE(row, nullptr);
            EXPECT_EQ(require_result(compacted_reader.read_chunk(*row)),
                      read_file_bytes(dataset / entry.rel_path));
        }
    }

    TEST(ProjectDocumentTest, TransformsDatasetEmbedsResolvedFramePaths) {
        TemporaryDirectory temporary;
        const auto dataset = temporary.path / "transforms-dataset";
        for (const auto* directory : {"train", "test", "masks", "depths", "normals", "points"}) {
            std::filesystem::create_directories(dataset / directory);
        }
        const auto png = lfs::test::licht::one_pixel_png();
        write_file_bytes(dataset / "train" / "frame_a.png", png);
        write_file_bytes(dataset / "test" / "frame_b.png", png);
        write_file_bytes(dataset / "masks" / "frame_a.png", png);
        write_file_bytes(dataset / "depths" / "frame_a.png", png);
        write_file_bytes(dataset / "normals" / "frame_a.png", png);
        const std::string point_cloud =
            "ply\nformat ascii 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n0 0 0\n";
        std::ofstream(dataset / "points" / "cloud.ply") << point_cloud;
        const nlohmann::json identity = {
            {1.0, 0.0, 0.0, 0.0},
            {0.0, 1.0, 0.0, 0.0},
            {0.0, 0.0, 1.0, 0.0},
            {0.0, 0.0, 0.0, 1.0},
        };
        const nlohmann::json transforms = {
            {"w", 1},
            {"h", 1},
            {"fl_x", 1.0},
            {"fl_y", 1.0},
            {"cx", 0.5},
            {"cy", 0.5},
            {"ply_file_path", "points/cloud.ply"},
            {"frames", nlohmann::json::array({
                           {{"file_path", "train/frame_a"}, {"mask_path", "masks/frame_a.png"}, {"transform_matrix", identity}},
                           {{"file_path", "test/frame_b.png"},
                            {"transform_matrix", identity}},
                       })},
        };
        std::filesystem::create_directories(dataset);
        std::ofstream(dataset / "transforms_train.json") << transforms.dump();

        auto document = require_result_ptr(ProjectDocument::create(fixed_uuid(2991), 100));
        bind_dataset(*document, dataset);
        const auto project_path = temporary.path / "transforms.licht";
        (void)require_result(document->save(project_path, save_options(2992, 200)));

        const auto embedded = require_result(embed_dataset_file(project_path));
        EXPECT_EQ(embedded.images_embedded, 2u);
        EXPECT_EQ(embedded.masks_embedded, 1u);
        EXPECT_EQ(embedded.depths_embedded, 1u);
        EXPECT_EQ(embedded.normals_embedded, 1u);
        EXPECT_EQ(embedded.sparse_embedded, 1u);
        auto reopened = require_result_ptr(ProjectDocument::open(project_path));
        const auto manifest = require_result(reopened->parameters().embedded_dataset());
        ASSERT_TRUE(manifest);
        const auto extraction = temporary.path / "extracted";
        ASSERT_TRUE(require_result(extract_embedded_dataset(*reopened, extraction)));
        for (const auto& entry : manifest->entries) {
            EXPECT_EQ(read_file_bytes(dataset / lfs::core::utf8_to_path(entry.rel_path)),
                      read_file_bytes(extraction / lfs::core::utf8_to_path(entry.rel_path)));
        }
        const auto [cameras, center, splits] =
            lfs::io::read_transforms_cameras_and_images(extraction, {});
        (void)center;
        (void)splits;
        EXPECT_EQ(cameras.size(), 2u);
        auto loader = lfs::io::Loader::create();
        ASSERT_NE(loader, nullptr);
        auto loaded = loader->load(extraction);
        ASSERT_TRUE(loaded) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 1);
    }

    TEST(ProjectDocumentTest, ReembeddingReplacesOnlyThePriorDatasetPayload) {
        TemporaryDirectory temporary;
        const auto first = temporary.path / "first";
        const auto second = temporary.path / "second";
        for (const auto& root : {first, second}) {
            std::filesystem::create_directories(root / "train");
            std::ofstream(root / "transforms_train.json")
                << R"({"frames":[{"file_path":"train/frame.png"}]})";
        }
        const std::array first_frame{std::byte{0x11}};
        const std::array second_frame{std::byte{0x22}, std::byte{0x33}};
        write_file_bytes(first / "train" / "frame.png", first_frame);
        write_file_bytes(second / "train" / "frame.png", second_frame);

        auto document = require_result_ptr(ProjectDocument::create(fixed_uuid(2993), 100));
        bind_dataset(*document, first);
        const auto project_path = temporary.path / "replacement.licht";
        (void)require_result(document->save(project_path, save_options(2994, 200)));
        (void)require_result(embed_dataset_file(project_path));

        const auto changed = require_result(set_dataset_reference(project_path, second, true));
        EXPECT_TRUE(changed.content_replaced);
        (void)require_result(embed_dataset_file(project_path));
        auto reopened = require_result_ptr(ProjectDocument::open(project_path));
        const auto manifest = require_result(reopened->parameters().embedded_dataset());
        ASSERT_TRUE(manifest);
        const auto frame = std::ranges::find_if(
            manifest->entries, [](const auto& entry) { return entry.rel_path == "train/frame.png"; });
        ASSERT_NE(frame, manifest->entries.end());
        EXPECT_EQ(frame->bytes, 2u);
        ASSERT_NE(reopened->find_dataset_source(frame->chunk_uuid), nullptr);
        EXPECT_EQ(reopened->dataset_source_uuids().size(), manifest->entries.size());
        const auto extracted = temporary.path / "replacement-extracted";
        ASSERT_TRUE(require_result(extract_embedded_dataset(*reopened, extracted)));
        EXPECT_EQ(read_file_bytes(extracted / "train/frame.png"),
                  read_file_bytes(second / "train/frame.png"));
    }

    TEST(ProjectDocumentTest, EmbeddingPreservesSceneSourcePayloads) {
        TemporaryDirectory temporary;
        const auto dataset = temporary.path / "dataset";
        std::filesystem::create_directories(dataset / "train");
        const auto image = lfs::test::licht::one_pixel_png();
        write_file_bytes(dataset / "train" / "frame.png", image);
        std::ofstream(dataset / "transforms_train.json")
            << R"({"frames":[{"file_path":"train/frame.png"}]})";

        const auto project_path = temporary.path / "scene.licht";
        std::filesystem::copy_file(
            fs::path(PROJECT_ROOT_PATH) / "tests/data/portable-sog.licht", project_path);
        const auto reference = require_result(set_dataset_reference(
            project_path, dataset, true));
        static_cast<void>(reference);
        static_cast<void>(require_result(embed_dataset_file(project_path)));
        const auto reopened = require_result_ptr(ProjectDocument::open(project_path));
        const auto nodes = reopened->scene_graph().nodes();
        ASSERT_TRUE(nodes);
        EXPECT_FALSE(nodes->empty());
    }

    // Covers lfs::io::project::extract_embedded_dataset, the headless side of
    // dataset embedding: DSRC chunks are written back to disk byte-for-byte,
    // guarded by the manifest hash, into a caller-chosen cache folder.
    TEST(ProjectDocumentTest, ExtractEmbeddedDatasetRestoresFilesIntoCache) {
        TemporaryDirectory temporary;
        // A minimal dataset with a downscaled images folder, so the test also
        // exercises a non-default images_folder in the manifest.
        const auto dataset = temporary.path / "dataset";
        const auto image = dataset / "images_2" / "frame.bin";
        const auto sparse = dataset / "sparse" / "0" / "cameras.bin";
        std::filesystem::create_directories(image.parent_path());
        std::filesystem::create_directories(sparse.parent_path());
        const std::vector<std::byte> image_bytes{
            std::byte{0x10}, std::byte{0x20}, std::byte{0x30}};
        const std::vector<std::byte> sparse_bytes{std::byte{0x01}, std::byte{0x03}};
        write_file_bytes(image, image_bytes);
        write_file_bytes(sparse, sparse_bytes);

        // The project references the dataset folder like a GUI save would.
        auto document = require_result_ptr(ProjectDocument::create(
            fixed_uuid(2501), 100));
        bind_dataset(*document, dataset);
        const auto project_path = temporary.path / "extract.licht";
        (void)require_result(document->save(project_path, save_options(2502, 200)));

        const auto entry_for = [](const fs::path& path,
                                  const std::string& rel,
                                  const std::string& kind,
                                  const Uuid& uuid) {
            const auto bytes = read_file_bytes(path);
            return EmbeddedDatasetEntry{
                .rel_path = rel,
                .kind = kind,
                .chunk_uuid = uuid,
                .bytes = bytes.size(),
                .xxh3_128 = xxh3_128(bytes),
            };
        };
        const auto image_entry = entry_for(
            image, "images_2/frame.bin", "image", fixed_uuid(2503));
        const auto sparse_entry = entry_for(
            sparse, "sparse/0/cameras.bin", "sparse", fixed_uuid(2504));
        const std::array sources{
            DatasetEmbedSource{.entry = image_entry, .source_path = image},
            DatasetEmbedSource{.entry = sparse_entry, .source_path = sparse},
        };
        const auto cache = temporary.path / "cache";

        // Embed only the image first. Extraction must refuse a manifest that is
        // not marked complete and leave the cache without a ".complete" marker.
        const EmbeddedDatasetManifest partial_manifest{
            .schema_version = 1,
            .images_folder = "images_2",
            .complete = false,
            .entries = {image_entry},
        };
        (void)require_result(document->embed_dataset_batch(
            partial_manifest, std::span(sources).first(1),
            save_options(2505, 300)));
        EXPECT_FALSE(require_result(lfs::io::project::extract_embedded_dataset(
                                        *document, cache))
                         .has_value());
        EXPECT_FALSE(fs::exists(cache / ".complete"));

        const EmbeddedDatasetManifest manifest{
            .schema_version = 1,
            .images_folder = "images_2",
            .complete = true,
            .entries = {image_entry, sparse_entry},
        };
        (void)require_result(document->embed_dataset_batch(
            manifest, std::span(sources).subspan(1),
            save_options(2506, 400)));

        // Reopen from disk so the DSRC chunks are read as lazy file-backed
        // sources, the way headless training sees them.
        auto reopened = require_result_ptr(ProjectDocument::open(project_path));
        const auto source_bytes = read_file_bytes(project_path);
        const auto destination = temporary.path / "redirected" / "project.licht";
        fs::create_directories(destination.parent_path());
        auto redirected_options = save_options(2507, 500);
        redirected_options.save_as_project_uuid = fixed_uuid(2508);
        (void)require_result(reopened->save_as(destination, redirected_options));
        EXPECT_EQ(read_file_bytes(project_path), source_bytes);
        EXPECT_EQ(require_result(reopened->parameters().embedded_dataset()), manifest);
        const auto dataset_ref = require_result(reopened->project().dataset_reference());
        ASSERT_TRUE(dataset_ref);
        EXPECT_EQ(resolve_path_reference(
                      reopened->references(), destination.parent_path(), *dataset_ref),
                  dataset);
        document.reset();
        fs::remove(project_path);
        fs::remove_all(dataset);
        // A second save must reuse the destination after the source and its
        // external dataset have disappeared. The cache has never been created.
        (void)require_result(reopened->save(destination, save_options(2509, 600)));
        reopened = require_result_ptr(ProjectDocument::open(destination));
        EXPECT_EQ(reopened->project_uuid(), fixed_uuid(2508));
        EXPECT_EQ(require_result(reopened->parameters().embedded_dataset()), manifest);
        auto redirected_reader = require_result(ProjectReader::open(destination));
        for (const auto& entry : manifest.entries) {
            const auto* row = redirected_reader.find(FOURCC_DSRC, entry.chunk_uuid);
            ASSERT_NE(row, nullptr);
            EXPECT_TRUE(row->is_live());
            EXPECT_EQ(require_result(redirected_reader.read_chunk(*row)),
                      entry.kind == "image" ? image_bytes : sparse_bytes);
        }
        const auto extracted = require_result(
            lfs::io::project::extract_embedded_dataset(*reopened, cache));
        ASSERT_TRUE(extracted);
        EXPECT_EQ(*extracted, cache);
        EXPECT_TRUE(fs::is_regular_file(cache / ".complete"));
        EXPECT_EQ(read_file_bytes(cache / "images_2" / "frame.bin"), image_bytes);
        EXPECT_EQ(read_file_bytes(cache / "sparse" / "0" / "cameras.bin"),
                  sparse_bytes);
        EXPECT_EQ(require_result(lfs::io::project::hash_dataset_file(
                      cache / "images_2" / "frame.bin")),
                  image_entry.xxh3_128);

        // Extraction is idempotent: a cached file that no longer matches its
        // manifest hash is rewritten, while matching files would be reused.
        write_file_bytes(cache / "images_2" / "frame.bin", sparse_bytes);
        (void)require_result(
            lfs::io::project::extract_embedded_dataset(*reopened, cache));
        EXPECT_EQ(read_file_bytes(cache / "images_2" / "frame.bin"), image_bytes);

        struct ScopedLfsHome {
            std::optional<std::string> previous;
            explicit ScopedLfsHome(const fs::path& root) {
                if (const auto* value = std::getenv("LFS_HOME"))
                    previous = value;
#ifdef _WIN32
                (void)_putenv_s("LFS_HOME", root.string().c_str());
#else
                (void)setenv("LFS_HOME", root.string().c_str(), 1);
#endif
            }
            ~ScopedLfsHome() {
#ifdef _WIN32
                (void)_putenv_s("LFS_HOME", previous ? previous->c_str() : "");
#else
                if (previous)
                    (void)setenv("LFS_HOME", previous->c_str(), 1);
                else
                    (void)unsetenv("LFS_HOME");
#endif
            }
        } home_guard(temporary.path / "user");
        const auto fallback_cache = require_result(embedded_dataset_cache_dir(*reopened));
        EXPECT_FALSE(fs::exists(fallback_cache));
        const auto fallback = require_result(extract_embedded_dataset_if_needed(*reopened));
        ASSERT_TRUE(fallback);
        EXPECT_EQ(*fallback, fallback_cache);
        EXPECT_EQ(read_file_bytes(*fallback / "images_2/frame.bin"), image_bytes);
        EXPECT_EQ(read_file_bytes(*fallback / "sparse/0/cameras.bin"), sparse_bytes);
    }

} // namespace
