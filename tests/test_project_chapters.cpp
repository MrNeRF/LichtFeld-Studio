/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "core/optimization_step_schedule.hpp"

#include "core/path_utils.hpp"
#include "io/project_chapters.hpp"
#include "licht_test_support.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

    namespace fs = std::filesystem;
    using namespace lfs::io::project;
    using namespace lfs::test::licht;

    TEST(ProjectChapterTest, LicenseRoundTripsAndOmitsEmptyNotice) {
        ProjectChapter chapter;
        ASSERT_TRUE(chapter.set_license(ProjectLicense{
            .identifier = "CC BY-NC",
            .notice = "Copyright 2026",
        }));

        auto license = chapter.license();
        ASSERT_TRUE(license);
        ASSERT_TRUE(license->has_value());
        EXPECT_EQ(*license, (ProjectLicense{
                                .identifier = "CC BY-NC",
                                .notice = "Copyright 2026",
                            }));

        ASSERT_TRUE(chapter.set_license(ProjectLicense{
            .identifier = "CC BY-NC",
        }));
        license = chapter.license();
        ASSERT_TRUE(license);
        ASSERT_TRUE(license->has_value());
        EXPECT_TRUE((*license)->notice.empty());
        EXPECT_FALSE(chapter.dom().get_json("license.notice"));

        ASSERT_TRUE(chapter.clear_license());
        license = chapter.license();
        ASSERT_TRUE(license);
        EXPECT_FALSE(license->has_value());
        EXPECT_FALSE(chapter.dom().get_json("license"));

        const auto rejected = chapter.set_license(ProjectLicense{});
        ASSERT_FALSE(rejected);
        EXPECT_EQ(rejected.error().code(), lfs::ErrorCode::InvalidArgument);
    }

    TEST(SogLicenseTest, NormativeVectors) {
        const std::string v1 =
            "Title: Example scene.\n"
            "Author: Example Author (https://example.invalid/user/example)\n"
            "Source: https://example.invalid/scene/0001\n"
            "License: CC Attribution (Creative Commons Attribution)\n"
            "License URL: http://creativecommons.org/licenses/by/4.0/\n"
            "Requirements: Author must be credited. Commercial use is allowed.";
        const auto map = [](std::string_view input) {
            return map_sog_license(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(input.data()), input.size()));
        };
        EXPECT_EQ(map(v1), (ProjectLicense{
                               "CC-BY-4.0",
                               v1 + "\nCredit: Example Author (https://example.invalid/user/example)"}));
        EXPECT_EQ(map("License: CC BY-NC-SA\r\nLicense URL: https://CreativeCommons.org/licenses/by-nc-sa/3.0/\r\n"),
                  (ProjectLicense{"CC-BY-NC-SA-3.0",
                                  "License: CC BY-NC-SA\nLicense URL: https://CreativeCommons.org/licenses/by-nc-sa/3.0/"}));
        const std::string v3 = "Author: Someone\nLicense URL: https://creativecommons.org/publicdomain/zero/1.0/";
        EXPECT_EQ(map(v3), (ProjectLicense{"CC0-1.0", v3}));
        EXPECT_EQ(map("Author: Someone\nLicense: All Rights Reserved"),
                  (ProjectLicense{"LicenseRef-AllRightsReserved",
                                  "Author: Someone\nLicense: All Rights Reserved\nCredit: Someone"}));
        EXPECT_EQ(map("\xef\xbb\xbfSome custom terms.\r\nNo reuse.\n\n"),
                  (ProjectLicense{"LicenseRef-Custom", "Some custom terms.\nNo reuse."}));
        EXPECT_FALSE(map(""));
        EXPECT_FALSE(map("  \n\t "));
        EXPECT_FALSE(map(std::string_view("\xff\xfe\x00", 3)));
        const std::string v7 = "License URL: https://creativecommons.org/licenses/by/1.0/\nLicense: Old CC";
        EXPECT_EQ(map(v7), (ProjectLicense{"LicenseRef-OldCC", v7}));
    }

    ParameterManagerSnapshot parameter_snapshot() {
        ParameterManagerSnapshot result;
        result.active_strategy = "mrnf";
        result.mcmc_session =
            lfs::core::param::OptimizationParameters::mcmc_defaults();
        result.mrnf_session =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        result.igs_session =
            lfs::core::param::OptimizationParameters::igs_plus_defaults();
        result.mcmc_current = result.mcmc_session;
        result.mrnf_current = result.mrnf_session;
        result.igs_current = result.igs_session;
        result.mrnf_current_references.background_image_reference =
            uuid_literal("10000000-0000-4000-8000-000000000090");
        result.mrnf_current_references.ppisp_reference =
            uuid_literal("10000000-0000-4000-8000-000000000091");
        result.dataset.centralize_dataset = "cameras";
        result.dataset.timelapse_images = {"frame-a.png", "frame-b.png"};
        return result;
    }

    TEST(ProjectChapterTest, ProjectTypedMutationRetainsUnknownSubtrees) {
        const auto project_id = uuid_literal("10000000-0000-4000-8000-000000000001");
        const auto decision_id = uuid_literal("10000000-0000-4000-8000-000000000002");
        const auto node_id = uuid_literal("10000000-0000-4000-8000-000000000003");
        const std::string source = std::format(
            R"({{
  "schema_version": 1,
  "project_uuid": "{}",
  "created_at_unix_ns": 1,
  "modified_at_unix_ns": 2,
  "manifest": {{
    "application_name": "LichtFeld Studio",
    "application_version": {{"major":1,"minor":2,"patch":3}},
    "schema_version": {{"major":1,"minor":0,"patch":0}},
    "minimum_reader_version": {{"major":1,"minor":0,"patch":0}},
    "minimum_safe_writer_version": {{"major":1,"minor":0,"patch":0}},
    "required_capabilities": [],
    "optional_capabilities": [],
    "future_manifest": {{"nested":[1,2,{{"x":3}}]}}
  }},
  "georeference": {{
    "world_origin":[1.0,2.0,3.0],
    "world_unit_scale":1.0,
    "world_origin_provenance":"import",
    "future_georef":[{{"opaque":true}}]
  }},
  "embed_decisions": [{{
    "uuid":"{}",
    "node_uuid":"{}",
    "payload_fourcc":"SPLT",
    "decision":"embedded",
    "reason":"imported",
    "future_element":{{"array":[1,{{"opaque":"yes"}}]}}
  }}],
  "provenance": [],
  "embedded_payloads": [],
  "future_root":{{"objects":[{{"a":1}},{{"b":2}}]}}
}})",
            project_id.to_string(), decision_id.to_string(), node_id.to_string());
        auto chapter = ProjectChapter::parse(source);
        ASSERT_TRUE(chapter) << lfs::format_for_developer(chapter.error());

        auto manifest = chapter->manifest();
        ASSERT_TRUE(manifest);
        manifest->application_version.patch = 4;
        ASSERT_TRUE(chapter->set_manifest(*manifest));
        ASSERT_TRUE(chapter->upsert_embed_decision(EmbedDecision{
            .uuid = decision_id,
            .node_uuid = node_id,
            .payload_fourcc = "SPLT",
            .decision = "embedded",
            .reference_uuid = std::nullopt,
            .reason = "edited",
        }));
        auto georef = chapter->georeference();
        ASSERT_TRUE(georef);
        georef->world_origin[0] = 8.0;
        ASSERT_TRUE(chapter->set_georeference(*georef));

        const auto reparsed = lfs::io::JsonChapterDom::from_bytes(chapter->to_bytes());
        ASSERT_TRUE(reparsed);
        EXPECT_EQ(reparsed->get<std::int64_t>("manifest.future_manifest.nested"), std::nullopt);
        EXPECT_EQ(reparsed->get_json("manifest.future_manifest"),
                  lfs::io::JsonChapterDom::Json::parse(R"({"nested":[1,2,{"x":3}]})"));
        EXPECT_EQ(reparsed->get_json("georeference.future_georef"),
                  lfs::io::JsonChapterDom::Json::parse(R"([{"opaque":true}])"));
        const auto decision =
            reparsed->array_find("embed_decisions", decision_id.to_string());
        ASSERT_TRUE(decision);
        EXPECT_EQ(decision->get_json("future_element"),
                  lfs::io::JsonChapterDom::Json::parse(
                      R"({"array":[1,{"opaque":"yes"}]})"));
        EXPECT_EQ(reparsed->get_json("future_root"),
                  lfs::io::JsonChapterDom::Json::parse(
                      R"({"objects":[{"a":1},{"b":2}]})"));
    }

    TEST(ProjectChapterTest, ReferencesRetainUnresolvedRowsAndUnknownMembers) {
        const auto ref_id = uuid_literal("20000000-0000-4000-8000-000000000001");
        ReferencesChapter chapter;
        ReferenceRecord record{
            .uuid = ref_id,
            .key = "dataset.root",
            .kind = "dataset",
            .locator =
                {.preferred = "../missing", .base = LocatorBase::Project, .absolute_fallback = "/old/missing"},
            .fingerprint = fingerprint(3, FingerprintKind::File, 100, 200),
            .unresolved = true,
        };
        ASSERT_TRUE(chapter.upsert(record));
        auto element = chapter.dom().array_find("references", ref_id.to_string());
        ASSERT_TRUE(element);
        ASSERT_TRUE(element->set_json(
            "future", lfs::io::JsonChapterDom::Json::parse(
                          R"({"array":[{"opaque":1},2,3]})")));
        const auto before = chapter.to_bytes();

        ProjectChapter project;
        const auto project_id = uuid_literal("20000000-0000-4000-8000-000000000002");
        ASSERT_TRUE(project.set_project_uuid(project_id));
        ASSERT_TRUE(project.set_created_at_unix_ns(1));
        ASSERT_TRUE(project.set_modified_at_unix_ns(2));
        ASSERT_TRUE(project.set_dataset_reference(ref_id));
        SceneGraphChapter scene;
        auto index = build_reverse_reference_index(chapter, project, scene);
        ASSERT_TRUE(index);
        ASSERT_EQ(index->at(ref_id).size(), 1);
        EXPECT_EQ(index->at(ref_id)[0].chapter, "PROJ");

        const auto reopened = ReferencesChapter::from_bytes(before);
        ASSERT_TRUE(reopened);
        const auto after = reopened->to_bytes();
        EXPECT_EQ(before, after);
        auto retained =
            reopened->dom().array_find("references", ref_id.to_string());
        ASSERT_TRUE(retained);
        EXPECT_EQ(retained->get_json("future"),
                  lfs::io::JsonChapterDom::Json::parse(
                      R"({"array":[{"opaque":1},2,3]})"));
        const auto rows = reopened->records();
        ASSERT_TRUE(rows);
        ASSERT_EQ(rows->size(), 1);
        EXPECT_TRUE((*rows)[0].unresolved);
        EXPECT_EQ((*rows)[0], record);
    }

    TEST(ProjectChapterTest, FingerprintMtimeIsFastPathButSizeAndHashAreDecisive) {
        TemporaryDirectory temporary;
        const fs::path path = temporary.path / "reference.bin";
        {
            std::ofstream stream(path, std::ios::binary);
            stream << "same-content";
        }
        auto baseline = fingerprint_path(path);
        ASSERT_TRUE(baseline) << lfs::format_for_developer(baseline.error());

        ReferencesChapter chapter;
        const auto ref_id = uuid_literal("30000000-0000-4000-8000-000000000001");
        ASSERT_TRUE(chapter.upsert(ReferenceRecord{
            .uuid = ref_id,
            .key = "background",
            .kind = "background_image",
            .locator = {.preferred = "reference.bin", .base = LocatorBase::Project},
            .fingerprint = *baseline,
            .unresolved = false,
        }));
        fs::last_write_time(
            path, fs::last_write_time(path) + std::chrono::seconds(5));
        auto mtime_only = chapter.verify_and_refresh(ref_id, path);
        ASSERT_TRUE(mtime_only) << lfs::format_for_developer(mtime_only.error());
        EXPECT_EQ(mtime_only->disposition,
                  FingerprintDisposition::MatchMtimeRefreshed);
        auto refreshed = chapter.find(ref_id);
        ASSERT_TRUE(refreshed);
        ASSERT_TRUE(*refreshed);
        EXPECT_EQ((*refreshed)->fingerprint.mtime_unix_ns,
                  mtime_only->observed->mtime_unix_ns);

        auto stale_metadata = **refreshed;
        stale_metadata.fingerprint.size += 17;
        stale_metadata.fingerprint.mtime_unix_ns -= 31;
        ASSERT_TRUE(chapter.upsert(stale_metadata));
        auto content_match = chapter.verify_and_refresh(ref_id, path);
        ASSERT_TRUE(content_match)
            << lfs::format_for_developer(content_match.error());
        EXPECT_EQ(content_match->disposition,
                  FingerprintDisposition::MatchMtimeRefreshed);
        auto metadata_refreshed = chapter.find(ref_id);
        ASSERT_TRUE(metadata_refreshed && *metadata_refreshed);
        EXPECT_EQ((*metadata_refreshed)->fingerprint.size,
                  fs::file_size(path));
        EXPECT_EQ((*metadata_refreshed)->fingerprint.mtime_unix_ns,
                  content_match->observed->mtime_unix_ns);

        auto relink_metadata = **metadata_refreshed;
        relink_metadata.fingerprint.size += 41;
        relink_metadata.fingerprint.mtime_unix_ns -= 73;
        relink_metadata.unresolved = true;
        ASSERT_TRUE(chapter.upsert(relink_metadata));
        ASSERT_TRUE(chapter.relink(
            ref_id,
            ReferenceLocator{
                .preferred = "moved/reference.bin",
                .base = LocatorBase::Project,
            },
            path, false));
        auto relinked = chapter.find(ref_id);
        ASSERT_TRUE(relinked && *relinked);
        EXPECT_EQ((*relinked)->locator.preferred,
                  "moved/reference.bin");
        EXPECT_EQ((*relinked)->fingerprint.size,
                  fs::file_size(path));
        EXPECT_FALSE((*relinked)->unresolved);

        {
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            stream << "different-size";
        }
        auto size_mismatch = chapter.verify_and_refresh(ref_id, path);
        ASSERT_FALSE(size_mismatch);
        EXPECT_EQ(size_mismatch.error().code(), lfs::ErrorCode::FailedPrecondition);

        {
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            stream << "same-content";
        }
        auto reset = fingerprint_path(path);
        ASSERT_TRUE(reset);
        auto current = chapter.find(ref_id);
        ASSERT_TRUE(current && *current);
        auto accepted = **current;
        accepted.fingerprint = *reset;
        accepted.unresolved = false;
        ASSERT_TRUE(chapter.upsert(accepted));
        {
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            stream << "same-contenu";
        }
        fs::last_write_time(
            path, fs::last_write_time(path) + std::chrono::seconds(5));
        auto hash_mismatch = chapter.verify_and_refresh(ref_id, path);
        ASSERT_FALSE(hash_mismatch);
        EXPECT_EQ(hash_mismatch.error().code(), lfs::ErrorCode::FailedPrecondition);
    }

    TEST(ProjectChapterTest, PublishedSplatMetadataUsesValidCountAndDegree) {
        const auto id = fixed_uuid(3900);
        SceneGraphChapter scene;
        ASSERT_TRUE(scene.upsert_node(SceneNodeRecord{.uuid = id, .type = "splat", .name = "Asset"}));
        ASSERT_TRUE(scene.published_splat_metadata(id));
        EXPECT_FALSE(*scene.published_splat_metadata(id));
        auto element = scene.dom().array_find("nodes", id.to_string());
        ASSERT_TRUE(element);
        using Json = lfs::io::JsonChapterDom::Json;
        ASSERT_TRUE(element->set_json("publication", Json{{"count", 4}, {"sh_degree", 1}}));
        const auto metadata = scene.published_splat_metadata(id);
        ASSERT_TRUE(metadata);
        ASSERT_TRUE(*metadata);
        EXPECT_EQ((*metadata)->count, 4u);
        EXPECT_EQ((*metadata)->sh_degree, 1);
        for (const auto& invalid : {Json{{"count", 0}, {"sh_degree", 1}},
                                    Json{{"count", 4}, {"sh_degree", 4}},
                                    Json{{"count", 4}, {"sh_degree", "1"}},
                                    Json{{"count", std::numeric_limits<std::uint64_t>::max()}, {"sh_degree", 0}}}) {
            ASSERT_TRUE(element->set_json("publication", invalid));
            EXPECT_FALSE(scene.published_splat_metadata(id));
        }
    }

    TEST(ProjectChapterTest, SceneGraphRetentionHierarchyAndReverseOwners) {
        const auto ref_id = uuid_literal("40000000-0000-4000-8000-000000000001");
        const auto root_id = uuid_literal("40000000-0000-4000-8000-000000000002");
        const auto splat_id = uuid_literal("40000000-0000-4000-8000-000000000003");
        SceneGraphChapter scene;
        ASSERT_TRUE(scene.upsert_node(SceneNodeRecord{
            .uuid = root_id,
            .type = "group",
            .name = "Root",
            .parent_uuid = std::nullopt,
            .child_order = 0,
        }));
        SceneNodeRecord splat{
            .uuid = splat_id,
            .type = "splat",
            .name = "Live RAD",
            .parent_uuid = root_id,
            .child_order = 0,
            .payload =
                PayloadBinding{
                    .fourcc = "REFS",
                    .instance_uuid = ref_id,
                    .reference_uuid = ref_id,
                    .source_kind = "rad",
                },
        };
        ASSERT_TRUE(scene.upsert_node(splat));
        auto element = scene.dom().array_find("nodes", splat_id.to_string());
        ASSERT_TRUE(element);
        ASSERT_TRUE(element->set_json(
            "future_node_state",
            lfs::io::JsonChapterDom::Json::parse(
                R"({"array":[{"new_type":"future"}]})")));
        splat.visible = false;
        ASSERT_TRUE(scene.upsert_node(splat));
        ASSERT_TRUE(scene.validate_hierarchy());
        const auto retained =
            scene.dom().array_find("nodes", splat_id.to_string());
        ASSERT_TRUE(retained);
        EXPECT_EQ(retained->get_json("future_node_state"),
                  lfs::io::JsonChapterDom::Json::parse(
                      R"({"array":[{"new_type":"future"}]})"));

        ReferencesChapter refs;
        ASSERT_TRUE(refs.upsert(ReferenceRecord{
            .uuid = ref_id,
            .key = "rad.live",
            .kind = "rad",
            .locator = {.preferred = "missing.rad", .base = LocatorBase::Project},
            .fingerprint = fingerprint(5, FingerprintKind::File, 100, 200),
            .unresolved = true,
        }));
        ProjectChapter project;
        ASSERT_TRUE(project.set_project_uuid(
            uuid_literal("40000000-0000-4000-8000-000000000004")));
        ASSERT_TRUE(project.set_created_at_unix_ns(1));
        ASSERT_TRUE(project.set_modified_at_unix_ns(2));
        auto index = build_reverse_reference_index(
            refs, project, scene,
            std::array{ReferenceOwnerBinding{
                .reference_uuid = ref_id,
                .chapter = "VIEW",
                .owner_uuid = std::nullopt,
                .field = "environment.reference_uuid",
            }});
        ASSERT_TRUE(index);
        ASSERT_EQ(index->at(ref_id).size(), 2);
        EXPECT_EQ(index->at(ref_id)[0].chapter, "SCNG");
        EXPECT_EQ(index->at(ref_id)[1].chapter, "VIEW");
        EXPECT_EQ(index->at(ref_id)[0].owner_uuid, splat_id);
    }

    TEST(ProjectChapterTest, SceneGraphRejectsParentCyclesAndDuplicateNodeUuids) {
        const auto root_id =
            uuid_literal("41000000-0000-4000-8000-000000000001");
        const auto child_id =
            uuid_literal("41000000-0000-4000-8000-000000000002");
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = root_id,
            .type = "group",
            .name = "Root",
            .child_order = 0,
        }));
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = child_id,
            .type = "group",
            .name = "Child",
            .parent_uuid = root_id,
            .child_order = 0,
        }));

        using Json = lfs::io::JsonChapterDom::Json;
        const auto baseline = Json::parse(chapter.dom().dump());

        auto cycle = baseline;
        cycle["nodes"][0]["parent_uuid"] = child_id.to_string();
        auto cycle_result = SceneGraphChapter::parse(cycle.dump());
        ASSERT_FALSE(cycle_result);
        EXPECT_EQ(cycle_result.error().code(),
                  lfs::ErrorCode::DataLoss);

        auto duplicate = baseline;
        duplicate["nodes"].push_back(duplicate["nodes"][1]);
        auto duplicate_result = SceneGraphChapter::parse(duplicate.dump());
        ASSERT_FALSE(duplicate_result);
        EXPECT_EQ(duplicate_result.error().code(),
                  lfs::ErrorCode::DataLoss);
    }

    TEST(ProjectChapterTest, TrainingBackendIdentityRoundTripAndCompatibility) {
        ParametersChapter chapter;
        auto snapshot = parameter_snapshot();
        snapshot.mrnf_current.set_raster_backend(lfs::core::param::RasterBackendId::ThreeDGUT);
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        auto reparsed = ParametersChapter::from_bytes(chapter.to_bytes());
        ASSERT_TRUE(reparsed);
        const auto persisted = lfs::io::JsonChapterDom::Json::parse(reparsed->dom().dump());
        EXPECT_EQ(persisted["presets"]["mrnf"]["current"]["raster_backend"], "3dgut");
        EXPECT_EQ(persisted["presets"]["mrnf"]["current"]["gut"], true);
        EXPECT_EQ(persisted["presets"]["mrnf"]["session"]["raster_backend"], "3dgs");
        EXPECT_EQ(persisted["presets"]["mrnf"]["session"]["gut"], false);
        auto restored = reparsed->snapshot();
        ASSERT_TRUE(restored);
        EXPECT_TRUE(restored->mrnf_current.gut);
        EXPECT_FALSE(restored->mrnf_session.gut);
        ASSERT_TRUE(chapter.dom().set_json("presets.mrnf.current.raster_backend", "unknown"));
        EXPECT_FALSE(chapter.snapshot());
        ASSERT_TRUE(chapter.dom().set_json("presets.mrnf.current.raster_backend", "3dgs"));
        EXPECT_FALSE(chapter.snapshot());

        auto legacy_json = lfs::io::JsonChapterDom::Json::parse(chapter.dom().dump());
        for (const auto* strategy : {"mcmc", "mrnf", "igs+"}) {
            for (const auto* role : {"session", "current"})
                legacy_json["presets"][strategy][role].erase("raster_backend");
        }
        auto legacy_chapter = ParametersChapter::parse(legacy_json.dump());
        ASSERT_TRUE(legacy_chapter) << lfs::format_for_developer(legacy_chapter.error());
        auto legacy_snapshot = legacy_chapter->snapshot();
        ASSERT_TRUE(legacy_snapshot);
        EXPECT_TRUE(legacy_snapshot->mrnf_current.gut);
        EXPECT_FALSE(legacy_snapshot->mrnf_session.gut);
    }

    TEST(ProjectChapterTest, CheckpointRetentionUsesPendingPreferenceWithLegacyFallback) {
        ParametersChapter chapter;
        EXPECT_TRUE(require_result(chapter.checkpoint_retention("mcmc", true)));
        EXPECT_FALSE(require_result(chapter.checkpoint_retention("mcmc")));
        auto snapshot = parameter_snapshot();
        snapshot.mcmc_current.keep_all_checkpoints = true;
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        auto parsed = require_result(ParametersChapter::from_bytes(chapter.to_bytes()));
        EXPECT_TRUE(require_result(parsed.checkpoint_retention("mcmc", false)));
        EXPECT_FALSE(require_result(parsed.checkpoint_retention("mrnf", true)));
        ASSERT_TRUE(parsed.dom().set("presets.mcmc.current.keep_all_checkpoints", false));
        EXPECT_FALSE(require_result(parsed.checkpoint_retention("mcmc", true)));
        ASSERT_TRUE(parsed.dom().set("presets.mcmc.current.keep_all_checkpoints", std::string{"invalid"}));
        EXPECT_FALSE(parsed.checkpoint_retention("mcmc"));
    }

    TEST(ProjectChapterTest, TemporalAutoMetadataRoundTripsAndClearsObsoleteState) {
        ParametersChapter chapter;
        auto snapshot = parameter_snapshot();
        snapshot.temporal_auto[1].manual = true;
        snapshot.temporal_auto[1].source = lfs::core::param::capture_step_schedule(
            lfs::core::param::OptimizationParameters::mrnf_defaults());
        ASSERT_TRUE(chapter.set_snapshot(snapshot));

        auto parsed = require_result(ParametersChapter::from_bytes(chapter.to_bytes()));
        auto restored = require_result(parsed.snapshot());
        EXPECT_EQ(restored.temporal_auto, snapshot.temporal_auto);
        EXPECT_TRUE(parsed.dom().get<bool>("temporal_auto.mrnf.manual").value());
        EXPECT_EQ(parsed.dom().get_json("temporal_auto.mrnf.sources"),
                  snapshot.temporal_auto[1].source);

        snapshot.temporal_auto = {};
        ASSERT_TRUE(parsed.dom().set_json(
            "temporal_auto.future_strategy",
            lfs::io::JsonChapterDom::Json{{"opaque", 7}}));
        ASSERT_TRUE(parsed.set_snapshot(snapshot));
        const auto cleared = require_result(ParametersChapter::from_bytes(parsed.to_bytes()));
        EXPECT_FALSE(cleared.dom().get_json("temporal_auto.mrnf"));
        EXPECT_EQ(cleared.dom().get_json("temporal_auto.future_strategy"),
                  (lfs::io::JsonChapterDom::Json{{"opaque", 7}}));
    }

    TEST(ProjectChapterTest, TemporalAutoMetadataRejectsMalformedManualAndSources) {
        ParametersChapter chapter;
        auto snapshot = parameter_snapshot();
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        ASSERT_TRUE(chapter.dom().set_json("temporal_auto.mrnf.manual", "yes"));
        EXPECT_FALSE(ParametersChapter::from_bytes(chapter.to_bytes()));

        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        ASSERT_TRUE(chapter.dom().set_json("temporal_auto.mrnf.sources", lfs::io::JsonChapterDom::Json::array()));
        EXPECT_FALSE(ParametersChapter::from_bytes(chapter.to_bytes()));

        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        ASSERT_TRUE(chapter.dom().set_json("temporal_auto.mrnf.sources", lfs::io::JsonChapterDom::Json::object()));
        EXPECT_FALSE(ParametersChapter::from_bytes(chapter.to_bytes()));
    }

    TEST(ProjectChapterTest, SlamColmapSourceRoundTripsAndDefaultsToDisk) {
        ParametersChapter chapter;
        auto snapshot = parameter_snapshot();
        snapshot.dataset.colmap_from_scene = true;
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        auto parsed = require_result(ParametersChapter::from_bytes(chapter.to_bytes()));
        EXPECT_TRUE(require_result(parsed.snapshot()).dataset.colmap_from_scene);
        EXPECT_TRUE(lfs::core::param::DatasetConfig::from_json(snapshot.dataset.to_json()).colmap_from_scene);

        snapshot.dataset.colmap_from_scene = false;
        ASSERT_TRUE(parsed.set_snapshot(snapshot));
        EXPECT_FALSE(parsed.dom().get_json("dataset.colmap_from_scene").has_value());
        EXPECT_FALSE(snapshot.dataset.to_json().contains("colmap_from_scene"));
        auto legacy_chapter = require_result(ParametersChapter::from_bytes(parsed.to_bytes()));
        EXPECT_FALSE(require_result(legacy_chapter.snapshot()).dataset.colmap_from_scene);
    }

    TEST(ProjectChapterTest, ClassicScheduleClearsTheStoredAutomaticMarker) {
        ParametersChapter chapter;
        auto snapshot = parameter_snapshot();
        for (auto* const preset : {&snapshot.mrnf_session, &snapshot.mrnf_current})
            preset->apply_automatic_schedule(185);
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        auto saved = require_result(ParametersChapter::from_bytes(chapter.to_bytes()));
        const auto automatic = require_result(saved.snapshot());
        EXPECT_TRUE(automatic.mrnf_session.fast_schedule);
        EXPECT_TRUE(automatic.mrnf_current.fast_schedule);
        EXPECT_EQ(automatic.mrnf_current.iterations, lfs::core::param::kAutomaticMrnfBaseIterations);
        EXPECT_FALSE(automatic.mcmc_current.fast_schedule);

        for (auto* const preset : {&snapshot.mrnf_session, &snapshot.mrnf_current})
            preset->apply_classic_mrnf_schedule_defaults();
        ASSERT_TRUE(saved.set_snapshot(snapshot));
        auto reopened_chapter = require_result(ParametersChapter::from_bytes(saved.to_bytes()));
        for (const auto* const path : {"presets.mrnf.session.fast_schedule", "presets.mrnf.current.fast_schedule"})
            EXPECT_FALSE(reopened_chapter.dom().get_json(path).has_value()) << path;
        const auto reopened = require_result(reopened_chapter.snapshot());
        EXPECT_FALSE(reopened.mrnf_session.fast_schedule);
        EXPECT_FALSE(reopened.mrnf_current.fast_schedule);
        EXPECT_EQ(reopened.mrnf_current.iterations, 30'000u);
    }

    TEST(ProjectChapterTest, TheScheduleChoiceRoundTripsAndOlderProjectsStayLinear) {
        ParametersChapter chapter;
        auto snapshot = parameter_snapshot();
        snapshot.mrnf_session.apply_automatic_schedule(600);
        snapshot.mrnf_current = snapshot.mrnf_session;
        snapshot.mrnf_current.apply_training_schedule("linear");
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        auto saved = require_result(ParametersChapter::from_bytes(chapter.to_bytes()));
        auto restored = require_result(saved.snapshot());
        EXPECT_EQ(restored.mrnf_session.training_schedule, "fast");
        EXPECT_EQ(restored.mrnf_session.iterations, 24'300u);
        EXPECT_EQ(restored.mrnf_current.training_schedule, "linear");
        EXPECT_FALSE(restored.mrnf_current.fast_schedule);
        EXPECT_EQ(restored.mrnf_current.iterations, 60'000u);

        // Projects saved by versions up to 0.5.5 hold neither the choice nor the marker.
        snapshot.mrnf_session = snapshot.mrnf_current =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        ASSERT_EQ(snapshot.mrnf_current.training_schedule, "fast");
        ASSERT_TRUE(saved.set_snapshot(snapshot));
        for (const auto* const path : {"presets.mrnf.session", "presets.mrnf.current", "presets.mcmc.current"}) {
            EXPECT_TRUE(require_result(saved.dom().remove(std::format("{}.training_schedule", path)))) << path;
            EXPECT_FALSE(saved.dom().get_json(std::format("{}.fast_schedule", path)).has_value()) << path;
        }
        const auto older_chapter = require_result(ParametersChapter::from_bytes(saved.to_bytes()));
        restored = require_result(older_chapter.snapshot());
        for (const auto* const preset : {&restored.mrnf_session, &restored.mrnf_current, &restored.mcmc_current}) {
            EXPECT_EQ(preset->training_schedule, "linear") << preset->strategy;
            EXPECT_FALSE(preset->fast_schedule) << preset->strategy;
            EXPECT_EQ(preset->iterations, 30'000u) << preset->strategy;
        }
    }

    TEST(ProjectChapterTest, ParametersMutationRetainsUnknownNestedObjects) {
        ParametersChapter chapter;
        auto snapshot = parameter_snapshot();
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        ASSERT_TRUE(chapter.dom().set_json(
            "future_root", lfs::io::JsonChapterDom::Json::parse(
                               R"([{"opaque":{"v":1}},2])")));
        ASSERT_TRUE(chapter.dom().set_json(
            "presets.mrnf.current.future_parameter",
            lfs::io::JsonChapterDom::Json::parse(
                R"({"nested":[1,{"v":2}]})")));
        snapshot.mrnf_current.means_lr = 0.123f;
        snapshot.dataset.timelapse_every = 77;
        ASSERT_TRUE(chapter.set_snapshot(snapshot));

        auto reparsed = ParametersChapter::from_bytes(chapter.to_bytes());
        ASSERT_TRUE(reparsed) << lfs::format_for_developer(reparsed.error());
        auto restored = reparsed->snapshot();
        ASSERT_TRUE(restored);
        EXPECT_FLOAT_EQ(restored->mrnf_current.means_lr, 0.123f);
        EXPECT_EQ(
            restored->mrnf_current_references,
            snapshot.mrnf_current_references);
        EXPECT_EQ(restored->dataset.timelapse_every, 77);
        EXPECT_EQ(reparsed->dom().get_json("future_root"),
                  lfs::io::JsonChapterDom::Json::parse(
                      R"([{"opaque":{"v":1}},2])"));
        EXPECT_EQ(reparsed->dom().get_json(
                      "presets.mrnf.current.future_parameter"),
                  lfs::io::JsonChapterDom::Json::parse(
                      R"({"nested":[1,{"v":2}]})"));
        EXPECT_FALSE(reparsed->dom().get_json("presets.mrnf.current.headless"));
        EXPECT_FALSE(
            reparsed->dom().get_json(
                "presets.mrnf.current.bg_image_path"));
        EXPECT_EQ(
            reparsed->dom().get<std::string>(
                "presets.mrnf.current.background_image_reference_uuid"),
            snapshot.mrnf_current_references
                .background_image_reference->to_string());
    }

    // Catches a stored preset becoming unreadable once its evaluation mask file is moved or deleted,
    // as when the project is opened on another machine.
    TEST(ProjectChapterTest, PresetWithAMissingEvaluationMaskStaysReadable) {
        TemporaryDirectory temporary;
        const auto missing = lfs::core::param::normalize_eval_mask(
            lfs::core::path_to_utf8(temporary.path / "moved_mask.obj"));
        auto snapshot = parameter_snapshot();
        snapshot.mcmc_current.enable_eval = true;
        snapshot.mcmc_current.eval_mask = missing;

        ParametersChapter chapter;
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        auto reparsed = ParametersChapter::from_bytes(chapter.to_bytes());
        ASSERT_TRUE(reparsed) << lfs::format_for_developer(reparsed.error());
        const auto restored = reparsed->snapshot();
        ASSERT_TRUE(restored) << lfs::format_for_developer(restored.error());
        EXPECT_EQ(restored->mcmc_current.eval_mask, missing);
    }

    // Catches a project saved by another version becoming unreadable because one stored value is
    // outside what this version accepts, here an automatic learning rate stored as -1.
    TEST(ProjectChapterTest, PresetFromAnotherVersionKeepsAcceptedValuesAndDefaultsTheRest) {
        auto snapshot = parameter_snapshot();
        snapshot.mrnf_session.iterations = 12345;
        ParametersChapter chapter;
        ASSERT_TRUE(chapter.set_snapshot(snapshot));
        ASSERT_TRUE(chapter.dom().set_json("presets.mrnf.session.shs_lr", -1.0));
        ASSERT_TRUE(chapter.dom().set_json("presets.mrnf.session.grow_fraction", -1.0));
        ASSERT_TRUE(chapter.dom().set_json("presets.mrnf.session.late_lr_anneal", 0.3));

        auto reparsed = ParametersChapter::from_bytes(chapter.to_bytes());
        ASSERT_TRUE(reparsed) << lfs::format_for_developer(reparsed.error());
        const auto restored = reparsed->snapshot();
        ASSERT_TRUE(restored) << lfs::format_for_developer(restored.error());
        const auto defaults = lfs::core::param::OptimizationParameters::mrnf_defaults();
        EXPECT_EQ(restored->mrnf_session.iterations, 12345u);
        EXPECT_FLOAT_EQ(restored->mrnf_session.shs_lr, defaults.shs_lr);
        EXPECT_FLOAT_EQ(restored->mrnf_session.grow_fraction, defaults.grow_fraction);
    }

    TEST(ProjectChapterTest, PathReferenceMintAndResolveRoundTrip) {
        TemporaryDirectory temporary;
        const fs::path project_root = temporary.path / "project";
        const fs::path assets = project_root / "assets";
        fs::create_directories(assets);
        const fs::path env_path = assets / "studio.hdr";
        const fs::path bg_path = assets / "background.png";
        const fs::path seq_dir = assets / "frames";
        fs::create_directories(seq_dir);
        {
            std::ofstream stream(env_path, std::ios::binary);
            stream << "environment-hdr-bytes";
        }
        {
            std::ofstream stream(bg_path, std::ios::binary);
            stream << "background-image-bytes";
        }
        {
            std::ofstream stream(seq_dir / "frame_000.ply", std::ios::binary);
            stream << "ply";
        }

        ReferencesChapter references;
        auto env_uuid = upsert_path_reference(
            references, project_root, env_path, "view.environment",
            "environment_map");
        ASSERT_TRUE(env_uuid) << lfs::format_for_developer(env_uuid.error());
        auto bg_uuid = upsert_path_reference(
            references, project_root, bg_path,
            "presets.mrnf.current.background_image", "background_image");
        ASSERT_TRUE(bg_uuid) << lfs::format_for_developer(bg_uuid.error());
        auto seq_uuid = upsert_path_reference(
            references, project_root, seq_dir, "sequencer.ply_sequence.clip",
            "ply_sequence_directory");
        ASSERT_TRUE(seq_uuid) << lfs::format_for_developer(seq_uuid.error());

        // Re-mint with same key reuses the UUID.
        auto env_again = upsert_path_reference(
            references, project_root, env_path, "view.environment",
            "environment_map");
        ASSERT_TRUE(env_again);
        EXPECT_EQ(*env_again, *env_uuid);

        const auto resolved_env = resolve_path_reference(
            references, project_root, *env_uuid);
        const auto resolved_bg = resolve_path_reference(
            references, project_root, *bg_uuid);
        const auto resolved_seq = resolve_path_reference(
            references, project_root, *seq_uuid, fs::path{"frames"});
        ASSERT_TRUE(resolved_env);
        ASSERT_TRUE(resolved_bg);
        ASSERT_TRUE(resolved_seq);
        EXPECT_EQ(resolved_env->lexically_normal(),
                  env_path.lexically_normal());
        EXPECT_EQ(resolved_bg->lexically_normal(),
                  bg_path.lexically_normal());
        EXPECT_EQ(resolved_seq->lexically_normal(),
                  seq_dir.lexically_normal());

        auto rows = references.records();
        ASSERT_TRUE(rows);
        ASSERT_EQ(rows->size(), 3u);
        for (const auto& row : *rows) {
            EXPECT_EQ(row.locator.base, LocatorBase::Project);
            EXPECT_FALSE(row.unresolved);
        }
    }

    TEST(ProjectChapterTest, SiblingDatasetReferenceSurvivesProjectFolderMove) {
        TemporaryDirectory temporary;
        const fs::path origin = temporary.path / "origin";
        const fs::path project_root = origin / "saved";
        const fs::path dataset = origin / "dataset";
        fs::create_directories(project_root);
        fs::create_directories(dataset / "images");
        {
            std::ofstream image(dataset / "images" / "frame.bin", std::ios::binary);
            image << "image-bytes";
        }

        ReferencesChapter references;
        auto dataset_uuid = upsert_path_reference(
            references, project_root, dataset, "dataset", "dataset");
        ASSERT_TRUE(dataset_uuid)
            << lfs::format_for_developer(dataset_uuid.error());

        auto rows = references.records();
        ASSERT_TRUE(rows);
        ASSERT_EQ(rows->size(), 1u);
        EXPECT_EQ(rows->front().locator.base, LocatorBase::Project);
        EXPECT_EQ(rows->front().locator.preferred, "../dataset");

        const fs::path relocated = temporary.path / "relocated";
        fs::rename(origin, relocated);
        const auto resolved = resolve_path_reference(
            references, relocated / "saved", *dataset_uuid);
        ASSERT_TRUE(resolved);
        EXPECT_EQ(resolved->lexically_normal(),
                  (relocated / "dataset").lexically_normal());
    }

    TEST(ProjectChapterTest, SceneGraphBatchedUpsertRetainsUnknownNodeMembers) {
        const auto node_id = uuid_literal("43000000-0000-4000-8000-000000000001");
        const std::string source = std::format(
            R"({{
  "schema_version": 1,
  "training_model_uuid": null,
  "nodes": [{{
    "uuid": "{}",
    "type": "group",
    "name": "Root",
    "parent_uuid": null,
    "child_order": 0,
    "local_transform": [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
    "visible": true,
    "locked": false,
    "training_enabled": true,
    "payload_diverged": false,
    "vendor_extra": {{"keep": 42, "nested": [1, {{"x": true}}]}}
  }}]
}})",
            node_id.to_string());
        auto chapter = SceneGraphChapter::parse(source);
        ASSERT_TRUE(chapter) << lfs::format_for_developer(chapter.error());
        auto found = chapter->find(node_id);
        ASSERT_TRUE(found) << lfs::format_for_developer(found.error());
        ASSERT_TRUE(*found);
        auto node = **found;
        node.name = "Renamed";
        node.visible = false;
        ASSERT_TRUE(chapter->upsert_node(node));

        const auto dumped = lfs::io::JsonChapterDom::Json::parse(chapter->dom().dump());
        ASSERT_EQ(dumped["nodes"].size(), 1);
        EXPECT_EQ(dumped["nodes"][0]["name"], "Renamed");
        EXPECT_EQ(dumped["nodes"][0]["visible"], false);
        const auto extra = dumped["nodes"][0]["vendor_extra"];
        ASSERT_TRUE(extra.is_object());
        EXPECT_EQ(extra["keep"], 42);
        ASSERT_TRUE(extra["nested"].is_array());
        ASSERT_EQ(extra["nested"].size(), 2);
        EXPECT_EQ(extra["nested"][0], 1);
        EXPECT_EQ(extra["nested"][1]["x"], true);
    }

    TEST(SceneGraphChapterScaleTest, UpsertParseAndEnumerateThousandsOfCameraNodes) {
        using clock = std::chrono::steady_clock;
        const auto started = clock::now();

        const auto root_id = uuid_literal("52000000-0000-4000-8000-000000000001");
        const auto group_id = uuid_literal("52000000-0000-4000-8000-000000000002");

        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = root_id,
            .type = "dataset",
            .name = "Dataset",
            .parent_uuid = std::nullopt,
            .child_order = 0,
        }));
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = group_id,
            .type = "camera_group",
            .name = "Cameras",
            .parent_uuid = root_id,
            .child_order = 0,
        }));

        constexpr int camera_count = 1998;
        for (int i = 0; i < camera_count; ++i) {
            const auto camera_id = uuid_literal(std::format(
                "52000000-0000-4000-8000-{:012x}", static_cast<unsigned>(i + 3)));
            CameraRecord camera;
            camera.uid = i;
            camera.camera_id = 1;
            camera.rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            camera.translation = {0.0f, 0.0f, static_cast<float>(i)};
            camera.focal_x = 800.0f;
            camera.focal_y = 800.0f;
            camera.center_x = 640.0f;
            camera.center_y = 360.0f;
            camera.camera_width = 1280;
            camera.camera_height = 720;
            camera.image_width = 1280;
            camera.image_height = 720;
            camera.image_name = std::format("cam_{:04}.png", i);
            camera.image_path = camera.image_name;
            camera.split = "train";
            ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
                .uuid = camera_id,
                .type = "camera",
                .name = camera.image_name,
                .parent_uuid = group_id,
                .child_order = static_cast<std::uint32_t>(i),
                .camera = std::move(camera),
            })) << "failed to upsert camera "
                << i;
        }

        auto hierarchy = chapter.validate_hierarchy();
        ASSERT_TRUE(hierarchy) << lfs::format_for_developer(hierarchy.error());
        const auto bytes = chapter.to_bytes();
        auto reparsed = SceneGraphChapter::from_bytes(bytes);
        ASSERT_TRUE(reparsed) << lfs::format_for_developer(reparsed.error());
        auto nodes = reparsed->nodes();
        ASSERT_TRUE(nodes) << lfs::format_for_developer(nodes.error());
        ASSERT_EQ(nodes->size(), 2000u);
        EXPECT_EQ((*nodes)[0].uuid, root_id);
        EXPECT_EQ((*nodes)[0].type, "dataset");
        EXPECT_EQ((*nodes)[0].name, "Dataset");
        EXPECT_EQ((*nodes)[1].uuid, group_id);
        EXPECT_EQ((*nodes)[1].type, "camera_group");
        EXPECT_EQ((*nodes)[1].parent_uuid, root_id);
        EXPECT_EQ((*nodes)[2].type, "camera");
        ASSERT_TRUE((*nodes)[2].camera);
        EXPECT_EQ((*nodes)[2].camera->uid, 0);
        EXPECT_EQ((*nodes)[2].camera->image_name, "cam_0000.png");
        const auto& last = nodes->back();
        EXPECT_EQ(last.type, "camera");
        ASSERT_TRUE(last.camera);
        EXPECT_EQ(last.camera->uid, 1997);
        EXPECT_EQ(last.camera->image_name, "cam_1997.png");
        EXPECT_EQ(last.parent_uuid, group_id);
        EXPECT_EQ(last.child_order, 1997u);

        const auto elapsed = clock::now() - started;
        EXPECT_LT(elapsed, std::chrono::seconds(30))
            << "scale pass took " << std::chrono::duration<double>(elapsed).count() << "s";
    }

    std::vector<SceneNodeRecord> scene_records_with_cameras(const int camera_count) {
        const auto root_id = uuid_literal("53000000-0000-4000-8000-000000000001");
        const auto group_id = uuid_literal("53000000-0000-4000-8000-000000000002");
        std::vector<SceneNodeRecord> records;
        records.push_back({.uuid = root_id, .type = "dataset", .name = "Dataset", .child_order = 0});
        records.push_back({.uuid = group_id, .type = "camera_group", .name = "Cameras", .parent_uuid = root_id, .child_order = 0});
        for (int i = 0; i < camera_count; ++i) {
            CameraRecord camera;
            camera.uid = i;
            camera.camera_id = 1;
            camera.rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            camera.translation = {0.0f, 0.0f, static_cast<float>(i)};
            camera.focal_x = 800.0f;
            camera.focal_y = 800.0f;
            camera.center_x = 640.0f;
            camera.center_y = 360.0f;
            camera.camera_width = 1280;
            camera.camera_height = 720;
            camera.image_width = 1280;
            camera.image_height = 720;
            camera.image_name = std::format("cam_{:05}.png", i);
            camera.image_path = camera.image_name;
            camera.split = "train";
            records.push_back({
                .uuid = uuid_literal(std::format("53000000-0000-4000-8000-{:012x}", static_cast<unsigned>(i + 3))),
                .type = "camera",
                .name = camera.image_name,
                .parent_uuid = group_id,
                .child_order = static_cast<std::uint32_t>(i),
                .camera = std::move(camera),
            });
        }
        return records;
    }

    TEST(SceneGraphChapterScaleTest, ReplaceNodesMatchesSequentialUpserts) {
        auto records = scene_records_with_cameras(300);
        auto renamed = records[7];
        renamed.name = "renamed";
        records.push_back(renamed);

        SceneGraphChapter upserted;
        for (const auto& record : records)
            ASSERT_TRUE(upserted.upsert_node(record));
        SceneGraphChapter replaced;
        ASSERT_TRUE(replaced.replace_nodes(records));
        EXPECT_EQ(upserted.to_bytes(), replaced.to_bytes());
        auto nodes = replaced.nodes();
        ASSERT_TRUE(nodes) << lfs::format_for_developer(nodes.error());
        EXPECT_EQ(nodes->size(), records.size() - 1);
        EXPECT_EQ((*nodes)[7].name, "renamed");

        records.back().name.clear();
        EXPECT_FALSE(replaced.replace_nodes(records));
    }

    // Autosave compares captured records with the parsed SCNG records to skip
    // rebuilding an unchanged scene, so every field must round-trip exactly.
    TEST(SceneGraphChapterScaleTest, CapturedRecordsRoundTripExactly) {
        auto records = scene_records_with_cameras(20);
        records[2].camera->radial_distortion = {0.1f, -1e-7f, 1.0f / 3.0f};
        records[2].camera->tangential_distortion = {123456.789f, -0.0f};
        records[3].camera->translation = {0.1f, 2.5e-9f, -7.123456f};
        records[3].camera->mask_path = "masks/cam_00001.png";
        records[3].camera->extra_mask_paths = {"masks/cam0_outline.png", "masks/global_outline.png"};
        records[3].camera->has_alpha = true;
        records[3].camera->has_image = false;
        records[3].camera->split = "eval";
        records[3].camera->sfm_observation_count = 4321;
        const auto root_id = records[0].uuid;
        records.push_back({
            .uuid = uuid_literal("54000000-0000-4000-8000-000000000001"),
            .type = "splat",
            .name = "Splat",
            .parent_uuid = root_id,
            .child_order = 1,
            .local_transform = {0.5f, 0, 0, 0, 0, 1.0f / 3.0f, 0, 0, 0, 0, 2, 0, 0.1f, -0.2f, 0.3f, 1},
            .visible = false,
            .locked = true,
            .training_enabled = false,
            .payload_diverged = true,
            .georef_pose = GeorefPose{.rotation = {0.5, 0.5, 0.5, 0.5}, .translation = {1.0 / 3.0, -2.0, 1e-12}},
            .payload = PayloadBinding{.fourcc = "SPLT", .instance_uuid = uuid_literal("54000000-0000-4000-8000-000000000001"), .source_kind = "generated"},
        });
        records.push_back({
            .uuid = uuid_literal("54000000-0000-4000-8000-000000000002"),
            .type = "cropbox",
            .name = "Box",
            .parent_uuid = records.back().uuid,
            .cropbox = CropBoxRecord{.min = {-0.1f, -0.2f, -0.3f}, .max = {0.4f, 0.5f, 0.6f}, .inverse = true, .enabled = true},
        });
        records.push_back({
            .uuid = uuid_literal("54000000-0000-4000-8000-000000000003"),
            .type = "ellipsoid",
            .name = "Ellipsoid",
            .parent_uuid = records[records.size() - 2].uuid,
            .child_order = 1,
            .ellipsoid = EllipsoidRecord{.radii = {0.7f, 0.8f, 0.9f}, .color = {0.2f, 0.3f, 0.4f}, .line_width = 1.5f},
        });
        records.push_back({
            .uuid = uuid_literal("54000000-0000-4000-8000-000000000004"),
            .type = "crop_polygon",
            .name = "Polygon",
            .parent_uuid = root_id,
            .child_order = 2,
            .crop_polygon = CropPolygonRecord{.vertices = {{-1.0f, -1.0f}, {1.0f, -1.0f}, {0.0f, 1.0f / 3.0f}}, .half_depth = 0.25f},
        });
        records.push_back({
            .uuid = uuid_literal("54000000-0000-4000-8000-000000000005"),
            .type = "pointcloud",
            .name = "Points",
            .parent_uuid = root_id,
            .child_order = 3,
            .point_cloud_source = true,
            .payload = PayloadBinding{.fourcc = "PCLD", .instance_uuid = uuid_literal("54000000-0000-4000-8000-000000000005"), .source_kind = "pointcloud"},
        });

        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.replace_nodes(records));
        ASSERT_TRUE(chapter.validate_hierarchy());
        const auto bytes = chapter.to_bytes();
        auto reopened = SceneGraphChapter::parse(
            std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        ASSERT_TRUE(reopened) << lfs::format_for_developer(reopened.error());
        for (const auto* source : {&chapter, &*reopened}) {
            auto nodes = source->nodes();
            ASSERT_TRUE(nodes) << lfs::format_for_developer(nodes.error());
            ASSERT_EQ(nodes->size(), records.size());
            for (std::size_t i = 0; i < records.size(); ++i)
                EXPECT_EQ((*nodes)[i], records[i]) << records[i].name;
        }
    }

    // Autosave rewrites only the nodes an edit changed; the other elements keep their stored JSON.
    TEST(SceneGraphChapterScaleTest, UpdateNodesRewritesOnlyChangedNodes) {
        using Json = lfs::io::JsonChapterDom::Json;
        auto records = scene_records_with_cameras(20000);
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.replace_nodes(records));
        const auto untouched = records[100].uuid.to_string();
        const auto edited = records[5000].uuid.to_string();
        for (const auto& id : {untouched, edited})
            ASSERT_TRUE(chapter.dom().array_find("nodes", id)->set_json("vendor_extra", Json(42)));
        records[1].locked = true;
        records[5000].name = "renamed";
        ASSERT_TRUE(chapter.update_nodes(records));

        EXPECT_EQ(chapter.dom().array_get("nodes", untouched)->value("vendor_extra", 0), 42);
        EXPECT_EQ(chapter.dom().array_get("nodes", edited)->value("vendor_extra", 0), 42);
        EXPECT_EQ(chapter.dom().array_get("nodes", edited)->value("name", std::string{}), "renamed");
        const auto cached = chapter.nodes();
        ASSERT_TRUE(cached);
        EXPECT_EQ(*cached, records);
        const auto bytes = chapter.to_bytes();
        auto reopened = SceneGraphChapter::parse(
            std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        ASSERT_TRUE(reopened) << lfs::format_for_developer(reopened.error());
        const auto reparsed = reopened->nodes();
        ASSERT_TRUE(reparsed);
        EXPECT_EQ(*reparsed, records);
    }

    TEST(SceneGraphChapterScaleTest, UpdateNodesMatchesReplaceForLayoutAndBulkChanges) {
        const auto original = scene_records_with_cameras(300);
        auto reordered = original;
        std::swap(reordered[10], reordered[11]);
        std::swap(reordered[10].child_order, reordered[11].child_order);
        auto bulk = original;
        for (std::size_t i = 2; i < 102; ++i)
            bulk[i].name += "_renamed";
        auto shrunk = original;
        shrunk.pop_back();
        for (const auto* target : {&reordered, &bulk, &shrunk}) {
            SceneGraphChapter updated;
            ASSERT_TRUE(updated.replace_nodes(original));
            ASSERT_TRUE(updated.update_nodes(*target));
            SceneGraphChapter replaced;
            ASSERT_TRUE(replaced.replace_nodes(*target));
            EXPECT_EQ(updated.to_bytes(), replaced.to_bytes());
        }
    }

    TEST(SceneGraphChapterScaleTest, UpdateNodesRejectsInvalidRecordsWithoutChanges) {
        auto records = scene_records_with_cameras(50);
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.replace_nodes(records));
        const auto before = chapter.to_bytes();
        records[3].locked = true;
        records[7].name.clear();
        EXPECT_FALSE(chapter.update_nodes(records));
        EXPECT_EQ(chapter.to_bytes(), before);

        records[7].name = "camera";
        records[9].parent_uuid = records[9].uuid;
        EXPECT_FALSE(chapter.update_nodes(records));
        EXPECT_EQ(chapter.to_bytes(), before);
    }

    // A scene graph of tens of thousands of cameras is captured on the GUI thread
    // before every save, so building it must stay linear in the node count.
    TEST(SceneGraphChapterScaleTest, ReplaceNodesBuildsTwentyThousandCamerasQuickly) {
#if !defined(NDEBUG)
        GTEST_SKIP() << "The time budget applies to optimized builds; Release CI enforces it.";
#endif
        const auto records = scene_records_with_cameras(20000);
        const auto started = std::chrono::steady_clock::now();
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.replace_nodes(records));
        ASSERT_TRUE(chapter.validate_hierarchy());
        const auto elapsed = std::chrono::steady_clock::now() - started;
        EXPECT_LT(elapsed, std::chrono::seconds(5))
            << "replace_nodes took " << std::chrono::duration<double>(elapsed).count() << "s";
    }

    CameraRecord make_chapter_camera(const bool has_image = true) {
        CameraRecord camera;
        camera.uid = 3;
        camera.camera_id = 1;
        camera.rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        camera.translation = {0.0f, 0.0f, 1.0f};
        camera.focal_x = 800.0f;
        camera.focal_y = 800.0f;
        camera.center_x = 640.0f;
        camera.center_y = 360.0f;
        camera.camera_width = 1280;
        camera.camera_height = 720;
        camera.image_width = 1280;
        camera.image_height = 720;
        camera.image_name = "frame_0003.png";
        camera.image_path = "images/frame_0003.png";
        camera.split = "train";
        camera.has_image = has_image;
        return camera;
    }

    CameraUndistortionRecord make_chapter_undistortion(
        const bool prepared, const bool crop_solve_failed = false) {
        return CameraUndistortionRecord{
            .source = CameraCalibrationRecord{
                .focal_x = 801.25f,
                .focal_y = 799.75f,
                .center_x = 639.5f,
                .center_y = 359.25f,
                .width = 1280,
                .height = 720},
            .destination = CameraCalibrationRecord{.focal_x = 733.125f, .focal_y = 731.875f, .center_x = 602.75f, .center_y = 341.5f, .width = 1207, .height = 683},
            .prepared = prepared,
            .crop_solve_failed = crop_solve_failed};
    }

    void use_source_undistortion_calibration(CameraRecord& camera) {
        ASSERT_TRUE(camera.undistortion);
        const CameraCalibrationRecord& source = camera.undistortion->source;
        camera.focal_x = source.focal_x;
        camera.focal_y = source.focal_y;
        camera.center_x = source.center_x;
        camera.center_y = source.center_y;
        camera.camera_width = source.width;
        camera.camera_height = source.height;
    }

    TEST(ProjectChapterTest,
         CameraUndistortionRoundTripsPreparedAndPrecomputedForAllSupportedModels) {
        const auto node_id =
            uuid_literal("53000000-0000-4000-8000-000000000020");
        for (const std::int32_t model : {0, 2, 4}) {
            for (const bool prepared : {false, true}) {
                for (const bool crop_solve_failed : {false, true}) {
                    SCOPED_TRACE(model);
                    SCOPED_TRACE(prepared);
                    SCOPED_TRACE(crop_solve_failed);
                    auto camera = make_chapter_camera();
                    camera.camera_model_type = model;
                    camera.undistortion =
                        make_chapter_undistortion(prepared, crop_solve_failed);
                    if (model == 0) {
                        camera.radial_distortion = {-0.08f, 0.01f};
                    } else if (model == 2) {
                        camera.radial_distortion = {0.04f, -0.005f, 0.001f, -0.0002f};
                    } else {
                        camera.radial_distortion = {0.03f, -0.004f, 0.001f, -0.0002f};
                        camera.tangential_distortion = {
                            0.001f, -0.0015f, 0.0005f, -0.0004f};
                    }
                    use_source_undistortion_calibration(camera);

                    SceneGraphChapter chapter;
                    ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
                        .uuid = node_id,
                        .type = "camera",
                        .name = "calibrated-camera",
                        .child_order = 0,
                        .camera = camera}));
                    const auto dumped =
                        lfs::io::JsonChapterDom::Json::parse(chapter.dom().dump());
                    EXPECT_EQ(
                        dumped["nodes"][0]["camera"]["undistortion"].contains(
                            "crop_solve_failed"),
                        crop_solve_failed);
                    auto reparsed = SceneGraphChapter::from_bytes(chapter.to_bytes());
                    ASSERT_TRUE(reparsed)
                        << lfs::format_for_developer(reparsed.error());
                    auto found = reparsed->find(node_id);
                    ASSERT_TRUE(found)
                        << lfs::format_for_developer(found.error());
                    ASSERT_TRUE(*found);
                    ASSERT_TRUE((*found)->camera);
                    EXPECT_EQ(*(*found)->camera, camera);
                    ASSERT_TRUE((*found)->camera->undistortion);
                    EXPECT_EQ(
                        (*found)->camera->undistortion->destination,
                        make_chapter_undistortion(prepared).destination);
                    EXPECT_EQ(
                        (*found)->camera->undistortion->crop_solve_failed,
                        crop_solve_failed);
                }
            }
        }
    }

    TEST(ProjectChapterTest, LegacyDistortedCameraWithoutCalibrationStillParses) {
        const auto node_id =
            uuid_literal("53000000-0000-4000-8000-000000000021");
        auto camera = make_chapter_camera();
        camera.camera_model_type = 0;
        camera.radial_distortion = {-0.08f, 0.01f};
        ASSERT_FALSE(camera.undistortion);

        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = node_id,
            .type = "camera",
            .name = "legacy-distorted-camera",
            .child_order = 0,
            .camera = camera}));
        auto dumped = lfs::io::JsonChapterDom::Json::parse(chapter.dom().dump());
        ASSERT_FALSE(dumped["nodes"][0]["camera"].contains("undistortion"));

        auto reparsed = SceneGraphChapter::parse(dumped.dump());
        ASSERT_TRUE(reparsed)
            << lfs::format_for_developer(reparsed.error());
        auto found = reparsed->find(node_id);
        ASSERT_TRUE(found && *found && (*found)->camera);
        EXPECT_FALSE((*found)->camera->undistortion);
    }

    TEST(ProjectChapterTest, CameraDimensionsRequireInt32JsonIntegersAndAcceptZero) {
        const auto node_id =
            uuid_literal("53000000-0000-4000-8000-000000000023");
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = node_id,
            .type = "camera",
            .name = "camera-dimension-base",
            .child_order = 0,
            .camera = make_chapter_camera()}));
        using Json = lfs::io::JsonChapterDom::Json;
        const Json baseline = Json::parse(chapter.dom().dump());

        for (const auto* field : {
                 "camera_width", "camera_height", "image_width", "image_height"}) {
            for (const auto& invalid : std::vector<Json>{
                     1.5, true, std::int64_t{2147483648LL},
                     std::numeric_limits<std::uint64_t>::max()}) {
                SCOPED_TRACE(std::string(field) + "=" + invalid.dump());
                auto candidate = baseline;
                candidate["nodes"][0]["camera"][field] = invalid;
                const auto parsed = SceneGraphChapter::parse(candidate.dump());
                ASSERT_FALSE(parsed);
                EXPECT_EQ(parsed.error().code(), lfs::ErrorCode::DataLoss);
                EXPECT_NE(lfs::format_for_developer(parsed.error()).find(field),
                          std::string::npos);
            }

            auto zero = baseline;
            zero["nodes"][0]["camera"][field] = 0;
            const auto parsed = SceneGraphChapter::parse(zero.dump());
            EXPECT_TRUE(parsed)
                << (parsed ? "" : lfs::format_for_developer(parsed.error()));
        }
    }

    TEST(ProjectChapterTest, InvalidCameraUndistortionRecordsFailAsDataLoss) {
        const auto node_id =
            uuid_literal("53000000-0000-4000-8000-000000000022");
        auto camera = make_chapter_camera();
        camera.camera_model_type = 0;
        camera.radial_distortion = {-0.08f, 0.01f};
        camera.undistortion = make_chapter_undistortion(true);
        use_source_undistortion_calibration(camera);

        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = node_id,
            .type = "camera",
            .name = "invalid-calibration-base",
            .child_order = 0,
            .camera = camera}));
        using Json = lfs::io::JsonChapterDom::Json;
        const Json baseline = Json::parse(chapter.dom().dump());
        const auto expect_data_loss = [](Json candidate) {
            auto parsed = SceneGraphChapter::parse(candidate.dump());
            ASSERT_FALSE(parsed);
            EXPECT_EQ(parsed.error().code(), lfs::ErrorCode::DataLoss);
        };

        for (const auto* calibration : {"source", "destination"}) {
            for (const auto* dimension : {"width", "height"}) {
                const auto expect_dimension_error = [&](Json candidate) {
                    const auto parsed = SceneGraphChapter::parse(candidate.dump());
                    ASSERT_FALSE(parsed);
                    EXPECT_EQ(parsed.error().code(), lfs::ErrorCode::DataLoss);
                    EXPECT_NE(lfs::format_for_developer(parsed.error()).find(std::string(calibration) + "." + dimension),
                              std::string::npos);
                };
                for (const auto& invalid : std::vector<Json>{
                         nullptr, false, true, 1.5, 1.0, 0, -1,
                         std::int64_t{2147483648LL}, std::uint64_t{4294967297ULL},
                         std::numeric_limits<std::int64_t>::max(),
                         std::numeric_limits<std::uint64_t>::max()}) {
                    SCOPED_TRACE(std::string(calibration) + "." + dimension + "=" + invalid.dump());
                    auto candidate = baseline;
                    candidate["nodes"][0]["camera"]["undistortion"][calibration][dimension] = invalid;
                    expect_dimension_error(std::move(candidate));
                }
                auto missing = baseline;
                missing["nodes"][0]["camera"]["undistortion"][calibration].erase(dimension);
                expect_dimension_error(std::move(missing));
                for (const auto valid : {std::int32_t{1}, std::numeric_limits<std::int32_t>::max()}) {
                    auto candidate = baseline;
                    auto& camera_json = candidate["nodes"][0]["camera"];
                    camera_json["undistortion"][calibration][dimension] = valid;
                    if (std::string_view(calibration) == "source")
                        camera_json[std::string("camera_") + dimension] = valid;
                    const auto parsed = SceneGraphChapter::parse(candidate.dump());
                    EXPECT_TRUE(parsed) << (parsed ? "" : lfs::format_for_developer(parsed.error()));
                }
            }
        }

        auto inconsistent = baseline;
        inconsistent["nodes"][0]["camera"]["focal_x"] = 734.125f;
        expect_data_loss(std::move(inconsistent));

        auto destination_outer = baseline;
        auto& destination_camera = destination_outer["nodes"][0]["camera"];
        const auto destination = destination_camera["undistortion"]["destination"];
        for (const auto* field : {"focal_x", "focal_y", "center_x", "center_y"}) {
            destination_camera[field] = destination[field];
        }
        destination_camera["camera_width"] = destination["width"];
        destination_camera["camera_height"] = destination["height"];
        expect_data_loss(std::move(destination_outer));

        auto nonpositive = baseline;
        nonpositive["nodes"][0]["camera"]["undistortion"]["destination"]
                   ["focal_y"] = 0.0f;
        expect_data_loss(std::move(nonpositive));

        auto nonfinite = baseline;
        nonfinite["nodes"][0]["camera"]["undistortion"]["source"]
                 ["center_x"] = nullptr;
        expect_data_loss(std::move(nonfinite));

        auto incompatible_model = baseline;
        incompatible_model["nodes"][0]["camera"]["camera_model_type"] = 1;
        expect_data_loss(std::move(incompatible_model));

        auto no_distortion = baseline;
        no_distortion["nodes"][0]["camera"]["radial_distortion"] = Json::array();
        no_distortion["nodes"][0]["camera"]["tangential_distortion"] = Json::array();
        expect_data_loss(std::move(no_distortion));

        auto missing_prepared = baseline;
        missing_prepared["nodes"][0]["camera"]["undistortion"].erase("prepared");
        expect_data_loss(std::move(missing_prepared));

        auto invalid_crop_solve_failed = baseline;
        invalid_crop_solve_failed["nodes"][0]["camera"]["undistortion"]
                                 ["crop_solve_failed"] = "yes";
        expect_data_loss(std::move(invalid_crop_solve_failed));

        auto null_record = baseline;
        null_record["nodes"][0]["camera"]["undistortion"] = nullptr;
        expect_data_loss(std::move(null_record));
    }

    TEST(ProjectChapterTest,
         SceneGraphCameraVisibleAndTrainingEnabledRoundTripSeparatesHasImage) {
        const auto hidden_id =
            uuid_literal("53000000-0000-4000-8000-000000000001");
        const auto disabled_id =
            uuid_literal("53000000-0000-4000-8000-000000000002");
        const auto missing_id =
            uuid_literal("53000000-0000-4000-8000-000000000003");

        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = hidden_id,
            .type = "camera",
            .name = "hidden",
            .child_order = 0,
            .visible = false,
            .training_enabled = true,
            .camera = make_chapter_camera(true),
        }));
        auto disabled_camera = make_chapter_camera(true);
        disabled_camera.uid = 1;
        disabled_camera.image_name = "frame_0001.png";
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = disabled_id,
            .type = "camera",
            .name = "disabled",
            .child_order = 1,
            .visible = true,
            .training_enabled = false,
            .camera = std::move(disabled_camera),
        }));
        auto missing_camera = make_chapter_camera(false);
        missing_camera.uid = 2;
        missing_camera.image_name = "frame_0002.png";
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = missing_id,
            .type = "camera",
            .name = "missing-image",
            .child_order = 2,
            .visible = true,
            .training_enabled = true,
            .camera = std::move(missing_camera),
        }));

        auto reparsed =
            SceneGraphChapter::from_bytes(chapter.to_bytes());
        ASSERT_TRUE(reparsed)
            << lfs::format_for_developer(reparsed.error());
        auto nodes = reparsed->nodes();
        ASSERT_TRUE(nodes)
            << lfs::format_for_developer(nodes.error());
        ASSERT_EQ(nodes->size(), 3u);

        EXPECT_EQ((*nodes)[0].uuid, hidden_id);
        EXPECT_FALSE((*nodes)[0].visible);
        EXPECT_TRUE((*nodes)[0].training_enabled);
        ASSERT_TRUE((*nodes)[0].camera);
        EXPECT_TRUE((*nodes)[0].camera->has_image);

        EXPECT_EQ((*nodes)[1].uuid, disabled_id);
        EXPECT_TRUE((*nodes)[1].visible);
        EXPECT_FALSE((*nodes)[1].training_enabled);
        ASSERT_TRUE((*nodes)[1].camera);
        EXPECT_TRUE((*nodes)[1].camera->has_image);

        EXPECT_EQ((*nodes)[2].uuid, missing_id);
        EXPECT_TRUE((*nodes)[2].visible);
        EXPECT_TRUE((*nodes)[2].training_enabled);
        ASSERT_TRUE((*nodes)[2].camera);
        EXPECT_FALSE((*nodes)[2].camera->has_image);
    }

    TEST(ProjectChapterTest, SceneGraphPointCloudSourceRoundTripsAndDefaultsFalse) {
        const auto id = uuid_literal("53000000-0000-4000-8000-000000000011");
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = id,
            .type = "splat",
            .name = "Raw points",
            .point_cloud_source = true,
        }));
        auto parsed = SceneGraphChapter::parse(chapter.dom().dump());
        ASSERT_TRUE(parsed);
        auto found = parsed->find(id);
        ASSERT_TRUE(found && *found);
        EXPECT_TRUE((*found)->point_cloud_source);
        auto legacy = lfs::io::JsonChapterDom::Json::parse(chapter.dom().dump());
        legacy["nodes"][0].erase("point_cloud_source");
        auto old = SceneGraphChapter::parse(legacy.dump());
        ASSERT_TRUE(old);
        auto old_found = old->find(id);
        ASSERT_TRUE(old_found && *old_found);
        EXPECT_FALSE((*old_found)->point_cloud_source);
        auto cleared = SceneNodeRecord{.uuid = id, .type = "splat", .name = "Ordinary splat"};
        ASSERT_TRUE(chapter.upsert_node(cleared));
        auto without_hint = lfs::io::JsonChapterDom::Json::parse(chapter.dom().dump());
        EXPECT_FALSE(without_hint["nodes"][0].contains("point_cloud_source"));
        legacy["nodes"][0]["point_cloud_source"] = "invalid";
        auto invalid = SceneGraphChapter::parse(legacy.dump());
        ASSERT_FALSE(invalid);
        EXPECT_EQ(invalid.error().code(), lfs::ErrorCode::DataLoss);
    }

    TEST(ProjectChapterTest, SceneGraphCropPolygonRoundTripsAndRejectsMalformedOutlines) {
        const auto id = uuid_literal("53000000-0000-4000-8000-000000000012");
        const CropPolygonRecord polygon{
            .vertices = {{-2.0f, -1.0f}, {2.0f, -1.0f}, {2.0f, 0.5f}, {0.0f, 1.0f}, {-2.0f, 0.5f}},
            .half_depth = 1.25f,
            .inverse = true,
            .enabled = false,
            .color = {0.1f, 0.2f, 0.3f},
            .line_width = 3.0f,
        };
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = id,
            .type = "crop_polygon",
            .name = "Polygon region",
            .crop_polygon = polygon,
        }));
        const auto json = lfs::io::JsonChapterDom::Json::parse(chapter.dom().dump());
        auto parsed = SceneGraphChapter::parse(json.dump());
        ASSERT_TRUE(parsed);
        auto found = parsed->find(id);
        ASSERT_TRUE(found && *found);
        ASSERT_TRUE((*found)->crop_polygon);
        EXPECT_EQ(*(*found)->crop_polygon, polygon);
        EXPECT_FALSE((*found)->cropbox);
        EXPECT_FALSE((*found)->ellipsoid);

        using Json = lfs::io::JsonChapterDom::Json;
        const auto expect_data_loss = [&](const auto& mutate) {
            auto malformed = json;
            mutate(malformed["nodes"][0]["crop_polygon"]);
            auto result = SceneGraphChapter::parse(malformed.dump());
            ASSERT_FALSE(result);
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::DataLoss);
        };
        expect_data_loss([](Json& value) {
            Json vertices = Json::array();
            for (int i = 0; i < 65; ++i) {
                const float angle = 0.0966f * static_cast<float>(i);
                vertices.push_back(Json::array({std::cos(angle), std::sin(angle)}));
            }
            value["vertices"] = std::move(vertices);
        });
        expect_data_loss([](Json& value) { value["vertices"][1][0] = nullptr; });
        expect_data_loss([](Json& value) { value["vertices"] = Json::parse("[[0,0],[1,1],[2,2]]"); });
        expect_data_loss([](Json& value) { value["half_depth"] = 0.0f; });
        expect_data_loss([](Json& value) { value.erase("vertices"); });
    }

    TEST(ProjectChapterTest, SceneGraphCameraHasImageDefaultsTrueWhenAbsent) {
        const auto node_id =
            uuid_literal("53000000-0000-4000-8000-000000000010");
        SceneGraphChapter chapter;
        ASSERT_TRUE(chapter.upsert_node(SceneNodeRecord{
            .uuid = node_id,
            .type = "camera",
            .name = "legacy-camera",
            .child_order = 0,
            .visible = true,
            .training_enabled = false,
            .camera = make_chapter_camera(false),
        }));

        auto dumped =
            lfs::io::JsonChapterDom::Json::parse(chapter.dom().dump());
        ASSERT_EQ(dumped["nodes"].size(), 1);
        ASSERT_TRUE(dumped["nodes"][0].contains("camera"));
        dumped["nodes"][0]["camera"].erase("has_image");
        EXPECT_FALSE(dumped["nodes"][0]["camera"].contains("has_image"));

        auto reparsed = SceneGraphChapter::parse(dumped.dump());
        ASSERT_TRUE(reparsed)
            << lfs::format_for_developer(reparsed.error());
        auto found = reparsed->find(node_id);
        ASSERT_TRUE(found)
            << lfs::format_for_developer(found.error());
        ASSERT_TRUE(*found);
        EXPECT_FALSE((*found)->training_enabled);
        ASSERT_TRUE((*found)->camera);
        EXPECT_TRUE((*found)->camera->has_image);
    }

    // Headless training from an untrained .licht has no checkpoint to restore
    // from, so the run is assembled from the PRMS snapshot and the command
    // line. This pins the three merge rules: stored values (active strategy,
    // its iterations, loading settings) replace the CLI defaults; the process
    // flags describe this launch and stay with the CLI; and flags the user
    // typed explicitly, recorded as overrides, beat the stored values. The
    // resolved dataset location and the CLI output location must survive
    // because PRMS never stores paths.
    TEST(ProjectChapterTest, AdoptProjectTrainingParametersMergesSnapshotAndCliFlags) {
        using lfs::core::param::OptimizationParameters;
        ParameterManagerSnapshot snapshot;
        snapshot.active_strategy = "mcmc";
        snapshot.mcmc_current = OptimizationParameters::mcmc_defaults();
        snapshot.mcmc_current.iterations = 1234;
        snapshot.dataset.images = "images_4";
        snapshot.dataset.test_every = 8;
        snapshot.dataset.dataloader_seed = 123;
        snapshot.dataset.loading_params.use_cpu_memory = false;

        // As parsed from: --headless -o out --images images --test-every 4 --seed 999
        lfs::core::param::TrainingParameters params;
        params.optimization.headless = true;
        params.dataset.output_path = "out";
        params.dataset.output_path_explicit = true;
        params.overrides.dataset_json = R"({"images":"images","test_every":4,"dataloader_seed":999})";

        adopt_project_training_parameters(params, snapshot, "/data/scene", "images_4", {}, {});

        // Stored strategy, iterations and loading settings win over CLI defaults.
        EXPECT_EQ(params.optimization.strategy, "mcmc");
        EXPECT_EQ(params.optimization.iterations, 1234u);
        EXPECT_FALSE(params.dataset.loading_params.use_cpu_memory);
        // Process flags stay with the command line.
        EXPECT_TRUE(params.optimization.headless);
        // Explicit CLI dataset flags win over stored values.
        EXPECT_EQ(params.dataset.images, "images");
        EXPECT_EQ(params.dataset.test_every, 4);
        EXPECT_EQ(params.dataset.dataloader_seed, 999);
        // Resolved dataset location and CLI output location are kept.
        EXPECT_EQ(params.dataset.data_path, std::filesystem::path("/data/scene"));
        EXPECT_EQ(params.dataset.output_path, std::filesystem::path("out"));
        EXPECT_TRUE(params.dataset.output_path_explicit);
    }

    TEST(ProjectChapterTest, CameraMasksRoundTripAndAdoptAutoEnablesMaskMode) {
        using lfs::core::param::CameraMaskSpec;
        using lfs::core::param::MaskMode;
        using lfs::core::param::TrainingParameters;

        ParametersChapter chapter;
        auto snap = parameter_snapshot();
        snap.dataset.camera_masks = {
            CameraMaskSpec{.camera = "cam0", .file = "/masks/cam0.png"},
            CameraMaskSpec{.camera = "", .file = "/masks/global.png"},
        };
        ASSERT_TRUE(chapter.set_snapshot(snap));
        auto parsed_chapter = require_result(ParametersChapter::from_bytes(chapter.to_bytes()));
        auto parsed = require_result(parsed_chapter.snapshot());
        ASSERT_EQ(parsed.dataset.camera_masks.size(), 2u);
        EXPECT_EQ(parsed.dataset.camera_masks[0].camera, "cam0");
        EXPECT_EQ(parsed.dataset.camera_masks[0].file, std::filesystem::path("/masks/cam0.png"));
        EXPECT_EQ(parsed.dataset.camera_masks[1].camera, "");
        EXPECT_EQ(parsed.dataset.camera_masks[1].file, std::filesystem::path("/masks/global.png"));

        // Empty camera_masks must omit the JSON key for v0.5.4 compatibility.
        ParametersChapter empty_chapter;
        auto empty_snap = parameter_snapshot();
        empty_snap.dataset.camera_masks.clear();
        ASSERT_TRUE(empty_chapter.set_snapshot(empty_snap));
        const auto empty_bytes = empty_chapter.to_bytes();
        const std::string empty_text(reinterpret_cast<const char*>(empty_bytes.data()), empty_bytes.size());
        EXPECT_EQ(empty_text.find("camera_masks"), std::string::npos);

        // Adopting a MaskMode::None project with a CLI --camera-mask override promotes to Ignore,
        // while a saved non-None mode (Segment) is preserved.
        TrainingParameters promoted;
        promoted.overrides.dataset_json = R"({"camera_masks":[{"camera":"","file":"/masks/global.png"}]})";
        adopt_project_training_parameters(promoted, empty_snap, "/data/scene", "images", {}, {});
        EXPECT_EQ(promoted.optimization.mask_mode, MaskMode::Ignore);

        auto seg_snap = empty_snap;
        seg_snap.active_strategy = "mcmc";
        seg_snap.mcmc_current.mask_mode = MaskMode::Segment;
        TrainingParameters preserved;
        preserved.overrides.dataset_json = R"({"camera_masks":[{"camera":"","file":"/masks/global.png"}]})";
        adopt_project_training_parameters(preserved, seg_snap, "/data/scene", "images", {}, {});
        EXPECT_EQ(preserved.optimization.mask_mode, MaskMode::Segment);

        // Relocating a deserialized untrained project with a combined --images override must
        // rebase dataset root first, then images folder, while leaving explicit CLI overrides untouched.
        ParametersChapter reloc_chapter;
        auto reloc_snap = empty_snap;
        const auto old_root = std::filesystem::current_path() / "old" / "scene";
        const auto new_root = std::filesystem::current_path() / "new" / "scene";
        reloc_snap.dataset.images = "images";
        reloc_snap.dataset.camera_masks = {
            CameraMaskSpec{.camera = "cam0", .file = old_root / "images" / "cam0.png"},
            CameraMaskSpec{.camera = "", .file = "/external/global.png"},
        };
        ASSERT_TRUE(reloc_chapter.set_snapshot(reloc_snap));
        auto parsed_reloc = require_result(
            require_result(ParametersChapter::from_bytes(reloc_chapter.to_bytes())).snapshot());
        EXPECT_TRUE(parsed_reloc.dataset.data_path.empty());
        parsed_reloc.dataset.data_path = old_root;
        TrainingParameters rebased;
        rebased.overrides.dataset_json = R"({"images":"images_2"})";
        adopt_project_training_parameters(rebased, parsed_reloc, new_root, "images", {}, {});
        ASSERT_EQ(rebased.dataset.camera_masks.size(), 2u);
        EXPECT_EQ(rebased.dataset.camera_masks[0].file, new_root / "images_2" / "cam0.png");
        EXPECT_EQ(rebased.dataset.camera_masks[1].file, std::filesystem::path("/external/global.png"));

        TrainingParameters overridden;
        overridden.overrides.dataset_json = R"({"camera_masks":[{"camera":"cam0","file":"/old/scene/masks/cli.png"}]})";
        adopt_project_training_parameters(overridden, parsed_reloc, "/new/scene", "images", {}, {});
        ASSERT_EQ(overridden.dataset.camera_masks.size(), 1u);
        EXPECT_EQ(overridden.dataset.camera_masks[0].file, std::filesystem::path("/old/scene/masks/cli.png"));
    }

} // namespace
