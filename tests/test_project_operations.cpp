/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/checkpoint_format.hpp"
#include "core/path_utils.hpp"
#include "core/user_paths.hpp"
#include "io/project_document.hpp"
#include "io/project_operations.hpp"
#include "licht_test_support.hpp"
#ifndef LFS_FORMAT_TEST_TARGET
#include "io/exporter.hpp"
#include "io/formats/ply.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <optional>

namespace {

    namespace fs = std::filesystem;
    using namespace lfs::io::project;
    using namespace lfs::test::licht;

    TEST(ProjectOperations, OwnedSpanShareRetainsProducerAndStreamsOnlyItsWindow) {
        const auto uuid = fixed_uuid(989);
        std::weak_ptr<std::array<std::byte, 8>> weak;
        std::optional<LazyChunkValue> retained;
        {
            auto owner = std::make_shared<std::array<std::byte, 8>>(
                std::array<std::byte, 8>{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4},
                                         std::byte{5}, std::byte{6}, std::byte{7}, std::byte{8}});
            weak = owner;
            auto chunk = LazyChunkValue::from_owned(owner, std::span<const std::byte>(*owner).subspan(2, 4), uuid);
            ASSERT_TRUE(chunk) << lfs::format_for_developer(chunk.error());
            auto shared = chunk->share();
            ASSERT_TRUE(shared) << lfs::format_for_developer(shared.error());
            retained.emplace(std::move(*shared));
            owner.reset();
        }
        ASSERT_FALSE(weak.expired());
        ASSERT_EQ(retained->size(), 4u);
        EXPECT_EQ(retained->snapshot_uuid(), uuid);
        std::array<std::byte, 4> bytes{};
        require_status(retained->read_at(0, bytes));
        EXPECT_EQ(bytes, (std::array<std::byte, 4>{std::byte{3}, std::byte{4}, std::byte{5}, std::byte{6}}));
        require_status(retained->visit_stream([&](std::istream& stream, std::uint64_t size) -> lfs::Result<void> {
            EXPECT_EQ(size, 4u);
            stream.seekg(1);
            char byte = 0;
            stream.read(&byte, 1);
            EXPECT_EQ(byte, 4);
            return {};
        }));
        std::array<std::byte, 2> prefix{};
        require_status(retained->peek_prefix(prefix));
        EXPECT_EQ(prefix, (std::array<std::byte, 2>{std::byte{3}, std::byte{4}}));
        EXPECT_FALSE(retained->read_at(3, prefix));
        retained.reset();
        EXPECT_TRUE(weak.expired());
        EXPECT_FALSE(LazyChunkValue::from_owned(std::shared_ptr<const void>{}, std::span<const std::byte>{}, uuid));
    }

    std::vector<std::byte> checkpoint_payload(const std::int32_t iteration) {
        lfs::core::CheckpointHeader header{};
        header.iteration = iteration;
        header.num_gaussians = 4;
        header.sh_degree = 2;
        std::vector<std::byte> result(sizeof(header));
        std::memcpy(result.data(), &header, sizeof(header));
        return result;
    }

    lfs::Result<ProjectDocumentSaveReport> save_document(
        ProjectDocument& document, const fs::path& path,
        const lfs::core::Uuid& file_uuid = fixed_uuid(2000)) {
        ProjectDocumentSaveOptions options;
        options.file_uuid = file_uuid;
        options.index_compression = IndexCompression::StoredForDeterministicTests;
        options.disk_reserve_bytes = 0;
        return document.save(path, options);
    }

    fs::path make_document(const fs::path& path) {
        auto document = require_result(ProjectDocument::create(fixed_uuid(1000), 1'700'000'000'000'000'000));
        static_cast<void>(require_result(save_document(document, path)));
        return path;
    }

    TEST(ProjectOperations, OwnedCheckpointWindowWritesOnlyCanonicalPayloadAndReleasesStaging) {
        TemporaryDirectory temporary;
        const auto uuid = fixed_uuid(990);
        const auto expected = checkpoint_payload(137);
        auto owner = std::make_shared<std::vector<std::byte>>(expected.size() + 32, std::byte{0xa5});
        std::copy(expected.begin(), expected.end(), owner->begin() + 16);
        std::weak_ptr<std::vector<std::byte>> weak = owner;
        auto value = require_result(LazyChunkValue::from_owned(
            owner, std::span<const std::byte>(*owner).subspan(16, expected.size()), uuid));
        auto document = require_result(ProjectDocument::create(fixed_uuid(991)));
        require_status(document.set_checkpoint(uuid, std::move(value)));
        owner.reset();
        ASSERT_FALSE(weak.expired());
        const auto path = temporary.path / "owned-window.licht";
        static_cast<void>(require_result(save_document(document, path)));
        EXPECT_TRUE(weak.expired());
        auto reader = require_result(ProjectReader::open(path));
        const auto* row = reader.find(FOURCC_CKPT, uuid);
        ASSERT_NE(row, nullptr);
        EXPECT_EQ(require_result(reader.read_chunk(*row)), expected);
    }

    void flip_byte(const fs::path& path, const std::uint64_t offset) {
        std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(stream);
        stream.seekg(static_cast<std::streamoff>(offset));
        char byte = 0;
        stream.read(&byte, 1);
        ASSERT_EQ(stream.gcount(), 1);
        stream.seekp(static_cast<std::streamoff>(offset));
        byte ^= static_cast<char>(0x5a);
        stream.write(&byte, 1);
        ASSERT_TRUE(stream);
    }

    void write_u64(const fs::path& path, const std::uint64_t offset,
                   const std::uint64_t value) {
        std::array<std::byte, 8> bytes{};
        for (std::size_t index = 0; index < bytes.size(); ++index) {
            bytes[index] = static_cast<std::byte>((value >> (index * 8)) & 0xff);
        }
        std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(stream);
        stream.seekp(static_cast<std::streamoff>(offset));
        stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        ASSERT_TRUE(stream);
    }

    TEST(ProjectOperations, RestoreOlderSaveRekeysAndRefusesCollision) {
        TemporaryDirectory temporary;
        const auto source = make_document(temporary.path / "source.licht");
        auto document = require_result(ProjectDocument::open(source));
        static_cast<void>(document.edit_project().dom().set("old_marker", "old"));
        static_cast<void>(require_result(document.save(source, ProjectDocumentSaveOptions{
                                                                   .index_compression = IndexCompression::StoredForDeterministicTests,
                                                                   .disk_reserve_bytes = 0,
                                                               })));
        const auto destination = temporary.path / "restored.licht";
        const auto card = require_result(restore_save(source, 1, destination));
        const auto source_card = require_result(inspect_project_card(source));
        EXPECT_NE(card.project_uuid, source_card.project_uuid);
        EXPECT_NE(card.file_uuid, source_card.file_uuid);
        EXPECT_EQ(card.generation, 1u);
        EXPECT_FALSE(require_result(inspect_project_details(destination)).card.title.has_value());
        const auto collision = restore_save(source, 1, destination);
        ASSERT_FALSE(collision);
        EXPECT_EQ(collision.error().code(), lfs::ErrorCode::AlreadyExists);
    }

    TEST(ProjectOperations, RestoreSaveResurrectsDeletedCheckpoint) {
        TemporaryDirectory temporary;
        const auto source = make_document(temporary.path / "deleted-checkpoint.licht");
        const auto checkpoint_id = fixed_uuid(3500);
        const auto payload = checkpoint_payload(2200);
        {
            auto document = require_result(ProjectDocument::open(source));
            require_status(document.set_checkpoint(checkpoint_id, require_result(LazyChunkValue::from_owned(payload, checkpoint_id))));
            static_cast<void>(require_result(save_document(document, source)));
        }
        {
            auto document = require_result(ProjectDocument::open(source));
            ASSERT_TRUE(document.remove_checkpoint(checkpoint_id));
            static_cast<void>(require_result(save_document(document, source)));
        }
        const auto before = require_result(inspect_project_card(source));
        ASSERT_EQ(before.generation, 3u);
        auto deleted = require_result(ProjectReader::open(source));
        ASSERT_NE(deleted.find(FOURCC_CKPT, checkpoint_id), nullptr);
        ASSERT_EQ(deleted.find(FOURCC_CKPT, checkpoint_id)->row_kind, RowKind::Tombstone);
        const auto restored = require_result(restore_save(source, 2, source));
        EXPECT_EQ(restored.project_uuid, before.project_uuid);
        EXPECT_EQ(restored.generation, 4u);
        auto reader = require_result(ProjectReader::open(source));
        const auto* checkpoint = reader.find(FOURCC_CKPT, checkpoint_id);
        ASSERT_NE(checkpoint, nullptr);
        EXPECT_EQ(require_result(reader.read_chunk(*checkpoint)), payload);

        // Historical tombstones may be replaced, but never a resolution made
        // during the current append, whether it copied or deleted the key.
        for (const bool erase_first : {false, true}) {
            auto writer = require_result(ProjectWriter::append(source));
            require_status(writer.plan_commit());
            require_status(writer.preflight(payload.size()));
            if (erase_first) {
                require_status(writer.erase(checkpoint->key));
            } else {
                require_status(writer.copy_chunk_verbatim(reader, *checkpoint));
            }
            const auto duplicate = writer.copy_chunk_verbatim(reader, *checkpoint);
            ASSERT_FALSE(duplicate);
            EXPECT_EQ(duplicate.error().code(), lfs::ErrorCode::AlreadyExists);
        }
    }

    TEST(ProjectOperations, RestoreSaveWithRetainedThumbnailChunks) {
        TemporaryDirectory temporary;
        const auto source = make_document(temporary.path / "thumbnail-history.licht");
        const auto selected_preview = std::vector<std::byte>{
            std::byte{'p'}, std::byte{'n'}, std::byte{'g'}};
        const auto retained_thumbnail = std::vector<std::byte>{
            std::byte{'o'}, std::byte{'l'}, std::byte{'d'}};
        const auto newer_preview = std::vector<std::byte>{
            std::byte{'n'}, std::byte{'e'}, std::byte{'w'}};
        {
            auto reader = require_result(ProjectReader::open(source));
            auto writer = require_result(ProjectWriter::append(source));
            require_status(writer.plan_commit());
            std::uint64_t planned_bytes = selected_preview.size() + retained_thumbnail.size();
            for (const auto& row : reader.chunks()) {
                if (row.is_live())
                    planned_bytes += row.stored_bytes;
            }
            require_status(writer.preflight(planned_bytes));
            for (const auto& row : reader.chunks()) {
                if (row.is_live())
                    require_status(writer.copy_chunk_verbatim(reader, row));
            }
            require_status(writer.write_chunk(
                ChunkKey{FOURCC_THMB, fixed_uuid(1001)}, retained_thumbnail));
            require_status(writer.set_preview(selected_preview));
            require_status(writer.commit());
        }
        static_cast<void>(require_result(set_project_preview(source, newer_preview)));

        auto historical_reader = require_result(ProjectReader::open_generation(source, 2));
        ASSERT_TRUE(historical_reader.preview().has_value());
        EXPECT_EQ(require_result(historical_reader.read_preview()), selected_preview);

        const auto restored_path = temporary.path / "restored-thumbnail-history.licht";
        static_cast<void>(require_result(restore_save(source, 2, restored_path)));
        auto restored_reader = require_result(ProjectReader::open(restored_path));
        EXPECT_EQ(require_result(restored_reader.read_preview()), selected_preview);
        EXPECT_EQ(std::ranges::count_if(restored_reader.chunks(), [](const auto& row) {
                      return row.is_live() && row.key.fourcc == FOURCC_THMB;
                  }),
                  2);

        const auto damaged = temporary.path / "damaged-thumbnail-history.licht";
        fs::copy_file(source, damaged);
        flip_byte(damaged, HEAD_SLOT_OFFSETS[0] + 200);
        flip_byte(damaged, HEAD_SLOT_OFFSETS[1] + 200);
        const auto repaired_path = temporary.path / "repaired-thumbnail-history.licht";
        static_cast<void>(require_result(repair_project(damaged, repaired_path)));
        auto repaired = require_result(ProjectReader::open(repaired_path));
        EXPECT_EQ(require_result(repaired.read_preview()), newer_preview);
        EXPECT_EQ(std::ranges::count_if(
                      repaired.chunks(), [](const ChunkInfo& row) {
                          return row.is_live() && row.key.fourcc == FOURCC_THMB;
                      }),
                  2);

        static_cast<void>(require_result(restore_save(source, 2, source)));
        auto source_reader = require_result(ProjectReader::open(source));
        EXPECT_EQ(require_result(source_reader.read_preview()), selected_preview);
        EXPECT_EQ(std::ranges::count_if(source_reader.chunks(), [](const auto& row) {
                      return row.is_live() && row.key.fourcc == FOURCC_THMB;
                  }),
                  2);

        const auto older_destination = temporary.path / "older-preview.licht";
        static_cast<void>(require_result(restore_save(source, 2, older_destination)));
        auto older = require_result(ProjectReader::open(older_destination));
        EXPECT_FALSE(older.preview().has_value());
        const auto* retained = older.find(FOURCC_THMB, fixed_uuid(1001));
        ASSERT_NE(retained, nullptr);
        EXPECT_EQ(require_result(older.read_chunk(*retained)), retained_thumbnail);
        const auto* original = older.find(FOURCC_THMB, fixed_uuid(1000));
        ASSERT_NE(original, nullptr);
        EXPECT_EQ(require_result(older.read_chunk(*original)), selected_preview);
        require_status(older.verify_all());

        const auto ambiguous_repair_source =
            temporary.path / "ambiguous-repair-thumbnail-history.licht";
        fs::copy_file(source, ambiguous_repair_source);
        for (const auto offset : HEAD_SLOT_OFFSETS) {
            write_u64(ambiguous_repair_source, offset + 112, 1);
            flip_byte(ambiguous_repair_source, offset + 200);
        }
        const auto ambiguous_repair_destination =
            temporary.path / "ambiguous-repair-result.licht";
        const auto ambiguous_repair =
            repair_project(ambiguous_repair_source, ambiguous_repair_destination);
        ASSERT_FALSE(ambiguous_repair);
        EXPECT_EQ(ambiguous_repair.error().code(), lfs::ErrorCode::FailedPrecondition);
        EXPECT_EQ(ambiguous_repair.error().user_message(),
                  "The recovered project preview is ambiguous.");
        EXPECT_FALSE(fs::exists(ambiguous_repair_destination));
    }

    TEST(ProjectOperations, RestoreOlderSaveWithoutPublishedPreviewLocator) {
        TemporaryDirectory temporary;
        const std::vector<std::byte> preview{std::byte{'p'}, std::byte{'n'}, std::byte{'g'}};
        for (const bool in_place : {false, true}) {
            const auto source = make_document(temporary.path / (in_place ? "in-place.licht" : "source.licht"));
            static_cast<void>(require_result(set_project_title(source, "Selected save")));
            const auto selected = require_result(set_project_preview(source, preview));
            static_cast<void>(require_result(set_project_title(source, "Newer save")));
            const auto latest = require_result(set_project_title(source, "Latest save"));
            ASSERT_FALSE(require_result(ProjectReader::open_generation(source, selected.generation)).preview());

            const auto destination = in_place ? source : temporary.path / "restored.licht";
            const auto restored = require_result(restore_save(source, selected.generation, destination));
            EXPECT_EQ(restored.title, "Selected save");
            EXPECT_EQ(restored.generation, in_place ? latest.generation + 1 : 1);
            if (in_place)
                EXPECT_EQ(restored.project_uuid, selected.project_uuid);
            auto reader = require_result(ProjectReader::open(destination));
            EXPECT_FALSE(reader.preview());
            const auto* thumbnail = reader.find(FOURCC_THMB, fixed_uuid(1000));
            ASSERT_NE(thumbnail, nullptr);
            EXPECT_EQ(require_result(reader.read_chunk(*thumbnail)), preview);
            require_status(reader.verify_all());

            // A normal save may generate a new thumbnail after restoration.
            const std::vector<std::byte> updated_preview{std::byte{'n'}, std::byte{'e'}, std::byte{'w'}};
            static_cast<void>(require_result(set_project_preview(destination, updated_preview)));
            auto updated = require_result(ProjectReader::open(destination));
            EXPECT_EQ(require_result(updated.read_preview()), updated_preview);
            require_status(updated.verify_all());
        }
    }

    TEST(ProjectOperations, RebindCheckpointKeepsRecoveryCopy) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "resume.licht";
        auto document = require_result(ProjectDocument::create(fixed_uuid(1100), 1'700'000'000'000'000'000));
        const auto first = fixed_uuid(1101);
        const auto second = fixed_uuid(1102);
        require_status(document.set_checkpoint(
            first, require_result(LazyChunkValue::from_owned(checkpoint_payload(10), first))));
        require_status(document.set_checkpoint(
            second, require_result(LazyChunkValue::from_owned(checkpoint_payload(20), second))));
        SceneNodeRecord node;
        node.uuid = fixed_uuid(1110);
        node.type = "splat";
        node.name = "Training model";
        node.payload = PayloadBinding{
            .fourcc = "CKPT",
            .instance_uuid = second,
            .source_kind = "checkpoint"};
        require_status(document.edit_scene_graph().upsert_node(node));
        require_status(document.edit_scene_graph().set_training_model_uuid(node.uuid));
        static_cast<void>(require_result(save_document(document, path, fixed_uuid(1111))));

        const auto before = require_result(inspect_project_card(path));
        const auto card = require_result(rebind_checkpoint(path, first));
        EXPECT_EQ(card.open_state, OpenState::Open);
        const auto backups = require_result(lfs::core::UserPaths::resolve()).backupDir() /
                             "contents" / before.project_uuid.to_string();
        EXPECT_TRUE(fs::is_regular_file(backups / (before.commit_uuid.to_string() + ".licht.bak")));
        const auto details = require_result(inspect_project_details(path));
        ASSERT_TRUE(details.scene_graph.training_node_id.has_value());
        ASSERT_TRUE(details.retained_checkpoints.size() >= 2);
        const auto bound = std::ranges::find_if(
            details.retained_checkpoints,
            [](const auto& checkpoint) { return checkpoint.binds_scene_graph; });
        ASSERT_NE(bound, details.retained_checkpoints.end());
        EXPECT_EQ(bound->instance_uuid, first);
        const auto resumed_again = require_result(rebind_checkpoint(path, second));
        EXPECT_NE(resumed_again.commit_uuid, card.commit_uuid);
        EXPECT_TRUE(fs::is_regular_file(backups / (card.commit_uuid.to_string() + ".licht.bak")));
        EXPECT_EQ(std::ranges::count_if(fs::directory_iterator(temporary.path),
                                        [](const auto& entry) { return entry.path().extension() == ".licht"; }),
                  1);
    }

    TEST(ProjectOperations, CompactPreservesRetainedCheckpointsAndWarns) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "compact.licht";
        auto document = require_result(ProjectDocument::create(fixed_uuid(1200), 1'700'000'000'000'000'000));
        const auto first = fixed_uuid(1201);
        const auto second = fixed_uuid(1202);
        require_status(document.set_checkpoint(
            first, require_result(LazyChunkValue::from_owned(checkpoint_payload(10), first))));
        require_status(document.set_checkpoint(
            second, require_result(LazyChunkValue::from_owned(checkpoint_payload(20), second))));
        static_cast<void>(require_result(save_document(document, path, fixed_uuid(1210))));
        const auto before = require_result(inspect_project_details(path));
        const auto compacted = require_result(compact_project_file(path));
        EXPECT_NE(compacted.diagnostic.find("older save points"), std::string::npos);
        const auto after = require_result(inspect_project_details(path));
        ASSERT_EQ(after.retained_checkpoints.size(), before.retained_checkpoints.size());
        EXPECT_EQ(after.card.commit_kind, CommitKind::Compaction);
        EXPECT_EQ(after.save_history.size(), 1u);
    }

    TEST(ProjectOperations, ReduceSizeDropsOnlyUnboundCheckpoints) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "reduce.licht";
        auto document = require_result(ProjectDocument::create(fixed_uuid(1250),
                                                               1'700'000'000'000'000'000));
        const auto bound_uuid = fixed_uuid(1251);
        const auto old_uuid = fixed_uuid(1252);
        require_status(document.set_checkpoint(
            bound_uuid, require_result(LazyChunkValue::from_owned(
                            checkpoint_payload(20), bound_uuid))));
        require_status(document.set_checkpoint(
            old_uuid, require_result(LazyChunkValue::from_owned(
                          checkpoint_payload(10), old_uuid))));
        const auto node_uuid = fixed_uuid(1253);
        require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = node_uuid,
            .type = "splat",
            .name = "Training model",
            .payload = PayloadBinding{
                .fourcc = "CKPT",
                .instance_uuid = bound_uuid,
                .source_kind = "checkpoint",
            },
        }));
        require_status(document.edit_scene_graph().set_training_model_uuid(node_uuid));
        static_cast<void>(require_result(save_document(document, path, fixed_uuid(1254))));

        const auto plan = require_result(plan_reduce_size(path));
        ASSERT_EQ(plan.retained_checkpoints.size(), 2u);
        EXPECT_TRUE(plan.drop_checkpoints.enabled);
        const auto reduced = require_result(reduce_size(path, true, false));
        EXPECT_EQ(reduced.checkpoints_removed, 1u);
        EXPECT_TRUE(fs::is_regular_file(reduced.recovery_copy));
        const auto details = require_result(inspect_project_details(path));
        ASSERT_EQ(details.retained_checkpoints.size(), 1u);
        EXPECT_TRUE(details.retained_checkpoints.front().binds_scene_graph);
        EXPECT_EQ(details.retained_checkpoints.front().instance_uuid, bound_uuid);
    }

    TEST(ProjectOperations, CleanProjectPreservesCurrentStateAndResumePoint) {
        for (const bool copy : {false, true}) {
            TemporaryDirectory temporary;
            const auto source = temporary.path / "source.licht";
            const auto destination = copy ? temporary.path / "copy.licht" : source;
            auto document = require_result(ProjectDocument::create(fixed_uuid(7000)));
            const auto bound = fixed_uuid(7001);
            const auto old = fixed_uuid(7002);
            const auto node = fixed_uuid(7003);
            require_status(document.set_checkpoint(bound, require_result(LazyChunkValue::from_owned(checkpoint_payload(20), bound))));
            require_status(document.set_checkpoint(old, require_result(LazyChunkValue::from_owned(checkpoint_payload(10), old))));
            require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = node,
                .type = "splat",
                .name = "Current training model",
                .payload = PayloadBinding{.fourcc = "CKPT", .instance_uuid = bound, .source_kind = "checkpoint"},
            }));
            require_status(document.edit_scene_graph().set_training_model_uuid(node));
            static_cast<void>(require_result(save_document(document, source)));
            require_status(document.edit_project().dom().set("title", "Keep this title"));
            static_cast<void>(require_result(save_document(document, source)));
            const auto original = read_file_bytes(source);
            const auto before = require_result(inspect_project_card(source));
            // Existing Compact removes save history but retains old checkpoints.
            const auto control = temporary.path / "compact-only.licht";
            fs::copy_file(source, control);
            static_cast<void>(require_result(compact_project_file(control)));
            EXPECT_EQ(require_result(inspect_project_details(control)).retained_checkpoints.size(), 2u);
            const auto cleaned = require_result(clean_project_file(source, copy ? destination : fs::path{}, before.commit_uuid));
            EXPECT_EQ(cleaned.project_uuid == before.project_uuid, !copy);
            auto reader = require_result(ProjectReader::open(destination));
            require_status(reader.verify_all());
            ASSERT_NE(reader.find(FOURCC_CKPT, bound), nullptr);
            EXPECT_EQ(require_result(reader.read_chunk(*reader.find(FOURCC_CKPT, bound))), checkpoint_payload(20));
            EXPECT_EQ(reader.find(FOURCC_CKPT, old), nullptr);
            const auto details = require_result(inspect_project_details(destination));
            EXPECT_EQ(details.save_history.size(), 1u);
            ASSERT_EQ(details.retained_checkpoints.size(), 1u);
            EXPECT_TRUE(details.retained_checkpoints.front().binds_scene_graph);
            EXPECT_EQ(details.card.title, "Keep this title");
            EXPECT_LT(fs::file_size(destination), original.size());
            if (copy)
                EXPECT_EQ(read_file_bytes(source), original);
            auto reopened = require_result(ProjectDocument::open(destination));
            require_status(reopened.edit_project().dom().set("title", "Still editable"));
            static_cast<void>(require_result(save_document(reopened, destination)));
        }
    }

    TEST(ProjectOperations, CleanedCopyKeepsReferencesToOriginalFolder) {
        TemporaryDirectory temporary;
        fs::create_directories(temporary.path / "original");
        fs::create_directories(temporary.path / "copies");
        const auto source = temporary.path / "original" / "source.licht";
        const auto destination = temporary.path / "copies" / "clean.licht";
        auto document = require_result(ProjectDocument::create(fixed_uuid(7100)));
        ReferenceRecord reference{
            .uuid = fixed_uuid(7101),
            .key = "dataset.root",
            .kind = "dataset",
            .locator = {.preferred = "missing-dataset", .base = LocatorBase::Project},
            .unresolved = true,
        };
        require_status(document.edit_references().upsert(reference));
        static_cast<void>(require_result(save_document(document, source)));
        const auto original = read_file_bytes(source);
        static_cast<void>(require_result(clean_project_file(source, destination)));
        const auto cleaned = require_result(ProjectDocument::open(destination));
        const auto copied = require_result(cleaned.references().find(reference.uuid));
        ASSERT_TRUE(copied);
        EXPECT_EQ(copied->locator.base, LocatorBase::Absolute);
        EXPECT_EQ(copied->locator.preferred, lfs::core::path_to_utf8(source.parent_path() / "missing-dataset"));
        EXPECT_EQ(copied->fingerprint, reference.fingerprint);
        EXPECT_TRUE(copied->unresolved);
        EXPECT_EQ(read_file_bytes(source), original);
    }

    TEST(ProjectOperations, CleanProjectCancellationAndStalePlanLeaveOriginalUnchanged) {
        TemporaryDirectory temporary;
        const auto source = make_document(temporary.path / "source.licht");
        const auto original = read_file_bytes(source);
        const auto stale = clean_project_file(source, {}, fixed_uuid(8888));
        ASSERT_FALSE(stale);
        EXPECT_EQ(stale.error().code(), lfs::ErrorCode::FailedPrecondition);
        for (const bool copy : {false, true}) {
            bool copying = false;
            const auto destination = copy ? temporary.path / "copy.licht" : fs::path{};
            const auto canceled = clean_project_file(source, destination, {}, [&](float, const std::string&) { copying = true; }, [&] { return copying; });
            ASSERT_FALSE(canceled);
            EXPECT_EQ(canceled.error().code(), lfs::ErrorCode::Cancelled);
            EXPECT_EQ(read_file_bytes(source), original);
            if (copy)
                EXPECT_FALSE(fs::exists(destination));
        }
        const auto collision = temporary.path / "exists.licht";
        fs::copy_file(source, collision);
        EXPECT_FALSE(clean_project_file(source, collision));
        EXPECT_EQ(read_file_bytes(collision), original);
        EXPECT_EQ(read_file_bytes(source), original);
    }

    TEST(ProjectOperations, ExportVisibleWriterFixtureAndRejectTruncatedRepair) {
#ifndef LFS_FORMAT_TEST_TARGET
        TemporaryDirectory temporary;
        const auto path = temporary.path / "export.licht";
        auto document = require_result(ProjectDocument::create(fixed_uuid(1260),
                                                               1'700'000'000'000'000'000));
        const auto node_uuid = fixed_uuid(1261);
        require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = node_uuid,
            .type = "splat",
            .name = "Visible splat",
            .payload = PayloadBinding{
                .fourcc = "SPLT",
                .instance_uuid = node_uuid,
                .source_kind = "ply",
            },
        }));
        auto splat = require_result(SplatChapterPayload::capture(
            *make_splat(4), SplatSourceKind::ImportedPly, false));
        require_status(document.set_splat(node_uuid, std::move(splat)));
        require_status(document.edit_project().upsert_embed_decision(EmbedDecision{
            .uuid = node_uuid,
            .node_uuid = node_uuid,
            .payload_fourcc = "SPLT",
            .decision = "embedded",
            .reason = "export fixture",
        }));
        require_status(document.edit_project().upsert_embedded_payload_provenance(EmbeddedPayloadProvenance{
            .uuid = node_uuid,
            .node_uuid = node_uuid,
            .fourcc = "SPLT",
            .import_locator = {.preferred = "assets/visible.ply", .base = LocatorBase::Project},
            .import_fingerprint = fingerprint(63),
        }));
        static_cast<void>(require_result(save_document(document, path, fixed_uuid(1262))));

        const auto output = temporary.path / "visible.sog";
        const auto exported = require_result(export_project_as(
            path, ProjectExportFormat::Sog, output));
        EXPECT_EQ(exported.gaussian_count, 4u);
        EXPECT_TRUE(fs::is_regular_file(output));
        EXPECT_GT(exported.bytes_written, 0u);
#else
        GTEST_SKIP() << "Export requires the full I/O test composition";
#endif

#ifndef LFS_FORMAT_TEST_TARGET
        const char* fixture_root = std::getenv("LFS_PROJECT_INSPECT_FIXTURES");
        if (!fixture_root) {
            GTEST_SKIP() << "LFS_PROJECT_INSPECT_FIXTURES is not set";
        }
        const auto truncated = fs::path(fixture_root) / "truncated_tail.licht";
        if (!fs::is_regular_file(truncated)) {
            GTEST_SKIP() << "truncated_tail.licht fixture is unavailable";
        }
        const auto repaired = temporary.path / "repaired.licht";
        const auto result = repair_project(truncated, repaired);
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_FALSE(fs::exists(repaired));
#endif
    }

    TEST(ProjectOperations, CoversCopiedInspectFixtures) {
        const char* fixture_root = std::getenv("LFS_PROJECT_INSPECT_FIXTURES");
        if (!fixture_root) {
            GTEST_SKIP() << "LFS_PROJECT_INSPECT_FIXTURES is not set";
        }
        const auto root = fs::path(fixture_root);
        constexpr std::array names{
            "blank_heads.licht", "both_heads_crc.licht", "corrupt_head_crc.licht",
            "heads_only.licht", "missing_preview.licht", "newer_reader_version.licht",
            "role_sidecar.licht", "truncated_tail.licht", "user_gen1.licht"};
        TemporaryDirectory temporary;
        for (const auto name : names) {
            const auto path = root / name;
            ASSERT_TRUE(fs::is_regular_file(path)) << path;
            const auto card = require_result(inspect_project_card(path));
            EXPECT_FALSE(card.path.empty()) << name;
        }
        const auto truncated = root / "truncated_tail.licht";
        const auto destination = temporary.path / "truncated-repaired.licht";
        const auto repaired = repair_project(truncated, destination);
        ASSERT_FALSE(repaired);
        EXPECT_EQ(repaired.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_FALSE(fs::exists(destination));
    }

    TEST(ProjectOperations, VerifyCanBeCanceledAndPreviewLicenseTitleAreExplicitSaves) {
        TemporaryDirectory temporary;
        const auto path = make_document(temporary.path / "metadata.licht");
        auto canceled = require_result(verify_project_file(
            path, {}, [] { return true; }));
        EXPECT_EQ(canceled.status, ProjectVerificationStatus::Canceled);
        auto verified = require_result(verify_project_file(path));
        EXPECT_EQ(verified.status, ProjectVerificationStatus::Verified);
        const std::vector<std::byte> preview{std::byte{'p'}, std::byte{'n'}, std::byte{'g'}};
        static_cast<void>(require_result(set_project_preview(path, preview)));
        static_cast<void>(require_result(set_project_license(path, "CC-BY-4.0", "Notice")));
        auto titled = require_result(set_project_title(path, "A useful title"));
        ASSERT_TRUE(titled.title.has_value());
        EXPECT_EQ(*titled.title, "A useful title");
        auto details = require_result(inspect_project_details(path));
        ASSERT_TRUE(details.license.has_value());
        EXPECT_EQ(details.license->identifier, "CC-BY-4.0");
        static_cast<void>(require_result(clear_project_license(path)));
        details = require_result(inspect_project_details(path));
        EXPECT_FALSE(details.license.has_value());
    }

    TEST(ProjectOperations, MutationsUseTheClosedFileWriterLockMessage) {
        TemporaryDirectory temporary;
        const auto path = make_document(temporary.path / "locked.licht");
        auto lease = require_result(WriterLockLease::acquire(path));
        const auto result = set_project_title(path, "blocked");
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::Unavailable);
        EXPECT_EQ(result.error().user_message(),
                  "The project is open for writing in another LichtFeld Studio");
    }

    TEST(ProjectOperations, ClosedFilePreviewWriteDoesNotIncludeUnsavedLiveEdits) {
        TemporaryDirectory temporary;
        const auto path = make_document(temporary.path / "stale-preview.licht");
        auto live = require_result(ProjectDocument::open(path));
        require_status(live.edit_project().dom().set("marker", "unsaved"));
        const std::vector<std::byte> preview{
            std::byte{'p'}, std::byte{'n'}, std::byte{'g'}};
        static_cast<void>(require_result(set_project_preview(path, preview)));
        auto disk = require_result(ProjectDocument::open(path));
        const auto marker = disk.project().dom().get<std::string>("marker");
        EXPECT_TRUE(!marker.has_value() || *marker != "unsaved");
        EXPECT_EQ(
            require_result(require_result(ProjectReader::open(path)).read_preview()),
            preview);
        EXPECT_EQ(live.project().dom().get<std::string>("marker"),
                  std::optional<std::string>{"unsaved"});
    }

    TEST(ProjectOperations, LiveDocumentThumbnailOnlyWritePreservesDirtyChapters) {
        TemporaryDirectory temporary;
        const auto path = make_document(temporary.path / "thumb-only.licht");
        auto live = require_result(ProjectDocument::open(path));
        require_status(live.edit_project().dom().set("marker", "unsaved"));
        ASSERT_TRUE(live.dirty());
        const std::vector<std::byte> preview{
            std::byte{'p'}, std::byte{'n'}, std::byte{'g'}};
        ProjectDocumentSaveOptions options;
        options.index_compression = IndexCompression::StoredForDeterministicTests;
        options.disk_reserve_bytes = 0;
        options.regenerate_dataset_preview = false;
        static_cast<void>(require_result(live.save_preview(preview, options)));
        EXPECT_TRUE(live.dirty());
        EXPECT_EQ(live.project().dom().get<std::string>("marker"),
                  std::optional<std::string>{"unsaved"});
        auto disk = require_result(ProjectDocument::open(path));
        const auto disk_marker = disk.project().dom().get<std::string>("marker");
        EXPECT_TRUE(!disk_marker.has_value() || *disk_marker != "unsaved");
        EXPECT_EQ(
            require_result(require_result(ProjectReader::open(path)).read_preview()),
            preview);
        static_cast<void>(require_result(live.save(path, options)));
        auto saved = require_result(ProjectDocument::open(path));
        const auto saved_marker = saved.project().dom().get<std::string>("marker");
        ASSERT_TRUE(saved_marker.has_value());
        EXPECT_EQ(*saved_marker, "unsaved");
        EXPECT_EQ(
            require_result(require_result(ProjectReader::open(path)).read_preview()),
            preview);
    }

    TEST(ProjectOperations, ThumbnailPreservesUnsavedLazyPayloadsAndRemovals) {
        TemporaryDirectory temporary;
        const auto path = make_document(temporary.path / "thumb-payloads.licht");
        auto live = require_result(ProjectDocument::open(path));
        const auto removed = fixed_uuid(6101);
        const auto changed = fixed_uuid(6102);
        const auto added = fixed_uuid(6103);
        const auto old_payload = checkpoint_payload(1);
        const auto new_payload = checkpoint_payload(2);
        for (const auto id : {removed, changed}) {
            require_status(live.set_checkpoint(id, require_result(LazyChunkValue::from_owned(old_payload, id))));
        }
        static_cast<void>(require_result(save_document(live, path)));
        ASSERT_TRUE(live.remove_checkpoint(removed));
        for (const auto id : {changed, added}) {
            require_status(live.set_checkpoint(id, require_result(LazyChunkValue::from_owned(new_payload, id))));
        }
        const std::vector<std::byte> preview{std::byte{'p'}, std::byte{'n'}, std::byte{'g'}};
        static_cast<void>(require_result(live.save_preview(preview)));
        ASSERT_TRUE(live.dirty());
        EXPECT_EQ(live.find_checkpoint(removed), nullptr);
        ASSERT_NE(live.find_checkpoint(added), nullptr);
        auto disk = require_result(ProjectReader::open(path));
        ASSERT_NE(disk.find(FOURCC_CKPT, removed), nullptr);
        EXPECT_EQ(disk.find(FOURCC_CKPT, removed)->row_kind, RowKind::Live);
        EXPECT_EQ(require_result(disk.read_chunk(*disk.find(FOURCC_CKPT, changed))), old_payload);
        EXPECT_EQ(disk.find(FOURCC_CKPT, added), nullptr);
        static_cast<void>(require_result(save_document(live, path)));
        auto saved = require_result(ProjectReader::open(path));
        EXPECT_EQ(saved.find(FOURCC_CKPT, removed)->row_kind, RowKind::Tombstone);
        for (const auto id : {changed, added}) {
            ASSERT_NE(saved.find(FOURCC_CKPT, id), nullptr);
            EXPECT_EQ(require_result(saved.read_chunk(*saved.find(FOURCC_CKPT, id))), new_payload);
        }
        EXPECT_EQ(require_result(saved.read_preview()), preview);
    }

    TEST(ProjectOperations, LiveDocumentPreviewSaveKeepsUnsavedEdits) {
        TemporaryDirectory temporary;
        const auto path = make_document(temporary.path / "live-preview.licht");
        auto live = require_result(ProjectDocument::open(path));
        require_status(live.edit_project().dom().set("marker", "unsaved"));
        const std::vector<std::byte> preview{
            std::byte{'p'}, std::byte{'n'}, std::byte{'g'}};
        ProjectDocumentSaveOptions options;
        options.index_compression = IndexCompression::StoredForDeterministicTests;
        options.disk_reserve_bytes = 0;
        options.preview_png = preview;
        options.regenerate_dataset_preview = false;
        static_cast<void>(require_result(live.save(path, options)));
        auto disk = require_result(ProjectDocument::open(path));
        const auto marker = disk.project().dom().get<std::string>("marker");
        ASSERT_TRUE(marker.has_value());
        EXPECT_EQ(*marker, "unsaved");
        EXPECT_EQ(
            require_result(require_result(ProjectReader::open(path)).read_preview()),
            preview);
    }

    TEST(ProjectOperations, SaveAndCompactionNormalizeLegacyEnvironmentModeTwo) {
        TemporaryDirectory temporary;
        const auto write_legacy_mode_two = [&](const std::filesystem::path& path) {
            make_document(path);
            auto doc = require_result(ProjectDocument::open(path));
            auto legacy_view = doc.view();
            require_status(legacy_view.dom().set("render_settings.environment_mode", 2));
            auto reader = require_result(ProjectReader::open(path));
            const auto* view_row = reader.find(FOURCC_VIEW, reader.superblock().project_uuid);
            ASSERT_NE(view_row, nullptr);
            auto writer = require_result(ProjectWriter::append(path));
            CommitOptions commit;
            commit.kind = CommitKind::Explicit;
            commit.commit_uuid = lfs::core::generate_uuid_v4();
            commit.snapshot_uuid = lfs::core::generate_uuid_v4();
            commit.wallclock_unix_ns = 1'700'000'000'000'000'000ULL;
            const auto view_bytes = legacy_view.to_bytes();
            require_status(writer.plan_commit(commit));
            require_status(writer.preflight(view_bytes.size()));
            for (const auto& row : reader.chunks()) {
                if (row.is_live() && row.key != view_row->key)
                    require_status(writer.reuse_if_clean(require_result(reader.make_clean_proof(row, 1)), 1));
            }
            require_status(writer.write_chunk(view_row->key, view_bytes,
                                              ChunkWriteOptions{.chunk_version = view_row->chunk_version,
                                                                .compression = view_row->compression}));
            require_status(writer.commit());
            auto verify = require_result(ProjectDocument::open(path));
            ASSERT_EQ(verify.view().dom().get<int>("render_settings.environment_mode"), 2);
            ASSERT_FALSE(verify.view().dom().get<bool>("render_settings.environment_mode_skysphere").has_value());
        };
        const auto expect_normalized = [](const std::filesystem::path& path) {
            auto doc = require_result(ProjectDocument::open(path));
            EXPECT_EQ(doc.view().dom().get<int>("render_settings.environment_mode"), 0);
            EXPECT_EQ(doc.view().dom().get<bool>("render_settings.environment_mode_skysphere"), true);
        };

        // 1. ProjectDocument::save normalizes legacy mode 2 directly.
        const auto direct_save = temporary.path / "direct-save.licht";
        {
            auto doc = require_result(ProjectDocument::create(lfs::core::generate_uuid_v4()));
            require_status(doc.edit_view().dom().set("render_settings.environment_mode", 2));
            static_cast<void>(require_result(save_document(doc, direct_save)));
            expect_normalized(direct_save);
        }

        // 2. Clean copy normalizes legacy mode 2.
        const auto legacy_copy_src = temporary.path / "legacy-copy-src.licht";
        const auto legacy_copy_dst = temporary.path / "legacy-copy-dst.licht";
        write_legacy_mode_two(legacy_copy_src);
        static_cast<void>(require_result(clean_project_file(legacy_copy_src, legacy_copy_dst)));
        expect_normalized(legacy_copy_dst);

        // 3. Title-only closed-project edit normalizes legacy mode 2.
        const auto legacy_title = temporary.path / "legacy-title.licht";
        write_legacy_mode_two(legacy_title);
        static_cast<void>(require_result(set_project_title(legacy_title, "Normalized Title")));
        expect_normalized(legacy_title);

        // 4. In-place cleanup and direct compaction normalize legacy mode 2.
        const auto legacy_inplace = temporary.path / "legacy-inplace.licht";
        write_legacy_mode_two(legacy_inplace);
        static_cast<void>(require_result(clean_project_file(legacy_inplace)));
        expect_normalized(legacy_inplace);

        const auto legacy_compact_src = temporary.path / "legacy-compact-src.licht";
        const auto legacy_compact_dst = temporary.path / "legacy-compact-dst.licht";
        write_legacy_mode_two(legacy_compact_src);
        require_status(ProjectWriter::compact_to(legacy_compact_src, legacy_compact_dst));
        expect_normalized(legacy_compact_dst);

        // 5. UTF-8 BOM prefixed VIEW mode 2 still normalizes on compaction.
        const auto legacy_bom_src = temporary.path / "legacy-bom-src.licht";
        const auto legacy_bom_dst = temporary.path / "legacy-bom-dst.licht";
        {
            make_document(legacy_bom_src);
            auto doc = require_result(ProjectDocument::open(legacy_bom_src));
            auto legacy_view = doc.view();
            require_status(legacy_view.dom().set("render_settings.environment_mode", 2));
            auto reader = require_result(ProjectReader::open(legacy_bom_src));
            const auto* view_row = reader.find(FOURCC_VIEW, reader.superblock().project_uuid);
            ASSERT_NE(view_row, nullptr);
            auto raw_bytes = legacy_view.to_bytes();
            std::vector<std::byte> bom_bytes = {std::byte{0xEF}, std::byte{0xBB}, std::byte{0xBF}};
            bom_bytes.insert(bom_bytes.end(), raw_bytes.begin(), raw_bytes.end());
            auto writer = require_result(ProjectWriter::append(legacy_bom_src));
            CommitOptions commit;
            commit.kind = CommitKind::Explicit;
            commit.commit_uuid = lfs::core::generate_uuid_v4();
            commit.snapshot_uuid = lfs::core::generate_uuid_v4();
            commit.wallclock_unix_ns = 1'700'000'000'000'000'000ULL;
            require_status(writer.plan_commit(commit));
            require_status(writer.preflight(bom_bytes.size()));
            for (const auto& row : reader.chunks()) {
                if (row.is_live() && row.key != view_row->key)
                    require_status(writer.reuse_if_clean(require_result(reader.make_clean_proof(row, 1)), 1));
            }
            require_status(writer.write_chunk(view_row->key, bom_bytes,
                                              ChunkWriteOptions{.chunk_version = view_row->chunk_version,
                                                                .compression = view_row->compression}));
            require_status(writer.commit());
        }
        require_status(ProjectWriter::compact_to(legacy_bom_src, legacy_bom_dst));
        expect_normalized(legacy_bom_dst);

        // 6. restore_save normalizes historical mode 2 even after a newer non-mode-2 head is saved.
        const auto legacy_restore_src = temporary.path / "legacy-restore-src.licht";
        const auto legacy_restore_dst = temporary.path / "legacy-restore-dst.licht";
        write_legacy_mode_two(legacy_restore_src);
        const auto historical_gen = require_result(ProjectReader::open(legacy_restore_src)).commit().generation;
        {
            auto head_doc = require_result(ProjectDocument::open(legacy_restore_src));
            require_status(head_doc.edit_view().dom().set("render_settings.environment_mode", 0));
            require_status(head_doc.edit_view().dom().set("render_settings.environment_mode_skysphere", false));
            static_cast<void>(require_result(save_document(head_doc, legacy_restore_src)));
            auto head_check = require_result(ProjectDocument::open(legacy_restore_src));
            ASSERT_EQ(head_check.view().dom().get<bool>("render_settings.environment_mode_skysphere"), false);
        }
        static_cast<void>(require_result(restore_save(legacy_restore_src, historical_gen, legacy_restore_dst)));
        expect_normalized(legacy_restore_dst);
        static_cast<void>(require_result(restore_save(legacy_restore_src, historical_gen, legacy_restore_src)));
        expect_normalized(legacy_restore_src);

        // 7. save_preview normalizes persisted legacy mode 2 without flushing unsaved live VIEW edits.
        const auto legacy_preview = temporary.path / "legacy-preview.licht";
        write_legacy_mode_two(legacy_preview);
        {
            auto doc = require_result(ProjectDocument::open(legacy_preview));
            require_status(doc.edit_view().dom().set("render_settings.environment_mode", 1));
            require_status(doc.edit_view().dom().set("render_settings.environment_mode_skysphere", false));
            const std::vector<std::byte> png = {
                std::byte{0x89},
                std::byte{'P'},
                std::byte{'N'},
                std::byte{'G'},
                std::byte{0x0D},
                std::byte{0x0A},
                std::byte{0x1A},
                std::byte{0x0A},
            };
            static_cast<void>(require_result(doc.save_preview(png)));
            // Unsaved live edit stays intact in memory while disk is normalized from persisted mode 2.
            EXPECT_EQ(doc.view().dom().get<int>("render_settings.environment_mode"), 1);
            expect_normalized(legacy_preview);
        }

        // 8. Future VIEW JSON schema versions are preserved byte-for-byte verbatim on compaction.
        const auto future_schema_src = temporary.path / "future-schema-src.licht";
        const auto future_schema_dst = temporary.path / "future-schema-dst.licht";
        std::vector<std::byte> future_bytes;
        {
            make_document(future_schema_src);
            auto reader = require_result(ProjectReader::open(future_schema_src));
            const auto* view_row = reader.find(FOURCC_VIEW, reader.superblock().project_uuid);
            ASSERT_NE(view_row, nullptr);
            auto future_dom = require_result(lfs::io::JsonChapterDom::parse(
                R"({"version":2,"render_settings":{"environment_mode":2}})"));
            future_bytes = future_dom.to_bytes();
            auto writer = require_result(ProjectWriter::append(future_schema_src));
            CommitOptions commit;
            commit.kind = CommitKind::Explicit;
            commit.commit_uuid = lfs::core::generate_uuid_v4();
            commit.snapshot_uuid = lfs::core::generate_uuid_v4();
            commit.wallclock_unix_ns = 1'700'000'000'000'000'000ULL;
            require_status(writer.plan_commit(commit));
            require_status(writer.preflight(future_bytes.size()));
            for (const auto& row : reader.chunks()) {
                if (row.is_live() && row.key != view_row->key)
                    require_status(writer.reuse_if_clean(require_result(reader.make_clean_proof(row, 1)), 1));
            }
            require_status(writer.write_chunk(view_row->key, future_bytes,
                                              ChunkWriteOptions{.chunk_version = view_row->chunk_version,
                                                                .compression = view_row->compression}));
            require_status(writer.commit());
        }
        require_status(ProjectWriter::compact_to(future_schema_src, future_schema_dst));
        {
            auto compacted = require_result(ProjectReader::open(future_schema_dst));
            const auto* view_row = compacted.find(FOURCC_VIEW, compacted.superblock().project_uuid);
            ASSERT_NE(view_row, nullptr);
            auto raw = require_result(compacted.read_chunk(*view_row));
            EXPECT_EQ(raw, future_bytes);
            auto dom = require_result(lfs::io::JsonChapterDom::from_bytes(raw));
            EXPECT_EQ(dom.get<int>("version"), 2);
            EXPECT_EQ(dom.get<int>("render_settings.environment_mode"), 2);
            EXPECT_FALSE(dom.get<bool>("render_settings.environment_mode_skysphere").has_value());
        }

        // 9. repair_project normalizes legacy mode 2 when recovering damaged head slots.
        const auto legacy_repair_src = temporary.path / "legacy-repair-src.licht";
        const auto legacy_repair_dst = temporary.path / "legacy-repair-dst.licht";
        write_legacy_mode_two(legacy_repair_src);
        flip_byte(legacy_repair_src, HEAD_SLOT_OFFSETS[0] + 200);
        flip_byte(legacy_repair_src, HEAD_SLOT_OFFSETS[1] + 200);
        static_cast<void>(require_result(repair_project(legacy_repair_src, legacy_repair_dst)));
        expect_normalized(legacy_repair_dst);
    }

    TEST(ProjectOperations, EmbeddedSplatRoundTripPreservesAntialiased) {
#ifndef LFS_FORMAT_TEST_TARGET
        // 1. Raw LFSPLT2 payload encodes antialiased in header bytes 28..31 without changing version/reserved.
        for (const bool mip : {false, true}) {
            auto model = make_splat(4);
            model->set_antialiased(mip);
            auto payload = require_result(SplatChapterPayload::capture(
                *model, SplatSourceKind::ImportedPly, false));
            const auto bytes = payload.bytes();
            ASSERT_GE(bytes.size(), 40u);
            EXPECT_EQ(std::to_integer<std::uint8_t>(bytes[8]), 2u);
            EXPECT_EQ(std::to_integer<std::uint8_t>(bytes[9]), 0u);
            EXPECT_EQ(std::to_integer<std::uint8_t>(bytes[10]), 0u);
            EXPECT_EQ(std::to_integer<std::uint8_t>(bytes[11]), 0u);
            EXPECT_EQ(std::to_integer<std::uint8_t>(bytes[28]), mip ? 1u : 0u);

            auto hydrated = require_result(payload.hydrate());
            EXPECT_EQ(hydrated->is_antialiased(), mip);

            std::string raw(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            std::istringstream stream(raw, std::ios::binary);
            auto streamed = require_result(SplatChapterPayload::hydrate_lfsp_stream(stream, bytes.size()));
            EXPECT_EQ(streamed.splat->is_antialiased(), mip);
        }

        // 2. Tagged mip PLY -> embedded .licht project -> reopen & hydrate -> export PLY keeps SplatRenderMode: mip.
        TemporaryDirectory temporary;
        for (const bool mip : {true, false}) {
            auto model = make_splat(8);
            model->set_antialiased(mip);
            const auto suffix = mip ? "mip" : "default";
            const auto input_ply = temporary.path / std::format("in_{}.ply", suffix);
            const auto project_path = temporary.path / std::format("proj_{}.licht", suffix);
            const auto output_ply = temporary.path / std::format("out_{}.ply", suffix);

            const auto saved_in = lfs::io::save_ply(*model, {.output_path = input_ply, .binary = true});
            ASSERT_TRUE(saved_in.has_value()) << saved_in.error().format();

            require_status(create_splat_project(input_ply, project_path, true, true));

            auto reopened = require_result(ProjectDocument::open(project_path));
            lfs::core::Scene scene;
            static_cast<void>(require_result(reopened.hydrate(scene)));
            ASSERT_NE(scene.getCombinedModel(), nullptr);
            EXPECT_EQ(scene.getCombinedModel()->is_antialiased(), mip);

            const auto exported = require_result(export_project_as(
                project_path, ProjectExportFormat::Ply, output_ply));
            EXPECT_EQ(exported.gaussian_count, 8u);
            const auto reloaded = lfs::io::load_ply(output_ply);
            ASSERT_TRUE(reloaded.has_value()) << reloaded.error().detail();
            EXPECT_EQ(reloaded->value.is_antialiased(), mip);
        }
#else
        GTEST_SKIP() << "Embedded splat round-trip requires the full I/O test composition";
#endif
    }

} // namespace
