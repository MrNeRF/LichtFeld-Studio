/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "core/checkpoint_format.hpp"
#include "core/collision.hpp"
#include "core/error.hpp"
#include "core/export.hpp"
#include "io/geometry_payload.hpp"
#include "io/project_chapters.hpp"
#include "io/project_container.hpp"
#include "io/scene_chapter_adapter.hpp"
#include "io/selection_chapter.hpp"
#include "io/session_chapters.hpp"
#include "io/splat_chapter.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace lfs::io::project {

    // Compare without overflowing when a project contains very large payloads.
    [[nodiscard]] constexpr bool checkpoint_rewrite_required(
        std::uint64_t dead_bytes, std::uint64_t superseded_bytes,
        std::uint64_t resulting_live_bytes) noexcept {
        const auto threshold = resulting_live_bytes / 2 + resulting_live_bytes % 2;
        return dead_bytes >= threshold || superseded_bytes >= threshold - dead_bytes;
    }

    // A binary chapter whose clean source range is also its lazy hydration
    // handle. Reading a clean value never marks it dirty; saving that same
    // value reuses its CleanProof byte-for-byte. An owned value retains the
    // producer's immutable storage and is streamed without a second
    // checkpoint-sized allocation.
    class LFS_IO_API LazyChunkValue {
    public:
        using StreamVisitor =
            std::function<lfs::Result<void>(std::istream&, std::uint64_t)>;

        LazyChunkValue(LazyChunkValue&&) noexcept;
        LazyChunkValue& operator=(LazyChunkValue&&) noexcept;
        LazyChunkValue(const LazyChunkValue&) = delete;
        LazyChunkValue& operator=(const LazyChunkValue&) = delete;
        ~LazyChunkValue();

        [[nodiscard]] static lfs::Result<LazyChunkValue>
        from_owned(std::shared_ptr<const std::vector<std::byte>> bytes,
                   const lfs::core::Uuid& snapshot_uuid);
        [[nodiscard]] static lfs::Result<LazyChunkValue>
        from_owned(std::vector<std::byte> bytes,
                   const lfs::core::Uuid& snapshot_uuid);
        // Retain immutable contiguous storage supplied by a producer without
        // copying it into a vector. The span must belong to owner and remain
        // unchanged throughout the value's lifetime, including share().
        [[nodiscard]] static lfs::Result<LazyChunkValue>
        from_owned(std::shared_ptr<const void> owner,
                   std::span<const std::byte> bytes,
                   const lfs::core::Uuid& snapshot_uuid);
        // Compresses a CKPT payload once, consuming it: each segment is freed
        // as soon as its records are compressed. The value then holds only
        // the stored bytes; reads beyond the header decode them.
        [[nodiscard]] static lfs::Result<LazyChunkValue>
        from_owned_checkpoint(SegmentedPayload bytes,
                              const lfs::core::Uuid& snapshot_uuid);
        // Independent owner of the same file-backed or owned bytes. Safe to
        // retain after the source ProjectDocument is closed or replaced.
        [[nodiscard]] lfs::Result<LazyChunkValue> share() const;

        [[nodiscard]] std::uint64_t size() const noexcept;
        [[nodiscard]] const lfs::core::Uuid& snapshot_uuid() const noexcept;
        [[nodiscard]] bool is_clean_reference() const noexcept;
        // Test-only: forget the CleanProof while keeping the file-backed
        // source so save() cannot reuse the row and must copy stored bytes.
        void drop_clean_proof_for_testing() noexcept;

        [[nodiscard]] lfs::Result<void>
        read_at(std::uint64_t offset, std::span<std::byte> destination) const;
        [[nodiscard]] lfs::Result<void>
        visit_stream(const StreamVisitor& visitor) const;
        [[nodiscard]] lfs::Result<void>
        visit_materialized(const StreamVisitor& visitor,
                           MaterializeRetirementSink* retirement = nullptr) const;
        [[nodiscard]] lfs::Result<void>
        peek_prefix(std::span<std::byte> destination) const;

    private:
        friend class ProjectDocument;
        struct Impl;
        explicit LazyChunkValue(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

    struct ProjectDocumentOpenOptions {
        ReaderOptions reader = {};
        GeometryDecodeOptions geometry = {};
        // Decode the KB-scale shell chapters only. Embedded scene payloads
        // remain clean source spans until stage_hydration() consumes them.
        bool defer_geometry_payloads = false;
        // Skip Impl::validate after the chapter scan. Hydration re-opens a
        // path the shell already validated; identity is checked by the caller.
        bool skip_validation = false;
        // Optional validated source: retain its file handle, path and exact commit. Borrowed only during open().
        const ProjectReader* retained_source = nullptr;
    };

    struct ProjectDocumentSaveOptions {
        CommitOptions commit;
        lfs::core::Uuid file_uuid;
        // A titled-project Save As uses a new catalog identity. Leave null
        // for ordinary saves, recovery publication, and first save.
        lfs::core::Uuid save_as_project_uuid = {};
        std::optional<WriterLockLease> save_as_source_lock_lease = std::nullopt;
        std::vector<lfs::core::Uuid> save_as_excluded_checkpoints = {};
        std::function<void(float, const std::string&)> save_as_progress = {};
        std::function<bool()> save_as_cancel = {};
        IndexCompression index_compression = IndexCompression::Zstd;
        std::uint64_t disk_reserve_bytes = 64ull * 1024 * 1024;
        // First-save replacement requires explicit caller authorization
        // (file-dialog Save As, or New Project overwrite consent).
        bool allow_existing_destination_replacement = false;
        // Explicit callers may replace THMB. An empty span means carry the
        // current preview forward; automatic preview generation only fills a
        // missing THMB.
        std::span<const std::byte> preview_png;
        bool remove_preview = false;
        // Save As may omit run metrics from the destination while preserving
        // the open source document if publication fails.
        bool omit_metrics = false;
        // When enabled, an ordinary explicit save creates a dataset preview
        // only when the opened source has no THMB.
        bool regenerate_dataset_preview = true;
        // Optional deterministic seam for Save As's internal compaction
        // generation. Normal callers leave these unset.
        lfs::core::Uuid save_as_compaction_commit_uuid = {};
        std::uint64_t save_as_creation_time_unix_ns = 0;
        // Recovery merge writers reuse the original master's retained lock.
        std::optional<WriterLockLease> writer_lock_lease =
            std::nullopt;
        // Terminal training writes wait out a transient in-process lock
        // holder instead of dropping the generation.
        std::chrono::milliseconds writer_lock_wait{0};
        // Untitled crash-protection writes a complete master without binding
        // the live document to that app-private path.
        bool leave_unbound = false;
        // A captured checkpoint carries the preference at its training safe point.
        // Other callers use the active PRMS preference.
        std::optional<bool> keep_all_checkpoints = std::nullopt;
        CommitBoundaryObserver boundary_observer = {};
    };

    // Inspect a first-save destination without creating, truncating, or
    // unlinking it. Unauthorized collisions return AlreadyExists. Authorized
    // replacement still refuses unreadable or writer-incompatible files so
    // the previous bytes stay in place.
    [[nodiscard]] LFS_IO_API lfs::Result<void>
    preflight_first_save_destination(
        const std::filesystem::path& path,
        bool allow_existing_destination_replacement);

    [[nodiscard]] LFS_IO_API lfs::Result<std::vector<std::byte>>
    dataset_preview_png(const std::filesystem::path& first_image,
                        int max_size = 512);

    [[nodiscard]] LFS_IO_API std::optional<std::filesystem::path>
    first_dataset_image(const lfs::core::param::DatasetConfig& dataset);

    [[nodiscard]] LFS_IO_API std::optional<std::filesystem::path>
    first_dataset_image(const ProjectChapter& project,
                        const ReferencesChapter& references,
                        const ParametersChapter& parameters,
                        const std::filesystem::path& project_root = {});

    struct ProjectDocumentAutosaveOptions {
        lfs::core::Uuid file_uuid;
        lfs::core::Uuid base_explicit_commit_uuid;
        std::uint64_t autosave_sequence = 0;
        lfs::core::Uuid snapshot_uuid;
        // Optional deterministic release-fixture seam. Production callers
        // leave these unset and receive a generated identity/current time.
        lfs::core::Uuid commit_uuid = {};
        std::uint64_t wallclock_unix_ns = 0;
        IndexCompression index_compression = IndexCompression::Zstd;
        std::uint64_t disk_reserve_bytes = 64ull * 1024 * 1024;
        std::optional<WriterLockLease> writer_lock_lease =
            std::nullopt;
        // Recovered sessions keep their materialized document on a staging
        // path while autosaves remain bound to the original master.
        std::optional<std::filesystem::path> recovery_base_path;
        CommitBoundaryObserver boundary_observer;
    };

    struct ProjectDocumentPayloadState {
        Fourcc fourcc;
        lfs::core::Uuid instance_uuid;
        bool loaded = true;
    };

    enum class ProjectDocumentDegradedState : std::uint8_t {
        MissingActiveCamera = 1,
        MissingPlySequenceNode = 2,
    };

    struct ProjectDocumentSaveReport {
        std::uint64_t generation = 0;
        lfs::core::Uuid commit_uuid;
        lfs::core::Uuid snapshot_uuid;
        std::uint64_t rewritten_chunks = 0;
        std::uint64_t reused_chunks = 0;
        std::uint64_t opaque_chunks_carried = 0;
        std::uint64_t erased_chunks = 0;
        bool rewrote_container = false;
        std::uint64_t resulting_live_bytes = 0;
        std::uint64_t superseded_checkpoint_bytes = 0;
    };

    struct LFS_IO_API DatasetEmbedSource {
        EmbeddedDatasetEntry entry;
        std::filesystem::path source_path;
    };

    struct ProjectDocumentHydrationReport {
        SelectionHydrationReport selection;
        ParameterManagerSnapshot pending_parameters;
        ReverseReferenceIndex reverse_reference_index;
        std::optional<lfs::core::Uuid> checkpoint_uuid;
        std::optional<lfs::core::CheckpointHeader> checkpoint_header;
        std::optional<lfs::core::param::TrainingParameters> checkpoint_params;
        bool trainer_state_pending = false;
        ProjectSessionChapters pending_session;
        std::size_t hydrated_payload_units = 0;
        std::size_t invalidated_payload_units = 0;
        bool selection_installed = false;
        double splat_read_ms = 0;
        double splat_hash_ms = 0;
        double splat_copy_ms = 0;
        double splat_materialize_ms = 0;
    };

    class LFS_IO_API ProjectHydrationPlan {
    public:
        ProjectHydrationPlan(ProjectHydrationPlan&&) noexcept;
        ProjectHydrationPlan&
        operator=(ProjectHydrationPlan&&) noexcept;
        ProjectHydrationPlan(const ProjectHydrationPlan&) = delete;
        ProjectHydrationPlan&
        operator=(const ProjectHydrationPlan&) = delete;
        ~ProjectHydrationPlan();

        [[nodiscard]] const ProjectDocumentHydrationReport&
        report() const noexcept;

    private:
        friend class ProjectDocument;
        struct Impl;
        explicit ProjectHydrationPlan(
            std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

    // A typed, retained representation of the project chapter set. Mutable
    // access is deliberately explicit: obtaining an edit handle marks the
    // chapter dirty. Only chapters absent from that dirty set may reuse their
    // container CleanProof.
    class LFS_IO_API ProjectDocument {
    public:
        [[nodiscard]] static lfs::Result<ProjectDocument>
        create(const lfs::core::Uuid& project_uuid,
               std::uint64_t creation_time_unix_ns = 0);
        [[nodiscard]] static lfs::Result<ProjectDocument>
        open(const std::filesystem::path& path,
             const ProjectDocumentOpenOptions& options = {});

        ProjectDocument(ProjectDocument&&) noexcept;
        ProjectDocument& operator=(ProjectDocument&&) noexcept;
        ProjectDocument(const ProjectDocument&) = delete;
        ProjectDocument& operator=(const ProjectDocument&) = delete;
        ~ProjectDocument();

        [[nodiscard]] const std::optional<std::filesystem::path>&
        source_path() const noexcept;
        [[nodiscard]] const ProjectReader* source_reader() const noexcept;
        [[nodiscard]] static bool supports_dataset_embedding(const ProjectReader& reader) noexcept;
        [[nodiscard]] bool supports_dataset_embedding(bool live_temporal_capture = false) const noexcept;
        [[nodiscard]] lfs::Status validate_dataset_embedding(bool live_temporal_capture = false) const;
        [[nodiscard]] std::optional<lfs::core::Uuid>
        source_commit_uuid() const noexcept;
        [[nodiscard]] std::span<const ProjectDocumentDegradedState>
        degraded_states() const noexcept;
        [[nodiscard]] const lfs::core::Uuid& project_uuid() const noexcept;
        [[nodiscard]] std::uint64_t generation() const noexcept;
        [[nodiscard]] std::uint64_t dirty_epoch() const noexcept;
        [[nodiscard]] bool dirty() const noexcept;
        [[nodiscard]] std::vector<std::string> dirty_chapters() const;
        [[nodiscard]] std::vector<ProjectDocumentPayloadState>
        payload_states() const;

        [[nodiscard]] const ProjectChapter& project() const noexcept;
        [[nodiscard]] ProjectChapter& edit_project() noexcept;
        [[nodiscard]] lfs::Result<void> set_license(const ProjectLicense& value);
        [[nodiscard]] lfs::Result<void> clear_license();
        [[nodiscard]] lfs::Result<void> adopt_import_license(
            const std::optional<std::vector<uint8_t>>& license_bytes);
        [[nodiscard]] const ReferencesChapter& references() const noexcept;
        [[nodiscard]] ReferencesChapter& edit_references() noexcept;
        [[nodiscard]] const SceneGraphChapter& scene_graph() const noexcept;
        // Older temporal checkpoints store their capture times only on the project cameras.
        [[nodiscard]] lfs::Result<lfs::core::TemporalSplatTimeRange> checkpoint_capture_range(
            std::optional<lfs::core::TemporalSplatTimeRange> recorded) const;
        [[nodiscard]] SceneGraphChapter& edit_scene_graph() noexcept;
        [[nodiscard]] const SelectionChapter& selection() const noexcept;
        [[nodiscard]] SelectionChapter& edit_selection() noexcept;
        [[nodiscard]] const ParametersChapter& parameters() const noexcept;
        [[nodiscard]] ParametersChapter& edit_parameters() noexcept;
        [[nodiscard]] const GuiLayoutChapter& gui_layout() const noexcept;
        [[nodiscard]] GuiLayoutChapter& edit_gui_layout() noexcept;
        [[nodiscard]] const ViewSessionChapter& view() const noexcept;
        [[nodiscard]] ViewSessionChapter& edit_view() noexcept;
        [[nodiscard]] const EditorSessionChapter& editor() const noexcept;
        [[nodiscard]] EditorSessionChapter& edit_editor() noexcept;
        [[nodiscard]] const ShaderLibraryChapter& shaders() const noexcept;
        [[nodiscard]] ShaderLibraryChapter& edit_shaders() noexcept;
        [[nodiscard]] const SequencerSessionChapter& sequencer() const noexcept;
        [[nodiscard]] SequencerSessionChapter& edit_sequencer() noexcept;
        [[nodiscard]] const NodesSessionChapter& nodes() const noexcept;
        [[nodiscard]] NodesSessionChapter& edit_nodes() noexcept;
        [[nodiscard]] const MetricsChapter& metrics() const noexcept;
        [[nodiscard]] MetricsChapter& edit_metrics() noexcept;

        [[nodiscard]] const LazyChunkValue*
        find_checkpoint(const lfs::core::Uuid& instance_uuid) const noexcept;
        [[nodiscard]] lfs::Result<std::optional<lfs::core::Uuid>>
        bound_checkpoint_uuid() const;
        // Test-only: drop the file-backed CKPT CleanProof. find_checkpoint()
        // is const and LazyChunkValue::Impl is translation-unit local.
        void drop_checkpoint_clean_proof_for_testing(
            const lfs::core::Uuid& instance_uuid);
        [[nodiscard]] lfs::Result<void>
        set_checkpoint(const lfs::core::Uuid& instance_uuid,
                       LazyChunkValue payload);
        [[nodiscard]] bool
        remove_checkpoint(const lfs::core::Uuid& instance_uuid);
        [[nodiscard]] std::vector<lfs::core::Uuid>
        checkpoint_uuids() const;

        [[nodiscard]] const LazyChunkValue*
        find_dataset_source(const lfs::core::Uuid& instance_uuid) const noexcept;
        [[nodiscard]] lfs::Result<void>
        set_dataset_source(const lfs::core::Uuid& instance_uuid, LazyChunkValue payload);
        [[nodiscard]] bool
        remove_dataset_source(const lfs::core::Uuid& instance_uuid);
        [[nodiscard]] lfs::Result<std::filesystem::path> embedded_asset_directory() const;
        [[nodiscard]] lfs::Result<std::filesystem::path>
        materialize_embedded_asset(const lfs::core::Uuid& uuid, std::string_view extension) const;
        [[nodiscard]] lfs::Result<ResolvedCameraMask> resolve_camera_mask(const lfs::core::Uuid& uuid) const;
        [[nodiscard]] std::vector<lfs::core::Uuid>
        dataset_source_uuids() const;
        [[nodiscard]] lfs::Result<ProjectDocumentSaveReport>
        embed_dataset_batch(EmbeddedDatasetManifest manifest,
                            std::span<const DatasetEmbedSource> sources,
                            const ProjectDocumentSaveOptions& options = {},
                            std::function<void(float, const std::string&)> progress = {},
                            std::function<bool()> cancel = {});

        [[nodiscard]] const LazyChunkValue*
        find_ppisp(const lfs::core::Uuid& instance_uuid) const noexcept;
        [[nodiscard]] lfs::Result<void>
        set_ppisp(const lfs::core::Uuid& instance_uuid,
                  LazyChunkValue payload);
        // The single SfM observation chapter (SFMO), or null.
        [[nodiscard]] const LazyChunkValue* find_sfm_observations() const noexcept;
        // Replaces the SFMO chapter; nullopt removes it.
        [[nodiscard]] lfs::Result<void>
        set_sfm_observations(std::optional<LazyChunkValue> payload);

        [[nodiscard]] const SplatChapterPayload*
        find_splat(const lfs::core::Uuid& node_uuid) const noexcept;
        [[nodiscard]] SplatChapterPayload*
        edit_splat(const lfs::core::Uuid& node_uuid) noexcept;
        [[nodiscard]] lfs::Result<void>
        set_splat(const lfs::core::Uuid& node_uuid,
                  SplatChapterPayload payload);
        [[nodiscard]] bool remove_splat(const lfs::core::Uuid& node_uuid);

        [[nodiscard]] const PointCloudPayload*
        find_point_cloud(const lfs::core::Uuid& node_uuid) const noexcept;
        [[nodiscard]] PointCloudPayload*
        edit_point_cloud(const lfs::core::Uuid& node_uuid) noexcept;
        [[nodiscard]] lfs::Result<void>
        set_point_cloud(const lfs::core::Uuid& node_uuid,
                        PointCloudPayload payload);
        [[nodiscard]] bool remove_point_cloud(
            const lfs::core::Uuid& node_uuid);

        [[nodiscard]] const MeshPayload*
        find_mesh(const lfs::core::Uuid& node_uuid) const noexcept;
        [[nodiscard]] MeshPayload*
        edit_mesh(const lfs::core::Uuid& node_uuid) noexcept;
        [[nodiscard]] lfs::Result<void>
        set_mesh(const lfs::core::Uuid& node_uuid, MeshPayload payload);
        [[nodiscard]] bool remove_mesh(const lfs::core::Uuid& node_uuid);
        [[nodiscard]] lfs::Result<void>
        set_collision(const lfs::core::Uuid& instance_uuid,
                      std::shared_ptr<const lfs::core::CollisionVolume> volume);
        [[nodiscard]] bool has_deferred_collision_payloads() const;
        // May run on a worker only while this candidate document is exclusively
        // owned by the opener. Publishes no live scene state.
        [[nodiscard]] lfs::Result<void>
        preload_collision_payloads(const std::function<bool()>& canceled = {});
        // Drop SPLT/PCLD/MESH/COLV payloads the current scene graph no longer binds.
        void remove_geometry_payloads_not_bound_by_scene(std::span<const lfs::core::Uuid> previous_camera_masks = {});

        [[nodiscard]] std::vector<lfs::core::Uuid> splat_uuids() const;
        [[nodiscard]] std::vector<lfs::core::Uuid> point_cloud_uuids() const;
        [[nodiscard]] std::vector<lfs::core::Uuid> mesh_uuids() const;

        [[nodiscard]] lfs::Result<ProjectDocumentSaveReport>
        save(const std::filesystem::path& path,
             const ProjectDocumentSaveOptions& options = {});
        // Publishes a compacted sibling with a new file UUID and all
        // clean/unloaded payloads. save_as_project_uuid optionally assigns a
        // new project identity. An existing destination is atomically
        // replaced only after staged verification.
        [[nodiscard]] lfs::Result<ProjectDocumentSaveReport>
        save_as(const std::filesystem::path& path,
                const ProjectDocumentSaveOptions& options = {});
        // Builds one complete overlay relative to the opened master. It never
        // clears dirty state or regenerates THMB.
        [[nodiscard]] lfs::Result<ProjectDocumentSaveReport>
        save_autosave(
            const std::filesystem::path& sidecar_path,
            const ProjectDocumentAutosaveOptions& options);
        // Carry the selected recovery overlay forward when publishing the
        // next autosave against its original master.
        [[nodiscard]] lfs::Result<void>
        prepare_recovery_autosave(
            const std::filesystem::path& sidecar_path);
        // Append THMB onto the current source generation without encoding
        // dirty chapters or payloads. Clean proofs are rebound to the new
        // head so a later save can carry the thumbnail forward.
        [[nodiscard]] lfs::Result<ProjectDocumentSaveReport>
        save_preview(std::span<const std::byte> png_bytes,
                     const ProjectDocumentSaveOptions& options = {});
        // Phase-A interactive shell. Heavy geometry and selection masks stay
        // deferred, while nodes and selection-group metadata are coherent.
        [[nodiscard]] lfs::Result<std::unique_ptr<lfs::core::Scene>>
        stage_shell(lfs::core::Scene& destination) const;

        // Strict Phase A. Every project chapter, payload, node, selection
        // tensor, and five-chapter GUI session bundle is decoded and validated
        // before destination is touched.
        [[nodiscard]] lfs::Result<ProjectHydrationPlan>
        stage_hydration(
            lfs::core::Scene& destination,
            const ScenePayloadResolver& external_payloads = {},
            lfs::core::SplatTensorAllocator splat_allocator = {},
            std::function<void(std::size_t, std::size_t)> payload_progress = {},
            lfs::core::CheckpointModelUse use = lfs::core::CheckpointModelUse::StaticAsset) const;

        // Stage only these saved nodes for a partial payload commit after Undo.
        [[nodiscard]] lfs::Result<ProjectHydrationPlan>
        stage_payload_hydration_for_nodes(
            lfs::core::Scene& destination,
            std::span<const lfs::core::Uuid> node_uuids,
            lfs::core::SplatTensorAllocator splat_allocator = {},
            std::function<void(std::size_t, std::size_t)> payload_progress = {}) const;

        // Strict Phase B. This performs only assert-guarded moves/swaps and
        // cannot parse, perform IO, or allocate.
        [[nodiscard]] static ProjectDocumentHydrationReport
        commit_hydration(
            lfs::core::Scene& destination,
            ProjectHydrationPlan&& staged) noexcept;
        // Phase B for an already interactive shell. Payloads are attached at
        // the node/chapter boundary; live edits invalidate only their UUID.
        [[nodiscard]] static ProjectDocumentHydrationReport
        commit_partial_hydration(
            lfs::core::Scene& destination,
            ProjectHydrationPlan&& staged,
            bool install_selection) noexcept;

        // Convenience wrapper around the two explicit phases. PRMS remains
        // pending and is never applied to a running trainer.
        [[nodiscard]] lfs::Result<ProjectDocumentHydrationReport>
        hydrate(lfs::core::Scene& scene,
                const ScenePayloadResolver& external_payloads = {},
                lfs::core::SplatTensorAllocator splat_allocator = {},
                lfs::core::CheckpointModelUse use = lfs::core::CheckpointModelUse::StaticAsset) const;

        [[nodiscard]] lfs::Result<ReverseReferenceIndex>
        reverse_reference_index(
            std::span<const ReferenceOwnerBinding> additional_bindings = {}) const;

    private:
        [[nodiscard]] lfs::Result<ProjectHydrationPlan>
        stage_hydration_filtered(
            lfs::core::Scene& destination,
            const ScenePayloadResolver& external_payloads,
            lfs::core::SplatTensorAllocator splat_allocator,
            std::function<void(std::size_t, std::size_t)> payload_progress,
            std::optional<std::span<const lfs::core::Uuid>> node_uuids,
            lfs::core::CheckpointModelUse use = lfs::core::CheckpointModelUse::StaticAsset) const;
        [[nodiscard]] lfs::Result<ProjectDocumentSaveReport>
        save_impl(
            const std::filesystem::path& path,
            const ProjectDocumentSaveOptions& options,
            const ProjectDocumentAutosaveOptions* autosave);
        struct Impl;
        explicit ProjectDocument(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::io::project
