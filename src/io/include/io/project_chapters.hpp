/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/parameters.hpp"
#include "core/uuid.hpp"
#include "io/json_chapter_dom.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lfs::io::project {

    inline constexpr std::uint32_t JSON_CHAPTER_SCHEMA_VERSION = 1;

    struct LFS_IO_API Hash128 {
        std::array<std::uint8_t, 16> bytes{};

        [[nodiscard]] std::string to_hex() const;
        [[nodiscard]] static std::optional<Hash128> from_hex(std::string_view text);

        friend bool operator==(const Hash128&, const Hash128&) = default;
    };

    [[nodiscard]] LFS_IO_API Hash128 xxh3_128(std::span<const std::byte> bytes);

    // Incremental XXH3-128 over sequential spans. digest() matches xxh3_128 of
    // the concatenation of every update() argument, in order.
    class LFS_IO_API Hash128Stream {
    public:
        Hash128Stream();
        Hash128Stream(Hash128Stream&&) noexcept;
        Hash128Stream& operator=(Hash128Stream&&) noexcept;
        Hash128Stream(const Hash128Stream&) = delete;
        Hash128Stream& operator=(const Hash128Stream&) = delete;
        ~Hash128Stream();

        [[nodiscard]] bool valid() const noexcept;
        [[nodiscard]] bool update(std::span<const std::byte> bytes) noexcept;
        [[nodiscard]] Hash128 digest() const noexcept;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    struct LFS_IO_API EmbeddedDatasetEntry {
        std::string rel_path;
        std::string kind;
        lfs::core::Uuid chunk_uuid;
        std::uint64_t bytes = 0;
        Hash128 xxh3_128;

        friend bool operator==(const EmbeddedDatasetEntry&, const EmbeddedDatasetEntry&) = default;
    };

    struct LFS_IO_API EmbeddedDatasetManifest {
        std::uint32_t schema_version = 1;
        std::string images_folder;
        bool complete = false;
        std::vector<EmbeddedDatasetEntry> entries;

        friend bool operator==(const EmbeddedDatasetManifest&, const EmbeddedDatasetManifest&) = default;
    };

    struct SemanticVersion {
        std::uint16_t major = 1;
        std::uint16_t minor = 0;
        std::uint16_t patch = 0;

        friend bool operator==(const SemanticVersion&, const SemanticVersion&) = default;
    };

    struct ProjectManifest {
        std::string application_name = "LichtFeld Studio";
        SemanticVersion application_version;
        SemanticVersion schema_version{1, 0, 0};
        SemanticVersion minimum_reader_version{1, 0, 0};
        SemanticVersion minimum_safe_writer_version{1, 0, 0};
        std::vector<std::string> required_capabilities;
        std::vector<std::string> optional_capabilities;

        friend bool operator==(const ProjectManifest&, const ProjectManifest&) = default;
    };

    struct ProjectLicense {
        std::string identifier;
        std::string notice;

        friend bool operator==(const ProjectLicense&, const ProjectLicense&) = default;
    };

    [[nodiscard]] LFS_IO_API std::optional<ProjectLicense>
    map_sog_license(std::span<const std::uint8_t> bytes);

    enum class WorldOriginProvenance : std::uint8_t {
        None,
        CentralizeByPointCloud,
        CentralizeByCameras,
        User,
        Import,
    };

    struct ProjectGeoreference {
        std::optional<std::string> crs;
        std::array<double, 3> world_origin{};
        double world_unit_scale = 1.0;
        WorldOriginProvenance world_origin_provenance = WorldOriginProvenance::None;

        friend bool operator==(const ProjectGeoreference&, const ProjectGeoreference&) = default;
    };

    enum class LocatorBase : std::uint8_t {
        Project,
        Dataset,
        Absolute,
        SearchRoot,
    };

    struct ReferenceLocator {
        std::string preferred;
        LocatorBase base = LocatorBase::Project;
        std::optional<std::string> absolute_fallback = std::nullopt;

        friend bool operator==(const ReferenceLocator&, const ReferenceLocator&) = default;
    };

    enum class FingerprintKind : std::uint8_t {
        File,
        Directory,
    };

    struct ReferenceFingerprint {
        FingerprintKind kind = FingerprintKind::File;
        std::uint64_t size = 0;
        std::int64_t mtime_unix_ns = 0;
        Hash128 head_xxh3;
        Hash128 tail_xxh3;
        std::optional<Hash128> full_xxh3;

        friend bool operator==(const ReferenceFingerprint&, const ReferenceFingerprint&) = default;
    };

    struct ReferenceRecord {
        lfs::core::Uuid uuid;
        std::string key;
        std::string kind;
        ReferenceLocator locator;
        ReferenceFingerprint fingerprint;
        bool unresolved = false;

        friend bool operator==(const ReferenceRecord&, const ReferenceRecord&) = default;
    };

    struct EmbeddedPayloadProvenance {
        lfs::core::Uuid uuid;
        lfs::core::Uuid node_uuid;
        std::string fourcc;
        ReferenceLocator import_locator;
        ReferenceFingerprint import_fingerprint;
        Hash128 content_xxh3_128;

        friend bool operator==(const EmbeddedPayloadProvenance&,
                               const EmbeddedPayloadProvenance&) = default;
    };

    struct EmbedDecision {
        lfs::core::Uuid uuid;
        lfs::core::Uuid node_uuid;
        std::string payload_fourcc;
        std::string decision;
        std::optional<lfs::core::Uuid> reference_uuid;
        std::string reason;

        friend bool operator==(const EmbedDecision&, const EmbedDecision&) = default;
    };

    struct ProvenanceRecord {
        lfs::core::Uuid uuid;
        std::string kind;
        std::string value;

        friend bool operator==(const ProvenanceRecord&, const ProvenanceRecord&) = default;
    };

    struct ProjectTrainingInitialization {
        std::optional<lfs::core::Uuid> init_reference_uuid;
        std::array<float, 3> data_origin{};
        std::optional<std::array<float, 3>> scene_center;

        friend bool operator==(const ProjectTrainingInitialization&, const ProjectTrainingInitialization&) = default;
    };

    // What a new project's ProjectTrainingInitialization is made from: the
    // init file, and the training origin and scene center the scene had.
    struct TrainingProjectInitialization {
        std::filesystem::path init_path;
        std::array<float, 3> data_origin{};
        std::optional<std::array<float, 3>> scene_center;
    };

    class LFS_IO_API ProjectChapter {
    public:
        ProjectChapter();
        explicit ProjectChapter(JsonChapterDom dom);

        [[nodiscard]] static lfs::Result<ProjectChapter> parse(std::string_view bytes);
        [[nodiscard]] static lfs::Result<ProjectChapter>
        from_bytes(std::span<const std::byte> bytes);

        [[nodiscard]] const JsonChapterDom& dom() const noexcept { return dom_; }
        [[nodiscard]] JsonChapterDom& dom() noexcept { return dom_; }
        [[nodiscard]] std::vector<std::byte> to_bytes() const { return dom_.to_bytes(); }

        [[nodiscard]] lfs::Result<ProjectManifest> manifest() const;
        [[nodiscard]] lfs::Result<void> set_manifest(const ProjectManifest& value);
        [[nodiscard]] lfs::Result<lfs::core::Uuid> project_uuid() const;
        [[nodiscard]] lfs::Result<void> set_project_uuid(const lfs::core::Uuid& value);
        [[nodiscard]] lfs::Result<std::uint64_t> created_at_unix_ns() const;
        [[nodiscard]] lfs::Result<void> set_created_at_unix_ns(std::uint64_t value);
        [[nodiscard]] lfs::Result<std::uint64_t> modified_at_unix_ns() const;
        [[nodiscard]] lfs::Result<void> set_modified_at_unix_ns(std::uint64_t value);
        [[nodiscard]] lfs::Result<std::optional<lfs::core::Uuid>> dataset_reference() const;
        [[nodiscard]] lfs::Result<void>
        set_dataset_reference(std::optional<lfs::core::Uuid> value);
        [[nodiscard]] lfs::Result<std::optional<ProjectTrainingInitialization>> training_initialization() const;
        [[nodiscard]] lfs::Result<void>
        set_training_initialization(const std::optional<ProjectTrainingInitialization>& value);
        [[nodiscard]] lfs::Result<std::vector<lfs::core::Uuid>> project_lineage() const;
        [[nodiscard]] lfs::Result<void>
        set_project_lineage(std::span<const lfs::core::Uuid> value);
        [[nodiscard]] lfs::Result<ProjectGeoreference> georeference() const;
        [[nodiscard]] lfs::Result<void>
        set_georeference(const ProjectGeoreference& value);
        [[nodiscard]] lfs::Result<std::optional<ProjectLicense>> license() const;
        [[nodiscard]] lfs::Result<void> set_license(const ProjectLicense& value);
        [[nodiscard]] lfs::Result<void> clear_license();

        [[nodiscard]] lfs::Result<std::vector<EmbedDecision>> embed_decisions() const;
        [[nodiscard]] lfs::Result<void> upsert_embed_decision(const EmbedDecision& value);
        [[nodiscard]] lfs::Result<std::vector<ProvenanceRecord>> provenance() const;
        [[nodiscard]] lfs::Result<void>
        upsert_provenance(const ProvenanceRecord& value);
        [[nodiscard]] lfs::Result<std::vector<EmbeddedPayloadProvenance>>
        embedded_payload_provenance() const;
        [[nodiscard]] lfs::Result<void>
        upsert_embedded_payload_provenance(const EmbeddedPayloadProvenance& value);

    private:
        JsonChapterDom dom_;
    };

    // In-memory check result only — not serialized on the wire.
    enum class FingerprintDisposition : std::uint8_t {
        MatchFastPath,
        MatchMtimeRefreshed,
        Missing,
        ContentMismatch,
        TypeMismatch,
    };

    struct FingerprintCheck {
        FingerprintDisposition disposition = FingerprintDisposition::Missing;
        std::optional<ReferenceFingerprint> observed;
        std::string diagnostic;

        [[nodiscard]] bool matches() const noexcept {
            return disposition == FingerprintDisposition::MatchFastPath ||
                   disposition == FingerprintDisposition::MatchMtimeRefreshed;
        }
    };

    [[nodiscard]] LFS_IO_API lfs::Result<ReferenceFingerprint>
    fingerprint_path(const std::filesystem::path& path, bool include_full_hash = false);
    [[nodiscard]] LFS_IO_API lfs::Result<FingerprintCheck>
    check_fingerprint(const std::filesystem::path& path,
                      const ReferenceFingerprint& expected);

    class LFS_IO_API ReferencesChapter {
    public:
        ReferencesChapter();
        explicit ReferencesChapter(JsonChapterDom dom);

        [[nodiscard]] static lfs::Result<ReferencesChapter> parse(std::string_view bytes);
        [[nodiscard]] static lfs::Result<ReferencesChapter>
        from_bytes(std::span<const std::byte> bytes);

        [[nodiscard]] const JsonChapterDom& dom() const noexcept { return dom_; }
        [[nodiscard]] JsonChapterDom& dom() noexcept { return dom_; }
        [[nodiscard]] std::vector<std::byte> to_bytes() const { return dom_.to_bytes(); }

        [[nodiscard]] lfs::Result<std::vector<ReferenceRecord>> records() const;
        [[nodiscard]] lfs::Result<std::optional<ReferenceRecord>>
        find(const lfs::core::Uuid& uuid) const;
        [[nodiscard]] lfs::Result<void> upsert(const ReferenceRecord& record);
        [[nodiscard]] lfs::Result<void> update_locator(const lfs::core::Uuid& uuid, const ReferenceLocator& locator);
        [[nodiscard]] lfs::Result<bool> remove(const lfs::core::Uuid& uuid);

        // A matching size+content fingerprint with mtime-only drift updates just
        // the retained mtime field. Missing/type/size/content mismatches are
        // returned as a loud failed-precondition error and leave the row intact.
        [[nodiscard]] lfs::Result<FingerprintCheck>
        verify_and_refresh(const lfs::core::Uuid& uuid,
                           const std::filesystem::path& resolved_path);
        // accept_content_change=true is reserved for a future force-relink UI.
        [[nodiscard]] lfs::Result<void>
        relink(const lfs::core::Uuid& uuid, const ReferenceLocator& locator,
               const std::filesystem::path& resolved_path,
               bool accept_content_change = false);

    private:
        JsonChapterDom dom_;
    };

    [[nodiscard]] LFS_IO_API ReferenceLocator make_path_reference_locator(
        const std::filesystem::path& project_root,
        const std::filesystem::path& live_path);

    // Path ↔ REFS helpers for production adapters. Mint fingerprints a live
    // path and upserts a row (reusing the UUID for an existing key). Resolve
    // tries preferred then absolute_fallback with fingerprint precedence
    // (size+xxh3; mtime-only drift is not a relink), then falls back to hint.
    [[nodiscard]] LFS_IO_API lfs::Result<lfs::core::Uuid>
    upsert_path_reference(
        ReferencesChapter& references,
        const std::filesystem::path& project_root,
        const std::filesystem::path& live_path,
        std::string_view key,
        std::string_view kind,
        std::optional<lfs::core::Uuid> existing_uuid = std::nullopt);

    [[nodiscard]] LFS_IO_API std::optional<std::filesystem::path>
    resolve_path_reference(
        const ReferencesChapter& references,
        const std::filesystem::path& project_root,
        const lfs::core::Uuid& uuid,
        const std::filesystem::path& hint = {});

    struct GeorefPose {
        // Quaternion is stored as w,x,y,z.
        std::array<double, 4> rotation{1.0, 0.0, 0.0, 0.0};
        std::array<double, 3> translation{};

        friend bool operator==(const GeorefPose&, const GeorefPose&) = default;
    };

    struct PayloadBinding {
        std::string fourcc;
        lfs::core::Uuid instance_uuid;
        std::optional<lfs::core::Uuid> reference_uuid = std::nullopt;
        std::string source_kind;

        friend bool operator==(const PayloadBinding&, const PayloadBinding&) = default;
    };

    struct CropBoxRecord {
        std::array<float, 3> min{-1.0f, -1.0f, -1.0f};
        std::array<float, 3> max{1.0f, 1.0f, 1.0f};
        bool inverse = false;
        bool enabled = false;
        std::array<float, 3> color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;

        friend bool operator==(const CropBoxRecord&, const CropBoxRecord&) = default;
    };

    struct EllipsoidRecord {
        std::array<float, 3> radii{1.0f, 1.0f, 1.0f};
        bool inverse = false;
        bool enabled = false;
        std::array<float, 3> color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;

        friend bool operator==(const EllipsoidRecord&, const EllipsoidRecord&) = default;
    };

    struct CropPolygonRecord {
        // Outline in the node's local XY plane; 3 to 64 finite vertices.
        std::vector<std::array<float, 2>> vertices;
        float half_depth = 1.0f;
        bool inverse = false;
        bool enabled = true;
        std::array<float, 3> color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;

        friend bool operator==(const CropPolygonRecord&, const CropPolygonRecord&) = default;
    };

    struct CameraRollingShutterRecord {
        std::string shutter_type = "GLOBAL";
        float readout_seconds = 0.0f;
        std::array<float, 3> omega_camera{};
        std::array<float, 3> velocity_camera{};
        std::array<float, 16> start_rel{
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
        };
        std::array<float, 16> end_rel{
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
        };

        friend bool operator==(const CameraRollingShutterRecord&, const CameraRollingShutterRecord&) = default;
    };

    // Camera calibration in SCNG is always the source (pre-rectification) calibration
    // that belongs to the stored distortion model; rectified calibration is derived runtime state.
    struct CameraRecord {
        std::int32_t uid = -1;
        std::int32_t camera_id = 0;
        std::array<float, 9> rotation{};
        std::array<float, 3> translation{};
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
        std::vector<float> radial_distortion;
        std::vector<float> tangential_distortion;
        std::int32_t camera_model_type = 0;
        std::int32_t camera_width = 0;
        std::int32_t camera_height = 0;
        std::int32_t image_width = 0;
        std::int32_t image_height = 0;
        std::string image_name;
        std::string image_path;
        std::string mask_path;
        std::vector<std::string> extra_mask_paths;
        std::optional<lfs::core::Uuid> mask_asset_uuid;
        std::string depth_path;
        std::string normal_path;
        bool has_alpha = false;
        // Load-time image presence (#1713). Independent of the node-level
        // training_enabled flag (user disable, #1716). Absent in older SCNG
        // camera objects; parsers default this to true.
        bool has_image = true;
        std::string split = "train";
        // Observations of this camera node in the project's SFMO chapter.
        std::uint64_t sfm_observation_count = 0;

        std::optional<double> capture_seconds;
        std::optional<CameraRollingShutterRecord> rolling_shutter;

        friend bool operator==(const CameraRecord&, const CameraRecord&) = default;
    };

    struct SceneNodeRecord {
        lfs::core::Uuid uuid;
        std::string type;
        std::string name;
        std::optional<lfs::core::Uuid> parent_uuid = std::nullopt;
        std::uint32_t child_order = 0;
        // Column-major, matching glm::mat4 storage.
        std::array<float, 16> local_transform{
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1};
        bool visible = true;
        bool locked = false;
        bool training_enabled = true;
        bool secondary_crop = false;
        bool payload_diverged = false;
        bool point_cloud_source = false;
        std::optional<GeorefPose> georef_pose = std::nullopt;
        std::optional<PayloadBinding> payload;
        std::optional<CropBoxRecord> cropbox = std::nullopt;
        std::optional<EllipsoidRecord> ellipsoid = std::nullopt;
        std::optional<CameraRecord> camera = std::nullopt;
        std::optional<CropPolygonRecord> crop_polygon = std::nullopt;
        // Shared immutable occupancy in the COLV instance with this UUID.
        std::optional<lfs::core::Uuid> collision = std::nullopt;

        friend bool operator==(const SceneNodeRecord&, const SceneNodeRecord&) = default;
    };

    struct PublishedSplatMetadata {
        std::uint64_t count;
        int sh_degree;
    };

    class LFS_IO_API SceneGraphChapter {
    public:
        SceneGraphChapter();
        explicit SceneGraphChapter(JsonChapterDom dom);

        [[nodiscard]] static lfs::Result<SceneGraphChapter> parse(std::string_view bytes);
        [[nodiscard]] static lfs::Result<SceneGraphChapter>
        from_bytes(std::span<const std::byte> bytes);

        [[nodiscard]] const JsonChapterDom& dom() const noexcept { return dom_; }
        [[nodiscard]] JsonChapterDom& dom() noexcept {
            invalidate_parsed_nodes();
            return dom_;
        }
        [[nodiscard]] std::vector<std::byte> to_bytes() const { return dom_.to_bytes(); }

        [[nodiscard]] lfs::Result<std::optional<lfs::core::Uuid>>
        training_model_uuid() const;
        [[nodiscard]] lfs::Result<void>
        set_training_model_uuid(std::optional<lfs::core::Uuid> value);
        [[nodiscard]] lfs::Result<std::vector<SceneNodeRecord>> nodes() const;
        [[nodiscard]] lfs::Result<std::optional<PublishedSplatMetadata>>
        published_splat_metadata(const lfs::core::Uuid& uuid) const;
        [[nodiscard]] lfs::Result<std::optional<SceneNodeRecord>>
        find(const lfs::core::Uuid& uuid) const;
        [[nodiscard]] lfs::Result<void> upsert_node(const SceneNodeRecord& value);
        // Replaces every node in one pass; equivalent to upserting each record in order into an empty chapter.
        [[nodiscard]] lfs::Result<void> replace_nodes(std::span<const SceneNodeRecord> values);
        // Stores the same records as replace_nodes. When the node order is unchanged and few
        // records differ, only their elements are rewritten; the others keep their stored JSON.
        [[nodiscard]] lfs::Result<void> update_nodes(std::span<const SceneNodeRecord> values);
        [[nodiscard]] lfs::Result<bool> remove_node(const lfs::core::Uuid& uuid);
        [[nodiscard]] lfs::Result<void> validate_hierarchy() const;
        [[nodiscard]] lfs::Result<void>
        validate_hierarchy(std::span<const SceneNodeRecord> nodes) const;

    private:
        void invalidate_parsed_nodes() noexcept;

        JsonChapterDom dom_;
        mutable std::optional<std::vector<SceneNodeRecord>> cached_nodes_;
        mutable bool hierarchy_valid_ = false;
    };

    struct TemporalAutoState {
        bool manual = false;
        std::optional<nlohmann::json> source;
        friend bool operator==(const TemporalAutoState&, const TemporalAutoState&) = default;
    };
    inline constexpr std::array<std::string_view, 3> temporal_auto_roles{"mcmc", "mrnf", "igs+"};
    using TemporalAutoStates = std::array<TemporalAutoState, temporal_auto_roles.size()>;

    struct ParameterManagerSnapshot {
        // Role-qualified logical identities. Raw filesystem paths are never
        // serialized in PRMS; the app-level restore adapter resolves these
        // against REFS/PPIS before presenting a path to ParameterManager.
        struct ReferenceBindings {
            std::optional<lfs::core::Uuid> background_image_reference;
            std::optional<lfs::core::Uuid> ppisp_reference;

            friend bool operator==(const ReferenceBindings&,
                                   const ReferenceBindings&) = default;
        };

        // Preserve CLI step locks across in-process replace-load, never in PRMS.
        std::optional<std::string> cli_step_locked_strategy;
        // Per temporal_auto_roles entry. In-process replace-load only, never serialized;
        // PRMS restores every role as explicit.
        std::array<bool, temporal_auto_roles.size()> mask_mode_explicit{true, true, true};
        std::string active_strategy = std::string(lfs::core::param::kStrategyMRNF);
        lfs::core::param::OptimizationParameters mcmc_session;
        lfs::core::param::OptimizationParameters mrnf_session;
        lfs::core::param::OptimizationParameters igs_session;
        lfs::core::param::OptimizationParameters mcmc_current;
        lfs::core::param::OptimizationParameters mrnf_current;
        lfs::core::param::OptimizationParameters igs_current;
        ReferenceBindings mcmc_session_references;
        ReferenceBindings mrnf_session_references;
        ReferenceBindings igs_session_references;
        ReferenceBindings mcmc_current_references;
        ReferenceBindings mrnf_current_references;
        ReferenceBindings igs_current_references;
        TemporalAutoStates temporal_auto;
        lfs::core::param::DatasetConfig dataset;

        // Calls fn(role, parameters, bindings) for every strategy role, so
        // code that walks the reference bindings cannot miss one.
        template <typename Fn>
        void for_each_role(Fn&& fn) {
            fn(std::string_view{"mcmc.session"}, mcmc_session, mcmc_session_references);
            fn(std::string_view{"mrnf.session"}, mrnf_session, mrnf_session_references);
            fn(std::string_view{"igs+.session"}, igs_session, igs_session_references);
            fn(std::string_view{"mcmc.current"}, mcmc_current, mcmc_current_references);
            fn(std::string_view{"mrnf.current"}, mrnf_current, mrnf_current_references);
            fn(std::string_view{"igs+.current"}, igs_current, igs_current_references);
        }

        // The pending parameters of the strategy selected in the project.
        [[nodiscard]] const lfs::core::param::OptimizationParameters&
        active_optimization() const noexcept {
            const auto strategy =
                lfs::core::param::canonical_strategy_name(active_strategy);
            if (strategy == lfs::core::param::kStrategyMCMC)
                return mcmc_current;
            if (strategy == lfs::core::param::kStrategyIGSPlus)
                return igs_current;
            return mrnf_current;
        }
    };

    LFS_IO_API void resolve_parameter_path_references(
        const ReferencesChapter& references,
        const std::filesystem::path& project_root,
        ParameterManagerSnapshot& snapshot);

    // Merge an untrained project's PRMS snapshot into the launch parameters
    // of a headless run. Stored dataset and active-strategy optimization
    // values replace the CLI defaults, the headless/auto_train/no_splash
    // process flags stay with the command line, and explicit CLI flags win
    // over stored values, as on --resume. dataset_root and images_folder
    // are the resolved locations that replace the project's logical dataset.
    LFS_IO_API void adopt_project_training_parameters(
        lfs::core::param::TrainingParameters& params,
        ParameterManagerSnapshot snapshot,
        std::filesystem::path dataset_root,
        std::string images_folder,
        const ReferencesChapter& references,
        const std::filesystem::path& project_root);

    // Uids of the cameras disabled for training in SCNG, for the
    // disabled_camera_uids of a headless run that reloads the dataset.
    [[nodiscard]] LFS_IO_API lfs::Result<std::vector<int>>
    disabled_camera_uids(const SceneGraphChapter& scene_graph);

    class LFS_IO_API ParametersChapter {
    public:
        ParametersChapter();
        explicit ParametersChapter(JsonChapterDom dom);

        [[nodiscard]] static lfs::Result<ParametersChapter> parse(std::string_view bytes);
        [[nodiscard]] static lfs::Result<ParametersChapter>
        from_bytes(std::span<const std::byte> bytes);

        [[nodiscard]] const JsonChapterDom& dom() const noexcept { return dom_; }
        [[nodiscard]] JsonChapterDom& dom() noexcept {
            cached_snapshot_.reset();
            return dom_;
        }
        [[nodiscard]] std::vector<std::byte> to_bytes() const { return dom_.to_bytes(); }

        [[nodiscard]] lfs::Result<ParameterManagerSnapshot> snapshot() const;
        [[nodiscard]] lfs::Result<bool> checkpoint_retention(
            std::string_view strategy, bool fallback = false) const;
        [[nodiscard]] lfs::Result<void>
        set_snapshot(const ParameterManagerSnapshot& value);
        [[nodiscard]] lfs::Result<std::optional<EmbeddedDatasetManifest>>
        embedded_dataset() const;
        [[nodiscard]] lfs::Result<void>
        set_embedded_dataset(const EmbeddedDatasetManifest& value);
        void clear_embedded_dataset();

    private:
        JsonChapterDom dom_;
        mutable std::optional<ParameterManagerSnapshot> cached_snapshot_;
    };

    struct ReferenceOwnerBinding {
        lfs::core::Uuid reference_uuid;
        std::string chapter;
        std::optional<lfs::core::Uuid> owner_uuid;
        std::string field;

        friend bool operator==(const ReferenceOwnerBinding&,
                               const ReferenceOwnerBinding&) = default;
    };

    using ReverseReferenceIndex =
        std::unordered_map<lfs::core::Uuid, std::vector<ReferenceOwnerBinding>>;

    // additional_bindings is the adapter surface for VIEW/SEQR/CKPT chapters
    // that already expose logical reference UUIDs in later phases.
    [[nodiscard]] LFS_IO_API lfs::Result<ReverseReferenceIndex>
    build_reverse_reference_index(
        const ReferencesChapter& references, const ProjectChapter& project,
        const SceneGraphChapter& scene,
        std::span<const ReferenceOwnerBinding> additional_bindings = {});
    [[nodiscard]] LFS_IO_API lfs::Result<ReverseReferenceIndex>
    build_reverse_reference_index(
        const ReferencesChapter& references, const ProjectChapter& project,
        const SceneGraphChapter& scene, const ParametersChapter& parameters,
        std::span<const ReferenceOwnerBinding> additional_bindings = {});
    [[nodiscard]] LFS_IO_API lfs::Result<ReverseReferenceIndex>
    build_reverse_reference_index(
        std::span<const ReferenceRecord> records, const ProjectChapter& project,
        std::span<const SceneNodeRecord> nodes,
        std::span<const ReferenceOwnerBinding> additional_bindings = {});
    [[nodiscard]] LFS_IO_API lfs::Result<ReverseReferenceIndex>
    build_reverse_reference_index(
        std::span<const ReferenceRecord> records, const ProjectChapter& project,
        std::span<const SceneNodeRecord> nodes,
        const ParameterManagerSnapshot& parameters,
        std::span<const ReferenceOwnerBinding> additional_bindings = {});

} // namespace lfs::io::project
