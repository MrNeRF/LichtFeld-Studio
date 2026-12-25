/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "io/project_document.hpp"
#include "core/native_fs.hpp"
#include "io/sfm_observation_chapter.hpp"

#include "collision_serialization.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/resource_messages.hpp"
#include "core/user_paths.hpp"
#include "io/loader.hpp"
#include "io/project_recovery.hpp"
#include "project_container_internal.hpp"
#include "project_filesystem.hpp"
#include "project_framing.hpp"
#include "project_path_utils.hpp"
#include "span_streambuf.hpp"
#include <fstream>

#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <istream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <ostream>
#include <ranges>
#include <set>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::io::project {

    namespace {

        template <typename Splats>
        void set_temporal_splat_capability(const Splats& splats, CommitOptions& commit) {
            const auto require = [&](CapabilityBit bit) {
                commit.extra_reader_capabilities.set(bit);
                commit.extra_writer_capabilities.set(bit);
            };
            for (const auto& entry : splats) {
                if (const auto header = entry.second.temporal_header()) {
                    require(TEMPORAL_SPLATS_V1);
                    if (header->timeline_bytes)
                        require(TEMPORAL_PLAYBACK_TIMELINE_V1);
                    if (header->axial_quartic)
                        require(TEMPORAL_AXIAL_QUARTIC_V1);
                    if (header->fractional_boundaries)
                        require(TEMPORAL_SUBFRAME_CLIP_BOUNDARIES_V1);
                }
            }
        }

        void set_camera_capabilities(const SceneGraphChapter& scene, CommitOptions& commit) {
            if (auto nodes = scene.nodes()) {
                for (const auto& node : *nodes) {
                    if (!node.camera)
                        continue;
                    if (node.camera->mask_asset_uuid) {
                        commit.extra_reader_capabilities.set(CAMERA_MASK_ASSETS_V1);
                        commit.extra_writer_capabilities.set(CAMERA_MASK_ASSETS_V1);
                    }
                    if (node.camera->capture_seconds) {
                        commit.extra_reader_capabilities.set(TEMPORAL_CAPTURE_V1);
                        commit.extra_writer_capabilities.set(TEMPORAL_CAPTURE_V1);
                    }
                }
            }
        }

        lfs::Error embedded_asset_error(std::string message) {
            return detail::project_error(lfs::ErrorCode::DataLoss, std::move(message), "Embedded scene asset failed");
        }

        // A scene node streams an external 3D Tiles tileset (TILESET_REFERENCES).
        template <typename SceneGraph>
        bool references_tilesets(const SceneGraph& scene_graph) {
            const auto nodes = scene_graph.nodes();
            return nodes && std::ranges::any_of(*nodes, [](const auto& node) {
                       return node.payload && node.payload->fourcc == "REFS" &&
                              node.payload->source_kind == "tiles3d";
                   });
        }

        constexpr std::uint16_t P3_CHUNK_VERSION = 1;
        constexpr std::uint64_t DOCUMENT_CLEAN_BASELINE = 0;
        constexpr std::uint32_t PPISP_FILE_MAGIC =
            0x50505349;
        constexpr std::uint32_t PPISP_FILE_VERSION = 2;
        constexpr std::uint32_t PPISP_FILE_KNOWN_FLAGS =
            (1u << 0) | (1u << 1);

        struct PpispFileHeader {
            std::uint32_t magic = 0;
            std::uint32_t version = 0;
            std::uint32_t num_cameras = 0;
            std::uint32_t num_frames = 0;
            std::uint32_t flags = 0;
            std::uint32_t reserved[3]{};
        };
        static_assert(sizeof(PpispFileHeader) == 32);

        void encode_staged_splat_shN(lfs::core::Scene& scene) {
            bool encoded = false;
            std::size_t staged_gaussians = 0;
            for (const auto* node : scene.getNodes()) {
                if (!node ||
                    node->type != lfs::core::NodeType::SPLAT) {
                    continue;
                }
                auto* live = scene.getNodeById(node->id);
                if (!live || !live->model) {
                    continue;
                }
                auto& model = *live->model;
                staged_gaussians += static_cast<std::size_t>(model.size());
                if (!model.has_tensor_allocator() ||
                    model.shN_value_quantized() ||
                    !model.shN_raw().is_valid() ||
                    model.shN_raw().numel() == 0) {
                    continue;
                }
                try {
                    encoded =
                        model.apply_shN_value_quant() || encoded;
                } catch (const std::exception& error) {
                    LOG_WARN(
                        "Hydrated splat SH q16 skipped for '{}': {}",
                        live->name, error.what());
                }
            }
            if (encoded && staged_gaussians > 10'000'000) {
                lfs::core::Tensor::trim_memory_pool();
            }
        }

        lfs::Error document_error(const lfs::ErrorCode code,
                                  std::string message,
                                  std::string detail,
                                  const std::string_view field = {},
                                  const std::string_view message_key = {}) {
            lfs::SmallFields fields;
            if (!field.empty()) {
                fields.add("field", field);
            }
            if (!message_key.empty())
                fields.add("message_key", message_key);
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::IO,
                .severity = lfs::Severity::Error,
                .retryability = lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message = std::move(message),
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = std::move(fields),
                .native = std::nullopt,
            });
        }

        template <typename T>
        lfs::Result<T> fail(const lfs::ErrorCode code,
                            std::string message,
                            std::string detail,
                            const std::string_view field = {},
                            const std::string_view message_key = {}) {
            if constexpr (std::same_as<T, void>) {
                return lfs::Result<void>::failure(document_error(
                    code, std::move(message), std::move(detail), field, message_key));
            } else {
                return document_error(
                    code, std::move(message), std::move(detail), field, message_key);
            }
        }

        std::uint64_t unix_time_ns() {
            const auto now = std::chrono::system_clock::now().time_since_epoch();
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
        }

        lfs::Result<std::filesystem::path>
        normalized_absolute_path(const std::filesystem::path& path) {
            if (path.empty()) {
                return fail<std::filesystem::path>(
                    lfs::ErrorCode::InvalidArgument,
                    "The project path is empty.",
                    "A .licht document requires a destination path",
                    "project.path");
            }
            std::error_code error;
            auto absolute = std::filesystem::absolute(path, error);
            if (!error)
                absolute = detail::project_fs::weakly_canonical(absolute, error);
            if (error) {
                return fail<std::filesystem::path>(
                    lfs::ErrorCode::InvalidArgument,
                    "The project path could not be resolved.",
                    std::format("project path resolution failed: {}", error.message()),
                    "project.path");
            }
            return absolute.lexically_normal();
        }

        bool is_project_managed_fourcc(const Fourcc fourcc) noexcept {
            return fourcc == FOURCC_PROJ || fourcc == FOURCC_PRMS ||
                   fourcc == FOURCC_SCNG || fourcc == FOURCC_SELM ||
                   fourcc == FOURCC_REFS || fourcc == FOURCC_SPLT ||
                   fourcc == FOURCC_PCLD || fourcc == FOURCC_MESH || fourcc == FOURCC_COLV ||
                   fourcc == FOURCC_GUIL || fourcc == FOURCC_VIEW ||
                   fourcc == FOURCC_SHDR || fourcc == FOURCC_EDTR || fourcc == FOURCC_SEQR || fourcc == FOURCC_NODE ||
                   fourcc == FOURCC_METR;
        }

        bool is_lazy_binary_fourcc(const Fourcc fourcc) noexcept {
            return fourcc == FOURCC_CKPT || fourcc == FOURCC_PPIS ||
                   fourcc == FOURCC_DSRC || fourcc == FOURCC_SFMO;
        }

        bool is_singleton_fourcc(const Fourcc fourcc) noexcept {
            return fourcc == FOURCC_PROJ || fourcc == FOURCC_PRMS ||
                   fourcc == FOURCC_SCNG || fourcc == FOURCC_SELM ||
                   fourcc == FOURCC_REFS || fourcc == FOURCC_GUIL ||
                   fourcc == FOURCC_VIEW || fourcc == FOURCC_EDTR ||
                   fourcc == FOURCC_SHDR || fourcc == FOURCC_SEQR || fourcc == FOURCC_NODE || fourcc == FOURCC_METR;
        }

        bool has_unknown_json_root(const Fourcc fourcc,
                                   const JsonChapterDom& dom) {
            using Json = JsonChapterDom::Json;
            const auto root = Json::parse(dom.dump());
            if (!root.is_object()) {
                return false;
            }
            std::set<std::string_view> known;
            if (fourcc == FOURCC_PROJ) {
                known = {"schema_version", "manifest", "project_uuid",
                         "created_at_unix_ns", "modified_at_unix_ns",
                         "dataset_reference_uuid", "training_initialization", "project_lineage",
                         "georeference", "license", "embed_decisions", "provenance",
                         "embedded_payloads"};
            } else if (fourcc == FOURCC_REFS) {
                known = {"schema_version", "references"};
            } else if (fourcc == FOURCC_SCNG) {
                known = {"schema_version", "nodes", "training_model_uuid"};
            } else if (fourcc == FOURCC_PRMS) {
                known = {"schema_version", "active_strategy", "presets",
                         "dataset"};
            } else if (fourcc == FOURCC_GUIL) {
                known = {"version", "layouts"};
            } else if (fourcc == FOURCC_VIEW) {
                known = {"version", "render_settings", "panel_cameras",
                         "navigation", "split", "camera_bookmarks", "tools",
                         "sequencer_view", "active_camera_uuid"};
            } else if (fourcc == FOURCC_SHDR) {
                known = {"version", "api_version", "assets", "bindings", "contains_embedded_source"};
            } else if (fourcc == FOURCC_EDTR) {
                known = {"version", "open_files", "active_file", "vim_mode",
                         "contains_embedded_secrets"};
            } else if (fourcc == FOURCC_SEQR) {
                known = {"version", "timeline", "ply_sequences", "playhead",
                         "loop_mode", "playback_speed", "preferences"};
            } else if (fourcc == FOURCC_NODE) {
                known = {"schema_version", "trees", "stacks"};
            } else {
                return false;
            }
            return std::ranges::any_of(
                root.items(), [&](const auto& item) {
                    return !known.contains(item.key());
                });
        }

        ChunkKey singleton_key(const Fourcc fourcc,
                               const lfs::core::Uuid& project_uuid) {
            return ChunkKey{.fourcc = fourcc, .instance_uuid = project_uuid};
        }

        ParameterManagerSnapshot default_parameter_snapshot() {
            ParameterManagerSnapshot result;
            result.active_strategy =
                std::string(lfs::core::param::kStrategyMRNF);
            result.mcmc_session =
                lfs::core::param::OptimizationParameters::mcmc_defaults();
            result.mrnf_session =
                lfs::core::param::OptimizationParameters::mrnf_defaults();
            result.igs_session =
                lfs::core::param::OptimizationParameters::igs_plus_defaults();
            result.mcmc_current = result.mcmc_session;
            result.mrnf_current = result.mrnf_session;
            result.igs_current = result.igs_session;
            result.dataset.centralize_dataset = "off";
            result.dataset.loading_params = lfs::core::param::LoadingParams{};
            return result;
        }

        lfs::Result<std::vector<ReferenceOwnerBinding>>
        session_reference_bindings(
            const ViewSessionChapter& view,
            const SequencerSessionChapter& sequencer) {
            using Json = JsonChapterDom::Json;
            std::vector<ReferenceOwnerBinding> result;

            const auto parse_uuid =
                [](const Json& value,
                   const std::string_view field)
                -> lfs::Result<lfs::core::Uuid> {
                if (!value.is_string()) {
                    return fail<lfs::core::Uuid>(
                        lfs::ErrorCode::DataLoss,
                        "A session reference UUID has the wrong type.",
                        "Reference UUIDs must use canonical UUID strings",
                        field);
                }
                const auto parsed =
                    lfs::core::Uuid::from_string(
                        value.get<std::string>());
                if (!parsed || parsed->is_nil()) {
                    return fail<lfs::core::Uuid>(
                        lfs::ErrorCode::DataLoss,
                        "A session reference UUID is invalid.",
                        "Reference UUIDs must be canonical and non-nil",
                        field);
                }
                return *parsed;
            };

            const auto settings =
                view.dom().get_json("render_settings");
            if (!settings || !settings->is_object()) {
                return fail<
                    std::vector<ReferenceOwnerBinding>>(
                    lfs::ErrorCode::DataLoss,
                    "VIEW render settings are missing.",
                    "The environment reference owner cannot be indexed",
                    "VIEW.render_settings");
            }
            const auto environment =
                settings->find(
                    "environment_reference_uuid");
            if (environment != settings->end() &&
                !environment->is_null()) {
                auto uuid = parse_uuid(
                    *environment,
                    "VIEW.render_settings.environment_reference_uuid");
                if (!uuid) {
                    return std::move(uuid).error();
                }
                result.push_back({
                    .reference_uuid = *uuid,
                    .chapter = "VIEW",
                    .owner_uuid = std::nullopt,
                    .field =
                        "render_settings.environment_reference_uuid",
                });
            }

            const auto clips =
                sequencer.dom().get_json(
                    "ply_sequences");
            if (!clips || !clips->is_array()) {
                return fail<
                    std::vector<ReferenceOwnerBinding>>(
                    lfs::ErrorCode::DataLoss,
                    "SEQR PLY clips are missing.",
                    "The PLY-directory reference owners cannot be indexed",
                    "SEQR.ply_sequences");
            }
            for (const auto& clip : *clips) {
                if (!clip.is_object()) {
                    return fail<
                        std::vector<ReferenceOwnerBinding>>(
                        lfs::ErrorCode::DataLoss,
                        "A SEQR PLY clip is invalid.",
                        "PLY clips must be JSON objects",
                        "SEQR.ply_sequences");
                }
                const auto reference =
                    clip.find(
                        "directory_reference_uuid");
                if (reference == clip.end() ||
                    reference->is_null()) {
                    continue;
                }
                auto reference_uuid = parse_uuid(
                    *reference,
                    "SEQR.ply_sequences.directory_reference_uuid");
                if (!reference_uuid) {
                    return std::move(
                               reference_uuid)
                        .error();
                }
                const auto owner =
                    clip.find("node_uuid");
                if (owner == clip.end()) {
                    return fail<
                        std::vector<ReferenceOwnerBinding>>(
                        lfs::ErrorCode::DataLoss,
                        "A referenced SEQR PLY clip has no stable owner.",
                        "directory_reference_uuid requires node_uuid",
                        "SEQR.ply_sequences.node_uuid");
                }
                auto owner_uuid = parse_uuid(
                    *owner,
                    "SEQR.ply_sequences.node_uuid");
                if (!owner_uuid) {
                    return std::move(owner_uuid)
                        .error();
                }
                result.push_back({
                    .reference_uuid =
                        *reference_uuid,
                    .chapter = "SEQR",
                    .owner_uuid = *owner_uuid,
                    .field =
                        "ply_sequences.directory_reference_uuid",
                });
            }
            return result;
        }

        template <typename Map>
        std::vector<lfs::core::Uuid> sorted_uuids(const Map& values) {
            std::vector<lfs::core::Uuid> result;
            result.reserve(values.size());
            for (const auto& [uuid, ignored] : values) {
                (void)ignored;
                result.push_back(uuid);
            }
            std::ranges::sort(result, {}, [](const lfs::core::Uuid& uuid) {
                return uuid.bytes;
            });
            return result;
        }

        lfs::Result<std::uint64_t>
        checked_add(const std::uint64_t lhs, const std::uint64_t rhs,
                    const std::string_view field) {
            if (rhs > std::numeric_limits<std::uint64_t>::max() - lhs) {
                return fail<std::uint64_t>(
                    lfs::ErrorCode::ResourceExhausted,
                    "The project payload size exceeds the supported range.",
                    std::format("{} overflows uint64", field), field);
            }
            return lhs + rhs;
        }

        struct EncodedChunk {
            ChunkKey key;
            std::vector<std::byte> bytes;
            ChunkWriteOptions options;
        };

        struct NormalizedPersistedView {
            ChunkKey key;
            std::vector<std::byte> bytes;
            ChunkWriteOptions options;
            ViewSessionChapter chapter;
        };

        lfs::Result<std::optional<NormalizedPersistedView>>
        prepare_persisted_legacy_view_normalization(const ProjectReader& source_reader,
                                                    const lfs::core::Uuid& project_uuid) {
            const ChunkKey view_key{FOURCC_VIEW, project_uuid};
            const ChunkInfo* view_row = source_reader.find(FOURCC_VIEW, project_uuid);
            if (!view_row || !view_row->is_live() || view_row->chunk_version != 1) {
                return std::optional<NormalizedPersistedView>{};
            }
            auto normalized = detail::normalize_legacy_view_v1_payload(
                source_reader, *view_row, source_reader.path(), "project.view_normalize");
            if (!normalized) {
                return std::move(normalized).error();
            }
            if (!*normalized) {
                return std::optional<NormalizedPersistedView>{};
            }
            auto chapter = ViewSessionChapter::from_bytes(**normalized);
            if (!chapter) {
                return std::move(chapter).error();
            }
            return std::optional<NormalizedPersistedView>(NormalizedPersistedView{
                .key = view_key,
                .bytes = std::move(**normalized),
                .options = ChunkWriteOptions{
                    .chunk_version = view_row->chunk_version,
                    .compression = view_row->compression,
                    .block_crcs = view_row->block_crc_table.has_value(),
                },
                .chapter = std::move(*chapter),
            });
        }

        lfs::Result<std::uint64_t>
        preflight_bytes(const std::map<ChunkKey, EncodedChunk, ChunkKeyLess>& chunks) {
            std::uint64_t total = 0;
            for (const auto& [key, chunk] : chunks) {
                (void)key;
                std::uint64_t estimate = chunk.bytes.size();
                if (chunk.options.compression == Compression::ZstdFramed ||
                    chunk.options.compression == Compression::ByteShuffleZstdFramed) {
                    const auto records = detail::framed_record_count(chunk.bytes.size());
                    estimate = detail::FRAMED_HEADER_BYTES + records * detail::FRAMED_RECORD_BYTES;
                    for (std::size_t index = 0; index < records; ++index) {
                        const auto offset = index * detail::FRAMED_RECORD_TARGET_BYTES;
                        estimate += ZSTD_compressBound(std::min(
                            detail::FRAMED_RECORD_TARGET_BYTES, chunk.bytes.size() - offset));
                    }
                }
                auto added = checked_add(total, estimate, "save.preflight_bytes");
                if (!added) {
                    return std::move(added).error();
                }
                total = *added;
            }
            return total;
        }

        ChunkWriteOptions json_options() {
            return ChunkWriteOptions{
                .chunk_version = P3_CHUNK_VERSION,
                .compression = Compression::ZstdFramed,
                .tensor_payload = false,
                .block_crcs = false,
                .expected_stream_bytes = std::nullopt,
            };
        }

        ChunkWriteOptions selection_options() {
            return ChunkWriteOptions{
                .chunk_version = SELM_CHAPTER_VERSION,
                .compression = Compression::ZstdFramed,
                .tensor_payload = false,
                .block_crcs = false,
                .expected_stream_bytes = std::nullopt,
            };
        }

        ChunkWriteOptions tensor_options(const std::size_t size) {
            return ChunkWriteOptions{
                .chunk_version = P3_CHUNK_VERSION,
                // Prefer framed ByteShuffleZstd (CHUNK_BYTESHUFFLE_ZSTD_V1) when
                // the payload is a multiple of 4; write_chunk falls back to
                // framed Zstd otherwise. Logical payload remains bit-exact after
                // unshuffle + inflate.
                .compression = Compression::ByteShuffleZstdFramed,
                .tensor_payload = true,
                .block_crcs =
                    size >= static_cast<std::size_t>(BLOCK_CRC_REQUIRED_AT),
                .expected_stream_bytes = std::nullopt,
            };
        }

        ChunkWriteOptions lazy_binary_options(
            const Fourcc fourcc,
            const std::uint64_t size) {
            return ChunkWriteOptions{
                .chunk_version = P3_CHUNK_VERSION,
                // Byte-plane + framed zstd of the CKPT/PPIS stream when size % 4
                // == 0; else framed zstd. Decompress (and unshuffle) before
                // LFKP/PPISP parse — byte-verbatim logical payload.
                .compression = Compression::ByteShuffleZstdFramed,
                .tensor_payload = fourcc == FOURCC_CKPT,
                .block_crcs = size >= BLOCK_CRC_REQUIRED_AT,
                .expected_stream_bytes = size,
            };
        }

        std::string payload_identity(const lfs::core::Uuid& node,
                                     const std::string_view fourcc) {
            return std::format("{}:{}", node.to_string(), fourcc);
        }

    } // namespace

    lfs::Result<void> preflight_first_save_destination(
        const std::filesystem::path& path,
        const bool allow_existing_destination_replacement) {
        std::error_code error;
        const bool exists = detail::project_fs::exists(path, error);
        if (error) {
            return fail<void>(
                lfs::ErrorCode::PermissionDenied,
                "The destination project could not be inspected.",
                std::format("filesystem::exists failed: {}", error.message()),
                "project.path");
        }
        if (!exists) {
            return {};
        }
        if (!allow_existing_destination_replacement) {
            return fail<void>(
                lfs::ErrorCode::AlreadyExists,
                "The destination project already exists.",
                "P3 first-save assembly refuses implicit replacement",
                "project.path");
        }
        auto existing = ProjectReader::open(path);
        if (!existing) {
            return lfs::Status::failure(std::move(existing).error());
        }
        const WriteCompatibility compatibility =
            existing->write_compatibility();
        if (!compatibility.safe) {
            return fail<void>(
                lfs::ErrorCode::Unsupported,
                "This project is read-only in the current LichtFeld version.",
                std::format(
                    "replacement refused before writing project bytes: {}",
                    compatibility.reasons.empty()
                        ? std::string{"unknown writer incompatibility"}
                        : compatibility.reasons.front()),
                "commit.write_compatibility");
        }
        return {};
    }

    struct MaterializedMaskFiles {
        std::atomic<bool> camera_mask{false};
        std::mutex mutex;
        std::filesystem::path directory;
        std::vector<std::filesystem::path> files;

        ~MaterializedMaskFiles() {
            std::error_code ignored;
            for (const auto& file : files)
                core::native_fs::remove(file, ignored);
            if (!directory.empty())
                core::native_fs::remove(directory, ignored); // Only our now-empty directory.
        }
    };

    struct LazyChunkValue::Impl {
        std::shared_ptr<MaterializedMaskFiles> mask_files = std::make_shared<MaterializedMaskFiles>();
        std::shared_ptr<ProjectReader> reader;
        std::optional<ChunkInfo> source;
        std::optional<CleanProof> proof;
        std::shared_ptr<const void> owned;
        std::span<const std::byte> owned_bytes;
        // A checkpoint compressed from a consumed payload, and its first
        // bytes for header peeks.
        std::shared_ptr<const PreparedChunk> prepared;
        std::vector<std::byte> prefix;
        // Cache of container-decompressed logical bytes for Zstd /
        // ByteShuffleZstd sources. visit_stream prefers a bounded decode
        // stream and does not populate this. read_at still materializes
        // compressed sources once.
        mutable std::shared_ptr<const std::vector<std::byte>> inflated;
        lfs::core::Uuid snapshot_uuid;

        [[nodiscard]] std::uint64_t size() const noexcept {
            if (owned) {
                return owned_bytes.size();
            }
            if (prepared) {
                return prepared->logical_bytes();
            }
            if (inflated) {
                return inflated->size();
            }
            return source ? source->uncompressed_bytes : 0;
        }

        [[nodiscard]] bool has_bytes() const noexcept {
            return owned || prepared || (reader && source);
        }

        [[nodiscard]] lfs::Result<std::span<const std::byte>>
        logical_owned_or_inflated() const {
            if (owned) {
                return std::span<const std::byte>(owned_bytes.data(),
                                                  owned_bytes.size());
            }
            if (inflated) {
                return std::span<const std::byte>(inflated->data(),
                                                  inflated->size());
            }
            if (prepared) {
                auto decoded = prepared->decode();
                if (!decoded) {
                    return std::move(decoded).error();
                }
                inflated = std::make_shared<const std::vector<std::byte>>(
                    std::move(*decoded));
                return std::span<const std::byte>(inflated->data(),
                                                  inflated->size());
            }
            if (!reader || !source) {
                return fail<std::span<const std::byte>>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The lazy chapter has no byte source.",
                    "Neither clean file range nor owned storage is available",
                    "lazy_chunk.source");
            }
            if (source->compression == Compression::Stored) {
                return fail<std::span<const std::byte>>(
                    lfs::ErrorCode::FailedPrecondition,
                    "Stored lazy chapters stream from the file.",
                    "logical_owned_or_inflated is for owned/compressed sources",
                    "lazy_chunk.compression");
            }
            auto decoded = reader->read_chunk(*source);
            if (!decoded) {
                return std::move(decoded).error();
            }
            inflated = std::make_shared<const std::vector<std::byte>>(
                std::move(*decoded));
            return std::span<const std::byte>(inflated->data(),
                                              inflated->size());
        }
    };

    LazyChunkValue::LazyChunkValue(std::unique_ptr<Impl> impl)
        : impl_(std::move(impl)) {}
    LazyChunkValue::LazyChunkValue(LazyChunkValue&&) noexcept = default;
    LazyChunkValue&
    LazyChunkValue::operator=(LazyChunkValue&&) noexcept = default;
    LazyChunkValue::~LazyChunkValue() = default;

    lfs::Result<LazyChunkValue>
    LazyChunkValue::from_owned(
        std::shared_ptr<const std::vector<std::byte>> bytes,
        const lfs::core::Uuid& snapshot_uuid) {
        const auto view = bytes ? std::span<const std::byte>(*bytes) : std::span<const std::byte>{};
        return from_owned(std::move(bytes), view, snapshot_uuid);
    }

    lfs::Result<LazyChunkValue>
    LazyChunkValue::from_owned(
        std::shared_ptr<const void> owner,
        const std::span<const std::byte> bytes,
        const lfs::core::Uuid& snapshot_uuid) {
        if (!owner || (!bytes.empty() && !bytes.data())) {
            return fail<LazyChunkValue>(
                lfs::ErrorCode::InvalidArgument,
                "The staged chapter storage is missing.",
                "LazyChunkValue requires an immutable owned byte source",
                "lazy_chunk.bytes");
        }
        if (snapshot_uuid.is_nil()) {
            return fail<LazyChunkValue>(
                lfs::ErrorCode::InvalidArgument,
                "The snapshot UUID cannot be null.",
                "Every owned training snapshot piece must carry one UUID",
                "lazy_chunk.snapshot_uuid");
        }
        auto impl = std::make_unique<Impl>();
        impl->owned = std::move(owner);
        impl->owned_bytes = bytes;
        impl->snapshot_uuid = snapshot_uuid;
        return LazyChunkValue(std::move(impl));
    }

    lfs::Result<LazyChunkValue>
    LazyChunkValue::from_owned(
        std::vector<std::byte> bytes,
        const lfs::core::Uuid& snapshot_uuid) {
        return from_owned(
            std::make_shared<const std::vector<std::byte>>(
                std::move(bytes)),
            snapshot_uuid);
    }

    lfs::Result<LazyChunkValue>
    LazyChunkValue::from_owned_checkpoint(
        SegmentedPayload bytes,
        const lfs::core::Uuid& snapshot_uuid) {
        if (bytes.size() == 0) {
            return fail<LazyChunkValue>(
                lfs::ErrorCode::InvalidArgument,
                "The staged checkpoint is empty.",
                "LazyChunkValue requires a non-empty CKPT payload",
                "lazy_chunk.bytes");
        }
        if (snapshot_uuid.is_nil()) {
            return fail<LazyChunkValue>(
                lfs::ErrorCode::InvalidArgument,
                "The snapshot UUID cannot be null.",
                "Every owned training snapshot piece must carry one UUID",
                "lazy_chunk.snapshot_uuid");
        }
        constexpr std::size_t PREFIX_BYTES = 4096;
        static_assert(sizeof(lfs::core::CheckpointHeader) <= PREFIX_BYTES);
        auto impl = std::make_unique<Impl>();
        impl->prefix.resize(std::min(bytes.size(), PREFIX_BYTES));
        bytes.read(0, impl->prefix);
        const auto options = lazy_binary_options(FOURCC_CKPT, bytes.size());
        auto prepared = ProjectWriter::prepare_chunk(std::move(bytes), options);
        if (!prepared) {
            return std::move(prepared).error();
        }
        impl->prepared = std::make_shared<const PreparedChunk>(std::move(*prepared));
        impl->snapshot_uuid = snapshot_uuid;
        return LazyChunkValue(std::move(impl));
    }

    lfs::Result<LazyChunkValue> LazyChunkValue::share() const {
        if (!impl_ || !impl_->has_bytes()) {
            return fail<LazyChunkValue>(
                lfs::ErrorCode::FailedPrecondition,
                "The lazy chapter has no byte source.",
                "Neither clean file range nor owned storage is available",
                "lazy_chunk.source");
        }
        auto clone = std::make_unique<Impl>();
        clone->reader = impl_->reader;
        clone->source = impl_->source;
        clone->proof = impl_->proof;
        clone->owned = impl_->owned;
        clone->owned_bytes = impl_->owned_bytes;
        clone->prepared = impl_->prepared;
        clone->prefix = impl_->prefix;
        clone->snapshot_uuid = impl_->snapshot_uuid;
        clone->mask_files = impl_->mask_files;
        return LazyChunkValue(std::move(clone));
    }

    std::uint64_t LazyChunkValue::size() const noexcept {
        return impl_->size();
    }

    const lfs::core::Uuid&
    LazyChunkValue::snapshot_uuid() const noexcept {
        return impl_->snapshot_uuid;
    }

    bool LazyChunkValue::is_clean_reference() const noexcept {
        return impl_->reader && impl_->source && impl_->proof &&
               !impl_->owned && !impl_->prepared;
    }

    void LazyChunkValue::drop_clean_proof_for_testing() noexcept {
        impl_->proof.reset();
    }

    lfs::Result<void>
    LazyChunkValue::read_at(
        const std::uint64_t offset,
        const std::span<std::byte> destination) const {
        const auto total = size();
        if (offset > total ||
            destination.size() > total - offset) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The lazy chapter window is out of bounds.",
                std::format(
                    "offset {} + size {} exceeds chapter size {}",
                    offset, destination.size(), total),
                "lazy_chunk.window");
        }
        if (destination.empty()) {
            return {};
        }
        if (impl_->owned) {
            std::memcpy(
                destination.data(),
                impl_->owned_bytes.data() + offset,
                destination.size());
            return {};
        }
        if (impl_->prepared) {
            if (offset + destination.size() <= impl_->prefix.size()) {
                std::memcpy(destination.data(), impl_->prefix.data() + offset,
                            destination.size());
                return {};
            }
            auto logical = impl_->logical_owned_or_inflated();
            if (!logical) {
                return lfs::Result<void>::failure(std::move(logical).error());
            }
            std::memcpy(destination.data(), logical->data() + offset,
                        destination.size());
            return {};
        }
        if (!impl_->reader || !impl_->source) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The lazy chapter has no byte source.",
                "Neither clean file range nor owned storage is available",
                "lazy_chunk.source");
        }
        // Stored: random-access on file payload. Compressed: inflate once
        // (and unshuffle for ByteShuffleZstd) then slice.
        if (impl_->source->compression == Compression::Stored) {
            return impl_->reader->read_stored_at(
                *impl_->source, offset, destination);
        }
        auto logical = impl_->logical_owned_or_inflated();
        if (!logical) {
            return lfs::Result<void>::failure(std::move(logical).error());
        }
        std::memcpy(
            destination.data(), logical->data() + offset, destination.size());
        return {};
    }

    lfs::Result<void>
    LazyChunkValue::visit_stream(
        const StreamVisitor& visitor) const {
        if (!visitor) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The lazy chapter visitor is empty.",
                "visit_stream requires a callable",
                "lazy_chunk.visitor");
        }
        if (impl_->owned) {
            SpanStreambuf buffer(std::span<const std::byte>(
                impl_->owned_bytes.data(), impl_->owned_bytes.size()));
            std::istream stream(&buffer);
            return visitor(stream, impl_->owned_bytes.size());
        }
        if (impl_->prepared) {
            auto logical = impl_->logical_owned_or_inflated();
            if (!logical) {
                return lfs::Result<void>::failure(std::move(logical).error());
            }
            SpanStreambuf buffer(*logical);
            std::istream stream(&buffer);
            return visitor(stream, logical->size());
        }
        if (!impl_->reader || !impl_->source) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The lazy chapter has no byte source.",
                "Neither clean file range nor owned storage is available",
                "lazy_chunk.source");
        }
        if (impl_->inflated) {
            SpanStreambuf buffer(std::span<const std::byte>(
                impl_->inflated->data(), impl_->inflated->size()));
            std::istream stream(&buffer);
            return visitor(stream, impl_->inflated->size());
        }
        if (impl_->source->compression == Compression::Stored ||
            impl_->source->compression == Compression::ZstdFramed ||
            impl_->source->compression == Compression::ByteShuffleZstdFramed) {
            auto bounded =
                impl_->reader->open_bounded_stream(*impl_->source);
            if (!bounded) {
                return lfs::Result<void>::failure(
                    std::move(bounded).error());
            }
            return visitor(bounded->stream(), bounded->size());
        }
        auto logical = impl_->logical_owned_or_inflated();
        if (!logical) {
            return lfs::Result<void>::failure(std::move(logical).error());
        }
        SpanStreambuf buffer(*logical);
        std::istream stream(&buffer);
        return visitor(stream, logical->size());
    }

    lfs::Result<void>
    LazyChunkValue::visit_materialized(
        const StreamVisitor& visitor,
        MaterializeRetirementSink* retirement) const {
        if (!impl_->owned && impl_->reader && impl_->source &&
            !impl_->inflated &&
            (impl_->source->compression == Compression::Stored ||
             impl_->source->compression == Compression::ZstdFramed ||
             impl_->source->compression ==
                 Compression::ByteShuffleZstdFramed)) {
            const std::uint64_t materialize_max =
                detail::preferred_materialized_bytes_for(*impl_->source);
            if (impl_->source->stored_bytes <= materialize_max &&
                impl_->source->uncompressed_bytes <= materialize_max) {
                if (!visitor) {
                    return fail<void>(
                        lfs::ErrorCode::InvalidArgument,
                        "The lazy chapter visitor is empty.",
                        "visit_materialized requires a callable",
                        "lazy_chunk.visitor");
                }
                return impl_->reader->visit_materialized_chunk(
                    *impl_->source,
                    [&](const std::span<const std::byte> bytes)
                        -> lfs::Result<void> {
                        SpanStreambuf buffer(bytes);
                        std::istream stream(&buffer);
                        return visitor(stream, bytes.size());
                    },
                    retirement);
            }
        }
        return visit_stream(visitor);
    }

    lfs::Result<void>
    LazyChunkValue::peek_prefix(
        const std::span<std::byte> destination) const {
        const auto total = size();
        if (destination.size() > total) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The lazy chapter window is out of bounds.",
                std::format(
                    "prefix size {} exceeds chapter size {}",
                    destination.size(), total),
                "lazy_chunk.window");
        }
        if (destination.empty()) {
            return {};
        }
        if (impl_->owned) {
            std::memcpy(
                destination.data(), impl_->owned_bytes.data(), destination.size());
            return {};
        }
        if (impl_->prepared) {
            if (destination.size() <= impl_->prefix.size()) {
                std::memcpy(destination.data(), impl_->prefix.data(), destination.size());
                return {};
            }
            auto logical = impl_->logical_owned_or_inflated();
            if (!logical) {
                return lfs::Result<void>::failure(std::move(logical).error());
            }
            std::memcpy(destination.data(), logical->data(), destination.size());
            return {};
        }
        if (impl_->inflated) {
            std::memcpy(
                destination.data(), impl_->inflated->data(),
                destination.size());
            return {};
        }
        if (!impl_->reader || !impl_->source) {
            return fail<void>(
                lfs::ErrorCode::FailedPrecondition,
                "The lazy chapter has no byte source.",
                "Neither clean file range nor owned storage is available",
                "lazy_chunk.source");
        }
        if (impl_->source->compression == Compression::Stored ||
            impl_->source->compression == Compression::ZstdFramed ||
            impl_->source->compression ==
                Compression::ByteShuffleZstdFramed) {
            return impl_->reader->read_logical_prefix(
                *impl_->source, destination);
        }
        auto logical = impl_->logical_owned_or_inflated();
        if (!logical) {
            return lfs::Result<void>::failure(std::move(logical).error());
        }
        std::memcpy(
            destination.data(), logical->data(), destination.size());
        return {};
    }

    struct ProjectHydrationPlan::Impl {
        lfs::core::Scene* destination = nullptr;
        std::unique_ptr<lfs::core::Scene> staged_scene;
        ProjectDocumentHydrationReport report;
    };

    struct ProjectDocument::Impl {
        struct SourceRow {
            ChunkInfo info;
            CleanProof proof;
            bool opaque = false;

            [[nodiscard]] lfs::Result<void>
            reuse(ProjectWriter& writer) const {
                return writer.reuse_if_clean(
                    proof, proof.mutation_epoch());
            }

            [[nodiscard]] lfs::Result<void>
            carry_opaque(ProjectWriter& writer) const {
                return writer.carry_forward_opaque(
                    info, proof, proof.mutation_epoch());
            }
        };

        lfs::core::Uuid project_uuid;
        ProjectChapter project;
        ReferencesChapter references;
        SceneGraphChapter scene_graph;
        SelectionChapter selection;
        ParametersChapter parameters;
        GuiLayoutChapter gui_layout;
        ViewSessionChapter view;
        ShaderLibraryChapter shaders;
        EditorSessionChapter editor;
        SequencerSessionChapter sequencer;
        NodesSessionChapter nodes;
        MetricsChapter metrics;

        std::unordered_map<lfs::core::Uuid, SplatChapterPayload> splats;
        std::unordered_map<lfs::core::Uuid, PointCloudPayload> point_clouds;
        std::unordered_map<lfs::core::Uuid, MeshPayload> meshes;
        std::unordered_map<lfs::core::Uuid, std::shared_ptr<const lfs::core::CollisionVolume>> collisions;
        std::unordered_map<lfs::core::Uuid, LazyChunkValue> checkpoints;
        std::unordered_map<lfs::core::Uuid, LazyChunkValue> ppisp_payloads;
        std::unordered_map<lfs::core::Uuid, LazyChunkValue> dataset_sources;
        std::unordered_map<lfs::core::Uuid, LazyChunkValue> sfm_observations;

        std::optional<std::filesystem::path> source_path;
        std::shared_ptr<ProjectReader> source_reader;
        std::uint64_t generation = 0;
        std::map<ChunkKey, SourceRow, ChunkKeyLess> source_rows;
        std::set<ChunkKey, ChunkKeyLess> lazy_source_keys;
        std::set<ChunkKey, ChunkKeyLess> deferred_geometry_keys;
        std::map<ChunkKey, Hash128, ChunkKeyLess> content_hashes;
        std::set<ChunkKey, ChunkKeyLess> dirty;
        std::set<ChunkKey, ChunkKeyLess>
            recovery_autosave_live_keys;
        std::set<ChunkKey, ChunkKeyLess>
            recovery_autosave_tombstones;
        // Chapters normalized while loading must be materialized on the next
        // save instead of reusing their original clean byte spans. This is
        // intentionally separate from user-visible dirty state: accepting a
        // legacy document must not create a save prompt by itself.
        std::set<ChunkKey, ChunkKeyLess> normalized_source_keys;
        std::uint64_t dirty_epoch = 0;
        bool missing_opaque_preservation_capability = false;
        bool missing_retained_json_capability = false;
        mutable std::vector<ProjectDocumentDegradedState>
            degraded_states;

        [[nodiscard]] ChunkKey key(const Fourcc fourcc) const {
            return singleton_key(fourcc, project_uuid);
        }

        // A captured checkpoint carries the preference at its training safe
        // point. Other saves use the active PRMS preference.
        [[nodiscard]] lfs::Result<bool> keep_all_checkpoints(const ProjectDocumentSaveOptions& options) const {
            if (options.keep_all_checkpoints)
                return *options.keep_all_checkpoints;
            const auto strategy = parameters.dom().get<std::string>("active_strategy");
            if (!strategy)
                return false;
            return parameters.checkpoint_retention(*strategy);
        }

        // Only a newly captured checkpoint replaces the durable training binding.
        // A rebind, a metadata save, or a different model preserves all history.
        // The source's scene is found under the document's own project UUID.
        [[nodiscard]] lfs::Result<std::optional<ChunkKey>>
        superseded_checkpoint(const std::optional<lfs::core::Uuid>& bound) const {
            if (!source_reader || !bound || source_reader->find(FOURCC_CKPT, *bound))
                return std::optional<ChunkKey>{};
            const auto* old_scene = source_reader->find(key(FOURCC_SCNG));
            if (!old_scene)
                return std::optional<ChunkKey>{};
            auto bytes = source_reader->read_chunk(*old_scene);
            if (!bytes)
                return std::move(bytes).error();
            auto scene = SceneGraphChapter::from_bytes(*bytes);
            if (!scene)
                return std::move(scene).error();
            auto old_model = scene->training_model_uuid();
            auto new_model = scene_graph.training_model_uuid();
            auto old_nodes = scene->nodes();
            auto new_nodes = scene_graph.nodes();
            if (!old_model)
                return std::move(old_model).error();
            if (!new_model)
                return std::move(new_model).error();
            if (!old_nodes)
                return std::move(old_nodes).error();
            if (!new_nodes)
                return std::move(new_nodes).error();
            std::optional<ChunkKey> superseded;
            if (*old_model && *old_model == *new_model) {
                for (const auto& node : *old_nodes) {
                    if (node.uuid != **old_model || !node.payload || node.payload->fourcc != "CKPT")
                        continue;
                    const ChunkKey old_key{FOURCC_CKPT, node.payload->instance_uuid};
                    const bool still_bound = std::ranges::any_of(*new_nodes, [&](const auto& current) {
                        return current.payload && current.payload->fourcc == "CKPT" &&
                               current.payload->instance_uuid == old_key.instance_uuid;
                    });
                    if (!still_bound && source_reader->find(old_key))
                        superseded = old_key;
                }
            }
            return superseded;
        }

        void mark(const Fourcc fourcc) {
            dirty.insert(key(fourcc));
            ++dirty_epoch;
        }

        [[nodiscard]] std::shared_ptr<const SfmObservationChapterSource> sfm_observation_source() const {
            if (sfm_observations.empty())
                return {};
            auto source = SfmObservationChapterSource::open(sfm_observations.begin()->second);
            if (!source) {
                LOG_WARN("SfM observations unavailable: {}", lfs::format_for_developer(source.error()));
                return {};
            }
            return std::move(*source);
        }

        [[nodiscard]] lfs::Result<std::shared_ptr<const lfs::core::CollisionVolume>>
        decode_collision(const lfs::core::Uuid& uuid, std::span<const std::byte> bytes) try {
            auto volume = decodeCollision(bytes);
            collisions.emplace(uuid, volume);
            deferred_geometry_keys.erase({FOURCC_COLV, uuid});
            return volume;
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): decoding stays inside the project Result boundary.
            return fail<std::shared_ptr<const lfs::core::CollisionVolume>>(
                dynamic_cast<const std::bad_alloc*>(&error) ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::DataLoss,
                "A collision payload could not be decoded.", error.what(), "COLV",
                dynamic_cast<const std::bad_alloc*>(&error) ? "selection.operation_failed_generic" : "collision.data_invalid");
        }

        [[nodiscard]] lfs::Result<std::shared_ptr<const lfs::core::CollisionVolume>>
        resolve_collision(const lfs::core::Uuid& uuid) {
            if (const auto found = collisions.find(uuid); found != collisions.end())
                return found->second;
            const ChunkKey key{FOURCC_COLV, uuid};
            const auto row = source_rows.find(key);
            if (!source_reader || !deferred_geometry_keys.contains(key) || row == source_rows.end())
                return fail<std::shared_ptr<const lfs::core::CollisionVolume>>(
                    lfs::ErrorCode::DataLoss, "A saved collision payload is missing.",
                    std::format("COLV instance {} is unavailable", uuid.to_string()), "COLV.instance_uuid", "collision.data_invalid");
            auto bytes = source_reader->read_chunk(row->second.info);
            if (!bytes)
                return std::move(bytes).error().with_context("read collision payload", LFS_SOURCE_SITE_CURRENT(),
                                                             lfs::SmallFields{}.add("message_key", std::string_view("collision.data_invalid")));
            return decode_collision(uuid, *bytes);
        }

        void mark(const Fourcc fourcc, const lfs::core::Uuid& instance_uuid) {
            dirty.insert(ChunkKey{
                .fourcc = fourcc,
                .instance_uuid = instance_uuid,
            });
            ++dirty_epoch;
        }

        [[nodiscard]] bool dirty_or_new(const ChunkKey& chunk_key) const {
            return dirty.contains(chunk_key) ||
                   normalized_source_keys.contains(chunk_key) ||
                   !source_rows.contains(chunk_key);
        }

        [[nodiscard]] lfs::Result<void>
        validate(const ProjectChapter& candidate_project,
                 const std::map<ChunkKey, Hash128, ChunkKeyLess>& hashes) const {
            const auto validate_started =
                std::chrono::steady_clock::now();
            degraded_states.clear();
            auto manifest = candidate_project.manifest();
            auto manifest_uuid = candidate_project.project_uuid();
            auto created = candidate_project.created_at_unix_ns();
            auto modified = candidate_project.modified_at_unix_ns();
            auto dataset_reference = candidate_project.dataset_reference();
            auto lineage = candidate_project.project_lineage();
            auto georeference = candidate_project.georeference();
            const auto proj_fields_at =
                std::chrono::steady_clock::now();
            auto decisions = candidate_project.embed_decisions();
            const auto decisions_at =
                std::chrono::steady_clock::now();
            auto provenance = candidate_project.provenance();
            const auto provenance_at =
                std::chrono::steady_clock::now();
            auto embedded = candidate_project.embedded_payload_provenance();
            const auto embedded_at =
                std::chrono::steady_clock::now();
            if (!manifest) {
                return lfs::Result<void>::failure(std::move(manifest).error());
            }
            if (!manifest_uuid) {
                return lfs::Result<void>::failure(
                    std::move(manifest_uuid).error());
            }
            if (!created) {
                return lfs::Result<void>::failure(std::move(created).error());
            }
            if (!modified) {
                return lfs::Result<void>::failure(std::move(modified).error());
            }
            if (!dataset_reference) {
                return lfs::Result<void>::failure(
                    std::move(dataset_reference).error());
            }
            if (!lineage) {
                return lfs::Result<void>::failure(std::move(lineage).error());
            }
            if (!georeference) {
                return lfs::Result<void>::failure(
                    std::move(georeference).error());
            }
            if (!decisions) {
                return lfs::Result<void>::failure(std::move(decisions).error());
            }
            if (!provenance) {
                return lfs::Result<void>::failure(
                    std::move(provenance).error());
            }
            if (!embedded) {
                return lfs::Result<void>::failure(std::move(embedded).error());
            }
            if (*manifest_uuid != project_uuid) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "The project UUID does not match the container.",
                    std::format("PROJ UUID {} differs from superblock UUID {}",
                                manifest_uuid->to_string(),
                                project_uuid.to_string()),
                    "PROJ.project_uuid");
            }
            if (*created == 0 || *modified == 0 || *modified < *created) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "The project timestamps are invalid.",
                    "created_at and modified_at must be non-zero and monotonic",
                    "PROJ.timestamps");
            }
            const auto proj_checks_at =
                std::chrono::steady_clock::now();

            auto reference_rows = references.records();
            if (!reference_rows) {
                return lfs::Result<void>::failure(
                    std::move(reference_rows).error());
            }
            std::unordered_map<lfs::core::Uuid, const ReferenceRecord*>
                references_by_uuid;
            for (const auto& record : *reference_rows) {
                references_by_uuid.emplace(record.uuid, &record);
            }
            if (*dataset_reference &&
                !references_by_uuid.contains(**dataset_reference)) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "The project dataset reference is missing.",
                    std::format("PROJ dataset reference {} has no REFS row",
                                (**dataset_reference).to_string()),
                    "PROJ.dataset_reference");
            }
            const auto refs_at =
                std::chrono::steady_clock::now();

            if (auto hierarchy = scene_graph.validate_hierarchy(); !hierarchy) {
                return hierarchy;
            }
            auto nodes = scene_graph.nodes();
            auto training = scene_graph.training_model_uuid();
            if (!nodes) {
                return lfs::Result<void>::failure(std::move(nodes).error());
            }
            if (!training) {
                return lfs::Result<void>::failure(std::move(training).error());
            }
            const auto scng_at =
                std::chrono::steady_clock::now();
            for (const auto& node : *nodes) {
                if (node.camera && node.camera->mask_asset_uuid &&
                    !dataset_sources.contains(*node.camera->mask_asset_uuid)) {
                    return fail<void>(lfs::ErrorCode::DataLoss,
                                      "A saved camera mask is missing.",
                                      "SCNG camera mask has no DSRC payload", "SCNG.camera.mask_asset_uuid");
                }
                if (node.camera && node.camera->mask_asset_uuid)
                    dataset_sources.at(*node.camera->mask_asset_uuid).impl_->mask_files->camera_mask.store(true, std::memory_order_relaxed);
            }
            auto pending = parameters.snapshot();
            if (!pending) {
                return lfs::Result<void>::failure(std::move(pending).error());
            }
            const auto prms_at =
                std::chrono::steady_clock::now();
            if (auto valid = gui_layout.validate(); !valid) {
                return valid;
            }
            if (auto valid = view.validate(); !valid) {
                return valid;
            }
            if (auto valid = shaders.validate(); !valid)
                return valid;
            if (auto valid = editor.validate(); !valid) {
                return valid;
            }
            if (auto valid = sequencer.validate(); !valid) {
                return valid;
            }
            if (auto valid = this->nodes.validate(); !valid) {
                return valid;
            }
            if (auto valid = metrics.validate(); !valid) {
                return valid;
            }
            auto session_bindings =
                session_reference_bindings(
                    view, sequencer);
            if (!session_bindings) {
                return lfs::Result<void>::failure(
                    std::move(session_bindings).error());
            }
            const auto session_at =
                std::chrono::steady_clock::now();
            auto reverse = build_reverse_reference_index(
                *reference_rows, candidate_project, *nodes, *pending,
                *session_bindings);
            if (!reverse) {
                return lfs::Result<void>::failure(
                    std::move(reverse).error());
            }
            const auto reverse_index_at =
                std::chrono::steady_clock::now();
            if (auto valid = validate_selection_chapter(selection); !valid) {
                return valid;
            }
            const auto selm_at =
                std::chrono::steady_clock::now();

            std::unordered_map<lfs::core::Uuid, const SceneNodeRecord*> nodes_by_uuid;
            nodes_by_uuid.reserve(nodes->size());
            for (const auto& node : *nodes) {
                nodes_by_uuid.emplace(node.uuid, &node);
            }
            const auto parse_session_uuid =
                [](const JsonChapterDom::Json& value,
                   const std::string_view field)
                -> lfs::Result<lfs::core::Uuid> {
                if (!value.is_string()) {
                    return fail<lfs::core::Uuid>(
                        lfs::ErrorCode::DataLoss,
                        "A session camera UUID has the wrong type.",
                        "Camera identities use canonical UUID strings",
                        field);
                }
                const auto parsed = lfs::core::Uuid::from_string(
                    value.get<std::string>());
                if (!parsed || parsed->is_nil()) {
                    return fail<lfs::core::Uuid>(
                        lfs::ErrorCode::DataLoss,
                        "A session camera UUID is invalid.",
                        "Camera identities must be canonical and non-null",
                        field);
                }
                return *parsed;
            };

            if (const auto active_camera =
                    view.dom().get_json("active_camera_uuid");
                active_camera && !active_camera->is_null()) {
                auto uuid = parse_session_uuid(
                    *active_camera, "VIEW.active_camera_uuid");
                if (!uuid) {
                    return lfs::Result<void>::failure(
                        std::move(uuid).error());
                }
                const auto found = nodes_by_uuid.find(*uuid);
                if (found == nodes_by_uuid.end() ||
                    found->second->type != "camera") {
                    degraded_states.push_back(
                        ProjectDocumentDegradedState::MissingActiveCamera);
                }
            }

            if (const auto timeline =
                    sequencer.dom().get_json("timeline");
                timeline && timeline->is_object()) {
                const auto keyframes = timeline->find("keyframes");
                if (keyframes != timeline->end() &&
                    keyframes->is_array()) {
                    for (const auto& keyframe : *keyframes) {
                        if (!keyframe.is_object()) {
                            continue;
                        }
                        const auto camera =
                            keyframe.find("camera_uuid");
                        if (camera == keyframe.end() ||
                            camera->is_null()) {
                            continue;
                        }
                        auto uuid = parse_session_uuid(
                            *camera,
                            "SEQR.timeline.keyframes.camera_uuid");
                        if (!uuid) {
                            return lfs::Result<void>::failure(
                                std::move(uuid).error());
                        }
                        const auto found = nodes_by_uuid.find(*uuid);
                        if (found == nodes_by_uuid.end() ||
                            found->second->type != "camera") {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "A sequencer keyframe references a missing camera.",
                                std::format(
                                    "SEQR camera {} is absent from SCNG",
                                    uuid->to_string()),
                                "SEQR.timeline.keyframes.camera_uuid");
                        }
                    }
                }
            }

            bool missing_ply_owner = false;
            std::unordered_map<lfs::core::Uuid, lfs::core::Uuid> sequence_frame_owners;
            if (const auto clips =
                    sequencer.dom().get_json("ply_sequences");
                clips && clips->is_array()) {
                for (const auto& clip : *clips) {
                    if (!clip.is_object()) {
                        continue;
                    }
                    const auto owner = clip.find("node_uuid");
                    if (owner == clip.end() || owner->is_null()) {
                        continue;
                    }
                    auto uuid = parse_session_uuid(
                        *owner, "SEQR.ply_sequences.node_uuid");
                    if (!uuid) {
                        return lfs::Result<void>::failure(
                            std::move(uuid).error());
                    }
                    if (!nodes_by_uuid.contains(*uuid)) {
                        missing_ply_owner = true;
                        continue;
                    }
                    if (const auto frames = clip.find("frames"); frames != clip.end() && frames->is_array()) {
                        for (const auto& frame : *frames) {
                            if (!frame.is_object())
                                continue;
                            const auto id = frame.find("node_uuid");
                            if (id == frame.end() || !id->is_string())
                                continue;
                            const auto frame_uuid = lfs::core::Uuid::from_string(id->get<std::string>());
                            const auto locator = frame.value("locator", std::string{});
                            if (!frame_uuid || frame_uuid->is_nil() || !isPortablePlySequenceLocator(locator))
                                continue;
                            if (!sequence_frame_owners.emplace(*frame_uuid, *uuid).second)
                                return fail<void>(lfs::ErrorCode::DataLoss, "A PLY frame belongs to more than one sequence entry.",
                                                  frame_uuid->to_string(), "SEQR.ply_sequences.frames");
                        }
                    }
                }
            }
            if (missing_ply_owner) {
                degraded_states.push_back(
                    ProjectDocumentDegradedState::MissingPlySequenceNode);
            }

            for (const auto& selected : selection.selected_node_uuids()) {
                if (!nodes_by_uuid.contains(selected)) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "The saved node selection has a missing owner.",
                        std::format("SELM selected node {} is absent from SCNG",
                                    selected.to_string()),
                        "SELM.selected_node_uuids");
                }
            }
            for (const auto& slice : selection.slices()) {
                const auto found = nodes_by_uuid.find(slice.node_uuid);
                if (found == nodes_by_uuid.end()) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A saved selection mask has a missing owner.",
                        std::format("SELM slice {} is absent from SCNG",
                                    slice.node_uuid.to_string()),
                        "SELM.slices.node_uuid");
                }
                const bool compatible =
                    (slice.domain == lfs::core::SelectionDomain::Splat &&
                     found->second->type == "splat") ||
                    (slice.domain ==
                         lfs::core::SelectionDomain::PointCloud &&
                     found->second->type == "pointcloud");
                if (!compatible) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A saved selection mask has the wrong geometry domain.",
                        std::format("SELM slice {} domain does not match SCNG type {}",
                                    slice.node_uuid.to_string(),
                                    found->second->type),
                        "SELM.slices.domain");
                }
            }
            const auto owners_at =
                std::chrono::steady_clock::now();

            std::unordered_map<std::string, const EmbeddedPayloadProvenance*>
                embedded_by_payload;
            embedded_by_payload.reserve(embedded->size());
            for (const auto& record : *embedded) {
                const auto identity =
                    payload_identity(record.node_uuid, record.fourcc);
                if (!embedded_by_payload.emplace(identity, &record).second) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "Embedded payload provenance is duplicated.",
                        std::format("PROJ has multiple provenance triples for {}",
                                    identity),
                        "PROJ.embedded_payloads");
                }
            }

            struct EmbedDecisionKey {
                lfs::core::Uuid node_uuid;
                std::string payload_fourcc;
                std::string decision;
                std::optional<lfs::core::Uuid> reference_uuid;

                bool operator==(const EmbedDecisionKey&) const = default;
            };
            struct EmbedDecisionKeyHash {
                std::size_t operator()(const EmbedDecisionKey& key) const {
                    std::size_t hash = std::hash<lfs::core::Uuid>{}(key.node_uuid);
                    const auto mix = [&](const std::size_t value) {
                        hash ^= value + 0x9e3779b9 + (hash << 6) + (hash >> 2);
                    };
                    mix(std::hash<std::string>{}(key.payload_fourcc));
                    mix(std::hash<std::string>{}(key.decision));
                    mix(key.reference_uuid
                            ? std::hash<lfs::core::Uuid>{}(*key.reference_uuid)
                            : 0);
                    return hash;
                }
            };
            std::unordered_map<EmbedDecisionKey, std::size_t,
                               EmbedDecisionKeyHash>
                decision_counts;
            decision_counts.reserve(decisions->size());
            for (const auto& decision : *decisions) {
                ++decision_counts[EmbedDecisionKey{
                    .node_uuid = decision.node_uuid,
                    .payload_fourcc = decision.payload_fourcc,
                    .decision = decision.decision,
                    .reference_uuid = decision.reference_uuid,
                }];
            }

            const auto require_decision =
                [&](const SceneNodeRecord& node,
                    const std::string_view expected_decision)
                -> lfs::Result<void> {
                if (!node.payload) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A geometry node is missing its payload binding.",
                        std::format("SCNG node {} has no payload binding",
                                    node.uuid.to_string()),
                        "SCNG.nodes.payload");
                }
                const auto found = decision_counts.find(EmbedDecisionKey{
                    .node_uuid = node.uuid,
                    .payload_fourcc = node.payload->fourcc,
                    .decision = std::string(expected_decision),
                    .reference_uuid = node.payload->reference_uuid,
                });
                const auto matching =
                    found == decision_counts.end() ? 0 : found->second;
                if (matching != 1) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "The payload decision log disagrees with the scene.",
                        std::format(
                            "SCNG node {} requires exactly one matching '{}' "
                            "PROJ decision, found {}",
                            node.uuid.to_string(), expected_decision, matching),
                        "PROJ.embed_decisions");
                }
                return {};
            };

            std::set<ChunkKey, ChunkKeyLess> bound_embedded;
            std::optional<lfs::core::Uuid> bound_checkpoint;
            for (const auto& node : *nodes) {
                if (node.collision.has_value() != (node.type == "collision") ||
                    (node.collision && (node.payload || (!collisions.contains(*node.collision) &&
                                                         !deferred_geometry_keys.contains({FOURCC_COLV, *node.collision}))))) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss, "A collision payload is missing or incorrectly bound.",
                        std::format("SCNG node {} requires an existing COLV instance", node.uuid.to_string()),
                        "SCNG.nodes.collision");
                }
                if (node.collision)
                    bound_embedded.insert({FOURCC_COLV, *node.collision});
                const bool geometry =
                    node.type == "splat" || node.type == "pointcloud" ||
                    node.type == "mesh";
                if (!geometry) {
                    continue;
                }
                if (!node.payload) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A geometry node is missing its payload binding.",
                        std::format("SCNG node {} type {} has no payload",
                                    node.uuid.to_string(), node.type),
                        "SCNG.nodes.payload");
                }
                const auto& binding = *node.payload;
                const bool is_training = *training && node.uuid == **training;
                if (is_training) {
                    if (node.type != "splat" || binding.fourcc != "CKPT") {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "The training model has the wrong payload authority.",
                            "Training splats bind to CKPT and never to SPLT",
                            "SCNG.training_model_uuid");
                    }
                    if (binding.instance_uuid.is_nil() ||
                        binding.reference_uuid ||
                        !checkpoints.contains(binding.instance_uuid)) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "The training checkpoint payload is missing.",
                            std::format(
                                "SCNG training node {} binds CKPT instance {}, "
                                "but that exact chapter is unavailable",
                                node.uuid.to_string(),
                                binding.instance_uuid.to_string()),
                            "CKPT.instance_uuid");
                    }
                    bound_checkpoint = binding.instance_uuid;
                    continue;
                }

                if (binding.fourcc == "SEQR") {
                    const auto frame = sequence_frame_owners.find(node.uuid);
                    if (node.type != "splat" || node.payload_diverged || binding.source_kind != "ply_sequence_frame" ||
                        binding.reference_uuid || frame == sequence_frame_owners.end() ||
                        node.parent_uuid != frame->second || binding.instance_uuid != frame->second) {
                        return fail<void>(lfs::ErrorCode::DataLoss, "A streamed PLY frame has no matching sequence.",
                                          node.uuid.to_string(), "SCNG.nodes.payload");
                    }
                    continue;
                }
                if (node.type == "splat" && binding.fourcc == "DSRC" &&
                    (binding.source_kind == "ply" || binding.source_kind == "sog" ||
                     binding.source_kind == "ssog" || binding.source_kind == "spz") &&
                    binding.instance_uuid == node.uuid && !binding.reference_uuid && dataset_sources.contains(node.uuid)) {
                    continue;
                }
                Fourcc fourcc{};
                if (node.type == "splat" && binding.fourcc == "SPLT") {
                    fourcc = FOURCC_SPLT;
                } else if (node.type == "pointcloud" &&
                           binding.fourcc == "PCLD") {
                    fourcc = FOURCC_PCLD;
                } else if (node.type == "mesh" &&
                           binding.fourcc == "MESH") {
                    fourcc = FOURCC_MESH;
                } else if (node.type == "splat" &&
                           binding.fourcc == "REFS" &&
                           (binding.source_kind == "rad" ||
                            binding.source_kind == "tiles3d") &&
                           binding.reference_uuid &&
                           *binding.reference_uuid ==
                               binding.instance_uuid &&
                           references_by_uuid.contains(
                               *binding.reference_uuid) &&
                           !node.payload_diverged) {
                    if (auto decision = require_decision(node, "external");
                        !decision) {
                        return decision;
                    }
                    continue;
                } else {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "A scene geometry payload binding is invalid.",
                        std::format("SCNG node {} type {} binds to {} ({})",
                                    node.uuid.to_string(), node.type,
                                    binding.fourcc, binding.source_kind),
                        "SCNG.nodes.payload");
                }
                if (binding.instance_uuid != node.uuid ||
                    binding.reference_uuid) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "An embedded geometry payload has the wrong identity.",
                        "SPLT/PCLD/MESH instance UUID must equal the node UUID "
                        "and carry no external reference",
                        "SCNG.nodes.payload.instance_uuid");
                }
                const ChunkKey chunk_key{
                    .fourcc = fourcc,
                    .instance_uuid = node.uuid,
                };
                const bool exists =
                    (fourcc == FOURCC_SPLT && splats.contains(node.uuid)) ||
                    (fourcc == FOURCC_PCLD &&
                     point_clouds.contains(node.uuid)) ||
                    (fourcc == FOURCC_MESH && meshes.contains(node.uuid)) ||
                    deferred_geometry_keys.contains(chunk_key);
                const auto hash = hashes.find(chunk_key);
                if (!exists || hash == hashes.end()) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "An embedded geometry payload is missing.",
                        std::format("{} instance {} is not available",
                                    binding.fourcc, node.uuid.to_string()),
                        "SCNG.nodes.payload");
                }
                if (auto decision = require_decision(node, "embedded");
                    !decision) {
                    return decision;
                }
                const auto provenance_record =
                    embedded_by_payload.find(
                        payload_identity(node.uuid, binding.fourcc));
                if (provenance_record == embedded_by_payload.end() ||
                    provenance_record->second->content_xxh3_128 !=
                        hash->second) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "Embedded payload provenance is missing or stale.",
                        std::format(
                            "{} instance {} requires an import locator, import "
                            "fingerprint, and matching XXH3-128 content hash",
                            binding.fourcc, node.uuid.to_string()),
                        "PROJ.embedded_payloads");
                }
                bound_embedded.insert(chunk_key);
            }

            const auto ensure_all_bound =
                [&](const auto& payloads, const Fourcc fourcc,
                    const std::string_view name) -> lfs::Result<void> {
                for (const auto& [uuid, ignored] : payloads) {
                    (void)ignored;
                    if (!bound_embedded.contains(
                            ChunkKey{.fourcc = fourcc,
                                     .instance_uuid = uuid})) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "An embedded payload has no scene owner.",
                            std::format("{} instance {} has no matching SCNG node",
                                        name, uuid.to_string()),
                            "SCNG.nodes.payload");
                    }
                }
                return {};
            };
            if (auto result =
                    ensure_all_bound(splats, FOURCC_SPLT, "SPLT");
                !result) {
                return result;
            }
            if (auto result =
                    ensure_all_bound(point_clouds, FOURCC_PCLD, "PCLD");
                !result) {
                return result;
            }
            if (auto result =
                    ensure_all_bound(meshes, FOURCC_MESH, "MESH");
                !result) {
                return result;
            }
            if (auto result = ensure_all_bound(collisions, FOURCC_COLV, "COLV"); !result)
                return result;
            for (const auto& key : deferred_geometry_keys) {
                if (!bound_embedded.contains(key)) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "An unloaded embedded payload has no scene owner.",
                        std::format("{} instance {} has no matching SCNG node",
                                    key.fourcc.to_string(),
                                    key.instance_uuid.to_string()),
                        "SCNG.nodes.payload");
                }
            }

            if (*training && !bound_checkpoint && !checkpoints.empty()) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "The project has unbound training checkpoint history.",
                    std::format(
                        "SCNG declares a training node but binds no CKPT; {} "
                        "historical CKPT chapter(s) are not resumable",
                        checkpoints.size()),
                    "CKPT");
            }
            if (!checkpoints.empty() && !ppisp_payloads.empty()) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "The project has conflicting PPISP authorities.",
                    "PPIS is valid only for a session without CKPT; training "
                    "PPISP and its controller live inside CKPT",
                    "PPIS");
            }
            if (ppisp_payloads.size() > 1) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "The project contains multiple standalone PPISP chapters.",
                    "Only one authoritative PPIS payload is supported",
                    "PPIS");
            }
            for (const auto& [uuid, payload] :
                 ppisp_payloads) {
                if (payload.size() <
                    sizeof(PpispFileHeader)) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "The standalone PPISP chapter is truncated.",
                        std::format(
                            "PPIS instance {} has {} bytes; at least {} are required",
                            uuid.to_string(),
                            payload.size(),
                            sizeof(PpispFileHeader)),
                        "PPIS.header");
                }
                PpispFileHeader header{};
                auto header_bytes = std::span<std::byte>(
                    reinterpret_cast<std::byte*>(&header),
                    sizeof(header));
                if (auto read =
                        payload.read_at(0, header_bytes);
                    !read) {
                    return read;
                }
                if (header.magic != PPISP_FILE_MAGIC ||
                    header.version == 0 ||
                    header.version >
                        PPISP_FILE_VERSION ||
                    header.num_cameras == 0 ||
                    header.num_frames == 0 ||
                    (header.flags &
                     ~PPISP_FILE_KNOWN_FLAGS) != 0 ||
                    std::ranges::any_of(
                        header.reserved,
                        [](const std::uint32_t value) {
                            return value != 0;
                        }) ||
                    (header.version < 2 &&
                     (header.flags & (1u << 1)) !=
                         0)) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "The standalone PPISP header is invalid.",
                        std::format(
                            "PPIS instance {} header magic={:#x} version={} "
                            "cameras={} frames={} flags={:#x}",
                            uuid.to_string(), header.magic,
                            header.version,
                            header.num_cameras,
                            header.num_frames,
                            header.flags),
                        "PPIS.header");
                }
            }
            if (sfm_observations.size() > 1) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "The project contains multiple SfM observation chapters.",
                    "Only one SFMO payload is supported",
                    "SFMO");
            }
            for (const auto& [uuid, payload] : sfm_observations) {
                if (auto index = read_sfm_observation_index(payload); !index) {
                    return lfs::Result<void>::failure(std::move(index).error());
                }
            }
            const auto geometry_at =
                std::chrono::steady_clock::now();
            if (bound_checkpoint) {
                const auto found = checkpoints.find(*bound_checkpoint);
                assert(found != checkpoints.end());
                std::array<std::byte, sizeof(lfs::core::CheckpointHeader)>
                    prefix{};
                if (auto peeked = found->second.peek_prefix(prefix); !peeked) {
                    return peeked;
                }
                SpanStreambuf buffer(std::span<const std::byte>(
                    prefix.data(), prefix.size()));
                std::istream stream(&buffer);
                auto loaded = lfs::core::load_checkpoint_header(
                    stream, found->second.size());
                if (!loaded) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "The embedded checkpoint header is invalid.",
                        loaded.error(),
                        "CKPT.LFKP.header");
                }
                if (loaded->num_gaussians == 0) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "The training checkpoint has no Gaussian model.",
                        "CKPT header num_gaussians must be non-zero",
                        "CKPT.LFKP.num_gaussians");
                }
            }
            const auto validate_finished =
                std::chrono::steady_clock::now();
            const auto milliseconds =
                [](const auto begin, const auto end) {
                    return std::chrono::duration<double, std::milli>(
                               end - begin)
                        .count();
                };
            LOG_DEBUG(
                "Project validate stages: proj={:.3f} ms decisions={:.3f} ms provenance={:.3f} ms embedded={:.3f} ms refs={:.3f} ms scng={:.3f} ms prms={:.3f} ms session={:.3f} ms reverse_index={:.3f} ms selm={:.3f} ms owners={:.3f} ms geometry={:.3f} ms ckpt={:.3f} ms total={:.3f} ms",
                milliseconds(validate_started, proj_fields_at) +
                    milliseconds(embedded_at, proj_checks_at),
                milliseconds(proj_fields_at, decisions_at),
                milliseconds(decisions_at, provenance_at),
                milliseconds(provenance_at, embedded_at),
                milliseconds(proj_checks_at, refs_at),
                milliseconds(refs_at, scng_at),
                milliseconds(scng_at, prms_at),
                milliseconds(prms_at, session_at),
                milliseconds(session_at, reverse_index_at),
                milliseconds(reverse_index_at, selm_at),
                milliseconds(selm_at, owners_at),
                milliseconds(owners_at, geometry_at),
                milliseconds(geometry_at, validate_finished),
                milliseconds(validate_started, validate_finished));
            return {};
        }

        [[nodiscard]] lfs::Result<void>
        refresh_source_rows(const std::filesystem::path& path,
                            const ReaderOptions& options = {},
                            std::shared_ptr<ProjectReader> shared_reader = {}) {
            if (!shared_reader) {
                auto reader = ProjectReader::open(path, options);
                if (!reader) {
                    return lfs::Result<void>::failure(std::move(reader).error());
                }
                shared_reader = std::make_shared<ProjectReader>(std::move(*reader));
            }
            std::map<ChunkKey, SourceRow, ChunkKeyLess> refreshed;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                refreshed_checkpoints;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                refreshed_ppisp;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                refreshed_dataset_sources;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                refreshed_sfm_observations;
            for (const auto& row : shared_reader->chunks()) {
                if (!row.is_live()) {
                    continue;
                }
                auto proof = shared_reader->make_clean_proof(
                    row, DOCUMENT_CLEAN_BASELINE);
                if (!proof) {
                    return lfs::Result<void>::failure(
                        std::move(proof).error());
                }
                if (is_lazy_binary_fourcc(row.key.fourcc)) {
                    auto lazy = std::make_unique<LazyChunkValue::Impl>();
                    lazy->reader = shared_reader;
                    lazy->source = row;
                    lazy->proof = std::move(*proof);
                    lazy->snapshot_uuid = row.key.instance_uuid;
                    auto& destination =
                        row.key.fourcc == FOURCC_CKPT
                            ? refreshed_checkpoints
                        : row.key.fourcc == FOURCC_PPIS
                            ? refreshed_ppisp
                        : row.key.fourcc == FOURCC_SFMO
                            ? refreshed_sfm_observations
                            : refreshed_dataset_sources;
                    destination.emplace(
                        row.key.instance_uuid,
                        LazyChunkValue(std::move(lazy)));
                } else {
                    refreshed.emplace(
                        row.key,
                        SourceRow{
                            .info = row,
                            .proof = std::move(*proof),
                        });
                }
            }
            source_rows = std::move(refreshed);
            normalized_source_keys.clear();
            lazy_source_keys.clear();
            for (const auto& [uuid, ignored] :
                 refreshed_checkpoints) {
                (void)ignored;
                lazy_source_keys.insert(ChunkKey{
                    .fourcc = FOURCC_CKPT,
                    .instance_uuid = uuid,
                });
            }
            for (const auto& [uuid, ignored] :
                 refreshed_ppisp) {
                (void)ignored;
                lazy_source_keys.insert(ChunkKey{
                    .fourcc = FOURCC_PPIS,
                    .instance_uuid = uuid,
                });
            }
            for (const auto& [uuid, ignored] : refreshed_dataset_sources) {
                (void)ignored;
                lazy_source_keys.insert(ChunkKey{
                    .fourcc = FOURCC_DSRC,
                    .instance_uuid = uuid,
                });
            }
            for (const auto& [uuid, ignored] : refreshed_sfm_observations) {
                (void)ignored;
                lazy_source_keys.insert(ChunkKey{
                    .fourcc = FOURCC_SFMO,
                    .instance_uuid = uuid,
                });
            }
            checkpoints = std::move(refreshed_checkpoints);
            ppisp_payloads = std::move(refreshed_ppisp);
            for (auto& [uuid, payload] : refreshed_dataset_sources) {
                if (const auto old = dataset_sources.find(uuid); old != dataset_sources.end())
                    payload.impl_->mask_files = old->second.impl_->mask_files;
            }
            dataset_sources = std::move(refreshed_dataset_sources);
            sfm_observations = std::move(refreshed_sfm_observations);
            dirty.clear();
            source_path = path;
            source_reader = std::move(shared_reader);
            generation = source_reader->commit().generation;
            return {};
        }

        [[nodiscard]] lfs::Result<void>
        refresh_clean_proofs_preserving_dirty(
            const std::filesystem::path& path) {
            ReaderOptions options;
            if (source_reader) {
                options = source_reader->reader_options();
            }
            auto reader = ProjectReader::open(path, options);
            if (!reader) {
                return lfs::Result<void>::failure(std::move(reader).error());
            }
            auto shared_reader = std::make_shared<ProjectReader>(
                std::move(*reader));
            std::map<ChunkKey, SourceRow, ChunkKeyLess> refreshed;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                staged_checkpoints;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                staged_ppisp;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                staged_dataset_sources;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                staged_sfm_observations;
            std::set<ChunkKey, ChunkKeyLess> lazy_tombstones;
            std::set<ChunkKey, ChunkKeyLess> disk_lazy_keys;
            const auto stage_preserved_lazy =
                [&](auto& existing, auto& destination,
                    const Fourcc fourcc) -> lfs::Result<void> {
                for (const auto& key : dirty) {
                    if (key.fourcc != fourcc) {
                        continue;
                    }
                    auto found = existing.find(key.instance_uuid);
                    if (found == existing.end()) {
                        lazy_tombstones.insert(key);
                        continue;
                    }
                    auto shared = found->second.share();
                    if (!shared) {
                        return lfs::Result<void>::failure(
                            std::move(shared).error());
                    }
                    destination.emplace(
                        key.instance_uuid, std::move(*shared));
                }
                for (const auto& [uuid, payload] : existing) {
                    if (destination.contains(uuid)) {
                        continue;
                    }
                    if (payload.is_clean_reference()) {
                        continue;
                    }
                    auto shared = payload.share();
                    if (!shared) {
                        return lfs::Result<void>::failure(
                            std::move(shared).error());
                    }
                    destination.emplace(uuid, std::move(*shared));
                }
                return {};
            };
            if (auto staged = stage_preserved_lazy(
                    checkpoints, staged_checkpoints, FOURCC_CKPT);
                !staged) {
                return staged;
            }
            if (auto staged = stage_preserved_lazy(
                    ppisp_payloads, staged_ppisp, FOURCC_PPIS);
                !staged) {
                return staged;
            }
            if (auto staged = stage_preserved_lazy(
                    dataset_sources, staged_dataset_sources, FOURCC_DSRC);
                !staged) {
                return staged;
            }
            if (auto staged = stage_preserved_lazy(
                    sfm_observations, staged_sfm_observations, FOURCC_SFMO);
                !staged) {
                return staged;
            }
            for (const auto& row : shared_reader->chunks()) {
                if (!row.is_live()) {
                    continue;
                }
                auto proof = shared_reader->make_clean_proof(
                    row, DOCUMENT_CLEAN_BASELINE);
                if (!proof) {
                    return lfs::Result<void>::failure(
                        std::move(proof).error());
                }
                if (is_lazy_binary_fourcc(row.key.fourcc)) {
                    disk_lazy_keys.insert(row.key);
                    auto& destination =
                        row.key.fourcc == FOURCC_CKPT
                            ? staged_checkpoints
                        : row.key.fourcc == FOURCC_PPIS
                            ? staged_ppisp
                        : row.key.fourcc == FOURCC_SFMO
                            ? staged_sfm_observations
                            : staged_dataset_sources;
                    if (lazy_tombstones.contains(row.key) ||
                        destination.contains(row.key.instance_uuid)) {
                        continue;
                    }
                    auto lazy = std::make_unique<LazyChunkValue::Impl>();
                    lazy->reader = shared_reader;
                    lazy->source = row;
                    lazy->proof = std::move(*proof);
                    lazy->snapshot_uuid = row.key.instance_uuid;
                    destination.emplace(
                        row.key.instance_uuid,
                        LazyChunkValue(std::move(lazy)));
                    continue;
                }
                const bool managed =
                    is_project_managed_fourcc(row.key.fourcc);
                const bool thumbnail = row.key.fourcc == FOURCC_THMB;
                const bool unsupported_known_encoding =
                    (managed || thumbnail) &&
                    (row.chunk_version != P3_CHUNK_VERSION ||
                     (thumbnail &&
                      row.compression != Compression::Stored));
                const bool opaque =
                    unsupported_known_encoding ||
                    (!managed && !thumbnail);
                refreshed.emplace(
                    row.key,
                    SourceRow{
                        .info = row,
                        .proof = std::move(*proof),
                        .opaque = opaque,
                    });
            }
            source_rows = std::move(refreshed);
            lazy_source_keys = std::move(disk_lazy_keys);
            checkpoints = std::move(staged_checkpoints);
            ppisp_payloads = std::move(staged_ppisp);
            for (auto& [uuid, payload] : staged_dataset_sources) {
                if (const auto old = dataset_sources.find(uuid); old != dataset_sources.end())
                    payload.impl_->mask_files = old->second.impl_->mask_files;
            }
            dataset_sources = std::move(staged_dataset_sources);
            sfm_observations = std::move(staged_sfm_observations);
            source_path = path;
            source_reader = std::move(shared_reader);
            generation = source_reader->commit().generation;
            return {};
        }
    };

    ProjectDocument::ProjectDocument(std::unique_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

    ProjectHydrationPlan::ProjectHydrationPlan(
        std::unique_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

    ProjectHydrationPlan::ProjectHydrationPlan(
        ProjectHydrationPlan&&) noexcept = default;
    ProjectHydrationPlan&
    ProjectHydrationPlan::operator=(
        ProjectHydrationPlan&&) noexcept = default;
    ProjectHydrationPlan::~ProjectHydrationPlan() = default;

    const ProjectDocumentHydrationReport&
    ProjectHydrationPlan::report() const noexcept {
        assert(impl_);
        return impl_->report;
    }

    ProjectDocument::ProjectDocument(ProjectDocument&&) noexcept = default;
    ProjectDocument&
    ProjectDocument::operator=(ProjectDocument&&) noexcept = default;
    ProjectDocument::~ProjectDocument() = default;

    lfs::Result<ProjectDocument>
    ProjectDocument::create(const lfs::core::Uuid& project_uuid,
                            std::uint64_t creation_time_unix_ns) {
        if (project_uuid.is_nil()) {
            return fail<ProjectDocument>(
                lfs::ErrorCode::InvalidArgument,
                "The project UUID cannot be null.",
                "ProjectDocument::create requires a non-null UUID",
                "PROJ.project_uuid");
        }
        if (creation_time_unix_ns == 0) {
            creation_time_unix_ns = unix_time_ns();
        }
        auto impl = std::make_unique<Impl>();
        impl->project_uuid = project_uuid;
        if (auto result = impl->project.set_manifest(ProjectManifest{});
            !result) {
            return std::move(result).error();
        }
        if (auto result = impl->project.set_project_uuid(project_uuid);
            !result) {
            return std::move(result).error();
        }
        if (auto result = impl->project.set_created_at_unix_ns(
                creation_time_unix_ns);
            !result) {
            return std::move(result).error();
        }
        if (auto result = impl->project.set_modified_at_unix_ns(
                creation_time_unix_ns);
            !result) {
            return std::move(result).error();
        }
        if (auto result = impl->project.set_dataset_reference(std::nullopt);
            !result) {
            return std::move(result).error();
        }
        if (auto result = impl->project.set_project_lineage(
                std::span<const lfs::core::Uuid>{});
            !result) {
            return std::move(result).error();
        }
        if (auto result =
                impl->project.set_georeference(ProjectGeoreference{});
            !result) {
            return std::move(result).error();
        }
        if (auto result = impl->parameters.set_snapshot(
                default_parameter_snapshot());
            !result) {
            return std::move(result).error();
        }
        return ProjectDocument(std::move(impl));
    }

    lfs::Result<ProjectDocument>
    ProjectDocument::open(const std::filesystem::path& path,
                          const ProjectDocumentOpenOptions& options) {
        const auto open_started =
            std::chrono::steady_clock::now();
        auto normalized = normalized_absolute_path(
            options.retained_source ? options.retained_source->path() : path);
        if (!normalized) {
            return std::move(normalized).error();
        }
        const auto normalized_at =
            std::chrono::steady_clock::now();
        auto reader = options.retained_source ? lfs::Result<ProjectReader>(options.retained_source->share()) : ProjectReader::open(*normalized, options.reader);
        if (!reader)
            return std::move(reader).error();
        const auto reader_opened_at = std::chrono::steady_clock::now();
        auto shared_reader = std::make_shared<ProjectReader>(std::move(*reader));
        auto impl = std::make_unique<Impl>();
        impl->project_uuid = shared_reader->superblock().project_uuid;
        impl->source_path = *normalized;
        impl->source_reader = shared_reader;
        impl->generation = shared_reader->commit().generation;

        bool have_project = false;
        bool have_references = false;
        bool have_scene = false;
        bool have_selection = false;
        bool have_parameters = false;
        bool have_gui_layout = false;
        bool have_view = false;
        bool have_shaders = false;
        bool have_editor = false;
        bool have_sequencer = false;
        bool have_nodes = false;
        bool have_metrics = false;
        double chapter_read_ms = 0.0;
        const auto chapter_scan_started =
            std::chrono::steady_clock::now();

        for (const auto& row : shared_reader->chunks()) {
            if (!row.is_live()) {
                continue;
            }
            auto proof = shared_reader->make_clean_proof(
                row, DOCUMENT_CLEAN_BASELINE);
            if (!proof) {
                return std::move(proof).error();
            }
            const bool lazy_binary =
                is_lazy_binary_fourcc(row.key.fourcc);
            const bool managed =
                is_project_managed_fourcc(row.key.fourcc);
            const bool thumbnail =
                row.key.fourcc == FOURCC_THMB;
            // Lazy binary (CKPT/PPIS): Stored, framed Zstd (CHUNK_ZSTD_V1), or
            // framed ByteShuffleZstd (CHUNK_BYTESHUFFLE_ZSTD_V1).
            // Any other encoding is opaque/unsupported.
            const bool lazy_binary_encoding_ok =
                !lazy_binary ||
                row.compression == Compression::Stored ||
                row.compression == Compression::ZstdFramed ||
                row.compression == Compression::ByteShuffleZstdFramed;
            const bool unsupported_known_encoding =
                (managed || lazy_binary || thumbnail) &&
                (row.chunk_version != P3_CHUNK_VERSION ||
                 !lazy_binary_encoding_ok);
            const bool opaque =
                unsupported_known_encoding ||
                (!managed && !lazy_binary && !thumbnail);
            if (opaque && row.key.fourcc == FOURCC_SHDR)
                impl->missing_opaque_preservation_capability = true;
            if (opaque || thumbnail) {
                impl->source_rows.emplace(
                    row.key,
                    Impl::SourceRow{
                        .info = row,
                        .proof = std::move(*proof),
                        .opaque = opaque,
                    });
                if (opaque &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(OPAQUE_CHUNK_PRESERVATION)) {
                    impl->missing_opaque_preservation_capability = true;
                }
                continue;
            }
            if (lazy_binary) {
                auto lazy = std::make_unique<LazyChunkValue::Impl>();
                lazy->reader = shared_reader;
                lazy->source = row;
                lazy->proof = std::move(*proof);
                lazy->snapshot_uuid = row.key.instance_uuid;
                auto& destination =
                    row.key.fourcc == FOURCC_CKPT
                        ? impl->checkpoints
                    : row.key.fourcc == FOURCC_PPIS
                        ? impl->ppisp_payloads
                    : row.key.fourcc == FOURCC_SFMO
                        ? impl->sfm_observations
                        : impl->dataset_sources;
                if (!destination
                         .emplace(
                             row.key.instance_uuid,
                             LazyChunkValue(std::move(lazy)))
                         .second) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains a duplicate binary chapter.",
                        row.key_string(),
                        "chunk.instance_uuid");
                }
                impl->lazy_source_keys.insert(row.key);
                continue;
            }
            impl->source_rows.emplace(
                row.key,
                Impl::SourceRow{
                    .info = row,
                    .proof = std::move(*proof),
                    .opaque = false,
                });
            if (is_singleton_fourcc(row.key.fourcc) &&
                row.key.instance_uuid != impl->project_uuid) {
                return fail<ProjectDocument>(
                    lfs::ErrorCode::DataLoss,
                    "A singleton project chapter has the wrong identity.",
                    std::format("{} instance UUID {} differs from project UUID {}",
                                row.key.fourcc.to_string(),
                                row.key.instance_uuid.to_string(),
                                impl->project_uuid.to_string()),
                    "chunk.instance_uuid");
            }
            const bool geometry_payload =
                row.key.fourcc == FOURCC_SPLT ||
                row.key.fourcc == FOURCC_PCLD ||
                row.key.fourcc == FOURCC_MESH ||
                row.key.fourcc == FOURCC_COLV;
            const auto materialized_max =
                detail::preferred_materialized_bytes_for(row);
            const bool oversized_splat =
                row.key.fourcc == FOURCC_SPLT &&
                (row.stored_bytes > materialized_max ||
                 row.uncompressed_bytes > materialized_max);
            if ((options.defer_geometry_payloads && geometry_payload) || oversized_splat) {
                impl->deferred_geometry_keys.insert(row.key);
                continue;
            }
            const auto chapter_read_started =
                std::chrono::steady_clock::now();
            if (row.key.fourcc == FOURCC_SHDR && row.uncompressed_bytes > kMaxShaderChapterBytes)
                return fail<ProjectDocument>(lfs::ErrorCode::ResourceExhausted, "Shader chapter exceeds the size limit.", "SHDR exceeds 32 MiB", "SHDR");
            auto bytes = shared_reader->read_chunk(row);
            chapter_read_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    chapter_read_started)
                    .count();
            if (!bytes) {
                return std::move(bytes).error();
            }
            if (row.key.fourcc == FOURCC_PROJ) {
                if (have_project) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate PROJ chapters.",
                        "Only one PROJ instance is allowed", "PROJ");
                }
                auto chapter = ProjectChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->project = std::move(*chapter);
                if (has_unknown_json_root(
                        FOURCC_PROJ, impl->project.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_project = true;
            } else if (row.key.fourcc == FOURCC_REFS) {
                if (have_references) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate REFS chapters.",
                        "Only one REFS instance is allowed", "REFS");
                }
                auto chapter = ReferencesChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->references = std::move(*chapter);
                if (has_unknown_json_root(
                        FOURCC_REFS, impl->references.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_references = true;
            } else if (row.key.fourcc == FOURCC_SCNG) {
                if (have_scene) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate SCNG chapters.",
                        "Only one SCNG instance is allowed", "SCNG");
                }
                auto chapter = SceneGraphChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->scene_graph = std::move(*chapter);
                if (auto nodes = impl->scene_graph.nodes(); nodes &&
                                                            std::ranges::any_of(*nodes, [](const auto& node) {
                                                                return node.camera && node.camera->capture_seconds.has_value();
                                                            }) &&
                                                            (!shared_reader->commit().required_reader_capabilities.contains(TEMPORAL_CAPTURE_V1) || !shared_reader->commit().required_writer_capabilities.contains(TEMPORAL_CAPTURE_V1))) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss, "A temporal capture capability is missing.",
                        "SCNG camera capture_seconds requires TEMPORAL_CAPTURE_V1", "SCNG");
                }
                if (has_unknown_json_root(
                        FOURCC_SCNG, impl->scene_graph.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_scene = true;
            } else if (row.key.fourcc == FOURCC_SELM) {
                if (have_selection) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate SELM chapters.",
                        "Only one SELM instance is allowed", "SELM");
                }
                auto chapter = decode_selection_chapter(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->selection = std::move(*chapter);
                // In memory only. The stored chapter stays unchanged until a later selection edit.
                if (impl->selection.groups().empty()) {
                    auto group = lfs::core::defaultSelectionGroup();
                    const auto id = group.id;
                    (void)impl->selection.set_groups(
                        {std::move(group)},
                        id,
                        static_cast<std::uint8_t>(id + 1));
                }
                have_selection = true;
            } else if (row.key.fourcc == FOURCC_PRMS) {
                if (have_parameters) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate PRMS chapters.",
                        "Only one PRMS instance is allowed", "PRMS");
                }
                auto chapter = ParametersChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->parameters = std::move(*chapter);
                if (has_unknown_json_root(
                        FOURCC_PRMS, impl->parameters.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_parameters = true;
            } else if (row.key.fourcc == FOURCC_GUIL) {
                if (have_gui_layout) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate GUIL chapters.",
                        "Only one GUIL instance is allowed", "GUIL");
                }
                auto source_dom = JsonChapterDom::from_bytes(*bytes);
                if (!source_dom) {
                    return std::move(source_dom).error();
                }
                auto chapter = GuiLayoutChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->gui_layout = std::move(*chapter);
                if (source_dom->dump() != impl->gui_layout.dom().dump()) {
                    impl->normalized_source_keys.insert(row.key);
                }
                if (has_unknown_json_root(
                        FOURCC_GUIL, impl->gui_layout.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_gui_layout = true;
            } else if (row.key.fourcc == FOURCC_VIEW) {
                if (have_view) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate VIEW chapters.",
                        "Only one VIEW instance is allowed", "VIEW");
                }
                auto chapter = ViewSessionChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->view = std::move(*chapter);
                if (has_unknown_json_root(
                        FOURCC_VIEW, impl->view.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_view = true;
            } else if (row.key.fourcc == FOURCC_SHDR) {
                if (have_shaders)
                    return fail<ProjectDocument>(lfs::ErrorCode::DataLoss, "Duplicate shader chapter.", "Only one SHDR is allowed", "SHDR");
                auto chapter = ShaderLibraryChapter::from_bytes(*bytes);
                if (!chapter)
                    return std::move(chapter).error();
                if (!chapter->warnings.empty())
                    impl->normalized_source_keys.insert(row.key);
                impl->shaders = std::move(*chapter);
                have_shaders = true;
            } else if (row.key.fourcc == FOURCC_EDTR) {
                if (have_editor) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate EDTR chapters.",
                        "Only one EDTR instance is allowed", "EDTR");
                }
                auto chapter = EditorSessionChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->editor = std::move(*chapter);
                if (has_unknown_json_root(
                        FOURCC_EDTR, impl->editor.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_editor = true;
            } else if (row.key.fourcc == FOURCC_SEQR) {
                if (have_sequencer) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate SEQR chapters.",
                        "Only one SEQR instance is allowed", "SEQR");
                }
                auto chapter = SequencerSessionChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->sequencer = std::move(*chapter);
                if (has_unknown_json_root(
                        FOURCC_SEQR, impl->sequencer.dom()) &&
                    !shared_reader->commit()
                         .required_writer_capabilities
                         .contains(RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_sequencer = true;
            } else if (row.key.fourcc == FOURCC_NODE) {
                if (have_nodes) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate NODE chapters.",
                        "Only one NODE instance is allowed", "NODE");
                }
                auto chapter = NodesSessionChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->nodes = std::move(*chapter);
                if (has_unknown_json_root(FOURCC_NODE, impl->nodes.dom()) &&
                    !shared_reader->commit().required_writer_capabilities.contains(
                        RETAINED_JSON_FIELDS)) {
                    impl->missing_retained_json_capability = true;
                }
                have_nodes = true;
            } else if (row.key.fourcc == FOURCC_METR) {
                if (have_metrics) {
                    return fail<ProjectDocument>(
                        lfs::ErrorCode::DataLoss,
                        "The project contains duplicate METR chapters.",
                        "Only one METR instance is allowed", "METR");
                }
                auto chapter = MetricsChapter::from_bytes(*bytes);
                if (!chapter) {
                    return std::move(chapter).error();
                }
                impl->metrics = std::move(*chapter);
                have_metrics = true;
            } else if (row.key.fourcc == FOURCC_SPLT) {
                const auto content_hash = xxh3_128(*bytes);
                auto payload = SplatChapterPayload::from_lfsp(std::move(*bytes), &shared_reader->commit());
                if (!payload) {
                    return std::move(payload).error();
                }
                impl->splats.emplace(row.key.instance_uuid,
                                     std::move(*payload));
                impl->content_hashes.emplace(row.key, content_hash);
            } else if (row.key.fourcc == FOURCC_PCLD) {
                auto payload =
                    decode_point_cloud_payload(*bytes, options.geometry);
                if (!payload) {
                    return std::move(payload).error();
                }
                impl->point_clouds.emplace(row.key.instance_uuid,
                                           std::move(*payload));
                impl->content_hashes.emplace(row.key, xxh3_128(*bytes));
            } else if (row.key.fourcc == FOURCC_MESH) {
                auto payload = decode_mesh_payload(*bytes, options.geometry);
                if (!payload) {
                    return std::move(payload).error();
                }
                impl->meshes.emplace(row.key.instance_uuid,
                                     std::move(*payload));
                impl->content_hashes.emplace(row.key, xxh3_128(*bytes));
            } else if (row.key.fourcc == FOURCC_COLV) {
                auto volume = impl->decode_collision(row.key.instance_uuid, *bytes);
                if (!volume)
                    return std::move(volume).error();
            }
        }
        const auto chapter_scan_finished =
            std::chrono::steady_clock::now();

        if (!have_project || !have_references || !have_scene ||
            !have_selection || !have_parameters) {
            return fail<ProjectDocument>(
                lfs::ErrorCode::DataLoss,
                "The project is missing a required core chapter.",
                std::format(
                    "required P3 singleton presence: PROJ={}, REFS={}, SCNG={}, "
                    "SELM={}, PRMS={}",
                    have_project, have_references, have_scene, have_selection,
                    have_parameters),
                "index.core_chapters");
        }
        if (!impl->deferred_geometry_keys.empty()) {
            auto provenance = impl->project.embedded_payload_provenance();
            if (!provenance) {
                return std::move(provenance).error();
            }
            for (const auto& record : *provenance) {
                Fourcc fourcc{};
                if (record.fourcc == "SPLT") {
                    fourcc = FOURCC_SPLT;
                } else if (record.fourcc == "PCLD") {
                    fourcc = FOURCC_PCLD;
                } else if (record.fourcc == "MESH") {
                    fourcc = FOURCC_MESH;
                } else {
                    continue;
                }
                const ChunkKey key{
                    .fourcc = fourcc,
                    .instance_uuid = record.node_uuid,
                };
                if (impl->deferred_geometry_keys.contains(key)) {
                    impl->content_hashes.insert_or_assign(
                        key, record.content_xxh3_128);
                }
            }
        }
        if (!options.skip_validation) {
            if (auto valid =
                    impl->validate(impl->project, impl->content_hashes);
                !valid) {
                return std::move(valid).error();
            }
        }
        const auto open_finished =
            std::chrono::steady_clock::now();
        const auto milliseconds =
            [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(
                           end - begin)
                    .count();
            };
        const double chapter_scan_ms =
            milliseconds(
                chapter_scan_started,
                chapter_scan_finished);
        LOG_DEBUG(
            "Project document open stages: path={} deferred_geometry={} normalize={:.3f} ms reader_parse={:.3f} ms chapter_read={:.3f} ms chapter_decode_scan={:.3f} ms validate={:.3f} ms total={:.3f} ms",
            lfs::core::path_to_utf8(*normalized),
            options.defer_geometry_payloads,
            milliseconds(open_started, normalized_at),
            milliseconds(normalized_at, reader_opened_at),
            chapter_read_ms,
            std::max(
                0.0,
                chapter_scan_ms - chapter_read_ms),
            milliseconds(
                chapter_scan_finished,
                open_finished),
            milliseconds(open_started, open_finished));
        if (!options.retained_source)
            sweep_stale_licht_artifacts(*normalized, false);
        return ProjectDocument(std::move(impl));
    }

    const std::optional<std::filesystem::path>&
    ProjectDocument::source_path() const noexcept {
        return impl_->source_path;
    }

    bool ProjectDocument::supports_dataset_embedding(const ProjectReader& reader) noexcept {
        return !reader.commit().required_reader_capabilities.contains(TEMPORAL_CAPTURE_V1);
    }

    bool ProjectDocument::supports_dataset_embedding(const bool live_temporal_capture) const noexcept {
        return !live_temporal_capture &&
               (!impl_->source_reader || supports_dataset_embedding(*impl_->source_reader));
    }

    lfs::Status ProjectDocument::validate_dataset_embedding(const bool live_temporal_capture) const {
        if (!supports_dataset_embedding(live_temporal_capture))
            return fail<void>(lfs::ErrorCode::Unsupported, "Temporal capture datasets must remain external.",
                              "Embedding this capture manifest and its per-frame sources is unsupported.", "project.dataset_embed", "project.temporal_capture_external");
        return {};
    }

    const ProjectReader* ProjectDocument::source_reader() const noexcept {
        return impl_->source_reader.get();
    }

    std::optional<lfs::core::Uuid>
    ProjectDocument::source_commit_uuid() const noexcept {
        if (!impl_->source_reader) {
            return std::nullopt;
        }
        return impl_->source_reader->commit().commit_uuid;
    }

    std::span<const ProjectDocumentDegradedState>
    ProjectDocument::degraded_states() const noexcept {
        return impl_->degraded_states;
    }

    const lfs::core::Uuid&
    ProjectDocument::project_uuid() const noexcept {
        return impl_->project_uuid;
    }

    std::uint64_t ProjectDocument::generation() const noexcept {
        return impl_->generation;
    }

    std::uint64_t ProjectDocument::dirty_epoch() const noexcept {
        return impl_->dirty_epoch;
    }

    bool ProjectDocument::dirty() const noexcept {
        if (!impl_->source_path) {
            return true;
        }
        return !impl_->dirty.empty();
    }

    std::vector<std::string>
    ProjectDocument::dirty_chapters() const {
        std::set<std::string> names;
        if (!impl_->source_path) {
            names = {
                "PROJ",
                "REFS",
                "SCNG",
                "SELM",
                "PRMS",
                "GUIL",
                "VIEW",
                "EDTR",
                "SEQR",
                "NODE",
                "METR",
            };
            for (const auto& [uuid, ignored] : impl_->splats) {
                (void)uuid;
                (void)ignored;
                names.insert("SPLT");
            }
            for (const auto& [uuid, ignored] : impl_->point_clouds) {
                (void)uuid;
                (void)ignored;
                names.insert("PCLD");
            }
            for (const auto& [uuid, ignored] : impl_->meshes) {
                (void)uuid;
                (void)ignored;
                names.insert("MESH");
            }
            if (!impl_->collisions.empty())
                names.insert("COLV");
            for (const auto& [uuid, ignored] : impl_->checkpoints) {
                (void)uuid;
                (void)ignored;
                names.insert("CKPT");
            }
            for (const auto& [uuid, ignored] : impl_->ppisp_payloads) {
                (void)uuid;
                (void)ignored;
                names.insert("PPIS");
            }
            for (const auto& [uuid, ignored] : impl_->sfm_observations) {
                (void)uuid;
                (void)ignored;
                names.insert("SFMO");
            }
        } else {
            for (const auto& key : impl_->dirty) {
                names.insert(key.fourcc.to_string());
            }
        }
        return {names.begin(), names.end()};
    }

    std::vector<ProjectDocumentPayloadState>
    ProjectDocument::payload_states() const {
        std::vector<ProjectDocumentPayloadState> result;
        const auto append_loaded =
            [&result](const auto& payloads, const Fourcc fourcc) {
                for (const auto& [uuid, ignored] : payloads) {
                    (void)ignored;
                    result.push_back({
                        .fourcc = fourcc,
                        .instance_uuid = uuid,
                        .loaded = true,
                    });
                }
            };
        append_loaded(impl_->splats, FOURCC_SPLT);
        append_loaded(impl_->point_clouds, FOURCC_PCLD);
        append_loaded(impl_->meshes, FOURCC_MESH);
        append_loaded(impl_->collisions, FOURCC_COLV);
        for (const auto& key : impl_->deferred_geometry_keys) {
            result.push_back({
                .fourcc = key.fourcc,
                .instance_uuid = key.instance_uuid,
                .loaded = false,
            });
        }
        std::ranges::sort(
            result, [](const auto& lhs, const auto& rhs) {
                const auto left =
                    std::pair{lhs.fourcc.bytes, lhs.instance_uuid.bytes};
                const auto right =
                    std::pair{rhs.fourcc.bytes, rhs.instance_uuid.bytes};
                return left < right;
            });
        return result;
    }

    const ProjectChapter& ProjectDocument::project() const noexcept {
        return impl_->project;
    }

    ProjectChapter& ProjectDocument::edit_project() noexcept {
        impl_->mark(FOURCC_PROJ);
        return impl_->project;
    }

    lfs::Result<void> ProjectDocument::set_license(const ProjectLicense& value) {
        return edit_project().set_license(value);
    }

    lfs::Result<void> ProjectDocument::clear_license() {
        return edit_project().clear_license();
    }

    lfs::Result<void> ProjectDocument::adopt_import_license(
        const std::optional<std::vector<uint8_t>>& license_bytes) {
        auto current = project().license();
        if (!current)
            return lfs::Status::failure(std::move(current).error());
        if (current->has_value())
            return {};
        const auto candidate = license_bytes ? map_sog_license(*license_bytes) : std::nullopt;
        return candidate ? set_license(*candidate) : lfs::Result<void>{};
    }

    const ReferencesChapter& ProjectDocument::references() const noexcept {
        return impl_->references;
    }

    ReferencesChapter& ProjectDocument::edit_references() noexcept {
        impl_->mark(FOURCC_REFS);
        return impl_->references;
    }

    const SceneGraphChapter& ProjectDocument::scene_graph() const noexcept {
        return impl_->scene_graph;
    }

    lfs::Result<lfs::core::TemporalSplatTimeRange> ProjectDocument::checkpoint_capture_range(
        const std::optional<lfs::core::TemporalSplatTimeRange> recorded) const {
        if (recorded)
            return *recorded;
        auto nodes = scene_graph().nodes();
        if (!nodes)
            return std::move(nodes).error();
        lfs::core::TemporalSplatTimeRange range{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
        for (const auto& node : *nodes) {
            if (node.camera && node.camera->capture_seconds) {
                range.first_seconds = std::min(range.first_seconds, *node.camera->capture_seconds);
                range.last_seconds = std::max(range.last_seconds, *node.camera->capture_seconds);
            }
        }
        if (!range.valid())
            return fail<lfs::core::TemporalSplatTimeRange>(lfs::ErrorCode::DataLoss, "Missing temporal capture range.",
                                                           "Expected two distinct camera times", "CKPT.LFKP.model");
        return range;
    }

    SceneGraphChapter& ProjectDocument::edit_scene_graph() noexcept {
        impl_->mark(FOURCC_SCNG);
        return impl_->scene_graph;
    }

    const SelectionChapter& ProjectDocument::selection() const noexcept {
        return impl_->selection;
    }

    SelectionChapter& ProjectDocument::edit_selection() noexcept {
        impl_->mark(FOURCC_SELM);
        return impl_->selection;
    }

    const ParametersChapter& ProjectDocument::parameters() const noexcept {
        return impl_->parameters;
    }

    ParametersChapter& ProjectDocument::edit_parameters() noexcept {
        impl_->mark(FOURCC_PRMS);
        return impl_->parameters;
    }

    const GuiLayoutChapter& ProjectDocument::gui_layout() const noexcept {
        return impl_->gui_layout;
    }

    GuiLayoutChapter& ProjectDocument::edit_gui_layout() noexcept {
        impl_->mark(FOURCC_GUIL);
        return impl_->gui_layout;
    }

    const ViewSessionChapter& ProjectDocument::view() const noexcept {
        return impl_->view;
    }

    ViewSessionChapter& ProjectDocument::edit_view() noexcept {
        impl_->mark(FOURCC_VIEW);
        return impl_->view;
    }

    const ShaderLibraryChapter& ProjectDocument::shaders() const noexcept { return impl_->shaders; }
    ShaderLibraryChapter& ProjectDocument::edit_shaders() noexcept {
        impl_->mark(FOURCC_SHDR);
        return impl_->shaders;
    }

    const EditorSessionChapter& ProjectDocument::editor() const noexcept {
        return impl_->editor;
    }

    EditorSessionChapter& ProjectDocument::edit_editor() noexcept {
        impl_->mark(FOURCC_EDTR);
        return impl_->editor;
    }

    const SequencerSessionChapter&
    ProjectDocument::sequencer() const noexcept {
        return impl_->sequencer;
    }

    SequencerSessionChapter&
    ProjectDocument::edit_sequencer() noexcept {
        impl_->mark(FOURCC_SEQR);
        return impl_->sequencer;
    }

    const NodesSessionChapter& ProjectDocument::nodes() const noexcept {
        return impl_->nodes;
    }

    NodesSessionChapter& ProjectDocument::edit_nodes() noexcept {
        impl_->mark(FOURCC_NODE);
        return impl_->nodes;
    }

    const MetricsChapter& ProjectDocument::metrics() const noexcept {
        return impl_->metrics;
    }

    MetricsChapter& ProjectDocument::edit_metrics() noexcept {
        impl_->mark(FOURCC_METR);
        return impl_->metrics;
    }

    const LazyChunkValue*
    ProjectDocument::find_checkpoint(
        const lfs::core::Uuid& instance_uuid) const noexcept {
        const auto found = impl_->checkpoints.find(instance_uuid);
        return found == impl_->checkpoints.end()
                   ? nullptr
                   : &found->second;
    }

    lfs::Result<std::optional<lfs::core::Uuid>>
    ProjectDocument::bound_checkpoint_uuid() const {
        auto training = impl_->scene_graph.training_model_uuid();
        if (!training) {
            return std::move(training).error();
        }
        if (!*training) {
            return std::optional<lfs::core::Uuid>{};
        }
        auto nodes = impl_->scene_graph.nodes();
        if (!nodes) {
            return std::move(nodes).error();
        }
        for (const auto& node : *nodes) {
            if (node.uuid == **training && node.payload &&
                node.payload->fourcc == "CKPT") {
                return std::optional<lfs::core::Uuid>(
                    node.payload->instance_uuid);
            }
        }
        return std::optional<lfs::core::Uuid>{};
    }

    void ProjectDocument::drop_checkpoint_clean_proof_for_testing(
        const lfs::core::Uuid& instance_uuid) {
        const auto found = impl_->checkpoints.find(instance_uuid);
        if (found == impl_->checkpoints.end()) {
            return;
        }
        found->second.drop_clean_proof_for_testing();
    }

    lfs::Result<void>
    ProjectDocument::set_checkpoint(
        const lfs::core::Uuid& instance_uuid,
        LazyChunkValue payload) {
        if (instance_uuid.is_nil() ||
            payload.snapshot_uuid() != instance_uuid ||
            payload.size() == 0) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The checkpoint snapshot identity is invalid.",
                "CKPT instance UUID, snapshot UUID, and every staged piece "
                "must share one non-null identity; payload must be non-empty",
                "CKPT.instance_uuid");
        }
        impl_->checkpoints.insert_or_assign(instance_uuid, std::move(payload));
        impl_->mark(FOURCC_CKPT, instance_uuid);
        return {};
    }

    bool ProjectDocument::remove_checkpoint(
        const lfs::core::Uuid& instance_uuid) {
        const ChunkKey key{
            .fourcc = FOURCC_CKPT,
            .instance_uuid = instance_uuid,
        };
        const bool removed =
            impl_->checkpoints.erase(instance_uuid) != 0;
        if (removed) {
            impl_->mark(key.fourcc, key.instance_uuid);
        }
        return removed;
    }

    std::vector<lfs::core::Uuid>
    ProjectDocument::checkpoint_uuids() const {
        return sorted_uuids(impl_->checkpoints);
    }

    const LazyChunkValue* ProjectDocument::find_dataset_source(
        const lfs::core::Uuid& instance_uuid) const noexcept {
        const auto found = impl_->dataset_sources.find(instance_uuid);
        return found == impl_->dataset_sources.end() ? nullptr : &found->second;
    }

    lfs::Result<void> ProjectDocument::set_dataset_source(
        const lfs::core::Uuid& instance_uuid, LazyChunkValue payload) {
        if (instance_uuid.is_nil() || payload.size() == 0) {
            return fail<void>(lfs::ErrorCode::InvalidArgument,
                              "The dataset-source payload is invalid.",
                              "DSRC requires a non-null instance UUID and nonempty bytes",
                              "DSRC.instance_uuid");
        }
        // A retained Undo payload may come from an older head (or another
        // document). Its source bytes remain valid, but its CleanProof cannot
        // authorize reuse in this generation. The writer copies the retained
        // stored bytes without decoding them when the proof is absent.
        if (payload.is_clean_reference() &&
            (!impl_->source_reader ||
             payload.impl_->reader->superblock().file_uuid != impl_->source_reader->superblock().file_uuid ||
             payload.impl_->reader->commit().commit_uuid != impl_->source_reader->commit().commit_uuid))
            payload.impl_->proof.reset();
        impl_->dataset_sources.insert_or_assign(instance_uuid, std::move(payload));
        impl_->mark(FOURCC_DSRC, instance_uuid);
        impl_->content_hashes.erase(ChunkKey{FOURCC_DSRC, instance_uuid});
        return {};
    }

    bool ProjectDocument::remove_dataset_source(const lfs::core::Uuid& instance_uuid) {
        if (impl_->dataset_sources.erase(instance_uuid) == 0)
            return false;
        const ChunkKey key{FOURCC_DSRC, instance_uuid};
        impl_->mark(key.fourcc, key.instance_uuid);
        impl_->content_hashes.erase(key);
        return true;
    }

    lfs::Result<std::filesystem::path> ProjectDocument::embedded_asset_directory() const {
        auto paths = core::UserPaths::resolve();
        if (!paths)
            return std::move(paths).error();
        const auto identity = source_reader() ? source_reader()->commit().commit_uuid : project_uuid();
        return paths->rootDir() / "cache" / "project_assets" / identity.to_string();
    }

    lfs::Result<std::filesystem::path> ProjectDocument::materialize_embedded_asset(
        const core::Uuid& uuid, const std::string_view extension) const {
        if (extension != "ply" && extension != "sog" && extension != "ssog" &&
            extension != "spz" && extension != "lfsenv" && extension != "png")
            return embedded_asset_error("Unsupported embedded scene asset.");
        const auto* payload = find_dataset_source(uuid);
        if (!payload)
            return embedded_asset_error("Embedded scene asset is missing.");
        auto directory = embedded_asset_directory();
        if (!directory)
            return std::move(directory).error();
        std::unique_lock<std::mutex> mask_lock;
        const auto mask_files = payload->impl_->mask_files;
        if (extension == "png") {
            mask_lock = std::unique_lock(mask_files->mutex);
            if (mask_files->directory.empty())
                mask_files->directory = directory->parent_path() / core::generate_uuid_v4().to_string();
            *directory = mask_files->directory;
        }
        std::filesystem::path temporary;
        try {
            for (const auto& folder : {directory->parent_path().parent_path(), directory->parent_path(), *directory}) {
                if (lfs::core::native_fs::is_symlink(folder))
                    return embedded_asset_error("The embedded asset cache was redirected.");
                lfs::core::native_fs::create_directory(folder);
            }
            lfs::core::native_fs::permissions(*directory, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace);
            const auto available = lfs::core::native_fs::space(*directory).available;
            if (payload->size() > available || available - payload->size() < 64ull * 1024 * 1024)
                return embedded_asset_error("There is not enough disk space to open the embedded scene asset.");
            // Undo may retain bytes from an earlier generation whose current
            // row is now a tombstone. Verify the payload's own immutable source.
            if (payload->impl_->reader && payload->impl_->source) {
                if (auto verified = payload->impl_->reader->verify_chunk(*payload->impl_->source); !verified)
                    return std::move(verified).error();
            }
            const auto destination = *directory / (uuid.to_string() + "." + std::string(extension));
            if (lfs::core::native_fs::is_symlink(destination))
                return embedded_asset_error("The embedded asset cache was redirected.");
            temporary = *directory / (core::generate_uuid_v4().to_string() + ".part");
            auto output = detail::NativeFile::create_new(temporary);
            if (!output)
                return std::move(output).error();
            const auto copied = payload->visit_stream([&](std::istream& input, const uint64_t size) -> lfs::Result<void> {
                std::vector<std::byte> buffer(1024 * 1024);
                uint64_t offset = 0;
                while (offset < size) {
                    const auto count = static_cast<size_t>(std::min<uint64_t>(buffer.size(), size - offset));
                    input.read(reinterpret_cast<char*>(buffer.data()), count);
                    if (input.gcount() != static_cast<std::streamsize>(count))
                        return lfs::Status::failure(embedded_asset_error("Embedded asset is incomplete."));
                    if (auto written = (*output)->write_exact(offset, std::span(buffer).first(count)); !written)
                        return written;
                    offset += count;
                }
                return (*output)->sync_all();
            });
            if (!copied) {
                lfs::core::native_fs::remove(temporary);
                return std::move(copied).error();
            }
            (*output).reset(); // Release the file before publication on Windows.
            std::error_code ignored;
            lfs::core::native_fs::remove(destination, ignored);
            lfs::core::native_fs::rename(temporary, destination);
            lfs::core::native_fs::permissions(destination, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                              std::filesystem::perm_options::replace);
            if (extension == "png" && std::ranges::find(mask_files->files, destination) == mask_files->files.end())
                mask_files->files.push_back(destination);
            return destination;
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): return the failure as a typed embedded-asset error after cleanup.
            std::error_code ignored;
            if (!temporary.empty())
                lfs::core::native_fs::remove(temporary, ignored);
            return embedded_asset_error(error.what());
        }
    }

    lfs::Result<ResolvedCameraMask> ProjectDocument::resolve_camera_mask(const core::Uuid& uuid) const {
        const auto* payload = find_dataset_source(uuid);
        if (payload)
            payload->impl_->mask_files->camera_mask.store(true, std::memory_order_relaxed);
        auto path = materialize_embedded_asset(uuid, "png");
        if (!path)
            return std::move(path).error();
        return ResolvedCameraMask{std::move(*path), payload->impl_->mask_files};
    }

    std::vector<lfs::core::Uuid> ProjectDocument::dataset_source_uuids() const {
        return sorted_uuids(impl_->dataset_sources);
    }

    lfs::Result<ProjectDocumentSaveReport>
    ProjectDocument::embed_dataset_batch(
        EmbeddedDatasetManifest manifest,
        const std::span<const DatasetEmbedSource> sources,
        const ProjectDocumentSaveOptions& options,
        std::function<void(float, const std::string&)> progress,
        std::function<bool()> cancel) {
        if (auto supported = validate_dataset_embedding(); !supported)
            return std::move(supported).error();
        if (!impl_->source_path || !impl_->source_reader) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::FailedPrecondition,
                "The dataset can only be embedded into a bound project.",
                "ProjectDocument has no source generation", "project.dataset_embed");
        }
        if (!impl_->dirty.empty()) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::FailedPrecondition,
                "The project has unsaved changes.",
                "Dataset embedding requires a stable project generation", "project.dataset_embed");
        }
        auto staged_parameters = ParametersChapter::from_bytes(
            impl_->parameters.to_bytes());
        if (!staged_parameters) {
            return std::move(staged_parameters).error();
        }
        if (auto updated = staged_parameters->set_embedded_dataset(manifest);
            !updated) {
            return std::move(updated).error();
        }
        std::unordered_set<lfs::core::Uuid> superseded_dataset_uuids;
        if (auto previous = impl_->parameters.embedded_dataset(); previous && *previous) {
            for (const auto& entry : (*previous)->entries) {
                if (std::ranges::none_of(manifest.entries, [&](const auto& replacement) {
                        return replacement.chunk_uuid == entry.chunk_uuid;
                    })) {
                    superseded_dataset_uuids.insert(entry.chunk_uuid);
                }
            }
        }
        const auto parameters_key = singleton_key(FOURCC_PRMS, impl_->project_uuid);
        const auto planned_parameters_bytes = staged_parameters->to_bytes();
        std::unordered_map<lfs::core::Uuid, const DatasetEmbedSource*> sources_by_uuid;
        std::uint64_t planned_bytes = planned_parameters_bytes.size();
        for (const auto& source : sources) {
            if (source.entry.chunk_uuid.is_nil() || source.source_path.empty()) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::InvalidArgument,
                    "The dataset embed source is invalid.",
                    "Every source needs a non-null chunk UUID and path",
                    "project.dataset_embed");
            }
            if (!sources_by_uuid.emplace(source.entry.chunk_uuid, &source).second) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::InvalidArgument,
                    "The dataset embed source list contains a duplicate.",
                    source.entry.chunk_uuid.to_string(), "project.dataset_embed");
            }
            std::error_code error;
            const auto size = lfs::core::native_fs::file_size(source.source_path, error);
            if (error || size != source.entry.bytes) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::DataLoss,
                    "An embedded dataset source changed while it was being copied.",
                    std::format("{} has {} bytes, manifest expected {}",
                                lfs::core::path_to_utf8(source.source_path), size,
                                source.entry.bytes),
                    "project.dataset_embed");
            }
            if (std::numeric_limits<std::uint64_t>::max() - planned_bytes < size) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::ResourceExhausted,
                    "The embedded dataset is too large.",
                    "planned byte count overflow", "project.dataset_embed");
            }
            planned_bytes += size;
        }
        std::unordered_set<lfs::core::Uuid> manifest_uuids;
        manifest_uuids.reserve(manifest.entries.size());
        for (const auto& entry : manifest.entries) {
            if (entry.chunk_uuid.is_nil() ||
                (!sources_by_uuid.contains(entry.chunk_uuid) &&
                 !find_dataset_source(entry.chunk_uuid))) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::DataLoss,
                    "The embedded dataset manifest references a missing chunk.",
                    entry.chunk_uuid.to_string(), "project.dataset_embed");
            }
            manifest_uuids.insert(entry.chunk_uuid);
        }
        for (const auto& source : sources) {
            if (!manifest_uuids.contains(source.entry.chunk_uuid)) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::InvalidArgument,
                    "The embedded dataset source is not in the manifest.",
                    source.entry.chunk_uuid.to_string(),
                    "project.dataset_embed");
            }
        }

        auto writer_result = ProjectWriter::append(
            *impl_->source_path,
            AppendOptions{
                .compatibility = impl_->source_reader->reader_options(),
                .index_compression = options.index_compression,
                .disk_reserve_bytes = options.disk_reserve_bytes,
                .boundary_observer = {},
                .writer_lock_lease = options.writer_lock_lease,
                .writer_lock_wait = options.writer_lock_wait,
            });
        if (!writer_result) {
            return std::move(writer_result).error();
        }
        auto writer = std::move(*writer_result);
        CommitOptions commit = options.commit;
        set_temporal_splat_capability(impl_->splats, commit);
        set_camera_capabilities(impl_->scene_graph, commit);
        if (auto scene_nodes = impl_->scene_graph.nodes(); scene_nodes && std::ranges::any_of(*scene_nodes, [](const auto& node) {
                                                               return node.payload && node.payload->fourcc == "DSRC";
                                                           })) {
            commit.extra_reader_capabilities.set(ENCODED_SCENE_ASSETS);
            commit.extra_writer_capabilities.set(ENCODED_SCENE_ASSETS);
        }
        if (references_tilesets(impl_->scene_graph)) {
            commit.extra_reader_capabilities.set(TILESET_REFERENCES);
            commit.extra_writer_capabilities.set(TILESET_REFERENCES);
        }
        if (commit.commit_uuid.is_nil()) {
            commit.commit_uuid = lfs::core::generate_uuid_v4();
        }
        if (commit.snapshot_uuid.is_nil()) {
            commit.snapshot_uuid = impl_->source_reader->commit().snapshot_uuid;
        }
        commit.min_reader_version = impl_->source_reader->commit().min_reader_version;
        commit.min_safe_writer_version = impl_->source_reader->commit().min_safe_writer_version;
        commit.extra_reader_capabilities |=
            impl_->source_reader->commit().required_reader_capabilities;
        commit.extra_writer_capabilities |=
            impl_->source_reader->commit().required_writer_capabilities;
        commit.extra_writer_capabilities.set(OPAQUE_CHUNK_PRESERVATION);
        auto normalized_view_result =
            prepare_persisted_legacy_view_normalization(*impl_->source_reader, impl_->project_uuid);
        if (!normalized_view_result) {
            return std::move(normalized_view_result).error();
        }
        auto normalized_view = std::move(*normalized_view_result);
        std::optional<PreparedChunk> prepared_view;
        if (normalized_view) {
            auto prepared = ProjectWriter::prepare_chunk(
                normalized_view->bytes, normalized_view->options);
            if (!prepared) {
                return std::move(prepared).error();
            }
            auto total = checked_add(planned_bytes, prepared->stored_bytes(), "project.dataset_embed");
            if (!total) {
                return std::move(total).error();
            }
            planned_bytes = *total;
            prepared_view = std::move(*prepared);
        }
        if (auto planned = writer.plan_commit(commit); !planned) {
            return std::move(planned).error();
        }
        if (auto preflight = writer.preflight(planned_bytes); !preflight) {
            return std::move(preflight).error();
        }

        std::set<ChunkKey, ChunkKeyLess> desired;
        for (const auto& row : impl_->source_reader->chunks()) {
            if (row.is_live()) {
                desired.insert(row.key);
            }
        }
        desired.insert(parameters_key);
        for (const auto& uuid : superseded_dataset_uuids) {
            desired.erase(ChunkKey{FOURCC_DSRC, uuid});
        }
        for (const auto& entry : manifest.entries) {
            desired.insert(ChunkKey{FOURCC_DSRC, entry.chunk_uuid});
        }
        for (const auto& row : impl_->source_reader->chunks()) {
            if (!row.is_live() || row.key == parameters_key) {
                continue;
            }
            if (prepared_view && normalized_view && row.key == normalized_view->key) {
                if (auto written = writer.write_prepared_chunk(row.key, *prepared_view); !written) {
                    return std::move(written).error();
                }
                continue;
            }
            if (row.key.fourcc == FOURCC_DSRC &&
                superseded_dataset_uuids.contains(row.key.instance_uuid)) {
                if (auto erased = writer.erase(row.key); !erased) {
                    return std::move(erased).error();
                }
                continue;
            }
            const auto found = impl_->source_rows.find(row.key);
            if (found != impl_->source_rows.end()) {
                auto resolved = found->second.opaque
                                    ? found->second.carry_opaque(writer)
                                    : found->second.reuse(writer);
                if (!resolved) {
                    return std::move(resolved).error();
                }
                continue;
            }
            if (impl_->lazy_source_keys.contains(row.key)) {
                if (desired.contains(row.key)) {
                    const auto proof = impl_->source_reader->make_clean_proof(
                        row, DOCUMENT_CLEAN_BASELINE);
                    if (!proof) {
                        return std::move(proof).error();
                    }
                    if (auto reused = writer.reuse_if_clean(
                            *proof, DOCUMENT_CLEAN_BASELINE);
                        !reused) {
                        return std::move(reused).error();
                    }
                } else if (auto erased = writer.erase(row.key); !erased) {
                    return std::move(erased).error();
                }
            }
        }
        std::uint64_t copied_bytes = 0;
        std::unordered_map<lfs::core::Uuid, std::size_t> manifest_index;
        manifest_index.reserve(manifest.entries.size());
        for (std::size_t index = 0; index < manifest.entries.size(); ++index) {
            manifest_index.emplace(manifest.entries[index].chunk_uuid, index);
        }
        for (const auto& source : sources) {
            if (cancel && cancel()) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::Cancelled,
                    "Dataset embedding was canceled.",
                    "the caller canceled while writing dataset chunks",
                    "project.dataset_embed");
            }
            const ChunkKey key{FOURCC_DSRC, source.entry.chunk_uuid};
            constexpr std::uint64_t MAX_COMPRESSED_DATASET_FILE_BYTES =
                16ull * 1024 * 1024;
            const bool materialize =
                (source.entry.kind == "sparse" || source.entry.kind == "meta") &&
                source.entry.bytes <= MAX_COMPRESSED_DATASET_FILE_BYTES;
            if (materialize) {
                std::ifstream input(lfs::core::native_fs::native_path(source.source_path), std::ios::binary);
                if (!input) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::PermissionDenied,
                        "An embedded dataset source could not be opened.",
                        lfs::core::path_to_utf8(source.source_path),
                        "project.dataset_embed");
                }
                std::vector<std::byte> bytes(source.entry.bytes);
                input.read(reinterpret_cast<char*>(bytes.data()),
                           static_cast<std::streamsize>(bytes.size()));
                if (input.gcount() != static_cast<std::streamsize>(bytes.size())) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::DataLoss,
                        "An embedded dataset source changed while it was being copied.",
                        lfs::core::path_to_utf8(source.source_path),
                        "project.dataset_embed");
                }
                if (input.peek() != std::char_traits<char>::eof()) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::DataLoss,
                        "An embedded dataset source changed while it was being copied.",
                        lfs::core::path_to_utf8(source.source_path),
                        "project.dataset_embed");
                }
                Hash128Stream hasher;
                if (!hasher.update(bytes) || !hasher.valid()) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::DataLoss,
                        "An embedded dataset source changed while it was being copied.",
                        lfs::core::path_to_utf8(source.source_path),
                        "project.dataset_embed");
                }
                if (auto written = writer.write_chunk(
                        key, bytes,
                        ChunkWriteOptions{
                            .chunk_version = P3_CHUNK_VERSION,
                            .compression = Compression::ZstdFramed,
                            .expected_stream_bytes = std::nullopt,
                        });
                    !written) {
                    return std::move(written).error();
                }
                const auto entry = manifest_index.find(source.entry.chunk_uuid);
                if (entry == manifest_index.end()) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::DataLoss,
                        "The embedded dataset manifest references a missing chunk.",
                        source.entry.chunk_uuid.to_string(), "project.dataset_embed");
                }
                manifest.entries[entry->second].xxh3_128 = hasher.digest();
                copied_bytes += source.entry.bytes;
                if (progress) {
                    progress(planned_bytes == 0 ? 0.9F : 0.1F + 0.75F * static_cast<float>(copied_bytes) / static_cast<float>(planned_bytes),
                             "Writing dataset chunks (hashing)");
                }
                continue;
            }
            auto stream = writer.begin_chunk(
                key,
                ChunkWriteOptions{
                    .chunk_version = P3_CHUNK_VERSION,
                    .compression = Compression::Stored,
                    .expected_stream_bytes = source.entry.bytes,
                });
            if (!stream) {
                return std::move(stream).error();
            }
            std::ifstream input(lfs::core::native_fs::native_path(source.source_path), std::ios::binary);
            if (!input) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::PermissionDenied,
                    "An embedded dataset source could not be opened.",
                    lfs::core::path_to_utf8(source.source_path),
                    "project.dataset_embed");
            }
            Hash128Stream hasher;
            std::vector<char> buffer(4 * 1024 * 1024);
            std::uint64_t file_bytes = 0;
            while (input) {
                input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                const auto count = input.gcount();
                if (count <= 0) {
                    break;
                }
                const auto bytes = std::span<const std::byte>(
                    reinterpret_cast<const std::byte*>(buffer.data()),
                    static_cast<std::size_t>(count));
                if (!hasher.update(bytes)) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::DataLoss,
                        "An embedded dataset source could not be hashed.",
                        lfs::core::path_to_utf8(source.source_path),
                        "project.dataset_embed");
                }
                stream.value()->write(buffer.data(), count);
                file_bytes += static_cast<std::uint64_t>(count);
                if (progress) {
                    progress(0.1F + 0.75F * static_cast<float>(copied_bytes + file_bytes) /
                                        static_cast<float>(std::max<std::uint64_t>(1, planned_bytes)),
                             "Writing dataset chunks (hashing)");
                }
                if (cancel && cancel()) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::Cancelled,
                        "Dataset embedding was canceled.",
                        "the caller canceled while writing dataset chunks",
                        "project.dataset_embed");
                }
            }
            if (!input.eof() || !hasher.valid()) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::DataLoss,
                    "An embedded dataset source changed while it was being copied.",
                    lfs::core::path_to_utf8(source.source_path),
                    "project.dataset_embed");
            }
            if (auto ended = writer.end_chunk(); !ended) {
                return std::move(ended).error();
            }
            const auto entry = manifest_index.find(source.entry.chunk_uuid);
            if (entry == manifest_index.end()) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::DataLoss,
                    "The embedded dataset manifest references a missing chunk.",
                    source.entry.chunk_uuid.to_string(), "project.dataset_embed");
            }
            manifest.entries[entry->second].xxh3_128 = hasher.digest();
            copied_bytes += source.entry.bytes;
        }
        if (progress) {
            progress(0.9F, "Saving dataset manifest");
        }
        if (auto updated = staged_parameters->set_embedded_dataset(manifest);
            !updated) {
            return std::move(updated).error();
        }
        const auto parameters_bytes = staged_parameters->to_bytes();
        if (auto written = writer.write_chunk(
                parameters_key, parameters_bytes, json_options());
            !written) {
            return std::move(written).error();
        }
        if (progress) {
            progress(0.95F, "Committing embedded dataset");
        }
        if (cancel && cancel()) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::Cancelled,
                "Dataset embedding was canceled.",
                "the caller canceled before project commit",
                "project.dataset_embed");
        }
        if (auto committed = writer.commit(); !committed) {
            return std::move(committed).error();
        }
        impl_->parameters = std::move(*staged_parameters);
        if (normalized_view) {
            impl_->content_hashes.insert_or_assign(
                normalized_view->key, xxh3_128(normalized_view->bytes));
            if (!impl_->dirty.contains(normalized_view->key)) {
                impl_->view = std::move(normalized_view->chapter);
            }
        }
        if (auto refreshed = impl_->refresh_source_rows(
                *impl_->source_path, impl_->source_reader->reader_options());
            !refreshed) {
            return std::move(refreshed).error();
        }
        ProjectDocumentSaveReport report;
        report.generation = impl_->generation;
        report.commit_uuid = impl_->source_reader->commit().commit_uuid;
        report.snapshot_uuid = impl_->source_reader->commit().snapshot_uuid;
        report.rewritten_chunks = sources.size() + 1 + (prepared_view ? 1 : 0);
        return report;
    }

    const LazyChunkValue*
    ProjectDocument::find_ppisp(
        const lfs::core::Uuid& instance_uuid) const noexcept {
        const auto found = impl_->ppisp_payloads.find(instance_uuid);
        return found == impl_->ppisp_payloads.end()
                   ? nullptr
                   : &found->second;
    }

    lfs::Result<void>
    ProjectDocument::set_ppisp(
        const lfs::core::Uuid& instance_uuid,
        LazyChunkValue payload) {
        if (instance_uuid.is_nil() ||
            payload.snapshot_uuid() != instance_uuid ||
            payload.size() == 0) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The PPISP chapter identity is invalid.",
                "PPIS instance UUID and staged payload UUID must match and "
                "the payload must be non-empty",
                "PPIS.instance_uuid");
        }
        impl_->ppisp_payloads.insert_or_assign(
            instance_uuid, std::move(payload));
        impl_->mark(FOURCC_PPIS, instance_uuid);
        return {};
    }

    const LazyChunkValue* ProjectDocument::find_sfm_observations() const noexcept {
        return impl_->sfm_observations.empty() ? nullptr : &impl_->sfm_observations.begin()->second;
    }

    lfs::Result<void> ProjectDocument::set_sfm_observations(std::optional<LazyChunkValue> payload) {
        if (payload && (payload->snapshot_uuid().is_nil() || payload->size() == 0)) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The SfM observation chapter identity is invalid.",
                "SFMO payload needs an instance UUID and a non-empty body",
                "SFMO.instance_uuid");
        }
        for (const auto& [uuid, ignored] : impl_->sfm_observations) {
            (void)ignored;
            impl_->mark(FOURCC_SFMO, uuid);
        }
        impl_->sfm_observations.clear();
        if (payload) {
            const auto uuid = payload->snapshot_uuid();
            impl_->sfm_observations.emplace(uuid, std::move(*payload));
            impl_->mark(FOURCC_SFMO, uuid);
        }
        return {};
    }

    const SplatChapterPayload*
    ProjectDocument::find_splat(const lfs::core::Uuid& node_uuid) const noexcept {
        const auto found = impl_->splats.find(node_uuid);
        return found == impl_->splats.end() ? nullptr : &found->second;
    }

    SplatChapterPayload*
    ProjectDocument::edit_splat(const lfs::core::Uuid& node_uuid) noexcept {
        const auto found = impl_->splats.find(node_uuid);
        if (found == impl_->splats.end()) {
            return nullptr;
        }
        impl_->mark(FOURCC_SPLT, node_uuid);
        impl_->content_hashes.erase(
            ChunkKey{.fourcc = FOURCC_SPLT, .instance_uuid = node_uuid});
        return &found->second;
    }

    lfs::Result<void>
    ProjectDocument::set_splat(const lfs::core::Uuid& node_uuid,
                               SplatChapterPayload payload) {
        if (node_uuid.is_nil()) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The splat node UUID cannot be null.",
                "SPLT instance UUID must be non-null",
                "SPLT.instance_uuid");
        }
        impl_->splats.insert_or_assign(node_uuid, std::move(payload));
        impl_->mark(FOURCC_SPLT, node_uuid);
        const ChunkKey key{
            .fourcc = FOURCC_SPLT,
            .instance_uuid = node_uuid,
        };
        impl_->deferred_geometry_keys.erase(key);
        impl_->content_hashes.erase(key);
        return {};
    }

    bool ProjectDocument::remove_splat(const lfs::core::Uuid& node_uuid) {
        const ChunkKey key{
            .fourcc = FOURCC_SPLT,
            .instance_uuid = node_uuid,
        };
        impl_->content_hashes.erase(key);
        const bool removed_loaded = impl_->splats.erase(node_uuid) != 0;
        const bool removed_deferred =
            impl_->deferred_geometry_keys.erase(key) != 0;
        const bool removed = removed_loaded || removed_deferred;
        if (removed) {
            impl_->mark(key.fourcc, key.instance_uuid);
        }
        return removed;
    }

    const PointCloudPayload*
    ProjectDocument::find_point_cloud(
        const lfs::core::Uuid& node_uuid) const noexcept {
        const auto found = impl_->point_clouds.find(node_uuid);
        return found == impl_->point_clouds.end() ? nullptr : &found->second;
    }

    PointCloudPayload*
    ProjectDocument::edit_point_cloud(
        const lfs::core::Uuid& node_uuid) noexcept {
        const auto found = impl_->point_clouds.find(node_uuid);
        if (found == impl_->point_clouds.end()) {
            return nullptr;
        }
        impl_->mark(FOURCC_PCLD, node_uuid);
        impl_->content_hashes.erase(
            ChunkKey{.fourcc = FOURCC_PCLD, .instance_uuid = node_uuid});
        return &found->second;
    }

    lfs::Result<void>
    ProjectDocument::set_point_cloud(const lfs::core::Uuid& node_uuid,
                                     PointCloudPayload payload) {
        if (node_uuid.is_nil()) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The point-cloud node UUID cannot be null.",
                "PCLD instance UUID must be non-null",
                "PCLD.instance_uuid");
        }
        impl_->point_clouds.insert_or_assign(node_uuid, std::move(payload));
        impl_->mark(FOURCC_PCLD, node_uuid);
        const ChunkKey key{
            .fourcc = FOURCC_PCLD,
            .instance_uuid = node_uuid,
        };
        impl_->deferred_geometry_keys.erase(key);
        impl_->content_hashes.erase(key);
        return {};
    }

    bool ProjectDocument::remove_point_cloud(
        const lfs::core::Uuid& node_uuid) {
        const ChunkKey key{
            .fourcc = FOURCC_PCLD,
            .instance_uuid = node_uuid,
        };
        impl_->content_hashes.erase(key);
        const bool removed_loaded =
            impl_->point_clouds.erase(node_uuid) != 0;
        const bool removed_deferred =
            impl_->deferred_geometry_keys.erase(key) != 0;
        const bool removed = removed_loaded || removed_deferred;
        if (removed) {
            impl_->mark(key.fourcc, key.instance_uuid);
        }
        return removed;
    }

    const MeshPayload*
    ProjectDocument::find_mesh(
        const lfs::core::Uuid& node_uuid) const noexcept {
        const auto found = impl_->meshes.find(node_uuid);
        return found == impl_->meshes.end() ? nullptr : &found->second;
    }

    MeshPayload*
    ProjectDocument::edit_mesh(const lfs::core::Uuid& node_uuid) noexcept {
        const auto found = impl_->meshes.find(node_uuid);
        if (found == impl_->meshes.end()) {
            return nullptr;
        }
        impl_->mark(FOURCC_MESH, node_uuid);
        impl_->content_hashes.erase(
            ChunkKey{.fourcc = FOURCC_MESH, .instance_uuid = node_uuid});
        return &found->second;
    }

    lfs::Result<void>
    ProjectDocument::set_mesh(const lfs::core::Uuid& node_uuid,
                              MeshPayload payload) {
        if (node_uuid.is_nil()) {
            return fail<void>(
                lfs::ErrorCode::InvalidArgument,
                "The mesh node UUID cannot be null.",
                "MESH instance UUID must be non-null",
                "MESH.instance_uuid");
        }
        impl_->meshes.insert_or_assign(node_uuid, std::move(payload));
        impl_->mark(FOURCC_MESH, node_uuid);
        const ChunkKey key{
            .fourcc = FOURCC_MESH,
            .instance_uuid = node_uuid,
        };
        impl_->deferred_geometry_keys.erase(key);
        impl_->content_hashes.erase(key);
        return {};
    }

    bool ProjectDocument::remove_mesh(const lfs::core::Uuid& node_uuid) {
        const ChunkKey key{
            .fourcc = FOURCC_MESH,
            .instance_uuid = node_uuid,
        };
        impl_->content_hashes.erase(key);
        const bool removed_loaded = impl_->meshes.erase(node_uuid) != 0;
        const bool removed_deferred =
            impl_->deferred_geometry_keys.erase(key) != 0;
        const bool removed = removed_loaded || removed_deferred;
        if (removed) {
            impl_->mark(key.fourcc, key.instance_uuid);
        }
        return removed;
    }

    lfs::Result<void> ProjectDocument::set_collision(
        const lfs::core::Uuid& instance_uuid,
        std::shared_ptr<const lfs::core::CollisionVolume> volume) {
        if (instance_uuid.is_nil() || !volume)
            return fail<void>(lfs::ErrorCode::InvalidArgument,
                              "A collision payload is invalid.", "COLV requires a non-null UUID and volume", "COLV", "collision.data_invalid");
        if (const auto found = impl_->collisions.find(instance_uuid); found != impl_->collisions.end() && found->second == volume)
            return {};
        try {
            volume->validate();
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): validate first adoption through the Result boundary.
            return fail<void>(dynamic_cast<const std::bad_alloc*>(&error) ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::InvalidArgument,
                              "A collision payload could not be validated.", error.what(), "COLV",
                              dynamic_cast<const std::bad_alloc*>(&error) ? "selection.operation_failed_generic" : "collision.data_invalid");
        }
        impl_->deferred_geometry_keys.erase({FOURCC_COLV, instance_uuid});
        impl_->collisions.insert_or_assign(instance_uuid, std::move(volume));
        impl_->mark(FOURCC_COLV, instance_uuid);
        return {};
    }

    void ProjectDocument::remove_geometry_payloads_not_bound_by_scene(std::span<const core::Uuid> previous_camera_masks) {
        auto nodes = impl_->scene_graph.nodes();
        if (!nodes) {
            return;
        }

        std::set<ChunkKey, ChunkKeyLess> bound;
        for (const auto& node : *nodes) {
            if (node.camera && node.camera->mask_asset_uuid)
                bound.insert(ChunkKey{.fourcc = FOURCC_DSRC, .instance_uuid = *node.camera->mask_asset_uuid});
            if (node.payload && node.payload->fourcc == "DSRC")
                bound.insert(ChunkKey{.fourcc = FOURCC_DSRC, .instance_uuid = node.payload->instance_uuid});
            if (node.collision)
                bound.insert(ChunkKey{.fourcc = FOURCC_COLV, .instance_uuid = *node.collision});
            if (!node.payload) {
                continue;
            }
            const auto& binding = *node.payload;
            Fourcc fourcc{};
            if (node.type == "splat" && binding.fourcc == "SPLT") {
                fourcc = FOURCC_SPLT;
            } else if (node.type == "pointcloud" &&
                       binding.fourcc == "PCLD") {
                fourcc = FOURCC_PCLD;
            } else if (node.type == "mesh" && binding.fourcc == "MESH") {
                fourcc = FOURCC_MESH;
            } else {
                continue;
            }
            bound.insert(ChunkKey{
                .fourcc = fourcc,
                .instance_uuid = node.uuid,
            });
        }

        std::set<ChunkKey, ChunkKeyLess> orphans;
        const auto consider = [&](const ChunkKey& key) {
            if ((key.fourcc == FOURCC_SPLT || key.fourcc == FOURCC_PCLD ||
                 key.fourcc == FOURCC_MESH || key.fourcc == FOURCC_COLV) &&
                !bound.contains(key)) {
                orphans.insert(key);
            }
        };
        for (const auto& [uuid, ignored] : impl_->splats) {
            (void)ignored;
            consider(ChunkKey{
                .fourcc = FOURCC_SPLT,
                .instance_uuid = uuid,
            });
        }
        for (const auto& [uuid, ignored] : impl_->point_clouds) {
            (void)ignored;
            consider(ChunkKey{
                .fourcc = FOURCC_PCLD,
                .instance_uuid = uuid,
            });
        }
        for (const auto& [uuid, ignored] : impl_->meshes) {
            (void)ignored;
            consider(ChunkKey{
                .fourcc = FOURCC_MESH,
                .instance_uuid = uuid,
            });
        }
        for (const auto& uuid : impl_->collisions | std::views::keys)
            consider(ChunkKey{.fourcc = FOURCC_COLV, .instance_uuid = uuid});
        for (const auto& key : impl_->deferred_geometry_keys) {
            consider(key);
        }
        for (const auto& [key, ignored] : impl_->content_hashes) {
            (void)ignored;
            consider(key);
        }

        for (const auto& key : orphans) {
            bool removed = false;
            if (key.fourcc == FOURCC_SPLT) {
                removed = remove_splat(key.instance_uuid);
            } else if (key.fourcc == FOURCC_PCLD) {
                removed = remove_point_cloud(key.instance_uuid);
            } else if (key.fourcc == FOURCC_MESH) {
                removed = remove_mesh(key.instance_uuid);
            } else if (key.fourcc == FOURCC_COLV) {
                removed = impl_->collisions.erase(key.instance_uuid) != 0;
                removed = impl_->deferred_geometry_keys.erase(key) != 0 || removed;
                if (removed)
                    impl_->mark(key.fourcc, key.instance_uuid);
            }
            if (!removed) {
                impl_->content_hashes.erase(key);
                impl_->mark(key.fourcc, key.instance_uuid);
            }
        }

        // Only collect masks previously owned by cameras. DSRC also holds
        // embedded images, calibration and opaque imported assets.
        auto embedded = impl_->parameters.embedded_dataset();
        if (!embedded)
            return;
        if (*embedded) {
            for (const auto& entry : (**embedded).entries)
                bound.insert(ChunkKey{.fourcc = FOURCC_DSRC, .instance_uuid = entry.chunk_uuid});
        }
        std::unordered_set<core::Uuid> masks(previous_camera_masks.begin(), previous_camera_masks.end());
        for (const auto& [uuid, payload] : impl_->dataset_sources) {
            if (payload.impl_->mask_files->camera_mask.load(std::memory_order_relaxed))
                masks.insert(uuid);
        }
        for (const auto& uuid : masks) {
            if (!bound.contains(ChunkKey{.fourcc = FOURCC_DSRC, .instance_uuid = uuid}))
                (void)remove_dataset_source(uuid);
        }
    }

    std::vector<lfs::core::Uuid> ProjectDocument::splat_uuids() const {
        auto result = sorted_uuids(impl_->splats);
        for (const auto& key : impl_->deferred_geometry_keys) {
            if (key.fourcc == FOURCC_SPLT) {
                result.push_back(key.instance_uuid);
            }
        }
        std::ranges::sort(result, {}, [](const lfs::core::Uuid& uuid) {
            return uuid.bytes;
        });
        return result;
    }

    std::vector<lfs::core::Uuid>
    ProjectDocument::point_cloud_uuids() const {
        auto result = sorted_uuids(impl_->point_clouds);
        for (const auto& key : impl_->deferred_geometry_keys) {
            if (key.fourcc == FOURCC_PCLD) {
                result.push_back(key.instance_uuid);
            }
        }
        std::ranges::sort(result, {}, [](const lfs::core::Uuid& uuid) {
            return uuid.bytes;
        });
        return result;
    }

    std::vector<lfs::core::Uuid> ProjectDocument::mesh_uuids() const {
        auto result = sorted_uuids(impl_->meshes);
        for (const auto& key : impl_->deferred_geometry_keys) {
            if (key.fourcc == FOURCC_MESH) {
                result.push_back(key.instance_uuid);
            }
        }
        std::ranges::sort(result, {}, [](const lfs::core::Uuid& uuid) {
            return uuid.bytes;
        });
        return result;
    }

    lfs::Result<ProjectDocumentSaveReport>
    ProjectDocument::save(const std::filesystem::path& path,
                          const ProjectDocumentSaveOptions& options) {
        auto saved = save_impl(path, options, nullptr);
        if (!saved && impl_->source_path && impl_->source_reader) {
            std::error_code error;
            if (!detail::project_fs::exists(*impl_->source_path, error) && !error) {
                return save_impl(path, options, nullptr);
            }
        }
        return saved;
    }

    lfs::Result<ProjectDocumentSaveReport>
    ProjectDocument::save_preview(
        const std::span<const std::byte> png_bytes,
        const ProjectDocumentSaveOptions& options) {
        if (png_bytes.empty()) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::InvalidArgument,
                "The project preview is empty.",
                "A thumbnail-only write requires preview bytes",
                "THMB");
        }
        if (!impl_->source_path || !impl_->source_reader) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::FailedPrecondition,
                "This project has no path; use Save As.",
                "A thumbnail-only write requires a bound source generation",
                "project.path");
        }
        const auto compatibility =
            impl_->source_reader->write_compatibility();
        if (!compatibility.safe) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::Unsupported,
                "This project is read-only in the current LichtFeld version.",
                compatibility.reasons.empty()
                    ? std::string{
                          "unknown writer incompatibility"}
                    : compatibility.reasons.front(),
                "commit.write_compatibility");
        }
        auto normalized =
            normalized_absolute_path(*impl_->source_path);
        if (!normalized) {
            return std::move(normalized).error();
        }
        std::optional<ProjectWriter> writer;
        {
            auto opened = ProjectWriter::append(
                *normalized,
                AppendOptions{
                    .compatibility =
                        impl_->source_reader->reader_options(),
                    .index_compression = options.index_compression,
                    .disk_reserve_bytes = options.disk_reserve_bytes,
                    .boundary_observer = {},
                    .writer_lock_lease = options.writer_lock_lease,
                    .writer_lock_wait = options.writer_lock_wait,
                    .expected_project_uuid = impl_->project_uuid,
                    .expected_commit_uuid =
                        impl_->source_reader->commit().commit_uuid,
                });
            if (!opened) {
                return std::move(opened).error();
            }
            writer.emplace(std::move(*opened));
        }
        CommitOptions commit = options.commit;
        commit.kind = CommitKind::Explicit;
        if (commit.commit_uuid.is_nil()) {
            commit.commit_uuid = lfs::core::generate_uuid_v4();
        }
        if (commit.wallclock_unix_ns == 0) {
            commit.wallclock_unix_ns = unix_time_ns();
        }
        commit.min_reader_version =
            impl_->source_reader->commit().min_reader_version;
        commit.min_safe_writer_version =
            impl_->source_reader->commit().min_safe_writer_version;
        commit.extra_reader_capabilities =
            impl_->source_reader->commit().required_reader_capabilities;
        commit.extra_writer_capabilities =
            impl_->source_reader->commit().required_writer_capabilities;
        auto normalized_view_result =
            prepare_persisted_legacy_view_normalization(*impl_->source_reader, impl_->project_uuid);
        if (!normalized_view_result) {
            return std::move(normalized_view_result).error();
        }
        auto normalized_view = std::move(*normalized_view_result);
        std::optional<PreparedChunk> prepared_view;
        std::uint64_t preview_preflight_bytes = png_bytes.size();
        if (normalized_view) {
            auto prepared = ProjectWriter::prepare_chunk(
                normalized_view->bytes, normalized_view->options);
            if (!prepared) {
                return std::move(prepared).error();
            }
            auto total = checked_add(preview_preflight_bytes, prepared->stored_bytes(),
                                     "save_preview.preflight_bytes");
            if (!total) {
                return std::move(total).error();
            }
            preview_preflight_bytes = *total;
            prepared_view = std::move(*prepared);
        }
        if (auto planned = writer->plan_commit(commit); !planned) {
            return std::move(planned).error();
        }
        if (auto preflight = writer->preflight(preview_preflight_bytes);
            !preflight) {
            return std::move(preflight).error();
        }
        std::optional<ChunkKey> rewritten_preview_key;
        if (impl_->source_reader->preview().has_value()) {
            const auto& locator = *impl_->source_reader->preview();
            const auto row = std::ranges::find_if(
                impl_->source_reader->chunks(),
                [&locator](const ChunkInfo& candidate) {
                    return candidate.is_live() &&
                           candidate.key.fourcc == FOURCC_THMB &&
                           candidate.payload_offset == locator.offset &&
                           candidate.stored_bytes == locator.bytes;
                });
            if (row != impl_->source_reader->chunks().end()) {
                rewritten_preview_key = row->key;
            }
        }
        if (auto previewed = writer->set_preview(png_bytes); !previewed) {
            return std::move(previewed).error();
        }
        ProjectDocumentSaveReport report;
        ++report.rewritten_chunks;
        for (const auto& row : impl_->source_reader->chunks()) {
            if (!row.is_live()) {
                continue;
            }
            if (rewritten_preview_key == row.key) {
                continue;
            }
            if (prepared_view && normalized_view && row.key == normalized_view->key) {
                if (auto written = writer->write_prepared_chunk(row.key, *prepared_view);
                    !written) {
                    return std::move(written).error();
                }
                ++report.rewritten_chunks;
                continue;
            }
            auto proof = impl_->source_reader->make_clean_proof(
                row, DOCUMENT_CLEAN_BASELINE);
            if (!proof) {
                return std::move(proof).error();
            }
            if (auto reused = writer->reuse_if_clean(
                    *proof, DOCUMENT_CLEAN_BASELINE);
                !reused) {
                return std::move(reused).error();
            }
            ++report.reused_chunks;
        }
        if (auto committed = writer->commit(); !committed) {
            return std::move(committed).error();
        }
        writer.reset();
        if (normalized_view) {
            impl_->content_hashes.insert_or_assign(
                normalized_view->key, xxh3_128(normalized_view->bytes));
            if (!impl_->dirty.contains(normalized_view->key)) {
                impl_->view = std::move(normalized_view->chapter);
            }
        }
        if (auto refreshed =
                impl_->refresh_clean_proofs_preserving_dirty(*normalized);
            !refreshed) {
            return std::move(refreshed).error();
        }
        report.generation = impl_->source_reader->commit().generation;
        report.commit_uuid = impl_->source_reader->commit().commit_uuid;
        report.snapshot_uuid = impl_->source_reader->commit().snapshot_uuid;
        return report;
    }

    lfs::Result<ProjectDocumentSaveReport>
    ProjectDocument::save_autosave(
        const std::filesystem::path& sidecar_path,
        const ProjectDocumentAutosaveOptions& options) {
        ProjectDocumentSaveOptions save_options;
        save_options.commit = CommitOptions{
            .kind = CommitKind::Autosave,
            .commit_uuid =
                options.commit_uuid.is_nil()
                    ? lfs::core::generate_uuid_v4()
                    : options.commit_uuid,
            .snapshot_uuid = options.snapshot_uuid,
            .wallclock_unix_ns =
                options.wallclock_unix_ns == 0
                    ? unix_time_ns()
                    : options.wallclock_unix_ns,
            .min_reader_version =
                impl_->source_reader
                    ? impl_->source_reader
                          ->commit()
                          .min_reader_version
                    : Version{1, 0},
            .min_safe_writer_version =
                impl_->source_reader
                    ? impl_->source_reader
                          ->commit()
                          .min_safe_writer_version
                    : Version{1, 0},
            .extra_reader_capabilities =
                impl_->source_reader
                    ? impl_->source_reader
                          ->commit()
                          .required_reader_capabilities
                    : CapabilitySet{},
            .extra_writer_capabilities =
                impl_->source_reader
                    ? impl_->source_reader
                          ->commit()
                          .required_writer_capabilities
                    : CapabilitySet{},
        };
        save_options.file_uuid = options.file_uuid;
        save_options.index_compression =
            options.index_compression;
        save_options.disk_reserve_bytes =
            options.disk_reserve_bytes;
        return save_impl(
            sidecar_path, save_options, &options);
    }

    lfs::Result<void>
    ProjectDocument::prepare_recovery_autosave(
        const std::filesystem::path& sidecar_path) {
        auto sidecar = ProjectReader::open(sidecar_path);
        if (!sidecar) {
            return lfs::Result<void>::failure(
                std::move(sidecar).error());
        }
        for (const auto& row : sidecar->chunks()) {
            if (row.row_kind == RowKind::Tombstone) {
                impl_->recovery_autosave_tombstones.insert(
                    row.key);
                continue;
            }
            if (row.row_kind != RowKind::Live) {
                continue;
            }
            impl_->recovery_autosave_live_keys.insert(
                row.key);
            impl_->dirty.insert(row.key);
            const auto forget_clean_proof =
                [&row](auto& payloads) {
                    const auto found =
                        payloads.find(
                            row.key.instance_uuid);
                    if (found != payloads.end()) {
                        found->second.impl_->proof.reset();
                    }
                };
            if (row.key.fourcc == FOURCC_CKPT) {
                forget_clean_proof(
                    impl_->checkpoints);
            } else if (row.key.fourcc == FOURCC_PPIS) {
                forget_clean_proof(
                    impl_->ppisp_payloads);
            } else if (row.key.fourcc == FOURCC_DSRC) {
                forget_clean_proof(
                    impl_->dataset_sources);
            } else if (row.key.fourcc == FOURCC_SFMO) {
                forget_clean_proof(
                    impl_->sfm_observations);
            }
        }
        ++impl_->dirty_epoch;
        return {};
    }

    lfs::Result<ProjectDocumentSaveReport>
    ProjectDocument::save_impl(
        const std::filesystem::path& path,
        const ProjectDocumentSaveOptions& options,
        const ProjectDocumentAutosaveOptions* autosave) try {
        const bool is_autosave = autosave != nullptr;
        const auto save_started = std::chrono::steady_clock::now();
        auto preview_finished = save_started;
        auto payload_finished = save_started;
        auto writer_setup_finished = save_started;
        auto chunks_finished = save_started;
        const auto log_save_stages = [&](const auto finished) {
            const auto milliseconds = [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(end - begin)
                    .count();
            };
            LOG_DEBUG(
                "Project document save stages: autosave={} preview_prepare={:.3f} ms payload_prepare={:.3f} ms writer_setup={:.3f} ms chunk_write={:.3f} ms commit={:.3f} ms total={:.3f} ms",
                is_autosave,
                milliseconds(save_started, preview_finished),
                milliseconds(preview_finished, payload_finished),
                milliseconds(payload_finished, writer_setup_finished),
                milliseconds(writer_setup_finished, chunks_finished),
                milliseconds(chunks_finished, finished),
                milliseconds(save_started, finished));
        };
        if (!options.preview_png.empty() &&
            ((options.commit.kind != CommitKind::Explicit &&
              options.commit.kind != CommitKind::Recovered) ||
             is_autosave)) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::FailedPrecondition,
                "Only an explicit project save may regenerate the preview.",
                "Automatic saves must carry THMB forward",
                "save.preview_png");
        }
        std::vector<std::byte> dataset_preview;
        std::span<const std::byte> preview_png = options.preview_png;
#if !defined(LFS_FORMAT_TEST_TARGET)
        const bool has_existing_preview =
            impl_->source_reader &&
            impl_->source_reader->preview().has_value();
        if (!is_autosave && options.regenerate_dataset_preview &&
            !options.remove_preview && !has_existing_preview &&
            preview_png.empty() &&
            !options.leave_unbound &&
            (options.commit.kind == CommitKind::Explicit ||
             options.commit.kind == CommitKind::Recovered)) {
            const auto project_root =
                impl_->source_path ? impl_->source_path->parent_path()
                                   : std::filesystem::path{};
            if (const auto first = first_dataset_image(
                    impl_->project, impl_->references, impl_->parameters,
                    project_root)) {
                auto encoded = dataset_preview_png(*first);
                if (encoded) {
                    dataset_preview = std::move(*encoded);
                    preview_png = dataset_preview;
                } else {
                    LOG_WARN(
                        "Could not encode dataset image as project preview: {}",
                        lfs::format_for_developer(encoded.error()));
                }
            }
        }
#endif
        preview_finished = std::chrono::steady_clock::now();
        auto normalized = normalized_absolute_path(path);
        if (!normalized) {
            return std::move(normalized).error();
        }
        std::shared_ptr<ProjectReader> recovery_base_reader;
        if (impl_->source_reader) {
            const auto compatibility =
                impl_->source_reader->write_compatibility();
            if (!compatibility.safe) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::Unsupported,
                    "This project is read-only in the current LichtFeld version.",
                    std::format(
                        "project save refused before writing bytes: {}",
                        compatibility.reasons.empty()
                            ? std::string{"unknown writer incompatibility"}
                            : compatibility.reasons.front()),
                    "commit.write_compatibility");
            }
        }
        if (impl_->missing_opaque_preservation_capability) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::Unsupported,
                "This project is read-only because its opaque chapters cannot be safely updated.",
                "opaque rows require writer capability bit 5 and supported encoding for managed shader state",
                "commit.required_writer_capabilities");
        }
        if (impl_->missing_retained_json_capability) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::Unsupported,
                "This project is read-only because it contains retained JSON fields without a preservation declaration.",
                "safe append requires required_writer_capabilities bit 6 (RETAINED_JSON_FIELDS)",
                "commit.required_writer_capabilities");
        }
        if (!is_autosave && impl_->source_path &&
            *impl_->source_path != *normalized) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::FailedPrecondition,
                "Saving an opened project to another path is not part of the "
                "core chapter layer.",
                "Save As and transactional project switching are P6; append "
                "to the opened source path",
                "project.path");
        }
        if (is_autosave) {
            if (!impl_->source_path ||
                !impl_->source_reader ||
                autosave->base_explicit_commit_uuid.is_nil() ||
                autosave->autosave_sequence == 0) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The autosave has no durable explicit base.",
                    "sidecar publication requires an opened master, "
                    "base commit UUID, and positive sequence",
                    "autosave.binding");
            }
            const auto& base_path =
                autosave->recovery_base_path
                    ? *autosave->recovery_base_path
                    : *impl_->source_path;
            const auto expected_sidecar = autosave_sidecar_path(base_path);
            auto expected_normalized =
                normalized_absolute_path(
                    expected_sidecar);
            if (!expected_normalized ||
                *expected_normalized != *normalized) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::InvalidArgument,
                    "Autosave uses one bounded project sidecar.",
                    std::format(
                        "expected '{}'",
                        lfs::core::path_to_utf8(expected_sidecar)),
                    "autosave.path");
            }
            if (autosave->recovery_base_path) {
                auto opened_base = ProjectReader::open(
                    base_path,
                    impl_->source_reader->reader_options());
                if (!opened_base) {
                    return std::move(opened_base).error();
                }
                if (opened_base->superblock().project_uuid !=
                        impl_->project_uuid ||
                    opened_base->commit().commit_uuid !=
                        autosave->base_explicit_commit_uuid) {
                    return fail<ProjectDocumentSaveReport>(
                        lfs::ErrorCode::FailedPrecondition,
                        "The recovery autosave base is no longer current.",
                        "the original master identity or commit changed",
                        "autosave.base_commit_uuid");
                }
                recovery_base_reader =
                    std::make_shared<ProjectReader>(
                        std::move(*opened_base));
            } else if (
                impl_->source_reader->commit().commit_uuid !=
                autosave->base_explicit_commit_uuid) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The autosave base is no longer current.",
                    "the document source head differs from the requested "
                    "base explicit commit UUID",
                    "autosave.base_commit_uuid");
            }
        } else if (!impl_->source_path) {
            if (auto preflight = preflight_first_save_destination(
                    *normalized,
                    options.allow_existing_destination_replacement);
                !preflight) {
                return std::move(preflight).error();
            }
        }

        CommitOptions commit = options.commit;
        set_temporal_splat_capability(impl_->splats, commit);
        const bool has_shaders = !impl_->shaders.dom().get_json("assets")->empty() || !impl_->shaders.dom().get_json("bindings")->empty();
        set_camera_capabilities(impl_->scene_graph, commit);
        const bool custom_reveal = impl_->sequencer.dom().get<int>("timeline.reveal_clip.effect") == 12;
        commit.recompute_shader_capabilities = true;
        commit.extra_reader_capabilities.set(USER_SHADERS_V1, custom_reveal);
        commit.extra_writer_capabilities.set(USER_SHADERS_V1, has_shaders || custom_reveal);
        if (has_shaders)
            commit.extra_writer_capabilities.set(OPAQUE_CHUNK_PRESERVATION);
        const auto files = impl_->editor.dom().get_json("open_files");
        if (custom_reveal || (files && std::ranges::any_of(*files, [](const auto& f) { return f.contains("kind") && f["kind"] == "shader"; })))
            commit.extra_writer_capabilities.set(RETAINED_JSON_FIELDS);
        if (auto scene_nodes = impl_->scene_graph.nodes(); scene_nodes && std::ranges::any_of(*scene_nodes, [](const auto& node) {
                                                               return node.payload && node.payload->fourcc == "DSRC";
                                                           })) {
            commit.extra_reader_capabilities.set(ENCODED_SCENE_ASSETS);
            commit.extra_writer_capabilities.set(ENCODED_SCENE_ASSETS);
        }
        if (references_tilesets(impl_->scene_graph)) {
            commit.extra_reader_capabilities.set(TILESET_REFERENCES);
            commit.extra_writer_capabilities.set(TILESET_REFERENCES);
        }
        const bool retains_unknown_json =
            impl_->project.dom().get_json("license").has_value() ||
            has_unknown_json_root(FOURCC_PROJ, impl_->project.dom()) ||
            has_unknown_json_root(FOURCC_REFS, impl_->references.dom()) ||
            has_unknown_json_root(FOURCC_SCNG, impl_->scene_graph.dom()) ||
            has_unknown_json_root(FOURCC_PRMS, impl_->parameters.dom()) ||
            has_unknown_json_root(FOURCC_GUIL, impl_->gui_layout.dom()) ||
            has_unknown_json_root(FOURCC_VIEW, impl_->view.dom()) ||
            has_unknown_json_root(FOURCC_SHDR, impl_->shaders.dom()) ||
            has_unknown_json_root(FOURCC_EDTR, impl_->editor.dom()) ||
            has_unknown_json_root(FOURCC_SEQR, impl_->sequencer.dom()) ||
            has_unknown_json_root(FOURCC_NODE, impl_->nodes.dom());
        if (retains_unknown_json) {
            commit.extra_writer_capabilities.set(
                RETAINED_JSON_FIELDS);
        }
        if (!impl_->dataset_sources.empty() || !impl_->sfm_observations.empty()) {
            commit.extra_writer_capabilities.set(
                OPAQUE_CHUNK_PRESERVATION);
        }
        if (commit.wallclock_unix_ns == 0) {
            commit.wallclock_unix_ns = unix_time_ns();
        }
        auto bound_checkpoint = bound_checkpoint_uuid();
        if (!bound_checkpoint) {
            return std::move(bound_checkpoint).error();
        }
        if (*bound_checkpoint) {
            const auto& snapshot_uuid = **bound_checkpoint;
            if (commit.snapshot_uuid.is_nil()) {
                commit.snapshot_uuid = snapshot_uuid;
            } else if (commit.snapshot_uuid != snapshot_uuid) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The commit and checkpoint snapshot identities differ.",
                    std::format(
                        "commit snapshot {} must equal CKPT instance {}",
                        commit.snapshot_uuid.to_string(),
                        snapshot_uuid.to_string()),
                    "commit.snapshot_uuid");
            }
        }
        if (impl_->checkpoints.size() > 1) {
            commit.min_reader_version = std::max(
                commit.min_reader_version, CURRENT_CONTAINER_VERSION);
            commit.min_safe_writer_version = std::max(
                commit.min_safe_writer_version, CURRENT_CONTAINER_VERSION);
        }
        if (is_autosave && commit.snapshot_uuid.is_nil()) {
            commit.snapshot_uuid =
                lfs::core::generate_uuid_v4();
        }
        auto staged_project =
            ProjectChapter::from_bytes(impl_->project.to_bytes());
        if (!staged_project) {
            return std::move(staged_project).error();
        }
        if (auto modified = staged_project->set_modified_at_unix_ns(
                commit.wallclock_unix_ns);
            !modified) {
            return std::move(modified).error();
        }

        std::map<ChunkKey, EncodedChunk, ChunkKeyLess> encoded;
        std::map<ChunkKey, Hash128, ChunkKeyLess> hashes =
            impl_->content_hashes;

        const auto add_encoded =
            [&](const ChunkKey& key, std::vector<std::byte> bytes,
                ChunkWriteOptions write_options) {
                encoded.emplace(
                    key, EncodedChunk{
                             .key = key,
                             .bytes = std::move(bytes),
                             .options = write_options,
                         });
            };

        const ChunkKey project_key = impl_->key(FOURCC_PROJ);
        const ChunkKey references_key = impl_->key(FOURCC_REFS);
        const ChunkKey scene_key = impl_->key(FOURCC_SCNG);
        const ChunkKey selection_key = impl_->key(FOURCC_SELM);
        const ChunkKey parameters_key = impl_->key(FOURCC_PRMS);
        const ChunkKey gui_layout_key = impl_->key(FOURCC_GUIL);
        const ChunkKey view_key = impl_->key(FOURCC_VIEW);
        const ChunkKey shader_key = impl_->key(FOURCC_SHDR);
        const ChunkKey editor_key = impl_->key(FOURCC_EDTR);
        const ChunkKey sequencer_key = impl_->key(FOURCC_SEQR);
        const ChunkKey nodes_key = impl_->key(FOURCC_NODE);
        const ChunkKey metrics_key = impl_->key(FOURCC_METR);

        std::optional<ReferencesChapter> staged_references;
        if (!impl_->source_path && !is_autosave && !options.leave_unbound) {
            // The dataset was captured before this project had a directory.
            auto dataset = staged_project->dataset_reference();
            if (!dataset)
                return std::move(dataset).error();
            if (*dataset && !find_dataset_source(**dataset)) {
                auto reference = impl_->references.find(**dataset);
                if (!reference)
                    return std::move(reference).error();
                if (*reference && (*reference)->locator.base == LocatorBase::Absolute) {
                    const auto live_path = lfs::core::utf8_to_path((*reference)->locator.preferred);
                    if (live_path.is_absolute()) {
                        auto locator = make_path_reference_locator(normalized->parent_path(), live_path);
                        if (locator.base == LocatorBase::Project) {
                            const auto relative = lfs::core::utf8_to_path(locator.preferred);
                            if (*relative.begin() != "..") {
                                if ((*reference)->locator.absolute_fallback)
                                    locator.absolute_fallback = (*reference)->locator.absolute_fallback;
                                staged_references = impl_->references;
                                if (auto updated = staged_references->update_locator(**dataset, locator); !updated)
                                    return std::move(updated).error();
                            }
                        }
                    }
                }
            }
        }
        if (impl_->dirty_or_new(references_key)) {
            const auto& references = staged_references ? *staged_references : impl_->references;
            add_encoded(references_key, references.to_bytes(), json_options());
        }
        if (impl_->dirty_or_new(scene_key)) {
            add_encoded(scene_key, impl_->scene_graph.to_bytes(),
                        json_options());
        }
        if (impl_->dirty_or_new(parameters_key)) {
            add_encoded(parameters_key, impl_->parameters.to_bytes(),
                        json_options());
        }
        if (impl_->dirty_or_new(selection_key)) {
            auto bytes = encode_selection_chapter(impl_->selection);
            if (!bytes) {
                return std::move(bytes).error();
            }
            add_encoded(selection_key, std::move(*bytes),
                        selection_options());
        }
        if (impl_->dirty_or_new(gui_layout_key)) {
            add_encoded(gui_layout_key, impl_->gui_layout.to_bytes(),
                        json_options());
        }
        std::optional<ViewSessionChapter> normalized_view;
        if (const auto view_version = impl_->view.dom().get<int>("version");
            view_version && *view_version == 1) {
            if (const auto env_mode = impl_->view.dom().get<int>("render_settings.environment_mode");
                env_mode && *env_mode == 2) {
                normalized_view = impl_->view;
                if (auto s = normalized_view->dom().set("render_settings.environment_mode", 0); !s)
                    return std::move(s).error();
                if (auto s = normalized_view->dom().set("render_settings.environment_mode_skysphere", true); !s)
                    return std::move(s).error();
            }
        }
        if (normalized_view || impl_->dirty_or_new(view_key)) {
            const auto& view = normalized_view ? *normalized_view : impl_->view;
            add_encoded(view_key, view.to_bytes(),
                        json_options());
        }
        if (has_shaders && impl_->dirty_or_new(shader_key))
            add_encoded(shader_key, impl_->shaders.to_bytes(), json_options());
        if (impl_->dirty_or_new(editor_key)) {
            add_encoded(editor_key, impl_->editor.to_bytes(),
                        json_options());
        }
        if (impl_->dirty_or_new(sequencer_key)) {
            add_encoded(sequencer_key, impl_->sequencer.to_bytes(),
                        json_options());
        }
        // A project without node graphs carries no NODE chapter, so saving an older project
        // leaves its view content unchanged; a stored chapter is rewritten even when emptied.
        if (impl_->dirty_or_new(nodes_key) &&
            (impl_->source_rows.contains(nodes_key) ||
             impl_->nodes.dom().dump() != default_session_chapter_dom(SessionJsonChapterKind::Nodes).dump())) {
            add_encoded(nodes_key, impl_->nodes.to_bytes(), json_options());
        }
        if (impl_->dirty_or_new(metrics_key) && !options.omit_metrics) {
            auto bytes = impl_->metrics.to_bytes();
            if (!bytes) {
                return std::move(bytes).error();
            }
            add_encoded(metrics_key, std::move(*bytes),
                        json_options());
        }

        for (const auto& [uuid, payload] : impl_->splats) {
            const ChunkKey key{
                .fourcc = FOURCC_SPLT,
                .instance_uuid = uuid,
            };
            if (!impl_->dirty_or_new(key)) {
                continue;
            }
            std::vector<std::byte> bytes(payload.bytes().begin(),
                                         payload.bytes().end());
            hashes.insert_or_assign(key, xxh3_128(bytes));
            add_encoded(key, std::move(bytes),
                        ChunkWriteOptions{.chunk_version = P3_CHUNK_VERSION,
                                          .compression = Compression::ZstdFramed,
                                          .tensor_payload = true,
                                          .block_crcs = payload.bytes().size() >= BLOCK_CRC_REQUIRED_AT,
                                          .expected_stream_bytes = std::nullopt});
        }
        for (const auto& [uuid, payload] : impl_->point_clouds) {
            const ChunkKey key{
                .fourcc = FOURCC_PCLD,
                .instance_uuid = uuid,
            };
            if (!impl_->dirty_or_new(key)) {
                continue;
            }
            auto bytes = encode_point_cloud_payload(payload);
            if (!bytes) {
                return std::move(bytes).error();
            }
            hashes.insert_or_assign(key, xxh3_128(*bytes));
            const auto size = bytes->size();
            add_encoded(key, std::move(*bytes), tensor_options(size));
        }
        for (const auto& [uuid, payload] : impl_->meshes) {
            const ChunkKey key{
                .fourcc = FOURCC_MESH,
                .instance_uuid = uuid,
            };
            if (!impl_->dirty_or_new(key)) {
                continue;
            }
            auto bytes = encode_mesh_payload(payload);
            if (!bytes) {
                return std::move(bytes).error();
            }
            hashes.insert_or_assign(key, xxh3_128(*bytes));
            const auto size = bytes->size();
            add_encoded(key, std::move(*bytes), tensor_options(size));
        }
        for (const auto& [uuid, volume] : impl_->collisions) {
            const ChunkKey key{.fourcc = FOURCC_COLV, .instance_uuid = uuid};
            if (!impl_->dirty_or_new(key))
                continue;
            auto bytes = encodeCollision(*volume);
            const auto size = bytes.size();
            add_encoded(key, std::move(bytes), tensor_options(size));
        }

        auto embedded = staged_project->embedded_payload_provenance();
        if (!embedded) {
            return std::move(embedded).error();
        }
        std::unordered_map<std::string, EmbeddedPayloadProvenance>
            provenance_by_payload;
        for (const auto& record : *embedded) {
            provenance_by_payload.emplace(
                payload_identity(record.node_uuid, record.fourcc), record);
        }
        for (const auto& [key, hash] : hashes) {
            if (key.fourcc != FOURCC_SPLT && key.fourcc != FOURCC_PCLD &&
                key.fourcc != FOURCC_MESH) {
                continue;
            }
            const std::string fourcc = key.fourcc.to_string();
            const auto found = provenance_by_payload.find(
                payload_identity(key.instance_uuid, fourcc));
            if (found == provenance_by_payload.end()) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::FailedPrecondition,
                    "An embedded payload is missing its import provenance.",
                    std::format(
                        "{} instance {} requires locator, import fingerprint, "
                        "and content hash before save",
                        fourcc, key.instance_uuid.to_string()),
                    "PROJ.embedded_payloads");
            }
            auto updated = found->second;
            updated.content_xxh3_128 = hash;
            if (auto result =
                    staged_project->upsert_embedded_payload_provenance(updated);
                !result) {
                return std::move(result).error();
            }
        }
        if (auto valid = impl_->validate(*staged_project, hashes); !valid) {
            return std::move(valid).error();
        }
        add_encoded(project_key, staged_project->to_bytes(),
                    json_options());
        payload_finished = std::chrono::steady_clock::now();

        std::set<ChunkKey, ChunkKeyLess> desired{
            project_key,
            references_key,
            scene_key,
            selection_key,
            parameters_key,
            gui_layout_key,
            view_key,
            editor_key,
            sequencer_key,
            nodes_key,
            metrics_key,
        };
        if (has_shaders)
            desired.insert(shader_key);
        if (options.omit_metrics)
            desired.erase(metrics_key);
        for (const auto& [uuid, ignored] : impl_->splats) {
            (void)ignored;
            desired.insert(
                ChunkKey{.fourcc = FOURCC_SPLT, .instance_uuid = uuid});
        }
        for (const auto& [uuid, ignored] : impl_->point_clouds) {
            (void)ignored;
            desired.insert(
                ChunkKey{.fourcc = FOURCC_PCLD, .instance_uuid = uuid});
        }
        for (const auto& [uuid, ignored] : impl_->meshes) {
            (void)ignored;
            desired.insert(
                ChunkKey{.fourcc = FOURCC_MESH, .instance_uuid = uuid});
        }
        for (const auto& uuid : impl_->collisions | std::views::keys)
            desired.insert(ChunkKey{.fourcc = FOURCC_COLV, .instance_uuid = uuid});
        desired.insert(
            impl_->deferred_geometry_keys.begin(),
            impl_->deferred_geometry_keys.end());
        for (const auto& [uuid, ignored] : impl_->checkpoints) {
            (void)ignored;
            desired.insert(
                ChunkKey{.fourcc = FOURCC_CKPT, .instance_uuid = uuid});
        }
        for (const auto& [uuid, ignored] : impl_->ppisp_payloads) {
            (void)ignored;
            desired.insert(
                ChunkKey{.fourcc = FOURCC_PPIS, .instance_uuid = uuid});
        }
        for (const auto& [uuid, ignored] : impl_->dataset_sources) {
            (void)ignored;
            desired.insert(
                ChunkKey{.fourcc = FOURCC_DSRC, .instance_uuid = uuid});
        }
        for (const auto& [uuid, ignored] : impl_->sfm_observations) {
            (void)ignored;
            desired.insert(
                ChunkKey{.fourcc = FOURCC_SFMO, .instance_uuid = uuid});
        }

        std::optional<ChunkKey> superseded;
        auto keep_all_preference = impl_->keep_all_checkpoints(options);
        if (!keep_all_preference)
            return std::move(keep_all_preference).error();
        const bool keep_all = *keep_all_preference;
        if (!is_autosave && !keep_all) {
            auto found = impl_->superseded_checkpoint(*bound_checkpoint);
            if (!found)
                return std::move(found).error();
            superseded = *found;
            if (superseded)
                desired.erase(*superseded);
        }
        std::error_code source_error;
        const bool missing_source = !is_autosave && impl_->source_path &&
                                    !detail::project_fs::exists(*normalized, source_error);
        if (source_error)
            return fail<ProjectDocumentSaveReport>(lfs::ErrorCode::Unavailable,
                                                   "The project destination could not be inspected.", source_error.message(), "project.path");
        bool rewrite = missing_source;
        std::uint64_t resulting_live = 0;
        std::uint64_t superseded_bytes = 0;
        std::map<ChunkKey, std::shared_ptr<const PreparedChunk>, ChunkKeyLess> prepared;
        if (!is_autosave && !keep_all && impl_->source_reader) {
            // Prepare once, then publish these exact compressed bytes in either
            // mode. Counting logical tensor bytes would choose the wrong mode.
            for (const auto& [key, chunk] : encoded) {
                auto value = ProjectWriter::prepare_chunk(chunk.bytes, chunk.options);
                if (!value)
                    return std::move(value).error();
                prepared.emplace(key, std::make_shared<const PreparedChunk>(std::move(*value)));
            }
            const auto prepare_lazy = [&](Fourcc fourcc, const auto& payloads) -> lfs::Result<void> {
                for (const auto& [uuid, payload] : payloads) {
                    const ChunkKey key{fourcc, uuid};
                    if (!desired.contains(key) || !(payload.impl_->owned || payload.impl_->prepared))
                        continue;
                    if (payload.impl_->prepared) {
                        prepared.emplace(key, payload.impl_->prepared);
                        continue;
                    }
                    auto value = ProjectWriter::prepare_chunk(payload.impl_->owned_bytes,
                                                              lazy_binary_options(fourcc, payload.size()));
                    if (!value)
                        return lfs::Result<void>::failure(std::move(value).error());
                    prepared.emplace(key, std::make_shared<const PreparedChunk>(std::move(*value)));
                }
                return {};
            };
            if (auto r = prepare_lazy(FOURCC_CKPT, impl_->checkpoints); !r)
                return std::move(r).error();
            if (auto r = prepare_lazy(FOURCC_PPIS, impl_->ppisp_payloads); !r)
                return std::move(r).error();
            if (auto r = prepare_lazy(FOURCC_DSRC, impl_->dataset_sources); !r)
                return std::move(r).error();
            if (auto r = prepare_lazy(FOURCC_SFMO, impl_->sfm_observations); !r)
                return std::move(r).error();
            auto stats = project_storage_stats(*impl_->source_reader);
            if (!stats)
                return std::move(stats).error();
            resulting_live = APPEND_REGION_OFFSET + COMMIT_RECORD_BYTES + INDEX_HEADER_BYTES;
            const auto count = [&](std::uint64_t bytes) -> lfs::Result<void> {
                auto sum = checked_add(resulting_live, bytes, "save.resulting_live_bytes");
                if (!sum)
                    return lfs::Result<void>::failure(std::move(sum).error());
                resulting_live = *sum;
                return {};
            };
            const auto occupied = [](const ChunkInfo& row) {
                const auto trailing = (row.flags & TENSOR_PAYLOAD) != 0
                                          ? (TENSOR_PAYLOAD_ALIGNMENT - (row.payload_offset + row.stored_bytes) % TENSOR_PAYLOAD_ALIGNMENT) % TENSOR_PAYLOAD_ALIGNMENT
                                          : 0;
                return row.payload_offset - row.header_offset + row.stored_bytes + trailing +
                       (row.block_crc_table ? BLOCK_CRC_HEADER_BYTES + row.block_crc_table->entries.size() * sizeof(std::uint32_t) : 0);
            };
            if (superseded)
                superseded_bytes = occupied(*impl_->source_reader->find(*superseded));
            for (const auto& row : impl_->source_reader->chunks()) {
                if (!row.is_live() || prepared.contains(row.key) ||
                    ((is_project_managed_fourcc(row.key.fourcc) || is_lazy_binary_fourcc(row.key.fourcc)) && !desired.contains(row.key)) ||
                    (row.key.fourcc == FOURCC_THMB && (options.remove_preview || !preview_png.empty())))
                    continue;
                if (auto r = count(occupied(row) + INDEX_ROW_BYTES); !r)
                    return std::move(r).error();
            }
            for (const auto& [key, value] : prepared) {
                (void)key;
                if (auto r = count(value->occupied_bytes() + INDEX_ROW_BYTES); !r)
                    return std::move(r).error();
            }
            if (!preview_png.empty()) {
                if (auto r = count(preview_png.size() + CHUNK_HEADER_BYTES + INDEX_ROW_BYTES); !r)
                    return std::move(r).error();
            }
            rewrite = rewrite || checkpoint_rewrite_required(stats->dead_bytes, superseded_bytes, resulting_live);
        }

        auto planned_bytes = preflight_bytes(encoded);
        if (!planned_bytes) {
            return std::move(planned_bytes).error();
        }
        const auto add_lazy_preflight =
            [&](const auto& payloads) -> lfs::Result<void> {
            for (const auto& [uuid, payload] : payloads) {
                (void)uuid;
                if (payload.is_clean_reference()) {
                    continue;
                }
                auto added = checked_add(
                    *planned_bytes, payload.size(),
                    "save.lazy_binary_bytes");
                if (!added) {
                    return lfs::Result<void>::failure(
                        std::move(added).error());
                }
                *planned_bytes = *added;
            }
            return {};
        };
        if (auto result = add_lazy_preflight(impl_->checkpoints);
            !result) {
            return std::move(result).error();
        }
        if (auto result = add_lazy_preflight(impl_->ppisp_payloads);
            !result) {
            return std::move(result).error();
        }
        if (auto result = add_lazy_preflight(impl_->dataset_sources);
            !result) {
            return std::move(result).error();
        }
        if (auto result = add_lazy_preflight(impl_->sfm_observations);
            !result) {
            return std::move(result).error();
        }
        if (!preview_png.empty()) {
            auto added = checked_add(
                *planned_bytes, preview_png.size(),
                "save.preview_bytes");
            if (!added) {
                return std::move(added).error();
            }
            *planned_bytes = *added;
        }

        std::optional<ProjectWriter> writer;
        if (is_autosave) {
            auto created =
                staged_project->created_at_unix_ns();
            if (!created) {
                return std::move(created).error();
            }
            auto result = ProjectWriter::create(
                *normalized,
                CreateOptions{
                    .project_uuid =
                        impl_->project_uuid,
                    .file_uuid =
                        autosave->file_uuid,
                    .role =
                        ContainerRole::
                            AutosaveSidecar,
                    .base_explicit_commit_uuid =
                        autosave
                            ->base_explicit_commit_uuid,
                    .autosave_sequence =
                        autosave->autosave_sequence,
                    .sidecar_snapshot_uuid =
                        commit.snapshot_uuid,
                    .creation_time_unix_ns =
                        *created,
                    .index_compression =
                        autosave->index_compression,
                    .disk_reserve_bytes =
                        autosave
                            ->disk_reserve_bytes,
                    .boundary_observer =
                        autosave
                            ->boundary_observer,
                    .writer_lock_anchor_compatibility =
                        impl_->source_reader
                            ->reader_options(),
                    .writer_lock_anchor =
                        autosave->recovery_base_path
                            ? *autosave->recovery_base_path
                            : *impl_->source_path,
                    .writer_lock_lease =
                        autosave->writer_lock_lease,
                });
            if (!result) {
                return std::move(result).error();
            }
            writer.emplace(std::move(*result));
        } else if (impl_->source_path && !rewrite) {
            auto result = ProjectWriter::append(
                *normalized,
                AppendOptions{
                    .compatibility =
                        impl_->source_reader->reader_options(),
                    .index_compression = options.index_compression,
                    .disk_reserve_bytes = options.disk_reserve_bytes,
                    .boundary_observer = options.boundary_observer,
                    .writer_lock_lease =
                        options.writer_lock_lease,
                    .writer_lock_wait =
                        options.writer_lock_wait,
                    .expected_project_uuid = impl_->project_uuid,
                    .expected_commit_uuid = impl_->source_reader->commit().commit_uuid,
                });
            if (!result) {
                return std::move(result).error();
            }
            writer.emplace(std::move(*result));
        } else {
            auto created = staged_project->created_at_unix_ns();
            if (!created) {
                return std::move(created).error();
            }
            auto result = ProjectWriter::create(
                *normalized,
                CreateOptions{
                    .project_uuid = impl_->project_uuid,
                    .file_uuid = options.file_uuid,
                    .role = ContainerRole::Master,
                    .base_explicit_commit_uuid = {},
                    .autosave_sequence = 0,
                    .sidecar_snapshot_uuid = {},
                    .creation_time_unix_ns = *created,
                    .index_compression = options.index_compression,
                    .disk_reserve_bytes = options.disk_reserve_bytes,
                    .boundary_observer = options.boundary_observer,
                    .writer_lock_anchor =
                        std::nullopt,
                    .writer_lock_lease =
                        options.writer_lock_lease,
                    .expected_project_uuid = impl_->source_reader || !options.allow_existing_destination_replacement ? impl_->project_uuid : lfs::core::Uuid{},
                    .expected_commit_uuid = impl_->source_reader ? impl_->source_reader->commit().commit_uuid : lfs::core::Uuid{},
                    .writer_lock_wait = options.writer_lock_wait,
                    .compatibility = impl_->source_reader ? impl_->source_reader->reader_options() : ReaderOptions{},
                });
            if (!result) {
                return std::move(result).error();
            }
            writer.emplace(std::move(*result));
        }
        if (rewrite && impl_->source_reader) {
            const auto& source_commit = impl_->source_reader->commit();
            commit.min_reader_version = std::max(commit.min_reader_version, source_commit.min_reader_version);
            commit.min_safe_writer_version = std::max(commit.min_safe_writer_version, source_commit.min_safe_writer_version);
            auto inherited_reader = source_commit.required_reader_capabilities;
            auto inherited_writer = source_commit.required_writer_capabilities;
            if (commit.recompute_shader_capabilities) {
                inherited_reader.set(USER_SHADERS_V1, false);
                inherited_writer.set(USER_SHADERS_V1, false);
            }
            commit.extra_reader_capabilities |= inherited_reader;
            commit.extra_writer_capabilities |= inherited_writer;
        }
        if (auto result = writer->plan_commit(commit); !result) {
            return std::move(result).error();
        }
        if (recovery_base_reader) {
            // Payloads the original master does not contain are copied into
            // the sidecar below. Count them here so disk preflight matches
            // the bytes that copy actually writes.
            const auto count_recovered_copy =
                [&](const ChunkInfo& source,
                    const bool opaque_carry) -> lfs::Result<void> {
                if (opaque_carry || encoded.contains(source.key) ||
                    recovery_base_reader->find(source.key) != nullptr) {
                    return {};
                }
                if (!desired.contains(source.key) &&
                    is_project_managed_fourcc(source.key.fourcc)) {
                    return {};
                }
                auto added = checked_add(
                    *planned_bytes, source.stored_bytes,
                    "save.recovered_payload_bytes");
                if (!added) {
                    return lfs::Result<void>::failure(
                        std::move(added).error());
                }
                *planned_bytes = *added;
                return {};
            };
            for (const auto& [key, source] : impl_->source_rows) {
                const bool recovery_lazy_override =
                    impl_->recovery_autosave_live_keys.contains(key) &&
                    (key.fourcc == FOURCC_CKPT ||
                     key.fourcc == FOURCC_PPIS ||
                     key.fourcc == FOURCC_DSRC ||
                     key.fourcc == FOURCC_SFMO);
                if (recovery_lazy_override) {
                    continue;
                }
                const bool opaque_carry =
                    desired.contains(key) && source.opaque &&
                    impl_->recovery_autosave_live_keys.contains(key);
                if (auto counted = count_recovered_copy(
                        source.info, opaque_carry);
                    !counted) {
                    return std::move(counted).error();
                }
            }
            const auto count_clean_lazy =
                [&](const auto& payloads) -> lfs::Result<void> {
                for (const auto& [uuid, payload] : payloads) {
                    (void)uuid;
                    if (!payload.is_clean_reference()) {
                        continue;
                    }
                    if (auto counted = count_recovered_copy(
                            *payload.impl_->source, false);
                        !counted) {
                        return counted;
                    }
                }
                return {};
            };
            if (auto counted = count_clean_lazy(impl_->checkpoints);
                !counted) {
                return std::move(counted).error();
            }
            if (auto counted = count_clean_lazy(impl_->ppisp_payloads);
                !counted) {
                return std::move(counted).error();
            }
            if (auto counted = count_clean_lazy(impl_->dataset_sources);
                !counted) {
                return std::move(counted).error();
            }
            if (auto counted = count_clean_lazy(impl_->sfm_observations);
                !counted) {
                return std::move(counted).error();
            }
        }
        if (rewrite && impl_->source_reader) {
            // Count all retained compressed ranges, including embedded assets.
            for (const auto& row : impl_->source_reader->chunks()) {
                if (!row.is_live() || encoded.contains(row.key) || prepared.contains(row.key) ||
                    ((is_project_managed_fourcc(row.key.fourcc) || is_lazy_binary_fourcc(row.key.fourcc)) && !desired.contains(row.key)))
                    continue;
                auto sum = checked_add(*planned_bytes, row.stored_bytes, "save.rewrite_bytes");
                if (!sum)
                    return std::move(sum).error();
                *planned_bytes = *sum;
            }
        }
        if (auto result = writer->preflight(*planned_bytes); !result) {
            return std::move(result).error();
        }
        writer_setup_finished = std::chrono::steady_clock::now();

        ProjectDocumentSaveReport report;
        report.rewrote_container = rewrite;
        report.resulting_live_bytes = resulting_live;
        report.superseded_checkpoint_bytes = superseded_bytes;
        std::optional<ChunkKey> rewritten_preview_key;
        if (!preview_png.empty()) {
            // A restored save can retain thumbnail chunks without a published
            // preview. The writer uses the project key for the replacement.
            rewritten_preview_key = ChunkKey{FOURCC_THMB, impl_->project_uuid};
        }
        if (!preview_png.empty() && impl_->source_reader &&
            impl_->source_reader->preview().has_value()) {
            const auto& locator = *impl_->source_reader->preview();
            const auto row = std::ranges::find_if(
                impl_->source_reader->chunks(), [&locator](const ChunkInfo& candidate) {
                    return candidate.is_live() &&
                           candidate.key.fourcc == FOURCC_THMB &&
                           candidate.payload_offset == locator.offset &&
                           candidate.stored_bytes == locator.bytes;
                });
            assert(row != impl_->source_reader->chunks().end());
            rewritten_preview_key = row->key;
        }
        if (!preview_png.empty()) {
            if (auto result = writer->set_preview(preview_png);
                !result) {
                if (dataset_preview.empty()) {
                    return std::move(result).error();
                }
                LOG_WARN(
                    "Could not embed dataset image as project preview: {}",
                    lfs::format_for_developer(result.error()));
                preview_png = {};
            } else {
                ++report.rewritten_chunks;
            }
        }
        const auto add_autosave_base_reference =
            [&](const ChunkInfo& source) -> lfs::Result<void> {
            const ChunkInfo* base = &source;
            if (recovery_base_reader) {
                base = recovery_base_reader->find(source.key);
                if (!base) {
                    // Created after the last explicit save, so the original
                    // master has no row to reference. Store the recovered
                    // bytes in this sidecar; master rows stay references.
                    return writer->copy_chunk_verbatim(
                        *impl_->source_reader, source);
                }
            }
            return writer->add_sidecar_base_reference(*base);
        };
        for (const auto& [key, source] : impl_->source_rows) {
            const bool recovery_lazy_override =
                impl_->recovery_autosave_live_keys
                    .contains(key) &&
                (key.fourcc == FOURCC_CKPT ||
                 key.fourcc == FOURCC_PPIS ||
                 key.fourcc == FOURCC_DSRC ||
                 key.fourcc == FOURCC_SFMO);
            if (is_autosave &&
                recovery_lazy_override) {
                continue;
            }
            if (options.remove_preview && key.fourcc == FOURCC_THMB) {
                if (rewrite)
                    continue;
                if (auto removed = writer->erase(key); !removed) {
                    return std::move(removed).error();
                }
                continue;
            }
            if (!preview_png.empty() && rewritten_preview_key == key) {
                continue;
            }
            if (desired.contains(key)) {
                if (encoded.contains(key)) {
                    continue;
                }
                lfs::Result<void> result;
                if (is_autosave && source.opaque &&
                    impl_->recovery_autosave_live_keys
                        .contains(key)) {
                    result = source.carry_opaque(*writer);
                } else if (is_autosave) {
                    result = add_autosave_base_reference(
                        source.info);
                } else if (rewrite) {
                    result = writer->copy_chunk_verbatim(*impl_->source_reader, source.info);
                } else {
                    result = source.opaque
                                 ? source.carry_opaque(*writer)
                                 : source.reuse(*writer);
                }
                if (!result) {
                    return std::move(result).error();
                }
                if (source.opaque && !is_autosave) {
                    ++report.opaque_chunks_carried;
                } else if (rewrite) {
                    ++report.rewritten_chunks;
                } else {
                    ++report.reused_chunks;
                }
            } else if (
                is_autosave &&
                is_project_managed_fourcc(
                    key.fourcc)) {
                if (recovery_base_reader &&
                    !recovery_base_reader->find(key)) {
                    // Absent from the master. A tombstone would be invalid;
                    // leaving the key out keeps the overlay complete.
                    continue;
                }
                if (auto seeded =
                        add_autosave_base_reference(
                            source.info);
                    !seeded) {
                    return std::move(seeded).error();
                }
                if (auto result = writer->erase(key);
                    !result) {
                    return std::move(result).error();
                }
                ++report.erased_chunks;
            } else if (is_project_managed_fourcc(key.fourcc)) {
                if (rewrite) {
                    ++report.erased_chunks;
                    continue;
                }
                if (auto result = writer->erase(key); !result) {
                    return std::move(result).error();
                }
                ++report.erased_chunks;
            } else if (is_autosave) {
                if (auto result =
                        add_autosave_base_reference(
                            source.info);
                    !result) {
                    return std::move(result).error();
                }
                ++report.opaque_chunks_carried;
            } else {
                if (auto result = rewrite ? writer->copy_chunk_verbatim(*impl_->source_reader, source.info) : source.carry_opaque(*writer);
                    !result) {
                    return std::move(result).error();
                }
                ++report.opaque_chunks_carried;
            }
        }
        for (const auto& key : impl_->lazy_source_keys) {
            if (desired.contains(key)) {
                continue;
            }
            if (rewrite) {
                ++report.erased_chunks;
                continue;
            }
            if (is_autosave) {
                if (recovery_base_reader &&
                    !recovery_base_reader->find(key)) {
                    continue;
                }
                const auto* const base =
                    impl_->source_reader
                        ? impl_->source_reader->find(
                              key)
                        : nullptr;
                if (!base) {
                    return fail<
                        ProjectDocumentSaveReport>(
                        lfs::ErrorCode::DataLoss,
                        "The autosave base payload is missing.",
                        std::format(
                            "{} instance {} has no live base row",
                            key.fourcc.to_string(),
                            key.instance_uuid.to_string()),
                        "autosave.completeness");
                }
                if (auto seeded =
                        add_autosave_base_reference(
                            *base);
                    !seeded) {
                    return std::move(seeded).error();
                }
            }
            if (auto result = writer->erase(key); !result) {
                return std::move(result).error();
            }
            ++report.erased_chunks;
        }
        if (recovery_base_reader) {
            for (const auto& key :
                 impl_->recovery_autosave_tombstones) {
                const auto* const base =
                    recovery_base_reader->find(key);
                if (!base) {
                    continue;
                }
                if (auto seeded =
                        writer->add_sidecar_base_reference(
                            *base);
                    !seeded) {
                    return std::move(seeded).error();
                }
                if (auto erased = writer->erase(key);
                    !erased) {
                    return std::move(erased).error();
                }
                ++report.erased_chunks;
            }
        }
        const auto write_lazy =
            [&](const Fourcc fourcc,
                const auto& payloads) -> lfs::Result<void> {
            for (const auto& [uuid, payload] : payloads) {
                const ChunkKey key{fourcc, uuid};
                if (!desired.contains(key))
                    continue;
                if (payload.is_clean_reference()) {
                    assert(payload.impl_->proof);
                    auto result =
                        is_autosave
                            ? add_autosave_base_reference(
                                  *payload.impl_->source)
                        : rewrite ? writer->copy_chunk_verbatim(*payload.impl_->reader, *payload.impl_->source)
                                  : writer->reuse_if_clean(
                                        *payload.impl_->proof,
                                        payload.impl_->proof
                                            ->mutation_epoch());
                    if (!result) {
                        return result;
                    }
                    if (rewrite)
                        ++report.rewritten_chunks;
                    else
                        ++report.reused_chunks;
                    continue;
                }
                // Owned staged bytes go through write_chunk (container zstd;
                // begin_chunk is Stored-streaming only). File-backed sources
                // without a clean proof are copied stored-byte-verbatim so a
                // compressed CKPT/PPIS is never inflated on the save path.
                // The copy keeps the source compression, uncompressed_bytes,
                // and chunk_version; those are correct for an unchanged
                // payload. Counted as rewritten_chunks because stored bytes
                // are physically rewritten.
                if (payload.impl_->owned || payload.impl_->prepared) {
                    const auto options =
                        lazy_binary_options(fourcc, payload.size());
                    const PreparedChunk* ready = prepared.contains(key)
                                                     ? prepared.at(key).get()
                                                     : payload.impl_->prepared.get();
                    if (auto written = ready ? writer->write_prepared_chunk(key, *ready)
                                             : writer->write_chunk(key, payload.impl_->owned_bytes, options);
                        !written) {
                        return written;
                    }
                } else if (payload.impl_->reader && payload.impl_->source) {
                    const ChunkInfo& source = *payload.impl_->source;
                    if (source.key != key) {
                        return fail<void>(
                            lfs::ErrorCode::Internal,
                            "The lazy chapter source key does not match the "
                            "chapter being saved.",
                            std::format(
                                "expected {} instance {}, source is {} "
                                "instance {}",
                                key.fourcc.to_string(),
                                key.instance_uuid.to_string(),
                                source.key.fourcc.to_string(),
                                source.key.instance_uuid.to_string()),
                            "lazy_chunk.source_key");
                    }
                    if (auto copied = writer->copy_chunk_verbatim(
                            *payload.impl_->reader, source);
                        !copied) {
                        return copied;
                    }
                } else {
                    return fail<void>(
                        lfs::ErrorCode::FailedPrecondition,
                        "The lazy chapter has no byte source.",
                        "Neither clean file range nor owned storage is "
                        "available",
                        "lazy_chunk.source");
                }
                ++report.rewritten_chunks;
            }
            return {};
        };
        if (auto result =
                write_lazy(FOURCC_CKPT, impl_->checkpoints);
            !result) {
            return std::move(result).error();
        }
        if (auto result =
                write_lazy(FOURCC_PPIS, impl_->ppisp_payloads);
            !result) {
            return std::move(result).error();
        }
        if (auto result =
                write_lazy(FOURCC_DSRC, impl_->dataset_sources);
            !result) {
            return std::move(result).error();
        }
        if (auto result =
                write_lazy(FOURCC_SFMO, impl_->sfm_observations);
            !result) {
            return std::move(result).error();
        }
        for (const auto& [key, chunk] : encoded) {
            if (auto result =
                    prepared.contains(key) ? writer->write_prepared_chunk(key, *prepared.at(key))
                                           : writer->write_chunk(key, chunk.bytes, chunk.options);
                !result) {
                return std::move(result).error();
            }
            ++report.rewritten_chunks;
        }
        chunks_finished = std::chrono::steady_clock::now();
        if (auto result = writer->commit(); !result) {
            return std::move(result).error();
        }
        const auto commit_finished = std::chrono::steady_clock::now();
        log_save_stages(commit_finished);
        writer.reset();

        if (is_autosave || options.leave_unbound) {
            ReaderOptions reader_options;
            if (impl_->source_reader) {
                reader_options =
                    impl_->source_reader
                        ->reader_options();
            }
            auto reader =
                ProjectReader::open(
                    *normalized, reader_options);
            if (!reader) {
                return std::move(reader).error();
            }
            if (auto verified = reader->verify_all();
                !verified) {
                return std::move(verified).error();
            }
            report.generation =
                reader->commit().generation;
            report.commit_uuid =
                reader->commit().commit_uuid;
            report.snapshot_uuid =
                reader->commit().snapshot_uuid;
            return report;
        }

        impl_->project = std::move(*staged_project);
        if (staged_references)
            impl_->references = std::move(*staged_references);
        if (normalized_view)
            impl_->view = std::move(*normalized_view);
        impl_->content_hashes = std::move(hashes);
        if (auto refreshed = impl_->refresh_source_rows(*normalized);
            !refreshed) {
            return std::move(refreshed).error();
        }
        report.generation = impl_->source_reader->commit().generation;
        report.commit_uuid = impl_->source_reader->commit().commit_uuid;
        report.snapshot_uuid = impl_->source_reader->commit().snapshot_uuid;
        return report;
    } catch (const std::exception& error) {
        // LFS-CENSUS-OK(empty-catch): serialization failures settle the save Result before publication.
        const bool exhausted = dynamic_cast<const std::bad_alloc*>(&error) || dynamic_cast<const std::length_error*>(&error);
        return fail<ProjectDocumentSaveReport>(exhausted ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::InvalidArgument,
                                               "The project could not be serialized.", error.what(), "project.save");
    }

    lfs::Result<ProjectDocumentSaveReport>
    ProjectDocument::save_as(
        const std::filesystem::path& path,
        const ProjectDocumentSaveOptions& options) {
        const auto save_as_started = std::chrono::steady_clock::now();
        auto save_as_preflight_finished = save_as_started;
        auto save_as_compaction_finished = save_as_started;
        auto save_as_rebind_finished = save_as_started;
        auto save_as_save_finished = save_as_started;
        auto save_as_validate_finished = save_as_started;
        auto save_as_restore_finished = save_as_started;
        if (impl_->source_reader) {
            const auto compatibility =
                impl_->source_reader->write_compatibility();
            if (!compatibility.safe) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::Unsupported,
                    "This project is read-only in the current LichtFeld version.",
                    std::format(
                        "Save As refused before staging destination bytes: {}",
                        compatibility.reasons.empty()
                            ? std::string{"unknown writer incompatibility"}
                            : compatibility.reasons.front()),
                    "commit.write_compatibility");
            }
        }
        if (impl_->missing_opaque_preservation_capability ||
            impl_->missing_retained_json_capability) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::Unsupported,
                "This project cannot be saved under another name by the current writer.",
                impl_->missing_opaque_preservation_capability
                    ? "opaque rows lack safe preservation support"
                    : "retained JSON fields lack required writer capability bit 6",
                "commit.required_writer_capabilities");
        }
        auto normalized = normalized_absolute_path(path);
        if (!normalized) {
            return std::move(normalized).error();
        }
        if (!impl_->source_path) {
            return save(*normalized, options);
        }
        std::error_code source_error;
        const bool source_missing =
            !detail::project_fs::exists(*impl_->source_path, source_error) && !source_error;
        if (*impl_->source_path == *normalized && !source_missing) {
            return save(*normalized, options);
        }
        // Retain the unlinked file for both staging and rollback. Lazy and
        // opaque chapters may have no in-memory representation.
        const auto retained_source = source_missing ? impl_->source_reader : nullptr;

        const auto original_project_uuid =
            impl_->project_uuid;
        const auto save_as_project_uuid =
            options.save_as_project_uuid.is_nil()
                ? original_project_uuid
                : options.save_as_project_uuid;
        // Leave out of the copy the checkpoint that a save in place would
        // replace. save() cannot find the source's scene once the copy has its
        // own project UUID, and dropping a copied checkpoint leaves dead bytes.
        auto excluded_checkpoints = options.save_as_excluded_checkpoints;
        auto keep_all = impl_->keep_all_checkpoints(options);
        if (!keep_all)
            return std::move(keep_all).error();
        if (!*keep_all) {
            auto bound = bound_checkpoint_uuid();
            if (!bound)
                return std::move(bound).error();
            auto superseded = impl_->superseded_checkpoint(*bound);
            if (!superseded)
                return std::move(superseded).error();
            if (*superseded)
                excluded_checkpoints.push_back((*superseded)->instance_uuid);
        }

        std::optional<detail::WriterLock>
            destination_lock;
        if (options.writer_lock_lease) {
            if (!options.writer_lock_lease->owns(
                    *normalized)) {
                return fail<ProjectDocumentSaveReport>(
                    lfs::ErrorCode::FailedPrecondition,
                    "The retained recovery lock does not own the Save As destination.",
                    lfs::core::path_to_utf8(*normalized),
                    "writer_lock");
            }
        } else {
            auto acquired =
                detail::WriterLock::acquire(
                    *normalized);
            if (!acquired) {
                return std::move(acquired).error();
            }
            destination_lock.emplace(
                std::move(*acquired));
        }

        std::error_code error;
        static_cast<void>(
            detail::project_fs::exists(
                *normalized, error));
        if (error) {
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::PermissionDenied,
                "The Save As destination could not be inspected.",
                std::format("filesystem::exists failed: {}", error.message()),
                "project.path");
        }
        save_as_preflight_finished = std::chrono::steady_clock::now();

        const auto original_path = *impl_->source_path;
        const auto original_dirty = impl_->dirty;
        const auto original_normalized_source_keys =
            impl_->normalized_source_keys;
        auto original_view = impl_->view;
        const auto temporary = detail::save_as_staging_path(
            *normalized,
            lfs::core::generate_uuid_v4().to_string());

        const auto remove_temporary = [&temporary] {
            std::error_code error;
            if (!detail::project_fs::remove(temporary, error) &&
                error) {
                LOG_WARN(
                    "Could not remove Save As staging file {}: {}",
                    lfs::core::path_to_utf8(temporary),
                    error.message());
            }
            auto lock_path = temporary;
            lock_path += ".lock";
            std::error_code lock_error;
            detail::project_fs::remove(lock_path, lock_error);
        };
        const auto file_uuid =
            options.file_uuid.is_nil()
                ? lfs::core::generate_uuid_v4()
                : options.file_uuid;
        const CompactionOptions compaction_options{
            .writer_lock_lease = options.save_as_source_lock_lease,
            .compatibility =
                impl_->source_reader
                    ? impl_->source_reader
                          ->reader_options()
                    : ReaderOptions{},
            .new_file_uuid = file_uuid,
            .new_project_uuid =
                save_as_project_uuid,
            .commit_uuid =
                options.save_as_compaction_commit_uuid.is_nil()
                    ? lfs::core::generate_uuid_v4()
                    : options.save_as_compaction_commit_uuid,
            .snapshot_uuid = options.commit.snapshot_uuid,
            .creation_time_unix_ns =
                options.save_as_creation_time_unix_ns,
            .wallclock_unix_ns = options.commit.wallclock_unix_ns,
            .disk_reserve_bytes = options.disk_reserve_bytes,
            .boundary_observer = {},
            .private_staging = true,
            .progress = options.save_as_progress,
            .cancel = options.save_as_cancel,
            .excluded_checkpoints = excluded_checkpoints,
        };
        const auto source_autosave =
            autosave_sidecar_path(original_path);
        error.clear();
        const bool preserve_source_autosave =
            detail::project_fs::is_regular_file(
                source_autosave, error);
        if (error == std::errc::no_such_file_or_directory) {
            error.clear();
        }
        if (error) {
            remove_temporary();
            return fail<ProjectDocumentSaveReport>(
                lfs::ErrorCode::Unavailable,
                "The source project's autosave state could not be inspected.",
                std::format("is_regular_file failed: {}", error.message()),
                "project.save_as.autosave");
        }

        lfs::Result<void> compacted;
        if (retained_source) {
            compacted = [&]() -> lfs::Result<void> {
                auto created = ProjectWriter::create(
                    temporary, CreateOptions{
                                   .project_uuid = save_as_project_uuid,
                                   .file_uuid = file_uuid,
                                   .creation_time_unix_ns = compaction_options.creation_time_unix_ns,
                                   .disk_reserve_bytes = options.disk_reserve_bytes,
                               });
                if (!created) {
                    return lfs::Result<void>::failure(std::move(created).error());
                }
                const auto& head = retained_source->commit();
                if (auto planned = created->plan_commit(CommitOptions{
                        .kind = CommitKind::Compaction,
                        .commit_uuid = compaction_options.commit_uuid,
                        .snapshot_uuid = compaction_options.snapshot_uuid,
                        .wallclock_unix_ns = compaction_options.wallclock_unix_ns,
                        .min_reader_version = head.min_reader_version,
                        .min_safe_writer_version = head.min_safe_writer_version,
                        .extra_reader_capabilities = head.required_reader_capabilities,
                        .extra_writer_capabilities = head.required_writer_capabilities,
                    });
                    !planned) {
                    return planned;
                }
                const auto keep_row = [&excluded_checkpoints](const ChunkInfo& row) {
                    return row.is_live() &&
                           !(row.key.fourcc == FOURCC_CKPT &&
                             std::ranges::find(excluded_checkpoints, row.key.instance_uuid) !=
                                 excluded_checkpoints.end());
                };
                std::uint64_t planned_bytes = 0;
                for (const auto& row : retained_source->chunks() | std::views::filter(keep_row)) {
                    auto total = checked_add(planned_bytes, row.stored_bytes, "save.preflight_bytes");
                    if (!total) {
                        return lfs::Result<void>::failure(std::move(total).error());
                    }
                    planned_bytes = *total;
                }
                if (auto preflight = created->preflight(planned_bytes); !preflight) {
                    return preflight;
                }
                for (const auto& row : retained_source->chunks() | std::views::filter(keep_row)) {
                    if (options.save_as_cancel && options.save_as_cancel()) {
                        return fail<void>(lfs::ErrorCode::Cancelled,
                                          "Project compaction was canceled.",
                                          "the caller requested cancellation while copying payloads",
                                          "compaction.cancel");
                    }
                    if (auto copied = created->copy_chunk_verbatim(*retained_source, row); !copied) {
                        return copied;
                    }
                }
                return created->commit();
            }();
        } else if (preserve_source_autosave) {
            // The sidecar belongs to the original project and must remain
            // available there. Save As uses the live document below, so
            // compact a private copy of the master without touching either
            // source file; save() then writes the live state to this copy.
            if (!detail::project_fs::copy_file(
                    original_path, temporary,
                    std::filesystem::copy_options::none, error)) {
                remove_temporary();
                const bool disk_full = detail::disk_full(error);
                return fail<ProjectDocumentSaveReport>(
                    disk_full ? lfs::ErrorCode::ResourceExhausted
                              : lfs::ErrorCode::Unavailable,
                    disk_full ? lfs::core::DISK_SPACE_SAVE_ERROR_MESSAGE
                              : "The project could not be staged for Save As.",
                    std::format("copy_file failed: {}", error.message()),
                    "project.save_as.copy");
            }
            auto private_compaction_options = compaction_options;
            private_compaction_options.writer_lock_lease.reset();
            compacted = ProjectWriter::compact(
                temporary, private_compaction_options);
        } else {
            compacted = ProjectWriter::compact_to(
                original_path, temporary, compaction_options);
        }
        if (!retained_source && !compacted &&
            compacted.error().code() == lfs::ErrorCode::Unavailable) {
            // Save As is read-only on the original and may proceed while
            // another process holds its writer lock. In that case, first
            // make the private source snapshot that the old Save As path
            // used, then compact that snapshot under its own writer lock.
            error.clear();
            if (!detail::project_fs::copy_file(
                    original_path, temporary,
                    std::filesystem::copy_options::none, error)) {
                remove_temporary();
                const bool disk_full = detail::disk_full(error);
                return fail<ProjectDocumentSaveReport>(
                    disk_full ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::Unavailable,
                    disk_full ? lfs::core::DISK_SPACE_SAVE_ERROR_MESSAGE
                              : "The project could not be staged for Save As.",
                    std::format("copy_file failed: {}", error.message()),
                    "project.save_as.copy");
            }
            compacted = ProjectWriter::compact(
                temporary, compaction_options);
        }
        if (!compacted) {
            remove_temporary();
            return std::move(compacted).error();
        }
        save_as_compaction_finished = std::chrono::steady_clock::now();

        const auto rebind_preserving_dirty_lazy =
            [this](
                const std::filesystem::path& source,
                const lfs::core::Uuid& project_uuid,
                const auto& preserved_dirty,
                const auto& preserved_normalized_source_keys,
                std::shared_ptr<ProjectReader> reader = {})
            -> lfs::Result<void> {
            auto rebound_project = impl_->project;
            if (auto updated =
                    rebound_project.set_project_uuid(
                        project_uuid);
                !updated) {
                return updated;
            }
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                dirty_checkpoints;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                dirty_ppisp;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                dirty_dataset_sources;
            std::unordered_map<lfs::core::Uuid, LazyChunkValue>
                dirty_sfm_observations;
            std::unordered_set<lfs::core::Uuid>
                removed_dataset_sources;
            for (const auto& key : preserved_dirty) {
                if (key.fourcc == FOURCC_DSRC &&
                    !impl_->dataset_sources.contains(key.instance_uuid)) {
                    removed_dataset_sources.insert(key.instance_uuid);
                }
            }
            const auto extract_dirty =
                [&preserved_dirty](auto& from, auto& to,
                                   const Fourcc fourcc,
                                   const bool extract_unclean_file_backed = false) {
                    for (auto iterator = from.begin();
                         iterator != from.end();) {
                        const ChunkKey key{
                            .fourcc = fourcc,
                            .instance_uuid = iterator->first,
                        };
                        if (!preserved_dirty.contains(key)) {
                            ++iterator;
                            continue;
                        }
                        // File-backed lazy values share a ProjectReader on
                        // the current source. After save() onto the Save As
                        // staging temp, originally dirty CKPT/PPIS rows are
                        // clean refs whose reader still owns that temp.
                        // Extracting them pins the replacement file through
                        // atomic_replace (ReplaceFileW error 32). Owned
                        // in-memory payloads (and retained non-clean DSRC
                        // payloads from an older head) must still be extracted
                        // so refresh_source_rows cannot drop them.
                        if (iterator->second.impl_->reader &&
                            (!extract_unclean_file_backed ||
                             iterator->second.is_clean_reference())) {
                            ++iterator;
                            continue;
                        }
                        auto node = from.extract(iterator++);
                        to.insert(std::move(node));
                    }
                };
            extract_dirty(
                impl_->checkpoints, dirty_checkpoints,
                FOURCC_CKPT);
            extract_dirty(
                impl_->ppisp_payloads, dirty_ppisp,
                FOURCC_PPIS);
            extract_dirty(
                impl_->dataset_sources, dirty_dataset_sources,
                FOURCC_DSRC, true);
            extract_dirty(
                impl_->sfm_observations, dirty_sfm_observations,
                FOURCC_SFMO);
            auto refreshed = impl_->refresh_source_rows(
                source, {}, std::move(reader));
            if (!refreshed) {
                for (auto& [uuid, payload] : dirty_checkpoints) {
                    impl_->checkpoints.insert_or_assign(
                        uuid, std::move(payload));
                }
                for (auto& [uuid, payload] : dirty_ppisp) {
                    impl_->ppisp_payloads.insert_or_assign(
                        uuid, std::move(payload));
                }
                for (auto& [uuid, payload] : dirty_dataset_sources) {
                    impl_->dataset_sources.insert_or_assign(
                        uuid, std::move(payload));
                }
                for (auto& [uuid, payload] : dirty_sfm_observations) {
                    impl_->sfm_observations.insert_or_assign(
                        uuid, std::move(payload));
                }
                impl_->dirty = preserved_dirty;
                impl_->normalized_source_keys =
                    preserved_normalized_source_keys;
                return refreshed;
            }
            for (auto& [uuid, payload] : dirty_checkpoints) {
                impl_->checkpoints.insert_or_assign(
                    uuid, std::move(payload));
            }
            for (auto& [uuid, payload] : dirty_ppisp) {
                impl_->ppisp_payloads.insert_or_assign(
                    uuid, std::move(payload));
            }
            for (auto& [uuid, payload] : dirty_dataset_sources) {
                impl_->dataset_sources.insert_or_assign(
                    uuid, std::move(payload));
            }
            for (auto& [uuid, payload] : dirty_sfm_observations) {
                impl_->sfm_observations.insert_or_assign(
                    uuid, std::move(payload));
            }
            const auto erase_recorded_removals =
                [&preserved_dirty](auto& payloads,
                                   const auto& preserved,
                                   const Fourcc fourcc) {
                    for (const auto& key : preserved_dirty) {
                        if (key.fourcc == fourcc &&
                            !preserved.contains(
                                key.instance_uuid)) {
                            payloads.erase(key.instance_uuid);
                        }
                    }
                };
            erase_recorded_removals(
                impl_->checkpoints, dirty_checkpoints,
                FOURCC_CKPT);
            erase_recorded_removals(
                impl_->ppisp_payloads, dirty_ppisp,
                FOURCC_PPIS);
            for (const auto& uuid : removed_dataset_sources) {
                impl_->dataset_sources.erase(uuid);
            }
            erase_recorded_removals(
                impl_->sfm_observations, dirty_sfm_observations,
                FOURCC_SFMO);
            impl_->project = std::move(rebound_project);
            impl_->project_uuid = project_uuid;
            impl_->dirty = preserved_dirty;
            impl_->normalized_source_keys =
                preserved_normalized_source_keys;
            return {};
        };
        const auto restore_original_document =
            [&]() -> lfs::Result<void> {
            auto restored = rebind_preserving_dirty_lazy(
                original_path,
                original_project_uuid,
                original_dirty,
                original_normalized_source_keys,
                retained_source);
            impl_->view = std::move(original_view);
            return restored;
        };

        if (auto rebound =
                rebind_preserving_dirty_lazy(
                    temporary,
                    save_as_project_uuid,
                    original_dirty,
                    original_normalized_source_keys);
            !rebound) {
            remove_temporary();
            return std::move(rebound).error();
        }
        save_as_rebind_finished = std::chrono::steady_clock::now();

        auto staging_options = options;
        staging_options.writer_lock_lease.reset();
        auto saved = save(temporary, staging_options);
        if (!saved) {
            auto save_error = std::move(saved).error();
            auto restored =
                restore_original_document();
            remove_temporary();
            if (!restored) {
                return std::move(save_error).with_suppressed(std::move(restored).error());
            }
            return save_error;
        }
        save_as_save_finished = std::chrono::steady_clock::now();

        lfs::core::Uuid expected_commit_uuid;
        std::optional<lfs::Error> staged_failure;
        {
            auto staged_reader =
                ProjectReader::open(temporary);
            if (!staged_reader) {
                staged_failure =
                    std::move(staged_reader).error();
            } else if (
                auto verified =
                    staged_reader->verify_all();
                !verified) {
                staged_failure =
                    std::move(verified).error();
            } else {
                expected_commit_uuid =
                    staged_reader->commit()
                        .commit_uuid;
            }
        }
        if (staged_failure) {
            auto restored =
                restore_original_document();
            remove_temporary();
            if (!restored) {
                return std::move(*staged_failure)
                    .with_suppressed(
                        std::move(restored).error());
            }
            return std::move(*staged_failure);
        }
        save_as_validate_finished = std::chrono::steady_clock::now();

        auto post_save_dirty = impl_->dirty;
        auto post_save_keys = impl_->normalized_source_keys;
        auto post_save_view = impl_->view;
        if (auto rebound =
                restore_original_document();
            !rebound) {
            remove_temporary();
            return std::move(rebound).error();
        }

        auto replacement =
            detail::atomic_replace(
                temporary, *normalized);
        if (!replacement) {
            auto cause =
                std::move(replacement).error();
            return cause;
        }
        save_as_restore_finished = std::chrono::steady_clock::now();
        auto published =
            ProjectReader::open(*normalized);
        if (!published ||
            published->commit().commit_uuid !=
                expected_commit_uuid) {
            auto cause =
                published
                    ? document_error(
                          lfs::ErrorCode::DataLoss,
                          "The Save As destination failed post-publication validation.",
                          "The published commit UUID does not match the independently validated staged project.",
                          "project.save_as.publish")
                    : std::move(published).error();
            auto rollback =
                detail::rollback_atomic_replace(
                    *replacement, *normalized);
            if (!rollback) {
                cause = std::move(cause)
                            .with_suppressed(
                                std::move(rollback)
                                    .error());
            }
            return cause;
        }
        if (auto rebound =
                rebind_preserving_dirty_lazy(
                    *normalized,
                    save_as_project_uuid,
                    post_save_dirty,
                    post_save_keys);
            !rebound) {
            auto cause = std::move(rebound).error();
            auto rollback =
                detail::rollback_atomic_replace(
                    *replacement, *normalized);
            if (!rollback) {
                cause = std::move(cause)
                            .with_suppressed(
                                std::move(rollback)
                                    .error());
            }
            return cause;
        }
        impl_->view = std::move(post_save_view);
        if (auto finished =
                detail::finish_atomic_replace(
                    *replacement, *normalized);
            !finished) {
            return std::move(finished).error();
        }
        const auto save_as_finished = std::chrono::steady_clock::now();
        const auto milliseconds = [](const auto begin, const auto end) {
            return std::chrono::duration<double, std::milli>(end - begin)
                .count();
        };
        LOG_DEBUG(
            "Project Save As stages: preflight={:.3f} ms compact={:.3f} ms rebind={:.3f} ms document_save={:.3f} ms staged_validate={:.3f} ms restore={:.3f} ms publish={:.3f} ms total={:.3f} ms source={} destination={}",
            milliseconds(save_as_started, save_as_preflight_finished),
            milliseconds(save_as_preflight_finished, save_as_compaction_finished),
            milliseconds(save_as_compaction_finished, save_as_rebind_finished),
            milliseconds(save_as_rebind_finished, save_as_save_finished),
            milliseconds(save_as_save_finished, save_as_validate_finished),
            milliseconds(save_as_validate_finished, save_as_restore_finished),
            milliseconds(save_as_restore_finished, save_as_finished),
            milliseconds(save_as_started, save_as_finished),
            lfs::core::path_to_utf8(original_path),
            lfs::core::path_to_utf8(*normalized));
        saved->generation = impl_->generation;
        return saved;
    }

    lfs::Result<std::unique_ptr<lfs::core::Scene>>
    stage_scene_graph(const SceneGraphChapter& chapter,
                      lfs::core::Scene& target,
                      const ScenePayloadResolver& resolver,
                      bool payload_units_only,
                      const std::unordered_set<lfs::core::Uuid>* selected_payload_nodes);

    bool ProjectDocument::has_deferred_collision_payloads() const {
        return std::ranges::any_of(impl_->deferred_geometry_keys,
                                   [](const auto& key) { return key.fourcc == FOURCC_COLV; });
    }

    lfs::Result<void> ProjectDocument::preload_collision_payloads(const std::function<bool()>& canceled) {
        auto nodes = impl_->scene_graph.nodes();
        if (!nodes)
            return lfs::Status::failure(std::move(nodes).error());
        for (const auto& node : *nodes) {
            if (canceled && canceled())
                return fail<void>(lfs::ErrorCode::Cancelled, "Project opening was cancelled.",
                                  "Collision payload preparation was cancelled", "COLV");
            if (!node.collision)
                continue;
            auto payload = impl_->resolve_collision(*node.collision);
            if (!payload)
                return lfs::Status::failure(std::move(payload).error());
        }
        return {};
    }

    lfs::Result<std::unique_ptr<lfs::core::Scene>>
    ProjectDocument::stage_shell(
        lfs::core::Scene& destination) const {
        auto shell =
            stage_scene_shell(
                impl_->scene_graph, destination, impl_->sfm_observation_source(),
                [this](const lfs::core::Uuid& uuid) { return impl_->resolve_collision(uuid); },
                [this](const lfs::core::Uuid& uuid) { return resolve_camera_mask(uuid); });
        if (!shell) {
            return std::move(shell).error();
        }
        (*shell)->installRestoreSelectionState(
            {
                .splat_mask = nullptr,
                .point_cloud_mask = nullptr,
                .groups = impl_->selection.groups(),
                .active_group_id =
                    impl_->selection.active_group_id(),
                .next_group_id =
                    impl_->selection.next_group_id(),
                .has_splat_selection = false,
                .has_point_cloud_selection = false,
            });
        return shell;
    }

    lfs::Result<ProjectHydrationPlan>
    ProjectDocument::stage_hydration(
        lfs::core::Scene& destination,
        const ScenePayloadResolver& external_payloads,
        lfs::core::SplatTensorAllocator splat_allocator,
        std::function<void(std::size_t, std::size_t)> payload_progress,
        const lfs::core::CheckpointModelUse use) const {
        return stage_hydration_filtered(
            destination, external_payloads, std::move(splat_allocator),
            std::move(payload_progress), std::nullopt, use);
    }

    lfs::Result<ProjectHydrationPlan>
    ProjectDocument::stage_payload_hydration_for_nodes(
        lfs::core::Scene& destination,
        std::span<const lfs::core::Uuid> node_uuids,
        lfs::core::SplatTensorAllocator splat_allocator,
        std::function<void(std::size_t, std::size_t)> payload_progress) const {
        return stage_hydration_filtered(
            destination, {}, std::move(splat_allocator),
            std::move(payload_progress), node_uuids);
    }

    lfs::Result<ProjectHydrationPlan>
    ProjectDocument::stage_hydration_filtered(
        lfs::core::Scene& destination,
        const ScenePayloadResolver& external_payloads,
        lfs::core::SplatTensorAllocator splat_allocator,
        std::function<void(std::size_t, std::size_t)> payload_progress,
        std::optional<std::span<const lfs::core::Uuid>> node_uuids,
        const lfs::core::CheckpointModelUse use) const {
        const auto hydration_started =
            std::chrono::steady_clock::now();
        double splat_read_ms = 0.0;
        double splat_hash_ms = 0.0;
        double splat_copy_ms = 0.0;
        double splat_materialize_ms = 0.0;
        const auto milliseconds =
            [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(
                           end - begin)
                    .count();
            };
        try {
            const bool scoped = node_uuids.has_value();
            std::unordered_set<lfs::core::Uuid> selected_nodes;
            if (node_uuids) {
                selected_nodes.insert(node_uuids->begin(), node_uuids->end());
            }
            const auto selected = [&](const lfs::core::Uuid& uuid) {
                return !scoped || selected_nodes.contains(uuid);
            };
            std::map<ChunkKey, Hash128, ChunkKeyLess>
                hashes = scoped ? impl_->content_hashes
                                : std::map<ChunkKey, Hash128, ChunkKeyLess>{};
            std::unordered_map<
                lfs::core::Uuid,
                std::unique_ptr<lfs::core::SplatData>>
                staged_splats;
            std::unordered_map<
                lfs::core::Uuid,
                std::unique_ptr<lfs::core::SplatData>>
                staged_checkpoint_splats;
            std::unordered_map<
                lfs::core::Uuid,
                std::shared_ptr<lfs::core::PointCloud>>
                staged_point_clouds;
            std::unordered_map<
                lfs::core::Uuid,
                std::shared_ptr<lfs::core::MeshData>>
                staged_meshes;

            const auto deferred_count =
                [this, &selected](const Fourcc fourcc) {
                    return static_cast<std::size_t>(
                        std::ranges::count_if(
                            impl_->deferred_geometry_keys,
                            [fourcc, &selected](const ChunkKey& key) {
                                return key.fourcc == fourcc &&
                                       selected(key.instance_uuid);
                            }));
                };
            const auto read_deferred =
                [this, &payload_progress](const ChunkKey& key)
                -> lfs::Result<std::vector<std::byte>> {
                if (!impl_->source_reader) {
                    return fail<std::vector<std::byte>>(
                        lfs::ErrorCode::FailedPrecondition,
                        "The unloaded project payload has no source file.",
                        std::format("{} instance {} lost its clean source handle",
                                    key.fourcc.to_string(),
                                    key.instance_uuid.to_string()),
                        "hydrate.deferred_source");
                }
                const auto found = impl_->source_rows.find(key);
                if (found == impl_->source_rows.end()) {
                    return fail<std::vector<std::byte>>(
                        lfs::ErrorCode::DataLoss,
                        "The unloaded project payload is missing.",
                        std::format("{} instance {} has no live source row",
                                    key.fourcc.to_string(),
                                    key.instance_uuid.to_string()),
                        "hydrate.deferred_source");
                }
                return impl_->source_reader->read_chunk(found->second.info,
                                                        payload_progress);
            };

            staged_splats.reserve(
                impl_->splats.size() + deferred_count(FOURCC_SPLT));
            const std::size_t splat_count =
                impl_->splats.size() + deferred_count(FOURCC_SPLT);
            for (const auto& [uuid, payload] :
                 impl_->splats) {
                if (!selected(uuid)) {
                    continue;
                }
                const ChunkKey key{
                    .fourcc = FOURCC_SPLT,
                    .instance_uuid = uuid,
                };
                const auto hash_started =
                    std::chrono::steady_clock::now();
                hashes.emplace(key, xxh3_128(payload.bytes()));
                splat_hash_ms += milliseconds(
                    hash_started, std::chrono::steady_clock::now());
                const auto materialize_started =
                    std::chrono::steady_clock::now();
                auto materialized =
                    payload.hydrate(splat_allocator, true);
                splat_materialize_ms += milliseconds(
                    materialize_started,
                    std::chrono::steady_clock::now());
                if (!materialized) {
                    return std::move(materialized).error();
                }
                staged_splats.emplace(
                    uuid, std::move(*materialized));
            }
            for (const auto& key : impl_->deferred_geometry_keys) {
                if (key.fourcc != FOURCC_SPLT ||
                    !selected(key.instance_uuid)) {
                    continue;
                }
                if (!impl_->source_reader) {
                    return fail<ProjectHydrationPlan>(
                        lfs::ErrorCode::FailedPrecondition,
                        "The unloaded project payload has no source file.",
                        std::format("{} instance {} lost its clean source handle",
                                    key.fourcc.to_string(),
                                    key.instance_uuid.to_string()),
                        "hydrate.deferred_source");
                }
                const auto found = impl_->source_rows.find(key);
                if (found == impl_->source_rows.end()) {
                    return fail<ProjectHydrationPlan>(
                        lfs::ErrorCode::DataLoss,
                        "The unloaded project payload is missing.",
                        std::format("{} instance {} has no live source row",
                                    key.fourcc.to_string(),
                                    key.instance_uuid.to_string()),
                        "hydrate.deferred_source");
                }
                const auto read_started =
                    std::chrono::steady_clock::now();
                auto bounded = impl_->source_reader->open_bounded_stream(
                    found->second.info);
                splat_read_ms += milliseconds(
                    read_started, std::chrono::steady_clock::now());
                if (!bounded) {
                    return std::move(bounded).error();
                }
                const auto materialize_started =
                    std::chrono::steady_clock::now();
                auto hydrated = SplatChapterPayload::hydrate_lfsp_stream(
                    bounded->stream(), bounded->size(), splat_allocator,
                    payload_progress, true);
                splat_materialize_ms += milliseconds(
                    materialize_started,
                    std::chrono::steady_clock::now());
                if (!hydrated) {
                    return std::move(hydrated).error();
                }
                hashes.insert_or_assign(key, hydrated->content_xxh3_128);
                staged_splats.emplace(
                    key.instance_uuid, std::move(hydrated->splat));
            }

            std::optional<lfs::core::Uuid>
                checkpoint_uuid;
            std::optional<lfs::core::CheckpointHeader>
                checkpoint_header;
            std::optional<lfs::core::param::TrainingParameters>
                checkpoint_params;
            MaterializeRetirementSink ckpt_retirement;
            auto bound_checkpoint = bound_checkpoint_uuid();
            if (!bound_checkpoint) {
                return std::move(bound_checkpoint).error();
            }
            bool stage_checkpoint = !scoped;
            if (scoped && bound_checkpoint->has_value()) {
                auto nodes = impl_->scene_graph.nodes();
                if (!nodes) {
                    return std::move(nodes).error();
                }
                stage_checkpoint = std::ranges::any_of(
                    *nodes, [&](const SceneNodeRecord& node) {
                        return selected_nodes.contains(node.uuid) &&
                               node.payload && node.payload->fourcc == "CKPT" &&
                               node.payload->instance_uuid == **bound_checkpoint;
                    });
            }
            staged_checkpoint_splats.reserve(
                bound_checkpoint->has_value() && stage_checkpoint ? 1 : 0);
            for (const auto& [uuid, payload] :
                 impl_->checkpoints) {
                if (!stage_checkpoint || !bound_checkpoint->has_value() ||
                    uuid != **bound_checkpoint) {
                    continue;
                }
                std::optional<lfs::core::SplatData>
                    materialized;
                const auto ckpt_started =
                    std::chrono::steady_clock::now();
                double ckpt_read_chunk_ms = 0.0;
                double ckpt_header_ms = 0.0;
                double ckpt_params_ms = 0.0;
                double ckpt_deserialize_ms = 0.0;
                auto decoded = payload.visit_materialized(
                    [&](std::istream& stream,
                        const std::uint64_t bytes)
                        -> lfs::Result<void> {
                        ckpt_read_chunk_ms = milliseconds(
                            ckpt_started,
                            std::chrono::steady_clock::now());
                        const auto header_started =
                            std::chrono::steady_clock::now();
                        auto header =
                            lfs::core::load_checkpoint_header(
                                stream, bytes);
                        ckpt_header_ms = milliseconds(
                            header_started,
                            std::chrono::steady_clock::now());
                        if (!header) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "The embedded checkpoint header is invalid.",
                                header.error(),
                                "CKPT.LFKP.header");
                        }
                        checkpoint_header = *header;
                        stream.clear();
                        stream.seekg(0);
                        if (!stream) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "The embedded checkpoint cannot be rewound.",
                                "The bounded CKPT stream must support seek to byte zero",
                                "CKPT.LFKP.stream");
                        }
                        const auto params_started =
                            std::chrono::steady_clock::now();
                        auto params =
                            lfs::core::load_checkpoint_params(stream, bytes);
                        ckpt_params_ms = milliseconds(
                            params_started,
                            std::chrono::steady_clock::now());
                        if (params) {
                            checkpoint_params = *params;
                        }
                        stream.clear();
                        stream.seekg(0);
                        if (!stream) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "The embedded checkpoint cannot be rewound.",
                                "The bounded CKPT stream must support seek to byte zero",
                                "CKPT.LFKP.stream");
                        }
                        const auto deserialize_started =
                            std::chrono::steady_clock::now();
                        std::optional<lfs::core::TemporalSplatTimeRange> recorded_range;
                        const bool temporal = lfs::core::has_flag(header->flags, lfs::core::CheckpointFlags::HAS_TEMPORAL_MOTION);
                        auto model =
                            lfs::core::load_checkpoint_splat_data(
                                stream, bytes, splat_allocator, use, nullptr, temporal ? &recorded_range : nullptr);
                        ckpt_deserialize_ms = milliseconds(
                            deserialize_started,
                            std::chrono::steady_clock::now());
                        if (!model) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "The checkpoint display model is invalid.",
                                model.error(),
                                "CKPT.LFKP.model");
                        }
                        if (temporal) {
                            auto range = checkpoint_capture_range(recorded_range);
                            if (!range)
                                return lfs::Result<void>::failure(std::move(range).error());
                            model->temporal_time_range = *range;
                        }
                        materialized.emplace(
                            std::move(*model));
                        return {};
                    },
                    &ckpt_retirement);
                const auto ckpt_finished =
                    std::chrono::steady_clock::now();
                const double ckpt_total_ms =
                    milliseconds(ckpt_started, ckpt_finished);
                splat_materialize_ms += ckpt_total_ms;
                LOG_DEBUG(
                    "Ckpt materialize stages: read_chunk={:.3f} ms header={:.3f} ms params={:.3f} ms deserialize={:.3f} ms other={:.3f} ms total={:.3f} ms",
                    ckpt_read_chunk_ms, ckpt_header_ms, ckpt_params_ms,
                    ckpt_deserialize_ms,
                    std::max(0.0,
                             ckpt_total_ms - ckpt_read_chunk_ms -
                                 ckpt_header_ms - ckpt_params_ms -
                                 ckpt_deserialize_ms),
                    ckpt_total_ms);
                if (!decoded) {
                    return std::move(decoded).error();
                }
                assert(materialized);
                checkpoint_uuid = uuid;
                staged_checkpoint_splats.emplace(
                    uuid,
                    std::make_unique<lfs::core::SplatData>(
                        std::move(*materialized)));
            }

            staged_point_clouds.reserve(
                impl_->point_clouds.size() +
                deferred_count(FOURCC_PCLD));
            for (auto& [uuid, payload] : impl_->point_clouds) {
                if (!selected(uuid)) {
                    continue;
                }
                const ChunkKey key{
                    .fourcc = FOURCC_PCLD,
                    .instance_uuid = uuid,
                };
                const auto stored_hash = impl_->content_hashes.find(key);
                if (stored_hash != impl_->content_hashes.end()) {
                    hashes.emplace(key, stored_hash->second);
                } else {
                    auto bytes = encode_point_cloud_payload(payload);
                    if (!bytes) {
                        return std::move(bytes).error();
                    }
                    hashes.emplace(key, xxh3_128(*bytes));
                }
                staged_point_clouds.emplace(
                    uuid, payload.point_cloud());
            }
            for (const auto& key : impl_->deferred_geometry_keys) {
                if (key.fourcc != FOURCC_PCLD ||
                    !selected(key.instance_uuid)) {
                    continue;
                }
                auto bytes = read_deferred(key);
                if (!bytes) {
                    return std::move(bytes).error();
                }
                hashes.insert_or_assign(key, xxh3_128(*bytes));
                auto payload =
                    decode_point_cloud_payload(*bytes);
                if (!payload) {
                    return std::move(payload).error();
                }
                staged_point_clouds.emplace(
                    key.instance_uuid, payload->point_cloud());
            }

            staged_meshes.reserve(
                impl_->meshes.size() +
                deferred_count(FOURCC_MESH));
            for (auto& [uuid, payload] : impl_->meshes) {
                if (!selected(uuid)) {
                    continue;
                }
                const ChunkKey key{
                    .fourcc = FOURCC_MESH,
                    .instance_uuid = uuid,
                };
                const auto stored_hash = impl_->content_hashes.find(key);
                if (stored_hash != impl_->content_hashes.end()) {
                    hashes.emplace(key, stored_hash->second);
                } else {
                    auto bytes = encode_mesh_payload(payload);
                    if (!bytes) {
                        return std::move(bytes).error();
                    }
                    hashes.emplace(key, xxh3_128(*bytes));
                }
                staged_meshes.emplace(uuid, payload.mesh());
            }
            for (const auto& key : impl_->deferred_geometry_keys) {
                if (key.fourcc != FOURCC_MESH ||
                    !selected(key.instance_uuid)) {
                    continue;
                }
                auto bytes = read_deferred(key);
                if (!bytes) {
                    return std::move(bytes).error();
                }
                hashes.insert_or_assign(key, xxh3_128(*bytes));
                auto payload = decode_mesh_payload(*bytes);
                if (!payload) {
                    return std::move(payload).error();
                }
                staged_meshes.emplace(
                    key.instance_uuid, payload->mesh());
            }

            if (auto valid =
                    impl_->validate(impl_->project, hashes);
                !valid) {
                return std::move(valid).error();
            }

            auto pending = impl_->parameters.snapshot();
            if (!pending) {
                return std::move(pending).error();
            }
            auto reverse = reverse_reference_index();
            if (!reverse) {
                return std::move(reverse).error();
            }
            ProjectSessionChapters pending_session{
                .gui_layout = impl_->gui_layout,
                .editor = impl_->editor,
                .view = impl_->view,
                .sequencer = impl_->sequencer,
                .nodes = impl_->nodes,
                .metrics = impl_->metrics,
                .shaders = impl_->shaders,
            };

            auto published_refs = references().records();
            if (!published_refs)
                return std::move(published_refs).error();
            if (!scoped) {
                for (const auto& ref : *published_refs) {
                    if (find_dataset_source(ref.uuid) && ref.kind == "environment_map") {
                        auto asset = materialize_embedded_asset(ref.uuid, "lfsenv");
                        if (!asset)
                            return std::move(asset).error();
                    }
                }
            }
            ScenePayloadResolver resolver;
            resolver.camera_mask = [this](const lfs::core::Uuid& uuid) { return resolve_camera_mask(uuid); };
            resolver.sfm_observations = impl_->sfm_observation_source();
            resolver.collision = [this](const lfs::core::Uuid& uuid) { return impl_->resolve_collision(uuid); };
            resolver.splat =
                [&staged_splats,
                 &staged_checkpoint_splats,
                 external_payloads, this, splat_allocator](
                    const PayloadBinding& binding)
                -> lfs::Result<std::unique_ptr<
                    lfs::core::SplatData>> {
                if (binding.fourcc == "DSRC") {
                    auto path = materialize_embedded_asset(binding.instance_uuid, binding.source_kind);
                    if (!path)
                        return std::move(path).error();
                    auto loader = io::Loader::create();
                    auto loaded = loader->load(*path, {.splat_tensor_allocator = splat_allocator});
                    if (!loaded)
                        return embedded_asset_error(loaded.error().message);
                    auto* splat = std::get_if<std::shared_ptr<core::SplatData>>(&loaded->data);
                    if (!splat || !*splat)
                        return embedded_asset_error("Embedded asset is not splat data.");
                    return std::make_unique<core::SplatData>(std::move(**splat));
                }
                if (binding.fourcc == "SPLT") {
                    const auto found = staged_splats.find(
                        binding.instance_uuid);
                    if (found == staged_splats.end() ||
                        !found->second) {
                        return fail<std::unique_ptr<
                            lfs::core::SplatData>>(
                            lfs::ErrorCode::NotFound,
                            "An embedded splat payload is missing.",
                            std::format(
                                "SPLT instance {} is unavailable or multiply bound",
                                binding.instance_uuid
                                    .to_string()),
                            "SPLT.instance_uuid");
                    }
                    return std::move(found->second);
                }
                if (binding.fourcc == "CKPT") {
                    const auto found =
                        staged_checkpoint_splats.find(
                            binding.instance_uuid);
                    if (found ==
                            staged_checkpoint_splats.end() ||
                        !found->second) {
                        return fail<std::unique_ptr<
                            lfs::core::SplatData>>(
                            lfs::ErrorCode::NotFound,
                            "The checkpoint display model is missing.",
                            std::format(
                                "CKPT instance {} is unavailable or multiply bound",
                                binding.instance_uuid
                                    .to_string()),
                            "CKPT.instance_uuid");
                    }
                    return std::move(found->second);
                }
                if (!external_payloads.splat) {
                    return fail<std::unique_ptr<
                        lfs::core::SplatData>>(
                        lfs::ErrorCode::FailedPrecondition,
                        "An external splat payload resolver is missing.",
                        std::format(
                            "{} instance {} cannot be hydrated",
                            binding.fourcc,
                            binding.instance_uuid.to_string()),
                        "SCNG.nodes.payload");
                }
                return external_payloads.splat(binding);
            };
            resolver.point_cloud =
                [&staged_point_clouds, external_payloads](
                    const PayloadBinding& binding)
                -> lfs::Result<std::shared_ptr<
                    lfs::core::PointCloud>> {
                if (binding.fourcc == "PCLD") {
                    const auto found =
                        staged_point_clouds.find(
                            binding.instance_uuid);
                    if (found ==
                            staged_point_clouds.end() ||
                        !found->second) {
                        return fail<std::shared_ptr<
                            lfs::core::PointCloud>>(
                            lfs::ErrorCode::NotFound,
                            "An embedded point-cloud payload is missing.",
                            std::format(
                                "PCLD instance {} is unavailable",
                                binding.instance_uuid
                                    .to_string()),
                            "PCLD.instance_uuid");
                    }
                    return found->second;
                }
                if (!external_payloads.point_cloud) {
                    return fail<std::shared_ptr<
                        lfs::core::PointCloud>>(
                        lfs::ErrorCode::FailedPrecondition,
                        "An external point-cloud payload resolver is missing.",
                        std::format(
                            "{} instance {} cannot be hydrated",
                            binding.fourcc,
                            binding.instance_uuid.to_string()),
                        "SCNG.nodes.payload");
                }
                return external_payloads.point_cloud(binding);
            };
            resolver.mesh =
                [&staged_meshes, external_payloads](
                    const PayloadBinding& binding)
                -> lfs::Result<std::shared_ptr<
                    lfs::core::MeshData>> {
                if (binding.fourcc == "MESH") {
                    const auto found = staged_meshes.find(
                        binding.instance_uuid);
                    if (found == staged_meshes.end() ||
                        !found->second) {
                        return fail<std::shared_ptr<
                            lfs::core::MeshData>>(
                            lfs::ErrorCode::NotFound,
                            "An embedded mesh payload is missing.",
                            std::format(
                                "MESH instance {} is unavailable",
                                binding.instance_uuid
                                    .to_string()),
                            "MESH.instance_uuid");
                    }
                    return found->second;
                }
                if (!external_payloads.mesh) {
                    return fail<std::shared_ptr<
                        lfs::core::MeshData>>(
                        lfs::ErrorCode::FailedPrecondition,
                        "An external mesh payload resolver is missing.",
                        std::format(
                            "{} instance {} cannot be hydrated",
                            binding.fourcc,
                            binding.instance_uuid.to_string()),
                        "SCNG.nodes.payload");
                }
                return external_payloads.mesh(binding);
            };

            bool payload_units_only = scoped;
            if (!scoped) {
                for (const auto* node : destination.getNodes()) {
                    if (!node) {
                        continue;
                    }
                    auto found = impl_->scene_graph.find(node->uuid);
                    if (found && found->has_value()) {
                        payload_units_only = true;
                        break;
                    }
                }
            }
            auto staged_scene = stage_scene_graph(
                impl_->scene_graph, destination, resolver,
                payload_units_only, scoped ? &selected_nodes : nullptr);
            if (!staged_scene) {
                return std::move(staged_scene).error();
            }
            SelectionHydrationReport selection_report;
            if (!scoped) {
                auto nodes = impl_->scene_graph.nodes();
                if (!nodes) {
                    return std::move(nodes).error();
                }
                std::vector<lfs::core::Uuid> selection_owner_uuids;
                selection_owner_uuids.reserve(nodes->size());
                for (const auto& node : *nodes) {
                    selection_owner_uuids.push_back(node.uuid);
                }
                auto staged_selection =
                    stage_selection_chapter(
                        impl_->selection, **staged_scene,
                        selection_owner_uuids);
                if (!staged_selection) {
                    return std::move(staged_selection).error();
                }
                selection_report =
                    std::move(staged_selection->report);
                (*staged_scene)
                    ->installRestoreSelectionState(
                        std::move(staged_selection->state));
            }
            encode_staged_splat_shN(**staged_scene);

            auto plan =
                std::make_unique<ProjectHydrationPlan::Impl>();
            plan->destination = &destination;
            plan->staged_scene =
                std::move(*staged_scene);
            plan->report =
                ProjectDocumentHydrationReport{
                    .selection =
                        std::move(selection_report),
                    .pending_parameters =
                        std::move(*pending),
                    .reverse_reference_index =
                        std::move(*reverse),
                    .checkpoint_uuid =
                        checkpoint_uuid,
                    .checkpoint_header =
                        checkpoint_header,
                    .checkpoint_params =
                        std::move(checkpoint_params),
                    .trainer_state_pending =
                        checkpoint_uuid.has_value(),
                    .pending_session =
                        std::move(pending_session),
                    .splat_read_ms = splat_read_ms,
                    .splat_hash_ms = splat_hash_ms,
                    .splat_copy_ms = splat_copy_ms,
                    .splat_materialize_ms =
                        splat_materialize_ms,
                };
            const double total_ms = milliseconds(
                hydration_started,
                std::chrono::steady_clock::now());
            LOG_DEBUG(
                "Project SPLT hydration stages: splats={} chunk_read={:.3f} ms content_hash={:.3f} ms payload_copy={:.3f} ms materialize={:.3f} ms remaining={:.3f} ms total={:.3f} ms",
                splat_count, splat_read_ms, splat_hash_ms,
                splat_copy_ms, splat_materialize_ms,
                std::max(0.0,
                         total_ms - splat_read_ms - splat_hash_ms -
                             splat_copy_ms - splat_materialize_ms),
                total_ms);
            ckpt_retirement.retire_async();
            return ProjectHydrationPlan(std::move(plan));
        } catch (const std::bad_alloc& error) {
            // LFS-CENSUS-OK(empty-catch): Phase A converts allocation failure into the Result contract.
            return fail<ProjectHydrationPlan>(
                lfs::ErrorCode::ResourceExhausted,
                "The project could not be staged in memory.",
                error.what(), "hydrate.phase_a");
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): legacy tensor and payload APIs throw; Phase A normalizes them.
            return fail<ProjectHydrationPlan>(
                lfs::ErrorCode::DataLoss,
                "The project could not be staged.",
                error.what(), "hydrate.phase_a");
        }
    }

    ProjectDocumentHydrationReport
    ProjectDocument::commit_hydration(
        lfs::core::Scene& destination,
        ProjectHydrationPlan&& staged) noexcept {
        assert(staged.impl_);
        assert(staged.impl_->destination == &destination);
        assert(staged.impl_->staged_scene);
        auto report = std::move(staged.impl_->report);
        destination.commitRestoreStage(
            std::move(staged.impl_->staged_scene));
        report.selection_installed = true;
        staged.impl_.reset();
        return report;
    }

    ProjectDocumentHydrationReport
    ProjectDocument::commit_partial_hydration(
        lfs::core::Scene& destination,
        ProjectHydrationPlan&& staged,
        const bool install_selection) noexcept {
        assert(staged.impl_);
        assert(staged.impl_->destination == &destination);
        assert(staged.impl_->staged_scene);
        auto report = std::move(staged.impl_->report);
        const auto committed =
            destination.commitPayloadHydrationStage(
                std::move(staged.impl_->staged_scene),
                install_selection);
        report.hydrated_payload_units =
            committed.hydrated_units;
        report.invalidated_payload_units =
            committed.invalidated_units;
        report.selection_installed =
            committed.selection_installed;
        staged.impl_.reset();
        return report;
    }

    lfs::Result<ProjectDocumentHydrationReport>
    ProjectDocument::hydrate(
        lfs::core::Scene& scene,
        const ScenePayloadResolver& external_payloads,
        lfs::core::SplatTensorAllocator splat_allocator,
        const lfs::core::CheckpointModelUse use) const {
        auto staged = stage_hydration_filtered(
            scene, external_payloads, std::move(splat_allocator), {}, std::nullopt, use);
        if (!staged) {
            return std::move(staged).error();
        }
        return commit_hydration(
            scene, std::move(*staged));
    }

    lfs::Result<ReverseReferenceIndex>
    ProjectDocument::reverse_reference_index(
        const std::span<const ReferenceOwnerBinding> additional_bindings) const {
        auto session_bindings =
            session_reference_bindings(
                impl_->view, impl_->sequencer);
        if (!session_bindings) {
            return std::move(session_bindings).error();
        }
        session_bindings->insert(
            session_bindings->end(),
            additional_bindings.begin(),
            additional_bindings.end());
        return build_reverse_reference_index(
            impl_->references, impl_->project, impl_->scene_graph,
            impl_->parameters,
            *session_bindings);
    }

} // namespace lfs::io::project
