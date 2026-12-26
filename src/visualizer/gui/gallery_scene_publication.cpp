/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/gallery_scene_publication.hpp"
#include "core/native_fs.hpp"

#include "core/environment_math.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#include "core/uuid.hpp"
#include "io/exporter.hpp"
#include "io/loader.hpp"
#include "io/selection_chapter.hpp"
#include "io/temporal_ply.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/environment_image.hpp"
#include "rendering/rendering_types.hpp"
#include "training/checkpoint.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <glm/gtc/type_ptr.hpp>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::vis::gui {
    namespace {

        using ExportFormat = lfs::core::ExportFormat;

        [[nodiscard]] bool isEncodedSplatKind(const std::string_view kind) noexcept {
            return kind == "ply" || kind == "sog" || kind == "ssog" || kind == "spz";
        }

        // Inverse of ACES filmic + gamma 1/2.2 so baked skybox equirect maps round-trip through HDR viewers.
        [[nodiscard]] float inverseAcesSrgb(const float srgb_in) noexcept {
            const float srgb = std::clamp(srgb_in, 0.0f, 0.995f);
            if (!(srgb > 0.0f))
                return 0.0f;
            const double y = std::pow(static_cast<double>(srgb), 2.2);
            constexpr double kA = 2.51;
            constexpr double kB = 0.03;
            constexpr double kC = 2.43;
            constexpr double kD = 0.59;
            constexpr double kE = 0.14;
            const double qa = kA - kC * y;
            const double qb = kB - kD * y;
            const double qc = -kE * y;
            const double disc = std::max(qb * qb - 4.0 * qa * qc, 0.0);
            return static_cast<float>(std::max((-qb + std::sqrt(disc)) / (2.0 * qa), 0.0));
        }

        [[nodiscard]] const char* requestedFallbackExtension(const ExportFormat format) noexcept {
            switch (format) {
            case ExportFormat::GALLERY_SOG:
                return "sog";
            case ExportFormat::GALLERY_SSOG:
                return "ssog";
            case ExportFormat::GALLERY_SPZ:
                return "spz";
            default:
                return "ply";
            }
        }

        // Bounded header sniff: NGSP v4 magic/version/count/SH. Does not decompress ZSTD.
        [[nodiscard]] bool spzEncodedAssetLooksLikeV4(const lfs::io::project::LazyChunkValue& bytes,
                                                      const std::uint64_t expected_count) {
            if (bytes.size() < 16)
                return false;
            std::array<std::byte, 16> header{};
            const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(header.size(), bytes.size()));
            if (!bytes.read_at(0, std::span<std::byte>(header.data(), n)))
                return false;
            std::uint32_t magic = 0;
            std::uint32_t version = 0;
            std::uint32_t num_points = 0;
            std::memcpy(&magic, header.data(), 4);
            std::memcpy(&version, header.data() + 4, 4);
            std::memcpy(&num_points, header.data() + 8, 4);
            const auto sh_degree = static_cast<std::uint8_t>(header[12]);
            constexpr std::uint32_t kNgspMagic = 0x5053474e; // 'NGSP'
            return magic == kNgspMagic && version == 4 && num_points == expected_count && sh_degree <= 3;
        }

        // Each gallery SSOG level halves the splats until the coarsest fits half of a phone's 1M performance budget.
        constexpr std::uint64_t kGalleryCoarsestRows = 500'000;
        constexpr int kGalleryMaxLodLevels = 8;
        constexpr int kGalleryChunkCountK = 64;

        [[nodiscard]] int galleryLodLevels(const std::uint64_t rows) noexcept {
            int levels = 1;
            while (levels < kGalleryMaxLodLevels && (rows >> (levels - 1)) > kGalleryCoarsestRows)
                ++levels;
            return levels;
        }

        // An SSOG copied unchanged must stream: every level filled, the coarsest within the phone budget, stored
        // textures, no empty license, and every unit meta.json matching the exact negotiated sog_version.
        [[nodiscard]] bool ssogEncodedAssetStreams(const lfs::io::project::LazyChunkValue& bytes,
                                                   const std::uint64_t expected_count,
                                                   const int required_sog_version) {
            const auto summary = io::summarize_ssog_archive(
                bytes.size(), [&](const std::uint64_t offset, const std::span<std::byte> destination) {
                    return bytes.read_at(offset, destination).has_value();
                });
            if (!summary)
                return false;
            const auto& counts = summary->counts;
            const bool version_ok =
                summary->min_unit_sog_version.has_value() && summary->max_unit_sog_version.has_value() &&
                *summary->min_unit_sog_version == required_sog_version &&
                *summary->max_unit_sog_version == required_sog_version;
            return !counts.empty() && counts.front() == expected_count &&
                   std::ranges::all_of(counts, [](const std::size_t count) { return count > 0; }) &&
                   (counts.back() <= kGalleryCoarsestRows || counts.size() >= kGalleryMaxLodLevels) &&
                   summary->webp_stored && !summary->empty_license && version_ok;
        }

        // Structurally verify meta.json version inside a stored/deflated SOG ZIP archive matches
        // the exact negotiated target version (never reusing cached v2 when only v3 is allowed).
        [[nodiscard]] bool sogEncodedAssetCompatibleWithVersion(
            const lfs::io::project::LazyChunkValue& bytes,
            const int required_version) {
            if (required_version < 2 || required_version > 3)
                return false;
            const auto version = io::summarize_sog_archive_version(
                bytes.size(), [&](const std::uint64_t offset, const std::span<std::byte> destination) {
                    return bytes.read_at(offset, destination).has_value();
                });
            return version.has_value() && *version == required_version;
        }

        void throwIfCanceled(const std::function<bool()>& canceled, const char* message) {
            if (canceled && canceled())
                throw std::runtime_error(message);
        }

        [[nodiscard]] bool hasSkyboxBackgroundNode(const std::vector<GalleryScenePublishNode>& nodes) noexcept {
            return nodes.size() > 1 &&
                   std::ranges::any_of(nodes, [](const auto& node) {
                       return core::is_skybox_background_node_name(node.name);
                   });
        }

        // Materializes and merges all visible splat nodes with the Background skybox shell
        // into a single published node so Portal uploads produce one combined file in every format.
        void mergeSkyboxBackgroundNodes(GalleryScenePublishRequest& request,
                                        const std::function<bool(float, const std::string&)>& report,
                                        const std::function<bool()>& canceled,
                                        const float progress_span,
                                        core::TensorCompletion& completion) {
            struct MaterializedNode {
                std::shared_ptr<core::SplatData> data;
                glm::mat4 world_transform{1.0f};
                std::string name;
                bool is_background = false;
            };

            std::vector<MaterializedNode> materialized;
            materialized.reserve(request.nodes.size());
            const size_t total_inputs = request.nodes.size();
            for (size_t i = 0; i < total_inputs; ++i) {
                throwIfCanceled(canceled, "Scene preparation canceled.");
                if (report && !report(static_cast<float>(i) / static_cast<float>(total_inputs) * progress_span,
                                      "Preparing scene for upload"))
                    throw std::runtime_error("Scene preparation canceled.");

                auto& published = request.nodes[i];
                if (auto& live = published.snapshot;
                    live.data && live.row_count == static_cast<size_t>(live.data->size())) {
                    if (auto without_noise = core::without_noise_infill(*live.data)) {
                        live.row_count = without_noise->size();
                        live.data = std::make_shared<core::SplatData>(std::move(*without_noise));
                    }
                }

                request.materialized_payload = true;
                std::shared_ptr<core::SplatData> data;
                if (published.load_payload) {
                    data = published.load_payload(completion);
                    if (!data)
                        throw std::runtime_error("Embedded asset is not splat data.");
                    if (data->temporal_time_range)
                        throw std::runtime_error("Gallery publication requires static splats.");
                    if (auto without_noise = core::without_noise_infill(*data))
                        data = std::make_shared<core::SplatData>(std::move(*without_noise));
                    if (published.metadata_known)
                        data->set_active_sh_degree(published.snapshot.active_sh_degree);
                } else {
                    data = published.snapshot.materialize();
                }
                if (data)
                    if (const auto backend = core::gpu_backend_of(data->means_raw()))
                        completion.include(*backend);

                if (!data || data->visible_count() == 0)
                    continue;
                materialized.push_back(MaterializedNode{
                    .data = std::move(data),
                    .world_transform = published.snapshot.world_transform,
                    .name = std::move(published.name),
                    .is_background = false,
                });
                materialized.back().is_background = core::is_skybox_background_node_name(materialized.back().name);
            }

            if (materialized.empty())
                throw std::runtime_error("There are no visible splats to upload.");

            // Keep the first non-background node primary so the single published asset keeps the model name.
            if (const auto primary = std::ranges::find_if(materialized, [](const auto& item) {
                    return !item.is_background;
                });
                primary != materialized.end() && primary != materialized.begin()) {
                std::rotate(materialized.begin(), primary, primary + 1);
            }

            const bool merged_background =
                std::ranges::any_of(materialized, [](const auto& item) { return item.is_background; });

            if (materialized.size() == 1) {
                auto& single = materialized.front();
                GalleryScenePublishNode node;
                node.name = std::move(single.name);
                node.snapshot.world_transform = single.world_transform;
                node.snapshot.row_count = single.data->size();
                node.snapshot.active_sh_degree = single.data->get_active_sh_degree();
                node.snapshot.antialiased = single.data->is_antialiased();
                node.snapshot.data = std::move(single.data);
                node.metadata_known = true;
                request.nodes.clear();
                request.nodes.push_back(std::move(node));
                if (merged_background)
                    request.skybox_sh.reset();
                return;
            }

            throwIfCanceled(canceled, "Scene preparation canceled.");
            const std::string merged_name = materialized.front().name;
            const glm::mat4 first_transform = materialized.front().world_transform;
            const bool all_same_transform = std::ranges::all_of(materialized, [&](const auto& item) {
                return item.world_transform == first_transform;
            });
            const glm::mat4 merged_transform = all_same_transform ? first_transform : glm::mat4{1.0f};

            int merged_sh_degree = 0;
            bool has_non_background = false;
            for (const auto& item : materialized) {
                if (!item.is_background) {
                    has_non_background = true;
                    merged_sh_degree = std::max(merged_sh_degree, item.data->get_active_sh_degree());
                }
            }
            if (!has_non_background) {
                for (const auto& item : materialized)
                    merged_sh_degree = std::max(merged_sh_degree, item.data->get_active_sh_degree());
            }
            merged_sh_degree = std::clamp(merged_sh_degree, 0, 3);

            std::optional<core::SkyboxShellBounds> bg_bounds;
            glm::mat4 world_to_bg{1.0f};
            glm::mat4 bg_world_transform{1.0f};
            if (merged_background) {
                const auto bg_it = std::ranges::find_if(materialized, [](const auto& item) {
                    return item.is_background;
                });
                if (bg_it != materialized.end()) {
                    bg_bounds = core::compute_skybox_shell_bounds_from_shell(*bg_it->data);
                    if (bg_bounds) {
                        bg_world_transform = bg_it->world_transform;
                        world_to_bg = glm::inverse(bg_world_transform);
                    }
                }
            }

            // Scene::mergeSplatsWithTransforms and Float32 shN extraction run on the GPU,
            // so ensure each input is resident there before pruning or merging.
            std::deque<core::SplatData> gpu_owned;
            std::vector<std::pair<const core::SplatData*, glm::mat4>> merge_inputs;
            merge_inputs.reserve(materialized.size());
            for (const auto& item : materialized) {
                const core::SplatData* src = item.data.get();
                const bool needs_gpu =
                    src->means_raw().device() != core::Device::GPU ||
                    (src->shN_raw().is_valid() && src->shN_raw().numel() > 0 &&
                     src->shN_raw().device() != core::Device::GPU);
                if (needs_gpu)
                    src = &gpu_owned.emplace_back(src->to(core::Device::GPU));
                if (bg_bounds && !item.is_background) {
                    const glm::mat4 model_to_bg =
                        (item.world_transform == bg_world_transform)
                            ? glm::mat4{1.0f}
                            : (world_to_bg * item.world_transform);
                    if (auto inside = core::with_splats_inside_skybox(*src, *bg_bounds, model_to_bg)) {
                        if (needs_gpu) {
                            gpu_owned.back() = std::move(*inside);
                            src = &gpu_owned.back();
                        } else {
                            src = &gpu_owned.emplace_back(std::move(*inside));
                        }
                    }
                }
                merge_inputs.emplace_back(src, all_same_transform ? glm::mat4{1.0f} : item.world_transform);
            }

            auto merged = core::Scene::mergeSplatsWithTransforms(
                merge_inputs, core::Scene::MergeStorageMode::Clone, merged_sh_degree);
            completion.include_current_gpu();
            // Release source tensors immediately so peak VRAM during SSOG/SOG encoding stays single-model.
            merge_inputs.clear();
            gpu_owned.clear();
            materialized.clear();
            request.nodes.clear();

            if (!merged || merged->visible_count() == 0)
                throw std::runtime_error("There are no visible splats to upload.");

            GalleryScenePublishNode combined;
            combined.name = merged_name;
            combined.snapshot.world_transform = merged_transform;
            combined.snapshot.row_count = merged->size();
            combined.snapshot.active_sh_degree = merged->get_active_sh_degree();
            combined.snapshot.antialiased = merged->is_antialiased();
            combined.snapshot.data = std::shared_ptr<core::SplatData>(std::move(merged));
            combined.metadata_known = true;
            request.nodes.push_back(std::move(combined));
            if (merged_background)
                request.skybox_sh.reset();
        }

    } // namespace

    bool galleryEncodedAssetReusable(const ExportFormat requested, const std::string_view source_kind,
                                     const bool payload_diverged) noexcept {
        if (payload_diverged || !isEncodedSplatKind(source_kind))
            return false;
        switch (requested) {
        case ExportFormat::GALLERY_SOG:
            return source_kind == "sog";
        case ExportFormat::GALLERY_SSOG:
            return source_kind == "ssog";
        case ExportFormat::GALLERY_SPZ:
            return source_kind == "spz";
        case ExportFormat::GALLERY_SCENE:
            return true;
        default:
            return false;
        }
    }

    std::string galleryPublicationExtension(const ExportFormat requested,
                                            const std::optional<std::string>& reused_kind) {
        if (reused_kind && isEncodedSplatKind(*reused_kind))
            return *reused_kind;
        return requestedFallbackExtension(requested);
    }

    std::optional<GalleryEncodedAsset> snapshotGalleryEncodedAsset(
        const lfs::io::project::ProjectDocument* document, const core::SceneNode& node,
        const ExportFormat requested) {
        if (!document || node.type != core::NodeType::SPLAT || node.payload_diverged)
            return std::nullopt;
        if (node.payload_hydration == core::PayloadHydrationState::Unloaded ||
            node.payload_hydration == core::PayloadHydrationState::Hydrating ||
            node.payload_hydration == core::PayloadHydrationState::Failed)
            return std::nullopt;
        if (node.model && node.model->has_deleted_mask())
            return std::nullopt;
        const auto records = document->scene_graph().nodes();
        if (!records)
            return std::nullopt;
        const lfs::io::project::SceneNodeRecord* binding_record = nullptr;
        for (const auto& record : *records) {
            if (record.uuid == node.uuid) {
                binding_record = &record;
                break;
            }
        }
        if (!binding_record || !binding_record->payload)
            return std::nullopt;
        const auto& binding = *binding_record->payload;
        if (binding.fourcc != "DSRC" || binding.instance_uuid != node.uuid || binding.reference_uuid ||
            !galleryEncodedAssetReusable(requested, binding.source_kind, false))
            return std::nullopt;
        const auto* source = document->find_dataset_source(node.uuid);
        if (!source)
            return std::nullopt;
        auto owned = source->share();
        if (!owned) {
            LOG_WARN("Gallery publication could not retain encoded asset {}: {}", node.uuid.to_string(),
                     owned.error().user_message());
            return std::nullopt;
        }
        return GalleryEncodedAsset{.source_kind = binding.source_kind, .bytes = std::move(*owned)};
    }

    void verifyGalleryProjectCommit(const std::filesystem::path& source_path, const std::string& commit_uuid) {
        const auto reader = io::project::ProjectReader::open(source_path);
        if (!reader || reader->commit().commit_uuid.to_string() != commit_uuid)
            throw std::runtime_error("gallery_project_commit_mismatch: The saved project changed. Open it and review before publishing.");
    }

    void prepareGalleryProjectPublication(const GalleryProjectExportRequest& source,
                                          GalleryScenePublishRequest& publication,
                                          std::string& commit_uuid,
                                          const std::function<bool()>& canceled) {
        namespace pj = io::project;
        throwIfCanceled(canceled, "Scene preparation canceled.");
        if (!isGalleryPublicationFormat(source.payload_format))
            throw std::invalid_argument("Unsupported gallery payload format.");
        // Check identity before decoding any payloads. ProjectDocument::open does
        // not acquire an editor session or write to the source document.
        const auto reader = pj::ProjectReader::open(source.source_path);
        if (!reader)
            throw std::runtime_error("gallery_project_not_supported: " + std::string(reader.error().user_message()));
        commit_uuid = reader->commit().commit_uuid.to_string();
        if (!source.expected_commit_uuid.empty() && source.expected_commit_uuid != commit_uuid)
            throw std::runtime_error("gallery_project_commit_mismatch: The saved project changed. Open it and review before publishing.");
        auto opened = pj::ProjectDocument::open(source.source_path, {.defer_geometry_payloads = true});
        if (!opened) {
            // Full document validation may reject a missing binding before the
            // traversal below. Preserve a specific fallback reason for it.
            if (const auto* graph = reader->find(pj::FOURCC_SCNG, reader->superblock().project_uuid)) {
                const auto bytes = reader->read_chunk(*graph);
                if (bytes) {
                    const auto chapter = pj::SceneGraphChapter::from_bytes(*bytes);
                    if (chapter) {
                        const auto nodes = chapter->nodes();
                        if (nodes) {
                            for (const auto& node : *nodes) {
                                if (node.type != "splat")
                                    continue;
                                const auto& payload = node.payload;
                                const bool available = payload && !payload->reference_uuid &&
                                                       ((payload->fourcc == "DSRC" && reader->find(pj::FOURCC_DSRC, payload->instance_uuid)) ||
                                                        (payload->fourcc == "SPLT" && reader->find(pj::FOURCC_SPLT, payload->instance_uuid)) ||
                                                        (payload->fourcc == "CKPT" && reader->find(pj::FOURCC_CKPT, payload->instance_uuid)));
                                if (!available)
                                    throw std::runtime_error("gallery_project_payload_unavailable: Splat '" + node.name +
                                                             "' has an external or missing payload.");
                            }
                        }
                    }
                }
            }
            throw std::runtime_error("gallery_project_not_supported: " + std::string(opened.error().user_message()));
        }
        std::shared_ptr<const pj::ProjectDocument> document = std::make_shared<pj::ProjectDocument>(std::move(*opened));
        if (!document->source_commit_uuid() || document->source_commit_uuid()->to_string() != commit_uuid)
            throw std::runtime_error("gallery_project_commit_mismatch: The saved project changed while opening.");
        const auto records = document->scene_graph().nodes();
        if (!records)
            throw std::runtime_error("gallery_project_not_supported: " + std::string(records.error().user_message()));
        publication.path = source.destination;
        publication.format = source.payload_format;
        publication.sog_version = source.sog_version;
        const auto source_license = document->project().license();
        if (!source_license)
            throw std::runtime_error(std::string(source_license.error().user_message()));
        publication.published_license = *source_license;
        std::unordered_map<core::Uuid, const pj::SceneNodeRecord*> by_id;
        for (const auto& record : *records)
            by_id.emplace(record.uuid, &record);
        for (const auto& record : *records) {
            throwIfCanceled(canceled, "Scene preparation canceled.");
            if (record.type != "splat")
                continue;
            auto world = glm::make_mat4(record.local_transform.data());
            bool visible = record.visible;
            auto parent = record.parent_uuid;
            size_t depth = 0;
            while (parent) {
                const auto it = by_id.find(*parent);
                if (it == by_id.end() || ++depth > records->size())
                    throw std::runtime_error("gallery_project_not_supported: Invalid scene hierarchy.");
                visible = visible && it->second->visible;
                world = glm::make_mat4(it->second->local_transform.data()) * world;
                parent = it->second->parent_uuid;
            }
            if (!visible)
                continue;
            const auto unsupported = [&] {
                return std::runtime_error("gallery_project_payload_unavailable: Splat '" + record.name +
                                          "' has an external, missing, or unsupported payload. Open the project to publish it.");
            };
            if (!record.payload || record.payload->reference_uuid)
                throw unsupported();
            const auto binding = *record.payload;
            const bool dsrc = binding.fourcc == "DSRC";
            if ((dsrc && (binding.instance_uuid != record.uuid || !isEncodedSplatKind(binding.source_kind) ||
                          !document->find_dataset_source(binding.instance_uuid))) ||
                (binding.fourcc == "SPLT" && !document->source_reader()->find(pj::FOURCC_SPLT, binding.instance_uuid)) ||
                (binding.fourcc == "CKPT" && !document->find_checkpoint(binding.instance_uuid)) ||
                (binding.fourcc != "DSRC" && binding.fourcc != "SPLT" && binding.fourcc != "CKPT"))
                throw unsupported();
            GalleryScenePublishNode node;
            node.name = record.name;
            node.snapshot.world_transform = world;
            node.metadata_known = false;
            if (dsrc && !record.payload_diverged) {
                const auto metadata = document->scene_graph().published_splat_metadata(record.uuid);
                if (!metadata)
                    throw std::runtime_error("gallery_project_not_supported: " + std::string(metadata.error().user_message()));
                if (*metadata) {
                    node.snapshot.row_count = static_cast<size_t>((*metadata)->count);
                    node.snapshot.active_sh_degree = (*metadata)->sh_degree;
                    node.metadata_known = true;
                }
            }
            if (dsrc && galleryEncodedAssetReusable(source.payload_format, binding.source_kind, record.payload_diverged)) {
                auto retained = document->find_dataset_source(binding.instance_uuid)->share();
                if (!retained)
                    throw std::runtime_error(std::string(retained.error().user_message()));
                node.encoded = GalleryEncodedAsset{binding.source_kind, std::move(*retained)};
            }
            node.load_payload = [document, binding, canceled](core::TensorCompletion& completion) -> std::shared_ptr<core::SplatData> {
                throwIfCanceled(canceled, "Scene preparation canceled.");
                if (binding.fourcc == "SPLT") {
                    const auto* chunk = document->source_reader()->find(pj::FOURCC_SPLT, binding.instance_uuid);
                    auto bytes = document->source_reader()->read_chunk(*chunk,
                                                                       [&](size_t, size_t) { throwIfCanceled(canceled, "Scene preparation canceled."); });
                    if (!bytes)
                        throw std::runtime_error(std::string(bytes.error().user_message()));
                    auto payload = pj::SplatChapterPayload::from_lfsp(std::move(*bytes));
                    if (!payload)
                        throw std::runtime_error(std::string(payload.error().user_message()));
                    completion.include_current_gpu();
                    auto data = payload->hydrate();
                    if (!data)
                        throw std::runtime_error(std::string(data.error().user_message()));
                    return std::shared_ptr<core::SplatData>(std::move(*data));
                }
                if (binding.fourcc == "CKPT") {
                    std::shared_ptr<core::SplatData> data;
                    const auto result = document->find_checkpoint(binding.instance_uuid)->visit_materialized([&](std::istream& stream, const uint64_t bytes) -> lfs::Result<void> {
                        completion.include_current_gpu();
                        auto loaded = core::load_checkpoint_splat_data(stream, bytes);
                        if (!loaded)
                            throw std::runtime_error(loaded.error());
                        data = std::make_shared<core::SplatData>(std::move(*loaded));
                        return {};
                    });
                    if (!result)
                        throw std::runtime_error(std::string(result.error().user_message()));
                    return data;
                }
                const auto path = document->materialize_embedded_asset(binding.instance_uuid, binding.source_kind);
                if (!path)
                    throw std::runtime_error(std::string(path.error().user_message()));
                auto loader = io::Loader::create();
                io::LoadOptions options;
                options.cancel_requested = canceled;
                completion.include_current_gpu();
                auto loaded = loader->load(*path, options);
                if (!loaded)
                    throw std::runtime_error(loaded.error().message);
                auto* data = std::get_if<std::shared_ptr<core::SplatData>>(&loaded->data);
                if (!data || !*data)
                    throw std::runtime_error("gallery_project_payload_unavailable: Embedded asset is not splat data.");
                return std::move(*data);
            };
            publication.nodes.push_back(std::move(node));
        }
        if (publication.nodes.empty())
            throw std::runtime_error("gallery_project_no_splats: There are no visible splats to upload.");
        publication.published_render = document->view().dom().get_json("render_settings").value_or(project::SessionJson::object());
        const auto cameras = document->view().dom().get_json("panel_cameras");
        if (cameras && cameras->is_array()) {
            for (const auto& camera : *cameras)
                if (camera.value("panel", "") == "primary")
                    publication.published_camera = camera;
        }
        publication.shaders_omitted = !document->shaders().dom().get_json("assets")->empty();
        publication.published_timeline = document->sequencer().dom().get_json("timeline").value_or(project::SessionJson());
        publication.published_loop_mode = document->sequencer().dom().get<std::string>("loop_mode").value_or("once");
        publication.published_playback_speed = document->sequencer().dom().get<float>("playback_speed").value_or(1.0f);
        const auto settings = project::renderSettingsFromProjectJson(publication.published_render);
        if (!settings)
            throw std::runtime_error("gallery_project_not_supported: " + std::string(settings.error().user_message()));
        if (settings->environment_mode == EnvironmentBackgroundMode::Equirectangular) {
            const auto ref = document->view().dom().get<std::string>("render_settings.environment_reference_uuid");
            const auto builtin = document->view().dom().get<std::string>("render_settings.environment_builtin");
            const auto references = document->references().records();
            if (ref && references) {
                for (const auto& reference : *references) {
                    if (reference.uuid.to_string() != *ref || reference.kind != "environment_map")
                        continue;
                    if (document->find_dataset_source(reference.uuid)) {
                        auto path = document->materialize_embedded_asset(reference.uuid, "lfsenv");
                        if (!path)
                            throw std::runtime_error(std::string(path.error().user_message()));
                        publication.environment_source = *path;
                    } else if (const auto path = pj::resolve_path_reference(document->references(),
                                                                            source.source_path.parent_path(),
                                                                            reference.uuid);
                               path && lfs::core::native_fs::is_regular_file(*path)) {
                        publication.environment_source = *path;
                    }
                    break;
                }
            } else if (builtin) {
                publication.environment_source = *builtin;
            }
            if (publication.environment_source.empty())
                throw std::runtime_error("gallery_project_hdr_unavailable: The HDR background file is missing.");
        } else if (settings->environment_mode == EnvironmentBackgroundMode::Skysphere) {
            std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox;
            if (const auto ckpt_uuid = document->bound_checkpoint_uuid(); ckpt_uuid && *ckpt_uuid) {
                if (const auto* checkpoint = document->find_checkpoint(**ckpt_uuid)) {
                    (void)checkpoint->visit_stream(
                        [&](std::istream& input, const std::uint64_t bytes) -> lfs::Result<void> {
                            if (auto header = core::load_checkpoint_header(input, bytes)) {
                                if (auto parsed = lfs::training::load_checkpoint_skybox(input, bytes, *header)) {
                                    skybox =
                                        std::make_shared<const lfs::core::SkyboxSHSnapshot>(std::move(*parsed));
                                }
                            }
                            return {};
                        });
                }
            }
            if (skybox) {
                publication.skybox_sh = std::move(skybox);
                publication.skybox_exposure = settings->environment_exposure;
                publication.skybox_rotation_degrees = settings->environment_rotation_degrees;
                if (publication.nodes.size() == 1) {
                    const glm::mat4 vis_transform =
                        rendering::dataWorldTransformToVisualizerWorld(
                            publication.nodes.front().snapshot.world_transform);
                    publication.skybox_world_to_data =
                        glm::transpose(rendering::orthonormalizedRotation(vis_transform));
                } else {
                    publication.skybox_world_to_data = rendering::DATA_TO_VISUALIZER_WORLD_AXES;
                }
            } else {
                publication.published_render["environment_mode"] =
                    static_cast<int>(EnvironmentBackgroundMode::SolidColor);
                publication.published_render["environment_mode_skysphere"] = false;
            }
        }
        verifyGalleryProjectCommit(source.source_path, commit_uuid);
    }

    void copyLazyChunkToFile(const lfs::io::project::LazyChunkValue& source,
                             const std::filesystem::path& destination,
                             const std::function<bool()>& canceled) {
        std::ofstream output(lfs::core::native_fs::native_path(destination), std::ios::binary | std::ios::trunc);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        const auto copied = source.visit_stream([&](std::istream& input, const std::uint64_t size) -> lfs::Result<void> {
            std::vector<char> buffer(1024 * 1024);
            std::uint64_t offset = 0;
            while (offset < size) {
                throwIfCanceled(canceled, "Scene preparation canceled.");
                const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), size - offset));
                input.read(buffer.data(), static_cast<std::streamsize>(count));
                if (input.gcount() != static_cast<std::streamsize>(count)) {
                    throw std::runtime_error("Encoded scene asset is incomplete.");
                }
                output.write(buffer.data(), static_cast<std::streamsize>(count));
                offset += count;
            }
            return {};
        });
        if (!copied)
            throw std::runtime_error(std::string(copied.error().user_message()));
        output.close();
    }

    void writeGalleryScenePublication(GalleryScenePublishRequest& request,
                                      const std::function<bool(float, const std::string&)>& report,
                                      const std::function<bool()>& canceled) {
        for (const auto& node : request.nodes) {
            if (node.snapshot.data && node.snapshot.data->temporal_time_range)
                throw std::runtime_error("Gallery publication requires static splats.");
            if (!node.snapshot.data && node.encoded && node.encoded->source_kind == "ply") {
                std::optional<bool> temporal;
                const auto inspected = node.encoded->bytes.visit_stream([&](std::istream& stream, std::uint64_t) -> lfs::Status {
                    temporal = io::encoded_ply_is_temporal(stream);
                    return {};
                });
                if (!inspected)
                    throw std::runtime_error(std::string(inspected.error().user_message()));
                if (!temporal)
                    throw std::runtime_error("The embedded PLY header is invalid.");
                if (*temporal)
                    throw std::runtime_error("Gallery publication requires static splats.");
            }
        }
        // This also settles partial extraction work during cancellation/failure.
        core::TensorCompletion completion;
        if (request.published_timeline.is_object()) {
            const auto clip = request.published_timeline.find("reveal_clip");
            if (clip != request.published_timeline.end() && clip->is_object() && clip->contains("effect") && (*clip)["effect"] == 12) {
                request.published_timeline.erase(clip);
                request.shaders_omitted = true;
            }
        }
        const auto preparation_started = std::chrono::steady_clock::now();
        LOG_INFO("gallery stage=preparation_start node_count={} staging_path={} format={}",
                 request.nodes.size(), lfs::core::path_to_utf8(request.path),
                 static_cast<int>(request.format));
        throwIfCanceled(canceled, "Scene preparation canceled.");
        if (!lfs::core::native_fs::create_directory(request.path))
            throw std::runtime_error("The gallery preparation directory already exists.");
        request.created_directory = true;
        lfs::core::native_fs::permissions(request.path, std::filesystem::perms::owner_all,
                                          std::filesystem::perm_options::replace);
        const bool merged_skybox_background = hasSkyboxBackgroundNode(request.nodes);
        const float merge_progress_span = merged_skybox_background ? 0.1f : 0.0f;
        if (merged_skybox_background) {
            mergeSkyboxBackgroundNodes(request, report, canceled, merge_progress_span, completion);
            LOG_INFO("gallery stage=background_merged node_name={} row_count={} sh_degree={}",
                     request.nodes.front().name, request.nodes.front().snapshot.row_count,
                     request.nodes.front().snapshot.active_sh_degree);
        }
        auto nodes = nlohmann::json::array();
        std::vector<std::pair<core::Uuid, std::filesystem::path>> embedded_files;
        namespace pj = lfs::io::project;
        const auto project_id = core::generate_uuid_v4();
        auto document_result = pj::ProjectDocument::create(project_id);
        if (!document_result)
            throw std::runtime_error(std::string(document_result.error().user_message()));
        auto document = std::move(*document_result);
        const auto checked = [](auto result) {
            if (!result)
                throw std::runtime_error(std::string(result.error().user_message()));
        };
        if (request.published_license)
            checked(document.set_license(*request.published_license));
        if (!request.published_timeline.is_null())
            checked(document.edit_sequencer().dom().set_json("timeline", request.published_timeline));
        checked(document.edit_sequencer().dom().set_json("loop_mode", request.published_loop_mode));
        checked(document.edit_sequencer().dom().set_json("playback_speed", request.published_playback_speed));
        auto render = request.published_render.is_null() ? project::SessionJson::object() : request.published_render;
        render["environment_reference_uuid"] = nullptr;
        if (request.skybox_sh) {
            // Exposure, rotation, and basis are baked into environment.lfsenv for gallery HDR playback.
            render["environment_mode"] = static_cast<int>(EnvironmentBackgroundMode::Equirectangular);
            render["environment_mode_skysphere"] = false;
            render["environment_exposure"] = 0.0;
            render["environment_rotation_degrees"] = 0.0;
        } else {
            if (render.contains("environment_mode") && render["environment_mode"].is_number_integer() &&
                render["environment_mode"].get<int>() == static_cast<int>(EnvironmentBackgroundMode::Skysphere)) {
                render["environment_mode"] = static_cast<int>(EnvironmentBackgroundMode::SolidColor);
            }
            render["environment_mode_skysphere"] = false;
        }
        checked(document.edit_view().dom().set_json("render_settings", render));
        auto published_camera =
            request.published_camera.is_null() ? project::SessionJson{{"panel", "primary"}} : request.published_camera;
        checked(document.edit_view().dom().set_json("panel_cameras",
                                                    project::SessionJson::array({published_camera})));
        const auto add_reference = [&](const std::string& file, const std::string& kind) {
            const auto id = core::generate_uuid_v4();
            auto fingerprint = pj::fingerprint_path(request.path / file, true);
            if (!fingerprint)
                throw std::runtime_error(std::string(fingerprint.error().user_message()));
            checked(document.edit_references().upsert(pj::ReferenceRecord{
                .uuid = id,
                .key = file,
                .kind = kind,
                .locator = {.preferred = id.to_string() + ".lfsenv", .base = pj::LocatorBase::Project},
                .fingerprint = *fingerprint}));
            return id;
        };
        const auto node_count = request.nodes.size();
        const bool has_environment = !request.environment_source.empty() || request.skybox_sh != nullptr;
        const float geometry_start = merge_progress_span;
        const float geometry_span = (has_environment ? 0.9f : 1.0f) - geometry_start;
        for (size_t i = 0; i < node_count; ++i) {
            if (report && !report(geometry_start + static_cast<float>(i) / static_cast<float>(node_count) * geometry_span,
                                  "Preparing scene for upload"))
                throw std::runtime_error("Scene preparation canceled.");
            auto& published = request.nodes[i];
            if (auto& live = published.snapshot; live.data && live.row_count == static_cast<size_t>(live.data->size())) {
                if (auto without_noise = core::without_noise_infill(*live.data)) {
                    live.row_count = without_noise->size();
                    live.data = std::make_shared<core::SplatData>(std::move(*without_noise));
                }
            }
            // Metadata-only DSRC snapshots never need tensors. Decode one node
            // at a time when its metadata is absent or its encoding must change.
            std::shared_ptr<core::SplatData> loaded_payload;
            const auto materialize = [&] {
                request.materialized_payload = true;
                if (published.snapshot.data)
                    if (const auto backend = core::gpu_backend_of(published.snapshot.data->means_raw()))
                        completion.include(*backend);
                if (published.load_payload) {
                    if (!loaded_payload) {
                        loaded_payload = published.load_payload(completion);
                        if (!loaded_payload)
                            throw std::runtime_error("Embedded asset is not splat data.");
                        if (loaded_payload->temporal_time_range)
                            throw std::runtime_error("Gallery publication requires static splats.");
                        if (auto without_noise = core::without_noise_infill(*loaded_payload))
                            loaded_payload = std::make_shared<core::SplatData>(std::move(*without_noise));
                    }
                    if (const auto backend = core::gpu_backend_of(loaded_payload->means_raw()))
                        completion.include(*backend);
                    published.snapshot.row_count = loaded_payload->size();
                    if (published.metadata_known)
                        loaded_payload->set_active_sh_degree(published.snapshot.active_sh_degree);
                    else
                        published.snapshot.active_sh_degree = loaded_payload->get_active_sh_degree();
                    return loaded_payload;
                }
                return published.snapshot.materialize();
            };
            if (!published.metadata_known) {
                const auto data = materialize();
                // Soft deletions belong to the payload and cannot be copied as
                // an unchanged encoded asset.
                if (data->has_deleted_mask())
                    published.encoded.reset();
            }
            std::optional<std::string> reused_kind;
            if (published.encoded) {
                reused_kind = published.encoded->source_kind;
                if (reused_kind == "spz" &&
                    !spzEncodedAssetLooksLikeV4(published.encoded->bytes, published.snapshot.row_count))
                    reused_kind.reset();
                if (reused_kind == "sog" &&
                    !sogEncodedAssetCompatibleWithVersion(published.encoded->bytes, request.sog_version))
                    reused_kind.reset();
                if (reused_kind == "ssog" &&
                    !ssogEncodedAssetStreams(published.encoded->bytes, published.snapshot.row_count,
                                             request.sog_version))
                    reused_kind.reset();
            }
            const std::string extension = galleryPublicationExtension(request.format, reused_kind);
            std::uint64_t published_count = 0;
            if (published.encoded && reused_kind) {
                if (published.snapshot.row_count == 0)
                    continue;
                published_count = published.snapshot.row_count;
                copyLazyChunkToFile(published.encoded->bytes,
                                    request.path / (std::to_string(nodes.size()) + "." + extension), canceled);
            } else {
                auto data = materialize();
                if (data->visible_count() == 0)
                    continue;
                published_count = data->visible_count();
                const auto filename = std::to_string(nodes.size()) + "." + extension;
                const io::PlySaveOptions options{
                    .output_path = request.path / filename,
                    .progress_callback =
                        [&](float progress, const std::string&) {
                            return !report ||
                                   report(geometry_start +
                                              (static_cast<float>(i) + progress) /
                                                  static_cast<float>(node_count) * geometry_span,
                                          "Preparing scene for upload");
                        },
                    .provenance = core::make_minimal_provenance_stamp()};
                const auto result =
                    extension == "sog"
                        ? io::save_sog(*data, {.output_path = options.output_path,
                                               .version = request.sog_version,
                                               .progress_callback = options.progress_callback,
                                               .provenance = options.provenance})
                    : extension == "ssog"
                        ? io::save_ssog(*data, {.output_path = options.output_path,
                                                .version = request.sog_version,
                                                .lod_levels = galleryLodLevels(published_count),
                                                .chunk_count_k = kGalleryChunkCountK,
                                                .progress_callback = options.progress_callback,
                                                .provenance = options.provenance})
                    : extension == "spz"
                        ? io::save_spz(*data, {.output_path = options.output_path,
                                               .version = 4,
                                               .progress_callback = options.progress_callback,
                                               .provenance = options.provenance})
                        : io::save_ply(*data, options);
                if (!result)
                    throw std::runtime_error(result.error().message);
            }
            const auto filename = std::to_string(nodes.size()) + "." + extension;
            auto transform = nlohmann::json::array();
            for (int row = 0; row < 4; ++row) {
                auto values = nlohmann::json::array();
                for (int column = 0; column < 4; ++column)
                    values.push_back(published.snapshot.world_transform[column][row]);
                transform.push_back(values);
            }
            const auto reference_id = core::generate_uuid_v4();
            embedded_files.emplace_back(reference_id, request.path / filename);
            pj::SceneNodeRecord record{
                .uuid = reference_id,
                .type = "splat",
                .name = published.name,
                .child_order = static_cast<uint32_t>(nodes.size()),
                .training_enabled = false,
                .payload = pj::PayloadBinding{.fourcc = "DSRC", .instance_uuid = reference_id, .source_kind = extension}};
            std::copy_n(&published.snapshot.world_transform[0][0], 16, record.local_transform.begin());
            checked(document.edit_scene_graph().upsert_node(record));
            auto published_node = document.edit_scene_graph().dom().array_find("nodes", record.uuid.to_string());
            checked(published_node->set_json(
                "publication",
                project::SessionJson{{"count", published_count}, {"sh_degree", published.snapshot.active_sh_degree}}));
            nodes.push_back(
                {{"path", filename}, {"name", published.name}, {"transform", transform}, {"shDegree", published.snapshot.active_sh_degree}});
        }
        if (nodes.empty())
            throw std::runtime_error("There are no visible splats to upload.");
        throwIfCanceled(canceled, "Scene preparation canceled.");
        auto metadata = nlohmann::json{{"version", 1}, {"nodes", nodes}};
        if (request.skybox_sh) {
            if (report && !report(0.95f, "Preparing skybox background"))
                throw std::runtime_error("Scene preparation canceled.");
            constexpr uint32_t kWidth = 256;
            constexpr uint32_t kHeight = 128;
            static_assert(std::endian::native == std::endian::little);
            std::ofstream background(lfs::core::native_fs::native_path(request.path / "environment.lfsenv"),
                                     std::ios::binary);
            background.exceptions(std::ios::badbit | std::ios::failbit);
            background.write("LFSENV1\0", 8);
            background.write(reinterpret_cast<const char*>(&kWidth), 4);
            background.write(reinterpret_cast<const char*>(&kHeight), 4);
            const float exposure_scale = std::exp2(request.skybox_exposure);
            const float rot_rad = glm::radians(request.skybox_rotation_degrees);
            std::vector<float> row_pixels(static_cast<size_t>(kWidth) * 3u);
            for (uint32_t y = 0; y < kHeight; ++y) {
                throwIfCanceled(canceled, "Scene preparation canceled.");
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kHeight);
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kWidth);
                    const auto vis_dir = core::envmath::equirectDirectionForUv(u, v);
                    const auto rotated = core::envmath::rotateAroundY(vis_dir, rot_rad);
                    const glm::vec3 data_dir = glm::normalize(
                        request.skybox_world_to_data * glm::vec3(rotated.x, rotated.y, rotated.z));
                    const auto rgb = core::eval_skybox_sh_rgb(*request.skybox_sh, data_dir.x, data_dir.y, data_dir.z);
                    row_pixels[x * 3u + 0u] = inverseAcesSrgb(std::max(rgb[0] * exposure_scale, 0.0f));
                    row_pixels[x * 3u + 1u] = inverseAcesSrgb(std::max(rgb[1] * exposure_scale, 0.0f));
                    row_pixels[x * 3u + 2u] = inverseAcesSrgb(std::max(rgb[2] * exposure_scale, 0.0f));
                }
                background.write(reinterpret_cast<const char*>(row_pixels.data()),
                                 static_cast<std::streamsize>(row_pixels.size() * sizeof(float)));
            }
            background.close();
            metadata["environment"] = "environment.lfsenv";
            const auto environment_id = add_reference("environment.lfsenv", "environment_map");
            embedded_files.emplace_back(environment_id, request.path / "environment.lfsenv");
            checked(document.edit_view().dom().set_json("render_settings.environment_reference_uuid",
                                                        environment_id.to_string()));
        } else if (!request.environment_source.empty()) {
            if (report && !report(0.95f, "Preparing HDR background"))
                throw std::runtime_error("Scene preparation canceled.");
            const auto loaded = rendering::loadEnvironmentImageShared(request.environment_source);
            if (!loaded)
                throw std::runtime_error("The HDR background could not be read. Choose another background and retry.");
            const auto& image = **loaded;
            if (!image.valid() || image.width > 8192 || image.height > 8192 ||
                uint64_t(image.width) * image.height > 8'388'608)
                throw std::runtime_error("Choose an HDR background with at most 8 million pixels for gallery upload.");
            static_assert(std::endian::native == std::endian::little);
            std::ofstream background(lfs::core::native_fs::native_path(request.path / "environment.lfsenv"), std::ios::binary);
            background.exceptions(std::ios::badbit | std::ios::failbit);
            background.write("LFSENV1\0", 8);
            const uint32_t width = image.width, height = image.height;
            background.write(reinterpret_cast<const char*>(&width), 4);
            background.write(reinterpret_cast<const char*>(&height), 4);
            for (int row = 0; row < image.height; ++row) {
                throwIfCanceled(canceled, "Scene preparation canceled.");
                const auto* pixels = image.pixels.data() + size_t(row) * width * 3;
                if (!std::all_of(pixels, pixels + width * 3, [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("The HDR background contains invalid pixel values.");
                background.write(reinterpret_cast<const char*>(pixels), size_t(width) * 12);
            }
            background.close();
            metadata["environment"] = "environment.lfsenv";
            const auto environment_id = add_reference("environment.lfsenv", "environment_map");
            embedded_files.emplace_back(environment_id, request.path / "environment.lfsenv");
            checked(document.edit_view().dom().set_json("render_settings.environment_reference_uuid",
                                                        environment_id.to_string()));
        }
        // A fresh native project contains only the published scene and default empty
        // session chapters. Never copy the user's project or its history.
        auto writer = pj::ProjectWriter::create(request.path / "project.licht",
                                                {.project_uuid = project_id,
                                                 .file_uuid = core::generate_uuid_v4(),
                                                 .index_compression = pj::IndexCompression::StoredForDeterministicTests});
        if (!writer)
            throw std::runtime_error(std::string(writer.error().user_message()));
        pj::CommitOptions commit_options;
        commit_options.extra_reader_capabilities.set(pj::ENCODED_SCENE_ASSETS);
        commit_options.extra_writer_capabilities.set(pj::ENCODED_SCENE_ASSETS);
        checked(writer->plan_commit(commit_options));
        uint64_t planned_bytes = 4 * 1024 * 1024;
        for (const auto& [id, file] : embedded_files)
            planned_bytes += lfs::core::native_fs::file_size(file);
        checked(writer->preflight(planned_bytes));
        const auto chapter = [&](pj::Fourcc type, const auto& value) {
            const auto bytes = value.to_bytes();
            if constexpr (std::is_same_v<std::decay_t<decltype(bytes)>, std::vector<std::byte>>)
                checked(writer->write_chunk({type, project_id}, bytes));
            else {
                if (!bytes)
                    throw std::runtime_error(std::string(bytes.error().user_message()));
                checked(writer->write_chunk({type, project_id}, *bytes));
            }
        };
        chapter(pj::FOURCC_PROJ, document.project());
        chapter(pj::FOURCC_REFS, document.references());
        chapter(pj::FOURCC_SCNG, document.scene_graph());
        chapter(pj::FOURCC_PRMS, document.parameters());
        const auto selection = pj::encode_selection_chapter(document.selection());
        if (!selection)
            throw std::runtime_error(std::string(selection.error().user_message()));
        checked(writer->write_chunk({pj::FOURCC_SELM, project_id}, *selection));
        chapter(pj::FOURCC_GUIL, document.gui_layout());
        chapter(pj::FOURCC_VIEW, document.view());
        chapter(pj::FOURCC_EDTR, document.editor());
        chapter(pj::FOURCC_SEQR, document.sequencer());
        chapter(pj::FOURCC_NODE, document.nodes());
        chapter(pj::FOURCC_METR, document.metrics());
        for (const auto& [id, file] : embedded_files) {
            const auto bytes = lfs::core::native_fs::file_size(file);
            auto target = writer->begin_chunk({pj::FOURCC_DSRC, id}, {.expected_stream_bytes = bytes});
            if (!target)
                throw std::runtime_error(std::string(target.error().user_message()));
            std::ifstream input(lfs::core::native_fs::native_path(file), std::ios::binary);
            input.exceptions(std::ios::badbit);
            std::vector<char> buffer(1024 * 1024);
            uint64_t copied = 0;
            while (input) {
                throwIfCanceled(canceled, "Project preparation canceled.");
                input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                (*target)->write(buffer.data(), input.gcount());
                copied += static_cast<uint64_t>(input.gcount());
            }
            if (copied != bytes)
                throw std::runtime_error("Project asset changed during preparation.");
            checked(writer->end_chunk());
        }
        checked(writer->commit());
        auto verified_project = pj::ProjectDocument::open(request.path / "project.licht");
        if (!verified_project)
            throw std::runtime_error(std::string(verified_project.error().user_message()));
        completion.wait();
        std::ofstream manifest(lfs::core::native_fs::native_path(request.path / "manifest.json.tmp"), std::ios::binary | std::ios::trunc);
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest << metadata.dump();
        manifest.close();
        lfs::core::native_fs::rename(request.path / "manifest.json.tmp", request.path / "manifest.json");
        const auto elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - preparation_started)
                                 .count();
        LOG_INFO("gallery stage=preparation_end node_count={} payload_bytes={} staging_path={} elapsed_ms={:.1f}",
                 nodes.size(), lfs::core::native_fs::file_size(request.path / "project.licht"),
                 lfs::core::path_to_utf8(request.path), elapsed);
    }

} // namespace lfs::vis::gui
