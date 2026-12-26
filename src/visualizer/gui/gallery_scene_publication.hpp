/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/events.hpp"
#include "core/export.hpp"
#include "core/scene.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "io/project_document.hpp"
#include "project/session_state.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::core {
    class TensorCompletion;
}

namespace lfs::vis::gui {

    struct GalleryEncodedAsset {
        std::string source_kind;
        lfs::io::project::LazyChunkValue bytes;
    };

    struct GalleryScenePublishNode {
        core::Scene::SplatSnapshot snapshot;
        std::string name;
        std::optional<GalleryEncodedAsset> encoded;
        // An isolated document can supply tensors lazily on the export worker.
        // Empty for the live path, which already owns a SplatSnapshot.
        // Register GPU decoding before submission, including partial failure.
        std::function<std::shared_ptr<core::SplatData>(core::TensorCompletion&)> load_payload = {};
        bool metadata_known = true;
    };

    struct GalleryScenePublishRequest {
        std::filesystem::path path;
        core::ExportFormat format = core::ExportFormat::GALLERY_SCENE;
        std::vector<GalleryScenePublishNode> nodes;
        project::SessionJson published_render;
        project::SessionJson published_camera;
        project::SessionJson published_timeline;
        std::optional<lfs::io::project::ProjectLicense> published_license;
        std::string published_loop_mode = "once";
        float published_playback_speed = 1.0f;
        std::filesystem::path environment_source;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox_sh;
        glm::mat3 skybox_world_to_data{1.0f, 0.0f, 0.0f,
                                       0.0f, -1.0f, 0.0f,
                                       0.0f, 0.0f, -1.0f};
        float skybox_exposure = 0.0f;
        float skybox_rotation_degrees = 0.0f;
        bool created_directory = false;
        bool materialized_payload = false;
        bool shaders_omitted = false;
        int sog_version = 3;
    };

    struct GalleryProjectExportRequest {
        std::filesystem::path source_path;
        std::filesystem::path destination;
        core::ExportFormat payload_format = core::ExportFormat::GALLERY_SOG;
        std::string expected_commit_uuid;
        int sog_version = 3;
    };

    // Worker-only: owns a read-only document independently of the editor.
    LFS_VIS_API void prepareGalleryProjectPublication(
        const GalleryProjectExportRequest& source, GalleryScenePublishRequest& publication,
        std::string& commit_uuid, const std::function<bool()>& canceled = {});
    LFS_VIS_API void verifyGalleryProjectCommit(
        const std::filesystem::path& source_path, const std::string& commit_uuid);

    [[nodiscard]] inline bool isGalleryPublicationFormat(const core::ExportFormat format) noexcept {
        switch (format) {
        case core::ExportFormat::GALLERY_SCENE:
        case core::ExportFormat::GALLERY_SOG:
        case core::ExportFormat::GALLERY_SSOG:
        case core::ExportFormat::GALLERY_SPZ:
            return true;
        default:
            return false;
        }
    }

    // Studio/GALLERY_SCENE keeps a clean ply/sog/ssog/spz asset. Explicit SOG/SSOG/SPZ
    // reuse only when the requested compression already matches the source.
    [[nodiscard]] LFS_VIS_API bool galleryEncodedAssetReusable(
        core::ExportFormat requested, std::string_view source_kind,
        bool payload_diverged) noexcept;

    [[nodiscard]] LFS_VIS_API std::string galleryPublicationExtension(
        core::ExportFormat requested,
        const std::optional<std::string>& reused_kind);

    // Captures an independent owner of the node's current DSRC bytes. Never
    // reads the live document after this returns.
    [[nodiscard]] LFS_VIS_API std::optional<GalleryEncodedAsset>
    snapshotGalleryEncodedAsset(const lfs::io::project::ProjectDocument* document,
                                const core::SceneNode& node,
                                core::ExportFormat requested);

    LFS_VIS_API void copyLazyChunkToFile(
        const lfs::io::project::LazyChunkValue& source,
        const std::filesystem::path& destination,
        const std::function<bool()>& canceled = {});

    LFS_VIS_API void writeGalleryScenePublication(
        GalleryScenePublishRequest& request,
        const std::function<bool(float, const std::string&)>& report,
        const std::function<bool()>& canceled);

} // namespace lfs::vis::gui
