/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/loaders/opf_loader.hpp"

#include "core/event_bridge/localization_manager.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "formats/opf.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/error.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loaders/loader_utils.hpp"
#include "io/loaders/missing_dataset_images.hpp"

#include <chrono>
#include <format>
#include <memory>
#include <optional>
#include <vector>

namespace lfs::io {

    using lfs::core::PointCloud;

    Result<LoadResult> OpfLoader::load(const std::filesystem::path& path,
                                       const LoadOptions& options) {
        LOG_TIMER("OPF Loading");
        const auto start_time = std::chrono::high_resolution_clock::now();

        if (!safe_exists(path))
            return make_error(ErrorCode::PATH_NOT_FOUND, "OPF dataset path does not exist", path);
        if (is_load_cancel_requested(options))
            return make_error(ErrorCode::CANCELLED, "OPF dataset load cancelled", path);
        if (options.progress)
            options.progress(0.0f, "Reading OPF project...");

        const auto lookup = find_opf_project_file(path);
        if (lookup.ambiguous()) {
            return make_error(ErrorCode::INVALID_DATASET,
                              std::format("Directory contains {} .opf project files; pass a specific .opf file.",
                                          lookup.match_count),
                              path);
        }
        if (!lookup.found())
            return make_error(ErrorCode::MISSING_REQUIRED_FILES, "No .opf project file found in path.", path);

        const auto project_path = lookup.path;
        auto project_root = project_path.parent_path().lexically_normal();
        if (project_root.empty())
            project_root = ".";

        try {
            if (options.progress)
                options.progress(15.0f, "Reading OPF cameras...");

            auto parsed_res = opf::read_opf_dataset(project_path, options);
            if (!parsed_res)
                return std::unexpected(parsed_res.error());
            auto& parsed = *parsed_res;

            if (options.validate_only) {
                if (!options.camera_masks.empty()) {
                    const auto norm_base = normalize_absolute_dir_path(project_path.parent_path());
                    std::vector<CameraMaskLayoutEntry> layout_entries;
                    layout_entries.reserve(parsed.cameras.size());
                    for (const auto& info : parsed.cameras) {
                        layout_entries.push_back(CameraMaskLayoutEntry{
                            .lookup_name = dataset_mask_lookup_name(info._image_path, info._image_name, norm_base),
                            .camera_id = static_cast<int>(info._camera_ID),
                            .image_path = info._has_image ? info._image_path : std::filesystem::path{},
                        });
                    }
                    if (auto valid = validate_camera_masks_for_layout(
                            layout_entries, options.camera_masks, project_path.parent_path(), options.load_masks);
                        !valid) {
                        return std::unexpected(valid.error());
                    }
                }
                if (options.progress)
                    options.progress(100.0f, "OPF validation complete");
                const auto end_time = std::chrono::high_resolution_clock::now();
                return LoadResult{
                    .data = LoadedScene{.cameras = {}, .point_cloud = nullptr},
                    .scene_center = std::move(parsed.scene_center),
                    .loader_used = name(),
                    .load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time),
                    .warnings = std::move(parsed.warnings),
                    .georeference = std::move(parsed.georeference),
                    .license_bytes = std::nullopt};
            }

            std::vector<std::string> missing_images;
            std::vector<std::string> unreadable_images;
            for (size_t i = 0; i < parsed.cameras.size(); ++i) {
                if ((i % 64) == 0)
                    throw_if_load_cancel_requested(options, "OPF image header validation cancelled");
                const auto& info = parsed.cameras[i];
                if (!info._has_image) {
                    missing_images.push_back(info._image_name);
                } else {
                    std::string probe_error;
                    if (!lfs::core::probe_image_header_bounded(info._image_path, probe_error)) {
                        unreadable_images.push_back(info._image_name);
                        LOG_DEBUG("Could not read OPF dataset image '{}': {}", info._image_name, probe_error);
                    }
                }
            }

            if (options.progress)
                options.progress(40.0f, std::format("Creating {} cameras...", parsed.cameras.size()));

            auto cameras_result = build_cameras_with_sidecars(
                parsed.cameras, project_root, options, true, "OPF camera creation cancelled");
            if (!cameras_result)
                return std::unexpected(cameras_result.error());
            auto cameras = std::move(*cameras_result);

            if (!missing_images.empty()) {
                notify_missing_dataset_images(missing_images);
                parsed.warnings.push_back(format_missing_dataset_images_warning(missing_images));
            }
            if (!unreadable_images.empty()) {
                notify_unreadable_dataset_images(unreadable_images);
                parsed.warnings.push_back(format_unreadable_dataset_images_warning(unreadable_images));
            }

            const bool images_have_alpha = detect_camera_alpha(cameras, options.cancel_requested);

            if (options.progress)
                options.progress(65.0f, "Loading OPF point cloud...");
            throw_if_load_cancel_requested(options, "OPF point cloud load cancelled");

            std::shared_ptr<PointCloud> point_cloud;
            if (parsed.point_cloud_path) {
                auto loaded_pc = opf::read_opf_point_cloud(*parsed.point_cloud_path, options, &parsed.warnings);
                if (!loaded_pc)
                    return std::unexpected(loaded_pc.error());

                if (loaded_pc->size() > 0) {
                    point_cloud = std::make_shared<PointCloud>(std::move(*loaded_pc));
                    LOG_INFO("Loaded {} {} OPF points from {}",
                             point_cloud->size(),
                             parsed.point_cloud_is_sparse ? "sparse" : "dense",
                             lfs::core::path_to_utf8(parsed.point_cloud_path->filename()));
                } else {
                    const auto& loc = lfs::event::LocalizationManager::getInstance();
                    parsed.warnings.emplace_back(
                        loc.hasKey("io.no_finite_seed_points")
                            ? LOC("io.no_finite_seed_points")
                            : "The point cloud contains no finite seed points. Using random initialization.");
                    LOG_WARN("{}", parsed.warnings.back());
                }
            } else {
                parsed.warnings.emplace_back("No OPF point cloud found; using random initialization.");
                LOG_WARN("No OPF point cloud found; using random initialization");
            }

            // Return an empty PointCloud when none is available (matching ColmapLoader) so
            // training_setup applies init_num_pts/init_extent and ByPointCloud centralization
            // does not center on a synthetic cube.
            if (!point_cloud)
                point_cloud = std::make_shared<PointCloud>();

            auto centralization = centralize_scene(cameras, point_cloud, options.centralize, parsed.scene_center);
            auto scene_center = std::move(centralization.scene_center);

            std::optional<ImportGeoreference> georeference = std::move(centralization.georeference);
            if (parsed.georeference) {
                if (georeference) {
                    // Do not stamp a geospatial CRS onto a local data-world centralization offset.
                    parsed.warnings.emplace_back(
                        "Dataset centralization superseded the OPF scene reference frame georeference.");
                    LOG_WARN("{}", parsed.warnings.back());
                } else {
                    georeference = std::move(parsed.georeference);
                }
            }

            if (options.progress)
                options.progress(100.0f, "OPF loading complete");

            const auto end_time = std::chrono::high_resolution_clock::now();
            const auto load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            const size_t num_cameras = cameras.size();
            const int64_t num_points = point_cloud->size();

            LoadResult result{
                .data = LoadedScene{
                    .cameras = std::move(cameras),
                    .point_cloud = std::move(point_cloud)},
                .scene_center = std::move(scene_center),
                .images_have_alpha = images_have_alpha,
                .loader_used = name(),
                .load_time = load_time,
                .warnings = std::move(parsed.warnings),
                .georeference = std::move(georeference),
                .license_bytes = std::nullopt};

            LOG_INFO("OPF dataset loaded successfully in {}ms ({} cameras, {} points)",
                     load_time.count(), num_cameras, num_points);
            return result;

        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), path);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to load OPF dataset: {}", e.what()), path);
        }
    }

    bool OpfLoader::canLoad(const std::filesystem::path& path) const {
        if (!safe_exists(path))
            return false;
        const auto lookup = find_opf_project_file(path);
        return lookup.found() || lookup.ambiguous();
    }

    std::string OpfLoader::name() const {
        return "OPF";
    }

    std::vector<std::string> OpfLoader::supportedExtensions() const {
        return {".opf"};
    }

    int OpfLoader::priority() const {
        return 4; // Below COLMAP/Blender (5) so dispatch matches Loader::getDatasetType precedence
    }

} // namespace lfs::io
