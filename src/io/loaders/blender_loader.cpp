/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/loaders/blender_loader.hpp"
#include "core/camera.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "formats/transforms.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/error.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loaders/loader_utils.hpp"
#include "io/loaders/missing_dataset_images.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <vector>

namespace lfs::io {

    // Import types from lfs::core for convenience
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::PointCloud;
    using lfs::core::Tensor;

    Result<LoadResult> BlenderLoader::load(
        const std::filesystem::path& path,
        const LoadOptions& options) {

        LOG_TIMER("Blender/NeRF Loading");
        auto start_time = std::chrono::high_resolution_clock::now();

        // Validate path exists
        if (!lfs::core::native_fs::exists(path)) {
            return make_error(ErrorCode::PATH_NOT_FOUND,
                              "Blender/NeRF dataset path does not exist", path);
        }

        if (is_load_cancel_requested(options)) {
            return make_error(ErrorCode::CANCELLED, "Blender/NeRF dataset load cancelled", path);
        }

        // Report initial progress
        if (options.progress) {
            options.progress(0.0f, "Loading Blender/NeRF dataset...");
        }

        // Determine transforms file path
        std::filesystem::path transforms_file;

        if (lfs::core::native_fs::is_directory(path)) {
            // Look for transforms files in directory
            if (lfs::core::native_fs::exists(path / "transforms_train.json")) {
                transforms_file = path / "transforms_train.json";
                LOG_DEBUG("Found transforms_train.json");
            } else if (lfs::core::native_fs::exists(path / "transforms.json")) {
                transforms_file = path / "transforms.json";
                LOG_DEBUG("Found transforms.json");
            } else {
                return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                  "No transforms file found (expected 'transforms.json' or 'transforms_train.json')", path);
            }
        } else if (path.extension() == ".json") {
            // Direct path to transforms file
            transforms_file = path;
            LOG_DEBUG("Using direct transforms file: {}", lfs::core::path_to_utf8(transforms_file));
        } else {
            return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                              "Path must be a directory or a JSON file", path);
        }

        // Validation only mode
        if (options.validate_only) {
            LOG_DEBUG("Validation only mode for Blender/NeRF: {}", lfs::core::path_to_utf8(transforms_file));
            // Check if the transforms file is valid JSON
            std::ifstream file;
            if (!lfs::core::open_file_for_read(transforms_file, std::ios::in | std::ios::binary, file)) {
                return make_error(ErrorCode::PERMISSION_DENIED,
                                  "Cannot open transforms file for reading", transforms_file);
            }

            // Try to parse as JSON (basic validation)
            try {
                nlohmann::json j;
                file >> j;

                if (!j.contains("frames") || !j["frames"].is_array()) {
                    return make_error(ErrorCode::INVALID_DATASET,
                                      "Invalid transforms file: missing 'frames' array", transforms_file);
                }

                const auto base_path = transforms_file.parent_path();
                const auto norm_base = normalize_absolute_dir_path(base_path);
                std::vector<std::string> missing_images;
                std::vector<CameraMaskLayoutEntry> layout_entries;
                size_t referenced_images = 0;
                for (const auto& frame : j["frames"]) {
                    if (!frame.is_object() || !frame.contains("file_path") ||
                        !frame["file_path"].is_string()) {
                        continue;
                    }
                    ++referenced_images;
                    const std::string file_path = frame["file_path"].get<std::string>();
                    const auto resolved_img = GetTransformImagePath(base_path, file_path);
                    if (!safe_is_regular_file(resolved_img)) {
                        missing_images.push_back(file_path);
                    } else if (!options.camera_masks.empty()) {
                        layout_entries.push_back(CameraMaskLayoutEntry{
                            .lookup_name = dataset_mask_lookup_name(
                                resolved_img, lfs::core::path_to_utf8(resolved_img.filename()), norm_base),
                            .camera_id = 0,
                            .image_path = resolved_img,
                        });
                    }
                }
                if (referenced_images > 0 && missing_images.size() == referenced_images) {
                    return make_error(
                        ErrorCode::EMPTY_DATASET,
                        format_all_dataset_images_missing_message(
                            missing_images,
                            lfs::core::path_to_utf8(base_path)),
                        base_path);
                }
                if (!options.camera_masks.empty()) {
                    if (auto valid = validate_camera_masks_for_layout(
                            layout_entries, options.camera_masks, base_path, options.load_masks);
                        !valid) {
                        return std::unexpected(valid.error());
                    }
                }
            } catch (const std::exception& e) {
                return make_error(ErrorCode::MALFORMED_JSON,
                                  std::format("Invalid JSON: {}", e.what()), transforms_file);
            }

            if (options.progress) {
                options.progress(100.0f, "Blender/NeRF validation complete");
            }

            LOG_DEBUG("Blender/NeRF validation successful");

            auto end_time = std::chrono::high_resolution_clock::now();
            return LoadResult{
                .data = LoadedScene{
                    .cameras = {},
                    .point_cloud = nullptr},
                .scene_center = Tensor::zeros({3}, Device::CPU, DataType::Float32),
                .loader_used = name(),
                .load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time),
                .warnings = {"Validation mode - point cloud not loaded"},
                .georeference = std::nullopt};
        }

        // Load the dataset
        if (options.progress) {
            options.progress(20.0f, "Reading transforms file...");
        }

        try {
            LOG_INFO("Loading Blender/NeRF dataset from: {}", lfs::core::path_to_utf8(transforms_file));

            // Read transforms and create cameras
            std::vector<std::string> warnings;
            auto [camera_infos, scene_center, train_val_split] =
                read_transforms_cameras_and_images(transforms_file, options, &warnings);

            std::vector<std::string> missing_images;
            std::vector<std::string> unreadable_images;
            for (const auto& info : camera_infos) {
                if (!info._has_image) {
                    missing_images.push_back(info._image_name.empty()
                                                 ? lfs::core::path_to_utf8(info._image_path.filename())
                                                 : info._image_name);
                } else {
                    std::string probe_error;
                    if (!lfs::core::probe_image_header_bounded(info._image_path, probe_error)) {
                        unreadable_images.push_back(info._image_name);
                        LOG_DEBUG("Could not read dataset image '{}': {}", info._image_name, probe_error);
                    }
                }
            }
            if (!camera_infos.empty() && missing_images.size() == camera_infos.size()) {
                return make_error(
                    ErrorCode::EMPTY_DATASET,
                    format_all_dataset_images_missing_message(
                        missing_images,
                        lfs::core::path_to_utf8(transforms_file.parent_path())),
                    transforms_file.parent_path());
            }

            if (options.progress) {
                options.progress(40.0f, std::format("Creating {} cameras...", camera_infos.size()));
            }

            LOG_DEBUG("Creating {} camera objects", camera_infos.size());

            // Convert CameraData to Camera objects and associate sidecars
            std::filesystem::path base_path = transforms_file.parent_path();
            auto cameras_result = build_cameras_with_sidecars(
                camera_infos, base_path, options, false, "Blender/NeRF camera creation cancelled");
            if (!cameras_result) {
                return std::unexpected(cameras_result.error());
            }
            auto cameras = std::move(*cameras_result);

            if (!missing_images.empty()) {
                notify_missing_dataset_images(missing_images);
            }
            if (!unreadable_images.empty()) {
                notify_unreadable_dataset_images(unreadable_images);
            }

            const bool images_have_alpha = detect_camera_alpha(cameras, options.cancel_requested);

            if (!missing_images.empty()) {
                warnings.push_back(format_missing_dataset_images_warning(missing_images));
            }
            if (!unreadable_images.empty()) {
                warnings.push_back(format_unreadable_dataset_images_warning(unreadable_images));
            }

            std::shared_ptr<PointCloud> point_cloud;
            if (options.load_seed_points) {
                if (options.progress) {
                    options.progress(60.0f, "Loading point cloud...");
                }

                throw_if_load_cancel_requested(options, "Blender/NeRF point cloud load cancelled");

                // Check ply_file_path in transforms.json (nerfstudio format), fallback to pointcloud.ply
                std::filesystem::path pointcloud_path;
                std::filesystem::path normalized_candidate;
                if (std::ifstream file; lfs::core::open_file_for_read(transforms_file, std::ios::in | std::ios::binary, file)) {
                    try {
                        if (const auto json = nlohmann::json::parse(file, nullptr, true, true);
                            json.contains("ply_file_path")) {
                            auto ply_path = json["ply_file_path"].get<std::string>();
                            pointcloud_path = base_path / lfs::core::utf8_to_path(ply_path);
                            // Keep existing native filenames; retry Windows separators on other platforms.
                            if (ply_path.find('\\') != std::string::npos && !lfs::core::native_fs::exists(pointcloud_path)) {
                                std::replace(ply_path.begin(), ply_path.end(), '\\', '/');
                                normalized_candidate = base_path / lfs::core::utf8_to_path(ply_path);
                            }
                        }
                    } catch (...) {
                        // Ignore parse errors - will fallback to default pointcloud.ply
                    }
                }
                if (pointcloud_path.empty() || !lfs::core::native_fs::exists(pointcloud_path)) {
                    pointcloud_path = base_path / "pointcloud.ply";
                }

                std::optional<PointCloud> loaded_point_cloud;
                if (!normalized_candidate.empty()) {
                    std::error_code ec;
                    if (lfs::core::native_fs::is_regular_file(normalized_candidate, ec)) {
                        try {
                            loaded_point_cloud = load_simple_ply_point_cloud(normalized_candidate, options);
                            pointcloud_path = normalized_candidate;
                        } catch (const std::runtime_error& e) {
                            throw_if_load_cancel_requested(options, "Blender/NeRF point cloud load cancelled");
                            // This optional spelling must not displace a working default or random seed.
                            LOG_DEBUG("Ignoring unusable normalized seed path: {}", e.what());
                        }
                    }
                }
                if (loaded_point_cloud || lfs::core::native_fs::exists(pointcloud_path)) {
                    if (!loaded_point_cloud) {
                        loaded_point_cloud = load_simple_ply_point_cloud(pointcloud_path, options);
                    }
                    if (loaded_point_cloud->size() > 0) {
                        point_cloud = std::make_shared<PointCloud>(
                            convert_transforms_point_cloud_to_colmap_world(std::move(*loaded_point_cloud)));
                        LOG_INFO("Loaded {} points from {}", point_cloud->size(),
                                 lfs::core::path_to_utf8(pointcloud_path.filename()));
                    } else if (options.allow_random_seed) {
                        const auto& localization = lfs::event::LocalizationManager::getInstance();
                        // Standalone/headless loaders can run before locale resources are initialized.
                        warnings.emplace_back(localization.hasKey("io.no_finite_seed_points")
                                                  ? LOC("io.no_finite_seed_points")
                                                  : "The point cloud contains no finite seed points. Using random initialization.");
                        LOG_WARN("{}", warnings.back());
                    }
                } else if (options.allow_random_seed) {
                    point_cloud = std::make_shared<PointCloud>(generate_random_point_cloud());
                    LOG_WARN("No PLY found, using {} random points", point_cloud->size());
                    warnings.emplace_back("No point cloud file found, using random initialization");
                }

                if (!point_cloud && options.allow_random_seed) {
                    point_cloud = std::make_shared<PointCloud>(generate_random_point_cloud());
                }
            }

            // Centralize scene
            auto centralization =
                centralize_scene(cameras, point_cloud, options.centralize, scene_center);
            scene_center = std::move(centralization.scene_center);

            if (options.progress) {
                options.progress(100.0f, "Blender/NeRF loading complete");
            }

            auto end_time = std::chrono::high_resolution_clock::now();
            auto load_time = std::chrono::duration_cast<std::chrono::milliseconds>(
                end_time - start_time);

            auto scene_center_cpu = scene_center.cpu();
            const float* sc_ptr = scene_center_cpu.template ptr<float>();

            size_t num_cameras = cameras.size();

            LoadResult result{
                .data = LoadedScene{
                    .cameras = std::move(cameras),
                    .point_cloud = std::move(point_cloud)},
                .scene_center = scene_center,
                .images_have_alpha = images_have_alpha,
                .loader_used = name(),
                .load_time = load_time,
                .warnings = std::move(warnings),
                .georeference = std::move(centralization.georeference)};

            LOG_INFO("Blender/NeRF dataset loaded successfully in {}ms", load_time.count());
            LOG_INFO("  - {} cameras", num_cameras);
            LOG_DEBUG("  - Scene center: [{:.3f}, {:.3f}, {:.3f}]",
                      sc_ptr[0], sc_ptr[1], sc_ptr[2]);

            return result;

        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), path);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to load Blender/NeRF dataset: {}", e.what()), path);
        }
    }

    bool BlenderLoader::canLoad(const std::filesystem::path& path) const {
        if (!lfs::core::native_fs::exists(path)) {
            return false;
        }

        if (lfs::core::native_fs::is_directory(path)) {
            // Check for transforms files in directory
            return lfs::core::native_fs::exists(path / "transforms.json") ||
                   lfs::core::native_fs::exists(path / "transforms_train.json");
        } else {
            // Check if it's a JSON file
            return path.extension() == ".json";
        }
    }

    std::string BlenderLoader::name() const {
        return "Blender/NeRF";
    }

    std::vector<std::string> BlenderLoader::supportedExtensions() const {
        return {".json"}; // Can load JSON files directly
    }

    int BlenderLoader::priority() const {
        return 5; // Medium priority
    }

} // namespace lfs::io
