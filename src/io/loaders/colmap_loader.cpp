/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/loaders/colmap_loader.hpp"
#include "core/camera.hpp"
#include "core/error_reporter.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "formats/colmap.hpp"
#include "formats/ply.hpp"
#include "io/error.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loaders/loader_utils.hpp"
#include <chrono>
#include <filesystem>
#include <format>
#include <system_error>
#include <vector>

namespace lfs::io {

    // Import types from lfs::core for convenience
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::PointCloud;
    using lfs::core::Tensor;

    Result<LoadResult> ColmapLoader::load(
        const std::filesystem::path& path,
        const LoadOptions& options) {

        LOG_TIMER("COLMAP Loading");
        auto start_time = std::chrono::high_resolution_clock::now();

        // Validate directory exists
        if (!lfs::core::native_fs::exists(path)) {
            return make_error(ErrorCode::PATH_NOT_FOUND,
                              "COLMAP dataset path does not exist", path);
        }

        if (!lfs::core::native_fs::is_directory(path)) {
            return make_error(ErrorCode::NOT_A_DIRECTORY,
                              "COLMAP dataset must be a directory", path);
        }

        if (is_load_cancel_requested(options)) {
            return make_error(ErrorCode::CANCELLED, "COLMAP dataset load cancelled", path);
        }

        // Report initial progress
        if (options.progress) {
            options.progress(0.0f, "Loading COLMAP dataset...");
        }

        // Get search paths for COLMAP files
        auto search_paths = get_colmap_search_paths(path);

        // Check for required COLMAP files in any of the search paths
        auto cameras_bin = find_file_in_paths(search_paths, "cameras.bin");
        auto images_bin = find_file_in_paths(search_paths, "images.bin");
        const auto points_bin = options.load_seed_points ? find_file_in_paths(search_paths, "points3D.bin") : std::filesystem::path{};

        auto cameras_txt = find_file_in_paths(search_paths, "cameras.txt");
        auto images_txt = find_file_in_paths(search_paths, "images.txt");
        const auto points_txt = options.load_seed_points ? find_file_in_paths(search_paths, "points3D.txt") : std::filesystem::path{};

        const auto points_ply = options.load_seed_points ? find_file_in_paths(search_paths, "points3D.ply") : std::filesystem::path{};

        bool has_cameras = !cameras_bin.empty();
        bool has_images = !images_bin.empty();
        bool has_points = !points_bin.empty();

        bool has_cameras_text = !cameras_txt.empty();
        bool has_images_text = !images_txt.empty();
        bool has_points_text = !points_txt.empty();

        bool has_points_ply = !points_ply.empty();

        if ((has_cameras || has_images || has_points) &&
            (has_cameras_text || has_images_text || has_points_text)) {
            LOG_WARN("Found both binary and text COLMAP files. Prioritizing binary files.");
        }

        bool trying_text = !(has_cameras && has_images) && (has_cameras_text && has_images_text);

        // Validate we have required files
        if ((!has_cameras || !has_images) && !trying_text) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              std::format("Missing required COLMAP files. cameras.bin: {}, images.bin: {}",
                                          has_cameras ? "found" : "missing",
                                          has_images ? "found" : "missing"),
                              path);
        }

        if ((!has_cameras_text || !has_images_text) && trying_text) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              std::format("Missing required COLMAP text files. cameras.txt: {}, images.txt: {}",
                                          has_cameras_text ? "found" : "missing",
                                          has_images_text ? "found" : "missing"),
                              path);
        }

        // Determine images folder
        std::string actual_images_folder = options.images_folder;
        std::filesystem::path image_dir = path / lfs::core::utf8_to_path(actual_images_folder);

        // A relative images folder that is not inside the dataset may sit next to it,
        // resolved from the working directory like the dataset path itself.
        if (const auto requested = lfs::core::utf8_to_path(options.images_folder);
            requested.is_relative() && !lfs::core::native_fs::exists(image_dir)) {
            std::error_code ec;
            if (lfs::core::native_fs::is_directory(requested, ec)) {
                image_dir = std::filesystem::absolute(requested, ec).lexically_normal();
                actual_images_folder = lfs::core::path_to_utf8(image_dir);
                LOG_INFO("Images folder '{}' is outside the dataset; using {}",
                         options.images_folder, actual_images_folder);
            }
        }

        auto is_dataset_root = [&](const std::filesystem::path& candidate) {
            if (candidate.empty()) {
                return false;
            }

            std::error_code ec;
            bool equivalent = lfs::core::native_fs::equivalent(candidate, path, ec);
            if (!ec) {
                return equivalent;
            }

            return candidate.lexically_normal() == path.lexically_normal();
        };

        // If specified folder doesn't exist, check for flat structure
        if (!lfs::core::native_fs::exists(image_dir)) {
            LOG_TIMER_DEBUG("COLMAP resolve image directory");
            const auto cameras_txt_parent =
                cameras_txt.empty() ? std::filesystem::path{} : cameras_txt.parent_path();
            const auto cameras_bin_parent =
                cameras_bin.empty() ? std::filesystem::path{} : cameras_bin.parent_path();

            bool is_flat_structure = is_dataset_root(cameras_txt_parent) ||
                                     is_dataset_root(cameras_bin_parent);

            if (is_flat_structure) {
                bool has_images_in_root = false;
                for (const auto& entry : lfs::core::native_fs::directory_iterator(path)) {
                    if (lfs::core::native_fs::entry_is_regular_file(path, entry) && is_image_file(entry.path())) {
                        has_images_in_root = true;
                        break;
                    }
                }

                if (has_images_in_root) {
                    actual_images_folder = ".";
                    image_dir = path;
                    LOG_INFO("Detected flat structure - using root directory for images");
                } else {
                    return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                      std::format("Images directory '{}' not found and no images in root",
                                                  options.images_folder),
                                      path);
                }
            } else {
                return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                  std::format("Images directory '{}' not found in the dataset or the working directory",
                                              options.images_folder),
                                  path);
            }
        }

        try {
            if (options.progress) {
                options.progress(10.0f, "Validating COLMAP dataset layout...");
            }

            throw_if_load_cancel_requested(options, "COLMAP dataset validation cancelled");

            // Validation only mode
            if (options.validate_only) {
                LOG_TIMER_DEBUG("COLMAP validate_only dataset layout");
                if (auto validation_result = validate_colmap_dataset_layout(path, actual_images_folder, options); !validation_result) {
                    return std::unexpected(validation_result.error());
                }

                if (options.progress) {
                    options.progress(100.0f, "COLMAP validation complete");
                }

                LOG_DEBUG("COLMAP validation successful");

                auto end_time = std::chrono::high_resolution_clock::now();
                return LoadResult{
                    .data = LoadedScene{
                        .cameras = {},
                        .point_cloud = nullptr},
                    .scene_center = Tensor::zeros({3}, Device::CPU),
                    .loader_used = name(),
                    .load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time),
                    .warnings = (!options.allow_random_seed || has_points || has_points_text || has_points_ply) ? std::vector<std::string>{} : std::vector<std::string>{"No sparse point cloud found (points3D.bin|txt|ply) - will use random initialization"},
                    .georeference = std::nullopt};
            }

            // Load cameras and images
            if (options.progress) {
                options.progress(20.0f, "Reading camera parameters...");
            }

            std::vector<std::shared_ptr<Camera>> cameras;
            Tensor scene_center;
            std::vector<std::string> warnings;
            ColmapPointCloudRecords binary_point_records;

            if (has_cameras && has_images) {
                LOG_DEBUG("Reading binary COLMAP data");
                LOG_TIMER_DEBUG("COLMAP read binary cameras and images");
                auto result = read_colmap_cameras_and_images(
                    path, actual_images_folder, options, &binary_point_records);
                if (!result) {
                    return std::unexpected(result.error());
                }
                std::tie(cameras, scene_center) = std::move(result->value);
                for (auto& diagnostic : result->warnings) {
                    warnings.push_back(diagnostic.message);
                }
            } else if (has_cameras_text && has_images_text) {
                LOG_DEBUG("Reading text COLMAP data");
                LOG_TIMER_DEBUG("COLMAP read text cameras and images");
                auto result = read_colmap_cameras_and_images_text(path, actual_images_folder, options,
                                                                  &binary_point_records);
                if (!result) {
                    return std::unexpected(result.error());
                }
                std::tie(cameras, scene_center) = std::move(result->value);
                for (auto& diagnostic : result->warnings) {
                    warnings.push_back(diagnostic.message);
                }
            } else {
                return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                  "No valid COLMAP camera and image data found", path);
            }

            if (options.progress) {
                options.progress(40.0f, std::format("Creating {} cameras...", cameras.size()));
            }

            LOG_DEBUG("Creating {} camera objects", cameras.size());

            bool images_have_alpha = false;
            {
                LOG_TIMER_DEBUG("COLMAP detect image alpha");
                images_have_alpha = detect_camera_alpha(cameras, options.cancel_requested);
            }

            if (options.progress) {
                options.progress(60.0f, "Loading point cloud...");
            }

            std::shared_ptr<PointCloud> point_cloud;
            if (options.load_seed_points) {
                throw_if_load_cancel_requested(options, "COLMAP point cloud load cancelled");

                // Load point cloud: points3D.ply > points3D.bin > points3D.txt.
                // Track filtering requires COLMAP sparse records, so prefer .bin/.txt when enabled.
                const bool use_colmap_track_filter = options.min_track_length > 0;
                if (has_points_ply && !use_colmap_track_filter) {
                    LOG_INFO("Loading custom point cloud from points3D.ply");
                    LOG_TIMER_DEBUG("COLMAP load points3D.ply");
                    auto pc_result = load_ply_point_cloud(points_ply, options);
                    if (pc_result) {
                        point_cloud = std::make_shared<PointCloud>(std::move(*pc_result));
                        LOG_INFO("Loaded {} points from points3D.ply", point_cloud->size());
                    } else {
                        if (is_load_cancel_requested(options)) {
                            return std::unexpected(make_error(ErrorCode::CANCELLED, pc_result.error(), points_ply));
                        }
                        LOG_WARN("Failed to load points3D.ply: {}, falling back", pc_result.error());
                    }
                } else if (has_points_ply && use_colmap_track_filter) {
                    if (has_points || has_points_text) {
                        LOG_INFO("Skipping points3D.ply because COLMAP min track length filter is enabled");
                    } else {
                        LOG_WARN("COLMAP min track length filter requested, but only points3D.ply is available; loading unfiltered PLY");
                        LOG_TIMER_DEBUG("COLMAP load points3D.ply");
                        auto pc_result = load_ply_point_cloud(points_ply, options);
                        if (pc_result) {
                            point_cloud = std::make_shared<PointCloud>(std::move(*pc_result));
                            LOG_INFO("Loaded {} points from points3D.ply", point_cloud->size());
                        } else {
                            if (is_load_cancel_requested(options)) {
                                return std::unexpected(make_error(ErrorCode::CANCELLED, pc_result.error(), points_ply));
                            }
                            LOG_WARN("Failed to load points3D.ply: {}, falling back", pc_result.error());
                        }
                    }
                }
                auto finalize_track_filtered_cloud =
                    [&](ColmapPointCloudLoadStats loaded_pc) -> Result<void> {
                    if (loaded_pc.track_filter_applied) {
                        point_cloud = std::make_shared<PointCloud>(std::move(loaded_pc.point_cloud));
                        const std::string message = std::format(
                            "COLMAP min track length filter: min track length {}, total points {}, after filtering {}",
                            options.min_track_length,
                            loaded_pc.total_points,
                            loaded_pc.points_after_filtering);
                        LOG_INFO("{}", message);
                        warnings.push_back(message);
                        return {};
                    }
                    if (loaded_pc.total_points > 0) {
                        if (has_points_ply) {
                            auto ply_result = load_ply_point_cloud(points_ply, options);
                            if (ply_result) {
                                point_cloud = std::make_shared<PointCloud>(std::move(*ply_result));
                            } else if (is_load_cancel_requested(options)) {
                                return std::unexpected(make_error(ErrorCode::CANCELLED, ply_result.error(), points_ply));
                            } else {
                                LOG_WARN("Failed to load points3D.ply after skipping min track length filter: {}",
                                         ply_result.error());
                            }
                        }
                        if (!point_cloud) {
                            point_cloud = std::make_shared<PointCloud>(std::move(loaded_pc.point_cloud));
                        }
                        const std::string message = std::format(
                            "COLMAP min track length filter skipped (points3D contains no track data; min track length {}): keeping all {} points",
                            options.min_track_length,
                            point_cloud->size());
                        LOG_INFO("{}", message);
                        warnings.push_back(message);
                        return {};
                    }
                    point_cloud = std::make_shared<PointCloud>(std::move(loaded_pc.point_cloud));
                    const std::string message = std::format(
                        "COLMAP min track length filter: min track length {}, total points 0, after filtering 0",
                        options.min_track_length);
                    LOG_INFO("{}", message);
                    warnings.push_back(message);
                    return {};
                };

                if (!point_cloud && has_points) {
                    LOG_DEBUG("Loading binary point cloud");
                    LOG_TIMER_DEBUG("COLMAP load binary point cloud");
                    if (use_colmap_track_filter) {
                        auto pc_result = read_colmap_point_cloud_with_stats(
                            path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        if (auto finalized = finalize_track_filtered_cloud(std::move(pc_result->value)); !finalized) {
                            return std::unexpected(finalized.error());
                        }
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    } else {
                        auto pc_result = read_colmap_point_cloud(path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        point_cloud = std::make_shared<PointCloud>(std::move(pc_result->value));
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    }
                    LOG_INFO("Loaded {} points from COLMAP", point_cloud->size());
                } else if (!point_cloud && has_points_text) {
                    LOG_DEBUG("Loading text point cloud");
                    LOG_TIMER_DEBUG("COLMAP load text point cloud");
                    if (use_colmap_track_filter) {
                        auto pc_result = read_colmap_point_cloud_text_with_stats(path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        if (auto finalized = finalize_track_filtered_cloud(std::move(pc_result->value)); !finalized) {
                            return std::unexpected(finalized.error());
                        }
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    } else {
                        auto pc_result = read_colmap_point_cloud_text(path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        point_cloud = std::make_shared<PointCloud>(std::move(pc_result->value));
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    }
                    LOG_INFO("Loaded {} points from COLMAP text file", point_cloud->size());
                } else if (!point_cloud && options.allow_random_seed) {
                    LOG_WARN("No point cloud found - will use random initialization");
                    point_cloud = std::make_shared<PointCloud>();
                }

                if (options.allow_random_seed && point_cloud && point_cloud->size() == 0) {
                    warnings.push_back("No sparse points available - using random initialization");
                }
            }

            // Centralize scene
            std::optional<ImportGeoreference> import_georeference;
            {
                LOG_TIMER_DEBUG("COLMAP centralize scene");
                auto centralization =
                    centralize_scene(cameras, point_cloud, options.centralize, scene_center);
                scene_center = std::move(centralization.scene_center);
                import_georeference = std::move(centralization.georeference);
            }

            if (options.progress) {
                options.progress(100.0f, "COLMAP loading complete");
            }

            auto end_time = std::chrono::high_resolution_clock::now();
            auto load_time = std::chrono::duration_cast<std::chrono::milliseconds>(
                end_time - start_time);

            auto scene_center_cpu = scene_center.cpu();
            const float* sc_ptr = scene_center_cpu.ptr<float>();

            LoadResult result{
                .data = LoadedScene{
                    .cameras = std::move(cameras),
                    .point_cloud = std::move(point_cloud)},
                .scene_center = scene_center,
                .images_have_alpha = images_have_alpha,
                .loader_used = name(),
                .load_time = load_time,
                .warnings = std::move(warnings),
                .georeference = std::move(import_georeference)};

            LOG_DEBUG("  - Scene center: [{:.3f}, {:.3f}, {:.3f}]",
                      sc_ptr[0], sc_ptr[1], sc_ptr[2]);

            return result;

        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), path);
        } catch (const lfs::Exception& e) {
            lfs::Error error = lfs::Error(e.error())
                                   .with_context("load COLMAP dataset", LFS_SOURCE_SITE_CURRENT(),
                                                 lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(path)));
            lfs::core::ErrorReporter::get().report(error, lfs::core::ReportChannel::OwnerLog);
            return std::unexpected(from_lfs_error(error));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to load COLMAP dataset: {}", e.what()), path);
        }
    }

    bool ColmapLoader::canLoad(const std::filesystem::path& path) const {
        if (!safe_exists(path) || !safe_is_directory(path)) {
            return false;
        }

        auto search_paths = get_colmap_search_paths(path);

        // Check for COLMAP files in any location
        const std::vector<std::string> colmap_files = {
            "cameras.bin", "cameras.txt",
            "images.bin", "images.txt"};

        for (const auto& filename : colmap_files) {
            if (!find_file_in_paths(search_paths, filename).empty()) {
                return true;
            }
        }

        return false;
    }

    std::string ColmapLoader::name() const {
        return "COLMAP";
    }

    std::vector<std::string> ColmapLoader::supportedExtensions() const {
        return {}; // Directory-based, no file extensions
    }

    int ColmapLoader::priority() const {
        return 5; // Medium priority
    }

} // namespace lfs::io
