/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/error.hpp"
#include "io/filesystem_utils.hpp"
#include "io/formats/colmap.hpp"
#include "io/loader.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <format>
#include <glm/glm.hpp>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string_view>
#include <tuple>
#include <vector>

namespace lfs::io {

    // Collected from admission probes. Source/image sizes do not depend on
    // training resize settings; COLMAP merges its per-camera records serially.
    struct PriorResolutionSummary {
        std::map<std::array<int, 4>, std::array<size_t, 2>> counts;

        void add(const std::array<int, 4>& sizes, const bool normal) {
            if (sizes[0] > 0 && (sizes[0] != sizes[2] || sizes[1] != sizes[3]))
                ++counts[sizes][normal ? 1 : 0];
        }

        void log() const {
            std::string summary;
            for (const auto& [sizes, count] : counts) {
                if (!summary.empty())
                    summary += "; ";
                summary += std::format("{} depth maps / {} normal maps are {}x{} while the images are {}x{}; resampled to the training size",
                                       count[0], count[1], sizes[0], sizes[1], sizes[2], sizes[3]);
            }
            if (!summary.empty())
                LOG_INFO("{}", summary);
        }
    };

    inline bool detect_camera_alpha(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                    const CancelCallback& cancel_requested = nullptr) {
        bool images_have_alpha = false;
        size_t alpha_count = 0;
        for (size_t i = 0; i < cameras.size(); ++i) {
            if (cancel_requested && (i % 64) == 0 && cancel_requested()) {
                throw LoadCancelledError("Image alpha probe cancelled");
            }

            const auto& cam = cameras[i];
            if (!cam->has_image())
                continue;
            auto ext = lfs::core::path_to_utf8(cam->image_path().extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg")
                continue;
            try {
                auto [w, h, c] = lfs::core::get_image_info(cam->image_path());
                if (c == 4) {
                    cam->set_has_alpha(true);
                    images_have_alpha = true;
                    ++alpha_count;
                }
            } catch (const std::exception& e) {
                LOG_DEBUG("Failed to probe alpha for '{}': {}", cam->image_name(), e.what());
            }
        }
        if (alpha_count > 0) {
            LOG_INFO("Alpha channel detected in {}/{} images", alpha_count, cameras.size());
        }
        return images_have_alpha;
    }

    // Centralizes the scene in-place based on the given mode.
    // Shifts both cameras and point cloud by the computed center.
    struct CentralizationResult {
        lfs::core::Tensor scene_center;
        std::optional<ImportGeoreference> georeference;
    };

    inline glm::dvec3 geometric_median_f64(
        const std::span<const glm::dvec3> points) {
        if (points.empty()) {
            return {};
        }
        if (points.size() == 1) {
            return points.front();
        }
        if (points.size() == 2) {
            return (points[0] + points[1]) * 0.5;
        }
        glm::dvec3 estimate{};
        for (const auto& point : points) {
            estimate += point;
        }
        estimate /= static_cast<double>(points.size());
        constexpr double EPSILON = 1e-12;
        constexpr double TOLERANCE = 1e-9;
        for (int iteration = 0; iteration < 100;
             ++iteration) {
            glm::dvec3 weighted{};
            double weights = 0.0;
            for (const auto& point : points) {
                const double distance =
                    glm::length(estimate - point);
                if (distance < EPSILON) {
                    continue;
                }
                const double weight = 1.0 / distance;
                weighted += point * weight;
                weights += weight;
            }
            if (weights < EPSILON) {
                break;
            }
            const glm::dvec3 next = weighted / weights;
            if (glm::length(next - estimate) < TOLERANCE) {
                estimate = next;
                break;
            }
            estimate = next;
        }
        return estimate;
    }

    // The recorded origin is the removed offset: world = local + world_origin.
    inline CentralizationResult centralize_scene(
        std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        std::shared_ptr<lfs::core::PointCloud>& point_cloud,
        CentralizeDataset mode,
        lfs::core::Tensor initial_scene_center) {

        lfs::core::Tensor center;

        auto build_pts = [&]() {
            const auto& src_means = point_cloud->means;
            const int64_t N = static_cast<int64_t>(src_means.shape()[0]);
            constexpr int64_t MAX_SAMPLES = 50000;
            std::vector<glm::dvec3> pts;
            if (N <= MAX_SAMPLES) {
                const auto positions =
                    (src_means.device() == lfs::core::Device::CPU ? src_means : src_means.cpu()).contiguous();
                const float* const p = positions.ptr<float>();
                pts.resize(static_cast<size_t>(N));
                for (int64_t i = 0; i < N; ++i) {
                    pts[static_cast<size_t>(i)] = {
                        static_cast<double>(p[static_cast<size_t>(i) * 3 + 0]),
                        static_cast<double>(p[static_cast<size_t>(i) * 3 + 1]),
                        static_cast<double>(p[static_cast<size_t>(i) * 3 + 2])};
                }
            } else {
                std::vector<int> sample_indices(MAX_SAMPLES);
                std::mt19937 rng(33550336);
                std::uniform_int_distribution<int64_t> dist(0, N - 1);
                for (int64_t i = 0; i < MAX_SAMPLES; ++i)
                    sample_indices[static_cast<size_t>(i)] = static_cast<int>(dist(rng));

                pts.resize(MAX_SAMPLES);
                if (src_means.device() == lfs::core::Device::CPU && src_means.is_contiguous()) {
                    const float* const p = src_means.ptr<float>();
                    for (int64_t i = 0; i < MAX_SAMPLES; ++i) {
                        const size_t idx = static_cast<size_t>(sample_indices[static_cast<size_t>(i)]);
                        pts[static_cast<size_t>(i)] = {
                            static_cast<double>(p[idx * 3 + 0]),
                            static_cast<double>(p[idx * 3 + 1]),
                            static_cast<double>(p[idx * 3 + 2])};
                    }
                } else {
                    const auto idx_t = lfs::core::Tensor::from_vector(
                        sample_indices, {static_cast<size_t>(MAX_SAMPLES)}, src_means.device());
                    const auto sampled = src_means.index_select(0, idx_t).cpu().contiguous();
                    const float* const p = sampled.ptr<float>();
                    for (int64_t i = 0; i < MAX_SAMPLES; ++i) {
                        pts[static_cast<size_t>(i)] = {
                            static_cast<double>(p[static_cast<size_t>(i) * 3 + 0]),
                            static_cast<double>(p[static_cast<size_t>(i) * 3 + 1]),
                            static_cast<double>(p[static_cast<size_t>(i) * 3 + 2])};
                    }
                }
            }
            return pts;
        };

        auto build_camera_pts = [&]() {
            std::vector<glm::dvec3> pts;
            pts.reserve(cameras.size());
            for (const auto& cam : cameras) {
                auto pos = cam->cam_position().cpu();
                const float* p = pos.ptr<float>();
                pts.push_back({static_cast<double>(p[0]),
                               static_cast<double>(p[1]),
                               static_cast<double>(p[2])});
            }
            return pts;
        };

        std::optional<std::array<double, 3>>
            removed_origin;
        switch (mode) {
        case CentralizeDataset::ByPointCloud:
            if (point_cloud && point_cloud->size() > 0) {
                auto pts = build_pts();
                const auto med = geometric_median_f64(pts);
                removed_origin =
                    std::array{med.x, med.y, med.z};
                std::vector<float> center_data = {
                    static_cast<float>(med.x),
                    static_cast<float>(med.y),
                    static_cast<float>(med.z)};
                center = lfs::core::Tensor::from_vector(center_data, {3}, lfs::core::Device::CPU);
                LOG_INFO("Centralizing by point cloud (geometric median): center=[{:.3f}, {:.3f}, {:.3f}]",
                         med.x, med.y, med.z);
            }
            break;
        case CentralizeDataset::ByCameras:
            if (!cameras.empty()) {
                auto cam_pts = build_camera_pts();
                const auto med =
                    geometric_median_f64(cam_pts);
                removed_origin =
                    std::array{med.x, med.y, med.z};
                std::vector<float> center_data = {
                    static_cast<float>(med.x),
                    static_cast<float>(med.y),
                    static_cast<float>(med.z)};
                center = lfs::core::Tensor::from_vector(center_data, {3}, lfs::core::Device::CPU);
                LOG_INFO("Centralizing by cameras (geometric median): center=[{:.3f}, {:.3f}, {:.3f}]",
                         med.x, med.y, med.z);
            }
            break;
        default:
            break;
        }

        if (center.is_valid()) {
            if (point_cloud && point_cloud->size() > 0 && point_cloud->means.is_valid()) {
                auto center_dev = center.device() == point_cloud->means.device()
                                      ? center
                                      : center.to(point_cloud->means.device());
                point_cloud->means = point_cloud->means - center_dev;
            }

            auto neg_center = center.neg();
            for (auto& cam : cameras)
                cam->translate(neg_center);

            assert(removed_origin);
            return CentralizationResult{
                .scene_center =
                    lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
                .georeference =
                    ImportGeoreference{
                        .crs = std::nullopt,
                        .world_origin = *removed_origin,
                        .world_unit_scale = 1.0,
                        .world_origin_provenance =
                            mode == CentralizeDataset::ByPointCloud
                                ? ImportWorldOriginProvenance::
                                      CentralizeByPointCloud
                                : ImportWorldOriginProvenance::
                                      CentralizeByCameras,
                    },
            };
        }

        return CentralizationResult{
            .scene_center = std::move(initial_scene_center),
            .georeference = std::nullopt,
        };
    }

    // Build Camera objects from parsed CameraData, associating and validating optional
    // mask, depth, and normal sidecars relative to base_path.
    inline Result<std::vector<std::shared_ptr<lfs::core::Camera>>> build_cameras_with_sidecars(
        const std::vector<CameraData>& camera_infos,
        const std::filesystem::path& requested_base_path,
        const LoadOptions& options,
        const bool preserve_camera_id,
        const std::string_view cancel_label) {

        const std::filesystem::path base_path =
            requested_base_path.empty() ? std::filesystem::path(".") : requested_base_path;

        const auto has_sidecar_directory = [&base_path](const std::span<const char* const> folders) {
            return std::ranges::any_of(folders, [&base_path](const char* folder) {
                return safe_is_directory(base_path / folder);
            });
        };
        if (!options.load_depths && has_sidecar_directory(DEPTH_SEARCH_FOLDERS))
            LOG_INFO("depth maps present but unused (depth loss disabled)");
        if (!options.load_normals && has_sidecar_directory(NORMAL_SEARCH_FOLDERS))
            LOG_INFO("normal maps present but unused (normal loss disabled)");
        if (!options.load_masks && has_sidecar_directory(MASK_SEARCH_FOLDERS))
            LOG_INFO("mask maps present but unused (mask usage disabled)");

        const auto absolute_base_path = normalize_absolute_dir_path(base_path);
        std::optional<MaskDirCache> mask_cache;
        DepthDirCache depth_cache(base_path, options.cancel_requested);
        NormalDirCache normal_cache(base_path, options.cancel_requested);

        PriorResolutionSummary prior_resolutions;
        std::vector<std::shared_ptr<lfs::core::Camera>> cameras;
        cameras.reserve(camera_infos.size());
        using CalibrationKey = std::tuple<float, float, float, float, int, int,
                                          lfs::core::CameraModelType, std::vector<float>, std::vector<float>>;
        std::map<CalibrationKey, std::optional<lfs::core::UndistortParams>> preview_lenses;
        const auto coefficients = [](const lfs::core::Tensor& tensor) {
            std::vector<float> result;
            if (tensor.is_valid() && tensor.numel() != 0) {
                const auto data = tensor.cpu().contiguous();
                const auto* values = data.ptr<float>();
                result.assign(values, values + data.numel());
            }
            return result;
        };

        for (size_t i = 0; i < camera_infos.size(); ++i) {
            if ((i % 64) == 0)
                throw_if_load_cancel_requested(options, cancel_label);
            const auto& info = camera_infos[i];

            std::filesystem::path mask_path = info._mask_path;
            if (!mask_path.empty()) {
                // Explicit metadata is authoritative; never substitute a guessed sidecar if missing.
                if (info._has_image && options.load_masks && !safe_is_regular_file(mask_path)) {
                    return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                      std::format("Explicit mask_path for image '{}' does not reference a regular file",
                                                  lfs::core::path_to_utf8(info._image_path)),
                                      mask_path);
                }
            } else {
                if (!mask_cache)
                    mask_cache.emplace(base_path, options.cancel_requested);
                const auto lookup_name = dataset_mask_lookup_name(
                    info._image_path, info._image_name, absolute_base_path);
                if (auto mask_lookup = mask_cache->lookup(lookup_name); mask_lookup.found()) {
                    mask_path = std::move(mask_lookup.path);
                } else if (mask_lookup.ambiguous()) {
                    if (options.load_masks) {
                        return make_error(
                            ErrorCode::INVALID_DATASET,
                            std::format("Mask for image '{}' is ambiguous across the dataset mask folders. "
                                        "Keep masks in the same relative subdirectories as the images or rename them uniquely.",
                                        lookup_name),
                            base_path);
                    }
                    LOG_WARN("Mask for image '{}' is ambiguous; skipping sidecar because mask usage is disabled",
                             lookup_name);
                }
            }

            std::filesystem::path depth_path;
            if (auto depth_lookup = lookup_sidecar_normalized(
                    depth_cache, info._image_path, info._image_name, absolute_base_path);
                depth_lookup.found()) {
                depth_path = std::move(depth_lookup.path);
            } else if (depth_lookup.ambiguous()) {
                if (options.load_depths) {
                    return make_error(
                        ErrorCode::INVALID_DATASET,
                        std::format("Depth map for image '{}' is ambiguous across the dataset depth folders. "
                                    "Keep depth maps in the same relative subdirectories as the images or rename them uniquely.",
                                    info._image_name),
                        base_path);
                }
                LOG_WARN("Depth map for image '{}' is ambiguous; skipping sidecar because depth usage is disabled",
                         info._image_name);
            }

            std::filesystem::path normal_path;
            if (auto normal_lookup = lookup_sidecar_normalized(
                    normal_cache, info._image_path, info._image_name, absolute_base_path);
                normal_lookup.found()) {
                normal_path = std::move(normal_lookup.path);
            } else if (normal_lookup.ambiguous()) {
                if (options.load_normals) {
                    return make_error(
                        ErrorCode::INVALID_DATASET,
                        std::format("Normal map for image '{}' is ambiguous across the dataset normal folders. "
                                    "Keep normal maps in the same relative subdirectories as the images or rename them uniquely.",
                                    info._image_name),
                        base_path);
                }
                LOG_WARN("Normal map for image '{}' is ambiguous; skipping sidecar because normal usage is disabled",
                         info._image_name);
            }

            std::optional<std::tuple<int, int, int>> image_info;
            const auto probe_image = [&](const std::filesystem::path& file_path)
                -> Result<std::tuple<int, int, int>> {
                try {
                    return lfs::core::get_image_info(file_path);
                } catch (const std::exception& e) {
                    return make_error(ErrorCode::CORRUPTED_DATA,
                                      std::format("Failed to inspect image '{}': {}",
                                                  lfs::core::path_to_utf8(file_path.filename()), e.what()),
                                      file_path);
                }
            };
            const auto get_image_info_cached = [&]() -> Result<std::tuple<int, int, int>> {
                if (!image_info.has_value()) {
                    auto probed = probe_image(info._image_path);
                    if (!probed)
                        return std::unexpected(probed.error());
                    image_info = *probed;
                }
                return *image_info;
            };

            lfs::core::Camera::PriorSize depth_size;
            lfs::core::Camera::PriorSize normal_size;

            if (info._has_image && options.load_masks && !mask_path.empty()) {
                auto img_res = get_image_info_cached();
                if (!img_res)
                    return std::unexpected(img_res.error());
                auto mask_res = probe_image(mask_path);
                if (!mask_res)
                    return std::unexpected(mask_res.error());
                const auto [img_w, img_h, img_c] = *img_res;
                const auto [mask_w, mask_h, mask_c] = *mask_res;
                if (img_w != mask_w || img_h != mask_h) {
                    return make_error(ErrorCode::MASK_SIZE_MISMATCH,
                                      std::format("Mask '{}' is {}x{} but image '{}' is {}x{}",
                                                  lfs::core::path_to_utf8(mask_path.filename()), mask_w, mask_h,
                                                  info._image_name, img_w, img_h),
                                      mask_path);
                }
            }
            if (info._has_image && options.load_depths && !depth_path.empty()) {
                auto img_res = get_image_info_cached();
                if (!img_res)
                    return std::unexpected(img_res.error());
                const auto [img_w, img_h, img_c] = *img_res;
                auto depth_res = probe_image(depth_path);
                if (!depth_res) {
                    if (!options.depth_auto_generate)
                        return std::unexpected(depth_res.error());
                    LOG_WARN("Unreadable depth map '{}'; ignoring it so auto-generate can overwrite that file",
                             lfs::core::path_to_utf8(depth_path.filename()));
                    depth_path.clear();
                } else {
                    const auto [depth_w, depth_h, depth_c] = *depth_res;
                    if (depth_c != 1 || !sidecar_dimensions_match_contract(depth_w, depth_h, img_w, img_h)) {
                        if (!options.depth_auto_generate) {
                            return make_error(
                                ErrorCode::DEPTH_SIZE_MISMATCH,
                                std::format("Depth map '{}' is {}x{} but image '{}' is {}x{}; expected a 1-channel map with aspect ratio within 1%",
                                            lfs::core::path_to_utf8(depth_path.filename()), depth_w, depth_h,
                                            info._image_name, img_w, img_h),
                                depth_path);
                        }
                        LOG_WARN("Depth map '{}' is {}x{} but image '{}' is {}x{}; "
                                 "ignoring it so auto-generate can overwrite that file",
                                 lfs::core::path_to_utf8(depth_path.filename()), depth_w, depth_h,
                                 info._image_name, img_w, img_h);
                        depth_path.clear();
                    } else {
                        prior_resolutions.add({depth_w, depth_h, img_w, img_h}, false);
                        depth_size = {depth_w, depth_h};
                    }
                }
            }
            if (info._has_image && options.load_normals && !normal_path.empty()) {
                auto img_res = get_image_info_cached();
                if (!img_res)
                    return std::unexpected(img_res.error());
                const auto [img_w, img_h, img_c] = *img_res;
                auto normal_res = probe_image(normal_path);
                if (!normal_res) {
                    if (!options.normal_auto_generate)
                        return std::unexpected(normal_res.error());
                    LOG_WARN("Unreadable normal map '{}'; ignoring it so auto-generate can overwrite that file",
                             lfs::core::path_to_utf8(normal_path.filename()));
                    normal_path.clear();
                } else {
                    const auto [normal_w, normal_h, normal_c] = *normal_res;
                    if (normal_c != 3 || !sidecar_dimensions_match_contract(normal_w, normal_h, img_w, img_h)) {
                        if (!options.normal_auto_generate) {
                            return make_error(
                                ErrorCode::NORMAL_SIZE_MISMATCH,
                                std::format("Normal map '{}' is {}x{} but image '{}' is {}x{}; expected a 3-channel map with aspect ratio within 1%",
                                            lfs::core::path_to_utf8(normal_path.filename()), normal_w, normal_h,
                                            info._image_name, img_w, img_h),
                                normal_path);
                        }
                        LOG_WARN("Normal map '{}' is {}x{} but image '{}' is {}x{}; "
                                 "ignoring it so auto-generate can overwrite that file",
                                 lfs::core::path_to_utf8(normal_path.filename()), normal_w, normal_h,
                                 info._image_name, img_w, img_h);
                        normal_path.clear();
                    } else {
                        prior_resolutions.add({normal_w, normal_h, img_w, img_h}, true);
                        normal_size = {normal_w, normal_h};
                    }
                }
            }

            auto cam = std::make_shared<lfs::core::Camera>(
                info._R,
                info._T,
                info._focal_x,
                info._focal_y,
                info._center_x,
                info._center_y,
                info._radial_distortion,
                info._tangential_distortion,
                info._camera_model_type,
                info._image_name,
                info._image_path,
                mask_path,
                info._width,
                info._height,
                static_cast<int>(i),
                preserve_camera_id ? static_cast<int>(info._camera_ID) : 0,
                depth_path,
                normal_path);
            if (cam->has_distortion()) {
                // Transforms permits per-frame overrides, so camera IDs alone
                // cannot identify the lens used by the photo and GT renderer.
                const auto [lens, inserted] = preview_lenses.try_emplace(CalibrationKey{
                    info._focal_x, info._focal_y, info._center_x, info._center_y,
                    info._width, info._height, info._camera_model_type,
                    coefficients(info._radial_distortion), coefficients(info._tangential_distortion)});
                if (inserted) {
                    try {
                        cam->precompute_undistortion();
                        lens->second = cam->undistort_params();
                        if (lens->second->crop_solve_failed)
                            LOG_WARN("Preview rectification could not determine a crop for '{}'", info._image_name);
                    } catch (const std::invalid_argument& error) {
                        LOG_WARN("Preview rectification unavailable for '{}': {}", info._image_name, error.what());
                    } catch (const std::runtime_error& error) {
                        LOG_WARN("Preview rectification failed for '{}': {}", info._image_name, error.what());
                    }
                } else if (lens->second) {
                    cam->adopt_undistortion(*lens->second);
                }
            }
            cam->set_prior_sizes(depth_size, normal_size);
            cam->set_has_image(info._has_image);
            cameras.push_back(std::move(cam));
        }

        prior_resolutions.log();
        if (!options.camera_masks.empty()) {
            if (auto applied = apply_camera_masks_to_cameras(
                    cameras, options.camera_masks, absolute_base_path, {}, options.load_masks);
                !applied) {
                return std::unexpected(applied.error());
            }
        }
        return cameras;
    }

} // namespace lfs::io
