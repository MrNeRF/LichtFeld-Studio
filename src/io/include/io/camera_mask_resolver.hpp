/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "io/error.hpp"
#include "io/filesystem_utils.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::io {

    // Top-level camera subfolder of a dataset-relative lookup name (e.g. "cam0/0001.jpg" -> "cam0"),
    // or empty when the image sits directly under the images root.
    [[nodiscard]] inline std::string camera_folder_of_lookup_name(const std::string_view lookup_name) {
        const auto pos = lookup_name.find_first_of("/\\");
        if (pos == std::string_view::npos)
            return {};
        return std::string(lookup_name.substr(0, pos));
    }

    struct CameraMaskLayoutEntry {
        std::string lookup_name;
        int camera_id = 0;
        std::filesystem::path image_path;
    };

    namespace detail {
        struct ProbedCameraMask {
            int width = 0;
            int height = 0;
        };

        [[nodiscard]] inline Result<std::vector<ProbedCameraMask>> probe_camera_mask_specs(
            const std::span<const lfs::core::param::CameraMaskSpec> camera_masks) {
            std::vector<ProbedCameraMask> probed(camera_masks.size());
            std::unordered_map<std::string, ProbedCameraMask> by_path;
            for (size_t i = 0; i < camera_masks.size(); ++i) {
                const auto& cm = camera_masks[i];
                const std::string key = lfs::core::path_to_utf8(cm.file.lexically_normal());
                if (const auto it = by_path.find(key); it != by_path.end()) {
                    probed[i] = it->second;
                    continue;
                }
                if (!safe_exists(cm.file)) {
                    return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                      std::format("Camera mask file does not exist: '{}'",
                                                  lfs::core::path_to_utf8(cm.file)),
                                      cm.file);
                }
                if (!safe_is_regular_file(cm.file)) {
                    return make_error(ErrorCode::INVALID_DATASET,
                                      std::format("Camera mask path is not a regular file: '{}'",
                                                  lfs::core::path_to_utf8(cm.file)),
                                      cm.file);
                }
                try {
                    const auto [w, h, c] = lfs::core::get_image_info(cm.file);
                    if (w < 1 || h < 1 || c < 1) {
                        return make_error(ErrorCode::INVALID_DATASET,
                                          std::format("Camera mask file is not a readable image: '{}'",
                                                      lfs::core::path_to_utf8(cm.file)),
                                          cm.file);
                    }
                    const ProbedCameraMask info{.width = w, .height = h};
                    by_path.emplace(key, info);
                    probed[i] = info;
                } catch (const std::exception& e) {
                    return make_error(ErrorCode::INVALID_DATASET,
                                      std::format("Camera mask file '{}' could not be read: {}",
                                                  lfs::core::path_to_utf8(cm.file), e.what()),
                                      cm.file);
                }
            }
            return probed;
        }

        [[nodiscard]] inline Result<bool> validate_camera_mask_selectors(
            const std::span<const lfs::core::param::CameraMaskSpec> camera_masks,
            const std::set<std::string>& present_folders,
            const std::set<std::string>& present_camera_ids,
            const std::filesystem::path& base_path) {
            const bool use_folders = !present_folders.empty();
            const auto& valid_keys = use_folders ? present_folders : present_camera_ids;
            for (const auto& cm : camera_masks) {
                if (cm.camera.empty() || valid_keys.contains(cm.camera))
                    continue;
                std::string available;
                for (const auto& name : valid_keys) {
                    if (!available.empty())
                        available += ", ";
                    available += name;
                }
                if (available.empty()) {
                    return make_error(
                        ErrorCode::INVALID_DATASET,
                        std::format("Camera mask '{}' targets camera '{}', but the dataset has no camera subfolders; "
                                    "omit the CAMERA: prefix to apply it to all images",
                                    lfs::core::path_to_utf8(cm.file.filename()), cm.camera),
                        base_path);
                }
                return make_error(
                    ErrorCode::INVALID_DATASET,
                    std::format("Camera mask '{}' targets camera '{}', which was not found in dataset "
                                "(available {}: {})",
                                lfs::core::path_to_utf8(cm.file.filename()), cm.camera,
                                use_folders ? "camera folders" : "camera IDs", available),
                    base_path);
            }
            return use_folders;
        }
    } // namespace detail

    [[nodiscard]] inline Result<void> validate_camera_masks_for_layout(
        const std::span<const CameraMaskLayoutEntry> entries,
        const std::span<const lfs::core::param::CameraMaskSpec> camera_masks,
        const std::filesystem::path& base_path,
        const bool check_dimensions = false) {
        if (camera_masks.empty())
            return {};
        auto probed_res = detail::probe_camera_mask_specs(camera_masks);
        if (!probed_res)
            return std::unexpected(probed_res.error());
        const auto& probed = *probed_res;
        if (entries.empty())
            return {};

        std::vector<std::string> folders(entries.size());
        std::set<std::string> present_folders;
        std::set<std::string> present_camera_ids;
        for (size_t i = 0; i < entries.size(); ++i) {
            folders[i] = camera_folder_of_lookup_name(entries[i].lookup_name);
            if (!folders[i].empty())
                present_folders.insert(folders[i]);
            if (entries[i].camera_id >= 0)
                present_camera_ids.insert(std::to_string(entries[i].camera_id));
        }
        const auto use_folders_res = detail::validate_camera_mask_selectors(
            camera_masks, present_folders, present_camera_ids, base_path);
        if (!use_folders_res)
            return std::unexpected(use_folders_res.error());
        if (!check_dimensions)
            return {};

        const bool use_folders = *use_folders_res;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& entry = entries[i];
            if (entry.image_path.empty() || !safe_is_regular_file(entry.image_path))
                continue;
            const std::string cam_key = use_folders ? folders[i] : std::to_string(entry.camera_id);
            std::vector<size_t> matched;
            for (size_t m = 0; m < camera_masks.size(); ++m) {
                if (!camera_masks[m].camera.empty() && camera_masks[m].camera != cam_key)
                    continue;
                matched.push_back(m);
            }
            if (matched.empty())
                continue;
            try {
                const auto [img_w, img_h, img_c] = lfs::core::get_image_info(entry.image_path);
                (void)img_c;
                for (const size_t m : matched) {
                    const auto& cm = camera_masks[m];
                    if (img_w != probed[m].width || img_h != probed[m].height) {
                        return make_error(
                            ErrorCode::MASK_SIZE_MISMATCH,
                            std::format("Camera mask '{}' is {}x{} but image '{}' is {}x{}",
                                        lfs::core::path_to_utf8(cm.file.filename()),
                                        probed[m].width, probed[m].height,
                                        entry.lookup_name, img_w, img_h),
                            cm.file);
                    }
                }
            } catch (const std::exception& e) {
                return make_error(ErrorCode::INVALID_DATASET,
                                  std::format("Failed to read image header for '{}': {}",
                                              entry.lookup_name, e.what()),
                                  entry.image_path);
            }
        }
        return {};
    }

    // Validates and attaches static per-camera masks additively onto loaded cameras.
    // Returns the number of cameras that received at least one camera mask.
    [[nodiscard]] inline Result<size_t> apply_camera_masks_to_cameras(
        const std::span<const std::shared_ptr<lfs::core::Camera>> cameras,
        const std::span<const lfs::core::param::CameraMaskSpec> camera_masks,
        const std::filesystem::path& norm_dataset_root,
        const std::filesystem::path& norm_images_dir = {},
        const bool check_dimensions = true) {
        if (camera_masks.empty())
            return size_t{0};

        auto probed_res = detail::probe_camera_mask_specs(camera_masks);
        if (!probed_res)
            return std::unexpected(probed_res.error());
        const auto& probed = *probed_res;

        if (cameras.empty())
            return size_t{0};

        std::vector<std::string> folders(cameras.size());
        std::set<std::string> present_folders;
        std::set<std::string> present_camera_ids;
        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& cam = cameras[i];
            if (!cam)
                continue;
            const auto lookup = dataset_mask_lookup_name(
                cam->image_path(), cam->image_name(), norm_dataset_root, norm_images_dir);
            folders[i] = camera_folder_of_lookup_name(lookup);
            if (!folders[i].empty())
                present_folders.insert(folders[i]);
            if (cam->camera_id() >= 0)
                present_camera_ids.insert(std::to_string(cam->camera_id()));
        }

        const auto use_folders_res = detail::validate_camera_mask_selectors(
            camera_masks, present_folders, present_camera_ids, norm_dataset_root);
        if (!use_folders_res)
            return std::unexpected(use_folders_res.error());
        const bool use_folders = *use_folders_res;

        // First validate all dimensions before mutating any camera so errors stay atomic.
        struct PlannedAttachment {
            size_t camera_index = 0;
            std::vector<std::filesystem::path> new_paths;
        };
        std::vector<PlannedAttachment> plan;
        plan.reserve(cameras.size());

        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& cam = cameras[i];
            if (!cam)
                continue;
            const std::string cam_key = use_folders ? folders[i] : std::to_string(cam->camera_id());

            std::vector<size_t> matched_indices;
            for (size_t m = 0; m < camera_masks.size(); ++m) {
                const auto& cm = camera_masks[m];
                if (!cm.camera.empty() && cm.camera != cam_key)
                    continue;
                const bool dup_in_match = std::ranges::any_of(matched_indices, [&](const size_t prev) {
                    return paths_equivalent_or_lexically_equal(camera_masks[prev].file, cm.file);
                });
                if (!dup_in_match)
                    matched_indices.push_back(m);
            }
            if (matched_indices.empty())
                continue;

            if (check_dimensions && cam->has_image() && !cam->image_path().empty() &&
                safe_is_regular_file(cam->image_path())) {
                try {
                    const auto [img_w, img_h, img_c] = lfs::core::get_image_info(cam->image_path());
                    (void)img_c;
                    for (const size_t m : matched_indices) {
                        const auto& cm = camera_masks[m];
                        if (img_w != probed[m].width || img_h != probed[m].height) {
                            return make_error(
                                ErrorCode::MASK_SIZE_MISMATCH,
                                std::format("Camera mask '{}' is {}x{} but image '{}' is {}x{}",
                                            lfs::core::path_to_utf8(cm.file.filename()),
                                            probed[m].width, probed[m].height,
                                            cam->image_name(), img_w, img_h),
                                cm.file);
                        }
                    }
                } catch (const std::exception& e) {
                    return make_error(ErrorCode::INVALID_DATASET,
                                      std::format("Failed to read image header for '{}': {}",
                                                  cam->image_name(), e.what()),
                                      cam->image_path());
                }
            }

            // Deduplicate static specifications only against existing static bindings so
            // replacing the primary mask (e.g. with an in-memory mask) preserves static ownership.
            const auto existing_extras = cam->extra_mask_paths();
            std::vector<std::filesystem::path> new_paths;
            for (const size_t m : matched_indices) {
                const auto& candidate = camera_masks[m].file;
                const bool already_present = std::ranges::any_of(existing_extras, [&](const auto& p) {
                    return paths_equivalent_or_lexically_equal(p, candidate);
                });
                if (!already_present)
                    new_paths.push_back(candidate);
            }
            if (!new_paths.empty()) {
                plan.push_back(PlannedAttachment{
                    .camera_index = i,
                    .new_paths = std::move(new_paths),
                });
            }
        }

        // Keep static camera masks structurally separate in extra_mask_paths so
        // later per-frame sidecar discovery or in-memory masks remain strictly additive.
        for (auto& item : plan) {
            const auto& cam = cameras[item.camera_index];
            auto extras = cam->extra_mask_paths();
            extras.insert(extras.end(),
                          std::make_move_iterator(item.new_paths.begin()),
                          std::make_move_iterator(item.new_paths.end()));
            cam->set_extra_mask_paths(std::move(extras));
        }
        return plan.size();
    }

} // namespace lfs::io
