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
        struct ResolvedCameraKeys {
            std::vector<std::string> folders;
            std::set<std::string> present_folders;
            std::set<std::string> present_camera_ids;
            bool use_folders = false;

            [[nodiscard]] std::string key_for(const size_t i, const lfs::core::Camera& cam) const {
                return use_folders ? folders[i] : std::to_string(cam.camera_id());
            }
            // The selectors a mask may name in this dataset.
            [[nodiscard]] const std::set<std::string>& valid_keys() const {
                return use_folders ? present_folders : present_camera_ids;
            }
        };

        [[nodiscard]] inline ResolvedCameraKeys resolve_camera_keys(
            const std::span<const std::shared_ptr<lfs::core::Camera>> cameras,
            const std::filesystem::path& norm_dataset_root,
            const std::filesystem::path& norm_images_dir) {
            ResolvedCameraKeys out;
            out.folders.resize(cameras.size());
            for (size_t i = 0; i < cameras.size(); ++i) {
                const auto& cam = cameras[i];
                if (!cam)
                    continue;
                const auto lookup = dataset_mask_lookup_name(
                    cam->image_path(), cam->image_name(), norm_dataset_root, norm_images_dir);
                out.folders[i] = camera_folder_of_lookup_name(lookup);
                if (!out.folders[i].empty())
                    out.present_folders.insert(out.folders[i]);
                if (cam->camera_id() >= 0)
                    out.present_camera_ids.insert(std::to_string(cam->camera_id()));
            }
            out.use_folders = !out.present_folders.empty();
            return out;
        }
        [[nodiscard]] inline Result<std::pair<int, int>> resolve_camera_image_dimensions(
            const lfs::core::Camera& cam,
            const bool allow_disk_probe) {
            const auto src = cam.source_state();
            if (src.source_image_width > 0 && src.source_image_height > 0)
                return std::pair{src.source_image_width, src.source_image_height};
            if (allow_disk_probe && src.has_image && !src.image_path.empty() &&
                safe_is_regular_file(src.image_path)) {
                try {
                    const auto [w, h, c] = lfs::core::get_image_info(src.image_path);
                    (void)c;
                    if (w > 0 && h > 0)
                        return std::pair{w, h};
                } catch (const std::exception& e) {
                    return make_error(ErrorCode::INVALID_DATASET,
                                      std::format("Failed to read image header for '{}': {}",
                                                  cam.image_name(), e.what()),
                                      src.image_path);
                }
            }
            const int fallback_w = src.camera_width > 0 ? src.camera_width : cam.image_width();
            const int fallback_h = src.camera_height > 0 ? src.camera_height : cam.image_height();
            return std::pair{fallback_w, fallback_h};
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

    // A dataset keeps static per-camera masks in camera_masks/. The JSON array camera_masks.json
    // lists them as {"camera": "<selector>", "file": "<name>"}.
    inline constexpr std::string_view CAMERA_MASKS_FOLDER = "camera_masks";
    inline constexpr std::string_view CAMERA_MASKS_MANIFEST = "camera_masks.json";

    [[nodiscard]] Result<void> write_camera_masks_manifest(
        const std::filesystem::path& camera_masks_dir,
        std::span<const lfs::core::param::CameraMaskSpec> camera_masks);

    // Finds the masks in `dataset_root`/camera_masks: those the manifest lists or, without
    // one, those named lens<N>.png or camera_<id>.png. A mask that is unreadable, names no
    // camera in `entries` or differs in size from that camera's images is left out.
    [[nodiscard]] std::vector<lfs::core::param::CameraMaskSpec> discover_dataset_camera_masks(
        const std::filesystem::path& dataset_root,
        std::span<const CameraMaskLayoutEntry> entries);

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

        const auto keys = detail::resolve_camera_keys(cameras, norm_dataset_root, norm_images_dir);
        const auto use_folders_res = detail::validate_camera_mask_selectors(
            camera_masks, keys.present_folders, keys.present_camera_ids, norm_dataset_root);
        if (!use_folders_res)
            return std::unexpected(use_folders_res.error());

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
            const std::string cam_key = keys.key_for(i, *cam);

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

    struct DatasetCameraGroup {
        std::string key;
        int width = 0;
        int height = 0;
        size_t image_count = 0;
        size_t total_image_count = 0;
        bool is_folder = false;
    };

    // Summarizes folder-based camera mask target groups present in `cameras`.
    // Subfolders under images/ each produce one folder group; flat datasets
    // without camera subfolders collapse to a single global group (key == "")
    // covering all cameras rather than one row per COLMAP camera_id.
    [[nodiscard]] inline std::vector<DatasetCameraGroup> describe_dataset_camera_groups(
        const std::span<const std::shared_ptr<lfs::core::Camera>> cameras,
        const std::filesystem::path& norm_dataset_root,
        const std::filesystem::path& norm_images_dir = {}) {
        if (cameras.empty())
            return {};

        const auto keys = detail::resolve_camera_keys(cameras, norm_dataset_root, norm_images_dir);
        if (!keys.use_folders) {
            size_t total_cameras = 0;
            for (const auto& cam : cameras) {
                if (cam)
                    ++total_cameras;
            }
            if (total_cameras == 0)
                return {};
            return {DatasetCameraGroup{
                .key = {},
                .width = 0,
                .height = 0,
                .image_count = total_cameras,
                .total_image_count = total_cameras,
                .is_folder = false,
            }};
        }

        std::map<std::string, DatasetCameraGroup> by_key;
        size_t total_cameras = 0;
        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& cam = cameras[i];
            if (!cam)
                continue;
            ++total_cameras;
            const std::string& key = keys.folders[i];
            if (key.empty())
                continue;
            auto& group = by_key[key];
            if (group.image_count == 0) {
                group.key = key;
                group.is_folder = true;
            }
            if (group.width <= 0 || group.height <= 0) {
                if (const auto dims = detail::resolve_camera_image_dimensions(*cam, /*allow_disk_probe=*/true);
                    dims && dims->first > 0 && dims->second > 0) {
                    group.width = dims->first;
                    group.height = dims->second;
                } else {
                    const auto src = cam->source_state();
                    group.width = src.camera_width > 0 ? src.camera_width : cam->image_width();
                    group.height = src.camera_height > 0 ? src.camera_height : cam->image_height();
                }
            }
            ++group.image_count;
        }

        std::vector<DatasetCameraGroup> groups;
        groups.reserve(by_key.size());
        for (auto& [_, group] : by_key) {
            group.total_image_count = total_cameras;
            groups.push_back(std::move(group));
        }
        return groups;
    }

    // Atomically validates `camera_masks` and reconciles each camera's static
    // `extra_mask_paths` to match the exact set of specs targeting that camera.
    // Primary per-image masks (`mask_path`) and in-memory masks remain untouched.
    // When `tolerate_invalid_specs` is true (used only during removal/clearing),
    // remaining specs that are missing, unreadable, or mismatched are skipped
    // rather than blocking the user from repairing a broken mask list.
    [[nodiscard]] inline Result<size_t> sync_camera_masks_on_cameras(
        const std::span<const std::shared_ptr<lfs::core::Camera>> cameras,
        const std::span<const lfs::core::param::CameraMaskSpec> camera_masks,
        const std::filesystem::path& norm_dataset_root,
        const std::filesystem::path& norm_images_dir = {},
        const bool check_dimensions = true,
        const bool tolerate_invalid_specs = false) {
        if (cameras.empty()) {
            if (camera_masks.empty() || tolerate_invalid_specs)
                return size_t{0};
            auto probed_res = detail::probe_camera_mask_specs(camera_masks);
            if (!probed_res)
                return std::unexpected(probed_res.error());
            return size_t{0};
        }

        std::vector<detail::ProbedCameraMask> probed(camera_masks.size());
        std::vector<bool> spec_active(camera_masks.size(), true);
        if (!camera_masks.empty()) {
            if (!tolerate_invalid_specs) {
                auto probed_res = detail::probe_camera_mask_specs(camera_masks);
                if (!probed_res)
                    return std::unexpected(probed_res.error());
                probed = std::move(*probed_res);
            } else {
                for (size_t m = 0; m < camera_masks.size(); ++m) {
                    auto single = detail::probe_camera_mask_specs(camera_masks.subspan(m, 1));
                    if (single && !single->empty()) {
                        probed[m] = (*single)[0];
                    } else {
                        spec_active[m] = false;
                    }
                }
            }
        }

        const auto keys = detail::resolve_camera_keys(cameras, norm_dataset_root, norm_images_dir);
        if (!camera_masks.empty()) {
            if (!tolerate_invalid_specs) {
                const auto use_folders_res = detail::validate_camera_mask_selectors(
                    camera_masks, keys.present_folders, keys.present_camera_ids, norm_dataset_root);
                if (!use_folders_res)
                    return std::unexpected(use_folders_res.error());
            } else {
                const auto& valid_keys = keys.valid_keys();
                for (size_t m = 0; m < camera_masks.size(); ++m) {
                    if (!spec_active[m])
                        continue;
                    const auto& cm = camera_masks[m];
                    if (!cm.camera.empty() && !valid_keys.contains(cm.camera))
                        spec_active[m] = false;
                }
            }
        }

        // Precompute canonical filesystem equivalence IDs across active mask specs once
        // so per-camera matching never repeats filesystem stat/equivalent calls O(N * M^2).
        std::vector<size_t> spec_canonical_id(camera_masks.size(), 0);
        for (size_t m = 0; m < camera_masks.size(); ++m) {
            spec_canonical_id[m] = m;
            if (!spec_active[m])
                continue;
            for (size_t prev = 0; prev < m; ++prev) {
                if (!spec_active[prev])
                    continue;
                if (paths_equivalent_or_lexically_equal(camera_masks[prev].file, camera_masks[m].file)) {
                    spec_canonical_id[m] = spec_canonical_id[prev];
                    break;
                }
            }
        }

        // First collect all matching specs per camera and validate source image dimensions across
        // every camera before deduplicating surviving attachments, so tolerant invalidation of one
        // spec (e.g. a global spec failing on camera B) never drops another still-valid spec
        // referencing the same file (e.g. a camera-A-specific spec).
        std::vector<std::vector<size_t>> matched_per_camera(cameras.size());
        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& cam = cameras[i];
            if (!cam)
                continue;
            const std::string cam_key = keys.key_for(i, *cam);

            auto& matched_indices = matched_per_camera[i];
            for (size_t m = 0; m < camera_masks.size(); ++m) {
                if (!spec_active[m])
                    continue;
                const auto& cm = camera_masks[m];
                if (!cm.camera.empty() && cm.camera != cam_key)
                    continue;
                matched_indices.push_back(m);
            }
            if (matched_indices.empty() || !check_dimensions)
                continue;

            const auto dims = detail::resolve_camera_image_dimensions(*cam, /*allow_disk_probe=*/true);
            if (!dims) {
                if (!tolerate_invalid_specs)
                    return std::unexpected(dims.error());
                continue;
            }
            const auto [img_w, img_h] = *dims;
            if (img_w > 0 && img_h > 0) {
                for (const size_t m : matched_indices) {
                    if (!spec_active[m])
                        continue;
                    const auto& cm = camera_masks[m];
                    if (img_w != probed[m].width || img_h != probed[m].height) {
                        if (!tolerate_invalid_specs) {
                            return make_error(
                                ErrorCode::MASK_SIZE_MISMATCH,
                                std::format("Camera mask '{}' is {}x{} but image '{}' is {}x{}",
                                            lfs::core::path_to_utf8(cm.file.filename()),
                                            probed[m].width, probed[m].height,
                                            cam->image_name(), img_w, img_h),
                                cm.file);
                        }
                        spec_active[m] = false;
                    }
                }
            }
        }

        std::vector<std::vector<std::filesystem::path>> desired(cameras.size());
        size_t masked_cameras = 0;
        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& matched_indices = matched_per_camera[i];
            if (matched_indices.empty())
                continue;
            desired[i].reserve(matched_indices.size());
            std::vector<size_t> emitted_cids;
            emitted_cids.reserve(matched_indices.size());
            for (const size_t m : matched_indices) {
                if (!spec_active[m])
                    continue;
                const size_t cid = spec_canonical_id[m];
                if (std::ranges::find(emitted_cids, cid) != emitted_cids.end())
                    continue;
                emitted_cids.push_back(cid);
                desired[i].push_back(camera_masks[m].file);
            }
            if (!desired[i].empty())
                ++masked_cameras;
        }

        // Compare normalized path identity (not filesystem equivalence) so replacing a mask path
        // with a symlink/hardlink alias updates stored camera attachments to the new path.
        const auto paths_equal = [](const std::vector<std::filesystem::path>& a,
                                    const std::vector<std::filesystem::path>& b) {
            if (a.size() != b.size())
                return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].lexically_normal() != b[i].lexically_normal())
                    return false;
            }
            return true;
        };

        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& cam = cameras[i];
            if (!cam)
                continue;
            if (!paths_equal(cam->extra_mask_paths(), desired[i])) {
                cam->set_extra_mask_paths(std::move(desired[i]));
            }
        }
        return masked_cameras;
    }

    // Drops the masks whose camera is no longer in `cameras`; the rest pass
    // validate_camera_mask_selectors(). A mask for all cameras (empty selector)
    // stays while any camera is left. Returns how many masks were dropped.
    inline size_t prune_orphaned_camera_masks(
        std::vector<lfs::core::param::CameraMaskSpec>& camera_masks,
        const std::span<const std::shared_ptr<lfs::core::Camera>> cameras,
        const std::filesystem::path& norm_dataset_root,
        const std::filesystem::path& norm_images_dir = {}) {
        if (camera_masks.empty())
            return 0;
        const bool any_camera = std::ranges::any_of(cameras, [](const auto& cam) { return cam != nullptr; });
        const auto keys = detail::resolve_camera_keys(cameras, norm_dataset_root, norm_images_dir);
        return std::erase_if(camera_masks, [&](const auto& mask) {
            return mask.camera.empty() ? !any_camera : !keys.valid_keys().contains(mask.camera);
        });
    }

} // namespace lfs::io
