/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::core {

    namespace detail {
        inline std::string to_lower_ascii(std::string value) {
            std::transform(value.begin(), value.end(), value.begin(), [](const unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });
            return value;
        }

        inline bool is_slam_image_extension(const std::filesystem::path& path) {
            constexpr std::array<std::string_view, 7> kImageExts{
                ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"};
            const auto ext = to_lower_ascii(path_to_utf8(path.extension()));
            return std::ranges::find(kImageExts, ext) != kImageExts.end();
        }

        inline bool is_slam_video_extension(const std::string_view lower_ext) {
            constexpr std::array<std::string_view, 11> kVideoExts{
                ".mp4", ".mov", ".m4v", ".qt", ".avi", ".mkv", ".webm", ".flv", ".wmv", ".insv", ".osv"};
            return std::ranges::find(kVideoExts, lower_ext) != kVideoExts.end();
        }

        inline bool is_colmap_sparse_dir(const std::filesystem::path& dir) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return false;
            constexpr std::array<std::string_view, 4> kColmapFiles{
                "cameras.bin", "cameras.txt", "images.bin", "images.txt"};
            for (const auto name : kColmapFiles) {
                if (lfs::core::native_fs::is_regular_file(dir / name, ec))
                    return true;
            }
            return false;
        }

        inline bool is_training_dataset_directory(const std::filesystem::path& dir) {
            std::error_code ec;
            if (lfs::core::native_fs::is_regular_file(dir / "transforms.json", ec) ||
                lfs::core::native_fs::is_regular_file(dir / "transforms_train.json", ec)) {
                return true;
            }
            if (is_colmap_sparse_dir(dir))
                return true;
            const auto sparse_dir = dir / "sparse";
            if (lfs::core::native_fs::is_directory(sparse_dir, ec)) {
                if (is_colmap_sparse_dir(sparse_dir))
                    return true;
                for (const auto& entry : lfs::core::native_fs::directory_iterator(sparse_dir, ec)) {
                    if (ec)
                        break;
                    std::error_code sub_ec;
                    if (entry.is_directory(sub_ec) && is_colmap_sparse_dir(entry.path()))
                        return true;
                }
            }
            for (const auto& entry : lfs::core::native_fs::directory_iterator(dir, ec)) {
                if (ec)
                    break;
                std::error_code f_ec;
                if (entry.is_regular_file(f_ec) &&
                    to_lower_ascii(path_to_utf8(entry.path().extension())) == ".opf") {
                    return true;
                }
            }
            return false;
        }

        inline bool has_mcap_in_directory(const std::filesystem::path& dir) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return false;
            for (const auto& entry : lfs::core::native_fs::directory_iterator(dir, ec)) {
                if (ec)
                    break;
                std::error_code f_ec;
                if (!entry.is_regular_file(f_ec))
                    continue;
                const auto name = path_to_utf8(entry.path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                if (to_lower_ascii(path_to_utf8(entry.path().extension())) == ".mcap")
                    return true;
            }
            return false;
        }

        inline size_t count_images_up_to(const std::filesystem::path& dir, const size_t limit) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return 0;
            size_t count = 0;
            for (const auto& entry : lfs::core::native_fs::directory_iterator(dir, ec)) {
                if (ec)
                    break;
                std::error_code f_ec;
                if (!entry.is_regular_file(f_ec))
                    continue;
                const auto name = path_to_utf8(entry.path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                if (is_slam_image_extension(entry.path()) && ++count >= limit)
                    return count;
            }
            return count;
        }

        inline bool is_auxiliary_slam_subdir(const std::string_view lower_name) {
            return lower_name == "masks" || lower_name == "mask" || lower_name == "sparse" ||
                   lower_name == "depth" || lower_name == "depths" || lower_name == "diagnostics" ||
                   lower_name == "output" || lower_name == "outputs" || lower_name == "visuals";
        }
    } // namespace detail

    [[nodiscard]] inline bool is_slam_capture_file_extension(const std::string_view ext) {
        const auto lower = detail::to_lower_ascii(std::string(ext));
        return lower == ".mcap" || detail::is_slam_video_extension(lower);
    }

    // Classifies whether `path` is a SLAM capture (video/360 file, MCAP bag, Tersus
    // capture folder, video folder, or mono/dual image-sequence folder) while never
    // claiming existing training datasets (COLMAP, Blender/Nerfstudio, OPF).
    // Returns the resolved capture path (the directory itself for MCAP/image-sequence
    // folders, or the primary video file for a folder containing video files).
    [[nodiscard]] inline std::optional<std::filesystem::path> resolve_slam_capture_path(
        const std::filesystem::path& path) {
        if (path.empty())
            return std::nullopt;

        std::error_code ec;
        const bool is_dir = lfs::core::native_fs::is_directory(path, ec);
        if (!is_dir) {
            if (is_slam_capture_file_extension(path_to_utf8(path.extension())))
                return path;
            return std::nullopt;
        }

        if (detail::is_training_dataset_directory(path))
            return std::nullopt;

        // 1. Tersus MVP-S1 / ROS 1 MCAP capture folder (data/*.mcap or *.mcap).
        if (detail::has_mcap_in_directory(path / "data") || detail::has_mcap_in_directory(path))
            return path;

        // 2. Folder containing video / 360 rig capture file(s) (.insv, .osv, .mp4, .mov, ...).
        std::vector<std::filesystem::path> rig_videos;
        std::vector<std::filesystem::path> other_videos;
        for (const auto& entry : lfs::core::native_fs::directory_iterator(path, ec)) {
            if (ec)
                break;
            std::error_code f_ec;
            if (!entry.is_regular_file(f_ec))
                continue;
            const auto name = path_to_utf8(entry.path().filename());
            if (name.empty() || name[0] == '.')
                continue;
            const auto ext = detail::to_lower_ascii(path_to_utf8(entry.path().extension()));
            const auto resolved = lfs::core::native_fs::entry_path(path, entry.path());
            if (ext == ".insv" || ext == ".osv")
                rig_videos.push_back(resolved);
            else if (detail::is_slam_video_extension(ext))
                other_videos.push_back(resolved);
        }
        auto sort_paths = [](std::vector<std::filesystem::path>& files) {
            std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
                return path_to_utf8(a.filename()) < path_to_utf8(b.filename());
            });
        };
        if (!rig_videos.empty()) {
            sort_paths(rig_videos);
            return rig_videos.front();
        }
        if (!other_videos.empty()) {
            sort_paths(other_videos);
            return other_videos.front();
        }

        // 3. Mono or dual-camera image-sequence directory (without COLMAP/transforms).
        if (detail::count_images_up_to(path, 2) >= 2)
            return path;

        size_t image_subdirs = 0;
        for (const auto& entry : lfs::core::native_fs::directory_iterator(path, ec)) {
            if (ec)
                break;
            std::error_code d_ec;
            if (!entry.is_directory(d_ec))
                continue;
            const auto name = path_to_utf8(entry.path().filename());
            if (name.empty() || name[0] == '.')
                continue;
            if (detail::is_auxiliary_slam_subdir(detail::to_lower_ascii(name)))
                continue;
            if (detail::count_images_up_to(entry.path(), 2) >= 2)
                ++image_subdirs;
        }
        if (image_subdirs == 1 || image_subdirs == 2)
            return path;

        return std::nullopt;
    }

} // namespace lfs::core
