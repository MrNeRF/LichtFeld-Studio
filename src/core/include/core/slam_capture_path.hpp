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
                auto sit = lfs::core::native_fs::directory_iterator(sparse_dir, ec);
                for (; !ec && sit != std::filesystem::directory_iterator{}; sit.increment(ec)) {
                    std::error_code sub_ec;
                    if (sit->is_directory(sub_ec) && !sub_ec && is_colmap_sparse_dir(sit->path()))
                        return true;
                }
                ec.clear();
            }
            auto it = lfs::core::native_fs::directory_iterator(dir, ec);
            for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                std::error_code f_ec;
                if (it->is_regular_file(f_ec) && !f_ec &&
                    to_lower_ascii(path_to_utf8(it->path().extension())) == ".opf") {
                    return true;
                }
            }
            return false;
        }

        inline bool has_mcap_in_directory(const std::filesystem::path& dir) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return false;
            auto it = lfs::core::native_fs::directory_iterator(dir, ec);
            for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                std::error_code f_ec;
                if (!it->is_regular_file(f_ec) || f_ec)
                    continue;
                const auto name = path_to_utf8(it->path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                if (to_lower_ascii(path_to_utf8(it->path().extension())) == ".mcap")
                    return true;
            }
            return false;
        }

        inline size_t count_images_up_to(const std::filesystem::path& dir, const size_t limit) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return 0;
            size_t count = 0;
            auto it = lfs::core::native_fs::directory_iterator(dir, ec);
            for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                std::error_code f_ec;
                if (!it->is_regular_file(f_ec) || f_ec)
                    continue;
                const auto name = path_to_utf8(it->path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                if (is_slam_image_extension(it->path()) && ++count >= limit)
                    return count;
            }
            return count;
        }

        inline bool is_auxiliary_slam_subdir(const std::string_view lower_name) {
            return lower_name == "masks" || lower_name == "mask" || lower_name == "sparse" ||
                   lower_name == "depth" || lower_name == "depths" || lower_name == "diagnostics" ||
                   lower_name == "output" || lower_name == "outputs" || lower_name == "visuals";
        }

        inline bool natural_string_less(const std::string_view a, const std::string_view b) {
            size_t ia = 0, ib = 0;
            while (ia < a.size() && ib < b.size()) {
                const unsigned char ca = static_cast<unsigned char>(a[ia]);
                const unsigned char cb = static_cast<unsigned char>(b[ib]);
                if (std::isdigit(ca) && std::isdigit(cb)) {
                    const size_t za = ia, zb = ib;
                    while (ia < a.size() && a[ia] == '0')
                        ++ia;
                    while (ib < b.size() && b[ib] == '0')
                        ++ib;
                    const size_t da = ia, db = ib;
                    while (ia < a.size() && std::isdigit(static_cast<unsigned char>(a[ia])))
                        ++ia;
                    while (ib < b.size() && std::isdigit(static_cast<unsigned char>(b[ib])))
                        ++ib;
                    const size_t la = ia - da, lb = ib - db;
                    if (la != lb)
                        return la < lb;
                    const int cmp = a.substr(da, la).compare(b.substr(db, lb));
                    if (cmp != 0)
                        return cmp < 0;
                    const size_t zla = da - za, zlb = db - zb;
                    if (zla != zlb)
                        return zla < zlb;
                    continue;
                }
                const int la = std::tolower(ca);
                const int lb = std::tolower(cb);
                if (la != lb)
                    return la < lb;
                ++ia;
                ++ib;
            }
            if (ia != a.size() || ib != b.size())
                return ia == a.size();
            return a < b;
        }

        inline bool natural_path_less(const std::filesystem::path& a, const std::filesystem::path& b) {
            return natural_string_less(path_to_utf8(a), path_to_utf8(b));
        }

        inline void collect_videos_in_directory(
            const std::filesystem::path& dir,
            std::vector<std::filesystem::path>& rig_videos,
            std::vector<std::filesystem::path>& other_videos) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return;
            auto it = lfs::core::native_fs::directory_iterator(dir, ec);
            if (ec)
                return;
            for (; it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                if (ec)
                    break;
                std::error_code f_ec;
                if (!it->is_regular_file(f_ec) || f_ec)
                    continue;
                const auto name = path_to_utf8(it->path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                const auto ext = to_lower_ascii(path_to_utf8(it->path().extension()));
                const auto resolved = lfs::core::native_fs::entry_path(dir, it->path());
                if (ext == ".insv" || ext == ".osv")
                    rig_videos.push_back(resolved);
                else if (is_slam_video_extension(ext))
                    other_videos.push_back(resolved);
            }
        }

        inline std::vector<std::filesystem::path> collect_child_dirs(const std::filesystem::path& dir) {
            std::vector<std::filesystem::path> out;
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return out;
            auto it = lfs::core::native_fs::directory_iterator(dir, ec);
            if (ec)
                return out;
            for (; it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                if (ec)
                    break;
                std::error_code d_ec;
                if (!it->is_directory(d_ec) || d_ec)
                    continue;
                const auto name = path_to_utf8(it->path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                if (is_auxiliary_slam_subdir(to_lower_ascii(name)))
                    continue;
                out.push_back(lfs::core::native_fs::entry_path(dir, it->path()));
            }
            std::sort(out.begin(), out.end(), natural_path_less);
            return out;
        }

        inline bool is_mcap_capture_dir(const std::filesystem::path& dir) {
            return has_mcap_in_directory(dir / "data") || has_mcap_in_directory(dir);
        }

        inline bool has_image_sequence_layout(const std::filesystem::path& dir,
                                              const std::vector<std::filesystem::path>& subdirs) {
            if (count_images_up_to(dir, 2) >= 2)
                return true;
            size_t image_subdirs = 0;
            for (const auto& sub : subdirs) {
                if (count_images_up_to(sub, 2) >= 2)
                    ++image_subdirs;
            }
            return image_subdirs == 1 || image_subdirs == 2;
        }
    } // namespace detail

    using detail::natural_path_less;

    [[nodiscard]] inline bool is_slam_video_file_extension(const std::string_view ext) {
        return detail::is_slam_video_extension(detail::to_lower_ascii(std::string(ext)));
    }

    [[nodiscard]] inline bool is_slam_capture_file_extension(const std::string_view ext) {
        const auto lower = detail::to_lower_ascii(std::string(ext));
        return lower == ".mcap" || detail::is_slam_video_extension(lower);
    }

    // Discovers all SLAM video files in `path` in deterministic natural order.
    // Supports:
    //  - a single video file,
    //  - a flat folder of video files (.insv/.osv preferred over other video formats),
    //  - a wrapper folder containing a dedicated `videos/` subdirectory (flat or nested),
    //  - a folder whose immediate non-auxiliary subdirectories contain video files
    //    (e.g. cam0..camN/*.mp4, video_0..video_N/*.mp4), without pre-empting image sequences.
    // Never claims existing training datasets (COLMAP, Blender/Nerfstudio, OPF) or MCAP folders.
    [[nodiscard]] inline std::vector<std::filesystem::path> discover_slam_video_files(
        const std::filesystem::path& path) {
        if (path.empty())
            return {};

        std::error_code ec;
        if (!lfs::core::native_fs::is_directory(path, ec)) {
            if (is_slam_video_file_extension(path_to_utf8(path.extension())))
                return {path};
            return {};
        }

        if (detail::is_training_dataset_directory(path) || detail::is_mcap_capture_dir(path))
            return {};

        auto finalize = [](std::vector<std::filesystem::path>& rig_videos,
                           std::vector<std::filesystem::path>& other_videos) {
            auto& chosen = !rig_videos.empty() ? rig_videos : other_videos;
            std::sort(chosen.begin(), chosen.end(), detail::natural_path_less);
            return chosen;
        };

        // 1. Flat directory of videos.
        std::vector<std::filesystem::path> rig_videos;
        std::vector<std::filesystem::path> other_videos;
        detail::collect_videos_in_directory(path, rig_videos, other_videos);
        if (!rig_videos.empty() || !other_videos.empty())
            return finalize(rig_videos, other_videos);

        // 2. Collect immediate non-auxiliary subdirectories in natural order.
        const auto subdirs = detail::collect_child_dirs(path);

        // 2a. Prefer a dedicated `videos/` subdirectory (either flat videos/*.mp4 or nested
        //     videos/video_0..N/*.MP4) over arbitrary sibling folders such as `splat_out/`.
        for (const auto& sub : subdirs) {
            if (detail::to_lower_ascii(path_to_utf8(sub.filename())) != "videos")
                continue;
            if (detail::is_training_dataset_directory(sub) || detail::is_mcap_capture_dir(sub))
                continue;
            detail::collect_videos_in_directory(sub, rig_videos, other_videos);
            if (!rig_videos.empty() || !other_videos.empty())
                return finalize(rig_videos, other_videos);

            for (const auto& nd : detail::collect_child_dirs(sub)) {
                if (detail::is_training_dataset_directory(nd) || detail::is_mcap_capture_dir(nd))
                    continue;
                detail::collect_videos_in_directory(nd, rig_videos, other_videos);
            }
            if (!rig_videos.empty() || !other_videos.empty())
                return finalize(rig_videos, other_videos);
        }

        // 2b. Immediate camera/clip subdirectories containing videos (e.g. video_0..4/*.MP4, cam0..4/*.MP4).
        // Never pre-empt an existing mono/dual image-sequence folder because of a stray video in a subfolder.
        if (detail::has_image_sequence_layout(path, subdirs))
            return {};
        for (const auto& sub : subdirs) {
            if (detail::is_training_dataset_directory(sub) || detail::is_mcap_capture_dir(sub))
                continue;
            detail::collect_videos_in_directory(sub, rig_videos, other_videos);
        }
        if (!rig_videos.empty() || !other_videos.empty())
            return finalize(rig_videos, other_videos);

        return {};
    }

    // Classifies whether `path` is a SLAM capture (video/360 file, MCAP bag, Tersus
    // capture folder, single- or multi-video folder, or mono/dual image-sequence folder)
    // while never claiming existing training datasets (COLMAP, Blender/Nerfstudio, OPF).
    // Returns the resolved capture path:
    //  - the video file itself for a single video file or a folder with exactly 1 video,
    //  - the directory itself for multi-video folders (>= 2 videos), MCAP folders, or image-sequence folders.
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
        if (detail::is_mcap_capture_dir(path))
            return path;

        // 2. Folder containing one or more video / 360 rig capture files (.insv, .osv, .mp4, .mov, ...).
        if (const auto videos = discover_slam_video_files(path); !videos.empty()) {
            if (videos.size() == 1)
                return videos.front();
            return path;
        }

        // 3. Mono or dual-camera image-sequence directory (without COLMAP/transforms).
        const auto subdirs = detail::collect_child_dirs(path);
        if (detail::has_image_sequence_layout(path, subdirs))
            return path;

        return std::nullopt;
    }

} // namespace lfs::core
