/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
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

        inline bool is_plain_video_extension(const std::string_view lower_ext) {
            constexpr std::array<std::string_view, 9> kPlainVideoExts{
                ".mp4", ".mov", ".m4v", ".qt", ".avi", ".mkv", ".webm", ".flv", ".wmv"};
            return std::ranges::find(kPlainVideoExts, lower_ext) != kPlainVideoExts.end();
        }

        inline bool is_rig_video_extension(const std::string_view lower_ext) {
            return lower_ext == ".insv" || lower_ext == ".osv";
        }

        // Insta360 stores low-resolution previews alongside the original lenses:
        // LRV_YYYYMMDD_HHMMSS_01/11_NNN.insv, LRV_YYYYMMDD_HHMMSS_...mp4, PRO_LRV_...mp4.
        inline bool is_insta360_lrv_proxy(const std::string_view lower_name) {
            std::string_view rest = lower_name;
            if (rest.starts_with("pro_lrv_"))
                rest.remove_prefix(8);
            else if (rest.starts_with("lrv_"))
                rest.remove_prefix(4);
            else
                return false;
            const bool is_insv = rest.ends_with(".insv");
            const bool is_mp4 = rest.ends_with(".mp4");
            if (!is_insv && !is_mp4)
                return false;
            const size_t suffix_len = is_insv ? 5u : 4u;
            const auto body = rest.substr(0, rest.size() - suffix_len);
            // Date, time, lens/proxy code, and a non-empty decimal sequence number.
            if (body.size() < 20 || body[8] != '_' || body[15] != '_' || body[18] != '_')
                return false;
            const auto digits = [](const std::string_view value) {
                return std::ranges::all_of(value, [](const char c) { return c >= '0' && c <= '9'; });
            };
            const auto tag = body.substr(16, 2);
            return (tag == "01" || tag == "11" || (is_mp4 && digits(tag))) &&
                   digits(body.substr(0, 8)) && digits(body.substr(9, 6)) && digits(body.substr(19));
        }

        inline bool is_slam_video_extension(const std::string_view lower_ext) {
            return is_plain_video_extension(lower_ext) || is_rig_video_extension(lower_ext);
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
                const auto ext = to_lower_ascii(path_to_utf8(it->path().extension()));
                if (ext == ".mcap" || ext == ".bag")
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
                if (is_insta360_lrv_proxy(to_lower_ascii(name)))
                    continue;
                if (is_rig_video_extension(ext))
                    rig_videos.push_back(resolved);
                else if (is_plain_video_extension(ext))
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
        return lower == ".mcap" || lower == ".bag" || detail::is_slam_video_extension(lower);
    }

    // Discovers all SLAM video files in `path` in deterministic natural order.
    // Supports:
    //  - a single video file,
    //  - a flat folder of video files (including hybrid .insv/.osv + .mp4/.mov folders, with
    //    dual-fisheye rig files ordered first and Insta360 LRV proxies ignored),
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
            std::sort(rig_videos.begin(), rig_videos.end(), detail::natural_path_less);
            std::sort(other_videos.begin(), other_videos.end(), detail::natural_path_less);
            std::vector<std::filesystem::path> combined;
            combined.reserve(rig_videos.size() + other_videos.size());
            combined.insert(combined.end(), rig_videos.begin(), rig_videos.end());
            combined.insert(combined.end(), other_videos.begin(), other_videos.end());
            return combined;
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

    // Lightweight check for a single-camera or N-camera rigid rig calibration JSON file.
    // Explicitly excludes training dataset manifests (transforms*.json, meta.json).
    [[nodiscard]] inline bool is_slam_calibration_json(const std::filesystem::path& path) {
        if (path.empty())
            return false;
        const auto ext = detail::to_lower_ascii(path_to_utf8(path.extension()));
        if (ext != ".json")
            return false;
        const auto fname = detail::to_lower_ascii(path_to_utf8(path.filename()));
        if (fname == "transforms.json" || fname == "transforms_train.json" ||
            fname == "transforms_test.json" || fname == "transforms_val.json" ||
            fname == "meta.json") {
            return false;
        }
        std::error_code ec;
        if (!lfs::core::native_fs::is_regular_file(path, ec))
            return false;
        std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!input)
            return false;
        std::string head(4096, '\0');
        input.read(head.data(), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<size_t>(std::max<std::streamsize>(0, input.gcount())));
        if (head.find("\"projection_model\"") != std::string::npos ||
            head.find("\"rig_type\"") != std::string::npos ||
            head.find("\"lichtfeld-rig-v1\"") != std::string::npos) {
            return true;
        }
        const bool has_cam_array =
            head.find("\"cameras\"") != std::string::npos || head.find("\"sensors\"") != std::string::npos;
        const bool has_intrinsics =
            head.find("\"fx\"") != std::string::npos &&
            head.find("\"width\"") != std::string::npos &&
            head.find("\"height\"") != std::string::npos;
        const bool has_known_model_alias =
            head.find("\"model\"") != std::string::npos &&
            (head.find("\"OPENCV_FISHEYE\"") != std::string::npos ||
             head.find("\"OPENCV\"") != std::string::npos ||
             head.find("\"PINHOLE\"") != std::string::npos);
        return has_intrinsics && (has_cam_array || has_known_model_alias);
    }

    // Result of classifying a mixed multi-item drag-and-drop batch for Capture / SLAM.
    struct DroppedSlamCaptureBundle {
        std::vector<std::filesystem::path> videos;
        std::vector<std::filesystem::path> mcap_paths;
        std::vector<std::filesystem::path> image_sequence_dirs;
        std::filesystem::path calibration_json;
        std::vector<std::filesystem::path> mask_paths; // Mask image files and/or mask directories.
        std::vector<std::filesystem::path> unhandled;  // Non-SLAM files/folders (splats, projects, datasets, etc.).

        [[nodiscard]] bool has_capture_sources() const noexcept {
            return !videos.empty() || !mcap_paths.empty() || !image_sequence_dirs.empty();
        }
        [[nodiscard]] bool has_auxiliary_slam_inputs() const noexcept {
            return !calibration_json.empty() || !mask_paths.empty();
        }
        [[nodiscard]] bool has_conflicting_lidar_drop() const noexcept {
            return mcap_paths.size() > 1 ||
                   (!mcap_paths.empty() && (!videos.empty() || !image_sequence_dirs.empty()));
        }
        [[nodiscard]] bool is_clean_slam_drop() const noexcept {
            return unhandled.empty() && has_capture_sources();
        }
        [[nodiscard]] bool is_plain_video_only() const noexcept {
            if (!is_clean_slam_drop() || videos.empty() || !mcap_paths.empty() ||
                !image_sequence_dirs.empty() || has_auxiliary_slam_inputs()) {
                return false;
            }
            return std::ranges::all_of(videos, [](const std::filesystem::path& path) {
                return detail::is_plain_video_extension(
                    detail::to_lower_ascii(path_to_utf8(path.extension())));
            });
        }
    };

    // Classifies an arbitrary dropped batch of files and folders into videos, MCAPs,
    // image-sequence folders, calibration JSON, and mask files/directories.
    // Supports mixed multi-camera drops (e.g. videos + calibration JSON + masks + multiple
    // camera folders) while never claiming training datasets, splats, or project files.
    [[nodiscard]] inline DroppedSlamCaptureBundle classify_slam_capture_drop(
        const std::vector<std::filesystem::path>& paths) {
        DroppedSlamCaptureBundle out;
        if (paths.empty())
            return out;

        std::vector<std::pair<size_t, std::filesystem::path>> all_videos;
        std::vector<std::pair<size_t, std::filesystem::path>> all_mcaps;
        std::vector<std::pair<size_t, std::filesystem::path>> explicit_image_dirs;
        std::vector<std::pair<size_t, std::filesystem::path>> explicit_masks;
        std::vector<std::pair<size_t, std::filesystem::path>> deferred_image_files;
        std::vector<std::pair<size_t, std::filesystem::path>> deferred_image_dirs;
        std::vector<std::filesystem::path> inspected_source_dirs;
        std::set<std::string> seen_videos;
        std::set<std::string> seen_masks;

        auto push_video = [&](const std::filesystem::path& p, const size_t input_idx) {
            const std::string key = path_to_utf8(p);
            if (seen_videos.insert(key).second) {
                out.videos.push_back(p);
                all_videos.emplace_back(input_idx, p);
            }
        };
        auto push_mask = [&](const std::filesystem::path& p) {
            const std::string key = path_to_utf8(p);
            if (seen_masks.insert(key).second)
                out.mask_paths.push_back(p);
        };

        for (size_t input_idx = 0; input_idx < paths.size(); ++input_idx) {
            const auto& p = paths[input_idx];
            if (p.empty())
                continue;
            std::error_code ec;
            const bool is_dir = lfs::core::native_fs::is_directory(p, ec);
            if (is_dir) {
                if (detail::is_training_dataset_directory(p)) {
                    out.unhandled.push_back(p);
                    continue;
                }
                if (lfs::core::native_fs::exists(p / "meta.json", ec) &&
                    lfs::core::native_fs::exists(p / "means_l.webp", ec)) {
                    out.unhandled.push_back(p);
                    continue;
                }
                if (detail::is_mcap_capture_dir(p)) {
                    out.mcap_paths.push_back(p);
                    all_mcaps.emplace_back(input_idx, p);
                    inspected_source_dirs.push_back(p);
                    continue;
                }
                const auto lower_dir_name = detail::to_lower_ascii(path_to_utf8(p.filename()));
                if ((lower_dir_name == "mask" || lower_dir_name == "masks" ||
                     lower_dir_name.find("mask") != std::string::npos) &&
                    detail::count_images_up_to(p, 1) >= 1) {
                    explicit_masks.emplace_back(input_idx, p);
                    continue;
                }
                if (const auto discovered = discover_slam_video_files(p); !discovered.empty()) {
                    for (const auto& v : discovered)
                        push_video(v, input_idx);
                    inspected_source_dirs.push_back(p);
                    continue;
                }
                const auto subdirs = detail::collect_child_dirs(p);
                if (detail::has_image_sequence_layout(p, subdirs)) {
                    deferred_image_dirs.emplace_back(input_idx, p);
                    continue;
                }
                out.unhandled.push_back(p);
                continue;
            }

            const auto ext = detail::to_lower_ascii(path_to_utf8(p.extension()));
            if (ext == ".mcap" || ext == ".bag") {
                out.mcap_paths.push_back(p);
                all_mcaps.emplace_back(input_idx, p);
            } else if (detail::is_slam_video_extension(ext)) {
                push_video(p, input_idx);
            } else if (ext == ".json" && is_slam_calibration_json(p)) {
                if (out.calibration_json.empty())
                    out.calibration_json = p;
            } else if (detail::is_slam_image_extension(p)) {
                deferred_image_files.emplace_back(input_idx, p);
            } else {
                out.unhandled.push_back(p);
            }
        }

        // Auto-discover adjacent calibration JSON or masks/ subfolder inside dropped capture directories.
        std::vector<std::filesystem::path> discovered_mask_dirs;
        for (const auto& dir : inspected_source_dirs) {
            std::error_code ec;
            auto it = lfs::core::native_fs::directory_iterator(dir, ec);
            for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                std::error_code e_ec;
                const auto entry_path = lfs::core::native_fs::entry_path(dir, it->path());
                if (it->is_regular_file(e_ec) && !e_ec) {
                    if (out.calibration_json.empty() && is_slam_calibration_json(entry_path))
                        out.calibration_json = entry_path;
                } else if (it->is_directory(e_ec) && !e_ec) {
                    const auto lower = detail::to_lower_ascii(path_to_utf8(entry_path.filename()));
                    if ((lower == "mask" || lower == "masks") && detail::count_images_up_to(entry_path, 1) >= 1)
                        discovered_mask_dirs.push_back(entry_path);
                }
            }
        }

        // Disambiguate dropped image files and image folders:
        // - When videos or MCAPs are also present, dropped images / image folders serve as masks!
        // - When no videos/MCAPs are present, image folders are image-sequence captures, while
        //   explicitly named mask images stay as masks and non-mask single images stay unhandled.
        const bool has_video_or_mcap = !out.videos.empty() || !out.mcap_paths.empty();
        for (const auto& [idx, img_dir] : deferred_image_dirs) {
            if (has_video_or_mcap) {
                explicit_masks.emplace_back(idx, img_dir);
            } else {
                out.image_sequence_dirs.push_back(img_dir);
                explicit_image_dirs.emplace_back(idx, img_dir);
            }
        }
        for (const auto& [idx, img_file] : deferred_image_files) {
            const auto lower = detail::to_lower_ascii(path_to_utf8(img_file.filename()));
            if (has_video_or_mcap || !out.image_sequence_dirs.empty() || !out.calibration_json.empty() ||
                lower.find("mask") != std::string::npos) {
                explicit_masks.emplace_back(idx, img_file);
            } else {
                out.unhandled.push_back(img_file);
            }
        }

        // Preserve explicit caller order for user-dropped masks; when an explicit multi-source drop
        // is naturally sorted and has a 1:1 mask list, apply the same sort permutation to the masks
        // so positional pairing stays aligned with the sorted sources.
        std::stable_sort(explicit_masks.begin(), explicit_masks.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        const auto permute_masks_for_sources =
            [&](const std::vector<std::pair<size_t, std::filesystem::path>>& sources) {
                if (sources.size() <= 1 || explicit_masks.size() != sources.size())
                    return;
                std::vector<size_t> order(sources.size());
                for (size_t i = 0; i < sources.size(); ++i)
                    order[i] = i;
                std::stable_sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
                    return detail::natural_path_less(sources[a].second, sources[b].second);
                });
                std::vector<std::pair<size_t, std::filesystem::path>> reordered;
                reordered.reserve(explicit_masks.size());
                for (const size_t slot : order)
                    reordered.push_back(std::move(explicit_masks[slot]));
                explicit_masks = std::move(reordered);
            };
        if (!all_videos.empty()) {
            permute_masks_for_sources(all_videos);
        } else if (!all_mcaps.empty()) {
            permute_masks_for_sources(all_mcaps);
        } else if (!explicit_image_dirs.empty()) {
            permute_masks_for_sources(explicit_image_dirs);
        }
        for (const auto& [_, mask_path] : explicit_masks)
            push_mask(mask_path);
        std::sort(discovered_mask_dirs.begin(), discovered_mask_dirs.end(), detail::natural_path_less);
        for (const auto& mask_dir : discovered_mask_dirs)
            push_mask(mask_dir);

        std::sort(out.videos.begin(), out.videos.end(), detail::natural_path_less);
        std::sort(out.mcap_paths.begin(), out.mcap_paths.end(), detail::natural_path_less);
        std::sort(out.image_sequence_dirs.begin(), out.image_sequence_dirs.end(), detail::natural_path_less);
        return out;
    }

} // namespace lfs::core
