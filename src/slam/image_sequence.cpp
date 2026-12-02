/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "image_sequence.hpp"

#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace lfs::slam {
    namespace {
        std::string toLowerAscii(std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        }

        bool isSupportedImageExtension(const std::filesystem::path& path) {
            const auto ext = toLowerAscii(core::path_to_utf8(path.extension()));
            return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" ||
                   ext == ".webp" || ext == ".tif" || ext == ".tiff";
        }

        // Natural lexicographical comparison: "frame_2.jpg" < "frame_10.jpg" while preserving
        // identical ordering for fixed-width zero-padded sequences like "0001.jpg".."4638.jpg".
        bool naturalLess(std::string_view a, std::string_view b) {
            size_t ia = 0, ib = 0;
            while (ia < a.size() && ib < b.size()) {
                const bool da = std::isdigit(static_cast<unsigned char>(a[ia])) != 0;
                const bool db = std::isdigit(static_cast<unsigned char>(b[ib])) != 0;
                if (da && db) {
                    const size_t sa = ia, sb = ib;
                    while (ia < a.size() && std::isdigit(static_cast<unsigned char>(a[ia])))
                        ++ia;
                    while (ib < b.size() && std::isdigit(static_cast<unsigned char>(b[ib])))
                        ++ib;
                    // Strip leading zeros for numeric value comparison.
                    size_t za = sa, zb = sb;
                    while (za < ia && a[za] == '0')
                        ++za;
                    while (zb < ib && b[zb] == '0')
                        ++zb;
                    const size_t la = ia - za;
                    const size_t lb = ib - zb;
                    if (la != lb)
                        return la < lb;
                    const int cmp = a.substr(za, la).compare(b.substr(zb, lb));
                    if (cmp != 0)
                        return cmp < 0;
                    if ((ia - sa) != (ib - sb))
                        return (ia - sa) < (ib - sb);
                } else {
                    const unsigned char ca = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(a[ia])));
                    const unsigned char cb = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(b[ib])));
                    if (ca != cb)
                        return ca < cb;
                    if (a[ia] != b[ib])
                        return static_cast<unsigned char>(a[ia]) < static_cast<unsigned char>(b[ib]);
                    ++ia;
                    ++ib;
                }
            }
            return (ia == a.size()) && (ib < b.size());
        }

        std::vector<std::filesystem::path> listImagesSorted(const std::filesystem::path& dir) {
            std::vector<std::filesystem::path> files;
            std::error_code ec;
            if (!core::native_fs::is_directory(dir, ec))
                return files;
            for (const auto& entry : core::native_fs::directory_iterator(dir, ec)) {
                if (ec)
                    break;
                std::error_code f_ec;
                if (!entry.is_regular_file(f_ec))
                    continue;
                const auto name = core::path_to_utf8(entry.path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                if (isSupportedImageExtension(entry.path()))
                    files.push_back(entry.path());
            }
            std::sort(files.begin(), files.end(), [](const auto& lhs, const auto& rhs) {
                return naturalLess(core::path_to_utf8(lhs.filename()), core::path_to_utf8(rhs.filename()));
            });
            return files;
        }

        bool isAuxiliaryDirName(std::string_view lower_name) {
            return lower_name == "masks" || lower_name == "mask" || lower_name == "sparse" ||
                   lower_name == "depth" || lower_name == "depths" || lower_name == "diagnostics" ||
                   lower_name == "output" || lower_name == "outputs" || lower_name == "visuals";
        }

        std::vector<std::filesystem::path> listImageSubdirs(const std::filesystem::path& dir) {
            std::vector<std::filesystem::path> subdirs;
            std::error_code ec;
            if (!core::native_fs::is_directory(dir, ec))
                return subdirs;
            for (const auto& entry : core::native_fs::directory_iterator(dir, ec)) {
                if (ec)
                    break;
                std::error_code d_ec;
                if (!entry.is_directory(d_ec))
                    continue;
                const auto name = core::path_to_utf8(entry.path().filename());
                if (name.empty() || name[0] == '.')
                    continue;
                if (isAuxiliaryDirName(toLowerAscii(name)))
                    continue;
                // Only include subdirectories that actually contain at least 2 images.
                if (listImagesSorted(entry.path()).size() >= 2)
                    subdirs.push_back(entry.path());
            }
            std::sort(subdirs.begin(), subdirs.end(), [](const auto& lhs, const auto& rhs) {
                return naturalLess(core::path_to_utf8(lhs.filename()), core::path_to_utf8(rhs.filename()));
            });
            return subdirs;
        }

        bool findNamedDualSubdirs(const std::filesystem::path& parent,
                                  std::array<std::filesystem::path, 2>& out) {
            static constexpr std::array<std::pair<std::string_view, std::string_view>, 5> kPairs = {{
                {"cam0", "cam1"},
                {"camera0", "camera1"},
                {"lens0", "lens1"},
                {"left", "right"},
                {"front", "back"},
            }};
            std::error_code ec;
            if (!core::native_fs::is_directory(parent, ec))
                return false;
            std::unordered_map<std::string, std::filesystem::path> by_lower;
            for (const auto& entry : core::native_fs::directory_iterator(parent, ec)) {
                if (ec)
                    break;
                std::error_code d_ec;
                if (!entry.is_directory(d_ec))
                    continue;
                by_lower.emplace(toLowerAscii(core::path_to_utf8(entry.path().filename())), entry.path());
            }
            for (const auto& [a, b] : kPairs) {
                const auto ia = by_lower.find(std::string(a));
                const auto ib = by_lower.find(std::string(b));
                if (ia != by_lower.end() && ib != by_lower.end()) {
                    if (listImagesSorted(ia->second).size() >= 2 && listImagesSorted(ib->second).size() >= 2) {
                        out = {ia->second, ib->second};
                        return true;
                    }
                }
            }
            return false;
        }

        void resolveTrackMasks(const std::filesystem::path& root, ImageSequenceTrack& track, bool is_dual) {
            track.mask_paths.assign(track.image_paths.size(), {});
            track.has_masks = false;

            std::vector<std::filesystem::path> candidate_dirs;
            if (is_dual) {
                candidate_dirs.push_back(root / "masks" / track.name);
                candidate_dirs.push_back(root / "mask" / track.name);
                if (track.directory.has_parent_path() && track.directory.parent_path().has_parent_path()) {
                    candidate_dirs.push_back(track.directory.parent_path().parent_path() / "masks" / track.name);
                }
            } else {
                candidate_dirs.push_back(root / "masks");
                candidate_dirs.push_back(root / "mask");
                if (track.directory.has_parent_path())
                    candidate_dirs.push_back(track.directory.parent_path() / "masks");
            }

            std::filesystem::path mask_dir;
            for (const auto& cand : candidate_dirs) {
                std::error_code ec;
                if (core::native_fs::is_directory(cand, ec)) {
                    mask_dir = cand;
                    break;
                }
            }

            // Build lookup of available files inside mask_dir once (O(N) instead of O(6*N) stat syscalls).
            std::unordered_map<std::string, std::filesystem::path> mask_files_by_name;
            if (!mask_dir.empty()) {
                std::error_code ec;
                for (const auto& entry : core::native_fs::directory_iterator(mask_dir, ec)) {
                    if (ec)
                        break;
                    std::error_code f_ec;
                    if (!entry.is_regular_file(f_ec))
                        continue;
                    mask_files_by_name.emplace(core::path_to_utf8(entry.path().filename()), entry.path());
                }
            }

            // Optional static single-file mask fallback (e.g. masks/cam0.png or masks/mask.png).
            std::filesystem::path static_fallback;
            auto check_static = [&](const std::filesystem::path& p) {
                if (!static_fallback.empty())
                    return;
                std::error_code ec;
                if (core::native_fs::is_regular_file(p, ec))
                    static_fallback = p;
            };
            if (!mask_dir.empty()) {
                check_static(mask_dir / "mask.png");
                check_static(mask_dir / "mask.jpg");
            }
            if (is_dual) {
                check_static(root / "masks" / (track.name + ".png"));
                check_static(root / "mask" / (track.name + ".png"));
            } else {
                check_static(root / "mask.png");
                check_static(root / "masks" / "mask.png");
            }

            static constexpr std::array<std::string_view, 4> kMaskExts = {".png", ".jpg", ".jpeg", ".bmp"};
            for (size_t i = 0; i < track.image_paths.size(); ++i) {
                const auto& img_path = track.image_paths[i];
                const auto filename = core::path_to_utf8(img_path.filename());
                const auto stem = core::path_to_utf8(img_path.stem());
                std::filesystem::path found;
                if (!mask_files_by_name.empty()) {
                    // Prefer <filename>.png (e.g., frame_0001.jpg.png), then <stem>.png, then other extensions.
                    for (const auto ext : kMaskExts) {
                        auto it = mask_files_by_name.find(filename + std::string(ext));
                        if (it != mask_files_by_name.end()) {
                            found = it->second;
                            break;
                        }
                    }
                    if (found.empty()) {
                        for (const auto ext : kMaskExts) {
                            auto it = mask_files_by_name.find(stem + std::string(ext));
                            if (it != mask_files_by_name.end()) {
                                found = it->second;
                                break;
                            }
                        }
                    }
                    if (found.empty()) {
                        auto it = mask_files_by_name.find(filename);
                        if (it != mask_files_by_name.end())
                            found = it->second;
                    }
                }
                if (found.empty() && !static_fallback.empty())
                    found = static_fallback;
                if (!found.empty()) {
                    track.mask_paths[i] = std::move(found);
                    track.has_masks = true;
                }
            }
        }

        void probeTrackDimensions(ImageSequenceTrack& track) {
            if (track.image_paths.empty())
                throw std::invalid_argument("Image sequence track has no images");
            const auto [w, h, channels] = core::get_image_info(track.image_paths.front());
            (void)channels;
            if (w <= 0 || h <= 0 || w > 16384 || h > 16384)
                throw std::runtime_error("Invalid image sequence dimensions");
            track.width = w;
            track.height = h;
        }
    } // namespace

    bool isImageSequenceDirectory(const std::filesystem::path& path) {
        std::error_code ec;
        if (path.empty() || !core::native_fs::is_directory(path, ec))
            return false;
        try {
            const auto info = discoverImageSequence(path);
            return info.frame_count >= 2 && !info.tracks.empty();
        } catch (const std::exception&) {
            // LFS-CENSUS-OK(empty-catch): non-sequence directories return false cleanly
            return false;
        }
    }

    ImageSequenceInfo discoverImageSequence(const std::filesystem::path& root) {
        std::error_code ec;
        if (root.empty() || !core::native_fs::is_directory(root, ec))
            throw std::invalid_argument("Image sequence path must be an existing directory");

        ImageSequenceInfo info;
        info.root = root;

        std::array<std::filesystem::path, 2> dual_dirs;
        bool found_dual = false;
        const auto images_dir = root / "images";
        if (core::native_fs::is_directory(images_dir, ec)) {
            if (findNamedDualSubdirs(images_dir, dual_dirs)) {
                found_dual = true;
            } else {
                const auto subdirs = listImageSubdirs(images_dir);
                if (subdirs.size() == 2) {
                    dual_dirs = {subdirs[0], subdirs[1]};
                    found_dual = true;
                }
            }
        }
        if (!found_dual) {
            if (findNamedDualSubdirs(root, dual_dirs)) {
                found_dual = true;
            } else if (listImagesSorted(root).empty()) {
                const auto subdirs = listImageSubdirs(root);
                if (subdirs.size() == 2) {
                    dual_dirs = {subdirs[0], subdirs[1]};
                    found_dual = true;
                }
            }
        }

        if (found_dual) {
            auto files0 = listImagesSorted(dual_dirs[0]);
            auto files1 = listImagesSorted(dual_dirs[1]);
            if (files0.size() < 2 || files1.size() < 2)
                throw std::invalid_argument("Dual-camera image sequence requires at least 2 images per camera");

            // Synchronize pairs: prefer exact filename match, then stem match, then sorted-index match if equal counts.
            std::vector<std::filesystem::path> paired0, paired1;
            {
                std::unordered_map<std::string, std::filesystem::path> map1_name;
                map1_name.reserve(files1.size());
                for (const auto& f : files1)
                    map1_name.emplace(core::path_to_utf8(f.filename()), f);
                for (const auto& f0 : files0) {
                    auto it = map1_name.find(core::path_to_utf8(f0.filename()));
                    if (it != map1_name.end()) {
                        paired0.push_back(f0);
                        paired1.push_back(it->second);
                    }
                }
            }
            if (paired0.size() < 2) {
                paired0.clear();
                paired1.clear();
                std::unordered_map<std::string, std::filesystem::path> map1_stem;
                map1_stem.reserve(files1.size());
                for (const auto& f : files1)
                    map1_stem.emplace(core::path_to_utf8(f.stem()), f);
                for (const auto& f0 : files0) {
                    auto it = map1_stem.find(core::path_to_utf8(f0.stem()));
                    if (it != map1_stem.end()) {
                        paired0.push_back(f0);
                        paired1.push_back(it->second);
                    }
                }
            }
            if (paired0.size() < 2) {
                if (files0.size() != files1.size())
                    throw std::invalid_argument(
                        "Dual-camera image sequence cameras have different frame counts and non-matching filenames");
                paired0 = std::move(files0);
                paired1 = std::move(files1);
            }

            info.tracks.resize(2);
            for (size_t i = 0; i < 2; ++i) {
                info.tracks[i].name = core::path_to_utf8(dual_dirs[i].filename());
                info.tracks[i].directory = dual_dirs[i];
                info.tracks[i].image_paths = (i == 0) ? std::move(paired0) : std::move(paired1);
                probeTrackDimensions(info.tracks[i]);
                resolveTrackMasks(root, info.tracks[i], true);
            }
            info.frame_count = info.tracks[0].image_paths.size();
            return info;
        }

        // Monocular image sequence: prefer root/images if it has direct images, else root itself.
        std::filesystem::path mono_dir;
        std::vector<std::filesystem::path> mono_files;
        if (core::native_fs::is_directory(images_dir, ec)) {
            mono_files = listImagesSorted(images_dir);
            if (mono_files.size() >= 2)
                mono_dir = images_dir;
        }
        if (mono_dir.empty()) {
            mono_files = listImagesSorted(root);
            if (mono_files.size() >= 2)
                mono_dir = root;
        }
        if (mono_dir.empty())
            throw std::invalid_argument(
                "Directory does not contain a supported monocular or dual-camera image sequence (need at least 2 images)");

        info.tracks.resize(1);
        info.tracks[0].name = core::path_to_utf8(mono_dir.filename());
        info.tracks[0].directory = mono_dir;
        info.tracks[0].image_paths = std::move(mono_files);
        probeTrackDimensions(info.tracks[0]);
        resolveTrackMasks(root, info.tracks[0], false);
        info.frame_count = info.tracks[0].image_paths.size();
        return info;
    }

    core::Tensor erodeBinaryMaskU8(const core::Tensor& mask, const int radius) {
        if (!mask.is_valid() || mask.ndim() != 2 || mask.dtype() != core::DataType::UInt8)
            return {};
        const auto cpu = mask.device() == core::Device::CPU ? mask.contiguous() : mask.cpu().contiguous();
        const int h = static_cast<int>(cpu.shape()[0]);
        const int w = static_cast<int>(cpu.shape()[1]);
        if (h <= 0 || w <= 0)
            return {};
        if (radius <= 0) {
            auto out = core::Tensor::empty_unpinned({static_cast<size_t>(h), static_cast<size_t>(w)}, core::DataType::UInt8);
            const uint8_t* src = cpu.ptr<uint8_t>();
            uint8_t* dst = out.ptr<uint8_t>();
            const size_t total = static_cast<size_t>(h) * static_cast<size_t>(w);
            for (size_t i = 0; i < total; ++i)
                dst[i] = src[i] ? uint8_t(255) : uint8_t(0);
            return out;
        }

        const size_t total = static_cast<size_t>(h) * static_cast<size_t>(w);
        const uint8_t* src = cpu.ptr<uint8_t>();
        std::vector<uint8_t> tmp(total, 0);
        auto out = core::Tensor::empty_unpinned({static_cast<size_t>(h), static_cast<size_t>(w)}, core::DataType::UInt8);
        uint8_t* dst = out.ptr<uint8_t>();

        // Separable O(H*W) run-length horizontal then cache-friendly row-major vertical erosion.
        for (int y = 0; y < h; ++y) {
            const uint8_t* row = src + static_cast<size_t>(y) * w;
            uint8_t* dst_row = tmp.data() + static_cast<size_t>(y) * w;
            int run = radius;
            for (int x = 0; x < w; ++x) {
                run = row[x] ? (run + 1) : 0;
                dst_row[x] = (run > radius) ? uint8_t(255) : uint8_t(0);
            }
            run = radius;
            for (int x = w - 1; x >= 0; --x) {
                run = row[x] ? (run + 1) : 0;
                if (run <= radius)
                    dst_row[x] = 0;
            }
        }
        std::vector<int> vrun(static_cast<size_t>(w), radius);
        for (int y = 0; y < h; ++y) {
            const uint8_t* trow = tmp.data() + static_cast<size_t>(y) * w;
            uint8_t* drow = dst + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const int r = trow[x] ? (vrun[x] + 1) : 0;
                vrun[x] = r;
                drow[x] = (r > radius) ? uint8_t(255) : uint8_t(0);
            }
        }
        std::fill(vrun.begin(), vrun.end(), radius);
        for (int y = h - 1; y >= 0; --y) {
            const uint8_t* trow = tmp.data() + static_cast<size_t>(y) * w;
            uint8_t* drow = dst + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const int r = trow[x] ? (vrun[x] + 1) : 0;
                vrun[x] = r;
                if (r <= radius)
                    drow[x] = 0;
            }
        }
        return out;
    }

    void CachedMaskLoader::reset() {
        last_path_.clear();
        last_file_bytes_.clear();
        last_width_ = 0;
        last_height_ = 0;
        last_tensor_ = {};
    }

    core::Tensor CachedMaskLoader::load(const std::filesystem::path& path,
                                        const int target_width,
                                        const int target_height) {
        if (path.empty() || target_width <= 0 || target_height <= 0)
            return {};
        if (last_tensor_.is_valid() && path == last_path_ &&
            target_width == last_width_ && target_height == last_height_) {
            return last_tensor_;
        }

        // Fast exact byte-equality deduplication across per-frame static mask files.
        constexpr uint64_t kMaxCacheBytes = 4ull * 1024 * 1024;
        std::error_code ec;
        const uint64_t file_size = core::native_fs::file_size(path, ec);
        std::vector<uint8_t> raw_bytes;
        bool read_bytes_ok = false;
        if (!ec && file_size > 0 && file_size <= kMaxCacheBytes) {
            std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (input) {
                raw_bytes.resize(static_cast<size_t>(file_size));
                if (input.read(reinterpret_cast<char*>(raw_bytes.data()), static_cast<std::streamsize>(file_size))) {
                    read_bytes_ok = true;
                    if (last_tensor_.is_valid() && target_width == last_width_ && target_height == last_height_ &&
                        raw_bytes.size() == last_file_bytes_.size() &&
                        std::memcmp(raw_bytes.data(), last_file_bytes_.data(), raw_bytes.size()) == 0) {
                        last_path_ = path;
                        return last_tensor_;
                    }
                }
            }
        }

        // Decode mask directly as 1-channel grayscale from already-read bytes when available,
        // avoiding a second disk read and 3-channel RGB expansion.
        unsigned char* data = nullptr;
        int mw = 0, mh = 0, ch = 1;
        if (read_bytes_ok && !raw_bytes.empty()) {
            try {
                auto [gray_ptr, gw, gh] =
                    core::load_image_grayscale_from_memory(raw_bytes.data(), raw_bytes.size());
                data = gray_ptr;
                mw = gw;
                mh = gh;
                ch = 1;
            } catch (const std::exception&) {
                // LFS-CENSUS-OK(empty-catch): The file decoder below handles formats unsupported by the in-memory grayscale decoder.
                data = nullptr;
            }
        }
        if (!data) {
            auto [rgb_ptr, rw, rh, rch] = core::load_image(path, -1, 0);
            data = rgb_ptr;
            mw = rw;
            mh = rh;
            ch = rch;
        }
        if (!data || mw <= 0 || mh <= 0 || ch <= 0) {
            if (data)
                core::free_image(data);
            throw std::runtime_error("Cannot decode mask image: " + core::path_to_utf8(path));
        }

        auto mask = core::Tensor::empty_unpinned({static_cast<size_t>(target_height), static_cast<size_t>(target_width)},
                                                 core::DataType::UInt8);
        uint8_t* dst = mask.ptr<uint8_t>();
        if (mw == target_width && mh == target_height) {
            const size_t total = static_cast<size_t>(mw) * static_cast<size_t>(mh);
            if (ch == 1) {
                for (size_t i = 0; i < total; ++i)
                    dst[i] = data[i] > 127 ? uint8_t(255) : uint8_t(0);
            } else {
                for (size_t i = 0; i < total; ++i)
                    dst[i] = data[i * static_cast<size_t>(ch)] > 127 ? uint8_t(255) : uint8_t(0);
            }
        } else {
            // Conservative box-min downsampling / nearest upsampling so masked regions never shrink.
            const double sx = static_cast<double>(mw) / static_cast<double>(target_width);
            const double sy = static_cast<double>(mh) / static_cast<double>(target_height);
            for (int y = 0; y < target_height; ++y) {
                const int y0 = std::clamp(static_cast<int>(std::floor(y * sy)), 0, mh - 1);
                const int y1 = std::clamp(static_cast<int>(std::ceil((y + 1) * sy)) - 1, y0, mh - 1);
                for (int x = 0; x < target_width; ++x) {
                    const int x0 = std::clamp(static_cast<int>(std::floor(x * sx)), 0, mw - 1);
                    const int x1 = std::clamp(static_cast<int>(std::ceil((x + 1) * sx)) - 1, x0, mw - 1);
                    uint8_t valid = 255;
                    for (int syi = y0; syi <= y1 && valid; ++syi) {
                        for (int sxi = x0; sxi <= x1; ++sxi) {
                            const size_t idx = (static_cast<size_t>(syi) * mw + static_cast<size_t>(sxi)) * static_cast<size_t>(ch);
                            if (data[idx] <= 127) {
                                valid = 0;
                                break;
                            }
                        }
                    }
                    dst[static_cast<size_t>(y) * target_width + static_cast<size_t>(x)] = valid;
                }
            }
        }
        core::free_image(data);

        last_path_ = path;
        last_file_bytes_ = read_bytes_ok ? std::move(raw_bytes) : std::vector<uint8_t>{};
        last_width_ = target_width;
        last_height_ = target_height;
        last_tensor_ = mask;
        return mask;
    }

} // namespace lfs::slam
