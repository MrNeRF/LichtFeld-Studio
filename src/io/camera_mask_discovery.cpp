/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/atomic_output.hpp"
#include "io/camera_mask_resolver.hpp"

#include <charconv>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace lfs::io {

    using lfs::core::param::CameraMaskSpec;

    namespace {
        constexpr std::string_view LENS_PREFIX = "lens";
        constexpr std::string_view CAMERA_PREFIX = "camera_";
        // Capture names the images of a multi-lens rig rig_<frame>_lens<N>.jpg.
        constexpr std::string_view IMAGE_LENS_MARKER = "_lens";

        std::optional<int> positive_number(const std::string_view digits) {
            int value = 0;
            const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
            if (error != std::errc{} || end != digits.data() + digits.size() || value <= 0)
                return std::nullopt;
            return value;
        }

        std::optional<int> number_after_prefix(const std::string_view stem, const std::string_view prefix) {
            return stem.starts_with(prefix) ? positive_number(stem.substr(prefix.size())) : std::nullopt;
        }

        std::optional<int> image_lens(const std::string& lookup_name) {
            const auto stem = lfs::core::path_to_utf8(lfs::core::utf8_to_path(lookup_name).stem());
            const auto marker = stem.rfind(IMAGE_LENS_MARKER);
            return marker == std::string::npos
                       ? std::nullopt
                       : positive_number(std::string_view(stem).substr(marker + IMAGE_LENS_MARKER.size()));
        }

        // Empty when there is no readable manifest; an empty list is a manifest without masks.
        std::optional<std::vector<CameraMaskSpec>> read_manifest(const std::filesystem::path& masks_dir) {
            const auto path = masks_dir / CAMERA_MASKS_MANIFEST;
            if (!safe_is_regular_file(path))
                return std::nullopt;
            std::ifstream file;
            if (!lfs::core::open_file_for_read(path, std::ios::binary, file)) {
                LOG_WARN("Cannot open camera mask list '{}'", lfs::core::path_to_utf8(path));
                return std::nullopt;
            }
            const auto entries = nlohmann::json::parse(file, nullptr, /*allow_exceptions=*/false);
            if (!entries.is_array()) {
                LOG_WARN("Camera mask list '{}' is not a JSON array", lfs::core::path_to_utf8(path));
                return std::nullopt;
            }
            std::vector<CameraMaskSpec> specs;
            for (const auto& entry : entries) {
                if (!entry.is_object() || !entry.contains("camera") || !entry["camera"].is_string() ||
                    !entry.contains("file") || !entry["file"].is_string()) {
                    LOG_WARN("Skipping an entry without camera and file in '{}'", lfs::core::path_to_utf8(path));
                    continue;
                }
                const auto name = entry["file"].get<std::string>();
                const auto relative = lfs::core::utf8_to_path(name).lexically_normal();
                if (relative.empty() || relative.has_root_path() || *relative.begin() == "..") {
                    LOG_WARN("Skipping camera mask '{}' outside '{}'", name, lfs::core::path_to_utf8(masks_dir));
                    continue;
                }
                specs.push_back({.camera = entry["camera"].get<std::string>(), .file = masks_dir / relative});
            }
            return specs;
        }

        // Exports without a manifest name their masks lens<N>.png or camera_<id>.png.
        std::vector<CameraMaskSpec> masks_from_file_names(
            const std::filesystem::path& masks_dir, const std::span<const CameraMaskLayoutEntry> entries) {
            std::set<int> camera_ids;
            std::map<int, std::set<int>> camera_ids_by_lens;
            for (const auto& entry : entries) {
                camera_ids.insert(entry.camera_id);
                if (const auto lens = image_lens(entry.lookup_name))
                    camera_ids_by_lens[*lens].insert(entry.camera_id);
            }
            const auto camera_of_lens = [&](const int lens) -> std::optional<int> {
                // Lens N is not camera N when the first exported frame came from another lens.
                if (!camera_ids_by_lens.empty()) {
                    const auto named = camera_ids_by_lens.find(lens);
                    if (named == camera_ids_by_lens.end() || named->second.size() != 1)
                        return std::nullopt;
                    return *named->second.begin();
                }
                if (camera_ids.size() == 1)
                    return lens == 1 ? std::optional(*camera_ids.begin()) : std::nullopt;
                return lens;
            };

            std::map<int, std::vector<std::filesystem::path>> files_by_camera;
            std::error_code error;
            for (const auto& entry : lfs::core::native_fs::directory_iterator(masks_dir, error)) {
                const auto file = masks_dir / entry.path().filename();
                if (!lfs::core::has_extension(file, ".png"))
                    continue;
                const auto stem = lfs::core::path_to_utf8(file.stem());
                auto camera = number_after_prefix(stem, CAMERA_PREFIX);
                if (const auto lens = number_after_prefix(stem, LENS_PREFIX))
                    camera = camera_of_lens(*lens);
                if (camera && camera_ids.contains(*camera))
                    files_by_camera[*camera].push_back(file);
            }
            if (error)
                LOG_WARN("Cannot list '{}': {}", lfs::core::path_to_utf8(masks_dir), error.message());

            std::vector<CameraMaskSpec> specs;
            for (auto& [camera, files] : files_by_camera) {
                std::ranges::sort(files);
                for (const auto& file : files) {
                    specs.push_back({.camera = camera_ids.size() == 1 ? std::string{} : std::to_string(camera),
                                     .file = file});
                }
            }
            return specs;
        }
    } // namespace

    Result<void> write_camera_masks_manifest(const std::filesystem::path& camera_masks_dir,
                                             const std::span<const CameraMaskSpec> camera_masks) {
        auto entries = nlohmann::ordered_json::array();
        for (const auto& mask : camera_masks) {
            entries.push_back({{"camera", mask.camera},
                               {"file", lfs::core::path_to_utf8(mask.file.filename())}});
        }
        const auto text = entries.dump(2) + "\n";

        ScopedAtomicOutputFile output(camera_masks_dir / CAMERA_MASKS_MANIFEST);
        std::ofstream file;
        if (!lfs::core::open_file_for_write(output.temp_path(), std::ios::binary, file))
            return make_error(ErrorCode::WRITE_FAILURE, "Cannot open the camera mask list for writing", output.temp_path());
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.close();
        if (!file.good())
            return make_error(ErrorCode::WRITE_FAILURE, "Cannot write the camera mask list", output.temp_path());
        return output.commit();
    }

    std::vector<CameraMaskSpec> discover_dataset_camera_masks(
        const std::filesystem::path& dataset_root, const std::span<const CameraMaskLayoutEntry> entries) {
        const auto masks_dir = dataset_root / CAMERA_MASKS_FOLDER;
        if (entries.empty() || !safe_is_directory(masks_dir))
            return {};

        auto candidates = read_manifest(masks_dir);
        if (!candidates)
            candidates = masks_from_file_names(masks_dir, entries);

        // Nobody asked for these masks, so one that does not fit is left out instead of failing the load.
        std::erase_if(*candidates, [&](const CameraMaskSpec& mask) {
            const auto valid = validate_camera_masks_for_layout(
                entries, std::span(&mask, 1), dataset_root, /*check_dimensions=*/true);
            if (!valid)
                LOG_WARN("Skipping camera mask: {}", valid.error().message);
            return !valid;
        });
        if (!candidates->empty()) {
            LOG_INFO("Found {} camera mask(s) in '{}'", candidates->size(), lfs::core::path_to_utf8(masks_dir));
        }
        return std::move(*candidates);
    }

} // namespace lfs::io
