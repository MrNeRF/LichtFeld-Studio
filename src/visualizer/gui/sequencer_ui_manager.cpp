/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/sequencer_ui_manager.hpp"
#include "core/environment.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/panel_input_utils.hpp"
#include "gui/panel_registry.hpp"
#include "gui/rml_sequencer_overlay.hpp"
#include "gui/rotation_gizmo.hpp"
#include "gui/sequencer_export_settings.hpp"
#include "gui/string_keys.hpp"
#include "gui/translation_gizmo.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "io/loader.hpp"
#include "io/video/video_export_options.hpp"
#include "ipc/view_context.hpp"
#include "operation/undo_history.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "scene/viewer_splat_quantize.hpp"
#include "sequencer/interpolation.hpp"
#include "sequencer/keyframe.hpp"
#include "sequencer/reveal_effect_i18n.hpp"
#include "sequencer/reveal_render_state.hpp"
#include "sequencer/timeline_view_math.hpp"
#include "theme/theme.hpp"
#include "training/components/temporal_capture.hpp"
#include "visualizer_impl.hpp"
#include <unordered_set>

#include <RmlUi/Core/StringUtilities.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <compare>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace lfs::vis::gui {

    namespace {
        std::optional<size_t> temporalPreviewFrameCount(const double duration, const float fps) {
            if (!SequencerController::supportsSourcePlaybackDuration(duration))
                return std::nullopt;
            return static_cast<size_t>(std::ceil(duration * fps)) + 1;
        }

        // Compare digit runs without converting them to bounded integers.
        [[nodiscard]] std::strong_ordering compareNumberedFilenames(std::string_view a, std::string_view b) {
            constexpr std::string_view digits = "0123456789";
            while (!a.empty() && !b.empty()) {
                if (digits.contains(a.front()) && digits.contains(b.front())) {
                    const auto a_end = a.find_first_not_of(digits);
                    const auto b_end = b.find_first_not_of(digits);
                    const auto a_run = a.substr(0, a_end);
                    const auto b_run = b.substr(0, b_end);
                    const auto a_number = a_run.substr(std::min(a_run.find_first_not_of('0'), a_run.size()));
                    const auto b_number = b_run.substr(std::min(b_run.find_first_not_of('0'), b_run.size()));
                    if (a_number.size() != b_number.size())
                        return a_number.size() <=> b_number.size();
                    if (a_number != b_number)
                        return a_number <=> b_number;
                    a.remove_prefix(a_run.size());
                    b.remove_prefix(b_run.size());
                } else {
                    if (a.front() != b.front())
                        return a.substr(0, 1) <=> b.substr(0, 1);
                    a.remove_prefix(1);
                    b.remove_prefix(1);
                }
            }
            return a.size() <=> b.size();
        }

        bool isPlyFramePath(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::ranges::transform(ext, ext.begin(), [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return ext == ".ply";
        }

        std::vector<std::filesystem::path> listPlyFrames(const std::filesystem::path& directory, std::error_code& error) {
            std::vector<std::filesystem::path> paths;
            std::filesystem::directory_iterator entry(lfs::core::native_fs::traversal_path(directory), error);
            const std::filesystem::directory_iterator end;
            for (; !error && entry != end; entry.increment(error)) {
                if (!isPlyFramePath(entry->path()))
                    continue;
                const bool regular = entry->is_regular_file(error);
                if (error == std::errc::no_such_file_or_directory)
                    error.clear();
                if (!error && regular)
                    paths.push_back(lfs::core::native_fs::entry_path(directory, entry->path()));
            }
            return paths;
        }

        std::optional<std::pair<std::string, std::string>> numberedPlyStem(const std::filesystem::path& path) {
            if (!isPlyFramePath(path))
                return std::nullopt;
            constexpr std::string_view digits = "0123456789";
            const auto stem = lfs::core::path_to_utf8(path.stem());
            const size_t last = stem.find_last_of(digits);
            if (last == std::string::npos)
                return std::nullopt;
            const size_t non_digit = stem.find_last_not_of(digits, last);
            const size_t first = non_digit == std::string::npos ? 0 : non_digit + 1;
            const auto number = std::string_view(stem).substr(first, last + 1 - first);
            const auto significant = std::min(number.find_first_not_of('0'), number.size());
            return std::pair{stem.substr(0, first) + '/' + stem.substr(last + 1),
                             significant == number.size() ? std::string("0") : std::string(number.substr(significant))};
        }

        nlohmann::json readPlySequenceReference(const std::filesystem::path& directory) {
            constexpr std::streamoff max_metadata_bytes = 1024 * 1024;
            std::ifstream input(lfs::core::native_fs::native_path(directory / "sequence.json"),
                                std::ios::binary | std::ios::ate);
            if (!input)
                return {};
            const auto size = input.tellg();
            if (size <= 0 || size > max_metadata_bytes)
                return {};
            std::string bytes(static_cast<size_t>(size), ' ');
            input.seekg(0);
            if (!input.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
                return {};
            auto metadata = nlohmann::json::parse(bytes, nullptr, false);
            if (!metadata.is_object() || !metadata.contains("frames") ||
                !metadata["frames"].is_array() || metadata["frames"].empty())
                return {};
            if (metadata.contains("type")) {
                if (metadata["type"] != "lichtfeld.splat_sequence")
                    return {};
            } else if (!metadata["frames"].front().is_object() ||
                       !metadata["frames"].front().contains("ply") ||
                       !metadata["frames"].front()["ply"].is_string()) {
                return {};
            }
            return metadata;
        }

        std::optional<float> plySequenceReferenceFps(const nlohmann::json& metadata,
                                                     const std::vector<std::filesystem::path>& frames) {
            if (metadata.is_null() ||
                (metadata.contains("type") && (!metadata.contains("version") || metadata["version"] != 1)) ||
                metadata["frames"].size() != frames.size() ||
                !metadata.contains("fps") || !metadata["fps"].is_number())
                return std::nullopt;
            for (size_t i = 0; i < frames.size(); ++i) {
                const auto& entry = metadata["frames"][i];
                const auto* filename = &entry;
                if (!metadata.contains("type")) {
                    if (!entry.is_object() || !entry.contains("ply"))
                        return std::nullopt;
                    filename = &entry["ply"];
                }
                if (*filename != lfs::core::path_to_utf8(frames[i].filename()))
                    return std::nullopt;
            }
            const auto fps = metadata["fps"].get<float>();
            return std::isfinite(fps) && fps >= MIN_SEQUENCE_FPS && fps <= MAX_SEQUENCE_FPS
                       ? std::optional{fps}
                       : std::nullopt;
        }

        class RevealUndoEntry final : public op::UndoEntry {
        public:
            RevealUndoEntry(SequencerController& controller, std::weak_ptr<void> lifetime,
                            std::optional<sequencer::RevealClip> before, std::optional<sequencer::RevealClip> after,
                            float duration_before, float duration_after)
                : controller_(controller), lifetime_(std::move(lifetime)), generation_(controller.timelineGeneration()), before_(before), after_(after), duration_before_(duration_before), duration_after_(duration_after) {}
            void undo() override { apply(after_, before_, duration_after_, duration_before_); }
            void redo() override { apply(before_, after_, duration_before_, duration_after_); }
            [[nodiscard]] std::string name() const override { return lfs::event::LocalizationManager::getInstance().get("sequencer.change_reveal"); }
            [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this); }

        private:
            void apply(const std::optional<sequencer::RevealClip>& expected, const std::optional<sequencer::RevealClip>& desired,
                       float expected_duration, float desired_duration) {
                if (lifetime_.expired() || controller_.timelineGeneration() != generation_ ||
                    controller_.timeline().revealClip() != expected)
                    throw op::HistoryStaleEntryError(lfs::event::LocalizationManager::getInstance().get("sequencer.reveal_history_stale"));
                const bool restore_duration = controller_.clipDuration() == expected_duration;
                if (auto restored = controller_.setRevealClip(desired, true); !restored)
                    throw op::HistoryStaleEntryError(std::string(restored.error().user_message()));
                if (restore_duration && desired_duration != expected_duration)
                    controller_.setClipDuration(desired_duration);
            }
            SequencerController& controller_;
            std::weak_ptr<void> lifetime_;
            uint64_t generation_;
            std::optional<sequencer::RevealClip> before_, after_;
            float duration_before_, duration_after_;
        };

        [[nodiscard]] bool sameKeyframe(const sequencer::Keyframe& lhs, const sequencer::Keyframe& rhs) {
            return lhs.id == rhs.id && lhs.time == rhs.time && lhs.position == rhs.position &&
                   lhs.rotation == rhs.rotation && lhs.focal_length_mm == rhs.focal_length_mm &&
                   lhs.easing == rhs.easing && lhs.is_loop_point == rhs.is_loop_point;
        }

        class KeyframeChangeUndoEntry final : public op::UndoEntry {
        public:
            KeyframeChangeUndoEntry(SequencerController& controller, std::weak_ptr<void> lifetime,
                                    std::optional<sequencer::Keyframe> before,
                                    std::optional<sequencer::Keyframe> after,
                                    const float duration_before, const std::string_view action_name)
                : controller_(controller), lifetime_(std::move(lifetime)), before_(std::move(before)), after_(std::move(after)), id_(before_ ? before_->id : after_->id), duration_before_(duration_before), duration_after_(controller.clipDuration()), action_name_(action_name) {}

            void undo() override { apply(after_, before_, duration_after_, duration_before_); }
            void redo() override { apply(before_, after_, duration_before_, duration_after_); }
            [[nodiscard]] std::string name() const override { return std::string(action_name_); }
            [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this); }

        private:
            void apply(const std::optional<sequencer::Keyframe>& expected,
                       const std::optional<sequencer::Keyframe>& desired,
                       const float expected_duration, const float desired_duration) {
                if (lifetime_.expired())
                    throw op::HistoryStaleEntryError("Sequencer is no longer available");
                const auto* current = controller_.timeline().getKeyframeById(id_);
                if ((expected && (!current || !sameKeyframe(*current, *expected))) || (!expected && current))
                    throw op::HistoryStaleEntryError("Keyframe changed since the recorded change");

                const bool restore_duration = controller_.clipDuration() == expected_duration;
                if (desired) {
                    if (!current)
                        controller_.addKeyframe(*desired);
                    *controller_.timeline().getKeyframeById(id_) = *desired;
                    controller_.commitKeyframeTimeById(id_);
                } else {
                    controller_.removeKeyframeById(id_);
                }
                if (restore_duration && desired_duration != expected_duration)
                    controller_.setClipDuration(desired_duration);
                lfs::core::events::state::KeyframeListChanged{
                    .count = controller_.timeline().realKeyframeCount()}
                    .emit();
            }

            SequencerController& controller_;
            std::weak_ptr<void> lifetime_;
            std::optional<sequencer::Keyframe> before_;
            std::optional<sequencer::Keyframe> after_;
            sequencer::KeyframeId id_;
            float duration_before_;
            float duration_after_;
            std::string_view action_name_;
        };

        class KeyframeTimeUndoEntry final : public op::UndoEntry {
        public:
            KeyframeTimeUndoEntry(SequencerController& controller, std::weak_ptr<void> lifetime,
                                  const sequencer::KeyframeId id, const float before, const float after)
                : controller_(controller), lifetime_(std::move(lifetime)), generation_(controller.timelineGeneration()), id_(id), before_(before), after_(after) {}

            void undo() override { apply(after_, before_); }
            void redo() override { apply(before_, after_); }
            [[nodiscard]] std::string name() const override { return "Edit Keyframe Time"; }
            [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this); }

        private:
            void apply(const float expected, const float desired) {
                if (lifetime_.expired() || controller_.timelineGeneration() != generation_)
                    throw op::HistoryStaleEntryError("Sequencer timeline is no longer available");
                const auto* keyframe = controller_.timeline().getKeyframeById(id_);
                if (!keyframe || keyframe->is_loop_point || keyframe->time != expected)
                    throw op::HistoryStaleEntryError("Keyframe time changed since the recorded edit");
                controller_.setKeyframeTimeById(id_, desired);
                lfs::core::events::state::KeyframeListChanged{
                    .count = controller_.timeline().realKeyframeCount()}
                    .emit();
            }

            SequencerController& controller_;
            std::weak_ptr<void> lifetime_;
            uint64_t generation_;
            sequencer::KeyframeId id_;
            float before_;
            float after_;
        };

        class KeyframeEasingUndoEntry final : public op::UndoEntry {
        public:
            KeyframeEasingUndoEntry(SequencerController& controller, std::weak_ptr<void> lifetime,
                                    sequencer::Keyframe before, const sequencer::EasingType after)
                : controller_(controller), lifetime_(std::move(lifetime)), before_(std::move(before)), after_(after) {}

            void undo() override { apply(after_, before_.easing); }
            void redo() override { apply(before_.easing, after_); }
            [[nodiscard]] std::string name() const override { return "Set Keyframe Easing"; }
            [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this); }

        private:
            void apply(const sequencer::EasingType expected, const sequencer::EasingType desired) {
                if (lifetime_.expired())
                    throw op::HistoryStaleEntryError("Sequencer is no longer available");
                const auto* current = controller_.timeline().getKeyframeById(before_.id);
                auto expected_key = before_;
                expected_key.easing = expected;
                if (!current || !sameKeyframe(*current, expected_key))
                    throw op::HistoryStaleEntryError("Keyframe changed since the recorded easing edit");
                if (!controller_.setKeyframeEasingById(before_.id, desired))
                    throw op::HistoryStaleEntryError("Could not restore keyframe easing");
                lfs::core::events::state::KeyframeListChanged{
                    .count = controller_.timeline().realKeyframeCount()}
                    .emit();
            }

            SequencerController& controller_;
            std::weak_ptr<void> lifetime_;
            sequencer::Keyframe before_;
            sequencer::EasingType after_;
        };

        class ClipDurationUndoEntry final : public op::UndoEntry {
        public:
            ClipDurationUndoEntry(SequencerController& controller, std::weak_ptr<void> lifetime,
                                  const float before, const float after)
                : controller_(controller), lifetime_(std::move(lifetime)), generation_(controller.timelineGeneration()), before_(before), after_(after) {}

            void undo() override { apply(after_, before_); }
            void redo() override { apply(before_, after_); }
            [[nodiscard]] std::string name() const override { return "Edit Clip Duration"; }
            [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this); }

        private:
            void apply(const float expected, const float desired) {
                if (lifetime_.expired() || controller_.timelineGeneration() != generation_)
                    throw op::HistoryStaleEntryError("Sequencer timeline is no longer available");
                if (controller_.clipDuration() != expected || desired < controller_.timeline().realEndTime())
                    throw op::HistoryStaleEntryError("Timeline changed since the recorded duration edit");
                controller_.setClipDuration(desired);
                lfs::core::events::state::KeyframeListChanged{
                    .count = controller_.timeline().realKeyframeCount()}
                    .emit();
            }

            SequencerController& controller_;
            std::weak_ptr<void> lifetime_;
            uint64_t generation_;
            float before_;
            float after_;
        };

        constexpr size_t MIN_PATH_RENDER_SAMPLES = 128;
        constexpr size_t MAX_PATH_RENDER_SAMPLES = 4096;
        constexpr float PATH_SAMPLES_PER_VIEWPORT_PIXEL = 2.0f;
        constexpr uint32_t PLY_SEQUENCE_CACHE_MAGIC = 0x4C465351; // "LFSQ"
        constexpr uint32_t PLY_SEQUENCE_CACHE_VERSION = 1;
        constexpr int PIP_PREVIEW_LONG_SIDE = 320;

        struct PipPreviewSize {
            int width = PIP_PREVIEW_LONG_SIDE;
            int height = 180;
        };

        [[nodiscard]] PipPreviewSize pipPreviewSize(int out_w, int out_h) {
            out_w = std::max(out_w, 1);
            out_h = std::max(out_h, 1);
            int width;
            int height;
            if (out_w >= out_h) {
                width = PIP_PREVIEW_LONG_SIDE;
                height = static_cast<int>(std::lround(
                    static_cast<double>(PIP_PREVIEW_LONG_SIDE) * static_cast<double>(out_h) /
                    static_cast<double>(out_w)));
            } else {
                height = PIP_PREVIEW_LONG_SIDE;
                width = static_cast<int>(std::lround(
                    static_cast<double>(PIP_PREVIEW_LONG_SIDE) * static_cast<double>(out_w) /
                    static_cast<double>(out_h)));
            }
            const auto even = [](const int value) { return std::max(2, value & ~1); };
            return {even(width), even(height)};
        }

        struct PlySequenceCacheHeader {
            uint32_t magic = PLY_SEQUENCE_CACHE_MAGIC;
            uint32_t version = PLY_SEQUENCE_CACHE_VERSION;
            uint64_t source_size = 0;
            int64_t source_mtime_ns = 0;
            uint64_t source_key = 0;
        };

        [[nodiscard]] uint64_t fnv1a64(std::string_view text) {
            uint64_t hash = 14695981039346656037ull;
            for (const unsigned char c : text) {
                hash ^= static_cast<uint64_t>(c);
                hash *= 1099511628211ull;
            }
            return hash;
        }

        [[nodiscard]] int64_t fileTimeNs(const std::filesystem::path& path) {
            std::error_code ec;
            const auto write_time = lfs::core::native_fs::last_write_time(path, ec);
            if (ec)
                return 0;
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       write_time.time_since_epoch())
                .count();
        }

        [[nodiscard]] std::filesystem::path stableAbsolutePath(const std::filesystem::path& path) {
            std::error_code ec;
            auto absolute = lfs::core::native_fs::weakly_canonical(path, ec);
            if (!ec && !absolute.empty())
                return absolute;
            absolute = std::filesystem::absolute(path, ec);
            return ec ? path : absolute;
        }

        [[nodiscard]] std::filesystem::path plySequenceCacheRoot() {
#ifdef _WIN32
            if (const auto local_app_data = lfs::core::environment::value("LOCALAPPDATA")) {
                return lfs::core::utf8_to_path(*local_app_data) / "LichtFeld" / "ply_sequence_cache";
            }
            if (const auto temp = lfs::core::environment::value("TEMP")) {
                return lfs::core::utf8_to_path(*temp) / "LichtFeld" / "ply_sequence_cache";
            }
            return std::filesystem::path("C:/Temp/LichtFeld/ply_sequence_cache");
#else
            if (const auto xdg_cache = lfs::core::environment::value("XDG_CACHE_HOME")) {
                return lfs::core::utf8_to_path(*xdg_cache) / "lichtfeld" / "ply_sequence_cache";
            }
            if (const auto home = lfs::core::environment::value("HOME")) {
                return lfs::core::utf8_to_path(*home) / ".cache" / "lichtfeld" / "ply_sequence_cache";
            }
            return lfs::core::native_fs::temp_directory_path() / "lichtfeld" / "ply_sequence_cache";
#endif
        }

        [[nodiscard]] std::optional<PlySequenceCacheHeader> makePlySequenceCacheHeader(
            const std::filesystem::path& source_path) {
            std::error_code ec;
            const uint64_t source_size = lfs::core::native_fs::file_size(source_path, ec);
            if (ec)
                return std::nullopt;

            const auto absolute = stableAbsolutePath(source_path);
            const int64_t source_mtime_ns = fileTimeNs(source_path);
            const std::string key_text = std::format("{}|{}|{}",
                                                     lfs::core::path_to_utf8(absolute),
                                                     source_size,
                                                     source_mtime_ns);
            return PlySequenceCacheHeader{
                .magic = PLY_SEQUENCE_CACHE_MAGIC,
                .version = PLY_SEQUENCE_CACHE_VERSION,
                .source_size = source_size,
                .source_mtime_ns = source_mtime_ns,
                .source_key = fnv1a64(key_text)};
        }

        [[nodiscard]] std::filesystem::path plySequenceCachePath(
            const PlySequenceCacheHeader& header) {
            return plySequenceCacheRoot() / std::format("{:016x}.lfs_splat", header.source_key);
        }

        [[nodiscard]] bool cacheHeaderMatches(const PlySequenceCacheHeader& actual,
                                              const PlySequenceCacheHeader& expected) {
            return actual.magic == PLY_SEQUENCE_CACHE_MAGIC &&
                   actual.version == PLY_SEQUENCE_CACHE_VERSION &&
                   actual.source_size == expected.source_size &&
                   actual.source_mtime_ns == expected.source_mtime_ns &&
                   actual.source_key == expected.source_key;
        }

        [[nodiscard]] std::unique_ptr<lfs::core::SplatData> loadPlySequenceCache(
            const std::filesystem::path& source_path,
            const lfs::io::SplatTensorAllocator& allocator,
            std::string& error) {
            const auto expected_header = makePlySequenceCacheHeader(source_path);
            if (!expected_header) {
                error = "source metadata unavailable";
                return nullptr;
            }

            const auto cache_path = plySequenceCachePath(*expected_header);
            std::ifstream file;
            if (!lfs::core::open_file_for_read(cache_path, std::ios::binary, file)) {
                error = "cache miss";
                return nullptr;
            }

            PlySequenceCacheHeader actual_header{};
            file.read(reinterpret_cast<char*>(&actual_header), sizeof(actual_header));
            if (!file || !cacheHeaderMatches(actual_header, *expected_header)) {
                error = "stale cache";
                std::error_code ec;
                lfs::core::native_fs::remove(cache_path, ec);
                return nullptr;
            }

            try {
                auto model = std::make_unique<lfs::core::SplatData>();
                model->deserialize(file, allocator);
                if (!file) {
                    error = "truncated cache";
                    std::error_code ec;
                    lfs::core::native_fs::remove(cache_path, ec);
                    return nullptr;
                }
                return model;
            } catch (const std::exception& e) {
                error = e.what();
                std::error_code ec;
                lfs::core::native_fs::remove(cache_path, ec);
                return nullptr;
            }
        }

        [[nodiscard]] bool writePlySequenceCache(const std::filesystem::path& source_path,
                                                 const lfs::core::SplatData& model,
                                                 std::string& error) {
            const auto header = makePlySequenceCacheHeader(source_path);
            if (!header) {
                error = "source metadata unavailable";
                return false;
            }

            const auto cache_path = plySequenceCachePath(*header);
            std::error_code ec;
            lfs::core::native_fs::create_directories(cache_path.parent_path(), ec);
            if (ec) {
                error = ec.message();
                return false;
            }

            auto tmp_path = cache_path;
            tmp_path += ".tmp";
            std::ofstream file;
            if (!lfs::core::open_file_for_write(tmp_path,
                                                std::ios::binary | std::ios::trunc,
                                                file)) {
                error = "open failed";
                return false;
            }

            try {
                file.write(reinterpret_cast<const char*>(&*header), sizeof(*header));
                model.serialize(file);
            } catch (const std::exception& e) {
                error = e.what();
                lfs::core::native_fs::remove(tmp_path, ec);
                return false;
            }
            file.close();
            if (!file) {
                error = "write failed";
                lfs::core::native_fs::remove(tmp_path, ec);
                return false;
            }

            lfs::core::native_fs::remove(cache_path, ec);
            ec.clear();
            lfs::core::native_fs::rename(tmp_path, cache_path, ec);
            if (ec) {
                error = ec.message();
                lfs::core::native_fs::remove(tmp_path, ec);
                return false;
            }
            return true;
        }

    } // namespace

    SequencerUIManager::SequencerUIManager(VisualizerImpl* viewer, panels::SequencerUIState& ui_state,
                                           gui::RmlUIManager* rml_manager)
        : viewer_(viewer),
          ui_state_(ui_state),
          panel_(std::make_unique<RmlSequencerPanel>(controller_, ui_state_, rml_manager)),
          overlay_(std::make_unique<RmlSequencerOverlay>(controller_, rml_manager)),
          scene_sync_(std::make_unique<KeyframeSceneSync>(controller_, viewer)) {
        controller_.setRevealCommitCallback([this](auto before, auto after, float duration_before, float duration_after) {
            if (!op::undoHistory().isPlaybackActive())
                op::undoHistory().push(std::make_unique<RevealUndoEntry>(controller_, history_lifetime_, before, after, duration_before, duration_after));
        });
        controller_.setKeyframeRemovedCallback([this](const sequencer::Keyframe& keyframe, const float duration_before) {
            auto& history = op::undoHistory();
            if (!history.isPlaybackActive())
                history.push(std::make_unique<KeyframeChangeUndoEntry>(controller_, history_lifetime_, keyframe,
                                                                       std::nullopt, duration_before, "Delete Keyframe"));
        });
        controller_.setKeyframeTimeCommitCallback([this](const sequencer::KeyframeId id,
                                                         const float before, const float after) {
            if (!op::undoHistory().isPlaybackActive())
                op::undoHistory().push(std::make_unique<KeyframeTimeUndoEntry>(
                    controller_, history_lifetime_, id, before, after));
        });
        controller_.setKeyframeEasingChangedCallback([this](const sequencer::Keyframe& before, const sequencer::EasingType after) {
            auto& history = op::undoHistory();
            if (!history.isPlaybackActive())
                history.push(std::make_unique<KeyframeEasingUndoEntry>(controller_, history_lifetime_, before, after));
        });
        controller_.setClipDurationCommitCallback([this](const float before, const float after) {
            if (!op::undoHistory().isPlaybackActive())
                op::undoHistory().push(std::make_unique<ClipDurationUndoEntry>(
                    controller_, history_lifetime_, before, after));
        });
    }

    SequencerUIManager::~SequencerUIManager() {
        controller_.setRevealCommitCallback({});
        controller_.setKeyframeRemovedCallback({});
        controller_.setKeyframeTimeCommitCallback({});
        controller_.setKeyframeEasingChangedCallback({});
        controller_.setClipDurationCommitCallback({});

        stopPlySequenceStreaming();
    }

    float SequencerUIManager::timelineZoom() const {
        return panel_ ? panel_->zoomLevel() : 1.0f;
    }

    float SequencerUIManager::timelinePan() const {
        return panel_ ? panel_->panOffset() : 0.0f;
    }

    void SequencerUIManager::setTimelineView(const float zoom, const float pan) {
        if (panel_)
            panel_->setTimelineView(zoom, pan);
    }

    void SequencerUIManager::destroyGraphicsResources() {
        stopPlySequenceStreaming();
        last_ply_sequence_frame_ = std::nullopt;
        loaded_ply_sequence_frames_.clear();
        if (panel_)
            panel_->destroyGraphicsResources();
        if (overlay_)
            overlay_->destroyGraphicsResources();
        pip_texture_.reset();
        pip_initialized_ = false;
        pip_last_key_.reset();
        pip_needs_update_ = true;
        line_renderer_.destroyResources();
        film_strip_.destroyGraphicsResources();
    }

    void SequencerUIManager::reloadRmlResources() {
        if (panel_)
            panel_->reloadResources();
        if (overlay_)
            overlay_->reloadResources();
        pip_needs_update_ = true;
    }

    void SequencerUIManager::setSequencerEnabled(const bool enabled) {
        if (enabled)
            return;

        if (panel_)
            panel_->clearPendingComposite();

        if (ui_state_.show_pip_preview)
            ui_state_.show_pip_preview = false;

        viewport_edit_mode_ = SequencerViewportEditMode::None;
        keyframe_gizmo_active_ = false;
        pip_last_key_.reset();
        pip_needs_update_ = true;
        last_panel_frame_time_ = std::chrono::steady_clock::now();
        endViewportKeyframeEdit();
    }

    void SequencerUIManager::beginViewportKeyframeEdit(const size_t keyframe_index) {
        const auto* const keyframe = controller_.timeline().getKeyframe(keyframe_index);
        if (!keyframe || keyframe->is_loop_point)
            return;

        controller_.selectKeyframe(keyframe_index);
        if (auto* sm = viewer_->getSceneManager())
            sm->clearSelection();
        viewport_keyframe_edit_snapshot_ = *keyframe;
        viewport_edit_mode_ = SequencerViewportEditMode::None;
        keyframe_gizmo_active_ = false;
        edit_entered_mouse_down_ = true;
    }

    void SequencerUIManager::endViewportKeyframeEdit() {
        viewport_keyframe_edit_snapshot_ = std::nullopt;
        if (overlay_)
            overlay_->hideEditOverlay();
    }

    sequencer::CameraState SequencerUIManager::currentViewportCameraState() const {
        const auto& cam = viewer_->getViewport().camera;
        auto* const rm = viewer_->getRenderingManager();

        return {
            .position = cam.t,
            .rotation = glm::quat_cast(cam.R),
            .focal_length_mm = rm ? rm->getFocalLengthMm() : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM};
    }

    void SequencerUIManager::restoreViewportCameraState(const sequencer::CameraState& state) const {
        auto& vp = viewer_->getViewport();
        vp.setViewMatrix(glm::mat3_cast(state.rotation), state.position);

        if (auto* const rm = viewer_->getRenderingManager()) {
            rm->setFocalLength(state.focal_length_mm);
            rm->markCameraPoseChanged();
        }
    }

    void SequencerUIManager::addKeyframeFromView(const Viewport& source, const std::optional<float> requested_time) {
        using namespace lfs::core::events;
        const auto& cam = source.camera;
        const float time = std::max(requested_time.value_or(controller_.playhead()), 0.0f);
        const glm::vec3 position = cam.t;
        const glm::quat rotation = glm::quat_cast(cam.R);

        auto* const rm = viewer_->getRenderingManager();
        const float focal_mm = rm ? rm->getFocalLengthMm() : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;

        // Match Blender / After Effects / Maya: clicking + at a time that already has a
        // keyframe overwrites that keyframe with the current pose instead of stacking.
        constexpr float REPLACE_EPSILON_S = 0.01f;
        const auto& keyframes = controller_.timeline().keyframes();
        // Adding beyond the clip extends it even within the replacement tolerance.
        const auto existing = time > controller_.timeline().clipDuration()
                                  ? keyframes.end()
                                  : std::find_if(keyframes.begin(), keyframes.end(),
                                                 [time](const lfs::sequencer::Keyframe& kf) {
                                                     return !kf.is_loop_point &&
                                                            std::abs(kf.time - time) < REPLACE_EPSILON_S;
                                                 });
        const float duration_before = controller_.clipDuration();
        std::optional<sequencer::Keyframe> before;
        sequencer::KeyframeId edited_id;
        if (existing != keyframes.end()) {
            before = *existing;
            edited_id = existing->id;
            LOG_INFO("Replaced keyframe {} at t={:.3f}s instead of adding a new one", existing->id, time);
            controller_.updateKeyframeById(existing->id, position, rotation, focal_mm);
        } else {
            lfs::sequencer::Keyframe kf;
            kf.time = time;
            kf.position = position;
            kf.rotation = rotation;
            kf.focal_length_mm = focal_mm;
            edited_id = controller_.addKeyframeAtTime(kf, time);
        }
        recordKeyframeAddition(std::move(before), edited_id, duration_before);
        state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
    }

    bool SequencerUIManager::captureKeyframeFromView(const Viewport& source) {
        if (controller_.isPlaying() || controller_.state() == PlaybackState::SCRUBBING || isTimelineGestureActive())
            return false;
        constexpr float step = 0.5f;
        constexpr float occupied_epsilon = 0.01f;
        float time = controller_.playhead();
        // Sorted keys allow a bounded linear scan, including dense/dragged keys.
        // Never replace an existing pose through the acquisition command.
        for (const auto& key : controller_.timeline().keyframes()) {
            if (key.is_loop_point)
                continue;
            if (key.time > time + occupied_epsilon)
                break;
            if (std::abs(key.time - time) <= occupied_epsilon)
                time += step;
        }
        if (!std::isfinite(time) || time > sequencer::MAX_SEQUENCER_TIME_SECONDS - step)
            return false;
        sequencer::Keyframe key;
        key.time = time;
        key.position = source.camera.t;
        key.rotation = glm::quat_cast(source.camera.R);
        const auto* rendering = viewer_->getRenderingManager();
        key.focal_length_mm = rendering ? rendering->getFocalLengthMm() : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
        const float duration_before = controller_.clipDuration();
        const auto id = controller_.addKeyframeAtTime(key, time);
        deselectKeyframe();
        controller_.setClipDuration(std::max(controller_.clipDuration(), time + step));
        controller_.seek(time + step); // move only the playhead, never the camera
        const float visible_duration = panel_->getDisplayEndTime();
        const float pan = panel_->panOffset();
        if (controller_.playhead() < pan || controller_.playhead() > pan + visible_duration)
            panel_->setTimelineView(panel_->zoomLevel(), std::max(0.0f, controller_.playhead() - visible_duration * 0.8f));
        recordKeyframeAddition(std::nullopt, id, duration_before);
        lfs::core::events::state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
        return true;
    }

    bool SequencerUIManager::updateSelectedKeyframeFromView(const Viewport& source) {
        const auto selected = controller_.selectedKeyframeId();
        if (!selected || controller_.isPlaying() || controller_.state() == PlaybackState::SCRUBBING || isTimelineGestureActive())
            return false;
        viewport_edit_mode_ = SequencerViewportEditMode::None;
        keyframe_gizmo_active_ = false;
        endViewportKeyframeEdit();
        const auto* rendering = viewer_->getRenderingManager();
        if (!updateKeyframeFromView(*selected, {.position = source.camera.t,
                                                .rotation = glm::quat_cast(source.camera.R),
                                                .focal_length_mm = rendering ? rendering->getFocalLengthMm() : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM}))
            return false;
        ui_state_.follow_playback = false;
        lfs::core::events::state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
        return true;
    }

    bool SequencerUIManager::deselectKeyframe() {
        const bool had_selection = controller_.hasSelection();
        // Leaving keyframe editing must not snap a free camera back to the path.
        ui_state_.follow_playback = false;
        viewport_edit_mode_ = SequencerViewportEditMode::None;
        keyframe_gizmo_active_ = false;
        endViewportKeyframeEdit();
        panel_->clearKeyframeSelection();
        keyframe_navigation_boundary_.reset();
        if (had_selection)
            if (auto* scene = viewer_->getSceneManager())
                scene->clearSelection();
        return had_selection;
    }

    bool SequencerUIManager::removeSelectedKeyframe() {
        // Selection by a stable keyframe ID is mandatory; no nearest-time fallback.
        const auto selected = controller_.selectedKeyframeId();
        if (!selected)
            return false;
        deselectKeyframe();
        if (!controller_.removeKeyframeById(*selected))
            return false;
        lfs::core::events::state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
        return true;
    }

    bool SequencerUIManager::selectAdjacentKeyframe(const int direction, Viewport* target) {
        if (direction != 1 && direction != -1)
            return false;
        if (keyframe_navigation_boundary_ && !controller_.hasSelection()) {
            const auto boundary = *keyframe_navigation_boundary_;
            if (boundary.timeline_revision == controller_.timelineRevision() &&
                boundary.selection_revision == controller_.selectionRevision() &&
                boundary.playhead == controller_.playhead()) {
                if (direction == boundary.direction)
                    return false;
                keyframe_navigation_boundary_.reset();
                if (const auto index = controller_.timeline().findKeyframeIndex(boundary.id))
                    return scene_sync_->goToKeyframe(*index, target);
            }
        }
        keyframe_navigation_boundary_.reset();
        const auto index = controller_.adjacentKeyframeIndex(direction);
        if (!index) {
            const auto selected = controller_.selectedKeyframeId();
            if (!selected)
                return false;
            deselectKeyframe();
            keyframe_navigation_boundary_ = KeyframeNavigationBoundary{
                *selected, direction, controller_.playhead(), controller_.timelineRevision(), controller_.selectionRevision()};
            return true;
        }
        endViewportKeyframeEdit();
        panel_->clearKeyframeSelection();
        return scene_sync_->goToKeyframe(*index, target);
    }

    void SequencerUIManager::setupEvents() {
        using namespace lfs::core::events;

        ui::RenderSettingsChanged::when([this](const auto& event) {
            if (event.equirectangular)
                ui_state_.equirectangular = *event.equirectangular;
        });

        cmd::SequencerAddKeyframe::when([this](const auto& event) {
            addKeyframeFromView(viewer_->getViewport(), event.time);
        });

        cmd::SequencerUpdateKeyframe::when([this](const auto&) {
            if (!controller_.hasSelection())
                return;
            const auto& cam = viewer_->getViewport().camera;
            auto* const rm = viewer_->getRenderingManager();
            const float focal_mm = rm ? rm->getFocalLengthMm() : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
            updateKeyframeFromView(*controller_.selectedKeyframeId(),
                                   {.position = cam.t,
                                    .rotation = glm::quat_cast(cam.R),
                                    .focal_length_mm = focal_mm});
            if (viewport_keyframe_edit_snapshot_.has_value() &&
                controller_.selectedKeyframeId().has_value() &&
                *controller_.selectedKeyframeId() ==
                    viewport_keyframe_edit_snapshot_->id) {
                viewport_keyframe_edit_snapshot_->position = cam.t;
                viewport_keyframe_edit_snapshot_->rotation =
                    glm::quat_cast(cam.R);
                viewport_keyframe_edit_snapshot_->focal_length_mm = focal_mm;
            } else {
                endViewportKeyframeEdit();
            }
            state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
        });

        cmd::SequencerGoToKeyframe::when([this](const auto&) {
            endViewportKeyframeEdit();
        });

        cmd::SequencerPlayPause::when([this](const auto&) {
            controller_.togglePlayPause();
        });

        cmd::SequencerLoadPlySequence::when([this](const auto& event) {
            (void)loadPlySequenceFromDirectory(lfs::core::utf8_to_path(event.directory), event.fps, true);
        });

        state::KeyframeListChanged::when([this](const auto&) {
            film_strip_.invalidateAll();
        });

        // File → New Project (and any dataset swap) emits SceneCleared. Drop the camera path
        // and film-strip thumbs by wiping the timeline; the keyframes belong to the old scene.
        state::SceneCleared::when([this](const auto&) {
            const bool temporal_preview = temporal_playback_range_.has_value();
            temporal_frame_seconds_.clear();
            temporal_camera_generation_.reset();
            temporal_scene_generation_.reset();
            temporal_playback_range_.reset();
            temporal_target_.reset();
            temporal_positions_.clear();
            source_previews_.clear();
            last_timeline_playhead_.reset();
            object_tick_.reset();
            ++source_transport_revision_;
            has_visible_temporal_splats_ = false;
            if (auto* rendering = viewer_->getRenderingManager())
                rendering->setTemporalSplatTime(std::nullopt);
            last_temporal_camera_ = -1;
            controller_.setTemporalCaptureActive(false);
            if (!temporal_preview && controller_.timeline().realKeyframeCount() == 0 &&
                !controller_.timeline().hasAnimationClip() &&
                !controller_.timeline().revealClip() &&
                !controller_.hasPlySequence())
                return;
            stopPlySequenceStreaming();
            controller_.clear();
            last_ply_sequence_frame_ = std::nullopt;
            loaded_ply_sequence_frames_.clear();
            film_strip_.invalidateAll();
            state::KeyframeListChanged{.count = 0}.emit();
        });

        ui::NodeSelected::when([this](const auto& e) {
            temporal_scene_generation_.reset();
            synchronizeTemporalCapturePreview();
            applyTemporalCaptureFrame();
            if (e.type != "KEYFRAME") {
                viewport_edit_mode_ = SequencerViewportEditMode::None;
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
            }
        });

        scene_sync_->setupEvents();
    }

    void SequencerUIManager::setFloating(const bool floating) {
        if (panel_)
            panel_->setFloating(floating);
    }

    float SequencerUIManager::preferredFloatingHeight() const {
        const float dp = std::max(1.0f, getThemeDpiScale());
        // #floating-header min-height + margin-bottom + #panel.is-floating padding-top
        const float header_h = (28.0f + 6.0f + 10.0f) * dp;
        const float strip_h =
            ui_state_.show_film_strip ? FilmStripRenderer::STRIP_HEIGHT * dp : 0.0f;
        return (panel_config::HEIGHT + panel_config::EASING_STRIPE_HEIGHT) * dp + header_h +
               strip_h;
    }

    void SequencerUIManager::render(const UIContext& ctx, const ViewportLayout& viewport,
                                    const float panel_x, const float panel_y,
                                    const float panel_width, const float panel_height,
                                    const PanelInputState& panel_input) {
        const auto* const gui = viewer_->getGuiManager();
        const bool sequencer_enabled = gui && gui->panelLayout().isShowSequencer();
        if (!sequencer_enabled) {
            setSequencerEnabled(false);
            return;
        }

        if (ui_state_.equirectangular != last_equirectangular_) {
            last_equirectangular_ = ui_state_.equirectangular;
            film_strip_.invalidateAll();
        }

        const auto& sdl_buf = viewer_->getWindowManager()->frameInput();
        lfs::vis::PanelInputState overlay_input;
        overlay_input.mouse_x = sdl_buf.mouse_x;
        overlay_input.mouse_y = sdl_buf.mouse_y;
        overlay_input.mouse_down[0] = sdl_buf.mouse_down[0];
        overlay_input.mouse_down[1] = sdl_buf.mouse_down[1];
        overlay_input.mouse_clicked[0] = sdl_buf.mouse_clicked[0];
        overlay_input.mouse_clicked[1] = sdl_buf.mouse_clicked[1];
        overlay_input.mouse_released[0] = sdl_buf.mouse_released[0];
        overlay_input.mouse_released[1] = sdl_buf.mouse_released[1];
        overlay_input.key_ctrl = (sdl_buf.key_mods & SDL_KMOD_CTRL) != 0;
        overlay_input.key_shift = (sdl_buf.key_mods & SDL_KMOD_SHIFT) != 0;
        overlay_input.key_alt = (sdl_buf.key_mods & SDL_KMOD_ALT) != 0;
        overlay_input.key_super = (sdl_buf.key_mods & SDL_KMOD_GUI) != 0;
        overlay_input.input_events = sdl_buf.input_events;
        for (auto sc : sdl_buf.keys_pressed)
            overlay_input.keys_pressed.push_back(static_cast<int>(sc));

        renderKeyframeEditOverlay(viewport);
        overlay_->processInput(overlay_input);
        handleOverlayActions();

        const bool overlay_active = overlay_->wantsInput() ||
                                    overlay_->isMouseOverEditOverlay(sdl_buf.mouse_x, sdl_buf.mouse_y);
        if (edit_entered_mouse_down_ && !sdl_buf.mouse_down[0])
            edit_entered_mouse_down_ = false;
        if (overlay_active || edit_entered_mouse_down_)
            guiFocusState().want_capture_mouse = true;

        const bool actively_following =
            ui_state_.follow_playback &&
            controller_.timeline().realKeyframeCount() > 0;

        if (ui_state_.show_camera_path && !actively_following) {
            renderCameraPath(viewport);
            renderKeyframeGizmo(ctx, viewport);
        }
        renderKeyframePreview(ctx);
        renderSequencerPanel(ctx, viewport, panel_x, panel_y, panel_width, panel_height, panel_input);
        syncPipPreviewWindow(viewport);

        overlay_->render(sdl_buf.window_w, sdl_buf.window_h);
    }

    bool SequencerUIManager::blocksPointer(const double x, const double y) const {
        return overlay_ &&
               (overlay_->wantsInput() || overlay_->isMouseOverEditOverlay(static_cast<float>(x),
                                                                           static_cast<float>(y)));
    }

    bool SequencerUIManager::blocksKeyboard() const {
        return overlay_ && (overlay_->isContextMenuOpen() || overlay_->isPopupOpen());
    }

    bool SequencerUIManager::needsAnimationFrame(const bool ui_visible) const {
        if (controller_.isPlaying() || controller_.state() == PlaybackState::SCRUBBING ||
            plySequenceStreamHasWork() ||
            (!objectTransportLocked() && std::ranges::any_of(source_previews_, [](const auto& item) {
                return item.second.clock.isPlaying();
            }))) {
            return true;
        }

        // Hidden panels cannot consume localization, preview, or overlay updates.
        const auto* const gui = viewer_ ? viewer_->getGuiManager() : nullptr;
        if (!ui_visible || !gui || !gui->panelLayout().isShowSequencer())
            return false;

        return (panel_ && panel_->needsLocalizationFrame()) ||
               keyframe_gizmo_active_ ||
               viewport_keyframe_edit_snapshot_.has_value() ||
               (wantsKeyframePreview() &&
                (pip_needs_update_ || !pip_last_key_ || currentPipPreviewKey() != *pip_last_key_)) ||
               (overlay_ && (overlay_->wantsInput() ||
                             overlay_->isContextMenuOpen() ||
                             overlay_->isPopupOpen()));
    }

    bool SequencerUIManager::plySequenceStreamHasWork() const {
        std::lock_guard lock(ply_stream_mutex_);
        return ply_stream_inflight_ ||
               !ply_stream_requests_.empty() ||
               !ply_stream_completed_.empty();
    }

    size_t SequencerUIManager::plySequenceFrameDistance(const size_t lhs,
                                                        const size_t rhs,
                                                        const size_t frame_count) const {
        if (frame_count == 0)
            return 0;

        const size_t direct = lhs > rhs ? lhs - rhs : rhs - lhs;
        if (plyPlaybackClock().loopMode() != LoopMode::LOOP)
            return direct;
        return std::min(direct, frame_count - direct);
    }

    bool SequencerUIManager::isPlySequenceFrameInWindow(const size_t frame_index,
                                                        const size_t center_frame,
                                                        const size_t frame_count) const {
        const auto& clock = plyPlaybackClock();
        return isPlySequenceFrameInWindow(clock.playbackReverse() ? center_frame : frame_index,
                                          clock.playbackReverse() ? frame_index : center_frame,
                                          frame_count,
                                          clock.loopMode() == LoopMode::LOOP);
    }

    bool SequencerUIManager::isPlySequenceFrameInWindow(const size_t frame_index,
                                                        const size_t center_frame,
                                                        const size_t frame_count,
                                                        const bool loop) const {
        if (frame_count == 0 || frame_index >= frame_count || center_frame >= frame_count)
            return false;
        if (frame_count <= MAX_STREAM_RESIDENT_FRAMES)
            return true;
        if (frame_index == center_frame)
            return true;

        if (loop) {
            const size_t forward = (frame_index + frame_count - center_frame) % frame_count;
            const size_t backward = (center_frame + frame_count - frame_index) % frame_count;
            return forward <= STREAM_PREFETCH_AHEAD || backward <= STREAM_PREFETCH_BEHIND;
        }

        if (frame_index > center_frame)
            return frame_index - center_frame <= STREAM_PREFETCH_AHEAD;
        return center_frame - frame_index <= STREAM_PREFETCH_BEHIND;
    }

    std::optional<size_t> SequencerUIManager::selectPlySequenceDisplayFrame(const size_t requested_frame) const {
        const auto* const sequence = controller_.plySequence();
        if (!sequence || requested_frame >= sequence->frames.size())
            return std::nullopt;

        std::lock_guard lock(ply_stream_mutex_);
        if (requested_frame < ply_stream_states_.size() &&
            ply_stream_states_[requested_frame] == PlyStreamFrameState::Resident) {
            return requested_frame;
        }

        const size_t frame_count = sequence->frames.size();
        const auto& clock = plyPlaybackClock();
        std::optional<size_t> best_frame;
        size_t best_score = 0;
        for (size_t frame = 0; frame < ply_stream_states_.size() && frame < frame_count; ++frame) {
            if (ply_stream_states_[frame] != PlyStreamFrameState::Resident)
                continue;

            size_t score = 0;
            if (!clock.isPlaying()) {
                score = plySequenceFrameDistance(frame, requested_frame, frame_count);
            } else {
                const auto from = clock.playbackReverse() ? frame : requested_frame;
                const auto to = clock.playbackReverse() ? requested_frame : frame;
                score = clock.loopMode() == LoopMode::LOOP ? (to + frame_count - from) % frame_count
                        : to >= from                       ? to - from
                                                           : STREAM_PREFETCH_AHEAD + 1 + from - to;
            }

            if (!best_frame.has_value() || score < best_score) {
                best_frame = frame;
                best_score = score;
            }
        }

        return best_frame;
    }

    void SequencerUIManager::requestPlySequenceFrame(const size_t frame_index, const bool priority) {
        std::lock_guard lock(ply_stream_mutex_);
        if (frame_index >= ply_stream_states_.size())
            return;

        auto& state = ply_stream_states_[frame_index];
        if (state == PlyStreamFrameState::Resident || state == PlyStreamFrameState::Loading ||
            (export_ply_frame_ && state == PlyStreamFrameState::Failed))
            return;

        if (state == PlyStreamFrameState::Queued) {
            if (priority) {
                std::erase(ply_stream_requests_, frame_index);
                ply_stream_requests_.push_front(frame_index);
            }
            return;
        }

        state = PlyStreamFrameState::Queued;
        if (priority)
            ply_stream_requests_.push_front(frame_index);
        else
            ply_stream_requests_.push_back(frame_index);
        ply_stream_cv_.notify_one();
    }

    void SequencerUIManager::prunePlySequenceRequests(const size_t frame_index) {
        const auto* const sequence = controller_.plySequence();
        if (!sequence || sequence->frames.size() <= MAX_STREAM_RESIDENT_FRAMES)
            return;

        const size_t count = sequence->frames.size();
        std::lock_guard lock(ply_stream_mutex_);
        for (auto it = ply_stream_requests_.begin(); it != ply_stream_requests_.end();) {
            const size_t queued_frame = *it;
            if (isPlySequenceFrameInWindow(queued_frame, frame_index, count)) {
                ++it;
                continue;
            }
            if (queued_frame < ply_stream_states_.size() &&
                ply_stream_states_[queued_frame] == PlyStreamFrameState::Queued) {
                ply_stream_states_[queued_frame] = PlyStreamFrameState::Empty;
            }
            it = ply_stream_requests_.erase(it);
            ++ply_stream_stale_request_drop_count_;
        }
    }

    void SequencerUIManager::requestPlySequenceWindow(const size_t frame_index) {
        const auto* const sequence = controller_.plySequence();
        if (!sequence || sequence->frames.empty())
            return;

        const size_t count = sequence->frames.size();
        const auto& clock = plyPlaybackClock();
        const bool loop = clock.loopMode() == LoopMode::LOOP;
        const bool reverse = clock.playbackReverse();
        ply_stream_target_frame_.store(frame_index, std::memory_order_release);
        ply_stream_target_loop_.store(loop, std::memory_order_release);
        ply_stream_target_reverse_.store(reverse, std::memory_order_release);
        prunePlySequenceRequests(frame_index);
        requestPlySequenceFrame(frame_index, true);

        if (count <= MAX_STREAM_RESIDENT_FRAMES) {
            for (size_t frame = 0; frame < count; ++frame)
                requestPlySequenceFrame(frame, frame == frame_index);
            return;
        }

        const auto orient = [count, reverse](const size_t index) { return reverse ? count - 1 - index : index; };
        const size_t center = orient(frame_index);
        for (size_t offset = 1; offset <= STREAM_PREFETCH_AHEAD && offset < count; ++offset) {
            const size_t next = loop ? (center + offset) % count : center + offset;
            if (next >= count)
                break;
            requestPlySequenceFrame(orient(next), false);
        }

        for (size_t offset = 1; offset <= STREAM_PREFETCH_BEHIND && offset < count; ++offset) {
            if (loop) {
                requestPlySequenceFrame(orient((center + count - offset) % count), false);
            } else if (offset <= center) {
                requestPlySequenceFrame(orient(center - offset), false);
            } else {
                break;
            }
        }
    }

    void SequencerUIManager::plySequenceStreamWorker(const uint64_t generation) {
        auto loader = lfs::io::Loader::create();

        while (!ply_stream_stop_.load(std::memory_order_acquire) &&
               ply_stream_generation_.load(std::memory_order_acquire) == generation) {
            size_t frame_index = 0;
            std::filesystem::path path;
            lfs::io::SplatTensorAllocator allocator;

            {
                std::unique_lock lock(ply_stream_mutex_);
                ply_stream_cv_.wait(lock, [this, generation] {
                    return ply_stream_stop_.load(std::memory_order_acquire) ||
                           ply_stream_generation_.load(std::memory_order_acquire) != generation ||
                           !ply_stream_requests_.empty();
                });

                if (ply_stream_stop_.load(std::memory_order_acquire) ||
                    ply_stream_generation_.load(std::memory_order_acquire) != generation)
                    return;

                frame_index = ply_stream_requests_.front();
                ply_stream_requests_.pop_front();
                if (frame_index >= ply_stream_states_.size() ||
                    frame_index >= ply_stream_paths_.size() ||
                    ply_stream_states_[frame_index] != PlyStreamFrameState::Queued) {
                    continue;
                }

                ply_stream_states_[frame_index] = PlyStreamFrameState::Loading;
                ply_stream_inflight_ = true;
                ply_stream_inflight_frame_ = frame_index;
                path = ply_stream_paths_[frame_index];
                allocator = ply_stream_allocator_;
            }

            const auto start = std::chrono::steady_clock::now();
            PlyStreamResult completed{};
            completed.generation = generation;
            completed.frame_index = frame_index;

            try {
                std::string cache_error;
                completed.model = loadPlySequenceCache(path, allocator, cache_error);
                completed.cache_hit = completed.model != nullptr;
                completed.cache_miss = !completed.cache_hit;

                if (!completed.model) {
                    const lfs::io::LoadOptions load_options{
                        .resize_factor = -1,
                        .max_width = 0,
                        .images_folder = "images",
                        .validate_only = false,
                        .cancel_requested = [this, generation, frame_index, frame_count = ply_stream_paths_.size()] {
                            if (ply_stream_stop_.load(std::memory_order_acquire) ||
                                ply_stream_generation_.load(std::memory_order_acquire) != generation) {
                                return true;
                            }
                            if (frame_count <= MAX_STREAM_RESIDENT_FRAMES)
                                return false;

                            const size_t target = ply_stream_target_frame_.load(std::memory_order_acquire);
                            if (target >= frame_count)
                                return false;
                            const bool loop = ply_stream_target_loop_.load(std::memory_order_acquire);
                            const bool reverse = ply_stream_target_reverse_.load(std::memory_order_acquire);
                            return !isPlySequenceFrameInWindow(reverse ? target : frame_index,
                                                               reverse ? frame_index : target, frame_count, loop);
                        },
                        .splat_tensor_allocator = allocator,
                        .shN_q16 = lfs::core::sh_value_quant::enabled()};

                    auto load_result = loader->load(path, load_options);
                    if (!load_result)
                        throw std::runtime_error(load_result.error().format());

                    auto* splat_data = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result->data);
                    if (!splat_data || !*splat_data)
                        throw std::runtime_error("sequence frame is not a gaussian splat PLY");

                    completed.model = std::make_unique<lfs::core::SplatData>(std::move(**splat_data));
                    std::string write_error;
                    if (writePlySequenceCache(path, *completed.model, write_error)) {
                        completed.cache_written = true;
                    } else {
                        completed.cache_write_failed = true;
                        LOG_DEBUG("Failed to write PLY sequence cache for '{}': {}",
                                  lfs::core::path_to_utf8(path),
                                  write_error);
                    }
                }
                // Cache deserialize always materializes fp32 swizzled shN; quantize
                // after both hit and miss so resident frames (up to 64) stay q16.
                quantizeViewerLoadedPlyShN(path, *completed.model);
            } catch (const lfs::io::LoadCancelledError& e) {
                completed.cancelled = true;
                completed.error = e.what();
            } catch (const std::exception& e) {
                // Quantize can throw after the model is assigned. Drain installs
                // any non-null model, so drop it rather than bind a broken q16 pair.
                completed.model.reset();
                completed.error = e.what();
            }

            completed.load_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

            {
                std::lock_guard lock(ply_stream_mutex_);
                if (ply_stream_generation_.load(std::memory_order_acquire) == generation) {
                    ply_stream_completed_.push_back(std::move(completed));
                }
                ply_stream_inflight_ = false;
                ply_stream_cv_.notify_one();
            }
        }
    }

    void SequencerUIManager::startPlySequenceStreaming(std::vector<std::filesystem::path> paths,
                                                       lfs::io::SplatTensorAllocator allocator) {
        stopPlySequenceStreaming();

        const uint64_t generation = ply_stream_generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
        {
            std::lock_guard lock(ply_stream_mutex_);
            ply_stream_paths_ = std::move(paths);
            ply_stream_allocator_ = std::move(allocator);
            ply_stream_states_.assign(ply_stream_paths_.size(), PlyStreamFrameState::Empty);
            ply_stream_requests_.clear();
            ply_stream_completed_.clear();
            ply_stream_inflight_ = false;
            ply_stream_inflight_frame_ = 0;
            ply_stream_last_load_ms_ = 0.0;
            ply_stream_failed_count_ = 0;
            ply_stream_miss_count_ = 0;
            ply_stream_fallback_count_ = 0;
            ply_stream_eviction_count_ = 0;
            ply_stream_stale_request_drop_count_ = 0;
            ply_stream_cache_hit_count_ = 0;
            ply_stream_cache_miss_count_ = 0;
            ply_stream_cache_write_count_ = 0;
            ply_stream_cache_write_fail_count_ = 0;
        }
        ply_stream_target_frame_.store(0, std::memory_order_release);
        ply_stream_target_loop_.store(plyPlaybackClock().loopMode() == LoopMode::LOOP, std::memory_order_release);
        ply_stream_target_reverse_.store(plyPlaybackClock().playbackReverse(), std::memory_order_release);

        ply_stream_stop_.store(false, std::memory_order_release);
        ply_stream_thread_ = std::thread([this, generation] {
            plySequenceStreamWorker(generation);
        });

        requestPlySequenceWindow(0);
    }

    void SequencerUIManager::stopPlySequenceStreaming() {
        ply_stream_stop_.store(true, std::memory_order_release);
        ply_stream_generation_.fetch_add(1, std::memory_order_acq_rel);
        ply_stream_cv_.notify_all();
        if (ply_stream_thread_.joinable())
            ply_stream_thread_.join();

        std::lock_guard lock(ply_stream_mutex_);
        ply_stream_paths_.clear();
        ply_stream_allocator_ = {};
        ply_stream_states_.clear();
        ply_stream_failed_frames_.clear();
        ply_stream_requests_.clear();
        ply_stream_completed_.clear();
        ply_stream_inflight_ = false;
        ply_stream_inflight_frame_ = 0;
        ply_stream_last_load_ms_ = 0.0;
        ply_stream_failed_count_ = 0;
        ply_stream_miss_count_ = 0;
        ply_stream_fallback_count_ = 0;
        ply_stream_eviction_count_ = 0;
        ply_stream_stale_request_drop_count_ = 0;
        ply_stream_cache_hit_count_ = 0;
        ply_stream_cache_miss_count_ = 0;
        ply_stream_cache_write_count_ = 0;
        ply_stream_cache_write_fail_count_ = 0;
        ply_stream_target_frame_.store(0, std::memory_order_release);
        ply_stream_target_loop_.store(false, std::memory_order_release);
    }

    void SequencerUIManager::drainPlySequenceStream() {
        auto* const scene_manager = viewer_->getSceneManager();
        const auto* const sequence = controller_.plySequence();
        if (!scene_manager || !sequence)
            return;

        std::deque<PlyStreamResult> completed;
        {
            std::lock_guard lock(ply_stream_mutex_);
            completed.swap(ply_stream_completed_);
        }

        if (completed.empty())
            return;

        auto& scene = scene_manager->getScene();
        const uint64_t active_generation = ply_stream_generation_.load(std::memory_order_acquire);
        bool current_frame_loaded = false;
        const auto current_frame = requestedPlySequenceFrame();

        // Loading or unloading a frame shifts the selection offsets of every later
        // node. Keep the selection by node and restore it once the topology settles.
        const auto selection = scene.hasSelection() ? scene.capturePerNodeSelectionSlices()
                                                    : core::Scene::PerNodeSelectionSlices{};
        core::Scene::Transaction transaction(scene);
        bool topology_changed = false;

        while (!completed.empty()) {
            auto result = std::move(completed.front());
            completed.pop_front();
            if (result.generation != active_generation ||
                result.frame_index >= sequence->frames.size()) {
                continue;
            }

            const auto& frame = sequence->frames[result.frame_index];
            const auto resolved_node = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
            if (!resolved_node) {
                LOG_ERROR("Cannot stream PLY sequence frame {}: {}",
                          result.frame_index,
                          resolved_node.error().message);
                std::lock_guard lock(ply_stream_mutex_);
                if (result.frame_index < ply_stream_states_.size())
                    ply_stream_states_[result.frame_index] = PlyStreamFrameState::Failed;
                ply_stream_failed_frames_.insert(result.frame_index);
                ++ply_stream_failed_count_;
                continue;
            }
            const auto* frame_node = scene.getNodeById(*resolved_node);
            assert(frame_node);
            const std::string node_name = frame_node->name;
            if (!result.model) {
                if (result.cancelled) {
                    std::lock_guard lock(ply_stream_mutex_);
                    if (result.frame_index < ply_stream_states_.size())
                        ply_stream_states_[result.frame_index] = PlyStreamFrameState::Empty;
                    ply_stream_last_load_ms_ = result.load_ms;
                    continue;
                }

                LOG_ERROR("Failed to stream PLY sequence frame {}: {}",
                          result.frame_index,
                          result.error.empty() ? "unknown error" : result.error);
                std::lock_guard lock(ply_stream_mutex_);
                if (result.frame_index < ply_stream_states_.size())
                    ply_stream_states_[result.frame_index] = PlyStreamFrameState::Failed;
                ply_stream_failed_frames_.insert(result.frame_index);
                ++ply_stream_failed_count_;
                ply_stream_last_load_ms_ = result.load_ms;
                continue;
            }

            const size_t gaussian_count = result.model->size();
            auto old_model = scene.swapNodeModel(node_name, std::move(result.model));
            old_model.reset();
            topology_changed = true;
            scene.setNodeVisibility(*resolved_node, false);
            scene_manager->setPlyPath(frame_node->uuid, frame.path);

            {
                std::lock_guard lock(ply_stream_mutex_);
                if (result.frame_index < ply_stream_states_.size())
                    ply_stream_states_[result.frame_index] = PlyStreamFrameState::Resident;
                ply_stream_failed_frames_.erase(result.frame_index);
                std::erase(loaded_ply_sequence_frames_, result.frame_index);
                loaded_ply_sequence_frames_.push_back(result.frame_index);
                ply_stream_last_load_ms_ = result.load_ms;
                if (result.cache_hit)
                    ++ply_stream_cache_hit_count_;
                if (result.cache_miss)
                    ++ply_stream_cache_miss_count_;
                if (result.cache_written)
                    ++ply_stream_cache_write_count_;
                if (result.cache_write_failed)
                    ++ply_stream_cache_write_fail_count_;
            }

            LOG_INFO("Streamed PLY sequence frame {} '{}' ({} gaussians, {:.1f}ms, cache={})",
                     result.frame_index,
                     node_name,
                     gaussian_count,
                     result.load_ms,
                     result.cache_hit ? "hit" : "miss");
            current_frame_loaded = current_frame.has_value() && *current_frame == result.frame_index;
        }

        if (current_frame_loaded)
            last_ply_sequence_frame_ = std::nullopt;
        if (auto* const rm = viewer_->getRenderingManager())
            rm->markDirty(DirtyFlag::SPLATS, lfs::vis::FrameReason::SceneChange);
        if (current_frame.has_value() && evictPlySequenceFrames(*current_frame, selection))
            topology_changed = true;
        if (topology_changed && !selection.empty())
            scene.applyPerNodeSelectionSlices(selection);
    }

    bool SequencerUIManager::evictPlySequenceFrames(const size_t keep_frame_index,
                                                    const core::Scene::PerNodeSelectionSlices& selection) {
        const auto* const sequence = controller_.plySequence();
        auto* const scene_manager = viewer_->getSceneManager();
        if (!sequence || !scene_manager)
            return false;

        auto& scene = scene_manager->getScene();
        const size_t frame_count = sequence->frames.size();
        const size_t budget = std::min(MAX_STREAM_RESIDENT_FRAMES, frame_count);
        if (loaded_ply_sequence_frames_.size() <= budget)
            return false;

        // A frame without a node holds no payload; drop it so it does not take a slot.
        std::erase_if(loaded_ply_sequence_frames_, [&](const size_t frame_index) {
            if (frame_index >= frame_count)
                return true;
            const auto& frame = sequence->frames[frame_index];
            const auto resolved = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
            if (!resolved)
                LOG_ERROR("Cannot evict PLY sequence frame {}: {}", frame_index, resolved.error().message);
            return !resolved;
        });

        bool evicted = false;
        while (loaded_ply_sequence_frames_.size() > budget) {
            auto victim_it = loaded_ply_sequence_frames_.end();
            bool victim_outside_window = false;
            size_t victim_distance = 0;
            core::NodeId victim_id = core::NULL_NODE;

            for (auto it = loaded_ply_sequence_frames_.begin(); it != loaded_ply_sequence_frames_.end(); ++it) {
                const size_t candidate = *it;
                if (candidate == keep_frame_index ||
                    (last_ply_sequence_frame_.has_value() && candidate == *last_ply_sequence_frame_)) {
                    continue;
                }

                const auto& frame = sequence->frames[candidate];
                const auto resolved = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
                assert(resolved);
                const auto* node = scene.getNodeById(*resolved);
                assert(node);
                const auto source = scene_manager->getPlyPath(node->uuid);
                // Reload uses frame.path, so a missing or changed source cannot
                // recover this payload. Edited and selected frames stay resident too.
                if (node->payload_diverged || selection.contains(node->uuid) ||
                    frame.path.empty() || !source || *source != frame.path)
                    continue;

                const bool outside_window = !isPlySequenceFrameInWindow(candidate, keep_frame_index, frame_count);
                const size_t distance = plySequenceFrameDistance(candidate, keep_frame_index, frame_count);
                if (victim_it == loaded_ply_sequence_frames_.end() ||
                    (outside_window && !victim_outside_window) ||
                    (outside_window == victim_outside_window && distance > victim_distance)) {
                    victim_it = it;
                    victim_outside_window = outside_window;
                    victim_distance = distance;
                    victim_id = *resolved;
                }
            }

            // Protected payloads may exceed the soft residency budget.
            if (victim_it == loaded_ply_sequence_frames_.end())
                break;

            const size_t victim = *victim_it;
            loaded_ply_sequence_frames_.erase(victim_it);
            const auto* victim_node = scene.getNodeById(victim_id);
            assert(victim_node);
            auto old_model = scene.swapNodeModel(victim_node->name, nullptr);
            old_model.reset();
            evicted = true;
            scene.setNodeVisibility(victim_id, false);
            std::lock_guard lock(ply_stream_mutex_);
            if (victim < ply_stream_states_.size())
                ply_stream_states_[victim] = PlyStreamFrameState::Empty;
            ++ply_stream_eviction_count_;
        }
        return evicted;
    }

    float SequencerUIManager::advancePanelClock() {
        const auto now = std::chrono::steady_clock::now();
        float delta_time = std::chrono::duration<float>(now - last_panel_frame_time_).count();
        last_panel_frame_time_ = now;
        if (!std::isfinite(delta_time) || delta_time < 0.0f)
            delta_time = 0.0f;
        // Gesture timing must include idle waits; only animation steps are capped.
        panel_elapsed_time_ += delta_time;
        delta_time = std::min(delta_time, 0.1f);
        last_panel_delta_time_ = delta_time;
        return delta_time;
    }

    float SequencerUIManager::advancePlaybackClock() {
        const auto now = std::chrono::steady_clock::now();
        if (!last_playback_tick_time_.has_value()) {
            last_playback_tick_time_ = now;
            return 0.0f;
        }

        float delta_time = std::chrono::duration<float>(now - *last_playback_tick_time_).count();
        last_playback_tick_time_ = now;
        if (!std::isfinite(delta_time) || delta_time < 0.0f)
            delta_time = 0.0f;
        if (!controller_.hasPlySequence())
            delta_time = std::min(delta_time, 0.1f);
        return delta_time;
    }

    float SequencerUIManager::playbackDelta(const float delta_time) const {
        return delta_time;
    }

    void SequencerUIManager::applyPlaybackCameraFollow() {
        auto* const rm = viewer_->getRenderingManager();
        if (!rm)
            return;

        const bool is_playing = controller_.isPlaying() && controller_.timeline().realKeyframeCount() > 0;
        rm->setOverlayAnimationActive(is_playing);
        if (ui_state_.follow_playback)
            (void)applyCurrentTimelineCamera();
    }

    bool SequencerUIManager::applyCurrentTimelineCamera() {
        if (controller_.timeline().realKeyframeCount() == 0)
            return false;

        auto* const rm = viewer_->getRenderingManager();
        if (!rm)
            return false;

        const auto state = controller_.currentCameraState();
        auto& vp = viewer_->getViewport();
        const auto rotation = glm::mat3_cast(state.rotation);
        const bool pose_changed = vp.camera.R != rotation || vp.camera.t != state.position;
        vp.setViewMatrix(rotation, state.position);
        const float focal_length = std::clamp(state.focal_length_mm,
                                              lfs::rendering::MIN_FOCAL_LENGTH_MM,
                                              lfs::rendering::MAX_FOCAL_LENGTH_MM);
        // The visible panel also follows a paused/stopped playhead. Reapplying
        // its unchanged camera must not keep the render-on-demand loop awake.
        if (rm->getFocalLengthMm() != focal_length)
            rm->setFocalLength(focal_length);
        if (pose_changed)
            rm->markCameraPoseChanged();
        return true;
    }

    void SequencerUIManager::synchronizeTemporalCapturePreview() {
        auto* const manager = viewer_->getSceneManager();
        if (!manager)
            return;
        auto& scene = manager->getScene();
        const auto camera_generation = scene.cameraListGeneration();
        const auto scene_generation = scene.renderGeneration();
        const auto selection_generation = manager->selectionState().generation();
        const bool scene_changed = temporal_camera_generation_ != camera_generation || temporal_scene_generation_ != scene_generation;
        const bool selection_changed = temporal_selection_generation_ != selection_generation;
        if (!scene_changed && (!has_visible_temporal_splats_ || !selection_changed))
            return;
        temporal_selection_generation_ = selection_generation;
        const auto* selected = scene.getNode(manager->getSelectedNodeName());
        if (!scene_changed && (!selected || !selected->model || !selected->model->has_temporal_motion() ||
                               !scene.isNodeEffectivelyVisible(selected->id)))
            return;
        temporal_camera_generation_ = camera_generation;
        temporal_scene_generation_ = scene_generation;
        std::vector<double> seconds;
        std::optional<std::pair<double, double>> range;
        bool has_visible_temporal_splats = false;
        std::optional<core::Uuid> target;
        std::unordered_set<core::Uuid> present;
        core::NodeId fallback_camera_group = core::NULL_NODE;
        std::unordered_map<core::NodeId, std::unordered_map<double, int>> group_frame_cameras;
        for (const auto* node : scene.getNodes()) {
            if (node->camera && node->camera->capture_seconds()) {
                const double t = *node->camera->capture_seconds();
                seconds.push_back(t);
                if (scene.isNodeEffectivelyVisible(node->id)) {
                    const auto* parent = scene.getNodeById(node->parent_id);
                    if (parent && parent->type == core::NodeType::CAMERA_GROUP &&
                        scene.isNodeEffectivelyVisible(parent->id)) {
                        if (fallback_camera_group == core::NULL_NODE)
                            fallback_camera_group = parent->id;
                        group_frame_cameras[parent->id].try_emplace(t, node->camera_uid);
                    }
                }
            }
            if (const auto* sequence = controller_.plySequence(); sequence && sequence->node_uuid == node->uuid)
                present.insert(node->uuid);
            if (node->model && node->model->has_temporal_motion()) {
                present.insert(node->uuid);
                const auto& bounds = *node->model->temporal_time_range;
                temporal_positions_.try_emplace(node->uuid, bounds.first_seconds);
                if (scene.isNodeEffectivelyVisible(node->id)) {
                    has_visible_temporal_splats = true;
                    if (!target || node == selected || (node->uuid == temporal_target_ && (!selected || *target != selected->uuid))) {
                        target = node->uuid;
                        range = {bounds.first_seconds, bounds.last_seconds};
                    }
                }
            }
        }
        temporal_fallback_camera_group_ = fallback_camera_group;
        temporal_group_frame_cameras_ = std::move(group_frame_cameras);
        std::erase_if(temporal_positions_, [&](const auto& item) { return !present.contains(item.first); });
        std::erase_if(source_previews_, [&](const auto& item) { return !present.contains(item.first); });
        std::ranges::sort(seconds);
        const auto duplicates = std::ranges::unique(seconds);
        seconds.erase(duplicates.begin(), duplicates.end());
        if (seconds.size() < 2)
            seconds.clear();
        // A capture is the authoritative clock when displayed with its splat.
        if (!seconds.empty())
            range = {seconds.front(), seconds.back()};
        const bool changed_target = target != temporal_target_;
        const bool switching_selection = selection_changed && temporal_target_ && selected && target == selected->uuid;
        if (!changed_target && seconds == temporal_frame_seconds_ && range == temporal_playback_range_ &&
            has_visible_temporal_splats == has_visible_temporal_splats_)
            return;

        last_temporal_camera_ = -1;
        const auto duration = [](const auto& bounds) {
            return bounds ? static_cast<float>(bounds->second - bounds->first)
                          : sequencer::DEFAULT_CLIP_DURATION_SECONDS;
        };
        const float prior_duration = duration(temporal_playback_range_);
        temporal_target_ = target;
        temporal_frame_seconds_ = std::move(seconds);
        temporal_playback_range_ = range;
        has_visible_temporal_splats_ = has_visible_temporal_splats;
        controller_.setTemporalCaptureActive(range.has_value());
        if (temporal_frame_seconds_.empty())
            scene.setTemporalCameraFrame(std::nullopt);

        const auto& timeline = controller_.timeline();
        const float capture_duration = duration(range);
        if (timeline.empty() && !timeline.hasAnimationClip() && !timeline.revealClip() &&
            !controller_.hasPlySequence() && controller_.clipDuration() == prior_duration &&
            SequencerController::supportsSourcePlaybackDuration(capture_duration)) {
            controller_.setClipDuration(capture_duration);
        }
        if (scene_changed && !switching_selection && changed_target && target && range && !controller_.isPlaying() &&
            controller_.state() != PlaybackState::SCRUBBING) {
            controller_.seek(static_cast<float>(temporal_positions_.at(*target) - range->first));
            last_timeline_playhead_ = controller_.playhead();
        }
        applyTemporalCaptureFrame();
    }

    void SequencerUIManager::applyTemporalCaptureFrame() {
        if (auto* rendering = viewer_->getRenderingManager()) {
            if (temporal_target_ && temporal_playback_range_) {
                const double time = std::clamp(temporal_playback_range_->first + controller_.playhead(),
                                               temporal_playback_range_->first, temporal_playback_range_->second);
                const auto target_preview = source_previews_.find(*temporal_target_);
                if (target_preview == source_previews_.end() || !target_preview->second.owns_playhead)
                    temporal_positions_[*temporal_target_] = time;
                const auto& scene = viewer_->getSceneManager()->getScene();
                for (const auto& [uuid, preview] : source_previews_) {
                    if (!preview.owns_playhead)
                        continue;
                    const auto* node = scene.getNodeByUuid(uuid);
                    if (node && node->model && node->model->has_temporal_motion()) {
                        const auto& bounds = *node->model->temporal_time_range;
                        temporal_positions_[uuid] = preview.clock.playhead() == preview.clock.clipDuration()
                                                        ? bounds.last_seconds
                                                        : std::min(bounds.first_seconds + preview.clock.playhead(), bounds.last_seconds);
                    }
                }
                rendering->setTemporalSplatTime(time, temporal_positions_);
            } else {
                rendering->setTemporalSplatTime(std::nullopt);
            }
        }
        auto* const manager = viewer_->getSceneManager();
        if (!manager || temporal_frame_seconds_.empty())
            return;
        auto& scene = manager->getScene();
        const double target = temporal_frame_seconds_.front() + controller_.playhead();
        auto frame = std::ranges::lower_bound(temporal_frame_seconds_, target);
        if (frame != temporal_frame_seconds_.begin() &&
            (frame == temporal_frame_seconds_.end() || target - *std::prev(frame) <= *frame - target))
            --frame;
        if (frame == temporal_frame_seconds_.end())
            return;
        scene.setTemporalCameraFrame(*frame);
        if (!PanelRegistry::instance().is_panel_enabled("lfs.image_preview")) {
            last_temporal_camera_ = -1;
            return;
        }
        const auto* group = scene.getNode(manager->getSelectedNodeName());
        if (group && group->camera)
            group = scene.getNodeById(group->parent_id);

        const core::NodeId group_id =
            (group && temporal_group_frame_cameras_.contains(group->id))
                ? group->id
                : temporal_fallback_camera_group_;
        const auto group_it = temporal_group_frame_cameras_.find(group_id);
        if (group_it == temporal_group_frame_cameras_.end())
            return;
        const auto cam_it = group_it->second.find(*frame);
        if (cam_it != group_it->second.end() && cam_it->second != last_temporal_camera_) {
            last_temporal_camera_ = cam_it->second;
            lfs::core::events::cmd::OpenCameraPreview{.cam_id = cam_it->second}.emit();
        }
    }

    bool SequencerUIManager::scrubToTime(const float time, const bool update_camera) {
        controller_.seek(time);
        if (temporal_target_)
            yieldSourceToTimeline(*temporal_target_);
        if (const auto* sequence = controller_.plySequence())
            yieldSourceToTimeline(sequence->node_uuid);
        last_timeline_playhead_ = controller_.playhead();
        applyTemporalCaptureFrame();
        return update_camera && applyCurrentTimelineCamera();
    }

    void SequencerUIManager::advancePlayback(const float delta_time) {
        synchronizeTimelinePlayback();
        controller_.update(playbackDelta(delta_time));
        last_timeline_playhead_ = controller_.playhead();
        applyPlaybackCameraFollow();
        applyPlySequenceFrame();
        applyTemporalCaptureFrame();
    }

    void SequencerUIManager::tickPlaybackBeforeSceneRender() {
        synchronizeTemporalCapturePreview();
        synchronizeTimelinePlayback();
        tickObjectPlayback();
        const auto update_reveal = [this] {
            auto* const rm = viewer_->getRenderingManager();
            auto* const sm = viewer_->getSceneManager();
            if (!rm)
                return;
            const auto& clip = controller_.timeline().revealClip();
            rm->setSequencerReveal(clip && sm ? makeRevealRenderState(sm->getScene(), *clip, controller_.playhead())
                                              : std::nullopt,
                                   makeCustomRevealContext(clip, controller_.playhead()));
            rm->setSceneTime(controller_.playhead());
        };
        if (export_ply_frame_) {
            last_playback_tick_time_ = std::nullopt;
            applyPlySequenceFrame();
            update_reveal();
            return;
        }
        if (!controller_.isPlaying()) {
            last_playback_tick_time_ = std::nullopt;
            drainPlySequenceStream();
            applyPlySequenceFrame();
            applyTemporalCaptureFrame();
            update_reveal();
            return;
        }

        advancePanelClock();
        advancePlayback(advancePlaybackClock());
        update_reveal();
        playback_ticked_before_scene_ = true;
    }

    bool SequencerUIManager::objectTransportLocked() const {
        const auto* gui = viewer_ ? viewer_->getGuiManager() : nullptr;
        const auto* trainer = viewer_ ? viewer_->getTrainerManager() : nullptr;
        return export_ply_frame_.has_value() || (gui && gui->isViewportExportLocked()) ||
               (trainer && trainer->isRunning());
    }

    void SequencerUIManager::yieldSourceToTimeline(const core::Uuid& uuid) {
        if (auto preview = source_previews_.find(uuid);
            preview != source_previews_.end() && preview->second.owns_playhead) {
            if (preview->second.clock.isPlaying())
                ++source_transport_revision_;
            preview->second.clock.pause();
            preview->second.owns_playhead = false;
        }
    }

    void SequencerUIManager::synchronizeTimelinePlayback() {
        const float playhead = controller_.playhead();
        const bool timeline_moved = controller_.isPlaying() || controller_.state() == PlaybackState::SCRUBBING ||
                                    (last_timeline_playhead_ && *last_timeline_playhead_ != playhead);
        if (timeline_moved && temporal_target_)
            yieldSourceToTimeline(*temporal_target_);
        if (const auto* sequence = controller_.plySequence(); timeline_moved && sequence)
            yieldSourceToTimeline(sequence->node_uuid);
        last_timeline_playhead_ = playhead;
    }

    const SequencerController& SequencerUIManager::plyPlaybackClock() const {
        if (const auto* sequence = controller_.plySequence(); sequence && !controller_.isPlaying() &&
                                                              controller_.state() != PlaybackState::SCRUBBING &&
                                                              !objectTransportLocked()) {
            if (const auto preview = source_previews_.find(sequence->node_uuid);
                preview != source_previews_.end() && preview->second.owns_playhead)
                return preview->second.clock;
        }
        return controller_;
    }

    std::optional<PlySourceTransport> SequencerUIManager::selectedPlySourceTransport() const {
        const auto* manager = viewer_ ? viewer_->getSceneManager() : nullptr;
        const auto* node = manager ? manager->getScene().getNode(manager->getSelectedNodeName()) : nullptr;
        while (node) {
            if (auto state = plySourceTransport(node->uuid))
                return state;
            node = manager->getScene().getNodeById(node->parent_id);
        }
        return std::nullopt;
    }

    std::optional<PlySourceTransport> SequencerUIManager::plySourceTransport(const core::Uuid& uuid) const {
        if (objectTransportLocked())
            return std::nullopt;
        const auto* manager = viewer_ ? viewer_->getSceneManager() : nullptr;
        const auto* node = manager ? manager->getScene().getNodeByUuid(uuid) : nullptr;
        if (!node || !manager->getScene().isNodeEffectivelyVisible(node->id))
            return std::nullopt;
        const auto it = source_previews_.find(uuid);
        const auto* preview = it == source_previews_.end() ? nullptr : &it->second;
        const bool active = preview && preview->owns_playhead;
        const auto* sequence = controller_.plySequence();
        const bool numbered = sequence && sequence->node_uuid == uuid;
        if ((numbered || temporal_target_ == uuid) &&
            (controller_.isPlaying() || controller_.state() == PlaybackState::SCRUBBING))
            return std::nullopt;
        if (numbered) {
            const float fps = preview ? preview->fps : sequence->fps;
            if (!SequencerController::supportsSourcePlaybackDuration(static_cast<double>(sequence->frames.size()) / fps))
                return std::nullopt;
            return PlySourceTransport{
                .uuid = uuid,
                .requested_frame = requestedPlySequenceFrame().value_or(0),
                .frame_count = sequence->frames.size(),
                .fps = fps,
                .playing = active && preview->clock.isPlaying(),
                .loop = preview ? preview->clock.loopMode() : controller_.loopMode(),
                .reverse = preview && preview->reverse,
                .numbered_sequence = true};
        }
        if (!node->model || !node->model->has_temporal_motion())
            return std::nullopt;
        const auto& range = *node->model->temporal_time_range;
        if (!range.valid())
            return std::nullopt;
        const auto saved = temporal_positions_.find(uuid);
        const double seconds = active                               ? preview->clock.playhead()
                               : saved != temporal_positions_.end() ? saved->second - range.first_seconds
                                                                    : 0.0;
        const float fps = preview ? preview->fps : DEFAULT_SEQUENCE_FPS;
        const double duration = range.last_seconds - range.first_seconds;
        const auto count = temporalPreviewFrameCount(duration, fps);
        if (!count)
            return std::nullopt;
        const auto last = *count - 1;
        const bool at_end = active ? preview->clock.playhead() == preview->clock.clipDuration() : seconds >= duration;
        const auto current = at_end ? last : static_cast<size_t>(std::clamp(std::floor(seconds * fps), 0.0, static_cast<double>(last)));
        return PlySourceTransport{
            .uuid = uuid,
            .requested_frame = current,
            .frame_count = *count,
            .fps = fps,
            .playing = active && preview->clock.isPlaying(),
            .loop = preview ? preview->clock.loopMode() : LoopMode::ONCE,
            .reverse = preview && preview->reverse};
    }

    std::optional<PlySourceTransport> SequencerUIManager::applyPlySourceTransport(
        const core::Uuid& uuid, const PlySourceTransportCommand& command) {
        synchronizeTimelinePlayback();
        const auto before = plySourceTransport(uuid);
        if (!before || (command.fps && (!std::isfinite(*command.fps) || *command.fps < MIN_SEQUENCE_FPS || *command.fps > MAX_SEQUENCE_FPS)))
            return std::nullopt;
        if (!command.frame && !command.fps && !command.loop && !command.reverse && !command.toggle)
            return before;
        auto& scene = viewer_->getSceneManager()->getScene();
        const auto* node = scene.getNodeByUuid(uuid);
        const auto* sequence = controller_.plySequence();
        const bool numbered = sequence && sequence->node_uuid == uuid;
        const float fps = command.fps.value_or(before->fps);
        double duration;
        double position;
        size_t count = before->frame_count;
        if (numbered) {
            duration = static_cast<double>(count) / fps;
            if (!SequencerController::supportsSourcePlaybackDuration(duration))
                return std::nullopt;
            position = controller_.playhead();
        } else {
            const auto& range = *node->model->temporal_time_range;
            duration = range.last_seconds - range.first_seconds;
            const auto frame_count = temporalPreviewFrameCount(duration, fps);
            if (!frame_count)
                return std::nullopt;
            count = *frame_count;
            const auto saved = temporal_positions_.find(uuid);
            position = saved != temporal_positions_.end() ? saved->second - range.first_seconds : 0.0;
        }
        if (command.frame && *command.frame >= count)
            return std::nullopt;

        auto [entry, inserted] = source_previews_.try_emplace(uuid);
        auto& preview = entry->second;
        auto& clock = preview.clock;
        if (inserted)
            clock.setLoopMode(before->loop);
        const bool numbered_fps_changed = numbered && fps != before->fps;
        clock.setSourcePlaybackDuration(duration);
        const bool acquiring_playhead = !preview.owns_playhead;
        if (acquiring_playhead) {
            clock.seek(static_cast<float>(position));
            clock.setPlaybackReverse(preview.reverse);
        }
        preview.fps = fps;
        preview.owns_playhead = true;
        if (command.loop) {
            clock.setLoopMode(*command.loop);
            clock.setPlaybackReverse(preview.reverse);
        }
        if (command.reverse) {
            preview.reverse = *command.reverse;
            clock.setPlaybackReverse(preview.reverse);
        }
        if (command.frame) {
            clock.pause();
            clock.setPlaybackReverse(preview.reverse);
        }
        if (command.frame || numbered_fps_changed || (numbered && acquiring_playhead && fps != sequence->fps)) {
            const auto frame = command.frame.value_or(before->requested_frame);
            const auto time = static_cast<float>(frame) / fps;
            // Land inside the requested frame interval even if division rounds below its start.
            clock.seek(frame == 0 ? 0.0f : std::nextafter(time, std::numeric_limits<float>::infinity()));
        }
        if (command.toggle) {
            if (clock.isPlaying()) {
                clock.pause();
            } else {
                const float start = clock.playhead();
                const bool reverse = clock.state() == PlaybackState::STOPPED ? preview.reverse : clock.playbackReverse();
                clock.play();
                const float end = clock.clipDuration();
                clock.seek(reverse && start <= 0.0f ? end : !reverse && start >= end ? 0.0f
                                                                                     : start);
                clock.setPlaybackReverse(reverse);
            }
        }
        if (before->playing != clock.isPlaying())
            ++source_transport_revision_;
        if (numbered)
            applyPlySequenceFrame();
        applyTemporalCaptureFrame();
        if (auto* rendering = viewer_->getRenderingManager())
            rendering->markDirty(DirtyFlag::OVERLAY, FrameReason::Overlay);
        return plySourceTransport(uuid);
    }

    void SequencerUIManager::tickObjectPlayback() {
        const auto now = std::chrono::steady_clock::now();
        const float delta = object_tick_ ? std::chrono::duration<float>(now - *object_tick_).count() : 0.0f;
        object_tick_.reset();
        if (source_previews_.empty() || objectTransportLocked())
            return;
        const auto& scene = viewer_->getSceneManager()->getScene();
        for (auto& [uuid, preview] : source_previews_) {
            if (!preview.clock.isPlaying())
                continue;
            const auto* node = scene.getNodeByUuid(uuid);
            if (!node || !scene.isNodeEffectivelyVisible(node->id))
                preview.clock.pause();
            else if (delta > 0.0f)
                preview.clock.update(delta);
            if (preview.clock.isPlaying())
                object_tick_ = now;
            else
                ++source_transport_revision_;
        }
    }

    std::string SequencerUIManager::plyPlayerStatusJson() const {
        const auto* const sequence = controller_.plySequence();
        if (!sequence)
            return {};
        const auto current_frame = requestedPlySequenceFrame();

        size_t resident = 0;
        size_t queued = 0;
        size_t failed = 0;
        bool requested_frame_failed = false;
        bool inflight = false;
        double last_load_ms = 0.0;
        size_t misses = 0;
        size_t fallbacks = 0;
        size_t evictions = 0;
        size_t stale_drops = 0;
        size_t cache_hits = 0;
        size_t cache_misses = 0;
        size_t cache_writes = 0;
        size_t cache_write_failures = 0;
        {
            std::lock_guard lock(ply_stream_mutex_);
            for (const auto state : ply_stream_states_) {
                switch (state) {
                case PlyStreamFrameState::Resident: ++resident; break;
                case PlyStreamFrameState::Queued: ++queued; break;
                case PlyStreamFrameState::Loading: break;
                case PlyStreamFrameState::Failed: ++failed; break;
                case PlyStreamFrameState::Empty: break;
                }
            }
            queued = std::max(queued, ply_stream_requests_.size());
            inflight = ply_stream_inflight_;
            failed = std::max(failed, ply_stream_failed_count_);
            requested_frame_failed = current_frame && ply_stream_failed_frames_.contains(*current_frame);
            last_load_ms = ply_stream_last_load_ms_;
            misses = ply_stream_miss_count_;
            fallbacks = ply_stream_fallback_count_;
            evictions = ply_stream_eviction_count_;
            stale_drops = ply_stream_stale_request_drop_count_;
            cache_hits = ply_stream_cache_hit_count_;
            cache_misses = ply_stream_cache_miss_count_;
            cache_writes = ply_stream_cache_write_count_;
            cache_write_failures = ply_stream_cache_write_fail_count_;
        }

        return std::format(
            "{{\"frame_count\":{},\"displayed_frame\":{},\"requested_frame\":{},\"on_target\":{},"
            "\"resident\":{},\"slots\":{},\"max_slots\":{},\"decode_queue\":{},"
            "\"inflight\":{},\"failed\":{},\"requested_frame_failed\":{},\"last_swap_ms\":{:.3f},"
            "\"last_load_ms\":{:.3f},\"misses\":{},\"fallbacks\":{},"
            "\"evictions\":{},\"stale_queue_drops\":{},\"cache_hits\":{},"
            "\"cache_misses\":{},\"cache_writes\":{},\"cache_write_failures\":{},"
            "\"streaming\":true}}",
            sequence->frames.size(),
            last_ply_sequence_frame_.has_value() ? static_cast<long long>(*last_ply_sequence_frame_) : -1ll,
            current_frame.has_value() ? static_cast<long long>(*current_frame) : -1ll,
            last_ply_sequence_frame_.has_value() && current_frame.has_value() &&
                    *last_ply_sequence_frame_ == *current_frame
                ? "true"
                : "false",
            resident,
            resident,
            std::min(MAX_STREAM_RESIDENT_FRAMES, sequence->frames.size()),
            queued,
            inflight ? 1 : 0,
            failed,
            requested_frame_failed ? "true" : "false",
            0.0,
            last_load_ms,
            misses,
            fallbacks,
            evictions,
            stale_drops,
            cache_hits,
            cache_misses,
            cache_writes,
            cache_write_failures);
    }

    void SequencerUIManager::setCameraAspect(const int width, const int height) {
        if (width < 1 || width > 8192 || height < 1 || height > 8192 || ui_state_.equirectangular)
            return;
        const int divisor = std::gcd(width, height);
        const int w = width / divisor;
        const int h = height / divisor;
        if (ui_state_.camera_width == w && ui_state_.camera_height == h)
            return;
        ui_state_.camera_width = w;
        ui_state_.camera_height = h;
        pip_needs_update_ = true;
        viewer_->projectMarkSessionChapterCommitted("SEQR");
    }

    void SequencerUIManager::showCameraAspectSettings() {
        auto* gui = viewer_->getGuiManager();
        auto* modal = gui ? gui->modalOverlay() : nullptr;
        if (!modal || ui_state_.equirectangular)
            return;
        const std::weak_ptr<void> lifetime = history_lifetime_;
        const std::string save = LOC("common.save");
        core::ModalRequest request;
        request.key = "sequencer.camera_aspect";
        request.title = LOC("sequencer.camera_aspect");
        request.width_dp = 400;
        request.body_rml = std::format(
            R"(<div class="project-form"><label class="modal-field"><span class="modal-field-label">{}</span><input type="text" name="width" value="{}" /></label><label class="modal-field"><span class="modal-field-label">{}</span><input type="text" name="height" value="{}" /></label><div class="modal-note dim-text">{}</div></div>)",
            Rml::StringUtilities::EncodeRml(LOC("sequencer.camera_width")), std::clamp(ui_state_.camera_width, 1, 8192),
            Rml::StringUtilities::EncodeRml(LOC("sequencer.camera_height")), std::clamp(ui_state_.camera_height, 1, 8192),
            Rml::StringUtilities::EncodeRml(LOC("sequencer.camera_aspect_hint")));
        const auto valid = [](const core::ModalResult& result) {
            for (const auto* name : {"width", "height"}) {
                const auto it = result.form_values.find(name);
                if (it == result.form_values.end())
                    return false;
                const auto n = SequencerExportSettings::parseInteger(it->second);
                if (!n || *n < 1 || *n > 8192)
                    return false;
            }
            return true;
        };
        request.buttons = {{save, "primary"}, {LOC("common.cancel"), "secondary"}};
        request.submit_button_label = save;
        request.on_change = [lifetime, modal, valid, save = save](const core::ModalResult& result) {
            if (!lifetime.expired())
                modal->updateForm("sequencer.camera_aspect", std::nullopt,
                                  std::vector<core::ModalButtonSpec>{{save, "primary", !valid(result)}, {LOC("common.cancel"), "secondary"}});
        };
        request.on_result = [this, lifetime, valid, save = save](const core::ModalResult& result) {
            if (lifetime.expired() || result.button_label != save || !valid(result))
                return;
            const int w = *SequencerExportSettings::parseInteger(result.form_values.at("width"));
            const int h = *SequencerExportSettings::parseInteger(result.form_values.at("height"));
            setCameraAspect(w, h);
        };
        modal->enqueue(std::move(request));
    }

    void SequencerUIManager::showExportSettings() {
        auto* const gui = viewer_->getGuiManager();
        auto* const modal = gui ? gui->modalOverlay() : nullptr;
        if (!modal)
            return;

        constexpr const char* key = "sequencer.export_settings";
        const auto draft = std::make_shared<SequencerExportSettings>(ui_state_);
        const std::weak_ptr<void> lifetime = history_lifetime_;
        const std::string export_label = LOC("scene.export");
        const std::string cancel_label = LOC("common.cancel");
        const auto buttons = [this, draft, export_label = export_label, cancel_label = cancel_label]() {
            const bool valid = draft->validated().has_value();
            return std::vector<core::ModalButtonSpec>{
                {export_label, "primary", !valid || (controller_.timeline().realKeyframeCount() == 0 && !controller_.timeline().revealClip())},
                {cancel_label, "secondary", false}};
        };
        const auto body = [this, draft]() {
            const auto escape = [](const std::string& text) { return Rml::StringUtilities::EncodeRml(text); };
            const auto field = [&](const char* name, const char* label, const std::string& value) {
                return std::format(
                    R"(<label class="modal-field"><span class="modal-field-label" data-tooltip="sequencer.export_resolution_hint">{}</span><input data-tooltip="sequencer.export_resolution_hint" type="text" name="{}" value="{}" /></label>)",
                    escape(LOC(label)), name, escape(value));
            };
            std::string html = R"(<div class="project-form sequencer-export-form">)";
            if (controller_.timeline().realKeyframeCount() == 0 && !controller_.timeline().revealClip())
                html += std::format(R"(<div class="modal-note warning-text">{}</div>)", escape(LOC("sequencer.export_no_keyframes")));
            html += R"(<label class="modal-field"><span class="modal-field-label">)";
            html += escape(LOC("sequencer.export_preset"));
            html += R"(</span><select name="preset">)";
            for (int p = 0; p < io::video::getPresetCount(); ++p) {
                const auto preset = static_cast<io::video::VideoPreset>(p);
                if (preset == io::video::VideoPreset::TIKTOK_HD)
                    continue; // Same resolution as TIKTOK; FPS is an independent setting.
                const auto info = io::video::getPresetInfo(preset);
                const int divisor = std::gcd(info.width, info.height);
                const char* orientation = info.width == info.height  ? "sequencer.preset_square"
                                          : info.width > info.height ? "sequencer.preset_landscape"
                                                                     : "sequencer.preset_portrait";
                const std::string label = preset == io::video::VideoPreset::CUSTOM
                                              ? LOC("ui.custom")
                                              : std::format("{} ({}x{}, {}:{})", LOC(orientation), info.width, info.height,
                                                            info.width / divisor, info.height / divisor);
                html += std::format(R"(<option value="{}"{}>{}</option>)", p,
                                    (preset == draft->preset || (preset == io::video::VideoPreset::TIKTOK && draft->preset == io::video::VideoPreset::TIKTOK_HD))
                                        ? " selected=\"selected\""
                                        : "",
                                    escape(label));
            }
            html += "</select></label>";
            html += field("width", "sequencer.export_width", draft->width);
            html += field("height", "sequencer.export_height", draft->height);
            html += std::format(R"(<label class="modal-check"><input type="checkbox" name="aspect_locked" value="1"{} /><span>{}</span></label>)",
                                draft->aspect_locked ? " checked=\"checked\"" : "", escape(LOC("sequencer.export_lock")));
            html += std::format(R"(<div class="modal-field"><span class="modal-field-label">{}</span><span class="modal-field-value" data-form-value="aspect_display">{}</span><button type="button" class="btn btn--secondary" data-form-action="swap">{}</button></div>)",
                                escape(LOC("sequencer.export_aspect")), escape(draft->aspectLabel()), escape(LOC("sequencer.export_swap")));
            if (!ui_state_.equirectangular) {
                html += std::format(R"(<div class="modal-field"><span class="modal-field-label">{}</span><span class="modal-field-value">{}:{}</span></div>)",
                                    escape(LOC("sequencer.camera_aspect")), std::clamp(ui_state_.camera_width, 1, 8192), std::clamp(ui_state_.camera_height, 1, 8192));
                html += std::format(R"(<div data-form-visible="framing_visible" style="display:{}"><label class="modal-field"><span class="modal-field-label">{}</span><select name="framing" data-tooltip="sequencer.export_framing_hint">)",
                                    draft->needsFraming() ? "block" : "none", escape(LOC("sequencer.export_framing")));
                constexpr std::array<const char*, 3> modes{"sequencer.export_fit", "sequencer.export_crop", "sequencer.export_stretch"};
                for (int i = 0; i < 3; ++i)
                    html += std::format(R"(<option value="{}"{}>{}</option>)", i, i == draft->framing ? " selected=\"selected\"" : "", escape(LOC(modes[i])));
                html += "</select></label>";
                html += "</div>";
            }
            html += std::format(R"(<div class="modal-field"><label id="export-framerate-label" class="modal-field-label" for="framerate" data-tooltip="sequencer.export_fps_hint">{}</label><div class="export-fps-combo"><select id="framerate_preset" name="framerate_preset" data-tooltip="sequencer.export_fps_hint">)",
                                escape(LOC("sequencer.export_framerate")));
            for (const auto& fps : SequencerExportSettings::COMMON_FRAME_RATES)
                html += std::format(R"(<option value="{}"{}>{}</option>)", fps.label,
                                    draft->frameratePreset() == fps.label ? " selected=\"selected\"" : "", fps.label);
            html += "</select>";
            html += std::format(R"(<input id="framerate" type="text" name="framerate" value="{}" aria-labelledby="export-framerate-label" data-tooltip="sequencer.export_fps_hint" /></div></div>)", escape(draft->framerate));
            html += std::format(R"(<div class="modal-field"><label id="export-quality-label" class="modal-field-label" for="quality" data-tooltip="sequencer.export_quality_hint">{}</label><div class="export-field-controls"><div class="export-quality-scale"><input type="range" name="quality_slider" aria-labelledby="export-quality-label" data-tooltip="sequencer.export_quality_hint" class="export-quality-slider" min="0" max="51" step="1" value="{}" /></div><div class="export-quality-value"><input id="quality" type="text" name="quality" class="export-quality-number" data-tooltip="sequencer.export_quality_hint" value="{}" /><span class="export-crf-label">CRF</span></div></div></div>)",
                                escape(LOC("sequencer.export_quality")), draft->qualitySliderValue().value_or(33), escape(draft->quality));
            html += "</div>";
            return html;
        };

        core::ModalRequest request;
        request.key = key;
        request.title = LOC("sequencer.export_settings");
        request.width_dp = 560;
        request.body_rml = body();
        request.buttons = buttons();
        request.submit_button_label = export_label;
        request.on_change = [lifetime, modal, draft, buttons = buttons](const core::ModalResult& result) {
            if (lifetime.expired())
                return;
            const auto value = [&](const char* name) -> std::optional<std::string> {
                const auto it = result.form_values.find(name);
                return it == result.form_values.end() ? std::nullopt : std::optional(it->second);
            };
            if (const auto fps = value("framerate"))
                draft->framerate = *fps;
            if (const auto quality = value("quality"))
                draft->quality = *quality;
            if (const auto fit = value("framing")) {
                if (const auto index = SequencerExportSettings::parseInteger(*fit); index && *index <= 2)
                    draft->framing = *index;
            }
            if (result.changed_field == "preset") {
                if (const auto p = value("preset")) {
                    const auto index = SequencerExportSettings::parseInteger(*p);
                    if (index && *index < io::video::getPresetCount()) {
                        draft->selectPreset(static_cast<io::video::VideoPreset>(*index));
                    }
                }
            } else if (result.changed_field == "width" || result.changed_field == "height") {
                const bool width = result.changed_field == "width";
                if (const auto text = value(width ? "width" : "height")) {
                    draft->editDimension(width, *text);
                }
            } else if (result.changed_field == "aspect_locked") {
                draft->setAspectLocked(value("aspect_locked").value_or("") == "1");
            } else if (result.form_action == "swap") {
                draft->swapDimensions();
            } else if (result.changed_field == "framerate_preset") {
                if (const auto fps = value("framerate_preset")) {
                    draft->selectFrameratePreset(*fps);
                }
            } else if (result.changed_field == "quality_slider") {
                if (const auto quality = value("quality_slider"))
                    draft->selectQualitySlider(*quality);
            }
            // Keep every native control alive, including the focused action
            // button. Replacing the form after a click can lose input ownership.
            std::unordered_map<std::string, std::string> controls{
                {"width", draft->width},
                {"height", draft->height},
                {"preset", std::to_string(static_cast<int>(draft->preset))},
                {"aspect_display", draft->aspectLabel()},
                {"framing_visible", draft->needsFraming() ? "1" : ""},
                {"aspect_locked", draft->aspect_locked ? "1" : ""},
                {"framerate", draft->framerate},
                {"framerate_preset", draft->frameratePreset()},
                {"quality", draft->quality}};
            if (result.changed_field != "quality_slider") {
                if (const auto slider = draft->qualitySliderValue())
                    controls.emplace("quality_slider", std::to_string(*slider));
            }
            modal->setFormValues("sequencer.export_settings", controls);
            modal->updateForm("sequencer.export_settings", std::nullopt, buttons());
        };
        request.on_result = [this, lifetime, draft, export_label = export_label](const core::ModalResult& result) {
            if (lifetime.expired() || result.button_label != export_label)
                return;
            // Only an accepted export saves the draft; canceling either dialog
            // leaves the sequence and persisted preferences unchanged.
            const auto options = draft->validated();
            if (!options)
                return;
            if (controller_.timeline().realKeyframeCount() == 0 && !controller_.timeline().revealClip())
                return;
            const auto path = SaveMp4FileDialog("camera_path");
            if (path.empty() || lifetime.expired())
                return;
            if (SequencerExportSettings::apply(*options, ui_state_))
                viewer_->projectMarkSessionChapterCommitted("SEQR");
            core::events::cmd::SequencerExportVideo{
                .width = options->width,
                .height = options->height,
                .framerate = options->framerate,
                .crf = options->crf,
                .path = core::path_to_utf8(path),
                .framerate_denominator = options->framerate_denominator,
                .camera_width = options->camera_width,
                .camera_height = options->camera_height,
                .framing = static_cast<int>(options->framing)}
                .emit();
        };
        modal->enqueue(std::move(request));
    }

    void SequencerUIManager::renderSequencerPanel(const UIContext& /*ctx*/, const ViewportLayout& viewport,
                                                  const float panel_x, const float panel_y,
                                                  const float panel_width, const float panel_height,
                                                  const PanelInputState& panel_input) {
        (void)viewport;
        const bool already_ticked = playback_ticked_before_scene_;
        const float delta_time = already_ticked ? last_panel_delta_time_ : advancePanelClock();
        playback_ticked_before_scene_ = false;
        if (!already_ticked && !export_ply_frame_) {
            if (controller_.isPlaying()) {
                advancePlayback(advancePlaybackClock());
            } else {
                last_playback_tick_time_ = std::nullopt;
                advancePlayback(delta_time);
            }
        } else if (!controller_.isPlaying()) {
            last_playback_tick_time_ = std::nullopt;
        }

        panel_->setFilmStripAttached(ui_state_.show_film_strip);

        panel_input_ = toSequencerPanelInput(panel_input);
        panel_input_.time = panel_elapsed_time_;
        panel_input_.delta_time = delta_time;
        panel_input_.want_capture_mouse = guiFocusState().want_capture_mouse;

        panel_->render(panel_x, panel_y, panel_width, panel_height, panel_input_,
                       viewer_->getRenderingManager(), viewer_->getSceneManager(), film_strip_);

        if (panel_->isHovered())
            guiFocusState().want_capture_mouse = true;
        if (panel_->wantsKeyboard())
            guiFocusState().want_capture_keyboard = true;

        const auto timeline_menu = panel_->consumeContextMenu();
        if (timeline_menu.open) {
            overlay_->showContextMenu(panel_input_.mouse_x, panel_input_.mouse_y,
                                      timeline_menu.keyframe, timeline_menu.time, viewport_edit_mode_, timeline_menu.reveal);
        }

        const auto time_req = panel_->consumeTimeEditRequest();
        if (time_req.active)
            overlay_->showTimeEdit(time_req.keyframe_index, time_req.current_time);

        const auto focal_req = panel_->consumeFocalEditRequest();
        if (focal_req.active)
            overlay_->showFocalEdit(focal_req.keyframe_index, focal_req.current_focal_mm);

        if (panel_->consumeSavePathRequest()) {
            const auto path = gui::SaveJsonFileDialog("camera_path");
            if (!path.empty()) {
                const std::string path_utf8 = lfs::core::path_to_utf8(path);
                if (controller_.saveToJson(path_utf8))
                    LOG_INFO("Camera path saved to {}", path_utf8);
                else
                    LOG_ERROR("Failed to save camera path to {}", path_utf8);
            }
        }

        if (panel_->consumeLoadPathRequest()) {
            const auto path = gui::OpenJsonFileDialog();
            if (!path.empty()) {
                const std::string path_utf8 = lfs::core::path_to_utf8(path);
                if (controller_.loadFromJson(path_utf8)) {
                    LOG_INFO("Camera path loaded from {}", path_utf8);
                    lfs::core::events::state::KeyframeListChanged{
                        .count = controller_.timeline().realKeyframeCount()}
                        .emit();
                } else {
                    LOG_ERROR("Failed to load camera path from {}", path_utf8);
                }
            }
        }

        if (panel_->consumeLoadSequenceRequest()) {
            const auto path = gui::PickFolderDialog();
            if (!path.empty())
                (void)loadPlySequenceFromDirectory(path, 0.0f, true);
        }

        if (panel_->consumeDockToggleRequest()) {
            const PanelSpace target = panel_->isFloating() ? PanelSpace::BottomDock : PanelSpace::Floating;
            if (!PanelRegistry::instance().set_panel_space("native.sequencer", target)) {
                LOG_ERROR("Failed to move sequencer panel to {}",
                          target == PanelSpace::Floating ? "floating" : "bottom dock");
            } else if (target == PanelSpace::BottomDock) {
                if (auto* const gui = viewer_->getGuiManager())
                    gui->activateBottomDockTab("native.sequencer");
            }
        }

        if (panel_->consumeClosePanelRequest()) {
            if (auto* const gui = viewer_->getGuiManager())
                gui->panelLayout().setShowSequencer(false);
            setSequencerEnabled(false);
        }

        if (panel_->consumeExportRequest())
            showExportSettings();

        showTransportContextMenu(panel_->consumeTransportContextMenu());

        applyPlySequenceFrame();
    }

    void SequencerUIManager::showTransportContextMenu(const TransportContextMenuRequest& ctx_req) {
        if (ctx_req.target != TransportContextMenuRequest::Target::NONE) {
            auto& cm = viewer_->getGuiManager()->globalContextMenu();
            std::vector<gui::ContextMenuItem> items;

            using Target = TransportContextMenuRequest::Target;
            switch (ctx_req.target) {
            case Target::SPEED: {
                constexpr std::array<float, 5> values{0.25f, 0.5f, 1.0f, 2.0f, 4.0f};
                for (size_t i = 0; i < values.size(); ++i)
                    items.push_back({std::format("{}x", values[i]), std::format("speed_{}", i),
                                     false, false, false, std::abs(ui_state_.playback_speed - values[i]) < 0.001f});
                break;
            }
            case Target::PATH:
                items.push_back({LOC("sequencer.load_camera_path"), "load_path"});
                items.push_back({LOC("sequencer.save_camera_path"), "save_path", false,
                                 controller_.timeline().realKeyframeCount() == 0 && !controller_.timeline().revealClip()});
                items.push_back({LOC("sequencer.clear_camera_path"), "clear_path", true,
                                 controller_.timeline().realKeyframeCount() == 0 && !controller_.timeline().hasAnimationClip() &&
                                     !controller_.timeline().revealClip()});
                break;
            case Target::PLY:
                if (const auto* sequence = controller_.plySequence())
                    items.push_back({sequence->node_name, "", false, true});
                items.push_back({LOC("sequencer.load_ply_sequence"), "load_ply"});
                break;
            case Target::CAMERA_ASPECT: {
                if (ui_state_.equirectangular)
                    break;
                constexpr std::array<std::pair<int, int>, 7> ratios{{{16, 9}, {9, 16}, {1, 1}, {4, 3}, {3, 2}, {4, 5}, {239, 100}}};
                for (const auto& [w, h] : ratios)
                    items.push_back({std::format("{}:{}", w, h), std::format("aspect_{}_{}", w, h), false, false, false,
                                     static_cast<int64_t>(ui_state_.camera_width) * h == static_cast<int64_t>(ui_state_.camera_height) * w});
                items.push_back({LOC("ui.custom"), "custom_aspect"});
                break;
            }
            case Target::PROJECTION: {
                const auto settings = viewer_->getRenderingManager()->getSettings();
                items.push_back({LOC("toolbar.perspective"), "perspective", false, false, false,
                                 !settings.equirectangular && !settings.orthographic});
                items.push_back({LOC("toolbar.orthographic"), "orthographic", false, false, false,
                                 !settings.equirectangular && settings.orthographic});
                items.push_back({LOC("tooltip.equirectangular"), "panoramic", false, false, false, settings.equirectangular});
                break;
            }
            case Target::SNAP: {
                items.push_back({LOC("context_menu.snap_interval"), "", false, true});
                constexpr std::array<float, 4> snap_values = {0.25f, 0.5f, 1.0f, 2.0f};
                constexpr std::array<const char*, 4> snap_labels = {"0.25s", "0.5s", "1s", "2s"};
                for (size_t i = 0; i < snap_values.size(); ++i) {
                    bool active = std::abs(ui_state_.snap_interval - snap_values[i]) < 0.01f;
                    items.push_back({snap_labels[i],
                                     std::format("snap_{}", snap_values[i]),
                                     false, false, false, active});
                }
                break;
            }
            case Target::PREVIEW: {
                items.push_back({LOC("context_menu.preview_scale"), "", false, true});
                constexpr std::array<float, 5> scale_values = {0.5f, 0.75f, 1.0f, 1.5f, 2.0f};
                constexpr std::array<const char*, 5> scale_labels = {"0.5x", "0.75x", "1.0x", "1.5x", "2.0x"};
                for (size_t i = 0; i < scale_values.size(); ++i) {
                    bool active = std::abs(ui_state_.pip_preview_scale - scale_values[i]) < 0.01f;
                    items.push_back({scale_labels[i],
                                     std::format("scale_{}", scale_values[i]),
                                     false, false, false, active});
                }
                break;
            }
            case Target::REVEAL:
                for (size_t i = 0; i + 1 < reveal_effect_keys.size(); ++i)
                    items.push_back({LOC(reveal_effect_keys[i]), std::format("reveal_{}", i + 1)});
                items.push_back({LOC("sequencer.reveal_effect_custom"), "", true, true});
                if (auto* service = controller_.shaderService())
                    for (const auto& asset : service->assets())
                        items.push_back({asset.name, "reveal_asset_" + asset.id.to_string(), false, false, true});
                break;
            default:
                break;
            }

            if (!items.empty()) {
                const auto target = ctx_req.target;
                const std::weak_ptr<void> lifetime = history_lifetime_;
                cm.request(std::move(items), ctx_req.screen_x, ctx_req.screen_y,
                           [this, target, lifetime](std::string_view action) {
                               if (lifetime.expired())
                                   return;
                               switch (target) {
                               case Target::SPEED: {
                                   constexpr std::array<float, 5> values{0.25f, 0.5f, 1.0f, 2.0f, 4.0f};
                                   for (size_t i = 0; i < values.size(); ++i) {
                                       if (action == std::format("speed_{}", i)) {
                                           ui_state_.playback_speed = values[i];
                                           controller_.setPlaybackSpeed(values[i]);
                                           break;
                                       }
                                   }
                                   break;
                               }
                               case Target::PATH:
                                   if (action == "load_path")
                                       panel_->requestLoadPath();
                                   else if (action == "save_path")
                                       panel_->requestSavePath();
                                   else if (action == "clear_path") {
                                       core::ModalRequest request;
                                       request.key = "sequencer.clear_camera_path";
                                       request.title = LOC("sequencer.clear_camera_path");
                                       request.body_rml = Rml::StringUtilities::EncodeRml(LOC("sequencer.clear_camera_path_hint"));
                                       const std::string confirm = LOC("context_menu.confirm");
                                       request.buttons = {{LOC("common.cancel"), "secondary"}, {confirm, "error"}};
                                       request.submit_button_label = LOC("common.cancel");
                                       request.on_result = [this, lifetime, confirm = confirm](const core::ModalResult& result) {
                                           if (!lifetime.expired() && result.button_label == confirm) {
                                               controller_.clearKeyframes();
                                               lfs::core::events::state::KeyframeListChanged{.count = 0}.emit();
                                           }
                                       };
                                       viewer_->getGuiManager()->modalOverlay()->enqueue(std::move(request));
                                   }
                                   break;
                               case Target::PLY:
                                   if (action == "load_ply")
                                       panel_->requestLoadSequence();
                                   break;
                               case Target::CAMERA_ASPECT: {
                                   if (ui_state_.equirectangular)
                                       break;
                                   if (action == "custom_aspect") {
                                       showCameraAspectSettings();
                                       break;
                                   }
                                   constexpr std::array<std::pair<int, int>, 7> ratios{{{16, 9}, {9, 16}, {1, 1}, {4, 3}, {3, 2}, {4, 5}, {239, 100}}};
                                   for (const auto& [w, h] : ratios) {
                                       if (action == std::format("aspect_{}_{}", w, h)) {
                                           setCameraAspect(w, h);
                                           break;
                                       }
                                   }
                                   break;
                               }
                               case Target::PROJECTION: {
                                   if (action != "perspective" && action != "orthographic" && action != "panoramic")
                                       break;
                                   auto* rendering = viewer_->getRenderingManager();
                                   if (!rendering)
                                       break;
                                   const bool panoramic = action == "panoramic";
                                   const bool orthographic = action == "orthographic";
                                   if (rendering->getSettings().orthographic != orthographic) {
                                       const auto& camera = viewer_->getViewport().camera;
                                       rendering->setOrthographic(orthographic, viewer_->getGuiManager()->getViewportSize().y,
                                                                  glm::length(camera.pivot - camera.t));
                                       lfs::vis::apply_set_ortho_scale(std::nullopt);
                                   }
                                   ui_state_.equirectangular = panoramic;
                                   core::events::ui::RenderSettingsChanged{.equirectangular = panoramic}.emit();
                                   viewer_->projectMarkSessionChapterCommitted("VIEW");
                                   pip_needs_update_ = true;
                                   break;
                               }
                               case Target::SNAP:
                                   for (const float value : {0.25f, 0.5f, 1.0f, 2.0f}) {
                                       if (action == std::format("snap_{}", value))
                                           ui_state_.snap_interval = value;
                                   }
                                   break;
                               case Target::PREVIEW:
                                   for (const float value : {0.5f, 0.75f, 1.0f, 1.5f, 2.0f}) {
                                       if (action == std::format("scale_{}", value))
                                           ui_state_.pip_preview_scale = value;
                                   }
                                   break;
                               case Target::REVEAL: {
                                   if (!action.starts_with("reveal_"))
                                       break;
                                   const auto asset = action.starts_with("reveal_asset_")
                                                          ? core::Uuid::from_string(action.substr(13))
                                                          : std::nullopt;
                                   const int effect = asset ? 12 : std::stoi(std::string(action.substr(7)));
                                   if (effect < 1 || effect > 12 || (effect == 12 && !asset))
                                       break;
                                   controller_.beginRevealEdit();
                                   auto clip = controller_.timeline().revealClip();
                                   const bool shorten =
                                       !clip && controller_.timeline().realKeyframeCount() == 0 &&
                                       !controller_.hasPlySequence() &&
                                       controller_.clipDuration() == sequencer::DEFAULT_CLIP_DURATION_SECONDS;
                                   if (!clip) {
                                       const float start = std::min(controller_.playhead(), sequencer::MAX_SEQUENCER_TIME_SECONDS - 3.0f);
                                       clip = sequencer::RevealClip{start, start + 3.0f, 0.1f};
                                   }
                                   clip->effect = static_cast<sequencer::RevealEffect>(effect);
                                   clip->shader_id = asset;
                                   if (auto changed = controller_.setRevealClip(clip); !changed)
                                       LOG_WARN("Reveal edit rejected: {}", changed.error().user_message());
                                   else if (shorten)
                                       controller_.setClipDuration(clip->end);
                                   controller_.endRevealEdit();
                                   break;
                               }
                               case Target::NONE:
                                   break;
                               }
                           });
            }
        }
    }

    void SequencerUIManager::renderCameraPath(const ViewportLayout& viewport) {
        constexpr float PATH_THICKNESS = 2.0f;
        constexpr float PATH_SAMPLE_RADIUS = 2.5f;
        constexpr float FRUSTUM_THICKNESS = 1.5f;
        constexpr float NDC_CULL_MARGIN = 1.5f;
        constexpr size_t MAX_PATH_SAMPLE_MARKERS = 2000;
        constexpr float FRUSTUM_DEPTH = 0.25f;
        const float camera_aspect = static_cast<float>(std::clamp(ui_state_.camera_width, 1, 8192)) /
                                    std::clamp(ui_state_.camera_height, 1, 8192);
        constexpr float HIT_RADIUS = 15.0f;

        const auto& timeline = controller_.timeline();
        if (timeline.empty())
            return;

        const auto& vp = viewer_->getViewport();
        auto* const rm = viewer_->getRenderingManager();
        if (!rm)
            return;
        const auto& settings = rm->getSettings();
        const glm::ivec2 vp_size(static_cast<int>(viewport.size.x), static_cast<int>(viewport.size.y));
        const auto* const rendering_manager = static_cast<const RenderingManager*>(rm);

        struct CameraPathPanel {
            SplitViewPanelId panel_id = SplitViewPanelId::Left;
            const Viewport* viewport = nullptr;
            glm::vec2 projection_pos{0.0f};
            glm::vec2 projection_size{0.0f};
            glm::ivec2 render_size{0};
            gui::ClipRect clip_rect{};

            [[nodiscard]] bool valid() const {
                return viewport != nullptr &&
                       projection_size.x > 0.0f &&
                       projection_size.y > 0.0f &&
                       render_size.x > 0 &&
                       render_size.y > 0 &&
                       clip_rect.width > 0 &&
                       clip_rect.height > 0;
            }

            [[nodiscard]] bool contains(const float x, const float y) const {
                return x >= static_cast<float>(clip_rect.x) &&
                       x <= static_cast<float>(clip_rect.x + clip_rect.width) &&
                       y >= static_cast<float>(clip_rect.y) &&
                       y <= static_cast<float>(clip_rect.y + clip_rect.height);
            }
        };

        std::vector<CameraPathPanel> panels;
        panels.reserve(2);

        const auto add_viewer_panel = [&](const std::optional<RenderingManager::ViewerPanelInfo>& info_opt) {
            if (!info_opt || !info_opt->valid())
                return;
            const auto& info = *info_opt;
            panels.push_back(CameraPathPanel{
                .panel_id = info.panel,
                .viewport = info.viewport,
                .projection_pos = {info.x, info.y},
                .projection_size = {info.width, info.height},
                .render_size = {info.render_width, info.render_height},
                .clip_rect = {
                    static_cast<int>(std::round(info.x)),
                    static_cast<int>(std::round(info.y)),
                    static_cast<int>(std::round(info.width)),
                    static_cast<int>(std::round(info.height)),
                },
            });
        };

        if (rm->isIndependentSplitViewActive()) {
            add_viewer_panel(rendering_manager->resolveViewerPanel(
                vp, viewport.pos, viewport.size, std::nullopt, SplitViewPanelId::Left));
            add_viewer_panel(rendering_manager->resolveViewerPanel(
                vp, viewport.pos, viewport.size, std::nullopt, SplitViewPanelId::Right));
        }

        if (panels.empty()) {
            const int clip_x = static_cast<int>(std::round(viewport.pos.x));
            const int clip_y = static_cast<int>(std::round(viewport.pos.y));
            const int clip_w = static_cast<int>(std::round(viewport.size.x));
            const int clip_h = static_cast<int>(std::round(viewport.size.y));
            std::vector<gui::ClipRect> clip_rects;
            clip_rects.reserve(2);

            if (const auto divider_x = rm->getSplitDividerScreenX(viewport.pos, viewport.size);
                divider_x.has_value()) {
                const int divider =
                    std::clamp(static_cast<int>(std::round(*divider_x)), clip_x, clip_x + clip_w);
                if (divider > clip_x)
                    clip_rects.push_back({clip_x, clip_y, divider - clip_x, clip_h});
                if (divider < clip_x + clip_w)
                    clip_rects.push_back({divider, clip_y, clip_x + clip_w - divider, clip_h});
            }

            if (clip_rects.empty())
                clip_rects.push_back({clip_x, clip_y, clip_w, clip_h});

            for (size_t i = 0; i < clip_rects.size(); ++i) {
                panels.push_back(CameraPathPanel{
                    .panel_id = (i == 0) ? SplitViewPanelId::Left : SplitViewPanelId::Right,
                    .viewport = &vp,
                    .projection_pos = viewport.pos,
                    .projection_size = viewport.size,
                    .render_size = vp_size,
                    .clip_rect = clip_rects[i],
                });
            }
        }

        if (panels.empty())
            return;

        if (viewport_edit_mode_ != SequencerViewportEditMode::None) {
            const auto selected = controller_.selectedKeyframe();
            const auto* const selected_keyframe =
                selected.has_value() && *selected < timeline.size()
                    ? timeline.getKeyframe(*selected)
                    : nullptr;
            if (!selected_keyframe || selected_keyframe->is_loop_point) {
                viewport_edit_mode_ = SequencerViewportEditMode::None;
                keyframe_gizmo_active_ = false;
            }
        }

        const auto projectToScreen = [&](const CameraPathPanel& panel,
                                         const glm::vec3& pos) -> glm::vec2 {
            const auto projected = lfs::rendering::projectWorldPoint(
                panel.viewport->getRotationMatrix(),
                panel.viewport->getTranslation(),
                panel.render_size,
                pos,
                settings.focal_length_mm,
                settings.orthographic,
                panel.viewport->ortho_scale_override.value_or(settings.ortho_scale));
            if (!projected)
                return {-10000.0f, -10000.0f};
            const float scale_x =
                panel.projection_size.x / static_cast<float>(std::max(panel.render_size.x, 1));
            const float scale_y =
                panel.projection_size.y / static_cast<float>(std::max(panel.render_size.y, 1));
            return {
                panel.projection_pos.x + projected->x * scale_x,
                panel.projection_pos.y + projected->y * scale_y,
            };
        };

        const auto isVisible = [&](const CameraPathPanel& panel,
                                   const glm::vec3& pos) -> bool {
            const auto projected = lfs::rendering::projectWorldPoint(
                panel.viewport->getRotationMatrix(),
                panel.viewport->getTranslation(),
                panel.render_size,
                pos,
                settings.focal_length_mm,
                settings.orthographic,
                panel.viewport->ortho_scale_override.value_or(settings.ortho_scale));
            if (!projected)
                return false;
            const float margin_x =
                (NDC_CULL_MARGIN - 1.0f) * 0.5f * static_cast<float>(panel.render_size.x);
            const float margin_y =
                (NDC_CULL_MARGIN - 1.0f) * 0.5f * static_cast<float>(panel.render_size.y);
            return projected->x >= -margin_x &&
                   projected->x <= static_cast<float>(panel.render_size.x) + margin_x &&
                   projected->y >= -margin_y &&
                   projected->y <= static_cast<float>(panel.render_size.y) + margin_y;
        };

        const auto toColor = [](const ThemeColor& c, const float alpha) -> glm::vec4 {
            return {c.x, c.y, c.z, alpha};
        };

        const auto& t = theme();
        const auto* const wm = viewer_->getWindowManager();
        const glm::ivec2 screen_size = wm ? wm->getFramebufferSize() : glm::ivec2{};
        const glm::ivec2 framebuffer_size = wm ? wm->getFramebufferSize() : glm::ivec2{};
        const int screen_w = screen_size.x;
        const int screen_h = screen_size.y;
        const int fb_w = framebuffer_size.x;
        const int fb_h = framebuffer_size.y;

        const double path_framerate = static_cast<double>(std::max(ui_state_.framerate, 1)) /
                                      std::max(ui_state_.framerate_denominator, 1);
        const float base_path_time_step = 1.0f / static_cast<float>(path_framerate);
        const float path_duration = std::max(timeline.endTime() - timeline.startTime(), 0.0f);
        const size_t target_render_samples = std::clamp<size_t>(
            static_cast<size_t>(
                std::ceil(std::max(viewport.size.x, 1.0f) * PATH_SAMPLES_PER_VIEWPORT_PIXEL)),
            MIN_PATH_RENDER_SAMPLES, MAX_PATH_RENDER_SAMPLES);
        const float capped_path_time_step =
            (path_duration > 0.0f && target_render_samples > 1)
                ? path_duration / static_cast<float>(target_render_samples - 1)
                : base_path_time_step;
        const float path_time_step = std::max(base_path_time_step, capped_path_time_step);
        const auto path_points = timeline.generatePathAtTimeStep(path_time_step);

        const auto& input = viewer_->getWindowManager()->frameInput();
        const float mouse_x = input.mouse_x;
        const float mouse_y = input.mouse_y;
        const CameraPathPanel* mouse_panel = nullptr;
        for (const auto& panel : panels) {
            if (panel.contains(mouse_x, mouse_y)) {
                mouse_panel = &panel;
                break;
            }
        }

        std::optional<size_t> hovered_keyframe;
        float closest_dist = HIT_RADIUS;

        const glm::vec4 frustum_color = toColor(t.palette.primary, 0.7f);
        const glm::vec4 hovered_frustum_color = toColor(lighten(t.palette.primary, 0.15f), 0.85f);
        const glm::vec4 selected_frustum_color = toColor(lighten(t.palette.primary, 0.3f), 0.9f);

        if (mouse_panel) {
            for (size_t i = 0; i < timeline.keyframes().size(); ++i) {
                const auto& kf = timeline.keyframes()[i];
                if (kf.is_loop_point)
                    continue;
                if (!isVisible(*mouse_panel, kf.position))
                    continue;

                const glm::vec2 s_apex = projectToScreen(*mouse_panel, kf.position);
                const float dx = mouse_x - s_apex.x;
                const float dy = mouse_y - s_apex.y;
                const float dist = std::sqrt(dx * dx + dy * dy);
                if (dist < closest_dist) {
                    closest_dist = dist;
                    hovered_keyframe = i;
                }
            }
        }

        const auto drawOverlay = [&](const CameraPathPanel& panel) {
            if (path_points.size() >= 2) {
                const glm::vec4 path_color = toColor(t.palette.primary, 0.8f);
                const glm::vec4 sample_color = toColor(t.palette.primary, 0.45f);
                for (size_t i = 0; i + 1 < path_points.size(); ++i) {
                    if (!isVisible(panel, path_points[i]) && !isVisible(panel, path_points[i + 1]))
                        continue;
                    line_renderer_.addLine(projectToScreen(panel, path_points[i]),
                                           projectToScreen(panel, path_points[i + 1]),
                                           path_color, PATH_THICKNESS);
                }

                const size_t marker_stride =
                    std::max<size_t>(path_points.size() / MAX_PATH_SAMPLE_MARKERS, 1);
                for (size_t i = 0; i < path_points.size(); i += marker_stride) {
                    if (!isVisible(panel, path_points[i]))
                        continue;
                    line_renderer_.addCircleFilled(projectToScreen(panel, path_points[i]),
                                                   PATH_SAMPLE_RADIUS,
                                                   sample_color, 10);
                }
            }

            for (size_t i = 0; i < timeline.keyframes().size(); ++i) {
                const auto& kf = timeline.keyframes()[i];
                if (kf.is_loop_point)
                    continue;
                if (!isVisible(panel, kf.position))
                    continue;

                const glm::vec2 s_apex = projectToScreen(panel, kf.position);
                const bool selected = controller_.selectedKeyframe() == i;
                const bool hovered = mouse_panel == &panel && hovered_keyframe == i;
                glm::vec4 color = frustum_color;
                if (selected)
                    color = selected_frustum_color;
                else if (hovered)
                    color = hovered_frustum_color;
                const float thickness = selected ? FRUSTUM_THICKNESS * 1.5f : FRUSTUM_THICKNESS;

                const float half_vfov = rendering::focalLengthToVFovRad(kf.focal_length_mm) * 0.5f;
                const float half_h = std::tan(half_vfov) * FRUSTUM_DEPTH;
                const float half_w = half_h * camera_aspect;

                const glm::mat3 rot_mat = glm::mat3_cast(kf.rotation);
                const glm::vec3 forward = rendering::cameraForward(rot_mat);
                const glm::vec3 up = rendering::cameraUp(rot_mat);
                const glm::vec3 right = rendering::cameraRight(rot_mat);

                const glm::vec3 apex = kf.position;
                const glm::vec3 base_center = apex + forward * FRUSTUM_DEPTH;
                const glm::vec3 tl = base_center + up * half_h - right * half_w;
                const glm::vec3 tr = base_center + up * half_h + right * half_w;
                const glm::vec3 bl = base_center - up * half_h - right * half_w;
                const glm::vec3 br = base_center - up * half_h + right * half_w;

                const glm::vec2 s_tl = projectToScreen(panel, tl);
                const glm::vec2 s_tr = projectToScreen(panel, tr);
                const glm::vec2 s_bl = projectToScreen(panel, bl);
                const glm::vec2 s_br = projectToScreen(panel, br);

                line_renderer_.addLine(s_apex, s_tl, color, thickness);
                line_renderer_.addLine(s_apex, s_tr, color, thickness);
                line_renderer_.addLine(s_apex, s_bl, color, thickness);
                line_renderer_.addLine(s_apex, s_br, color, thickness);

                line_renderer_.addLine(s_tl, s_tr, color, thickness);
                line_renderer_.addLine(s_tr, s_br, color, thickness);
                line_renderer_.addLine(s_br, s_bl, color, thickness);
                line_renderer_.addLine(s_bl, s_tl, color, thickness);

                const glm::vec3 up_tip = base_center + up * half_h * 1.3f;
                const glm::vec2 s_up = projectToScreen(panel, up_tip);
                line_renderer_.addTriangleFilled(s_up, s_tl, s_tr, color);
            }

            if (!controller_.isStopped()) {
                const auto state = controller_.currentCameraState();
                if (isVisible(panel, state.position)) {
                    const glm::vec4 playhead_color = toColor(t.palette.error, 1.0f);
                    constexpr float PLAYHEAD_FRUSTUM_DEPTH = 0.20f;

                    const float ph_half_vfov = rendering::focalLengthToVFovRad(state.focal_length_mm) * 0.5f;
                    const float ph_half_h = std::tan(ph_half_vfov) * PLAYHEAD_FRUSTUM_DEPTH;
                    const float ph_half_w = ph_half_h * camera_aspect;

                    const glm::mat3 rot_mat = glm::mat3_cast(state.rotation);
                    const glm::vec3 forward = rendering::cameraForward(rot_mat);
                    const glm::vec3 up = rendering::cameraUp(rot_mat);
                    const glm::vec3 right = rendering::cameraRight(rot_mat);

                    const glm::vec3 apex = state.position;
                    const glm::vec3 base_center = apex + forward * PLAYHEAD_FRUSTUM_DEPTH;
                    const glm::vec3 tl = base_center + up * ph_half_h - right * ph_half_w;
                    const glm::vec3 tr = base_center + up * ph_half_h + right * ph_half_w;
                    const glm::vec3 bl = base_center - up * ph_half_h - right * ph_half_w;
                    const glm::vec3 br = base_center - up * ph_half_h + right * ph_half_w;

                    const glm::vec2 s_apex = projectToScreen(panel, apex);
                    const glm::vec2 s_tl = projectToScreen(panel, tl);
                    const glm::vec2 s_tr = projectToScreen(panel, tr);
                    const glm::vec2 s_bl = projectToScreen(panel, bl);
                    const glm::vec2 s_br = projectToScreen(panel, br);

                    line_renderer_.addLine(s_apex, s_tl, playhead_color, FRUSTUM_THICKNESS);
                    line_renderer_.addLine(s_apex, s_tr, playhead_color, FRUSTUM_THICKNESS);
                    line_renderer_.addLine(s_apex, s_bl, playhead_color, FRUSTUM_THICKNESS);
                    line_renderer_.addLine(s_apex, s_br, playhead_color, FRUSTUM_THICKNESS);

                    line_renderer_.addLine(s_tl, s_tr, playhead_color, FRUSTUM_THICKNESS);
                    line_renderer_.addLine(s_tr, s_br, playhead_color, FRUSTUM_THICKNESS);
                    line_renderer_.addLine(s_br, s_bl, playhead_color, FRUSTUM_THICKNESS);
                    line_renderer_.addLine(s_bl, s_tl, playhead_color, FRUSTUM_THICKNESS);

                    const glm::vec3 up_tip = base_center + up * ph_half_h * 1.3f;
                    const glm::vec2 s_up = projectToScreen(panel, up_tip);
                    line_renderer_.addTriangleFilled(s_up, s_tl, s_tr, playhead_color);
                }
            }
        };

        for (const auto& panel : panels) {
            line_renderer_.begin(screen_w, screen_h, fb_w, fb_h, panel.clip_rect);
            drawOverlay(panel);
            line_renderer_.end();
        }

        const bool overlay_blocks_mouse =
            overlay_->wantsInput() || overlay_->isMouseOverEditOverlay(mouse_x, mouse_y);
        const bool mouse_blocked_by_ui =
            overlay_blocks_mouse ||
            guiFocusState().want_capture_mouse;

        if (mouse_panel && !mouse_blocked_by_ui && hovered_keyframe.has_value()) {
            const auto* const hovered = timeline.getKeyframe(*hovered_keyframe);
            if (hovered && !hovered->is_loop_point) {
                if (input.mouse_clicked[0] &&
                    !isRotationGizmoHovered() &&
                    !isTranslationGizmoHovered()) {
                    beginViewportKeyframeEdit(*hovered_keyframe);
                    guiFocusState().want_capture_mouse = true;
                }
                if (input.mouse_clicked[1]) {
                    overlay_->showContextMenu(mouse_x, mouse_y, hovered_keyframe,
                                              hovered->time, viewport_edit_mode_);
                    guiFocusState().want_capture_mouse = true;
                }
            }
        }
    }

    void SequencerUIManager::renderKeyframeGizmo(const UIContext& ctx, const ViewportLayout& viewport) {
        // This gizmo reads raw frame input rather than the masked panel input.
        const auto* const gui = viewer_ ? viewer_->getGuiManager() : nullptr;
        const auto* const modal = gui ? gui->modalOverlay() : nullptr;
        if (modal && (modal->isOpen() || modal->hasPendingRequest()))
            return;

        if (viewport_edit_mode_ == SequencerViewportEditMode::None)
            return;

        const auto selected = controller_.selectedKeyframe();
        const auto selected_id = controller_.selectedKeyframeId();
        if (!selected.has_value() || !selected_id.has_value()) {
            viewport_edit_mode_ = SequencerViewportEditMode::None;
            keyframe_gizmo_active_ = false;
            return;
        }

        const auto& timeline = controller_.timeline();
        const auto* const kf = timeline.getKeyframe(*selected);
        if (!kf || kf->is_loop_point) {
            viewport_edit_mode_ = SequencerViewportEditMode::None;
            keyframe_gizmo_active_ = false;
            return;
        }

        auto* const rendering_manager = viewer_ ? viewer_->getRenderingManager() : nullptr;
        if (!rendering_manager)
            return;

        auto& primary_viewport = ctx.viewer ? ctx.viewer->getViewport() : viewer_->getViewport();
        const auto& settings = rendering_manager->getSettings();

        const auto& input = viewer_->getWindowManager()->frameInput();
        std::optional<glm::vec2> screen_point;
        if (input.mouse_x >= viewport.pos.x &&
            input.mouse_x <= viewport.pos.x + viewport.size.x &&
            input.mouse_y >= viewport.pos.y &&
            input.mouse_y <= viewport.pos.y + viewport.size.y) {
            screen_point = glm::vec2(input.mouse_x, input.mouse_y);
        }

        const Viewport* gizmo_viewport = &primary_viewport;
        glm::vec2 rect_pos = viewport.pos;
        glm::vec2 rect_size = viewport.size;
        glm::ivec2 render_size(static_cast<int>(std::round(viewport.size.x)),
                               static_cast<int>(std::round(viewport.size.y)));

        if (rendering_manager->isIndependentSplitViewActive()) {
            auto panel = rendering_manager->resolveViewerPanel(
                primary_viewport, viewport.pos, viewport.size, screen_point, std::nullopt);
            if (!panel || !panel->valid()) {
                panel = rendering_manager->resolveViewerPanel(
                    primary_viewport,
                    viewport.pos,
                    viewport.size,
                    std::nullopt,
                    rendering_manager->getFocusedSplitPanel());
            }
            if (panel && panel->valid()) {
                gizmo_viewport = panel->viewport;
                rect_pos = {panel->x, panel->y};
                rect_size = {panel->width, panel->height};
                render_size = {panel->render_width, panel->render_height};
            }
        }

        if (!gizmo_viewport || rect_size.x <= 0.0f || rect_size.y <= 0.0f ||
            render_size.x <= 0 || render_size.y <= 0) {
            return;
        }

        const glm::mat4 view = gizmo_viewport->getViewMatrix();
        const glm::mat4 projection = lfs::rendering::createProjectionMatrixFromFocal(
            render_size,
            settings.focal_length_mm,
            settings.orthographic,
            gizmo_viewport->ortho_scale_override.value_or(settings.ortho_scale));

        const glm::mat3 rot_mat = glm::mat3_cast(kf->rotation);
        glm::mat4 gizmo_matrix(rot_mat);
        gizmo_matrix[3] = glm::vec4(kf->position, 1.0f);

        const bool rotate_mode = viewport_edit_mode_ == SequencerViewportEditMode::Rotate;

        NativeOverlayDrawList draw_list;
        const glm::vec2 clip_min(rect_pos.x, rect_pos.y);
        const glm::vec2 clip_max(rect_pos.x + rect_size.x, rect_pos.y + rect_size.y);
        draw_list.PushClipRect(clip_min, clip_max, true);
        const auto& frame_input = viewer_->getWindowManager()->frameInput();
        const NativeGizmoInput gizmo_input{
            .mouse_pos = {frame_input.mouse_x, frame_input.mouse_y},
            .mouse_left_down = frame_input.mouse_down[0],
            .mouse_left_clicked = frame_input.mouse_clicked[0],
        };
        const bool snap_modifier = (frame_input.key_mods & SDL_KMOD_CTRL) != 0;

        bool changed = false;
        bool is_using = false;
        glm::mat3 rotation_delta(1.0f);

        if (rotate_mode) {
            RotationGizmoConfig rotation_config;
            rotation_config.id = 4000;
            rotation_config.viewport_pos = rect_pos;
            rotation_config.viewport_size = rect_size;
            rotation_config.view = view;
            rotation_config.projection = projection;
            rotation_config.pivot_world = kf->position;
            rotation_config.orientation_world = rot_mat;
            rotation_config.draw_list = &draw_list;
            rotation_config.input = gizmo_input;
            rotation_config.snap = snap_modifier;
            rotation_config.snap_degrees = 5.0f;

            const auto rotation_result = drawRotationGizmo(rotation_config);
            changed = rotation_result.changed;
            is_using = rotation_result.active;
            rotation_delta = rotation_result.delta_rotation;
            if (rotation_result.hovered || rotation_result.active)
                guiFocusState().want_capture_mouse = true;
        } else {
            TranslationGizmoConfig translation_config;
            translation_config.id = 4000;
            translation_config.viewport_pos = rect_pos;
            translation_config.viewport_size = rect_size;
            translation_config.view = view;
            translation_config.projection = projection;
            translation_config.pivot_world = kf->position;
            translation_config.orientation_world = glm::mat3(1.0f);
            translation_config.draw_list = &draw_list;
            translation_config.input = gizmo_input;
            translation_config.snap = snap_modifier;
            translation_config.snap_units = 0.1f;

            const auto translation_result = drawTranslationGizmo(translation_config);
            changed = translation_result.changed;
            is_using = translation_result.active;
            if (translation_result.active) {
                const glm::vec3 translated_position = kf->position + translation_result.delta_translation;
                gizmo_matrix[3] = glm::vec4(translated_position, 1.0f);
            }
            if (translation_result.hovered || translation_result.active)
                guiFocusState().want_capture_mouse = true;
        }

        if (is_using)
            guiFocusState().want_capture_mouse = true;

        if (is_using && !keyframe_gizmo_active_)
            keyframe_gizmo_active_ = true;

        if (changed) {
            const glm::vec3 new_pos(gizmo_matrix[3]);
            const glm::quat new_rot = rotate_mode
                                          ? glm::normalize(glm::quat_cast(rotation_delta * rot_mat))
                                          : glm::normalize(glm::quat_cast(glm::mat3(gizmo_matrix)));
            if (controller_.updateKeyframeById(
                    *selected_id,
                    new_pos,
                    new_rot,
                    kf->focal_length_mm)) {
                rendering_manager->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
            }
        }

        if (!is_using && keyframe_gizmo_active_) {
            keyframe_gizmo_active_ = false;
            lfs::core::events::state::KeyframeListChanged{
                .count = controller_.timeline().realKeyframeCount()}
                .emit();
        }

        draw_list.PopClipRect();
    }

    std::optional<std::filesystem::path> SequencerUIManager::datasetCaptureManifest(const std::filesystem::path& directory) {
        if (lfs::training::is_synchronized_colmap_capture_manifest(directory))
            return directory;
        auto manifest = lfs::training::temporal_capture_manifest_in_directory(directory);
        if (manifest && manifest->filename() == "sequence.json" && !readPlySequenceReference(directory).is_null())
            return std::nullopt;
        return manifest;
    }

    bool SequencerUIManager::couldBeNumberedPlyDrop(const std::vector<std::filesystem::path>& paths) {
        return std::ranges::any_of(paths, [](const auto& path) {
            return numberedPlyStem(path).has_value();
        });
    }

    PlyDropProbe SequencerUIManager::detectDroppedPlySequences(
        const std::vector<std::filesystem::path>& paths) {
        if (paths.empty())
            return {};
        std::error_code ec;
        const auto& first = paths.front();
        const bool directory = paths.size() == 1 && lfs::core::native_fs::is_directory(first, ec);
        const auto picked_stem = paths.size() == 1 && !directory ? numberedPlyStem(first) : std::nullopt;
        if (ec || (paths.size() == 1 && !directory && !picked_stem))
            return {};

        const auto parent_directory = [](const auto& path) {
            return path.parent_path().empty() ? std::filesystem::path(".") : path.parent_path();
        };
        auto folder_metadata = directory ? readPlySequenceReference(first) : nlohmann::json{};
        auto candidates = directory || picked_stem
                              ? listPlyFrames(directory ? first : parent_directory(first), ec)
                              : paths;
        if (ec)
            return {};
        using Key = std::pair<std::filesystem::path, std::string>;
        using Frame = std::pair<std::string, std::filesystem::path>;
        std::map<Key, std::vector<Frame>> groups;
        for (const auto& path : candidates) {
            const auto stem = numberedPlyStem(path);
            if (stem && (!picked_stem || stem->first == picked_stem->first))
                groups[{parent_directory(path).lexically_normal(), stem->first}].emplace_back(stem->second, path);
        }

        PlyDropProbe result;
        if (directory) {
            std::ranges::sort(candidates);
            result.separate = candidates;
        } else {
            result.separate = paths;
        }
        std::map<std::filesystem::path, nlohmann::json> metadata_by_directory;
        for (auto& [key, group] : groups) {
            std::ranges::sort(group, [](const Frame& a, const Frame& b) {
                if (a.first.size() != b.first.size())
                    return a.first.size() < b.first.size();
                return a < b;
            });
            group.erase(std::unique(group.begin(), group.end()), group.end());
            if (group.size() < 2 || !lfs::io::is_gaussian_splat_ply(group.front().second) ||
                !lfs::io::is_gaussian_splat_ply(group.back().second))
                continue;

            auto& candidate = result.groups.emplace_back();
            std::string next;
            std::string previous;
            for (auto& [number, path] : group) {
                candidate.frames.push_back(std::move(path));
                if (number == previous) {
                    candidate.duplicate = true;
                    continue;
                }
                candidate.gap |= !next.empty() && next != number;
                previous = number;
                next = number;
                const auto last = next.find_last_not_of('9');
                if (last == std::string::npos) {
                    next = '1' + std::string(next.size(), '0');
                } else {
                    ++next[last];
                    std::fill(next.begin() + last + 1, next.end(), '0');
                }
            }
            if (candidate.duplicate)
                continue;
            // Dropping a single training checkpoint export like splat_30000.ply next
            // to splat_7000.ply has large iteration gaps and is not a frame sequence.
            if (picked_stem && candidate.gap) {
                std::string lowered_prefix = key.second;
                std::ranges::transform(lowered_prefix, lowered_prefix.begin(),
                                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (lowered_prefix == "splat_" || lowered_prefix == "splat-") {
                    result.groups.pop_back();
                    continue;
                }
            }
            if (directory) {
                candidate.fps = plySequenceReferenceFps(folder_metadata, candidate.frames);
            } else {
                const auto [metadata, inserted] = metadata_by_directory.try_emplace(key.first);
                if (inserted)
                    metadata->second = readPlySequenceReference(key.first);
                candidate.fps = plySequenceReferenceFps(metadata->second, candidate.frames);
            }
        }
        return result;
    }

    lfs::Result<void> SequencerUIManager::loadPlySequenceFromDirectory(
        const std::filesystem::path& directory, const float fps, const bool numbered_order) {
        const auto fail = [](const lfs::ErrorCode code, std::string message) {
            return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Sequencer,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT()}));
        };
        std::error_code ec;
        if (!lfs::core::native_fs::is_directory(directory, ec)) {
            LOG_ERROR("PLY sequence path is not a directory: {}", lfs::core::path_to_utf8(directory));
            return fail(lfs::ErrorCode::InvalidArgument, std::format("PLY sequence path is not a directory: {}", lfs::core::path_to_utf8(directory)));
        }
        auto paths = listPlyFrames(directory, ec);
        if (ec)
            return fail(lfs::ErrorCode::Unavailable, std::format("Failed to read PLY sequence directory: {}", ec.message()));
        return loadPlySequenceFrames(directory, std::move(paths), fps, numbered_order);
    }

    lfs::Result<void> SequencerUIManager::loadPlySequenceFrames(
        std::filesystem::path directory, std::vector<std::filesystem::path> paths,
        const float fps, const bool numbered_order) {
        const auto fail = [](const lfs::ErrorCode code, std::string message) {
            return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Sequencer,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT()}));
        };
        auto* const scene_manager = viewer_->getSceneManager();
        if (!scene_manager)
            return fail(lfs::ErrorCode::Unavailable, "Scene manager unavailable");

        if (numbered_order) {
            struct FrameSortKey {
                std::string name;
                std::filesystem::path path;
            };
            std::vector<FrameSortKey> frames;
            frames.reserve(paths.size());
            for (auto& path : paths) {
                auto name = lfs::core::path_to_utf8(path.filename());
                frames.push_back({std::move(name), std::move(path)});
            }
            std::sort(frames.begin(), frames.end(), [](const FrameSortKey& a, const FrameSortKey& b) {
                if (const auto order = compareNumberedFilenames(a.name, b.name); order != 0)
                    return order < 0;
                return a.path < b.path;
            });
            std::transform(frames.begin(), frames.end(), paths.begin(),
                           [](FrameSortKey& frame) { return std::move(frame.path); });
        } else {
            std::sort(paths.begin(), paths.end());
        }
        if (paths.empty()) {
            LOG_WARN("No PLY files found in sequence directory: {}", lfs::core::path_to_utf8(directory));
            return fail(lfs::ErrorCode::InvalidArgument, std::format("No PLY files found in sequence directory: {}", lfs::core::path_to_utf8(directory)));
        }

        const float sequence_fps = std::clamp(
            fps > 0.0f ? fps : plySequenceReferenceFps(readPlySequenceReference(directory), paths).value_or(ui_state_.sequence_fps),
            MIN_SEQUENCE_FPS, MAX_SEQUENCE_FPS);

        // A PLY sequence replaces the scene. Each file gets a real scene-graph
        // child immediately; the heavy SplatData is streamed into those nodes.
        if (scene_manager->getContentType() != SceneManager::ContentType::Empty) {
            if (!scene_manager->clear())
                return fail(lfs::ErrorCode::Internal, "Failed to clear scene for PLY sequence");
        }

        const std::string sequence_prefix = lfs::core::path_to_utf8(directory.filename().empty()
                                                                        ? directory.parent_path().filename()
                                                                        : directory.filename());
        const std::string sequence_name = sequence_prefix.empty() ? "PLY Sequence" : sequence_prefix;
        const std::string sequence_node = scene_manager->addPlySequenceNode(sequence_name, "", paths.size());
        if (sequence_node.empty()) {
            LOG_ERROR("Failed to create PLY sequence node for {}",
                      lfs::core::path_to_utf8(directory));
            return fail(lfs::ErrorCode::Internal, "Failed to create PLY sequence node");
        }

        std::vector<std::filesystem::path> loaded_paths;
        std::vector<std::string> node_names;
        std::vector<core::Uuid> node_uuids;
        loaded_paths.reserve(paths.size());
        node_names.reserve(paths.size());
        node_uuids.reserve(paths.size());
        auto splat_allocator = scene_manager->makeExternalSplatAllocator();
        auto& scene = scene_manager->getScene();
        scene.setCombinedModelAllocator(splat_allocator);
        const auto* sequence_scene_node = scene.getNode(sequence_node);
        if (!sequence_scene_node) {
            LOG_ERROR("Failed to resolve PLY sequence node '{}'", sequence_node);
            return fail(lfs::ErrorCode::Internal, "Failed to resolve PLY sequence node");
        }
        const core::NodeId sequence_id = sequence_scene_node->id;
        const core::Uuid sequence_uuid = sequence_scene_node->uuid;

        for (size_t i = 0; i < paths.size(); ++i) {
            const std::string stem = lfs::core::path_to_utf8(paths[i].stem());
            const std::string base_name = std::format("{}_{:04}_{}", sequence_node, i, stem);
            std::string node_name = base_name;
            for (int suffix = 1; scene.getNode(node_name); ++suffix)
                node_name = std::format("{}_{}", base_name, suffix);

            const core::NodeId frame_id = scene.addSplatPlaceholder(node_name, sequence_id);
            if (frame_id == core::NULL_NODE) {
                LOG_ERROR("Failed to create PLY sequence frame placeholder '{}'", node_name);
                if (!scene_manager->clear())
                    LOG_WARN("Failed to clear partial PLY sequence after placeholder failure");
                return fail(lfs::ErrorCode::Internal, "Failed to create PLY sequence frame placeholder");
            }
            const auto* frame_node = scene.getNodeById(frame_id);
            assert(frame_node);
            scene.setNodeVisibility(frame_id, false);
            scene_manager->setPlyPath(frame_node->uuid, paths[i]);
            loaded_paths.push_back(paths[i]);
            node_names.push_back(node_name);
            node_uuids.push_back(frame_node->uuid);
            LOG_DEBUG("Added PLY sequence placeholder '{}'", node_name);
        }

        ui_state_.sequence_fps = sequence_fps;
        loaded_ply_sequence_frames_.clear();
        controller_.setPlySequence(directory,
                                   sequence_node,
                                   std::move(loaded_paths),
                                   std::move(node_names),
                                   ui_state_.sequence_fps,
                                   sequence_uuid,
                                   std::move(node_uuids));
        ui_state_.sequence_fps = controller_.plySequenceFps();
        last_ply_sequence_frame_ = std::nullopt;
        startPlySequenceStreaming(paths, std::move(splat_allocator));
        applyPlySequenceFrame();

        if (const auto* sequence = controller_.plySequence()) {
            const auto resolved_node = resolvePlySequenceNode(scene, sequence->node_uuid, sequence->node_name);
            if (!resolved_node) {
                LOG_ERROR("Cannot select PLY sequence container: {}", resolved_node.error().message);
                return fail(lfs::ErrorCode::Internal, std::format("Cannot select PLY sequence container: {}", resolved_node.error().message));
            }
            scene_manager->selectNode(*resolved_node);
            LOG_INFO("Registered PLY sequence '{}' with {} frames at {} fps",
                     lfs::core::path_to_utf8(directory),
                     sequence->frames.size(),
                     sequence->fps);
        }

        lfs::core::events::state::KeyframeListChanged{
            .count = controller_.timeline().realKeyframeCount()}
            .emit();
        return {};
    }

    lfs::Result<bool> SequencerUIManager::preparePlySequenceExportFrame(const size_t frame) {
        const auto fail = [](const lfs::ErrorCode code, std::string message) -> lfs::Result<bool> {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Sequencer,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT()});
        };
        const auto* sequence = controller_.plySequence();
        if (!sequence || frame >= sequence->frames.size())
            return fail(lfs::ErrorCode::FailedPrecondition, "PLY sequence changed during video export");
        export_ply_frame_ = frame;
        // Inspect failure before the interactive player can retry the request.
        {
            std::lock_guard lock(ply_stream_mutex_);
            if (frame < ply_stream_states_.size() && ply_stream_states_[frame] == PlyStreamFrameState::Failed)
                return fail(lfs::ErrorCode::DataLoss, "Failed to load PLY sequence frame for video export");
        }
        applyPlySequenceFrame();
        return last_ply_sequence_frame_ == frame;
    }

    void SequencerUIManager::finishPlySequenceExport() {
        export_ply_frame_.reset();
        last_playback_tick_time_ = std::nullopt;
        applyPlySequenceFrame();
    }

    void SequencerUIManager::applyPlySequenceFrame() {
        drainPlySequenceStream();
        auto* const scene_manager = viewer_->getSceneManager();
        const auto* const sequence = controller_.plySequence();
        const auto frame_index = requestedPlySequenceFrame();
        if (!scene_manager || !sequence || !frame_index.has_value()) {
            last_ply_sequence_frame_ = std::nullopt;
            return;
        }
        if (*frame_index >= sequence->frames.size())
            return;

        const size_t requested_frame = *frame_index;
        requestPlySequenceWindow(requested_frame);
        const auto display_frame = selectPlySequenceDisplayFrame(requested_frame);
        if (!display_frame.has_value()) {
            std::lock_guard lock(ply_stream_mutex_);
            ++ply_stream_miss_count_;
            return;
        }
        if (*display_frame != requested_frame) {
            std::lock_guard lock(ply_stream_mutex_);
            ++ply_stream_miss_count_;
            ++ply_stream_fallback_count_;
        }
        if (last_ply_sequence_frame_ == display_frame)
            return;

        auto& scene = scene_manager->getScene();
        const auto set_frame_visibility = [&](const size_t index, const bool visible) {
            const auto& frame = sequence->frames[index];
            const auto resolved_node = resolvePlySequenceNode(scene, frame.node_uuid, frame.node_name);
            if (!resolved_node) {
                LOG_ERROR("Cannot resolve PLY sequence frame {}: {}", index, resolved_node.error().message);
                return false;
            }
            scene.setNodeVisibility(*resolved_node, visible);
            return true;
        };
        if (last_ply_sequence_frame_.has_value() &&
            *last_ply_sequence_frame_ < sequence->frames.size()) {
            (void)set_frame_visibility(*last_ply_sequence_frame_, false);
        } else {
            for (const size_t loaded_frame : loaded_ply_sequence_frames_) {
                if (loaded_frame == *display_frame || loaded_frame >= sequence->frames.size())
                    continue;
                (void)set_frame_visibility(loaded_frame, false);
            }
        }

        if (!set_frame_visibility(*display_frame, true)) {
            return;
        }
        last_ply_sequence_frame_ = display_frame;
        if (auto* const rm = viewer_->getRenderingManager())
            rm->markDirty(DirtyFlag::SPLATS, lfs::vis::FrameReason::SceneChange);
    }

    void SequencerUIManager::recordKeyframeAddition(std::optional<sequencer::Keyframe> before,
                                                    const sequencer::KeyframeId id, const float duration_before) {
        const auto* after = controller_.timeline().getKeyframeById(id);
        if (!after || (before && sameKeyframe(*before, *after)))
            return;
        const auto action_name = before ? "Replace Keyframe" : "Add Keyframe";
        op::undoHistory().push(std::make_unique<KeyframeChangeUndoEntry>(
            controller_, history_lifetime_, std::move(before), *after, duration_before, action_name));
    }

    bool SequencerUIManager::updateKeyframeFromView(const sequencer::KeyframeId id,
                                                    const sequencer::CameraState& view_state) {
        const auto* keyframe = controller_.timeline().getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;
        const auto before = *keyframe;
        const float duration_before = controller_.clipDuration();
        if (!controller_.updateKeyframeById(id, view_state.position, view_state.rotation, view_state.focal_length_mm))
            return false;
        const auto* after = controller_.timeline().getKeyframeById(id);
        if (after && !sameKeyframe(before, *after)) {
            op::undoHistory().push(std::make_unique<KeyframeChangeUndoEntry>(
                controller_, history_lifetime_, before, *after, duration_before, "Update Keyframe"));
        }
        return true;
    }

    void SequencerUIManager::handleOverlayActions() {
        using Action = RmlSequencerOverlay::Action;
        using namespace lfs::core::events;

        while (auto action = overlay_->consumeAction()) {
            switch (action->action) {
            case Action::REMOVE_REVEAL:
                if (auto changed = controller_.setRevealClip(std::nullopt); !changed)
                    LOG_WARN("Reveal edit rejected: {}", changed.error().user_message());
                break;
            case Action::ADD_KEYFRAME: {
                const auto& cam = viewer_->getViewport().camera;
                auto* const rm = viewer_->getRenderingManager();
                const float focal_mm = rm ? rm->getFocalLengthMm() : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
                const float time = std::max(0.0f, action->time);

                lfs::sequencer::Keyframe kf;
                kf.position = cam.t;
                kf.rotation = glm::quat_cast(cam.R);
                kf.focal_length_mm = focal_mm;
                const float duration_before = controller_.clipDuration();
                const auto id = controller_.addKeyframeAtTime(kf, time);
                recordKeyframeAddition(std::nullopt, id, duration_before);
                controller_.seek(time);
                state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
            } break;
            case Action::UPDATE_KEYFRAME:
                viewport_edit_mode_ = SequencerViewportEditMode::None;
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
                cmd::SequencerSelectKeyframe{.keyframe_index = action->keyframe_index}.emit();
                cmd::SequencerUpdateKeyframe{}.emit();
                break;
            case Action::GOTO_KEYFRAME:
                viewport_edit_mode_ = SequencerViewportEditMode::None;
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
                cmd::SequencerGoToKeyframe{.keyframe_index = action->keyframe_index}.emit();
                break;
            case Action::EDIT_FOCAL_LENGTH:
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
                panel_->openFocalLengthEdit(
                    action->keyframe_index,
                    controller_.timeline().keyframes()[action->keyframe_index].focal_length_mm);
                break;
            case Action::SET_TRANSLATE:
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
                cmd::SequencerSelectKeyframe{.keyframe_index = action->keyframe_index}.emit();
                viewport_edit_mode_ = (viewport_edit_mode_ == SequencerViewportEditMode::Translate)
                                          ? SequencerViewportEditMode::None
                                          : SequencerViewportEditMode::Translate;
                if (auto* const rm = viewer_->getRenderingManager())
                    rm->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
                break;
            case Action::SET_ROTATE:
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
                cmd::SequencerSelectKeyframe{.keyframe_index = action->keyframe_index}.emit();
                viewport_edit_mode_ = (viewport_edit_mode_ == SequencerViewportEditMode::Rotate)
                                          ? SequencerViewportEditMode::None
                                          : SequencerViewportEditMode::Rotate;
                if (auto* const rm = viewer_->getRenderingManager())
                    rm->markDirty(DirtyFlag::OVERLAY, lfs::vis::FrameReason::Overlay);
                break;
            case Action::SET_EASING: {
                const auto easing = static_cast<sequencer::EasingType>(action->easing_value);
                controller_.setKeyframeEasing(action->keyframe_index, easing);
                state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
                break;
            }
            case Action::DELETE_KEYFRAME:
                viewport_edit_mode_ = SequencerViewportEditMode::None;
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
                cmd::SequencerSelectKeyframe{.keyframe_index = action->keyframe_index}.emit();
                removeSelectedKeyframe();
                break;
            case Action::CLOSE_EDIT_PANEL:
                viewport_edit_mode_ = SequencerViewportEditMode::None;
                keyframe_gizmo_active_ = false;
                endViewportKeyframeEdit();
                break;
            case Action::APPLY_EDIT:
                if (viewport_keyframe_edit_snapshot_.has_value()) {
                    const auto view_state = currentViewportCameraState();
                    if (updateKeyframeFromView(viewport_keyframe_edit_snapshot_->id, view_state)) {
                        state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
                    }
                    if (const auto* const keyframe =
                            controller_.timeline().getKeyframeById(
                                viewport_keyframe_edit_snapshot_->id)) {
                        viewport_keyframe_edit_snapshot_ = *keyframe;
                    }
                }
                break;
            case Action::REVERT_EDIT: {
                if (viewport_keyframe_edit_snapshot_.has_value()) {
                    restoreViewportCameraState({.position = viewport_keyframe_edit_snapshot_->position,
                                                .rotation = viewport_keyframe_edit_snapshot_->rotation,
                                                .focal_length_mm = viewport_keyframe_edit_snapshot_->focal_length_mm});
                }
                break;
            }
            }
        }

        if (auto time_result = overlay_->consumeTimeEdit()) {
            if (controller_.setKeyframeTime(time_result->index, time_result->value)) {
                state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
            }
        }

        if (auto focal_result = overlay_->consumeFocalEdit()) {
            if (controller_.setKeyframeFocalLength(focal_result->index, focal_result->value)) {
                state::KeyframeListChanged{.count = controller_.timeline().realKeyframeCount()}.emit();
            }
        }
    }

    SequencerUIManager::PipPreviewKey SequencerUIManager::currentPipPreviewKey() const {
        const auto preview = pipPreviewSize(ui_state_.equirectangular ? 2 : std::clamp(ui_state_.camera_width, 1, 8192),
                                            ui_state_.equirectangular ? 1 : std::clamp(ui_state_.camera_height, 1, 8192));
        const auto selected = controller_.selectedKeyframe();
        const bool follow_playhead = !controller_.isStopped() || !selected.has_value();

        PipPreviewKey key;
        key.equirectangular = ui_state_.equirectangular;
        key.width = preview.width;
        key.height = preview.height;
        if (const auto* rendering = viewer_->getRenderingManager()) {
            const auto settings = rendering->getSettings();
            key.orthographic = settings.orthographic;
            const int reference_height = std::max(1, rendering->getRenderedSize().y);
            key.ortho_scale = settings.ortho_scale * static_cast<float>(key.height) / reference_height;
            key.custom_effect_generation = rendering->customEffectGeneration();
        }

        if (follow_playhead) {
            const auto state = controller_.currentCameraState();
            key.timeline_revision = controller_.timelineRevision();
            key.playhead = controller_.playhead();
            key.position = state.position;
            key.rotation = state.rotation;
            key.focal_length_mm = state.focal_length_mm;
            return key;
        }

        const auto* const kf = controller_.timeline().getKeyframe(*selected);
        if (kf) {
            key.selected_id = kf->id;
            key.playhead = kf->time;
            key.position = kf->position;
            key.rotation = kf->rotation;
            key.focal_length_mm = kf->focal_length_mm;
        }
        return key;
    }

    void SequencerUIManager::initPipPreview() {
        pip_initialized_ = true;
    }

    bool SequencerUIManager::wantsKeyframePreview() const {
        const auto& timeline = controller_.timeline();
        return ui_state_.show_pip_preview &&
               (!temporal_playback_range_ || timeline.realKeyframeCount() > 0 ||
                timeline.hasAnimationClip());
    }

    void SequencerUIManager::renderKeyframePreview(const UIContext& ctx) {
        if (!wantsKeyframePreview())
            return;

        auto* const rm = ctx.viewer->getRenderingManager();
        auto* const sm = ctx.viewer->getSceneManager();
        if (!rm || !sm)
            return;

        const auto key = currentPipPreviewKey();
        if (!pip_needs_update_ && pip_last_key_ == key)
            return;

        const auto now = std::chrono::steady_clock::now();
        if (!key.selected_id.has_value() && !pip_needs_update_) {
            const float elapsed = std::chrono::duration<float>(now - pip_last_render_time_).count();
            if (elapsed < 1.0f / PREVIEW_TARGET_FPS)
                return;
        }

        if (!pip_initialized_)
            initPipPreview();

        (void)sm->getModelForRendering();
        if (sm->getScene().combinedModelBuildPending())
            return;

        const glm::mat3 cam_rot = glm::mat3_cast(key.rotation);
        const auto image = rm->renderPreviewImage(sm, cam_rot, key.position, key.focal_length_mm,
                                                  key.width, key.height, std::nullopt, key.orthographic, key.ortho_scale,
                                                  key.equirectangular, /*deterministic_export=*/false, key.playhead);
        // Vulkan preview readback is already in the orientation RmlUi samples.
        // upload() recreates the VkImage when width/height change.
        if (image && pip_texture_.upload(*image, key.width, key.height, /*flip_y=*/false)) {
            pip_render_width_ = key.width;
            pip_render_height_ = key.height;
            pip_last_render_time_ = now;
            pip_last_key_ = key;
            pip_needs_update_ = false;
        }
    }

    glm::vec2 SequencerUIManager::pipPreviewPosition(const ViewportLayout& viewport,
                                                     const float scaled_width, const float scaled_height) const {
        constexpr float MARGIN = 16.0f;
        constexpr float TITLE_HEIGHT = 18.0f;
        const float total_height = scaled_height + TITLE_HEIGHT + 8.0f;

        float left = viewport.pos.x + MARGIN;
        float top = viewport.pos.y + viewport.size.y - total_height - MARGIN;
        const float min_top = viewport.pos.y + MARGIN;
        if (top < min_top)
            top = min_top;
        const float max_left = viewport.pos.x + viewport.size.x - scaled_width - 8.0f - MARGIN;
        if (left > max_left)
            left = std::max(viewport.pos.x + MARGIN, max_left);

        return {left, top};
    }

    void SequencerUIManager::syncPipPreviewWindow(const ViewportLayout& viewport) {
        if (!overlay_)
            return;

        if (!wantsKeyframePreview()) {
            overlay_->hidePreviewWindow();
            return;
        }

        const bool is_playing = !controller_.isStopped();
        const auto selected = controller_.selectedKeyframe();

        if (!pip_initialized_ || !pip_texture_.valid()) {
            overlay_->hidePreviewWindow();
            return;
        }

        if (!is_playing && selected.has_value()) {
            const auto& timeline = controller_.timeline();
            if (*selected >= timeline.size()) {
                overlay_->hidePreviewWindow();
                return;
            }
            const auto* const kf = timeline.getKeyframe(*selected);
            if (!kf || kf->is_loop_point) {
                overlay_->hidePreviewWindow();
                return;
            }
        }

        const auto preview = pipPreviewSize(ui_state_.equirectangular ? 2 : std::clamp(ui_state_.camera_width, 1, 8192),
                                            ui_state_.equirectangular ? 1 : std::clamp(ui_state_.camera_height, 1, 8192));
        const float available_width = viewport.size.x - 40.0f;
        const float available_height = viewport.size.y - 58.0f;
        if (available_width <= 0 || available_height <= 0) {
            overlay_->hidePreviewWindow();
            return;
        }
        const float requested_scale = std::isfinite(ui_state_.pip_preview_scale) ? std::clamp(ui_state_.pip_preview_scale, 0.5f, 2.0f) : 1.0f;
        const float scale = std::min({requested_scale, available_width / preview.width, available_height / preview.height});
        const float scaled_width = static_cast<float>(preview.width) * scale;
        const float scaled_height = static_cast<float>(preview.height) * scale;
        const auto position = pipPreviewPosition(viewport, scaled_width, scaled_height);

        const float playhead = controller_.playhead();
        const std::string title = (is_playing || !selected.has_value())
                                      ? std::vformat(LOC(lichtfeld::Strings::Sequencer::PLAYBACK_TIME),
                                                     std::make_format_args(playhead))
                                      : [&selected]() {
                                            const size_t kf_num = *selected + 1;
                                            return std::vformat(LOC(lichtfeld::Strings::Sequencer::KEYFRAME_PREVIEW),
                                                                std::make_format_args(kf_num));
                                        }();

        overlay_->showPreviewWindow(position.x, position.y, scaled_width, scaled_height,
                                    title, is_playing,
                                    pip_texture_.rmlSrcUrl(pip_render_width_, pip_render_height_));
    }

    void SequencerUIManager::renderKeyframeEditOverlay(const ViewportLayout& viewport) {
        if (!viewport_keyframe_edit_snapshot_.has_value()) {
            overlay_->hideEditOverlay();
            return;
        }

        const auto& timeline = controller_.timeline();
        const auto selected = controller_.selectedKeyframe();
        if (!selected.has_value() || !controller_.selectedKeyframeId().has_value() ||
            *controller_.selectedKeyframeId() != viewport_keyframe_edit_snapshot_->id) {
            endViewportKeyframeEdit();
            overlay_->hideEditOverlay();
            return;
        }

        const auto keyframe_index = timeline.findKeyframeIndex(viewport_keyframe_edit_snapshot_->id);
        if (!keyframe_index.has_value()) {
            endViewportKeyframeEdit();
            overlay_->hideEditOverlay();
            return;
        }

        const auto* const keyframe = timeline.getKeyframe(*keyframe_index);
        if (!keyframe || keyframe->is_loop_point) {
            endViewportKeyframeEdit();
            overlay_->hideEditOverlay();
            return;
        }

        const auto cam = currentViewportCameraState();
        const float pos_delta = glm::length(cam.position - viewport_keyframe_edit_snapshot_->position);
        const float dot = std::clamp(std::abs(glm::dot(cam.rotation, viewport_keyframe_edit_snapshot_->rotation)), 0.0f, 1.0f);
        const float rot_delta = glm::degrees(2.0f * std::acos(dot));

        overlay_->updateEditOverlay(*keyframe_index, pos_delta, rot_delta,
                                    viewport.pos.x + viewport.size.x, viewport.pos.y);
    }

} // namespace lfs::vis::gui
