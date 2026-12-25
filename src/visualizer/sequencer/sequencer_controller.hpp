/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/scene.hpp"
#include "sequencer/keyframe.hpp"
#include "sequencer/timeline.hpp"
#include "shaders/shader_service.hpp"
#include "visualizer/nodes/modifier_error.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::vis {
    class ModifierManager;

    inline constexpr float MIN_PLAYBACK_SPEED = 0.1f;
    inline constexpr float MAX_PLAYBACK_SPEED = 4.0f;
    inline constexpr float DEFAULT_SEQUENCE_FPS = 24.0f;
    inline constexpr float MIN_SEQUENCE_FPS = 1.0f;
    inline constexpr float MAX_SEQUENCE_FPS = 240.0f;

    inline std::optional<float> parsePlySequenceFps(std::string_view value) {
        const auto first = value.find_first_not_of(" \t");
        if (first == std::string_view::npos)
            return std::nullopt;
        value = value.substr(first, value.find_last_not_of(" \t") - first + 1);
        if (value.starts_with('+'))
            value.remove_prefix(1);
        if (value.empty())
            return std::nullopt;

        float fps = 0.0f;
        const auto end = value.data() + value.size();
        const auto converted = std::from_chars(value.data(), end, fps);
        return converted.ec == std::errc{} && converted.ptr == end && std::isfinite(fps)
                   ? std::optional{fps}
                   : std::nullopt;
    }

    struct PlyDropCandidate {
        std::vector<std::filesystem::path> frames;
        std::optional<float> fps;
        bool duplicate = false;
        bool gap = false;
    };

    struct PlyDropProbe {
        std::vector<PlyDropCandidate> groups;
        std::vector<std::filesystem::path> separate;
    };

    struct PlySequenceFrame {
        std::filesystem::path path;
        std::string node_name;
        core::Uuid node_uuid;
    };

    struct PlySequenceClip {
        [[nodiscard]] std::optional<size_t> frameIndex(float time, float playback_fps) const;
        std::filesystem::path directory;
        std::string node_name;
        core::Uuid node_uuid;
        std::vector<PlySequenceFrame> frames;
        float fps = DEFAULT_SEQUENCE_FPS;

        [[nodiscard]] float duration() const {
            return frames.empty() ? 0.0f : static_cast<float>(frames.size()) / std::max(fps, MIN_SEQUENCE_FPS);
        }
    };

    enum class PlySequenceResolveErrorCode : uint8_t {
        UUID_NOT_FOUND,
        LEGACY_NAME_NOT_FOUND,
    };

    struct PlySequenceResolveError {
        PlySequenceResolveErrorCode code = PlySequenceResolveErrorCode::UUID_NOT_FOUND;
        std::string message;
    };

    // UUID is authoritative once present. A UUID miss is an error and never
    // falls back to a potentially renamed or reused display label.
    [[nodiscard]] LFS_VIS_API std::expected<core::NodeId, PlySequenceResolveError> resolvePlySequenceNode(
        const core::Scene& scene,
        const core::Uuid& node_uuid,
        std::string_view node_name);

    enum class PlaybackState : uint8_t {
        STOPPED,
        PLAYING,
        PAUSED,
        SCRUBBING
    };

    enum class LoopMode : uint8_t {
        ONCE,
        LOOP,
        PING_PONG
    };

    class LFS_VIS_API SequencerController {
    public:
        [[nodiscard]] sequencer::Timeline& timeline() { return timeline_; }
        [[nodiscard]] const sequencer::Timeline& timeline() const { return timeline_; }
        [[nodiscard]] uint64_t timelineRevision() const { return timeline_revision_; }
        [[nodiscard]] uint64_t selectionRevision() const { return selection_revision_; }
        // Generic tracks use the same revision and project persistence as camera tracks.
        void animationTracksChanged();
        [[nodiscard]] float framesPerSecond() const { return frames_per_second_; }
        [[nodiscard]] ModifierResult prepareExportFrame(ModifierManager& nodes,
                                                        float seconds, float fps) const;
        [[nodiscard]] uint64_t timelineGeneration() const { return timeline_generation_; }
        // Arguments: keyframe, time before, time after, clip duration before, clip duration after.
        using KeyframeTimeCommitCallback = std::function<void(sequencer::KeyframeId, float, float, float, float)>;
        void setKeyframeTimeCommitCallback(KeyframeTimeCommitCallback callback) {
            keyframe_time_commit_callback_ = std::move(callback);
        }

        void play();
        void pause();
        void stop();
        void togglePlayPause();
        [[nodiscard]] bool playbackReverse() const { return reverse_direction_; }
        void setPlaybackReverse(bool reverse) { reverse_direction_ = reverse; }

        void seek(float time);
        void seekToFirstKeyframe();
        void seekToPreviousKeyframe();
        void seekToNextKeyframe();
        void seekToLastKeyframe();
        void beginScrub();
        void scrub(float time);
        void endScrub();

        // Returns true if camera should update
        bool update(float delta_seconds);

        sequencer::KeyframeId addKeyframe(const sequencer::Keyframe& keyframe);
        sequencer::KeyframeId addKeyframeAtTime(const sequencer::Keyframe& keyframe, float time);
        bool setKeyframeTime(size_t index, float new_time);
        bool setKeyframeTimeById(sequencer::KeyframeId id, float new_time);
        bool previewKeyframeTimeById(sequencer::KeyframeId id, float new_time);
        bool commitKeyframeTimeById(sequencer::KeyframeId id);
        bool updateKeyframeById(sequencer::KeyframeId id, const glm::vec3& position, const glm::quat& rotation, float focal_length_mm);
        bool updateSelectedKeyframe(const glm::vec3& position, const glm::quat& rotation, float focal_length_mm);
        bool setKeyframeFocalLength(size_t index, float focal_length_mm);
        bool setKeyframeFocalLengthById(sequencer::KeyframeId id, float focal_length_mm);
        bool setKeyframeEasing(size_t index, sequencer::EasingType easing);
        bool setKeyframeEasingById(sequencer::KeyframeId id, sequencer::EasingType easing);
        void setKeyframeEasingChangedCallback(std::function<void(const sequencer::Keyframe&, sequencer::EasingType)> callback) {
            keyframe_easing_changed_callback_ = std::move(callback);
        }
        bool removeKeyframeById(sequencer::KeyframeId id);
        // Groups removals into one undo step and emits one list-change event if any key was removed.
        bool removeKeyframesById(std::span<const sequencer::KeyframeId> ids);
        bool removeSelectedKeyframe();
        void setKeyframeRemovedCallback(std::function<void(const sequencer::Keyframe&, float)> callback) {
            keyframe_removed_callback_ = std::move(callback);
        }
        void clearKeyframes();
        void clear();
        ~SequencerController();
        void setShaderService(shaders::ShaderService* service);
        [[nodiscard]] shaders::ShaderService* shaderService() const { return shader_service_; }
        Status setRevealClip(std::optional<sequencer::RevealClip> clip, bool replace_binding = false,
                             bool record_history = true);
        Result<core::Uuid> revealCommand(const shaders::ShaderCommand& command);
        using RevealCommitCallback = std::function<void(std::optional<sequencer::RevealClip>, std::optional<sequencer::RevealClip>, float, float)>;
        void setRevealCommitCallback(RevealCommitCallback callback) { reveal_commit_callback_ = std::move(callback); }
        void beginRevealEdit();
        void endRevealEdit();
        bool saveToJson(const std::string& path) const;
        bool loadFromJson(const std::string& path);
        [[nodiscard]] nlohmann::json saveToJson() const;
        bool loadFromJson(const nlohmann::json& json);

        void setPlySequence(std::filesystem::path directory,
                            std::string node_name,
                            std::vector<std::filesystem::path> paths,
                            std::vector<std::string> node_names,
                            float fps = DEFAULT_SEQUENCE_FPS,
                            core::Uuid node_uuid = {},
                            std::vector<core::Uuid> node_uuids = {});
        void clearPlySequence();
        [[nodiscard]] bool hasPlySequence() const { return ply_sequence_.has_value() && !ply_sequence_->frames.empty(); }
        [[nodiscard]] const PlySequenceClip* plySequence() const { return hasPlySequence() ? &*ply_sequence_ : nullptr; }
        [[nodiscard]] float plySequenceFps() const { return ply_sequence_ ? ply_sequence_->fps : DEFAULT_SEQUENCE_FPS; }
        void setPlySequenceFps(float fps);
        [[nodiscard]] std::optional<size_t> plySequenceFrameIndex(float time, std::optional<float> preview_fps = std::nullopt) const;
        [[nodiscard]] std::optional<size_t> currentPlySequenceFrameIndex() const { return plySequenceFrameIndex(playhead_); }

        bool selectKeyframe(size_t index);
        bool selectKeyframeById(sequencer::KeyframeId id);
        void deselectKeyframe();
        [[nodiscard]] std::optional<size_t> selectedKeyframe() const;
        [[nodiscard]] std::optional<size_t> adjacentKeyframeIndex(int direction) const;
        [[nodiscard]] std::optional<sequencer::KeyframeId> selectedKeyframeId() const { return selected_keyframe_id_; }
        [[nodiscard]] bool hasSelection() const { return selected_keyframe_id_.has_value(); }

        [[nodiscard]] PlaybackState state() const { return state_; }
        [[nodiscard]] bool isPlaying() const { return state_ == PlaybackState::PLAYING; }
        [[nodiscard]] bool isStopped() const { return state_ == PlaybackState::STOPPED; }
        [[nodiscard]] bool hasPlayableContent() const;

        [[nodiscard]] float clipDuration() const { return source_playback_duration_.value_or(timeline_.clipDuration()); }
        void setClipDuration(float duration);
        [[nodiscard]] static bool supportsSourcePlaybackDuration(double duration);
        bool setSourcePlaybackDuration(double duration);
        void setTemporalCaptureActive(bool active) { temporal_capture_active_ = active; }
        void editClipDuration(float duration);
        using ClipDurationCommitCallback = std::function<void(float, float)>;
        void setClipDurationCommitCallback(ClipDurationCommitCallback callback) {
            clip_duration_commit_callback_ = std::move(callback);
        }

        [[nodiscard]] LoopMode loopMode() const { return loop_mode_; }
        void setLoopMode(LoopMode mode);
        void toggleLoop();
        [[nodiscard]] bool isLoopKeyframe(size_t index) const;

        [[nodiscard]] float playbackSpeed() const { return playback_speed_; }
        void setPlaybackSpeed(const float speed) { playback_speed_ = std::clamp(speed, MIN_PLAYBACK_SPEED, MAX_PLAYBACK_SPEED); }

        [[nodiscard]] float playhead() const { return playhead_; }
        [[nodiscard]] sequencer::CameraState currentCameraState() const;

    private:
        [[nodiscard]] bool isFirstRealKeyframe(sequencer::KeyframeId id) const;
        [[nodiscard]] float playbackStartTime() const;
        bool adoptTimeline(sequencer::Timeline loaded, std::optional<float> frames_per_second = std::nullopt);
        void rebuildLoopKeyframe();
        void removeLoopKeyframe();
        void extendClipToLastKeyframe();
        void markTimelineChanged();
        void markSelectionChanged();

        std::function<void(const sequencer::Keyframe&, float)> keyframe_removed_callback_;

        std::function<void(const sequencer::Keyframe&, sequencer::EasingType)> keyframe_easing_changed_callback_;
        sequencer::Timeline timeline_;
        std::optional<PlySequenceClip> ply_sequence_;
        PlaybackState state_ = PlaybackState::STOPPED;
        LoopMode loop_mode_ = LoopMode::ONCE;

        float playhead_ = 0.0f;
        float frames_per_second_ = DEFAULT_SEQUENCE_FPS;
        std::optional<float> source_playback_duration_;
        bool temporal_capture_active_ = false;
        float playback_speed_ = 1.0f;
        bool reverse_direction_ = false;

        std::optional<sequencer::KeyframeId> selected_keyframe_id_;
        uint64_t timeline_revision_ = 0;
        uint64_t selection_revision_ = 0;
        uint64_t timeline_generation_ = 0;
        struct PendingKeyframeTimeEdit {
            sequencer::KeyframeId id;
            float time_before;
            uint64_t revision;
        };
        std::optional<PendingKeyframeTimeEdit> pending_keyframe_time_edit_;
        KeyframeTimeCommitCallback keyframe_time_commit_callback_;

        ClipDurationCommitCallback clip_duration_commit_callback_;
        RevealCommitCallback reveal_commit_callback_;
        shaders::ShaderService* shader_service_ = nullptr;
        struct PendingRevealEdit {
            std::optional<sequencer::RevealClip> clip;
            float duration;
        };
        std::optional<PendingRevealEdit> pending_reveal_edit_;
    };

} // namespace lfs::vis
