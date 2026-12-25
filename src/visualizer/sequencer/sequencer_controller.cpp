/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "sequencer_controller.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "operation/undo_history.hpp"
#include "visualizer/nodes/modifier_manager.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>

namespace lfs::vis {

    std::expected<core::NodeId, PlySequenceResolveError> resolvePlySequenceNode(
        const core::Scene& scene,
        const core::Uuid& node_uuid,
        const std::string_view node_name) {
        if (!node_uuid.is_nil()) {
            const auto node_id = scene.getNodeIdByUuid(node_uuid);
            if (node_id == core::NULL_NODE) {
                return std::unexpected(PlySequenceResolveError{
                    .code = PlySequenceResolveErrorCode::UUID_NOT_FOUND,
                    .message = "PLY sequence node UUID " + node_uuid.to_string() +
                               " does not resolve",
                });
            }
            return node_id;
        }

        if (node_name.empty()) {
            return std::unexpected(PlySequenceResolveError{
                .code = PlySequenceResolveErrorCode::LEGACY_NAME_NOT_FOUND,
                .message = "PLY sequence node has neither UUID nor display label",
            });
        }
        const auto node_id = scene.getNodeIdByName(std::string(node_name));
        if (node_id == core::NULL_NODE) {
            return std::unexpected(PlySequenceResolveError{
                .code = PlySequenceResolveErrorCode::LEGACY_NAME_NOT_FOUND,
                .message = "PLY sequence node label '" + std::string(node_name) +
                           "' does not resolve",
            });
        }
        return node_id;
    }

    namespace {
        constexpr float KEYFRAME_SEEK_EPS = 1e-4f;

        [[nodiscard]] float clampSequenceFps(const float fps) {
            return std::clamp(std::isfinite(fps) ? fps : DEFAULT_SEQUENCE_FPS,
                              MIN_SEQUENCE_FPS,
                              MAX_SEQUENCE_FPS);
        }

        [[nodiscard]] bool hasTimelineCameraContent(const sequencer::Timeline& timeline) {
            return timeline.realKeyframeCount() > 0 || timeline.hasAnimationClip();
        }

    } // namespace

    bool SequencerController::hasPlayableContent() const {
        return hasTimelineCameraContent(timeline_) || timeline_.revealClip().has_value() || hasPlySequence() ||
               temporal_capture_active_ || source_playback_duration_.has_value();
    }

    void SequencerController::animationTracksChanged() {
        timeline_.setClipDuration(std::max(timeline_.clipDuration(), timeline_.totalDuration()));
        markTimelineChanged();
    }

    ModifierResult SequencerController::prepareExportFrame(
        ModifierManager& nodes, const float seconds, const float fps) const {
        return nodes.evaluateAtTime(seconds, fps);
    }

    float SequencerController::playbackStartTime() const {
        return (hasPlySequence() || temporal_capture_active_ || source_playback_duration_ ||
                timeline_.hasAnimationClip() || timeline_.revealClip())
                   ? 0.0f
                   : timeline_.startTime();
    }

    SequencerController::~SequencerController() { setShaderService(nullptr); }

    void SequencerController::setShaderService(shaders::ShaderService* service) {
        if (shader_service_)
            shader_service_->setRevealController(nullptr);
        shader_service_ = service;
        if (service)
            service->setRevealController(this);
    }

    Status SequencerController::setRevealClip(std::optional<sequencer::RevealClip> clip, const bool replace_binding,
                                              const bool record_history) {
        if (clip) {
            if (auto valid = clip->validate(); !valid)
                return valid;
        }
        const auto before = timeline_.revealClip();
        const auto asset = clip ? clip->shader_id : std::nullopt;
        const shaders::ShaderSlot slot{shaders::ShaderSlot::Kind::Reveal, {}};
        if (asset && !shader_service_)
            return Status::failure(make_error(ErrorInit{.code = ErrorCode::Unavailable,
                                                        .domain = ErrorDomain::App,
                                                        .user_message = "Custom reveal requires a shader service.",
                                                        .detection = LFS_SOURCE_SITE_CURRENT()}));
        if (shader_service_) {
            if (asset) {
                if (auto valid = shader_service_->validateBinding(slot, *asset); !valid)
                    return valid;
                if (replace_binding || shader_service_->boundAsset(slot) != asset) {
                    if (auto bound = shader_service_->setRevealBinding(asset); !bound)
                        return bound;
                }
            } else if (shader_service_->boundAsset(slot)) {
                if (auto unbound = shader_service_->setRevealBinding(std::nullopt); !unbound)
                    return unbound;
            }
        }
        const float duration_before = clipDuration();
        timeline_.setRevealClip(clip);
        if (before != clip || replace_binding) {
            markTimelineChanged();
            if (record_history && !pending_reveal_edit_ && reveal_commit_callback_)
                reveal_commit_callback_(before, clip, duration_before, clipDuration());
        }
        return {};
    }

    Result<core::Uuid> SequencerController::revealCommand(const shaders::ShaderCommand& command) {
        if (auto valid = shader_service_->validateRevealTarget(); !valid)
            return valid.error();
        auto clip = *timeline_.revealClip();
        const shaders::ShaderSlot slot{shaders::ShaderSlot::Kind::Reveal, {}};
        if (const auto* unbind = std::get_if<shaders::UnbindShader>(&command)) {
            const auto bound = shader_service_->boundAsset(slot);
            if (!bound || (unbind->asset && unbind->asset != bound))
                return make_error(ErrorInit{.code = ErrorCode::FailedPrecondition,
                                            .domain = ErrorDomain::App,
                                            .user_message = "Shader binding does not match.",
                                            .detection = LFS_SOURCE_SITE_CURRENT()});
            if (auto removed = setRevealClip(std::nullopt); !removed)
                return removed.error();
            return *bound;
        }
        const auto* run = std::get_if<shaders::RunShader>(&command);
        const auto id = run ? run->asset.value_or(core::Uuid{}) : std::get<shaders::BindShader>(command).asset;
        if (run && run->source.size() > shaders::kMaxShaderSourceBytes)
            return make_error(ErrorInit{.code = ErrorCode::InvalidArgument,
                                        .domain = ErrorDomain::App,
                                        .user_message = "Shader source exceeds 1 MiB.",
                                        .detection = LFS_SOURCE_SITE_CURRENT()});
        if (auto valid = shader_service_->validateBinding(slot, id); !valid)
            return valid.error();
        endRevealEdit();
        op::TransactionGuard history(LOC("sequencer.change_reveal"));
        core::Uuid asset = id;
        if (run) {
            auto updated =
                shader_service_->command(shaders::SetShaderSource{run->asset, run->source, {}, {}}, slot);
            if (!updated)
                return updated.error();
            asset = *updated;
        }
        clip.effect = sequencer::RevealEffect::Custom;
        clip.shader_id = asset;
        if (auto bound = setRevealClip(clip, true); !bound)
            return bound.error();
        history.commit();
        return asset;
    }

    void SequencerController::beginRevealEdit() {
        if (!pending_reveal_edit_)
            pending_reveal_edit_ = PendingRevealEdit{timeline_.revealClip(), clipDuration()};
    }

    void SequencerController::endRevealEdit() {
        if (!pending_reveal_edit_)
            return;
        const auto before = *pending_reveal_edit_;
        pending_reveal_edit_.reset();
        if (reveal_commit_callback_ && (before.clip != timeline_.revealClip() || before.duration != clipDuration()))
            reveal_commit_callback_(before.clip, timeline_.revealClip(), before.duration, clipDuration());
    }

    void SequencerController::play() {
        if (!hasPlayableContent())
            return;
        const float end = clipDuration();
        if (state_ == PlaybackState::PAUSED && loop_mode_ == LoopMode::ONCE &&
            end > 0.0f && playhead_ >= end - KEYFRAME_SEEK_EPS) {
            playhead_ = playbackStartTime();
            reverse_direction_ = false;
        }
        if (state_ == PlaybackState::STOPPED) {
            playhead_ = playbackStartTime();
            reverse_direction_ = false;
        }
        state_ = PlaybackState::PLAYING;
    }

    void SequencerController::pause() {
        if (state_ == PlaybackState::PLAYING) {
            state_ = PlaybackState::PAUSED;
        }
    }

    void SequencerController::stop() {
        state_ = PlaybackState::STOPPED;
        playhead_ = playbackStartTime();
        reverse_direction_ = false;
    }

    void SequencerController::togglePlayPause() {
        isPlaying() ? pause() : play();
    }

    void SequencerController::seek(const float time) {
        playhead_ = std::clamp(time, 0.0f, clipDuration());
    }

    bool SequencerController::supportsSourcePlaybackDuration(const double duration) {
        return duration >= std::numeric_limits<float>::min() &&
               duration <= sequencer::MAX_SEQUENCER_TIME_SECONDS;
    }

    bool SequencerController::setSourcePlaybackDuration(const double duration) {
        if (!supportsSourcePlaybackDuration(duration))
            return false;
        source_playback_duration_ = static_cast<float>(duration);
        seek(playhead_);
        return true;
    }

    void SequencerController::seekToFirstKeyframe() {
        if (hasPlayableContent()) {
            playhead_ = playbackStartTime();
            if (state_ == PlaybackState::PLAYING) {
                state_ = PlaybackState::PAUSED;
            }
        }
    }

    void SequencerController::seekToPreviousKeyframe() {
        if (!hasPlayableContent())
            return;

        if (timeline_.realKeyframeCount() == 0 && hasPlySequence()) {
            const auto current_frame = plySequenceFrameIndex(playhead_).value_or(0);
            const size_t target_frame = current_frame > 0 ? current_frame - 1 : 0;
            playhead_ = static_cast<float>(target_frame) / plySequenceFps();
            if (state_ == PlaybackState::PLAYING) {
                state_ = PlaybackState::PAUSED;
            }
            return;
        }

        float target_time = timeline_.startTime();
        bool found_previous = false;
        for (const auto& keyframe : timeline_.keyframes()) {
            if (keyframe.is_loop_point)
                continue;
            if (keyframe.time < playhead_ - KEYFRAME_SEEK_EPS) {
                target_time = keyframe.time;
                found_previous = true;
            }
        }

        if (!found_previous && timeline_.realKeyframeCount() > 0) {
            target_time = timeline_.startTime();
        }

        playhead_ = target_time;
        if (state_ == PlaybackState::PLAYING) {
            state_ = PlaybackState::PAUSED;
        }
    }

    void SequencerController::seekToNextKeyframe() {
        if (!hasPlayableContent())
            return;

        if (timeline_.realKeyframeCount() == 0 && hasPlySequence()) {
            const auto* const sequence = plySequence();
            if (!sequence)
                return;
            const auto current_frame = plySequenceFrameIndex(playhead_).value_or(0);
            const size_t target_frame = std::min(current_frame + 1, sequence->frames.size() - 1);
            playhead_ = static_cast<float>(target_frame) / plySequenceFps();
            if (state_ == PlaybackState::PLAYING) {
                state_ = PlaybackState::PAUSED;
            }
            return;
        }

        float target_time = timeline_.endTime();
        bool found_next = false;
        for (const auto& keyframe : timeline_.keyframes()) {
            if (keyframe.is_loop_point)
                continue;
            if (keyframe.time > playhead_ + KEYFRAME_SEEK_EPS) {
                target_time = keyframe.time;
                found_next = true;
                break;
            }
        }

        if (!found_next && timeline_.realKeyframeCount() > 0) {
            target_time = timeline_.realEndTime();
        }

        playhead_ = target_time;
        if (state_ == PlaybackState::PLAYING) {
            state_ = PlaybackState::PAUSED;
        }
    }

    void SequencerController::seekToLastKeyframe() {
        if (hasPlayableContent()) {
            if (timeline_.realKeyframeCount() == 0 && hasPlySequence()) {
                const auto* const sequence = plySequence();
                if (!sequence)
                    return;
                playhead_ = static_cast<float>(sequence->frames.size() - 1) / plySequenceFps();
            } else {
                playhead_ = timeline_.realKeyframeCount() > 0 ? timeline_.realEndTime() : timeline_.endTime();
            }
            if (state_ == PlaybackState::PLAYING) {
                state_ = PlaybackState::PAUSED;
            }
        }
    }

    void SequencerController::setClipDuration(const float duration) {
        const float previous = timeline_.clipDuration();
        timeline_.setClipDuration(duration);
        if (timeline_.clipDuration() == previous)
            return;
        if (playhead_ > timeline_.clipDuration())
            playhead_ = timeline_.clipDuration();
        rebuildLoopKeyframe();
        markTimelineChanged();
    }

    void SequencerController::editClipDuration(const float duration) {
        const float before = clipDuration();
        setClipDuration(duration);
        if (before != clipDuration() && clip_duration_commit_callback_)
            clip_duration_commit_callback_(before, clipDuration());
    }

    void SequencerController::setLoopMode(const LoopMode mode) {
        if (loop_mode_ == mode)
            return;
        loop_mode_ = mode;
        rebuildLoopKeyframe();
        markTimelineChanged();
    }

    void SequencerController::toggleLoop() {
        if (loop_mode_ == LoopMode::ONCE) {
            loop_mode_ = LoopMode::LOOP;
        } else {
            loop_mode_ = LoopMode::ONCE;
        }
        rebuildLoopKeyframe();
        markTimelineChanged();
    }

    bool SequencerController::isFirstRealKeyframe(const sequencer::KeyframeId id) const {
        const auto& keyframes = timeline_.keyframes();
        const auto it = std::find_if(keyframes.begin(), keyframes.end(),
                                     [](const sequencer::Keyframe& kf) { return !kf.is_loop_point; });
        return it != keyframes.end() && it->id == id;
    }

    bool SequencerController::isLoopKeyframe(const size_t index) const {
        const auto* const keyframe = timeline_.getKeyframe(index);
        return keyframe && keyframe->is_loop_point;
    }

    void SequencerController::removeLoopKeyframe() {
        for (size_t index = timeline_.size(); index-- > 0;) {
            const auto* const keyframe = timeline_.getKeyframe(index);
            if (keyframe && keyframe->is_loop_point)
                timeline_.removeKeyframe(index);
        }
    }

    void SequencerController::extendClipToLastKeyframe() {
        // Adding a keyframe past the end already extends the clip; moving one
        // there should too, or playback and export stop before reaching it.
        if (timeline_.realEndTime() > timeline_.clipDuration())
            timeline_.setClipDuration(timeline_.realEndTime());
    }

    void SequencerController::rebuildLoopKeyframe() {
        removeLoopKeyframe();

        if (loop_mode_ != LoopMode::LOOP || timeline_.realKeyframeCount() < 2)
            return;

        const auto& keyframes = timeline_.keyframes();
        const auto first_it = std::find_if(keyframes.begin(), keyframes.end(),
                                           [](const sequencer::Keyframe& keyframe) {
                                               return !keyframe.is_loop_point;
                                           });
        if (first_it == keyframes.end())
            return;

        sequencer::Keyframe loop_kf = *first_it;
        loop_kf.id = sequencer::INVALID_KEYFRAME_ID;
        loop_kf.time = timeline_.clipDuration();
        loop_kf.is_loop_point = true;
        timeline_.addKeyframe(loop_kf);
    }

    void SequencerController::beginScrub() {
        state_ = PlaybackState::SCRUBBING;
    }

    void SequencerController::scrub(const float time) {
        playhead_ = std::clamp(time, 0.0f, timeline_.clipDuration());
    }

    void SequencerController::endScrub() {
        state_ = PlaybackState::PAUSED;
    }

    bool SequencerController::update(const float delta_seconds) {
        if (state_ != PlaybackState::PLAYING || !hasPlayableContent()) {
            return false;
        }

        // Playback runs across the full clip [0, clipDuration]. interpolateSpline clamps to
        // the keyframe range, so non-loop modes naturally hold the last pose past the final
        // real keyframe until the clip end.
        const float end = clipDuration();
        if (end <= 0.0f) {
            state_ = PlaybackState::STOPPED;
            playhead_ = 0.0f;
            return false;
        }
        const float delta = delta_seconds * playback_speed_ * (reverse_direction_ ? -1.0f : 1.0f);

        playhead_ += delta;

        switch (loop_mode_) {
        case LoopMode::ONCE:
            if (playhead_ >= end) {
                playhead_ = end;
                state_ = PlaybackState::STOPPED;
            } else if (playhead_ < 0.0f) {
                playhead_ = 0.0f;
                state_ = PlaybackState::STOPPED;
            }
            break;

        case LoopMode::LOOP:
            playhead_ = std::fmod(playhead_, end);
            if (playhead_ < 0.0f)
                playhead_ += end;
            break;

        case LoopMode::PING_PONG:
            if (const float period = end * 2.0f; period > 0.0f) {
                float phase = std::fmod(playhead_, period);
                if (phase < 0.0f)
                    phase += period;
                if (phase <= end) {
                    playhead_ = phase;
                } else {
                    playhead_ = period - phase;
                    reverse_direction_ = !reverse_direction_;
                }
            }
            break;
        }
        return true;
    }

    sequencer::KeyframeId SequencerController::addKeyframe(const sequencer::Keyframe& keyframe) {
        sequencer::Keyframe inserted = keyframe;
        inserted.is_loop_point = false;

        removeLoopKeyframe();
        const auto id = timeline_.addKeyframe(inserted);
        rebuildLoopKeyframe();
        markTimelineChanged();
        return id;
    }

    sequencer::KeyframeId SequencerController::addKeyframeAtTime(const sequencer::Keyframe& keyframe, const float time) {
        auto inserted = keyframe;
        inserted.time = time;
        return addKeyframe(inserted);
    }

    bool SequencerController::setKeyframeTime(const size_t index, const float new_time) {
        const auto* const keyframe = timeline_.getKeyframe(index);
        if (!keyframe || keyframe->is_loop_point)
            return false;
        return setKeyframeTimeById(keyframe->id, new_time);
    }

    bool SequencerController::setKeyframeTimeById(const sequencer::KeyframeId id, const float new_time) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;

        const float time_before = keyframe->time;
        const float duration_before = clipDuration();
        pending_keyframe_time_edit_.reset();
        removeLoopKeyframe();
        const bool changed = timeline_.setKeyframeTimeById(id, new_time, true);
        if (changed)
            extendClipToLastKeyframe();
        rebuildLoopKeyframe();
        if (changed)
            markTimelineChanged();
        if (changed && time_before != new_time && keyframe_time_commit_callback_)
            keyframe_time_commit_callback_(id, time_before, new_time, duration_before, clipDuration());
        return changed;
    }

    bool SequencerController::previewKeyframeTimeById(const sequencer::KeyframeId id, const float new_time) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point || keyframe->time == new_time)
            return false;

        const float time_before = keyframe->time;
        const bool continuing_edit = pending_keyframe_time_edit_ &&
                                     pending_keyframe_time_edit_->id == id &&
                                     pending_keyframe_time_edit_->revision == timeline_revision_;
        removeLoopKeyframe();
        const bool changed = timeline_.setKeyframeTimeById(id, new_time, false);
        if (changed) {
            markTimelineChanged();
            if (keyframe_time_commit_callback_) {
                if (!continuing_edit)
                    pending_keyframe_time_edit_ = PendingKeyframeTimeEdit{id, time_before, timeline_revision_};
                else
                    pending_keyframe_time_edit_->revision = timeline_revision_;
            }
        }
        return changed;
    }

    bool SequencerController::commitKeyframeTimeById(const sequencer::KeyframeId id) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;

        const float time_after = keyframe->time;
        const float duration_before = clipDuration();
        const auto edit = std::exchange(pending_keyframe_time_edit_, std::nullopt);
        const bool committed_edit = edit && edit->id == id && edit->revision == timeline_revision_;
        timeline_.sortKeyframes();
        // Grow the clip on release rather than during the drag: the visible
        // range follows the clip duration, so growing it under the pointer
        // would keep pushing the keyframe further out.
        extendClipToLastKeyframe();
        rebuildLoopKeyframe();
        markTimelineChanged();
        if (committed_edit && edit->time_before != time_after && keyframe_time_commit_callback_)
            keyframe_time_commit_callback_(id, edit->time_before, time_after, duration_before, clipDuration());
        return true;
    }

    bool SequencerController::updateKeyframeById(const sequencer::KeyframeId id, const glm::vec3& position,
                                                 const glm::quat& rotation, const float focal_length_mm) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;

        const bool changed = timeline_.updateKeyframeById(id, position, rotation, focal_length_mm);
        if (changed && isFirstRealKeyframe(id))
            rebuildLoopKeyframe();
        if (changed)
            markTimelineChanged();
        return changed;
    }

    bool SequencerController::updateSelectedKeyframe(const glm::vec3& position, const glm::quat& rotation,
                                                     const float focal_length_mm) {
        return selected_keyframe_id_.has_value() &&
               updateKeyframeById(*selected_keyframe_id_, position, rotation, focal_length_mm);
    }

    bool SequencerController::setKeyframeFocalLength(const size_t index, const float focal_length_mm) {
        const auto* const keyframe = timeline_.getKeyframe(index);
        if (!keyframe || keyframe->is_loop_point)
            return false;
        return setKeyframeFocalLengthById(keyframe->id, focal_length_mm);
    }

    bool SequencerController::setKeyframeFocalLengthById(const sequencer::KeyframeId id, const float focal_length_mm) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;

        const bool changed = timeline_.setKeyframeFocalLengthById(id, focal_length_mm);
        if (changed && isFirstRealKeyframe(id))
            rebuildLoopKeyframe();
        if (changed)
            markTimelineChanged();
        return changed;
    }

    bool SequencerController::setKeyframeEasing(const size_t index, const sequencer::EasingType easing) {
        const auto* const keyframe = timeline_.getKeyframe(index);
        if (!keyframe || keyframe->is_loop_point)
            return false;
        return setKeyframeEasingById(keyframe->id, easing);
    }

    bool SequencerController::setKeyframeEasingById(const sequencer::KeyframeId id, const sequencer::EasingType easing) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;

        const auto before = keyframe_easing_changed_callback_ ? std::optional(*keyframe) : std::nullopt;
        const bool changed = timeline_.setKeyframeEasingById(id, easing);
        if (changed)
            markTimelineChanged();
        if (changed && before && before->easing != easing)
            keyframe_easing_changed_callback_(*before, easing);
        return changed;
    }

    bool SequencerController::removeKeyframeById(const sequencer::KeyframeId id) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;

        const auto before = keyframe_removed_callback_ ? std::optional(*keyframe) : std::nullopt;
        const float duration_before = clipDuration();
        removeLoopKeyframe();
        const bool removed = timeline_.removeKeyframeById(id);
        rebuildLoopKeyframe();
        if (removed) {
            if (selected_keyframe_id_ == id)
                deselectKeyframe();
            markTimelineChanged();
            if (before)
                keyframe_removed_callback_(*before, duration_before);
        }
        return removed;
    }

    bool SequencerController::removeKeyframesById(const std::span<const sequencer::KeyframeId> ids) {
        op::TransactionGuard transaction(ids.size() == 1 ? "Delete Keyframe" : "Delete Keyframes");
        bool removed_any = false;
        for (const auto id : ids)
            removed_any |= removeKeyframeById(id);
        transaction.commit();
        if (removed_any)
            core::events::state::KeyframeListChanged{.count = timeline_.realKeyframeCount()}.emit();
        return removed_any;
    }

    bool SequencerController::removeSelectedKeyframe() {
        return selected_keyframe_id_.has_value() &&
               removeKeyframeById(*selected_keyframe_id_);
    }

    void SequencerController::clearKeyframes() {
        if (auto cleared = setRevealClip(std::nullopt, false, false); !cleared)
            return;
        stop();
        deselectKeyframe();
        timeline_.clear();
        if (const auto* sequence = plySequence())
            timeline_.setClipDuration(sequence->duration());
        markTimelineChanged();
    }

    void SequencerController::clear() {
        if (auto cleared = setRevealClip(std::nullopt, false, false); !cleared)
            return;
        ++timeline_generation_;
        pending_keyframe_time_edit_.reset();
        pending_reveal_edit_.reset();
        deselectKeyframe();
        ply_sequence_.reset();
        timeline_.clear();
        stop();
        markTimelineChanged();
    }

    bool SequencerController::saveToJson(const std::string& path) const {
        return timeline_.saveToJson(path);
    }

    nlohmann::json SequencerController::saveToJson() const {
        auto json = timeline_.saveToJson();
        json["frames_per_second"] = frames_per_second_;
        return json;
    }

    bool SequencerController::loadFromJson(const std::string& path) {
        sequencer::Timeline loaded;
        return loaded.loadFromJson(path) && adoptTimeline(std::move(loaded));
    }

    bool SequencerController::loadFromJson(const nlohmann::json& json) {
        sequencer::Timeline loaded;
        return loaded.loadFromJson(json) &&
               adoptTimeline(std::move(loaded),
                             clampSequenceFps(json.value("frames_per_second", DEFAULT_SEQUENCE_FPS)));
    }

    bool SequencerController::adoptTimeline(sequencer::Timeline loaded, const std::optional<float> frames_per_second) {
        if (auto reveal = setRevealClip(loaded.revealClip(), true, false); !reveal) {
            LOG_ERROR("Timeline reveal rejected: {}", reveal.error().user_message());
            return false;
        }
        timeline_ = std::move(loaded);
        stop();
        deselectKeyframe();
        if (frames_per_second)
            frames_per_second_ = *frames_per_second;
        ++timeline_generation_;
        pending_keyframe_time_edit_.reset();
        pending_reveal_edit_.reset();
        rebuildLoopKeyframe();
        markTimelineChanged();
        return true;
    }

    void SequencerController::setPlySequence(std::filesystem::path directory,
                                             std::string node_name,
                                             std::vector<std::filesystem::path> paths,
                                             std::vector<std::string> node_names,
                                             const float fps,
                                             core::Uuid node_uuid,
                                             std::vector<core::Uuid> node_uuids) {
        const size_t frame_count = std::min(paths.size(), node_names.size());
        if (frame_count == 0) {
            clearPlySequence();
            return;
        }

        PlySequenceClip sequence;
        sequence.directory = std::move(directory);
        sequence.node_name = std::move(node_name);
        sequence.node_uuid = node_uuid;
        sequence.fps = clampSequenceFps(fps);
        sequence.frames.reserve(frame_count);
        for (size_t i = 0; i < frame_count; ++i) {
            sequence.frames.push_back({
                .path = std::move(paths[i]),
                .node_name = std::move(node_names[i]),
                .node_uuid = i < node_uuids.size() ? node_uuids[i] : core::Uuid{},
            });
        }

        const bool preserve_timeline_duration = hasTimelineCameraContent(timeline_);
        const float sequence_duration = sequence.duration();
        ply_sequence_ = std::move(sequence);
        timeline_.setClipDuration(preserve_timeline_duration
                                      ? std::max(timeline_.clipDuration(), sequence_duration)
                                      : sequence_duration);
        state_ = PlaybackState::STOPPED;
        playhead_ = 0.0f;
        reverse_direction_ = false;
        markTimelineChanged();
    }

    void SequencerController::clearPlySequence() {
        if (!ply_sequence_)
            return;

        ply_sequence_.reset();
        if (!hasTimelineCameraContent(timeline_))
            timeline_.setClipDuration(sequencer::DEFAULT_CLIP_DURATION_SECONDS);
        if (playhead_ > timeline_.clipDuration())
            playhead_ = timeline_.clipDuration();
        markTimelineChanged();
    }

    void SequencerController::setPlySequenceFps(const float fps) {
        if (!ply_sequence_)
            return;

        const float clamped = clampSequenceFps(fps);
        if (ply_sequence_->fps == clamped)
            return;

        ply_sequence_->fps = clamped;
        const float sequence_duration = ply_sequence_->duration();
        timeline_.setClipDuration(hasTimelineCameraContent(timeline_)
                                      ? std::max(timeline_.clipDuration(), sequence_duration)
                                      : sequence_duration);
        if (playhead_ > timeline_.clipDuration())
            playhead_ = timeline_.clipDuration();
        markTimelineChanged();
    }

    std::optional<size_t> SequencerController::plySequenceFrameIndex(const float time, const std::optional<float> preview_fps) const {
        const auto* const sequence = plySequence();
        if (!sequence)
            return std::nullopt;

        return sequence->frameIndex(time, preview_fps.value_or(sequence->fps));
    }

    std::optional<size_t> PlySequenceClip::frameIndex(const float time, const float playback_fps) const {
        if (frames.empty())
            return std::nullopt;
        const float frame_time = std::max(time, 0.0f) * playback_fps;
        const auto frame = static_cast<size_t>(std::floor(frame_time + 1e-4f));
        return std::min(frame, frames.size() - 1);
    }

    bool SequencerController::selectKeyframe(const size_t index) {
        const auto* const keyframe = timeline_.getKeyframe(index);
        if (!keyframe || keyframe->is_loop_point)
            return false;
        return selectKeyframeById(keyframe->id);
    }

    bool SequencerController::selectKeyframeById(const sequencer::KeyframeId id) {
        const auto* const keyframe = timeline_.getKeyframeById(id);
        if (!keyframe || keyframe->is_loop_point)
            return false;
        if (selected_keyframe_id_ == id)
            return true;
        selected_keyframe_id_ = id;
        markSelectionChanged();
        return true;
    }

    void SequencerController::deselectKeyframe() {
        if (!selected_keyframe_id_.has_value())
            return;
        selected_keyframe_id_ = std::nullopt;
        markSelectionChanged();
    }

    std::optional<size_t> SequencerController::adjacentKeyframeIndex(const int direction) const {
        if (direction != -1 && direction != 1)
            return std::nullopt;
        const auto& keys = timeline_.keyframes();
        if (const auto selected = selectedKeyframe()) {
            for (auto i = static_cast<int64_t>(*selected) + direction;
                 i >= 0 && i < static_cast<int64_t>(keys.size()); i += direction)
                if (!keys[static_cast<size_t>(i)].is_loop_point)
                    return static_cast<size_t>(i);
            return std::nullopt; // no wraparound at either end
        }
        std::optional<size_t> first, last, candidate;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i].is_loop_point)
                continue;
            if (!first)
                first = i;
            last = i;
            if (direction > 0 && keys[i].time > playhead_ + 0.001f && !candidate)
                candidate = i;
            if (direction < 0 && keys[i].time < playhead_ - 0.001f)
                candidate = i;
        }
        return candidate ? candidate : (direction > 0 ? last : first);
    }

    std::optional<size_t> SequencerController::selectedKeyframe() const {
        if (!selected_keyframe_id_.has_value())
            return std::nullopt;

        const auto index = timeline_.findKeyframeIndex(*selected_keyframe_id_);
        if (!index.has_value())
            return std::nullopt;

        const auto* const keyframe = timeline_.getKeyframe(*index);
        if (!keyframe || keyframe->is_loop_point)
            return std::nullopt;
        return index;
    }

    sequencer::CameraState SequencerController::currentCameraState() const {
        return timeline_.evaluate(playhead_);
    }

    void SequencerController::markTimelineChanged() {
        ++timeline_revision_;
    }

    void SequencerController::markSelectionChanged() {
        ++selection_revision_;
    }

} // namespace lfs::vis
