/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "asog.hpp"
#include "asog_motion.hpp"
#include "asog_stream.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/splat_data.hpp"
#include "io/cache_image_loader.hpp"
#include "sog_quantization.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <unordered_map>

namespace lfs::io::asog {
    namespace {
        using core::Tensor;
        using nlohmann::json;
        constexpr double frame_tolerance = 1e-5;

        struct Fields {
            std::unordered_map<std::string, const json*> fields;

            explicit Fields(const json& values) {
                for (const auto& descriptor : values) {
                    if (!fields.emplace(descriptor.at("name").get<std::string>(), &descriptor).second)
                        throw std::runtime_error("Duplicate ASOG stream name");
                }
            }

            const json& at(const char* name) const {
                const auto found = fields.find(name);
                if (found == fields.end())
                    throw std::runtime_error(std::string("Missing ASOG stream: ") + name);
                return *found->second;
            }
        };

        template <typename Consumer>
        void read_values(std::istream& input, const animated::Container& file, const Stream& stream,
                         const LoadOptions& options, Consumer consume) {
            throw_if_load_cancel_requested(options);
            const auto buffer = stream.inflate(input, file);
            std::vector<int64_t> previous(stream.channels);
            for (size_t row = 0; row < stream.rows; ++row) {
                if (!(row & 0x3fff))
                    throw_if_load_cancel_requested(options);
                for (size_t channel = 0; channel < stream.channels; ++channel)
                    previous[channel] = stream.value(buffer, row, channel, previous[channel]);
                consume(row, previous);
            }
        }

        size_t index(int64_t value, size_t count) {
            if (value < 0 || static_cast<uint64_t>(value) >= count)
                throw std::runtime_error("ASOG decoded index out of range");
            return static_cast<size_t>(value);
        }

        std::vector<float> codebook(const json& object) {
            auto result = object.at("codebook").get<std::vector<float>>();
            if (result.empty() || result.size() > 256 ||
                !std::ranges::all_of(result, [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("Invalid ASOG codebook");
            return result;
        }

        int64_t frame_at(double seconds, double fps) {
            const double frames = seconds * fps;
            const double rounded = std::round(frames);
            if (!std::isfinite(frames) || rounded < 0 || rounded > INT32_MAX ||
                std::abs(frames - rounded) > frame_tolerance)
                throw std::runtime_error("ASOG time does not align with the playback frame clock");
            return static_cast<int64_t>(rounded);
        }

        double subframe_at(double seconds, double fps) {
            const auto frame = seconds * fps;
            if (!std::isfinite(frame) || frame < INT32_MIN || frame > INT32_MAX)
                throw std::runtime_error("Invalid ASOG clip time");
            const auto integral = std::round(frame);
            return std::abs(frame - integral) <= frame_tolerance
                       ? integral
                       : frame;
        }

        double clip_boundary(const json& clip, const char* seconds, const char* frames, double fps) {
            const auto time = clip.find(seconds);
            if (time == clip.end())
                return animated::integer(clip.at(frames));
            const auto index = subframe_at(time->get<double>(), fps);
            if (clip.contains(frames) && std::abs(animated::integer(clip.at(frames)) - index) > frame_tolerance)
                throw std::runtime_error(std::string("Conflicting ASOG clip boundary: ") + seconds);
            return index;
        }

        core::TemporalPlaybackClip read_clip(const json& clip, double fps, int64_t frames) {
            const auto& global = clip.at("global");
            const auto& local = clip.at("local");
            const auto render = clip.find("render");
            const auto fade = [&](const char* key) {
                if (render == clip.end() || !render->contains(key))
                    return int64_t{0};
                return animated::integer(render->at(key));
            };
            const core::TemporalPlaybackClip result{
                .active_start = clip_boundary(global, "activeTimeStart", "activeFrameStart", fps),
                .active_end = clip_boundary(global, "activeTimeEnd", "activeFrameEndExclusive", fps),
                .core_start = clip_boundary(global, "coreTimeStart", "coreFrameStart", fps),
                .core_end = clip_boundary(global, "coreTimeEnd", "coreFrameEndExclusive", fps),
                .local_origin = animated::integer(global.at("frameStart")) - animated::integer(local.at("frameStart")),
                .fade_in = fade("fadeInFrames"),
                .fade_out = fade("fadeOutFrames"),
            };
            if (render != clip.end()) {
                const auto transition = render->value("transitionMode", result.fade_in || result.fade_out ? "opacity_fade" : "hard_cut");
                if (render->value("fadeCurve", "smoothstep") != std::string_view("smoothstep") ||
                    render->value("blendMode", "weighted_opacity") != std::string_view("weighted_opacity") ||
                    (transition != "opacity_fade" && transition != "hard_cut"))
                    throw std::runtime_error(lfs::event::LocalizationManager::getInstance().hasKey("io.asog_unsupported_transition")
                                                 ? LOC("io.asog_unsupported_transition")
                                                 : "Unsupported ASOG clip transition");
            }
            if (!result.valid(frames))
                throw std::runtime_error("Invalid ASOG clip interval");
            return result;
        }
    } // namespace

    std::shared_ptr<core::SplatData> load(std::istream& input, const LoadOptions& options) {
        const auto file = open(input);
        const auto& m = file.manifest;
        auto blocks = stream_blocks(file);
        const bool segmented = m.at("version") == 2;
        const size_t rows = m.at("count").get<size_t>();
        auto timeline = std::make_shared<core::TemporalPlaybackTimeline>();
        const auto& clock = m.at("timeline");
        timeline->fps = clock.at("frameRate").get<double>();
        if (const auto duration = clock.find("durationSeconds"); duration != clock.end()) {
            timeline->frames = frame_at(duration->get<double>(), timeline->fps);
            if (clock.contains("totalFrames") && animated::integer(clock.at("totalFrames")) != timeline->frames)
                throw std::runtime_error("Conflicting ASOG timeline duration");
        } else {
            timeline->frames = animated::integer(clock.at("totalFrames"));
        }
        timeline->opacity_cutoff = asog::opacity_cutoff;
        if (!std::isfinite(timeline->fps) || timeline->fps <= 0 || timeline->frames < 2)
            throw std::runtime_error("Invalid ASOG playback clock");
        const double last = (timeline->frames - 1) / timeline->fps;
        const auto& clips = m.at("clips");
        if (!clips.is_array() || clips.empty())
            throw std::runtime_error("Missing ASOG clips");
        for (const auto& clip : clips)
            timeline->clips.push_back(read_clip(clip, timeline->fps, timeline->frames));
        uint64_t shared_extent = file.header.payload_bytes;
        if (segmented)
            shared_extent = blocks.front().offset;
        std::shared_ptr<core::TemporalPlaybackAudio> audio;
        size_t audio_bytes = 0;
        if (const auto descriptor = m.find("audio"); descriptor != m.end()) {
            const auto& offset = descriptor->at("byteOffset");
            const auto& length = descriptor->at("byteLength");
            if (!offset.is_number_unsigned() || !length.is_number_unsigned() || length == 0 ||
                length.get<uint64_t>() > core::TemporalPlaybackAudio::max_bytes ||
                !animated::fits(offset.get<uint64_t>(), length.get<uint64_t>(), shared_extent))
                throw std::runtime_error("Invalid ASOG audio extent");
            shared_extent = offset.get<uint64_t>();
            if (!segmented)
                blocks.front().length = shared_extent;
            audio = std::make_shared<core::TemporalPlaybackAudio>();
            audio_bytes = length.get<size_t>();
            audio->mime = descriptor->at("mime").get<std::string>();
            audio->bytes.resize(1);
            if (!audio->valid())
                throw std::runtime_error("Invalid ASOG audio MIME type");
        }
        const auto scale_table = codebook(m.at("scales"));
        const auto dc_table = codebook(m.at("sh0"));
        const auto minima = m.at("means").at("mins").get<std::array<float, 3>>();
        const auto maxima = m.at("means").at("maxs").get<std::array<float, 3>>();
        for (size_t axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(minima[axis]) || !std::isfinite(maxima[axis]) || minima[axis] > maxima[axis])
                throw std::runtime_error("Invalid ASOG bounds");
        }
        const auto quantization = MotionQuantization::parse(m);
        size_t sh_count = 0, coefficients = 0;
        int degree = 0;
        std::vector<float> palette;
        std::optional<Stream> palette_stream;
        std::vector<float> sh_table;
        if (const auto sh = m.find("shN"); sh != m.end()) {
            sh_count = sh->at("count").get<size_t>();
            coefficients = sh->at("coeffs").get<size_t>();
            degree = coefficients == 3 ? 1 : coefficients == 8 ? 2
                                         : coefficients == 15  ? 3
                                                               : 0;
            if (!degree || !sh_count || sh_count > 65536)
                throw std::runtime_error("Invalid ASOG spherical harmonic palette");
            sh_table = codebook(*sh);
            const Fields shared(m.at("streams"));
            palette_stream = Stream::parse(shared.at("shpalette"), sh_count, coefficients * 3, 0, shared_extent);
        }

        // Prepare the descriptors once. Metadata-only validation and the
        // decoder consume the same validated plan.
        static constexpr std::pair<const char*, size_t> attributes[]{
            {"flags", 1},
            {"means", 3},
            {"quats", 3},
            {"quatmode", 1},
            {"scales", 3},
            {"sh0", 3},
            {"opacity", 1},
            {"mu", 1},
            {"logsigma", 1},
            {"anchor", 3},
            {"omega", 9},
            {"g", 5},
            {"shlabels", 1}};
        struct PreparedBlock {
            std::map<std::string_view, Stream, std::less<>> streams;
            std::vector<size_t> clips;
        };
        std::vector<PreparedBlock> prepared(blocks.size());
        std::vector<size_t> clip_owner(timeline->clips.size(), blocks.size());
        uint64_t peak_scratch = 0;
        for (size_t block_index = 0; block_index < blocks.size(); ++block_index) {
            throw_if_load_cancel_requested(options);
            const auto& block = blocks[block_index];
            const Fields fields(*block.descriptors);
            if (block.clips) {
                double first = timeline->frames, end = 0;
                for (const auto& value : *block.clips) {
                    const auto clip = index(animated::integer(value), timeline->clips.size());
                    if (clip_owner[clip] != blocks.size())
                        throw std::runtime_error("ASOG clip appears in multiple segment assignments");
                    clip_owner[clip] = block_index;
                    prepared[block_index].clips.push_back(clip);
                    first = std::min(first, timeline->clips[clip].active_start);
                    end = std::max(end, timeline->clips[clip].active_end);
                }
                const auto& segment = m.at("segments").at(block_index);
                const auto matches = [&](const char* key, double frame) {
                    return std::abs(subframe_at(segment.at(key).get<double>(), timeline->fps) - frame) <= frame_tolerance;
                };
                if (!matches("timeStart", first) || !matches("timeEnd", end))
                    throw std::runtime_error("ASOG segment times do not match its clips");
                std::ranges::sort(prepared[block_index].clips);
            } else {
                for (size_t clip = 0; clip < timeline->clips.size(); ++clip)
                    prepared[block_index].clips.push_back(clip);
            }
            std::vector<std::pair<uint64_t, uint64_t>> extents;
            if (!segmented && palette_stream)
                extents.emplace_back(palette_stream->offset, palette_stream->offset + palette_stream->length);
            uint64_t peak_stream = 0;
            for (const auto& [name, width] : attributes) {
                if (!coefficients && std::string_view(name) == "shlabels")
                    continue;
                const auto stream = Stream::parse(fields.at(name), block.rows, width, block.offset, block.length);
                extents.emplace_back(stream.offset, stream.offset + stream.length);
                peak_stream = std::max(peak_stream, stream.length +
                                                        static_cast<uint64_t>(stream.rows) * stream.channels * stream.planes);
                prepared[block_index].streams.emplace(name, stream);
            }
            std::ranges::sort(extents);
            for (size_t i = 1; i < extents.size(); ++i)
                if (extents[i].first < extents[i - 1].second)
                    throw std::runtime_error("Overlapping ASOG stream extents");
            peak_scratch = std::max(peak_scratch, peak_stream + static_cast<uint64_t>(block.rows) *
                                                                    (sizeof(QuantizedMotion) + sizeof(size_t) + sizeof(uint32_t) + 3));
        }
        if (segmented && std::ranges::find(clip_owner, blocks.size()) != clip_owner.end())
            throw std::runtime_error("ASOG clip has no segment assignment");
        if (options.validate_only)
            return {};

        const auto model_bytes = static_cast<uint64_t>(rows) *
                                 (sizeof(core::TemporalSplatRow) + (14 + coefficients * 3) * sizeof(float));
        const auto available = get_available_physical_memory();
        if (available && model_bytes + peak_scratch + audio_bytes > available)
            throw std::runtime_error("Decoded ASOG model and scratch space exceed available host memory");
        throw_if_load_cancel_requested(options);
        if (audio) {
            audio->bytes.resize(audio_bytes);
            file.read(input, shared_extent, audio->bytes);
            timeline->audio = std::move(audio);
        }
        const auto cpu = core::Device::CPU;
        auto means = Tensor::empty({rows, 3}, cpu);
        auto scales = Tensor::empty({rows, 3}, cpu);
        auto rotations = Tensor::empty({rows, 4}, cpu);
        auto logits = Tensor::empty({rows, 1}, cpu);
        auto dc = Tensor::empty({rows, 1, 3}, cpu);
        auto sh = Tensor::empty({rows, coefficients, 3}, cpu);
        auto motion = std::make_shared<std::vector<core::TemporalSplatRow>>(rows);
        if (palette_stream) {
            palette.resize(sh_count * coefficients * 3);
            read_values(input, file, *palette_stream, options, [&](size_t row, const auto& values) {
                for (size_t k = 0; k < values.size(); ++k)
                    palette[row * values.size() + k] = sh_table[index(values[k], sh_table.size())];
            });
        }
        size_t start = 0;
        std::vector<size_t> clip_counts(timeline->clips.size());
        std::vector<size_t> clip_offsets(timeline->clips.size());
        for (size_t block_index = 0; block_index < blocks.size(); ++block_index) {
            const auto& block = blocks[block_index];
            const auto& plan = prepared[block_index];
            const auto read = [&](std::string_view name, auto consume) {
                read_values(input, file, plan.streams.find(name)->second, options, consume);
            };
            const auto checked_rows = block.rows;
            std::vector<uint32_t> flags(checked_rows);
            read("flags", [&](size_t row, const auto& values) {
                if (values[0] < 0 || values[0] > UINT32_MAX)
                    throw std::runtime_error("Invalid ASOG row flags");
                flags[row] = static_cast<uint32_t>(values[0]);
                const auto clip = index(flags[row] / 2, timeline->clips.size());
                if (segmented && clip_owner[clip] != block_index)
                    throw std::runtime_error("ASOG row references a clip outside its segment");
                ++clip_counts[clip];
            });
            size_t next = start;
            for (const size_t clip : plan.clips) {
                clip_offsets[clip] = next;
                next += clip_counts[clip];
                if (clip_counts[clip])
                    timeline->groups.push_back({clip_counts[clip], static_cast<int>(clip)});
            }
            std::vector<size_t> destination(checked_rows);
            for (size_t row = 0; row < checked_rows; ++row)
                destination[row] = clip_offsets[flags[row] / 2]++;
            const auto write_triplet = [&](Tensor& dest, size_t row, const auto& values, const auto& table) {
                for (size_t axis = 0; axis < 3; ++axis)
                    dest.ptr<float>()[destination[row] * 3 + axis] = table[index(values[axis], table.size())];
            };
            read("means", [&](size_t row, const auto& values) {
                for (size_t axis = 0; axis < 3; ++axis) {
                    const auto log = std::lerp(minima[axis], maxima[axis], static_cast<float>(index(values[axis], 65536)) / 65535.0f);
                    const auto value = sog::inverse_log_transform(log);
                    if (!std::isfinite(value))
                        throw std::runtime_error("Decoded ASOG position is non-finite");
                    means.ptr<float>()[destination[row] * 3 + axis] = value;
                }
            });
            std::vector<std::array<uint8_t, 3>> quaternions(block.rows);
            read("quats", [&](size_t row, const auto& values) {
                for (size_t axis = 0; axis < 3; ++axis)
                    quaternions[row][axis] = static_cast<uint8_t>(index(values[axis], 256));
            });
            read("quatmode", [&](size_t row, const auto& values) {
                const auto& q = quaternions[row];
                const auto xyzw = sog::unpack_quaternion(q[0], q[1], q[2], static_cast<uint8_t>(252 + index(values[0], 4)));
                float* dst = rotations.ptr<float>() + destination[row] * 4;
                dst[0] = xyzw[3];
                std::copy_n(xyzw.data(), 3, dst + 1);
            });
            read("scales", [&](size_t row, const auto& values) { write_triplet(scales, row, values, scale_table); });
            read("sh0", [&](size_t row, const auto& values) { write_triplet(dc, row, values, dc_table); });
            read("opacity", [&](size_t row, const auto& values) {
                const double a = static_cast<double>(index(values[0], 256)) / 255.0;
                logits.ptr<float>()[destination[row]] = a == 0 ? -100.0f : a == 1 ? 100.0f
                                                                                  : static_cast<float>(std::log(a / (1.0 - a)));
            });
            if (coefficients) {
                read("shlabels", [&](size_t row, const auto& values) {
                    const auto width = coefficients * 3;
                    std::copy_n(palette.data() + index(values[0], sh_count) * width, width,
                                sh.ptr<float>() + destination[row] * width);
                });
            }
            std::vector<QuantizedMotion> encoded(block.rows);
            read("mu", [&](size_t row, const auto& v) { encoded[row].center = v[0]; });
            read("logsigma", [&](size_t row, const auto& v) { encoded[row].duration = v[0]; });
            read("anchor", [&](size_t row, const auto& v) { std::ranges::copy(v, encoded[row].anchor.begin()); });
            read("omega", [&](size_t row, const auto& v) { std::ranges::copy(v, encoded[row].rotation.begin()); });
            read("g", [&](size_t row, const auto& v) { std::ranges::copy(v, encoded[row].translation.begin()); });
            for (size_t row = 0; row < checked_rows; ++row) {
                if (!(row & 0x3fff))
                    throw_if_load_cancel_requested(options);
                const auto clip = flags[row] / 2;
                auto& target = motion->at(destination[row]);
                if (flags[row] & 1) {
                    target[2] = 1.0;
                    continue;
                }
                const float* p = means.ptr<float>() + destination[row] * 3;
                const auto decoded = decode_motion(quantization, encoded[row], {p[0], p[1], p[2]});
                target[0] = decoded.center + timeline->clips[clip].local_origin / timeline->fps;
                target[1] = decoded.log_duration;
                target[2] = core::axial_quartic_motion_tag;
                std::ranges::copy(decoded.anchor, target.begin() + 3);
                for (size_t k = 0; k < 3; ++k)
                    std::copy_n(decoded.rotation.begin() + 3 * k, 3, target.begin() + 12 + 6 * k);
                for (size_t k = 0; k < core::axial_quartic_slots.size(); ++k)
                    target[core::axial_quartic_slots[k]] = decoded.axial_dot[k];
            }
            start += block.rows;
        }
        if (!timeline->valid(rows, 0, last))
            throw std::runtime_error("Invalid ASOG row schedule");
        auto model = std::make_shared<core::SplatData>(degree, means.cuda(), dc.cuda(), sh.cuda(),
                                                       scales.cuda(), rotations.cuda(), logits.cuda(), 1.0f);
        model->temporal_rows = std::move(motion);
        model->temporal_time_range = core::TemporalSplatTimeRange{0, last};
        model->playback_timeline = std::move(timeline);
        return model;
    }
} // namespace lfs::io::asog
