/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "asog.hpp"
#include "animated_clip_schedule.hpp"
#include "asog_stream.hpp"
#include "core/splat_data.hpp"
#include "sog_quantization.hpp"
#include <unordered_map>

namespace lfs::io::asog {
    namespace {
        using core::Tensor;
        using nlohmann::json;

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
    } // namespace

    std::shared_ptr<core::SplatData> load(std::istream& input, const LoadOptions& options) {
        const auto file = open(input);
        const auto& m = file.manifest;
        if (m.contains("audio"))
            throw std::runtime_error("ASOG assets with embedded audio are not supported");
        const auto blocks = stream_blocks(file);
        const size_t rows = m.at("count").get<size_t>();
        auto timeline = std::make_shared<core::TemporalPlaybackTimeline>();
        const auto& clock = m.at("timeline");
        timeline->fps = clock.at("frameRate").get<double>();
        timeline->frames = animated::integer(clock.at("totalFrames"));
        timeline->opacity_cutoff = 0.05;
        if (!std::isfinite(timeline->fps) || timeline->fps <= 0 || timeline->frames < 2)
            throw std::runtime_error("Invalid ASOG playback clock");
        const double last = (timeline->frames - 1) / timeline->fps;
        const auto& clips = m.at("clips");
        if (!clips.is_array() || clips.empty())
            throw std::runtime_error("Missing ASOG clips");
        for (const auto& clip : clips) {
            auto schedule = animated::clip_schedule(clip, timeline->frames);
            schedule.smooth_fade = true;
            timeline->clips.push_back(schedule);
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
            palette_stream = Stream::parse(shared.at("shpalette"), sh_count, coefficients * 3, 0, file.header.payload_bytes);
        }

        const auto cpu = core::Device::CPU;
        Tensor means, scales, rotations, logits, dc, sh;
        std::shared_ptr<std::vector<core::TemporalSplatRow>> motion;
        if (!options.validate_only) {
            means = Tensor::empty({rows, 3}, cpu);
            scales = Tensor::empty({rows, 3}, cpu);
            rotations = Tensor::empty({rows, 4}, cpu);
            logits = Tensor::empty({rows, 1}, cpu);
            dc = Tensor::empty({rows, 1, 3}, cpu);
            sh = Tensor::empty({rows, coefficients, 3}, cpu);
            motion = std::make_shared<std::vector<core::TemporalSplatRow>>(rows);
            if (palette_stream) {
                palette.resize(sh_count * coefficients * 3);
                read_values(input, file, *palette_stream, options, [&](size_t row, const auto& values) {
                    for (size_t k = 0; k < values.size(); ++k)
                        palette[row * values.size() + k] = sh_table[index(values[k], sh_table.size())];
                });
            }
        }
        size_t start = 0;
        std::vector<bool> assigned_clips(timeline->clips.size());
        for (const auto& block : blocks) {
            const Fields fields(*block.descriptors);
            std::vector<bool> segment_clips(timeline->clips.size(), !block.clips);
            if (block.clips) {
                for (const auto& value : *block.clips) {
                    const auto clip = index(animated::integer(value), timeline->clips.size());
                    if (assigned_clips[clip])
                        throw std::runtime_error("ASOG clip appears in multiple segment assignments");
                    assigned_clips[clip] = segment_clips[clip] = true;
                }
            }
            const auto read = [&](const char* name, size_t width, auto consume) {
                const auto stream = Stream::parse(fields.at(name), block.rows, width, block.offset, block.length);
                if (!options.validate_only)
                    read_values(input, file, stream, options, consume);
            };
            const auto checked_rows = options.validate_only ? 0 : block.rows;
            std::vector<uint32_t> flags(checked_rows);
            std::vector<size_t> clip_counts(timeline->clips.size());
            read("flags", 1, [&](size_t row, const auto& values) {
                if (values[0] < 0 || values[0] > UINT32_MAX)
                    throw std::runtime_error("Invalid ASOG row flags");
                flags[row] = static_cast<uint32_t>(values[0]);
                const auto clip = index(flags[row] / 2, timeline->clips.size());
                if (!segment_clips[clip])
                    throw std::runtime_error("ASOG row references a clip outside its segment");
                ++clip_counts[clip];
            });
            std::vector<size_t> clip_offsets(clip_counts.size());
            size_t next = start;
            for (size_t clip = 0; clip < clip_counts.size(); ++clip) {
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
            read("means", 3, [&](size_t row, const auto& values) {
                for (size_t axis = 0; axis < 3; ++axis) {
                    const auto log = std::lerp(minima[axis], maxima[axis], static_cast<float>(index(values[axis], 65536)) / 65535.0f);
                    const auto value = sog::inverse_log_transform(log);
                    if (!std::isfinite(value))
                        throw std::runtime_error("Decoded ASOG position is non-finite");
                    means.ptr<float>()[destination[row] * 3 + axis] = value;
                }
            });
            std::vector<std::array<uint8_t, 3>> quaternions(options.validate_only ? 0 : block.rows);
            read("quats", 3, [&](size_t row, const auto& values) {
                for (size_t axis = 0; axis < 3; ++axis)
                    quaternions[row][axis] = static_cast<uint8_t>(index(values[axis], 256));
            });
            read("quatmode", 1, [&](size_t row, const auto& values) {
                const auto& q = quaternions[row];
                const auto xyzw = sog::unpack_quaternion(q[0], q[1], q[2], static_cast<uint8_t>(252 + index(values[0], 4)));
                float* dst = rotations.ptr<float>() + destination[row] * 4;
                dst[0] = xyzw[3];
                std::copy_n(xyzw.data(), 3, dst + 1);
            });
            read("scales", 3, [&](size_t row, const auto& values) { write_triplet(scales, row, values, scale_table); });
            read("sh0", 3, [&](size_t row, const auto& values) { write_triplet(dc, row, values, dc_table); });
            read("opacity", 1, [&](size_t row, const auto& values) {
                const double a = static_cast<double>(index(values[0], 256)) / 255.0;
                logits.ptr<float>()[destination[row]] = a == 0 ? -100.0f : a == 1 ? 100.0f
                                                                                  : static_cast<float>(std::log(a / (1.0 - a)));
            });
            if (coefficients) {
                read("shlabels", 1, [&](size_t row, const auto& values) {
                    const auto width = coefficients * 3;
                    std::copy_n(palette.data() + index(values[0], sh_count) * width, width,
                                sh.ptr<float>() + destination[row] * width);
                });
            }
            std::vector<QuantizedMotion> encoded(options.validate_only ? 0 : block.rows);
            read("mu", 1, [&](size_t row, const auto& v) { encoded[row].center = v[0]; });
            read("logsigma", 1, [&](size_t row, const auto& v) { encoded[row].duration = v[0]; });
            read("anchor", 3, [&](size_t row, const auto& v) { std::ranges::copy(v, encoded[row].anchor.begin()); });
            read("omega", 9, [&](size_t row, const auto& v) { std::ranges::copy(v, encoded[row].rotation.begin()); });
            read("g", 5, [&](size_t row, const auto& v) { std::ranges::copy(v, encoded[row].translation.begin()); });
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
        if (options.validate_only)
            return {};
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
