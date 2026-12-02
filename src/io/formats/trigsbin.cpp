/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trigsbin.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "io/atomic_output.hpp"
#include "io/cache_image_loader.hpp"
#include "io/exporter.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace lfs::io::trigsbin {
    namespace {
        using json = nlohmann::json;
        using core::Tensor;
        constexpr std::array names{"means", "scales", "quats", "opacities", "sh0", "shN", "times", "log_durations", "anchors",
                                   "zeta_base_r", "zeta_base_t", "zeta_c0_r", "zeta_c0_t", "zeta_c1_r", "zeta_c1_t", "zeta_c2_r", "zeta_c2_t"};

        struct Group {
            std::array<Attribute, names.size()> attributes{};
            size_t rows{}, sh_rest{};
            bool dynamic{};
            int clip{};
        };

        using animated::integer;

        core::TemporalPlaybackClip clip_schedule(const json& clip, int64_t frames) {
            const auto& g = clip.at("global");
            const auto& l = clip.at("local");
            const auto& r = clip.at("render");
            const auto curve = r.value("fadeCurve", std::string("smoothstep"));
            if (curve != "linear" && curve != "smoothstep")
                throw std::runtime_error("Unsupported TRiGS clip fade curve");
            core::TemporalPlaybackClip c{
                .active_start = static_cast<double>(integer(g.at("activeFrameStart"))),
                .active_end = static_cast<double>(integer(g.at("activeFrameEndExclusive"))),
                .core_start = static_cast<double>(integer(g.at("coreFrameStart"))),
                .core_end = static_cast<double>(integer(g.at("coreFrameEndExclusive"))),
                .local_origin = integer(g.at("frameStart")) - integer(l.at("frameStart")),
                .fade_in = integer(r.at("fadeInFrames")),
                .fade_out = integer(r.at("fadeOutFrames")),
                .smooth_fade = curve == "smoothstep"};
            if (!c.valid(frames) || c.active_start < 0 || c.active_end > frames)
                throw std::runtime_error("Invalid TRiGS clip interval");
            const auto transition = r.value("transitionMode", c.fade_in || c.fade_out ? std::string("opacity_fade") : std::string("hard_cut"));
            if (r.value("blendMode", std::string("weighted_opacity")) != "weighted_opacity" ||
                (transition != "opacity_fade" && transition != "hard_cut") ||
                (transition == "hard_cut" && (c.fade_in || c.fade_out)))
                throw std::runtime_error("Unsupported TRiGS clip compositing or transition");
            return c;
        }

        std::vector<size_t> shape(size_t rows, size_t rest, size_t field) {
            if (field == 3 || field == 6 || field == 7)
                return {rows};
            if (field == 4 || field == 5)
                return {rows, field == 4 ? size_t{1} : rest, 3};
            return {rows, field == 2 ? size_t{4} : size_t{3}};
        }

        int sh_degree(size_t rest) {
            for (int degree = 0; degree <= 3; ++degree)
                if (rest == size_t((degree + 1) * (degree + 1) - 1))
                    return degree;
            throw std::runtime_error("Unsupported TRiGS spherical harmonic order");
        }
    } // namespace

    std::shared_ptr<core::SplatData> load(std::istream& input, const LoadOptions& options) {
        const auto file = open(input);
        const auto& manifest = file.manifest;
        const auto& semantics = manifest.at("semantics");
        const auto& clock = manifest.at("timeline");
        if (const auto playback = manifest.find("playback"); playback != manifest.end()) {
            if (playback->value("blendMode", std::string("weighted_opacity")) != "weighted_opacity" ||
                playback->value("chunkSelection", std::string("activeFrameRange")) != "activeFrameRange")
                throw std::runtime_error("Unsupported TRiGS timeline compositing or clip selection");
            const auto transition = playback->value("transitionMode", std::string("hard_cut"));
            if (transition != "hard_cut" && transition != "opacity_fade")
                throw std::runtime_error("Unsupported TRiGS timeline transition");
            if (playback->contains("loop") && !playback->at("loop").is_boolean())
                throw std::runtime_error("Invalid TRiGS loop preference");
        }
        const auto times_domain = semantics.value("dynamicTimesDomain", std::string("clip-local"));
        if ((times_domain != "clip-local" && times_domain != "global") ||
            semantics.value("tensorByteOffsets", std::string("relative_to_payload")) != "relative_to_payload" ||
            clock.value("timeUnit", std::string("seconds")) != "seconds" ||
            clock.value("frameIndexing", std::string("zero_based_end_exclusive")) != "zero_based_end_exclusive")
            throw std::runtime_error("Unsupported TRiGS timeline or tensor offset conventions");
        if (semantics.at("quaternionOrder") != "xyzw" || semantics.at("shChannelOrder") != "rgb" ||
            semantics.at("scaleValueDomain") != "log" || semantics.at("opacityValueDomain") != "logit" ||
            semantics.at("dynamicMotionModel") != "trigs.se3_bezier_v1")
            throw std::runtime_error("Unsupported TRiGS model conventions");
        auto timeline = std::make_shared<core::TemporalPlaybackTimeline>();
        timeline->fps = manifest.at("timeline").at("frameRate").get<double>();
        timeline->frames = integer(manifest.at("timeline").at("totalFrames"));
        if (timeline->frames < 2)
            throw std::runtime_error("Animated splats require at least two timeline frames");
        const auto opacity = semantics.value("temporalOpacityMode", std::string("gaussian"));
        if (opacity == "smooth_cull_renormalized")
            timeline->opacity_cutoff = semantics.at("temporalCullThreshold").get<double>();
        else if (opacity != "gaussian")
            throw std::runtime_error("Unsupported TRiGS opacity mode");
        if (!std::isfinite(timeline->opacity_cutoff) || timeline->opacity_cutoff < 0.0 || timeline->opacity_cutoff >= 1.0)
            throw std::runtime_error("Invalid TRiGS opacity cutoff");

        std::vector<Group> groups;
        size_t rows = 0, rest = 0;
        uint64_t total_attribute_bytes = 0;
        // Multiple clips may share a static buffer, but unbounded aliasing of a tiny
        // payload across many groups can amplify a small file into tens of gigabytes.
        const uint64_t max_aliased_attribute_bytes =
            std::max<uint64_t>(file.header.payload_bytes <= std::numeric_limits<uint64_t>::max() / 8
                                   ? file.header.payload_bytes * 8
                                   : std::numeric_limits<uint64_t>::max(),
                               uint64_t{64} << 20);
        const auto add_group = [&](const json& group, bool dynamic, int clip) {
            const auto n = integer(group.at("count"));
            if (n < 0 || static_cast<size_t>(n) > INT32_MAX - rows)
                throw std::runtime_error("Invalid TRiGS model size");
            if (!n)
                return;
            Group value{.rows = static_cast<size_t>(n), .sh_rest = static_cast<size_t>(integer(group.at("shCoeffCount"))), .dynamic = dynamic, .clip = clip};
            sh_degree(value.sh_rest);
            const auto& tensors = group.at("tensors");
            for (size_t field = 0; field < (dynamic ? names.size() : 6); ++field) {
                if (field == 5 && value.sh_rest == 0 && !tensors.contains(names[field]))
                    continue;
                value.attributes[field] = attribute(file, tensors.at(names[field]), shape(value.rows, value.sh_rest, field));
                const uint64_t attr_bytes = static_cast<uint64_t>(value.attributes[field].count) * value.attributes[field].width;
                if (attr_bytes > max_aliased_attribute_bytes - total_attribute_bytes)
                    throw std::runtime_error("TRiGS tensor aliasing exceeds allowed payload expansion");
                total_attribute_bytes += attr_bytes;
            }
            rows += value.rows;
            rest = std::max(rest, value.sh_rest);
            timeline->groups.push_back({value.rows, clip});
            groups.push_back(std::move(value));
        };
        const auto global = manifest.find("static");
        if (global != manifest.end())
            add_group(*global, false, -1);
        std::unordered_set<std::string> ids;
        for (const auto& clip : manifest.at("clips")) {
            throw_if_load_cancel_requested(options);
            if (!ids.insert(clip.at("id").get<std::string>()).second)
                throw std::runtime_error("Duplicate TRiGS clip ID");
            const int index = static_cast<int>(timeline->clips.size());
            timeline->clips.push_back(clip_schedule(clip, timeline->frames));
            const auto& background = clip.at("static");
            if (background.value("storage", std::string()) == "global") {
                if (global == manifest.end() || global->at("id") != background.at("sourceStaticId"))
                    throw std::runtime_error("Missing referenced TRiGS static group");
            } else {
                add_group(background, false, index);
            }
            add_group(clip.at("dynamic"), true, index);
        }
        if (!rows)
            throw std::runtime_error("TRiGS asset contains no Gaussians");
        if (options.validate_only)
            return {};

        const uint64_t bytes_per_row =
            sizeof(core::TemporalSplatRow) + (14 + rest * 3) * sizeof(float);
        if (rows > std::numeric_limits<uint64_t>::max() / bytes_per_row)
            throw std::runtime_error("Decoded TRiGS model exceeds host memory limits");
        const uint64_t model_bytes = static_cast<uint64_t>(rows) * bytes_per_row;
        if (const auto available = get_available_physical_memory(); available && model_bytes > available)
            throw std::runtime_error("Decoded TRiGS model exceeds available host memory");

        const auto cpu = core::Device::CPU;
        auto means = Tensor::empty({rows, 3}, cpu);
        auto scales = Tensor::empty({rows, 3}, cpu);
        auto rotations = Tensor::empty({rows, 4}, cpu);
        auto logits = Tensor::empty({rows, 1}, cpu);
        auto dc = Tensor::empty({rows, 1, 3}, cpu);
        auto sh = Tensor::zeros({rows, rest, 3}, cpu);
        auto motion = std::make_shared<std::vector<core::TemporalSplatRow>>(rows);
        size_t start = 0;
        std::vector<float> scratch;
        for (const auto& g : groups) {
            const auto copy = [&](size_t f, Tensor& destination, size_t width) {
                throw_if_load_cancel_requested(options);
                read_attribute(input, file, g.attributes[f], {destination.ptr<float>() + start * width, g.rows * width});
            };
            const auto read = [&](size_t f) {
                throw_if_load_cancel_requested(options);
                scratch.resize(g.attributes[f].count);
                read_attribute(input, file, g.attributes[f], scratch);
            };
            copy(0, means, 3);
            copy(1, scales, 3);
            copy(2, rotations, 4);
            copy(3, logits, 1);
            copy(4, dc, 3);
            for (size_t i = start; i < start + g.rows; ++i) {
                float* q = rotations.ptr<float>() + 4 * i;
                std::rotate(q, q + 3, q + 4);
                (*motion)[i][2] = g.dynamic ? 0.0 : 1.0;
            }
            if (g.sh_rest != 0) {
                if (g.sh_rest == rest)
                    copy(5, sh, rest * 3);
                else {
                    read(5);
                    for (size_t i = 0; i < g.rows; ++i)
                        std::copy_n(scratch.data() + i * g.sh_rest * 3, g.sh_rest * 3, sh.ptr<float>() + (start + i) * rest * 3);
                }
            }
            if (g.dynamic) {
                for (size_t f = 6; f < names.size(); ++f) {
                    read(f);
                    const size_t width = f < 8 ? 1 : 3;
                    const size_t col = f < 8 ? f - 6 : 3 + (f - 8) * 3;
                    for (size_t i = 0; i < g.rows; ++i)
                        std::copy_n(scratch.data() + i * width, width, (*motion)[start + i].data() + col);
                }
                const double shift = times_domain == "global" ? 0.0 : timeline->clips[g.clip].local_origin / timeline->fps;
                for (size_t i = 0; i < g.rows; ++i)
                    (*motion)[start + i][0] += shift;
            }
            start += g.rows;
            if (options.progress)
                options.progress(90.0f * static_cast<float>(start) / rows, "Reading animated splats");
        }
        const double last = (timeline->frames - 1) / timeline->fps;
        if (!timeline->valid(rows, 0.0, last) ||
            !std::ranges::all_of(*motion, core::valid_temporal_splat_row<double>))
            throw std::runtime_error("Invalid TRiGS playback schedule or motion coefficients");
        auto model = std::make_shared<core::SplatData>(sh_degree(rest), means.cuda(), dc.cuda(), sh.cuda(),
                                                       scales.cuda(), rotations.cuda(), logits.cuda(), 1.0f);
        model->temporal_rows = std::move(motion);
        model->temporal_time_range = core::TemporalSplatTimeRange{0.0, last};
        model->playback_timeline = std::move(timeline);
        return model;
    }
} // namespace lfs::io::trigsbin

namespace lfs::io {
    Result<void> save_trigsbin(const core::SplatData& model, const std::filesystem::path& output,
                               const std::optional<double> fps, const ExportProgressCallback& progress) {
        using namespace trigsbin;
        if (!model.has_temporal_motion() || !model.temporal_time_range || !model.temporal_time_range->valid())
            return make_error(ErrorCode::INVALID_DATASET, "TRiGS export requires an animated model with its motion rows", output);
        const auto& range = *model.temporal_time_range;
        const auto stored = model.playback_timeline;
        if (stored && stored->audio)
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, "TRiGS cannot preserve the embedded soundtrack", output);
        if (stored && stored->requires_extended_clip_boundaries())
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, "TRiGS cannot preserve extended clip boundaries", output);
        if (!stored && !fps)
            return make_error(ErrorCode::INVALID_DATASET, "Specify --output-fps for a temporal model without a recorded frame rate", output);
        if (stored && fps && *fps != stored->fps)
            return make_error(ErrorCode::INVALID_DATASET, "Changing an existing clip schedule requires resampling", output);
        const double rate = stored ? stored->fps : *fps;
        const double last = (range.last_seconds - range.first_seconds) * rate;
        if (!std::isfinite(last) || last < 1 || last >= INT32_MAX || std::abs(last - std::round(last)) > 1e-5)
            return make_error(ErrorCode::INVALID_DATASET, "The selected frame rate must include both ends of the capture interval", output);
        const auto frames = static_cast<int64_t>(std::llround(last)) + 1;
        try {
            const double end_frame = static_cast<double>(frames);
            std::vector<core::TemporalPlaybackClip> clips = stored ? stored->clips : std::vector<core::TemporalPlaybackClip>{{0, end_frame, 0, end_frame}};
            if (clips.empty() || (stored && stored->frames != frames))
                throw std::runtime_error("Invalid animated model clip schedule");
            struct OutputGroup {
                std::vector<size_t> rows;
                bool dynamic{};
                int clip{-1};
            };
            std::vector<OutputGroup> groups(1 + 2 * clips.size());
            for (size_t i = 0; i < clips.size(); ++i) {
                groups[1 + i * 2].clip = static_cast<int>(i);
                groups[2 + i * 2].clip = static_cast<int>(i);
                groups[2 + i * 2].dynamic = true;
            }
            const auto deleted = model.has_deleted_mask() ? model.deleted().cpu().contiguous() : core::Tensor{};
            size_t row = 0;
            const auto assign = [&](size_t count, int clip) -> Result<void> {
                if (count > model.size() - row || clip < -1 || clip >= static_cast<int>(clips.size()))
                    throw std::runtime_error("Invalid animated model row group");
                for (const size_t end = row + count; row < end; ++row) {
                    if (deleted.is_valid() && deleted.ptr<bool>()[row])
                        continue;
                    const auto& motion = (*model.temporal_rows)[row];
                    if (motion[2] == core::axial_quartic_motion_tag)
                        return make_error(ErrorCode::UNSUPPORTED_FORMAT, "TRiGS cannot preserve axial quartic motion", output);
                    if (!core::valid_temporal_splat_row(motion) || (clip < 0 && motion[2] == 0))
                        throw std::runtime_error("Invalid TRiGS motion row");
                    const size_t group = clip < 0 ? 0 : 1 + 2 * static_cast<size_t>(clip) + (motion[2] == 0);
                    groups[group].rows.push_back(row);
                }
                return {};
            };
            if (stored) {
                for (const auto& group : stored->groups)
                    if (auto result = assign(group.rows, group.clip); !result)
                        return result;
            } else if (auto result = assign(model.size(), 0); !result) {
                return result;
            }
            if (row != model.size())
                throw std::runtime_error("Incomplete animated model row groups");
            if (std::ranges::all_of(groups, [](const auto& group) { return group.rows.empty(); }))
                return make_error(ErrorCode::INVALID_DATASET, "TRiGS export requires at least one visible Gaussian", output);
            const auto coefficients = static_cast<size_t>((model.get_max_sh_degree() + 1) * (model.get_max_sh_degree() + 1) - 1);
            json manifest{{"format", "trigs.runtime"}, {"version", 1}, {"extension", ".trigsbin"}, {"timeline", {{"frameRate", rate}, {"totalFrames", frames}, {"durationSeconds", frames / rate}, {"timeUnit", "seconds"}, {"frameIndexing", "zero_based_end_exclusive"}}}, {"semantics", {{"quaternionOrder", "xyzw"}, {"shChannelOrder", "rgb"}, {"scaleValueDomain", "log"}, {"opacityValueDomain", "logit"}, {"dynamicMotionModel", "trigs.se3_bezier_v1"}, {"dynamicTimesDomain", "clip-local"}, {"tensorByteOffsets", "relative_to_payload"}, {"temporalOpacityMode", "smooth_cull_renormalized"}, {"temporalCullThreshold", stored ? stored->opacity_cutoff : 0.0}}}, {"clips", json::array()}, {"tensorIndex", json::array()}, {"playback", {{"loop", false}, {"chunkSelection", "activeFrameRange"}, {"blendMode", "weighted_opacity"}}}};
            struct Block {
                size_t group, field;
                uint64_t offset;
            };
            std::vector<Block> blocks;
            uint64_t payload_size = 0;
            constexpr uint64_t alignment = 256;
            const auto aligned = [](const uint64_t n) { return (n + alignment - 1) & ~(alignment - 1); };
            const auto describe = [&](size_t group_index, const std::string& prefix, const std::string& clip_id) {
                const auto& g = groups[group_index];
                json tensors = json::object();
                for (size_t f = 0; f < (g.dynamic ? names.size() : 6); ++f) {
                    auto dims = shape(g.rows.size(), coefficients, f);
                    const auto size = std::accumulate(dims.begin(), dims.end(), uint64_t{4}, std::multiplies<>{});
                    const auto offset = aligned(payload_size);
                    const auto path = prefix + "/" + names[f] + ".f32";
                    tensors[names[f]] = {{"path", path}, {"buffer", 0}, {"byteOffset", offset}, {"byteLength", size}, {"dtype", "float32"}, {"shape", dims}, {"layout", "C"}, {"storage", "raw"}, {"alignment", alignment}};
                    manifest["tensorIndex"].push_back({{"path", path}, {"clipId", clip_id}, {"group", g.dynamic ? "dynamic" : "static"}, {"name", names[f]}, {"byteOffset", offset}, {"byteLength", size}, {"dtype", "float32"}, {"shape", dims}});
                    blocks.push_back({group_index, f, offset});
                    payload_size = offset + size;
                }
                return json{{"count", g.rows.size()}, {"shCoeffCount", coefficients}, {"tensors", std::move(tensors)}};
            };
            manifest["static"] = describe(0, "static", "");
            manifest["static"]["id"] = "static_0000";
            manifest["static"]["storage"] = "global";
            for (size_t i = 0; i < clips.size(); ++i) {
                const auto& c = clips[i];
                const auto id = std::format("clip_{:04}", i);
                const auto prefix = "clips/" + id;
                json stat;
                if (groups[1 + i * 2].rows.empty()) {
                    stat = {{"storage", "global"}, {"sourceStaticId", "static_0000"}, {"count", groups[0].rows.size()}, {"shCoeffCount", coefficients}, {"tensors", json::object()}};
                } else {
                    stat = describe(1 + 2 * i, prefix + "/static", id);
                    stat["storage"] = "local";
                }
                const int64_t active_start = static_cast<int64_t>(c.active_start);
                const int64_t active_end = static_cast<int64_t>(c.active_end);
                const int64_t core_start = static_cast<int64_t>(c.core_start);
                const int64_t core_end = static_cast<int64_t>(c.core_end);
                const auto stamps = [&](int64_t origin) -> json {
                    return {{"frameStart", active_start - origin}, {"frameEndExclusive", active_end - origin}, {"activeFrameStart", active_start - origin}, {"activeFrameEndExclusive", active_end - origin}, {"coreFrameStart", core_start - origin}, {"coreFrameEndExclusive", core_end - origin}, {"activeTimeStart", (active_start - origin) / rate}, {"activeTimeEnd", (active_end - origin) / rate}, {"coreTimeStart", (core_start - origin) / rate}, {"coreTimeEnd", (core_end - origin) / rate}};
                };
                const auto dynamic = groups[2 + 2 * i].rows.size();
                manifest["clips"].push_back({{"id", id}, {"index", i}, {"path", prefix}, {"global", stamps(0)}, {"local", stamps(c.local_origin)}, {"training", {{"globalFrameStart", c.local_origin}, {"frameCount", active_end - active_start}}}, {"render", {{"frameCount", active_end - active_start}, {"fadeInFrames", c.fade_in}, {"fadeOutFrames", c.fade_out}, {"transitionMode", c.fade_in || c.fade_out ? "opacity_fade" : "hard_cut"}, {"fadeCurve", c.smooth_fade ? "smoothstep" : "linear"}, {"blendMode", "weighted_opacity"}}}, {"model", {{"shDegree", model.get_max_sh_degree()}, {"shCoeffCount", coefficients}, {"staticCount", stat.at("count")}, {"dynamicCount", dynamic}, {"count", dynamic + stat.at("count").get<size_t>()}, {"tensorLayout", "split_static_dynamic"}, {"motionModel", "trigs.se3_bezier_v1"}}}, {"static", std::move(stat)}, {"dynamic", describe(2 + 2 * i, prefix + "/dynamic", id)}});
            }
            animated::Header h{magic, 1, 64, 64, 0, 0, payload_size, alignment, 0};
            std::string text;
            for (unsigned i = 0; i < 16; ++i) {
                manifest["container"] = {{"magic", "TRIGSBIN"}, {"formatVersion", 1}, {"headerBytes", 64}, {"byteOrder", "little"}, {"manifestEncoding", "utf-8-json"}, {"manifestOffset", 64}, {"manifestLength", h.manifest_bytes}, {"payloadOffset", h.payload_offset}, {"payloadLength", payload_size}, {"alignment", alignment}};
                manifest["buffers"] = json::array({{{"id", 0}, {"byteOffset", h.payload_offset}, {"byteLength", payload_size}}});
                text = manifest.dump();
                if (text.size() == h.manifest_bytes && aligned(64 + text.size()) == h.payload_offset)
                    break;
                h.manifest_bytes = text.size();
                h.payload_offset = aligned(64 + h.manifest_bytes);
                if (i == 15)
                    throw std::runtime_error("Cannot lay out TRiGS manifest");
            }
            const std::array host{model.means_raw().cpu().contiguous(), model.scaling_raw().cpu().contiguous(),
                                  model.rotation_raw().cpu().contiguous(), model.opacity_raw().cpu().contiguous(),
                                  model.sh0_raw().cpu().contiguous(), model.shN_canonical_cpu()};
            ScopedAtomicOutputFile staged(output);
            std::ofstream out;
            if (!core::open_file_for_write(staged.temp_path(), std::ios::binary, out))
                return make_error(ErrorCode::PATH_NOT_WRITABLE, "Cannot create TRiGS output", output);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.write(reinterpret_cast<const char*>(&h), sizeof(h));
            out.write(text.data(), text.size());
            std::array<float, 4096> buffer{};
            const auto pad = [&](uint64_t position) {
                const uint64_t gap = position - static_cast<uint64_t>(out.tellp());
                if (gap >= alignment)
                    throw std::runtime_error("Invalid TRiGS output alignment");
                static constexpr std::array<char, alignment> zeros{};
                out.write(zeros.data(), gap);
            };
            for (size_t i = 0; i < blocks.size(); ++i) {
                const auto [group_index, f, offset] = blocks[i];
                const auto& g = groups[group_index];
                pad(h.payload_offset + offset);
                size_t used = 0;
                const auto dims = shape(1, coefficients, f);
                const size_t width = std::accumulate(dims.begin(), dims.end(), size_t{1}, std::multiplies<>{});
                for (const auto index : g.rows) {
                    for (size_t k = 0; k < width; ++k) {
                        const auto& motion = (*model.temporal_rows)[index];
                        const double value = f < 6    ? host[f].ptr<float>()[index * width + (f == 2 ? (k + 1) % 4 : k)]
                                             : f == 6 ? motion[0] - range.first_seconds - clips[g.clip].local_origin / rate
                                             : f == 7 ? motion[1]
                                                      : motion[3 + (f - 8) * 3 + k];
                        buffer[used] = static_cast<float>(value);
                        if (!std::isfinite(buffer[used++]))
                            throw std::runtime_error("Cannot encode non-finite TRiGS attribute");
                        if (used == buffer.size()) {
                            out.write(reinterpret_cast<const char*>(buffer.data()), used * sizeof(float));
                            used = 0;
                        }
                    }
                }
                out.write(reinterpret_cast<const char*>(buffer.data()), used * sizeof(float));
                if (progress && !progress(100.0f * static_cast<float>(i + 1) / blocks.size(), "Writing animated splats"))
                    return make_error(ErrorCode::CANCELLED, "TRiGS export cancelled", output);
            }
            out.close();
            return staged.commit();
        } catch (const std::exception& e) {
            return make_error(ErrorCode::ENCODING_FAILED, e.what(), output);
        }
    }
} // namespace lfs::io
