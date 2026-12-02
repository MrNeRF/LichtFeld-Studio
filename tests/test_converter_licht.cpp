/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <streambuf>
#include <string>
#include <utility>
#include <vector>

#include "app/include/app/converter.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "io/exporter.hpp"
#include "io/formats/animated_splat_container.hpp"
#include "io/formats/asog_stream.hpp"
#include "io/formats/ply.hpp"
#include "io/loader.hpp"
#include "io/project_document.hpp"
#include "io/project_operations.hpp"
#include "licht_test_support.hpp"
#include "training/checkpoint.hpp"
#include "training/strategies/mcmc.hpp"
#include "training/training_setup.hpp"

namespace fs = std::filesystem;
using namespace lfs::core;
using namespace lfs::core::param;
using namespace lfs::io;
using namespace lfs::io::project;
using lfs::test::licht::fingerprint;
using lfs::test::licht::fixed_uuid_in_namespace;
using lfs::test::licht::make_empty_document;
using lfs::test::licht::make_splat;
using lfs::test::licht::require_status;

namespace {

    constexpr std::uint32_t kUuidNamespace = 0x7c000000;

    class ScopedInputBuffer {
    public:
        explicit ScopedInputBuffer(std::streambuf* replacement)
            : previous_(std::cin.rdbuf(replacement)) {}

        ~ScopedInputBuffer() { std::cin.rdbuf(previous_); }

        ScopedInputBuffer(const ScopedInputBuffer&) = delete;
        ScopedInputBuffer& operator=(const ScopedInputBuffer&) = delete;

    private:
        std::streambuf* previous_;
    };

    Uuid test_uuid(const std::uint64_t tag) {
        return fixed_uuid_in_namespace(kUuidNamespace, tag);
    }

    ProjectDocumentSaveOptions save_options(
        const std::uint64_t identity_tag, const std::uint64_t wallclock) {
        return lfs::test::licht::deterministic_document_save_options(
            kUuidNamespace, identity_tag, wallclock);
    }

    std::unique_ptr<SplatData> make_shaped_splat(
        const std::size_t count, const int sh_degree, const float first_opacity = 0.0f) {
        std::vector<float> means(count * 3, 0.0f);
        std::vector<float> rotations(count * 4, 0.0f);
        std::vector<float> opacity(count, 0.0f);
        for (std::size_t index = 0; index < count; ++index) {
            means[index * 3] = static_cast<float>(index);
            rotations[index * 4] = 1.0f;
        }
        opacity.front() = first_opacity;
        const auto rest = static_cast<std::size_t>((sh_degree + 1) * (sh_degree + 1) - 1);
        return std::make_unique<SplatData>(
            sh_degree, Tensor::from_vector(means, {count, std::size_t{3}}, Device::CPU),
            Tensor::zeros({count, std::size_t{1}, std::size_t{3}}, Device::CPU, DataType::Float32),
            rest ? Tensor::ones({count, rest, std::size_t{3}}, Device::CPU, DataType::Float32) : Tensor{},
            Tensor::zeros({count, std::size_t{3}}, Device::CPU, DataType::Float32),
            Tensor::from_vector(rotations, {count, std::size_t{4}}, Device::CPU),
            Tensor::from_vector(opacity, {count, std::size_t{1}}, Device::CPU), 1.0f);
    }

    std::array<float, 16> translation(const float x, const float y, const float z) {
        return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1};
    }

    std::shared_ptr<SplatData> load_output(const fs::path& path) {
        auto loaded = Loader::create()->load(path);
        EXPECT_TRUE(loaded) << (loaded ? std::string{} : loaded.error().format());
        if (!loaded)
            return nullptr;
        auto* splat = std::get_if<std::shared_ptr<SplatData>>(&loaded->data);
        return splat ? *splat : nullptr;
    }

    std::vector<float> sorted_column(const SplatData& splat, const int column) {
        const auto values = splat.means().to(Device::CPU).contiguous().to_vector();
        std::vector<float> result;
        for (std::size_t row = 0; row < values.size() / 3; ++row)
            result.push_back(values[row * 3 + static_cast<std::size_t>(column)]);
        std::ranges::sort(result);
        return result;
    }

    ConvertParameters make_convert_params(const fs::path& input, const fs::path& output) {
        ConvertParameters params;
        params.input_path = input;
        params.output_path = output;
        params.format = OutputFormat::PLY;
        params.sh_degree = -1;
        params.overwrite = true;
        return params;
    }

    class ConverterLichtTest : public ::testing::Test {
    protected:
        const fs::path temp_dir = fs::temp_directory_path() / "lfs_converter_licht_test";

        void SetUp() override {
            fs::remove_all(temp_dir);
            fs::create_directories(temp_dir);
        }

        void TearDown() override {
            fs::remove_all(temp_dir);
        }

        void add_root_group(ProjectDocument& document, const Uuid& root_uuid) {
            require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = root_uuid,
                .type = "group",
                .name = "Root",
                .child_order = 0,
            }));
        }

        void add_embedded_splat(
            ProjectDocument& document,
            const Uuid& node_uuid,
            const Uuid& parent_uuid,
            const std::uint32_t child_order,
            const SplatData& model,
            const std::string& name,
            const std::uint8_t fingerprint_tag,
            const std::array<float, 16>& local_transform = translation(0, 0, 0),
            const bool visible = true) {
            require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = node_uuid,
                .type = "splat",
                .name = name,
                .parent_uuid = parent_uuid,
                .child_order = child_order,
                .local_transform = local_transform,
                .visible = visible,
                .payload =
                    PayloadBinding{
                        .fourcc = "SPLT",
                        .instance_uuid = node_uuid,
                        .source_kind = "ply",
                    },
            }));
            auto captured = SplatChapterPayload::capture(
                model, SplatSourceKind::ImportedPly, false);
            ASSERT_TRUE(captured) << lfs::format_for_developer(captured.error());
            require_status(document.set_splat(node_uuid, std::move(*captured)));

            auto& project = document.edit_project();
            require_status(project.upsert_embed_decision(EmbedDecision{
                .uuid = node_uuid,
                .node_uuid = node_uuid,
                .payload_fourcc = "SPLT",
                .decision = "embedded",
                .reason = "convert licht test",
            }));
            require_status(project.upsert_embedded_payload_provenance(
                EmbeddedPayloadProvenance{
                    .uuid = node_uuid,
                    .node_uuid = node_uuid,
                    .fourcc = "SPLT",
                    .import_locator =
                        {
                            .preferred = "assets/splat.ply",
                            .base = LocatorBase::Project,
                        },
                    .import_fingerprint = fingerprint(fingerprint_tag),
                    .content_xxh3_128 = {},
                }));
        }

        void add_group(ProjectDocument& document, const Uuid& uuid, const Uuid& parent,
                       const std::uint32_t child_order, const std::array<float, 16>& transform,
                       const bool visible) {
            require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = uuid,
                .type = "group",
                .name = "Group",
                .parent_uuid = parent,
                .child_order = child_order,
                .local_transform = transform,
                .visible = visible,
            }));
        }

        void write_published_project(const fs::path& path, const JsonChapterDom::Json& publication) {
            const auto source = temp_dir / "published-source.ply";
            ASSERT_TRUE(save_ply(*make_shaped_splat(3, 1), {.output_path = source, .binary = true}));
            auto document = make_empty_document(test_uuid(300), 100);
            const auto id = test_uuid(301);
            require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = id,
                .type = "splat",
                .name = "Published",
                .payload = PayloadBinding{.fourcc = "DSRC", .instance_uuid = id, .source_kind = "ply"},
            }));
            auto node = document->edit_scene_graph().dom().array_find("nodes", id.to_string());
            ASSERT_TRUE(node);
            require_status(node->set_json("publication", publication));
            auto payload = LazyChunkValue::from_owned(lfs::test::licht::read_file_bytes(source), id);
            ASSERT_TRUE(payload) << lfs::format_for_developer(payload.error());
            require_status(document->set_dataset_source(id, std::move(*payload)));
            const auto saved = document->save(path, save_options(310, 200));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }

        void write_empty_project(const fs::path& path) {
            auto document = make_empty_document(test_uuid(1), 100);
            const auto saved = document->save(path, save_options(10, 200));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }

        void write_splt_project(
            const fs::path& path, const SplatData& model, const std::uint64_t identity_tag) {
            auto document = make_empty_document(test_uuid(identity_tag), 100);
            const auto root_uuid = test_uuid(identity_tag + 1);
            const auto splat_uuid = test_uuid(identity_tag + 2);
            add_root_group(*document, root_uuid);
            add_embedded_splat(
                *document, splat_uuid, root_uuid, 0, model, "Splat",
                static_cast<std::uint8_t>(identity_tag & 0xff));
            const auto saved = document->save(path, save_options(identity_tag + 10, 200));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }

        void write_two_splt_project(const fs::path& path) {
            auto document = make_empty_document(test_uuid(80), 100);
            const auto root_uuid = test_uuid(81);
            add_root_group(*document, root_uuid);
            add_embedded_splat(*document, test_uuid(82), root_uuid, 0, *make_splat(2), "A", 2);
            add_embedded_splat(*document, test_uuid(83), root_uuid, 1, *make_splat(3), "B", 3);
            const auto saved = document->save(path, save_options(90, 200));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }

        void write_ckpt_project(const fs::path& path, const int gaussian_count) {
            auto model = make_splat(static_cast<std::size_t>(gaussian_count));
            lfs::training::MCMC strategy(*model);
            TrainingParameters parameters;
            parameters.optimization = OptimizationParameters::mcmc_defaults();
            parameters.optimization.sh_degree = 0;
            parameters.optimization.max_cap = gaussian_count;

            std::ostringstream stream(std::ios::binary | std::ios::out);
            const auto serialized = lfs::training::serialize_checkpoint(
                stream, 17, strategy, parameters, nullptr, nullptr, nullptr);
            ASSERT_TRUE(serialized) << lfs::format_for_developer(serialized.error());
            const auto encoded = stream.str();
            ASSERT_FALSE(encoded.empty());
            std::vector<std::byte> bytes(encoded.size());
            std::memcpy(bytes.data(), encoded.data(), encoded.size());

            const auto project_uuid = test_uuid(200);
            const auto root_uuid = test_uuid(201);
            const auto training_uuid = test_uuid(202);
            const auto checkpoint_uuid = test_uuid(203);
            auto document = make_empty_document(project_uuid, 100);
            add_root_group(*document, root_uuid);
            require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = training_uuid,
                .type = "splat",
                .name = "Training",
                .parent_uuid = root_uuid,
                .child_order = 0,
                .payload =
                    PayloadBinding{
                        .fourcc = "CKPT",
                        .instance_uuid = checkpoint_uuid,
                        .source_kind = "training",
                    },
            }));
            require_status(document->edit_scene_graph().set_training_model_uuid(training_uuid));
            auto payload = LazyChunkValue::from_owned(std::move(bytes), checkpoint_uuid);
            ASSERT_TRUE(payload) << lfs::format_for_developer(payload.error());
            require_status(document->set_checkpoint(checkpoint_uuid, std::move(*payload)));

            auto options = save_options(210, 200);
            options.commit.snapshot_uuid = checkpoint_uuid;
            const auto saved = document->save(path, options);
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }
    };

    TEST_F(ConverterLichtTest, SamplesTemporalPlyAtExplicitRateIntoNewDirectory) {
        const auto input = temp_dir / "motion.ply";
        const auto output = temp_dir / "frames";
        auto model = make_splat(2);
        model->temporal_time_range = TemporalSplatTimeRange{4.0, 5.0};
        std::vector<TemporalSplatRow> rows(model->size());
        for (auto& row : rows)
            row[2] = 1.0;
        model->temporal_rows = std::make_shared<const std::vector<TemporalSplatRow>>(rows);
        ASSERT_TRUE(save_ply(*model, {.output_path = input}));
        auto params = make_convert_params(input, output);
        params.sequence_fps = 2.0;
        ASSERT_EQ(lfs::app::run_converter(params), 0);
        std::ifstream manifest;
        ASSERT_TRUE(lfs::core::open_file_for_read(output / "sequence.json", std::ios::binary, manifest));
        const auto reference = nlohmann::json::parse(manifest);
        EXPECT_EQ(reference.at("type"), "lichtfeld.splat_sequence");
        EXPECT_EQ(reference.at("version"), 1);
        EXPECT_EQ(reference.at("fps"), 2.0);
        EXPECT_EQ(reference.at("frames"), nlohmann::json::array({"frame_000000.ply", "frame_000001.ply", "frame_000002.ply"}));
        for (int i = 0; i < 3; ++i) {
            const auto pose = load_ply(output / std::format("frame_{:06}.ply", i));
            ASSERT_TRUE(pose);
            EXPECT_EQ(pose->value.size(), 2u);
            EXPECT_EQ(pose->value.means_raw().cpu().to_vector(), model->means_raw().cpu().to_vector());
        }
        EXPECT_FALSE(fs::exists(output / "frame_000003.ply"));
        EXPECT_NE(lfs::app::run_converter(params), 0);
        params.input_path = output / "frame_000000.ply";
        params.output_path = temp_dir / "rejected";
        EXPECT_NE(lfs::app::run_converter(params), 0);
        EXPECT_FALSE(fs::exists(params.output_path));
    }

    TEST_F(ConverterLichtTest, AsogReadsSegmentBoundsAndFivePlaneSignedValues) {
        constexpr unsigned char compressed[]{120, 156, 99, 248, 207, 200, 248, 159, 129,
                                             17, 8, 1, 15, 16, 2, 3};
        const nlohmann::json descriptor{{"count", 2u}, {"channels", 1u}, {"planes", 5u}, {"byteOffset", 0u}, {"byteLength", sizeof(compressed)}, {"delta", true}, {"zigzag", true}};
        const nlohmann::json manifest{
            {"format", "asog"},
            {"version", 2},
            {"count", 2u},
            {"streams", nlohmann::json::array()},
            {"segments", nlohmann::json::array({{{"clips", nlohmann::json::array({0})},
                                                 {"count", 2u},
                                                 {"byteOffset", 0u},
                                                 {"byteLength", sizeof(compressed)},
                                                 {"streams", nlohmann::json::array({descriptor})}}})}};
        const auto metadata = manifest.dump();
        const uint64_t payload_offset = (64 + metadata.size() + 63) & ~uint64_t{63};
        const animated::Header header{{'A', 'S', 'O', 'G'}, 0, 0, 64, metadata.size(), payload_offset, sizeof(compressed), 0, 0};
        std::string bytes(reinterpret_cast<const char*>(&header), sizeof(header));
        bytes += metadata;
        bytes.resize(payload_offset, '\0');
        bytes.append(reinterpret_cast<const char*>(compressed), sizeof(compressed));
        std::istringstream input(bytes);
        const auto file = asog::open(input);
        const auto blocks = asog::stream_blocks(file);
        ASSERT_EQ(blocks.size(), 1u);
        const auto& block = blocks.front();
        const auto stream = asog::Stream::parse(block.descriptors->at(0), block.rows, 1, block.offset, block.length);
        const auto decoded = stream.inflate(input, file);
        const auto first = stream.value(decoded, 0, 0, 0);
        EXPECT_EQ(first, 0x101ff0100LL / 2);
        EXPECT_EQ(stream.value(decoded, 1, 0, first), first - 256);
        EXPECT_THROW((void)asog::Stream::parse(descriptor, 2, 1, 0, sizeof(compressed) - 1), std::runtime_error);
        auto wrong_size = stream;
        wrong_size.rows = 1;
        EXPECT_THROW((void)wrong_size.inflate(input, file), std::runtime_error);
    }

    TEST_F(ConverterLichtTest, AsogDequantizesAxialTranslationSeparatelyFromAngularMotion) {
        const nlohmann::json manifest = nlohmann::json::parse(R"({
            "mu":{"scale":2048},"logsigma":{"min":0,"max":0,"bits":8},
            "motion":{"qp":2,"qa":8,"sm":2,"midO":3,"midG":2,"r_min":0.02,"mref_samples":9}
        })");
        const auto q = asog::MotionQuantization::parse(manifest);
        asog::QuantizedMotion encoded{.center = 512, .duration = 255, .rotation = {3, 0, 0, 1, 0, 0, 3, 0, 0}, .translation = {1, 1, 1, 1, 1}};
        const auto decoded = asog::decode_motion(q, encoded, {1, 0, 0});
        EXPECT_DOUBLE_EQ(decoded.center, 0.25);
        EXPECT_DOUBLE_EQ(decoded.rotation[0], 0.003);
        EXPECT_DOUBLE_EQ(decoded.rotation[3], 0.003);
        EXPECT_NEAR(decoded.axial_dot[0], 0.000003, 1e-14);
        EXPECT_NEAR(decoded.axial_dot[2], 0.000006, 1e-14);
        encoded.duration = 256;
        EXPECT_THROW((void)asog::decode_motion(q, encoded, {1, 0, 0}), std::runtime_error);
    }

    TEST_F(ConverterLichtTest, AsogRoundTripRetainsQuarticMotionInProject) {
        auto model = make_shaped_splat(2, 1);
        auto rows = std::make_shared<std::vector<TemporalSplatRow>>(2);
        (*rows)[0][2] = 1;
        auto& dynamic = (*rows)[1];
        dynamic[0] = 0.5;
        dynamic[2] = axial_quartic_motion_tag;
        dynamic[12] = dynamic[18] = dynamic[24] = 1.0;
        for (const auto slot : axial_quartic_slots)
            dynamic[slot] = 0.3;
        model->temporal_rows = rows;
        model->temporal_time_range = TemporalSplatTimeRange{0, 1};
        auto timeline = std::make_shared<TemporalPlaybackTimeline>();
        timeline->fps = 2;
        timeline->frames = 3;
        timeline->opacity_cutoff = 0.05;
        timeline->clips = {{0, 3, 0, 3}, {1, 3, 2, 3, 1, 1, 0}};
        timeline->groups = {{1, 0}, {1, 1}};
        const auto soundtrack = std::make_shared<TemporalPlaybackAudio>();
        soundtrack->mime = "audio/wav; codecs=1";
        soundtrack->bytes = {std::byte{'R'}, std::byte{'I'}, std::byte{'F'}, std::byte{'F'}};
        timeline->audio = soundtrack;
        model->playback_timeline = timeline;
        const auto asset = temp_dir / "motion.asog";
        const auto encoded = save_asog(*model, asset, 2.0);
        ASSERT_TRUE(encoded) << encoded.error().format();
        const auto cancelled_path = temp_dir / "cancelled.asog";
        float progress_seen = 0;
        const auto cancelled = save_asog(*model, cancelled_path, 2.0, [&](float percent, const std::string&) {
            EXPECT_GE(percent, progress_seen);
            progress_seen = percent;
            return percent < 65;
        });
        ASSERT_FALSE(cancelled);
        EXPECT_EQ(cancelled.error().code, ErrorCode::CANCELLED);
        EXPECT_GE(progress_seen, 65);
        EXPECT_FALSE(fs::exists(cancelled_path));
        std::ifstream input;
        ASSERT_TRUE(open_file_for_read(asset, std::ios::binary, input));
        const auto container = asog::open(input);
        EXPECT_EQ(container.manifest.at("version"), 2);
        ASSERT_EQ(asog::stream_blocks(container).size(), 2u);
        auto time_manifest = container.manifest;
        time_manifest["timeline"].erase("totalFrames");
        for (auto& clip : time_manifest["clips"]) {
            for (const auto* key : {"activeFrameStart", "activeFrameEndExclusive", "coreFrameStart", "coreFrameEndExclusive"})
                clip["global"].erase(key);
        }
        std::vector<std::byte> payload(container.header.payload_bytes);
        container.read(input, 0, payload);
        auto load_time_manifest = [&](const nlohmann::json& manifest) {
            const auto json = manifest.dump();
            auto header = container.header;
            header.manifest_bytes = json.size();
            header.payload_offset = (64 + json.size() + 63) & ~uint64_t{63};
            const auto path = temp_dir / "time-fields.asog";
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
            out.write(json.data(), json.size());
            const std::string pad(header.payload_offset - 64 - json.size(), '\0');
            out.write(pad.data(), pad.size());
            out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
            out.close();
            return Loader::create()->load(path);
        };
        const auto time_only = load_time_manifest(time_manifest);
        ASSERT_TRUE(time_only);
        const auto& time_only_splat = std::get<std::shared_ptr<SplatData>>(time_only->data);
        EXPECT_EQ(time_only_splat->playback_timeline->clips[1].active_start, 1);
        EXPECT_NEAR(time_only_splat->temporal_rows->at(1)[0], dynamic[0], 1.0 / 2048);
        auto unsupported_transition = time_manifest;
        unsupported_transition["clips"][1]["render"]["fadeCurve"] = "linear";
        const auto invalid_fade = load_time_manifest(unsupported_transition);
        ASSERT_FALSE(invalid_fade);
        EXPECT_NE(invalid_fade.error().message.find("Unsupported ASOG clip transition"), std::string::npos);

        auto near_integer = time_manifest;
        near_integer["clips"][1]["global"]["activeTimeStart"] = 0.50000002;
        near_integer["clips"][1]["global"]["activeFrameStart"] = 1;
        near_integer["segments"][1]["timeStart"] = 0.50000002;
        const auto snapped = load_time_manifest(near_integer);
        ASSERT_TRUE(snapped);
        EXPECT_FALSE(std::get<std::shared_ptr<SplatData>>(snapped->data)->playback_timeline->requires_extended_clip_boundaries());
        near_integer["clips"][1]["global"]["activeTimeStart"] = 0.625;
        near_integer["segments"][1]["timeStart"] = 0.625;
        EXPECT_FALSE(load_time_manifest(near_integer));
        auto overlap = time_manifest;
        auto& streams = overlap["segments"][0]["streams"];
        streams[1]["byteOffset"] = streams[0]["byteOffset"];
        const auto rejected_overlap = load_time_manifest(overlap);
        ASSERT_FALSE(rejected_overlap);
        EXPECT_NE(rejected_overlap.error().message.find("Overlapping ASOG"), std::string::npos);
        time_manifest["clips"][1]["global"]["activeFrameStart"] = 0;
        EXPECT_FALSE(load_time_manifest(time_manifest));
        time_manifest["clips"][1]["global"].erase("activeFrameStart");
        time_manifest["clips"][1]["global"]["activeTimeStart"] = 0.625;
        time_manifest["clips"][1]["global"]["coreTimeStart"] = 1.125;
        time_manifest["segments"][1]["timeStart"] = 0.625;
        time_manifest["clips"][0]["global"]["activeTimeStart"] = -0.125;
        time_manifest["clips"][0]["global"]["activeTimeEnd"] = 1.75;
        time_manifest["segments"][0]["timeStart"] = -0.125;
        time_manifest["segments"][0]["timeEnd"] = 1.75;
        ASSERT_TRUE(load_time_manifest(time_manifest));
        const auto subframe_project = temp_dir / "subframe.licht";
        ASSERT_TRUE(create_splat_project(temp_dir / "time-fields.asog", subframe_project, false, true));
        const auto subframe_reader = ProjectReader::open(subframe_project);
        ASSERT_TRUE(subframe_reader);
        EXPECT_TRUE(subframe_reader->commit().required_reader_capabilities.contains(TEMPORAL_SUBFRAME_CLIP_BOUNDARIES_V1));
        EXPECT_TRUE(subframe_reader->commit().required_writer_capabilities.contains(TEMPORAL_SUBFRAME_CLIP_BOUNDARIES_V1));
        ReaderOptions old_reader;
        old_reader.reader_capabilities.set(TEMPORAL_SUBFRAME_CLIP_BOUNDARIES_V1, false);
        EXPECT_FALSE(ProjectReader::open(subframe_project, old_reader));
        const auto subframe = load_project_splats(subframe_project, false, {}, ProjectSplatMotion::Preserve);
        ASSERT_TRUE(subframe);
        const auto schedule = subframe->splats->playback_timeline;
        ASSERT_TRUE(schedule && schedule->audio);
        EXPECT_EQ(schedule->audio->bytes, soundtrack->bytes);
        EXPECT_DOUBLE_EQ(schedule->clips[0].active_start, -0.25);
        EXPECT_DOUBLE_EQ(schedule->clips[0].active_end, 3.5);
        EXPECT_DOUBLE_EQ(schedule->clips[1].active_start, 1.25);
        EXPECT_DOUBLE_EQ(schedule->clips[1].opacity(1.75), 0.5);
        const auto subframe_asset = temp_dir / "subframe-export.asog";
        ASSERT_TRUE(save_asog(*subframe->splats, subframe_asset));
        std::ifstream subframe_input;
        ASSERT_TRUE(open_file_for_read(subframe_asset, std::ios::binary, subframe_input));
        const auto subframe_container = asog::open(subframe_input);
        EXPECT_DOUBLE_EQ(subframe_container.manifest["segments"][1]["timeStart"].get<double>(), 0.625);
        EXPECT_DOUBLE_EQ(subframe_container.manifest["clips"][1]["global"]["coreTimeStart"].get<double>(), 1.125);
        const auto project = temp_dir / "motion.licht";
        ASSERT_TRUE(create_splat_project(asset, project, false, true));
        const auto reopened = load_project_splats(project, false, {}, ProjectSplatMotion::Preserve);
        ASSERT_TRUE(reopened);
        const auto& splat = *reopened->splats;
        ASSERT_TRUE(splat.has_temporal_motion());
        ASSERT_TRUE(splat.playback_timeline && splat.playback_timeline->audio);
        EXPECT_EQ(splat.playback_timeline->audio->mime, soundtrack->mime);
        EXPECT_EQ(splat.playback_timeline->audio->bytes, soundtrack->bytes);
        ASSERT_EQ(splat.size(), 2u);
        EXPECT_DOUBLE_EQ(splat.temporal_rows->at(0)[2], 1);
        const auto& decoded = splat.temporal_rows->at(1);
        EXPECT_DOUBLE_EQ(decoded[2], axial_quartic_motion_tag);
        EXPECT_NEAR(decoded[12], 1.0, 0.01);
        EXPECT_NEAR(decoded[9], 0.3, 0.01);
        EXPECT_FALSE(save_trigsbin(splat, temp_dir / "unsupported.trigsbin"));
        EXPECT_FALSE(fs::exists(temp_dir / "unsupported.trigsbin"));

        model->deleted() = Tensor::zeros({std::size_t{2}}, Device::CPU, DataType::Bool);
        model->deleted().ptr<bool>()[0] = true;
        model->refresh_deleted_count();
        const auto trimmed = temp_dir / "trimmed.asog";
        ASSERT_TRUE(save_asog(*model, trimmed));
        const auto loaded = Loader::create()->load(trimmed);
        ASSERT_TRUE(loaded);
        const auto& trimmed_timeline = std::get<std::shared_ptr<SplatData>>(loaded->data)->playback_timeline;
        ASSERT_TRUE(trimmed_timeline);
        ASSERT_TRUE(trimmed_timeline->audio);
        EXPECT_EQ(trimmed_timeline->audio->bytes, soundtrack->bytes);
        ASSERT_EQ(trimmed_timeline->clips.size(), 1u);
        EXPECT_EQ(trimmed_timeline->frames, 3);
        EXPECT_EQ(trimmed_timeline->clips.front().active_start, 1);
        ASSERT_EQ(trimmed_timeline->groups.size(), 1u);
        EXPECT_EQ(trimmed_timeline->groups.front().clip, 0);

        timeline->audio.reset();
        const auto quartic_target = temp_dir / "quartic-without-audio.trigsbin";
        const auto quartic_export = save_trigsbin(*model, quartic_target);
        ASSERT_FALSE(quartic_export);
        EXPECT_EQ(quartic_export.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
        EXPECT_NE(quartic_export.error().message.find("axial quartic motion"), std::string::npos);
        EXPECT_FALSE(fs::exists(quartic_target));

        auto quartic_ply_model = model->clone();
        quartic_ply_model.playback_timeline.reset();
        const auto quartic_ply = temp_dir / "unsupported-quartic.ply";
        const auto rejected_ply = save_ply(quartic_ply_model, {.output_path = quartic_ply});
        ASSERT_FALSE(rejected_ply);
        EXPECT_NE(rejected_ply.error().message.find("axial quartic motion"), std::string::npos);
        EXPECT_FALSE(fs::exists(quartic_ply));
        quartic_ply_model.deleted().ptr<bool>()[0] = false;
        quartic_ply_model.deleted().ptr<bool>()[1] = true;
        quartic_ply_model.refresh_deleted_count();
        ASSERT_TRUE(save_ply(quartic_ply_model, {.output_path = quartic_ply}));
        const auto reopened_ply = Loader::create()->load(quartic_ply);
        ASSERT_TRUE(reopened_ply);
        EXPECT_EQ(std::get<std::shared_ptr<SplatData>>(reopened_ply->data)->size(), 1u);

        timeline->clips[1] = {0, 3, 0, 3};
        const auto compatible_asog = temp_dir / "compatible.asog";
        ASSERT_TRUE(save_asog(*model, compatible_asog));
        auto params = make_convert_params(compatible_asog, temp_dir / "converted.trigsbin");
        params.format = OutputFormat::TRIGSBIN;
        EXPECT_EQ(lfs::app::run_converter(params), 0);
        EXPECT_TRUE(Loader::create()->load(params.output_path));

        dynamic[axial_quartic_slots.front()] += 0.1;
        const auto approximate_asog = temp_dir / "approximate.asog";
        ASSERT_TRUE(save_asog(*model, approximate_asog));
        params.input_path = approximate_asog;
        params.output_path = temp_dir / "approximate.trigsbin";
        EXPECT_NE(lfs::app::run_converter(params), 0);
        EXPECT_FALSE(fs::exists(params.output_path));
        params.motion_tolerance = std::numeric_limits<double>::quiet_NaN();
        EXPECT_NE(lfs::app::run_converter(params), 0);
        EXPECT_FALSE(fs::exists(params.output_path));
        params.motion_tolerance = 1.0;
        EXPECT_EQ(lfs::app::run_converter(params), 0);
        EXPECT_TRUE(Loader::create()->load(params.output_path));

        params.input_path = params.output_path;
        params.output_path = temp_dir / "reencoded.asog";
        params.format = OutputFormat::ASOG;
        EXPECT_EQ(lfs::app::run_converter(params), 0);
        EXPECT_TRUE(Loader::create()->load(params.output_path));

        params.input_path = compatible_asog;
        params.output_path = temp_dir / "converted.ply";
        params.format = OutputFormat::PLY;
        params.motion_tolerance.reset();
        EXPECT_NE(lfs::app::run_converter(params), 0);
        EXPECT_FALSE(fs::exists(params.output_path));
        params.opacity_tolerance = 0.05;
        EXPECT_EQ(lfs::app::run_converter(params), 0);
        const auto portable_ply = Loader::create()->load(params.output_path);
        ASSERT_TRUE(portable_ply);
        EXPECT_TRUE(std::get<std::shared_ptr<SplatData>>(portable_ply->data)->has_temporal_motion());
    }

    TEST_F(ConverterLichtTest, AsogExportRequiresConsentForDifferentOpacityCutoff) {
        auto model = make_shaped_splat(2, 0);
        auto rows = std::make_shared<std::vector<TemporalSplatRow>>(2);
        rows->front()[0] = 0.5;
        rows->front()[2] = axial_quartic_motion_tag;
        rows->back()[2] = 1;
        model->temporal_rows = rows;
        model->temporal_time_range = TemporalSplatTimeRange{0, 1};
        const auto path = temp_dir / "cutoff.asog";

        const auto strict = save_asog(*model, path, 2.0);
        ASSERT_FALSE(strict);
        EXPECT_EQ(strict.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
        EXPECT_NE(strict.error().message.find("alpha error of at least 0.05"), std::string::npos);
        EXPECT_FALSE(fs::exists(path));
        EXPECT_FALSE(save_asog(*model, path, 2.0, {}, {.opacity_tolerance = 0.049}));
        EXPECT_FALSE(fs::exists(path));
        ASSERT_TRUE(save_asog(*model, path, 2.0, {}, {.opacity_tolerance = 0.05}));
        const auto loaded = Loader::create()->load(path);
        ASSERT_TRUE(loaded);
        EXPECT_DOUBLE_EQ(std::get<std::shared_ptr<SplatData>>(loaded->data)->playback_timeline->opacity_cutoff, 0.05);

        auto timeline = std::make_shared<TemporalPlaybackTimeline>();
        timeline->fps = 2;
        timeline->frames = 3;
        timeline->opacity_cutoff = 0.01;
        timeline->clips = {{0, 3, 0, 3}};
        timeline->groups = {{2, 0}};
        model->playback_timeline = timeline;
        const auto fractional_path = temp_dir / "fractional-cutoff.asog";
        const auto fractional = save_asog(*model, fractional_path);
        ASSERT_FALSE(fractional);
        const std::string marker = "at least ";
        const auto offset = fractional.error().message.find(marker);
        ASSERT_NE(offset, std::string::npos);
        EXPECT_FALSE(fs::exists(fractional_path));
        const auto& diagnostic = fractional.error().message;
        double suggested = 0;
        const auto parsed = std::from_chars(diagnostic.data() + offset + marker.size(), diagnostic.data() + diagnostic.size(), suggested);
        ASSERT_EQ(parsed.ec, std::errc{});
        const auto retried = save_asog(*model, fractional_path, {}, {}, {.opacity_tolerance = suggested});
        ASSERT_TRUE(retried) << retried.error().format();

        model->deleted() = Tensor::zeros({std::size_t{2}}, Device::CPU, DataType::Bool);
        model->deleted().ptr<bool>()[0] = true;
        model->refresh_deleted_count();
        ASSERT_TRUE(save_asog(*model, temp_dir / "only-static.asog"));
    }

    TEST_F(ConverterLichtTest, AsogExportRejectsInvalidCadenceAndVisibleLinearFades) {
        auto model = make_shaped_splat(2, 0);
        auto rows = std::make_shared<std::vector<TemporalSplatRow>>(2);
        for (auto& row : *rows)
            row[2] = 1;
        model->temporal_rows = rows;
        model->temporal_time_range = TemporalSplatTimeRange{0, 1};
        const auto output = temp_dir / "checked-schedule.asog";
        const auto invalid_fps = save_asog(*model, output, 2.5);
        ASSERT_FALSE(invalid_fps);
        EXPECT_NE(invalid_fps.error().message.find("2.5 FPS"), std::string::npos);
        EXPECT_FALSE(fs::exists(output));
        const auto invalid_number = save_asog(*model, output, std::numeric_limits<double>::quiet_NaN());
        ASSERT_FALSE(invalid_number);
        EXPECT_NE(invalid_number.error().message.find("positive and finite"), std::string::npos);
        EXPECT_FALSE(fs::exists(output));

        auto timeline = std::make_shared<TemporalPlaybackTimeline>();
        timeline->fps = 2;
        timeline->frames = 3;
        timeline->opacity_cutoff = 0.05;
        timeline->clips = {{0, 3, 1, 3, 0, 1, 0, false}, {0, 3, 0, 3}};
        timeline->groups = {{1, 0}, {1, 1}};
        model->playback_timeline = timeline;
        const auto linear = save_asog(*model, output);
        ASSERT_FALSE(linear);
        EXPECT_NE(linear.error().message.find("linear fade in clip 1"), std::string::npos);
        EXPECT_FALSE(fs::exists(output));

        model->deleted() = Tensor::zeros({std::size_t{2}}, Device::CPU, DataType::Bool);
        model->deleted().ptr<bool>()[0] = true;
        model->refresh_deleted_count();
        const auto accepted = save_asog(*model, output);
        ASSERT_TRUE(accepted) << accepted.error().format();
        const auto loaded = Loader::create()->load(output);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(std::get<std::shared_ptr<SplatData>>(loaded->data)->playback_timeline->clips.size(), 1u);
    }

    TEST_F(ConverterLichtTest, AsogExportChecksMotionBetweenLegacyQuantizationSamples) {
        auto model = make_shaped_splat(2, 0);
        auto rows = std::make_shared<std::vector<TemporalSplatRow>>(2);
        auto& motion = rows->front();
        motion[0] = 2.0;
        motion[10] = 1.0; // Translation perpendicular to the rotation axis.
        motion[12] = -0.0625 * 0.002;
        motion[18] = 0.4375 * 0.002;
        motion[24] = 0.9375 * 0.002;
        rows->back() = motion;
        motion[10] = 0.25;
        model->temporal_rows = rows;
        model->temporal_time_range = TemporalSplatTimeRange{0, 4};
        const auto path = temp_dir / "crossing.asog";
        const auto strict = save_asog(*model, path, 2.0, {}, {.opacity_tolerance = 0.05});
        ASSERT_FALSE(strict);
        EXPECT_EQ(strict.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
        const std::string marker = "Gaussian 1 has the maximum sampled position error ";
        const auto offset = strict.error().message.find(marker);
        ASSERT_NE(offset, std::string::npos);
        EXPECT_FALSE(fs::exists(path));

        const auto& diagnostic = strict.error().message;
        double suggested = 0;
        const auto parsed = std::from_chars(diagnostic.data() + offset + marker.size(), diagnostic.data() + diagnostic.size(), suggested);
        ASSERT_EQ(parsed.ec, std::errc{});
        const TemporalExportOptions options{.motion_tolerance = suggested, .opacity_tolerance = 0.05};
        std::atomic<int> checked{0};
        const auto stopped = save_asog(*model, path, 2.0, {}, options, [&] { return checked.fetch_add(1) > 0; });
        ASSERT_FALSE(stopped);
        EXPECT_EQ(stopped.error().code, lfs::io::ErrorCode::CANCELLED);
        EXPECT_FALSE(fs::exists(path));
        const auto retried = save_asog(*model, path, 2.0, {}, options);
        ASSERT_TRUE(retried) << retried.error().format();
        EXPECT_TRUE(Loader::create()->load(path));
        EXPECT_DOUBLE_EQ(model->temporal_rows->front()[2], 0);
    }

    TEST_F(ConverterLichtTest, TrigsRoundTripPreservesClipGroupsAndRejectsCancelledExport) {
        const auto& dir = temp_dir;
        auto model = make_shaped_splat(4, 1);
        auto motion = std::make_shared<std::vector<TemporalSplatRow>>(4);
        (*motion)[0][0] = 1.25;
        (*motion)[0][9] = 0.125;
        (*motion)[1][0] = 0.5;
        (*motion)[2][2] = 1;
        model->deleted() = Tensor::zeros({std::size_t{4}}, Device::CPU, DataType::Bool);
        model->deleted().ptr<bool>()[3] = true;
        model->refresh_deleted_count();
        auto timeline = std::make_shared<TemporalPlaybackTimeline>();
        timeline->fps = 4;
        timeline->frames = 8;
        timeline->opacity_cutoff = 0.05;
        timeline->clips = {{0, 6, 0, 4, 0, 0, 2}, {2, 8, 4, 8, 2, 2, 0}};
        timeline->groups = {{1, 1}, {1, 0}, {1, -1}, {1, 0}};
        model->temporal_rows = motion;
        model->temporal_time_range = TemporalSplatTimeRange{0, 1.75};
        model->playback_timeline = timeline;

        const auto cancelled = save_trigsbin(*model, dir / "cancelled.trigsbin", {}, [](float, const auto&) { return false; });
        ASSERT_FALSE(cancelled);
        EXPECT_EQ(cancelled.error().code, lfs::io::ErrorCode::CANCELLED);
        EXPECT_TRUE(fs::is_empty(dir));
        EXPECT_FALSE(save_trigsbin(*model, dir / "wrong-fps.trigsbin", 8));
        EXPECT_TRUE(fs::is_empty(dir));

        const auto path = dir / "clip.trigsbin";
        const auto saved = save_trigsbin(*model, path, {});
        ASSERT_TRUE(saved) << saved.error().format();
        std::ifstream wire;
        ASSERT_TRUE(open_file_for_read(path, std::ios::binary, wire));
        std::array<std::uint64_t, 4> extents{};
        wire.seekg(16);
        ASSERT_TRUE(wire.read(reinterpret_cast<char*>(extents.data()), sizeof(extents)));
        wire.seekg(extents[0]);
        std::string manifest_bytes(extents[1], '\0');
        ASSERT_TRUE(wire.read(manifest_bytes.data(), manifest_bytes.size()));
        const auto manifest = nlohmann::json::parse(manifest_bytes);
        const auto& tensors = manifest.at("clips").at(1).at("dynamic").at("tensors");
        wire.seekg(extents[2] + tensors.at("times").at("byteOffset").get<std::uint64_t>());
        float local_time{};
        ASSERT_TRUE(wire.read(reinterpret_cast<char*>(&local_time), sizeof(local_time)));
        EXPECT_FLOAT_EQ(local_time, 0.75f);
        wire.seekg(extents[2] + tensors.at("quats").at("byteOffset").get<std::uint64_t>());
        std::array<float, 4> xyzw{};
        ASSERT_TRUE(wire.read(reinterpret_cast<char*>(xyzw.data()), sizeof(xyzw)));
        EXPECT_EQ(xyzw, (std::array{0.0f, 0.0f, 0.0f, 1.0f}));
        wire.close();
        const auto loaded = Loader::create()->load(path, {.full_detail = true});
        ASSERT_TRUE(loaded) << loaded.error().format();
        const auto& restored = *std::get<std::shared_ptr<SplatData>>(loaded->data);
        ASSERT_TRUE(restored.has_temporal_motion());
        ASSERT_TRUE(restored.playback_timeline);
        EXPECT_EQ(*restored.temporal_rows, (std::vector{(*motion)[2], (*motion)[1], (*motion)[0]}));
        EXPECT_EQ(restored.means_raw().cpu().to_vector(), (std::vector<float>{2, 0, 0, 1, 0, 0, 0, 0, 0}));
        EXPECT_EQ(restored.shN_canonical_cpu().to_vector(), std::vector<float>(27, 1.0f));
        EXPECT_EQ(restored.playback_timeline->groups.size(), 3u);
        EXPECT_EQ(restored.playback_timeline->clips.at(1).local_origin, 2);
        EXPECT_DOUBLE_EQ(restored.playback_timeline->clips.at(1).opacity(2.5), 0.15625);
        EXPECT_DOUBLE_EQ(restored.playback_timeline->opacity_cutoff, 0.05);

        TrainingParameters training;
        training.init_path = path_to_utf8(path);
        const auto init = lfs::training::loadInitialPointCloud(training, glm::vec3{0.0f});
        ASSERT_FALSE(init);
        EXPECT_NE(init.error().user_message().find("clip schedule"), std::string_view::npos);

        fs::resize_file(path, fs::file_size(path) - 1);
        EXPECT_FALSE(Loader::create()->load(path, {.full_detail = true}));
        ASSERT_TRUE(save_trigsbin(*model, path));
        const auto blend = manifest_bytes.find("weighted_opacity");
        ASSERT_NE(blend, std::string::npos);
        const auto check_bad_blend = [&](const size_t offset) {
            std::fstream invalid(path, std::ios::in | std::ios::out | std::ios::binary);
            invalid.seekp(extents[0] + offset);
            ASSERT_TRUE(invalid.write("invalid_opacity!", 16));
            invalid.close();
            const auto unsupported = Loader::create()->load(path, {.validate_only = true});
            ASSERT_FALSE(unsupported);
            EXPECT_NE(unsupported.error().message.find("compositing"), std::string::npos);
            ASSERT_TRUE(save_trigsbin(*model, path));
        };
        check_bad_blend(blend);
        const auto global_blend = manifest_bytes.rfind("weighted_opacity");
        ASSERT_GT(global_blend, blend);
        check_bad_blend(global_blend);

        model->deleted().ptr<bool>()[1] = true;
        model->refresh_deleted_count();
        ASSERT_EQ(model->apply_deleted(), 2u);
        ASSERT_TRUE(model->has_temporal_motion());
        ASSERT_TRUE(model->playback_timeline);
        ASSERT_EQ(model->playback_timeline->groups.size(), 2u);
        EXPECT_EQ(model->playback_timeline->groups[0].clip, 1);
        EXPECT_EQ(model->playback_timeline->groups[1].clip, -1);
        EXPECT_EQ(model->temporal_rows->at(0), motion->at(0));
        EXPECT_EQ(model->temporal_rows->at(1), motion->at(2));
        model->deleted() = Tensor::ones({std::size_t{2}}, Device::CPU, DataType::Bool);
        model->refresh_deleted_count();
        const auto empty_path = dir / "empty.trigsbin";
        EXPECT_FALSE(save_trigsbin(*model, empty_path));
        EXPECT_FALSE(fs::exists(empty_path));
    }

    TEST_F(ConverterLichtTest, ConvertsSingleSpltProjectToPly) {
        const auto project = temp_dir / "single-splt.licht";
        const auto output = temp_dir / "single-splt.ply";
        constexpr std::size_t kCount = 4;
        write_splt_project(project, *make_splat(kCount), 20);

        testing::internal::CaptureStdout();
        const int rc = lfs::app::run_converter(make_convert_params(project, output));
        (void)testing::internal::GetCapturedStdout();
        ASSERT_EQ(rc, 0);
        ASSERT_TRUE(fs::exists(output));

        auto loaded = load_ply(output);
        ASSERT_TRUE(loaded) << lfs::format_for_developer(loaded.error());
        EXPECT_EQ(loaded->value.size(), kCount);
        EXPECT_EQ(loaded->value.get_max_sh_degree(), 0);
    }

    TEST_F(ConverterLichtTest, ConvertsSingleCkptProjectToPly) {
        const auto project = temp_dir / "single-ckpt.licht";
        const auto output = temp_dir / "single-ckpt.ply";
        constexpr int kCount = 3;
        write_ckpt_project(project, kCount);

        testing::internal::CaptureStdout();
        const int rc = lfs::app::run_converter(make_convert_params(project, output));
        (void)testing::internal::GetCapturedStdout();
        ASSERT_EQ(rc, 0);
        ASSERT_TRUE(fs::exists(output));

        auto loaded = load_ply(output);
        ASSERT_TRUE(loaded) << lfs::format_for_developer(loaded.error());
        EXPECT_EQ(loaded->value.size(), static_cast<std::size_t>(kCount));
        EXPECT_EQ(loaded->value.get_max_sh_degree(), 0);
    }

    TEST_F(ConverterLichtTest, RejectsProjectWithNoSplatModel) {
        const auto project = temp_dir / "empty.licht";
        const auto output = temp_dir / "empty.ply";
        write_empty_project(project);

        testing::internal::CaptureStdout();
        testing::internal::CaptureStderr();
        const int rc = lfs::app::run_converter(make_convert_params(project, output));
        const auto stdout_text = testing::internal::GetCapturedStdout();
        const auto stderr_text = testing::internal::GetCapturedStderr();

        EXPECT_NE(rc, 0);
        EXPECT_NE(stderr_text.find("no visible splats"), std::string::npos);
        EXPECT_EQ(stdout_text.find("Loaded"), std::string::npos);
        EXPECT_FALSE(fs::exists(output));
    }

    TEST_F(ConverterLichtTest, ConvertsEveryModelOfMultiModelProjectWithOptions) {
        const auto project = temp_dir / "two-models.licht";
        const auto output = temp_dir / "two-models.spz";
        write_two_splt_project(project);
        auto params = make_convert_params(project, output);
        params.format = OutputFormat::SPZ;
        params.spz_version = 3;

        testing::internal::CaptureStdout();
        const int rc = lfs::app::run_converter(params);
        const auto stdout_text = testing::internal::GetCapturedStdout();

        ASSERT_EQ(rc, 0);
        EXPECT_NE(stdout_text.find("Merged 2 visible splat nodes"), std::string::npos);
        const auto loaded = load_output(output);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded->size(), 5u);
    }

    void add_external_rad(ProjectDocument& document, const Uuid& rad, const Uuid& parent,
                          const std::array<float, 16>& transform, const char* filename = "live.rad",
                          const std::uint32_t child_order = 0) {
        require_status(document.edit_references().upsert(ReferenceRecord{
            .uuid = rad,
            .key = "splat.live_rad",
            .kind = "rad",
            .locator = {.preferred = filename, .base = LocatorBase::Project},
            .fingerprint = fingerprint(9),
            .unresolved = true,
        }));
        require_status(document.edit_project().upsert_embed_decision(EmbedDecision{
            .uuid = rad,
            .node_uuid = rad,
            .payload_fourcc = "REFS",
            .decision = "external",
            .reference_uuid = rad,
            .reason = "live RAD remains external",
        }));
        require_status(document.edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = rad,
            .type = "splat",
            .name = "Live RAD",
            .parent_uuid = parent,
            .child_order = child_order,
            .local_transform = transform,
            .payload = PayloadBinding{
                .fourcc = "REFS",
                .instance_uuid = rad,
                .reference_uuid = rad,
                .source_kind = "rad",
            },
        }));
    }

    TEST_F(ConverterLichtTest, AppliesSceneVisibilityTransformsCropsAndLiveRad) {
        const auto project = temp_dir / "scene.licht";
        const auto output = temp_dir / "scene.ply";
        ASSERT_TRUE(save_rad(*make_splat(2), {.output_path = temp_dir / "live.rad"}));
        {
            auto document = make_empty_document(test_uuid(400), 100);
            const auto root = test_uuid(401);
            const auto moved = test_uuid(402);
            const auto hidden = test_uuid(403);
            const auto moved_splat = test_uuid(404);
            add_root_group(*document, root);
            add_group(*document, moved, root, 0, translation(10, 0, 0), true);
            add_group(*document, hidden, root, 1, translation(0, 0, 0), false);
            add_embedded_splat(*document, moved_splat, moved, 0, *make_splat(2), "Moved", 4,
                               translation(0, 0, 3));
            add_embedded_splat(*document, test_uuid(405), root, 2, *make_splat(3), "Raised", 5,
                               translation(0, 5, 0));
            add_embedded_splat(*document, test_uuid(406), hidden, 0, *make_splat(4), "Under hidden", 6);
            add_embedded_splat(*document, test_uuid(407), root, 3, *make_splat(6), "Hidden", 7,
                               translation(0, 0, 0), false);
            require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
                .uuid = test_uuid(408),
                .type = "cropbox",
                .name = "Crop",
                .parent_uuid = moved_splat,
                .cropbox = CropBoxRecord{.min = {-1, -1, -1}, .max = {0.5f, 1, 1}, .enabled = true},
            }));
            // External RAD participates in the merged export, with its node transform.
            const auto rad = test_uuid(409);
            add_external_rad(*document, rad, root, translation(20, 0, 0), "live.rad", 4);
            const auto saved = document->save(project, save_options(410, 200));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }

        testing::internal::CaptureStdout();
        testing::internal::CaptureStderr();
        const int rc = lfs::app::run_converter(make_convert_params(project, output));
        (void)testing::internal::GetCapturedStdout();
        const auto stderr_text = testing::internal::GetCapturedStderr();

        ASSERT_EQ(rc, 0);
        EXPECT_EQ(stderr_text.find("not applied"), std::string::npos);
        EXPECT_EQ(stderr_text.find("not exported"), std::string::npos);
        const auto loaded = load_output(output);
        ASSERT_TRUE(loaded);
        ASSERT_EQ(loaded->size(), 6u);
        EXPECT_EQ(sorted_column(*loaded, 0), (std::vector<float>{0, 1, 2, 10, 20, 21}));
        EXPECT_EQ(sorted_column(*loaded, 1), (std::vector<float>{0, 0, 0, 5, 5, 5}));
        EXPECT_EQ(sorted_column(*loaded, 2), (std::vector<float>{0, 0, 0, 0, 0, 3}));

        fs::remove(temp_dir / "live.rad");
        const auto missing_output = temp_dir / "missing-rad.ply";
        EXPECT_NE(lfs::app::run_converter(make_convert_params(project, missing_output)), 0);
        EXPECT_FALSE(fs::exists(missing_output));
    }

    TEST_F(ConverterLichtTest, AppliesCropShapesInLocalSpaceAndHonorsTheirState) {
        for (const auto shape : {"cropbox", "ellipsoid", "crop_polygon"}) {
            for (const bool inverse : {false, true}) {
                SCOPED_TRACE(std::string(shape) + (inverse ? " inverse" : " inside"));
                const auto project = temp_dir / (std::string(shape) + (inverse ? "-inverse.licht" : "-inside.licht"));
                const auto source = test_uuid(600);
                auto document = make_empty_document(test_uuid(601), 100);
                const auto root = test_uuid(605);
                add_root_group(*document, root);
                add_embedded_splat(*document, source, root, 0,
                                   *make_shaped_splat(6, 1), "Source", 2,
                                   translation(30, 4, 7));
                SceneNodeRecord crop{
                    .uuid = test_uuid(602),
                    .type = shape,
                    .name = "Crop",
                    .parent_uuid = source,
                    .local_transform = {0, 2, 0, 0, -1.1f, 0, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1},
                    .visible = false,
                };
                if (crop.type == "cropbox")
                    crop.cropbox = CropBoxRecord{.min = {-1.1f, -1, -1}, .max = {1.1f, 1, 1}, .inverse = inverse, .enabled = true};
                else if (crop.type == "ellipsoid")
                    crop.ellipsoid = EllipsoidRecord{.radii = {1.1f, 1, 1}, .inverse = inverse, .enabled = true};
                else
                    crop.crop_polygon = CropPolygonRecord{.vertices = {{-1.1f, -1}, {1.1f, -1}, {1.1f, 1}, {-1.1f, 1}}, .half_depth = 1, .inverse = inverse};
                require_status(document->edit_scene_graph().upsert_node(crop));
                const auto saved = document->save(project, save_options(603, 200));
                ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
                document.reset();
                const auto result = load_project_splats(project);
                ASSERT_TRUE(result) << lfs::format_for_developer(result.error());
                EXPECT_EQ(result->splats->get_max_sh_degree(), 1);
                EXPECT_EQ(sorted_column(*result->splats, 0),
                          inverse ? (std::vector<float>{30, 34, 35}) : (std::vector<float>{31, 32, 33}));

                auto disabled = ProjectDocument::open(project);
                ASSERT_TRUE(disabled);
                if (crop.cropbox)
                    crop.cropbox->enabled = false;
                else if (crop.ellipsoid)
                    crop.ellipsoid->enabled = false;
                else
                    crop.crop_polygon->enabled = false;
                require_status(disabled->edit_scene_graph().upsert_node(crop));
                ASSERT_TRUE(disabled->save(project, save_options(604, 300)));
                const auto whole = load_project_splats(project);
                ASSERT_TRUE(whole) << lfs::format_for_developer(whole.error());
                EXPECT_EQ(whole->splats->size(), 6u);
            }
        }
    }

    TEST_F(ConverterLichtTest, ComposesCropMasksWithoutAffectingOtherSources) {
        const auto project = temp_dir / "combined-crops.licht";
        auto document = make_empty_document(test_uuid(620), 100);
        const auto root = test_uuid(621), source = test_uuid(622);
        add_root_group(*document, root);
        add_embedded_splat(*document, source, root, 0, *make_shaped_splat(6, 0), "Cropped", 1);
        add_embedded_splat(*document, test_uuid(623), root, 1, *make_shaped_splat(2, 0), "Uncropped", 2, translation(20, 0, 0));
        require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = test_uuid(624),
            .type = "cropbox",
            .name = "Keep range",
            .parent_uuid = source,
            .cropbox = CropBoxRecord{.min = {0.5f, -1, -1}, .max = {3.5f, 1, 1}, .enabled = true},
        }));
        require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = test_uuid(625),
            .type = "ellipsoid",
            .name = "Remove centre",
            .parent_uuid = source,
            .child_order = 1,
            .local_transform = translation(2, 0, 0),
            .ellipsoid = EllipsoidRecord{.radii = {0.5f, 1, 1}, .inverse = true, .enabled = true},
        }));
        require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = test_uuid(626),
            .type = "cropbox",
            .name = "Disabled",
            .parent_uuid = source,
            .child_order = 2,
            .local_transform = translation(100, 0, 0),
            .cropbox = CropBoxRecord{.enabled = false},
        }));
        const auto saved = document->save(project, save_options(627, 200));
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        auto result = load_project_splats(project);
        ASSERT_TRUE(result) << lfs::format_for_developer(result.error());
        EXPECT_EQ(sorted_column(*result->splats, 0), (std::vector<float>{1, 3, 20, 21}));

        auto crop = document->edit_scene_graph().find(test_uuid(624));
        ASSERT_TRUE(crop && *crop);
        (**crop).local_transform = translation(100, 0, 0);
        require_status(document->edit_scene_graph().upsert_node(**crop));
        ASSERT_TRUE(document->save(project, save_options(628, 300)));
        result = load_project_splats(project);
        ASSERT_TRUE(result) << lfs::format_for_developer(result.error());
        EXPECT_EQ(sorted_column(*result->splats, 0), (std::vector<float>{20, 21}));

        (**crop).local_transform = translation(0, 0, 0);
        (**crop).local_transform[0] = 0;
        require_status(document->edit_scene_graph().upsert_node(**crop));
        ASSERT_TRUE(document->save(project, save_options(629, 400)));
        EXPECT_FALSE(load_project_splats(project));
        const auto canceled = load_project_splats(project, false, [] { return true; });
        ASSERT_FALSE(canceled);
        EXPECT_EQ(canceled.error().code(), lfs::ErrorCode::Cancelled);
    }

    TEST_F(ConverterLichtTest, ConvertsRadHierarchyToFullDetailLeaves) {
        auto model = make_shaped_splat(3, 0);
        model->lod_tree = std::make_unique<SplatLodTree>();
        model->lod_tree->child_count = {2, 0, 0};
        model->lod_tree->child_start = {1, 0, 0};
        model->lod_tree->lod_level = {1, 0, 0};
        model->lod_tree->centers = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
        model->lod_tree->sizes = {4, 1, 1};
        const auto input = temp_dir / "tree.rad";
        ASSERT_TRUE(save_rad(*model, {.output_path = input}));
        const auto output = temp_dir / "leaves.ply";
        ASSERT_EQ(lfs::app::run_converter(make_convert_params(input, output)), 0);
        const auto loaded = load_output(output);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded->size(), 2u);
        const auto x = sorted_column(*loaded, 0);
        ASSERT_EQ(x.size(), 2u);
        EXPECT_NEAR(x[0], 1.0f, 0.01f);
        EXPECT_NEAR(x[1], 2.0f, 0.01f);

        const auto project = temp_dir / "tree.licht";
        auto document = make_empty_document(test_uuid(640), 100);
        const auto root = test_uuid(641), rad = test_uuid(642);
        add_root_group(*document, root);
        add_external_rad(*document, rad, root, translation(0, 0, 0), "tree.rad");
        ASSERT_TRUE(document->save(project, save_options(643, 200)));
        const auto flat = load_project_splats(project);
        ASSERT_TRUE(flat);
        EXPECT_EQ(flat->splats->size(), 2u);
        const auto tree = load_project_splats(project, true);
        ASSERT_TRUE(tree);
        ASSERT_TRUE(tree->splats->lod_tree);
        EXPECT_TRUE(tree->splats->lod_tree->has_tree());
        EXPECT_EQ(tree->splats->size(), 3u);
        // Cancellation requested after the source boundary must stay a Result,
        // rather than escaping the RAD loader as LoadCancelledError.
        int cancel_checks = 0;
        const auto canceled = load_project_splats(project, false, [&] { return ++cancel_checks > 1; });
        ASSERT_FALSE(canceled);
        EXPECT_EQ(canceled.error().code(), lfs::ErrorCode::Cancelled);
        require_status(document->edit_scene_graph().upsert_node(SceneNodeRecord{
            .uuid = test_uuid(644),
            .type = "cropbox",
            .name = "One leaf and its parent",
            .parent_uuid = rad,
            .cropbox = CropBoxRecord{.min = {-0.5f, -1, -1}, .max = {1.5f, 1, 1}, .enabled = true},
        }));
        ASSERT_TRUE(document->save(project, save_options(645, 300)));
        const auto cropped = load_project_splats(project, true);
        ASSERT_TRUE(cropped);
        EXPECT_EQ(cropped->splats->size(), 1u);
        EXPECT_FALSE(cropped->splats->lod_tree && cropped->splats->lod_tree->has_tree());
    }

    TEST_F(ConverterLichtTest, RemovesNoiseInfillFromEachSourceBeforeMerging) {
        const auto project = temp_dir / "noise.licht";
        const auto output = temp_dir / "noise.ply";
        auto noisy = make_shaped_splat(4, 0, kHiddenOpacity);
        noisy->set_frozen_ranges({{.start = 0, .count = 2}});
        ASSERT_EQ(noise_infill_rows(*noisy), 2u);
        {
            auto document = make_empty_document(test_uuid(500), 100);
            const auto root = test_uuid(501);
            add_root_group(*document, root);
            add_embedded_splat(*document, test_uuid(502), root, 0, *make_splat(3), "Clean", 8);
            add_embedded_splat(*document, test_uuid(503), root, 1, *noisy, "Noisy", 9);
            const auto saved = document->save(project, save_options(510, 200));
            ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        }

        testing::internal::CaptureStdout();
        const int rc = lfs::app::run_converter(make_convert_params(project, output));
        (void)testing::internal::GetCapturedStdout();

        ASSERT_EQ(rc, 0);
        const auto loaded = load_output(output);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded->size(), 5u);
        EXPECT_EQ(sorted_column(*loaded, 0), (std::vector<float>{0, 1, 2, 2, 3}));
    }

    TEST_F(ConverterLichtTest, UsesPublishedShDegreeAndRejectsInvalidPublication) {
        const auto published = temp_dir / "published.licht";
        const auto output = temp_dir / "published.ply";
        using Json = JsonChapterDom::Json;
        write_published_project(published, Json{{"count", 3}, {"sh_degree", 0}});

        testing::internal::CaptureStdout();
        ASSERT_EQ(lfs::app::run_converter(make_convert_params(published, output)), 0);
        (void)testing::internal::GetCapturedStdout();
        const auto loaded = load_output(output);
        ASSERT_TRUE(loaded);
        EXPECT_EQ(loaded->size(), 3u);
        EXPECT_EQ(loaded->get_max_sh_degree(), 0);

        for (const auto& [name, publication] : {
                 std::pair{"text-degree", Json{{"count", 3}, {"sh_degree", "1"}}},
                 std::pair{"wrong-count", Json{{"count", 4}, {"sh_degree", 0}}},
             }) {
            const auto invalid = temp_dir / (std::string(name) + ".licht");
            const auto rejected = temp_dir / (std::string(name) + ".ply");
            write_published_project(invalid, publication);
            testing::internal::CaptureStdout();
            testing::internal::CaptureStderr();
            const int rc = lfs::app::run_converter(make_convert_params(invalid, rejected));
            (void)testing::internal::GetCapturedStdout();
            const auto stderr_text = testing::internal::GetCapturedStderr();
            EXPECT_NE(rc, 0) << name;
            EXPECT_NE(stderr_text.find("published splat metadata"), std::string::npos) << name;
            EXPECT_FALSE(fs::exists(rejected)) << name;
        }
    }

    TEST_F(ConverterLichtTest, DirectoryScanFindsLichtProjects) {
        const auto input_dir = temp_dir / "input";
        const auto output_dir = temp_dir / "output";
        fs::create_directories(input_dir);
        fs::create_directories(output_dir);
        constexpr std::size_t kCount = 2;
        write_splt_project(input_dir / "scene.licht", *make_splat(kCount), 40);

        testing::internal::CaptureStdout();
        const int rc = lfs::app::run_converter(make_convert_params(input_dir, output_dir));
        (void)testing::internal::GetCapturedStdout();
        ASSERT_EQ(rc, 0);

        const auto output = output_dir / "scene_converted.ply";
        ASSERT_TRUE(fs::exists(output));
        auto loaded = load_ply(output);
        ASSERT_TRUE(loaded) << lfs::format_for_developer(loaded.error());
        EXPECT_EQ(loaded->value.size(), kCount);
    }

    TEST_F(ConverterLichtTest, OverwritePromptPreservesUnicodeFilename) {
        const auto project = temp_dir / "input.licht";
        const auto output = temp_dir / lfs::core::utf8_to_path("出力_é.ply");
        write_empty_project(project);
        {
            std::ofstream existing(output, std::ios::binary);
            ASSERT_TRUE(existing.is_open());
        }

        auto params = make_convert_params(project, output);
        params.overwrite = false;
        int rc = 1;
        std::string stdout_text;
        {
            std::istringstream input("n\n");
            const ScopedInputBuffer redirect_input(input.rdbuf());
            testing::internal::CaptureStdout();
            rc = lfs::app::run_converter(params);
            stdout_text = testing::internal::GetCapturedStdout();
        }

        EXPECT_EQ(rc, 0);
        EXPECT_NE(stdout_text.find(lfs::core::path_to_utf8(output.filename())),
                  std::string::npos);
        EXPECT_NE(stdout_text.find("1 skipped"), std::string::npos);
    }

    TEST_F(ConverterLichtTest, TrigsbinRejectsAliasedOomBombAndCorruptInputs) {
        auto model = make_splat(4);
        model->temporal_time_range = TemporalSplatTimeRange{0.0, 1.0};
        auto rows = std::make_shared<std::vector<TemporalSplatRow>>(4);
        for (auto& r : *rows)
            r[2] = 1.0;
        model->temporal_rows = rows;
        const auto good = temp_dir / "good.trigsbin";
        ASSERT_TRUE(save_trigsbin(*model, good, 2.0));

        // 1. Bad magic rejected
        const auto bad_magic = temp_dir / "bad_magic.trigsbin";
        {
            std::ofstream out(bad_magic, std::ios::binary);
            const std::string garbage(128, 'X');
            out.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
        }
        auto loader = Loader::create();
        EXPECT_FALSE(loader->load(bad_magic));

        // 2. Truncated file rejected
        std::string raw;
        {
            std::ifstream in(good, std::ios::binary);
            raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        ASSERT_GT(raw.size(), 64u);
        const auto truncated = temp_dir / "truncated.trigsbin";
        {
            std::ofstream out(truncated, std::ios::binary);
            out.write(raw.data(), static_cast<std::streamsize>(raw.size() - 4));
        }
        EXPECT_FALSE(loader->load(truncated));

        // 3. Pathological aliasing bomb (>64 MiB logical expansion from tiny payload) rejected
        const uint64_t payload_bytes = 64 * 1024; // 64 KiB payload
        const size_t n = 4096;                    // 4096 * 4 * 4 = 64 KiB max per tensor
        const auto desc = [&](std::vector<size_t> shape, size_t bytes) {
            return nlohmann::json{{"dtype", "float32"}, {"shape", shape}, {"byteOffset", 0}, {"byteLength", bytes}};
        };
        nlohmann::json group{
            {"count", n},
            {"shCoeffCount", 0},
            {"tensors", {{"means", desc({n, 3}, n * 12)}, {"scales", desc({n, 3}, n * 12)}, {"quats", desc({n, 4}, n * 16)}, {"opacities", desc({n}, n * 4)}, {"sh0", desc({n, 1, 3}, n * 12)}}},
        };
        // 400 clips aliasing the same 64 KiB payload -> ~91 MiB attribute expansion (> 64 MiB cap)
        nlohmann::json clips = nlohmann::json::array();
        for (int c = 0; c < 400; ++c) {
            clips.push_back({
                {"id", "c" + std::to_string(c)},
                {"global", {{"frameStart", 0}, {"activeFrameStart", 0}, {"activeFrameEndExclusive", 2}, {"coreFrameStart", 0}, {"coreFrameEndExclusive", 2}}},
                {"local", {{"frameStart", 0}}},
                {"render", {{"fadeInFrames", 0}, {"fadeOutFrames", 0}}},
                {"static", group},
                {"dynamic", {{"count", 0}, {"shCoeffCount", 0}, {"tensors", nlohmann::json::object()}}},
            });
        }
        nlohmann::json bomb_manifest{
            {"format", "trigs.runtime"},
            {"version", 1},
            {"timeline", {{"frameRate", 2.0}, {"totalFrames", 2}}},
            {"semantics", {{"quaternionOrder", "xyzw"}, {"shChannelOrder", "rgb"}, {"scaleValueDomain", "log"}, {"opacityValueDomain", "logit"}, {"dynamicMotionModel", "trigs.se3_bezier_v1"}}},
            {"clips", std::move(clips)},
        };
        const auto manifest_str = bomb_manifest.dump();
        const uint64_t payload_offset = (64 + manifest_str.size() + 63) & ~uint64_t{63};
        const animated::Header hdr{{'T', 'R', 'I', 'G', 'S', 'B', 'I', 'N'}, 1, 64, 64, manifest_str.size(), payload_offset, payload_bytes, 64, 0};
        const auto bomb_path = temp_dir / "alias_bomb.trigsbin";
        {
            std::ofstream out(bomb_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(manifest_str.data(), static_cast<std::streamsize>(manifest_str.size()));
            const std::string pad(payload_offset - sizeof(hdr) - manifest_str.size(), '\0');
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            const std::vector<char> zeros(payload_bytes, 0);
            out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        }
        const auto bomb_res = loader->load(bomb_path);
        ASSERT_FALSE(bomb_res);
        EXPECT_NE(bomb_res.error().message.find("aliasing"), std::string::npos);

        // 4. Non-finite float16 attribute rejected
        const auto fp16_desc = [&](std::vector<size_t> shape, size_t bytes) {
            return nlohmann::json{{"dtype", "float16"}, {"shape", shape}, {"byteOffset", 0}, {"byteLength", bytes}};
        };
        nlohmann::json nan_manifest{
            {"format", "trigs.runtime"},
            {"version", 1},
            {"timeline", {{"frameRate", 2.0}, {"totalFrames", 2}}},
            {"semantics", {{"quaternionOrder", "xyzw"}, {"shChannelOrder", "rgb"}, {"scaleValueDomain", "log"}, {"opacityValueDomain", "logit"}, {"dynamicMotionModel", "trigs.se3_bezier_v1"}}},
            {"clips", nlohmann::json::array({{
                          {"id", "c0"},
                          {"global", {{"frameStart", 0}, {"activeFrameStart", 0}, {"activeFrameEndExclusive", 2}, {"coreFrameStart", 0}, {"coreFrameEndExclusive", 2}}},
                          {"local", {{"frameStart", 0}}},
                          {"render", {{"fadeInFrames", 0}, {"fadeOutFrames", 0}}},
                          {"static", {{"count", 1}, {"shCoeffCount", 0}, {"tensors", {{"means", fp16_desc({1, 3}, 6)}, {"scales", fp16_desc({1, 3}, 6)}, {"quats", fp16_desc({1, 4}, 8)}, {"opacities", fp16_desc({1}, 2)}, {"sh0", fp16_desc({1, 1, 3}, 6)}}}}},
                          {"dynamic", {{"count", 0}, {"shCoeffCount", 0}, {"tensors", nlohmann::json::object()}}},
                      }})},
        };
        const auto nan_str = nan_manifest.dump();
        const uint64_t nan_payload_offset = (64 + nan_str.size() + 63) & ~uint64_t{63};
        const animated::Header nan_hdr{{'T', 'R', 'I', 'G', 'S', 'B', 'I', 'N'}, 1, 64, 64, nan_str.size(), nan_payload_offset, 16, 64, 0};
        const auto nan_path = temp_dir / "fp16_nan.trigsbin";
        {
            std::ofstream out(nan_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(&nan_hdr), sizeof(nan_hdr));
            out.write(nan_str.data(), static_cast<std::streamsize>(nan_str.size()));
            const std::string pad(nan_payload_offset - sizeof(nan_hdr) - nan_str.size(), '\0');
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            const std::array<uint16_t, 8> nan_payload{0x7e00, 0x7e00, 0x7e00, 0x7e00, 0, 0, 0, 0};
            out.write(reinterpret_cast<const char*>(nan_payload.data()), sizeof(nan_payload));
        }
        const auto nan_res = loader->load(nan_path);
        ASSERT_FALSE(nan_res);
        EXPECT_NE(nan_res.error().message.find("Non-finite"), std::string::npos);
    }

} // namespace
