/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "colmap_export.hpp"
#include "licht_test_support.hpp"
#include "operator_mask.hpp"
#include "preview.hpp"
#include "recording_calibration.hpp"
#include "recording_metadata.hpp"
#include "slam/capture_mask.hpp"
#include "slam/capture_ops.hpp"
#include "slam/capture_source.hpp"
#include "slam/session.hpp"

#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <cuda_runtime.h>
#include <io/video/video_encoder.hpp>
#include <preprocessing/preprocess.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <vector>

namespace {

    using namespace lfs::slam;

    TEST(CaptureMaskSlamTest, CaptureReviewedJobRejectsExcludedSeedAndCleansFailedWork) {
        const lfs::test::licht::TemporaryDirectory output("lfs-capture-reviewed-job");
        const auto images = output.path / "images";
        const auto cache = output.path / "cache";
        lfs::core::native_fs::create_directories(images);
        const std::vector<uint8_t> rgb(32 * 32 * 3, 127);
        ASSERT_TRUE(lfs::core::save_png(images / "00000.png", rgb.data(), 32, 32, 3, 8, 1));
        ASSERT_TRUE(lfs::core::save_png(images / "00001.png", rgb.data(), 32, 32, 3, 8, 1));
        const auto source = CaptureSource::open(images);
        ASSERT_EQ(source->frameCount(0), 2u);
        lfs::io::CaptureRange range;
        range.in_time = source->frameTime(0, 1);
        range.out_time = range.in_time;
        CaptureMaskRangeRequest request;
        request.cache_dir = cache;
        request.reviewed_border_offset = 2;
        EXPECT_THROW((void)source->maskRange(range, request), std::invalid_argument);
        request.seed_mask = lfs::core::Tensor::ones({1, 1, 8, 8}, lfs::core::Device::CPU);
        {
            const auto job = source->maskRange(range, request);
            job->wait();
            EXPECT_NE(job->status().error.find("outside the selected capture range"), std::string::npos);
        }
        EXPECT_FALSE(lfs::core::native_fs::exists(cache));

        request.seed_source_frame = 1;
        request.weights = output.path / "missing-weights.safetensors";
        {
            const auto job = source->maskRange(range, request);
            job->wait();
            EXPECT_FALSE(job->status().error.empty());
            EXPECT_TRUE(lfs::core::native_fs::exists(cache));
        }
        EXPECT_TRUE(std::filesystem::is_empty(cache));
    }

    TEST(CaptureMaskSlamTest, SplitInsvPreviewUsesV3CropAndRejectsUnsupportedMappings) {
        for (const bool x2 : {true, false}) {
            const uint32_t sensor = x2 ? 3040u : 5952u;
            const uint32_t window = x2 ? 2880u : 5760u;
            auto insv = std::make_shared<InsvMetadata>();
            auto& maker = insv->maker.emplace();
            maker.camera_type = x2 ? "Insta360 ONE X2" : "Insta360 X3";
            maker.window_crop_info = {{1, {sensor}}, {2, {sensor}}, {3, {window}}, {4, {window}}};
            auto& profile = maker.calibration_profiles.emplace_back();
            profile.protobuf_field = 54;

            RecordingMetadata metadata;
            metadata.insta360 = insv;
            auto& tracks = metadata.report["video_tracks"] = nlohmann::json::array();
            for (int i = 0; i < 2; ++i) {
                auto& lens = profile.lenses.emplace_back();
                lens.width = 2 * sensor;
                lens.height = sensor;
                lens.lens_type = x2 ? 41 : 71;
                lens.roll = x2 ? (i == 0 ? 180.0 : 0.0) : 90.0;
                lens.xi = 2.0;
                lens.fx = lens.fy = 0.8 * window;
                lens.cx = i * sensor + sensor * 0.5 + 0.01 * window;
                lens.cy = sensor * 0.5 - 0.02 * window;
                lens.p1 = 0.01;
                lens.p2 = -0.02;
                tracks.push_back({{"stream_index", 0}, {"width", 2880}, {"height", 2880}, {"source_path", i == 0 ? "primary.insv" : "secondary.insv"}});
            }
            const auto optical = recordingPreviewCalibration(metadata);
            ASSERT_TRUE(optical);
            const auto first = (*optical)[0].project({0.0f, 0.0f, -1.0f});
            const auto second = (*optical)[1].project({0.0f, 0.0f, 1.0f});
            EXPECT_NEAR(first[0], 0.51, 1e-6);
            EXPECT_NEAR(first[1], 0.48, 1e-6);
            EXPECT_EQ(first, second);
            EXPECT_DOUBLE_EQ((*optical)[0].distortion[5], -0.02);
            EXPECT_DOUBLE_EQ((*optical)[0].distortion[6], 0.01);

            tracks[1]["display_rotation"] = 90;
            EXPECT_FALSE(recordingPreviewCalibration(metadata));
            tracks[1].erase("display_rotation");
            tracks[1]["source_path"] = "primary.insv";
            EXPECT_FALSE(recordingPreviewCalibration(metadata));
            tracks[1]["source_path"] = "secondary.insv";
            profile.lenses[0].fx = 2.0 * window;
            EXPECT_FALSE(recordingPreviewCalibration(metadata));
        }
    }

    TEST(CaptureMaskSlamTest, PanoramaIntrinsicsUseTheCenteredRecordingWindow) {
        auto insv = std::make_shared<InsvMetadata>();
        auto& maker = insv->maker.emplace();
        maker.camera_type = "Insta360 X6";
        maker.window_crop_info = {{1, {1000}}, {2, {1000}}, {3, {800}}, {4, {800}}, {5, {0}}, {6, {0}}};
        auto& profile = maker.calibration_profiles.emplace_back();
        profile.protobuf_field = 111;
        for (int i = 0; i < 2; ++i) {
            auto& lens = profile.lenses.emplace_back();
            lens.width = 2000;
            lens.height = 1000;
            lens.lens_type = 193;
            lens.xi = 2.4;
            lens.fx = lens.fy = 720;
            lens.cx = 540 + i * 1000;
            lens.cy = 460;
            lens.distortion_v6.emplace();
        }
        RecordingMetadata metadata;
        metadata.insta360 = insv;
        metadata.report["video_tracks"] = {{{"stream_index", 0}}, {{"stream_index", 1}}};

        const auto calibrated = recordingPreviewCalibration(metadata);
        ASSERT_TRUE(calibrated);
        for (const auto& lens : *calibrated) {
            EXPECT_DOUBLE_EQ(lens.cx, 0.55);
            EXPECT_DOUBLE_EQ(lens.cy, 0.45);
            EXPECT_DOUBLE_EQ(lens.fx, 0.9);
        }
        maker.window_crop_info[5] = {1};
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
    }

    TEST(CaptureMaskSlamTest, OsmoPreviewUsesTheEmbeddedRearAndFrontLensProfiles) {
        RecordingMetadata metadata;
        metadata.detected_vendor = CameraVendor::DJI;
        metadata.report["product"] = "Osmo 360";
        metadata.report["video_tracks"] = {
            {{"stream_index", 0}, {"width", 3840}, {"height", 3840}},
            {{"stream_index", 1}, {"width", 3840}, {"height", 3840}},
        };
        auto& recording = metadata.dji_osmo.emplace_back();
        recording.metadata_stream_index = 4;
        constexpr double tilt = 2.0 * std::numbers::pi_v<double> / 180.0;
        const auto sx = static_cast<float>(std::sin(tilt / 2));
        const auto cx = static_cast<float>(std::cos(tilt / 2));
        constexpr float sz = 0.1f;
        const float cz = std::sqrt(1.0f - sz * sz);
        for (const bool master : {true, false}) {
            auto& profile = recording.dewarp_profiles.emplace_back();
            profile.schema_slot = master ? 1 : 2;
            profile.kind = master ? "native_refine_master" : "native_refine_slave";
            profile.width = profile.height = 3840;
            profile.fx = profile.fy = 1000;
            profile.cx = master ? 1900 : 1920;
            profile.cy = 1920;
            profile.lens_model = 8;
            profile.has_intrinsics = true;
            std::fill_n(profile.distortion_present.begin(), 5, true);
            profile.tangent_coeff = {0, 0};
            // q_master = Rx(tilt) * Ry(pi) * q_slave.
            profile.cam_extri_q = master ? osmo::Quaternion{.w = -sx * sz, .x = cx * sz, .y = cx * cz, .z = sx * cz, .present = true}
                                         : osmo::Quaternion{.w = cz, .z = sz, .present = true};
        }

        const auto calibrated = recordingPreviewCalibration(metadata);
        ASSERT_TRUE(calibrated);
        const auto rear = (*calibrated)[0].project({0, 0, -1});
        const auto front = (*calibrated)[1].project({0, 0, 1});
        EXPECT_FLOAT_EQ(rear[0], 1920.5f / 3840);
        EXPECT_FLOAT_EQ(front[0], 1900.5f / 3840);
        EXPECT_FLOAT_EQ(front[1], static_cast<float>((1920.5 - 1000 * tilt) / 3840));

        auto narrow_raster = (*calibrated)[0];
        auto lens = *narrow_raster.theta_calibration;
        lens.camera_matrix(0, 0) = 1500;
        narrow_raster.theta_calibration = std::make_shared<const lfs::slam::rig::LensCalibration>(lens);
        const auto center = narrow_raster.project({0, 0, -1});
        EXPECT_FLOAT_EQ(center[0], rear[0]);
        // This ray is inside theta_max but projects beyond the left raster edge.
        const auto outside = narrow_raster.project({-1, 0, 0});
        EXPECT_TRUE(std::isnan(outside[0]));
        EXPECT_TRUE(std::isnan(outside[1]));

        metadata.report["product"] = "Osmo 360 II";
        const auto calibrated_v2 = recordingPreviewCalibration(metadata);
        ASSERT_TRUE(calibrated_v2);
        const auto rear_v2 = (*calibrated_v2)[0].project({0, 0, -1});
        const auto front_v2 = (*calibrated_v2)[1].project({0, 0, 1});
        EXPECT_FLOAT_EQ(rear_v2[0], 1900.5f / 3840);
        EXPECT_FLOAT_EQ(front_v2[0], 1920.5f / 3840);

        metadata.report["product"] = "Osmo Action 5 Pro";
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
        metadata.report["product"] = "Osmo 360";
        metadata.report["video_tracks"][0]["width"] = 1920;
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
        metadata.report["video_tracks"][0]["width"] = 3840;

        const auto tracks = metadata.report["video_tracks"];
        metadata.report["video_tracks"] = "invalid";
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
        EXPECT_FALSE(recordingPreviewInfo(metadata).calibration);
        metadata.report["video_tracks"] = tracks;
        metadata.report["video_tracks"][0].erase("stream_index");
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
        metadata.report["video_tracks"] = tracks;
        metadata.report["video_tracks"][1]["height"] = "3840";
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
        EXPECT_FALSE(recordingPreviewInfo(metadata).calibration);
        metadata.report["video_tracks"] = tracks;
        ASSERT_TRUE(recordingPreviewInfo(metadata).calibration);

        auto& master = recording.dewarp_profiles.front();
        master.k1 = -0.15f; // Monotonic radial domain ends before the seam.
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
        master.k1 = 0;
        master.cam_extri_q = {};
        EXPECT_FALSE(recordingPreviewCalibration(metadata));
    }

    TEST(CaptureMaskSlamTest, UnifiedMaskRejectsEveryMaskedPixelAndComposesNativeMask) {
        constexpr int kSize = 100;
        CaptureMaskSpec spec;
        spec.enable_lens_circle = true;
        spec.lens_circle_radius_fraction = 0.455;
        spec.enable_rim_occluder = false;

        // Static mask on lens 0 blocks top-left quadrant inside circle (x in [25..45], y in [25..45])
        auto static_t = lfs::core::Tensor::full({kSize, kSize}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto* sp = static_t.ptr<uint8_t>();
        for (int y = 25; y <= 45; ++y)
            for (int x = 25; x <= 45; ++x)
                sp[y * kSize + x] = 0;
        spec.static_lens_valid_mask[0] = std::move(static_t);

        // Per-frame mask on lens 0, frame 3 blocks [55..75] x [55..75]
        auto frame_t = lfs::core::Tensor::full({kSize, kSize}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto* fp = frame_t.ptr<uint8_t>();
        for (int y = 55; y <= 75; ++y)
            for (int x = 55; x <= 75; ++x)
                fp[y * kSize + x] = 0;
        spec.frame_valid_masks[0][3] = {std::move(frame_t)};

        EXPECT_TRUE(spec.hasExternalMasks());

        // Built-in fisheye circle mask
        const auto circle = buildFisheyeCircleMask(kSize, kSize, 50.0, 50.0, 0.455);
        ASSERT_TRUE(circle.is_valid());
        const auto* cp = circle.ptr<uint8_t>();

        // 0 keypoints inside static mask, per-frame mask, or outside circle may pass isPixelValid.
        int rejected = 0;
        int accepted_inside_mask = 0;
        int accepted_valid = 0;
        for (int y = 0; y < kSize; ++y) {
            for (int x = 0; x < kSize; ++x) {
                const double u = (x + 0.5) / double(kSize);
                const double v = (y + 0.5) / double(kSize);
                const bool ok = spec.isPixelValid(0, 3, u, v, cp, kSize, kSize, 0);
                const bool in_static = (x >= 25 && x <= 45 && y >= 25 && y <= 45);
                const bool in_frame = (x >= 55 && x <= 75 && y >= 55 && y <= 75);
                const bool in_circle = (cp[y * kSize + x] != 0);
                const bool should_be_masked = in_static || in_frame || !in_circle;
                if (ok) {
                    ++accepted_valid;
                    if (should_be_masked)
                        ++accepted_inside_mask;
                } else {
                    ++rejected;
                }
            }
        }
        EXPECT_GT(rejected, 0);
        EXPECT_GT(accepted_valid, 0);
        EXPECT_EQ(accepted_inside_mask, 0);

        // On frame 4 (no per-frame mask), [65, 65] should be valid while static [35, 35] stays rejected
        EXPECT_FALSE(spec.isPixelValid(0, 4, 0.355, 0.355, cp, kSize, kSize, 0));
        EXPECT_TRUE(spec.isPixelValid(0, 4, 0.655, 0.655, cp, kSize, kSize, 0));

        // Compose native 200x200 mask for export and verify exact 0/255 values
        const auto base_native = buildFisheyeCircleMask(200, 200, 100.0, 100.0, 0.455);
        const auto unified = spec.composeNativeValidMask(0, 3, 200, 200, base_native);
        ASSERT_TRUE(unified.is_valid());
        ASSERT_EQ(unified.shape()[0], 200u);
        ASSERT_EQ(unified.shape()[1], 200u);
        const auto* up = unified.ptr<uint8_t>();
        EXPECT_EQ(up[70 * 200 + 70], 0u);   // inside static mask
        EXPECT_EQ(up[130 * 200 + 130], 0u); // inside frame 3 mask
        EXPECT_EQ(up[2 * 200 + 2], 0u);     // outside fisheye circle
        EXPECT_EQ(up[100 * 200 + 100], 255u);

        // An existing non-image file exercises decode failure rather than a missing file.
        const std::filesystem::path invalid_mask(__FILE__);
        ASSERT_TRUE(std::filesystem::is_regular_file(invalid_mask));
        spec.frame_mask_paths[0][3] = invalid_mask;
        const auto fallback = spec.composeNativeValidMask(0, 3, 200, 200, base_native);
        ASSERT_TRUE(fallback.is_valid());
        ASSERT_EQ(fallback.shape(), unified.shape());
        EXPECT_TRUE(std::equal(up, up + 200 * 200, fallback.ptr<uint8_t>()));
    }

    TEST(CaptureMaskSlamTest, EditedFrameCanRestoreStaticPaintWithoutRestoringBaseMask) {
        CaptureMaskSpec spec;
        const auto all_valid = lfs::core::Tensor::full({2, 2}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto static_mask = all_valid.clone();
        static_mask.ptr<uint8_t>()[0] = 0;
        spec.static_lens_valid_mask[0] = std::move(static_mask);
        spec.frame_valid_masks[0][3] = {all_valid, true, true};
        auto base = all_valid.clone();
        base.ptr<uint8_t>()[1] = 0;

        EXPECT_TRUE(spec.isPixelValid(0, 3, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(0, 4, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(0, 3, 0.75, 0.25, base.ptr<uint8_t>(), 2, 2));
        EXPECT_EQ(spec.composeLowresValidMask(0, 3, 2, 2, {255, 0, 255, 255}),
                  (std::vector<uint8_t>{255, 0, 255, 255}));
        const auto native = spec.composeNativeValidMask(0, 3, 2, 2, base);
        EXPECT_EQ(native.ptr<uint8_t>()[0], 255);
        EXPECT_EQ(native.ptr<uint8_t>()[1], 0);
    }

    TEST(CaptureMaskSlamTest, ClipPaintIsScopedToTheLensAndFrameSpan) {
        CaptureMaskSpec spec;
        auto paint = lfs::core::Tensor::full({2, 2}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        paint.ptr<uint8_t>()[0] = 0;
        spec.clip_masks.push_back({1, 10, 20, paint});

        EXPECT_TRUE(spec.hasExternalMasksForLens(1));
        EXPECT_FALSE(spec.hasExternalMasksForLens(0));
        EXPECT_TRUE(spec.isPixelValid(1, 9, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(1, 10, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(1, 19, 0.25, 0.25));
        EXPECT_TRUE(spec.isPixelValid(1, 20, 0.25, 0.25));
        EXPECT_EQ(spec.composeLowresValidMask(1, 10, 2, 2, {}), (std::vector<uint8_t>{0, 255, 255, 255}));
        const auto native = spec.composeNativeValidMask(1, 10, 2, 2, {});
        ASSERT_TRUE(native.is_valid());
        EXPECT_EQ(native.ptr<uint8_t>()[0], 0);
        EXPECT_FALSE(spec.composeNativeValidMask(1, 20, 2, 2, {}).is_valid());
    }

    CaptureMaskSpec::AutomaticMask automaticMask(const uint64_t frame, const int x0, const int x1) {
        constexpr int side = CaptureMaskSpec::kAutomaticSide;
        CaptureMaskSpec::AutomaticMask mask{frame, std::vector<uint64_t>(CaptureMaskSpec::kAutomaticWords)};
        for (int y = 0; y < side; ++y)
            for (int x = x0; x < x1; ++x)
                mask.masked[size_t(y * side + x) / 64] |= uint64_t{1} << (x % 64);
        return mask;
    }

    TEST(CaptureMaskSlamTest, AutomaticMaskTakesTheUnionOfTheBracketingFrames) {
        constexpr int half = CaptureMaskSpec::kAutomaticSide / 2;
        CaptureMaskSpec spec;
        spec.automatic_masks[1] = {automaticMask(10, 0, half), automaticMask(20, half, 2 * half)};

        EXPECT_TRUE(spec.hasExternalMasks());
        EXPECT_TRUE(spec.hasExternalMasksForLens(1));
        EXPECT_FALSE(spec.hasExternalMasksForLens(0));
        const std::vector<uint8_t> left{0, 255}, right{255, 0}, both{0, 0};
        for (const auto& [frame, expected] : {std::pair{uint64_t{0}, left}, {10, left}, {15, both}, {20, right}, {99, right}}) {
            EXPECT_EQ(spec.composeLowresValidMask(1, frame, 2, 1, {}), expected) << frame;
            const auto native = spec.composeNativeValidMask(1, frame, 2, 1, {});
            ASSERT_TRUE(native.is_valid());
            EXPECT_EQ(std::vector<uint8_t>(native.ptr<uint8_t>(), native.ptr<uint8_t>() + 2), expected) << frame;
            EXPECT_EQ(spec.isPixelValid(1, frame, 0.25, 0.5), expected[0] != 0) << frame;
            EXPECT_EQ(spec.isPixelValid(1, frame, 0.75, 0.5), expected[1] != 0) << frame;
        }
        EXPECT_FALSE(spec.composeNativeValidMask(0, 15, 2, 1, {}).is_valid());
    }

    TEST(CaptureMaskSlamTest, RefinementRejectsMissingTrackBeforeMaterializingEitherDataset) {
        const lfs::test::licht::TemporaryDirectory output("lfs-operator-export");
        const auto dest = output.path / "dataset";
        const DatasetFrameSelectionOptions selection{.exact_operator_masks = true};
        Snapshot state;
        state.lens_count = 2;
        state.operator_mask_status = OperatorMaskStatus::NotFound;
        const auto expect_missing_track = [&](auto materialize) {
            try {
                materialize();
                ADD_FAILURE() << "Accepted per-frame masking without an operator track";
            } catch (const std::invalid_argument& error) {
                EXPECT_STREQ(error.what(), "Per-frame operator masks require a tracked dual-fisheye operator");
            }
            EXPECT_FALSE(lfs::core::native_fs::exists(dest));
        };
        expect_missing_track([&] { exportColmapDataset(state, dest, 0, selection); });
        expect_missing_track([&] { (void)buildLoadedSceneFromSnapshot(state, dest, {}, selection); });
    }

    TEST(CaptureMaskSlamTest, ExportPromptsFollowNearestSampleWithinLensAndClip) {
        constexpr int side = CaptureMaskSpec::kAutomaticSide;
        CaptureMaskSpec spec;
        auto& samples = spec.automatic_masks[1];
        samples = {automaticMask(10, 0, side / 2), automaticMask(20, side / 2, side)};
        for (auto& sample : samples) {
            sample.clip_first = 8;
            sample.clip_stop = 22;
            sample.max_gap = 10;
        }
        spec.swapped_dual_lens_spans.push_back({8, 22});
        EXPECT_FALSE(spec.operatorPrompt(0, 10).is_valid());
        EXPECT_FALSE(spec.operatorPrompt(1, 13).is_valid());
        EXPECT_FALSE(spec.operatorPrompt(1, 22).is_valid());
        const auto early = spec.operatorPrompt(0, 13);
        const auto late = spec.operatorPrompt(0, 17);
        ASSERT_TRUE(early.is_valid() && late.is_valid());
        EXPECT_EQ(early.ptr<uint8_t>()[0], 0);
        EXPECT_EQ(early.ptr<uint8_t>()[side - 1], 255);
        EXPECT_EQ(late.ptr<uint8_t>()[0], 255);
        EXPECT_EQ(late.ptr<uint8_t>()[side - 1], 0);
        spec.automatic_masks_in_calibrated_order = true;
        EXPECT_FALSE(spec.operatorPrompt(0, 13).is_valid());
        EXPECT_TRUE(spec.operatorPrompt(1, 13).is_valid());
        samples[0].max_gap = samples[1].max_gap = 4;
        EXPECT_FALSE(spec.operatorPrompt(1, 15).is_valid());
        EXPECT_TRUE(spec.operatorPrompt(1, 12).is_valid());
    }

    TEST(CaptureMaskSlamTest, RefinedMaskReplacesOnlyTheAutomaticLayerWithoutChangingTracking) {
        constexpr int side = CaptureMaskSpec::kAutomaticSide;
        CaptureMaskSpec spec;
        spec.automatic_masks[0] = {automaticMask(10, 0, side / 2), automaticMask(20, side / 2, side)};
        auto keep = lfs::core::Tensor::full({1, 8}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        keep.ptr<uint8_t>()[0] = 0;
        const auto tracked = spec.composeNativeValidMask(0, 15, 8, 1, keep);
        const auto refined = automaticMask(15, side / 4, side * 3 / 4);
        const auto exported = spec.composeNativeValidMask(0, 15, 8, 1, keep, &refined);
        ASSERT_TRUE(tracked.is_valid() && exported.is_valid());
        EXPECT_EQ(tracked.ptr<uint8_t>()[1], 0);
        EXPECT_EQ(exported.ptr<uint8_t>()[1], 255);
        EXPECT_EQ(spec.composeNativeValidMask(0, 15, 8, 1, keep).data_ptr(), tracked.data_ptr());
        auto& edit = spec.frame_valid_masks[0][15];
        edit.unmask = lfs::core::Tensor::zeros({1, 8}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        edit.unmask.ptr<uint8_t>()[0] = edit.unmask.ptr<uint8_t>()[3] = 255;
        edit.valid = keep.clone();
        edit.valid.ptr<uint8_t>()[7] = 0;
        const auto frozen = spec.snapshot();
        const auto fast = frozen->composeNativeValidMask(0, 15, 8, 1, keep);
        const auto exact = frozen->composeNativeValidMask(0, 15, 8, 1, keep, &refined);
        const std::vector<uint8_t> expected{0, 255, 0, 255, 0, 0, 255, 0};
        ASSERT_TRUE(exact.is_valid());
        EXPECT_EQ(std::vector<uint8_t>(exact.ptr<uint8_t>(), exact.ptr<uint8_t>() + 8), expected);
        const auto after = frozen->composeNativeValidMask(0, 15, 8, 1, keep);
        EXPECT_EQ(after.data_ptr(), fast.data_ptr());
        EXPECT_EQ(after.ptr<uint8_t>()[1], 0);
        EXPECT_THROW((void)frozen->composeNativeValidMask(0, 16, 8, 1, keep, &refined), std::invalid_argument);
    }

    TEST(CaptureMaskSlamTest, AutomaticMaskRespectsClipBoundsAndMaxGap) {
        constexpr int half = CaptureMaskSpec::kAutomaticSide / 2;
        CaptureMaskSpec spec;
        auto m1 = automaticMask(10, 0, half);
        m1.clip_first = 0;
        m1.clip_stop = 100;
        m1.max_gap = 20;
        auto m2 = automaticMask(60, half, 2 * half);
        m2.clip_first = 0;
        m2.clip_stop = 100;
        m2.max_gap = 20;
        spec.automatic_masks[0] = {m1, m2};

        // Inside clip near m1 (dist <= max_gap/2 = 10) uses m1 only.
        EXPECT_FALSE(spec.isPixelValid(0, 15, 0.25, 0.5));
        EXPECT_TRUE(spec.isPixelValid(0, 15, 0.75, 0.5));
        // Middle of a large gap (frame 35, dist 25 > max_gap/2) is NOT masked by either side.
        EXPECT_TRUE(spec.isPixelValid(0, 35, 0.25, 0.5));
        EXPECT_TRUE(spec.isPixelValid(0, 35, 0.75, 0.5));
        // Inside clip near m2 (frame 55, dist 5 <= max_gap/2) uses m2 only.
        EXPECT_TRUE(spec.isPixelValid(0, 55, 0.25, 0.5));
        EXPECT_FALSE(spec.isPixelValid(0, 55, 0.75, 0.5));
        // Far past m2 inside clip (frame 90, dist 30 > max_gap) does not extrapolate.
        EXPECT_TRUE(spec.isPixelValid(0, 90, 0.75, 0.5));
        // Different clip (frame 100 >= clip_stop) never inherits clip 0's mask even if close to m2.
        auto m3 = automaticMask(95, 0, CaptureMaskSpec::kAutomaticSide);
        m3.clip_first = 0;
        m3.clip_stop = 100;
        m3.max_gap = 20;
        spec.automatic_masks[0].push_back(m3);
        EXPECT_FALSE(spec.isPixelValid(0, 99, 0.5, 0.5));
        EXPECT_TRUE(spec.isPixelValid(0, 100, 0.5, 0.5));
        EXPECT_FALSE(spec.composeNativeValidMask(0, 100, 4, 4, {}).is_valid());
    }

    TEST(CaptureMaskSlamTest, FrameUnmaskRestoresAutomaticMaskOnEditedFrameOnly) {
        CaptureMaskSpec spec;
        spec.automatic_masks[0] = {automaticMask(10, 0, CaptureMaskSpec::kAutomaticSide)};
        auto valid = lfs::core::Tensor::full({2, 2}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto unmask = lfs::core::Tensor::zeros({2, 2}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        unmask.ptr<uint8_t>()[0] = 255;
        spec.frame_valid_masks[0][10] = {valid, true, true, true, unmask};

        // Frame 10: pixel [0] restored by per-frame unmask, pixel [1] still masked by automatic layer.
        const auto m10 = spec.composeNativeValidMask(0, 10, 2, 2, {});
        ASSERT_TRUE(m10.is_valid());
        EXPECT_EQ(m10.ptr<uint8_t>()[0], 255);
        EXPECT_EQ(m10.ptr<uint8_t>()[1], 0);
        EXPECT_TRUE(spec.isPixelValid(0, 10, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(0, 10, 0.75, 0.25));

        // Frame 11 (unedited): automatic mask still active everywhere.
        EXPECT_FALSE(spec.isPixelValid(0, 11, 0.25, 0.25));
    }

    TEST(CaptureMaskSlamTest, PackAutomaticMaskConservativeForSmallNonSquareInputsAndCloneIsolatesMutations) {
        // 200x100 solid masked interior (< 512 on both axes): must leave zero holes inside the circle.
        constexpr int w = 200, h = 100;
        std::vector<uint8_t> keep(size_t(w) * size_t(h), 0);
        const auto packed = packAutomaticMask(5, keep, w, h, 0, 50, 10);
        CaptureMaskSpec spec;
        spec.automatic_masks[0] = {packed};
        // Center region (inside circle r=50) must be completely masked without any holes.
        const auto out = spec.composeNativeValidMask(0, 5, w, h, {});
        ASSERT_TRUE(out.is_valid());
        const uint8_t* ptr = out.ptr<uint8_t>();
        for (int y = 25; y < 75; ++y)
            for (int x = 75; x < 125; ++x)
                EXPECT_EQ(ptr[size_t(y) * size_t(w) + size_t(x)], 0) << x << "," << y;
        // Far left outside circular aperture (x=5, y=50 -> du = -0.95*2 = -1.9 > 1) must stay valid.
        EXPECT_EQ(ptr[size_t(50) * size_t(w) + 5], 255);

        // Clone isolates later caller mutations.
        const auto frozen = spec.clone();
        spec.automatic_masks[0].clear();
        EXPECT_TRUE(frozen.hasExternalMasksForLens(0));
        EXPECT_FALSE(frozen.isPixelValid(0, 5, 0.5, 0.5));
    }

    TEST(CaptureMaskSlamTest, UserEraseRestoresAutomaticMaskButNotTheLensCircle) {
        CaptureMaskSpec spec;
        spec.automatic_masks[0] = {automaticMask(0, 0, CaptureMaskSpec::kAutomaticSide)};
        spec.static_lens_unmask_mask[0] =
            lfs::core::Tensor::from_vector(std::vector<int>{1, 1, 0, 0}, {1, 4}, lfs::core::Device::CPU)
                .to(lfs::core::DataType::UInt8);
        auto circle = lfs::core::Tensor::full({1, 4}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        circle.ptr<uint8_t>()[0] = 0;

        const std::vector<uint8_t> expected{0, 255, 0, 0};
        const auto native = spec.composeNativeValidMask(0, 5, 4, 1, circle);
        EXPECT_EQ(std::vector<uint8_t>(native.ptr<uint8_t>(), native.ptr<uint8_t>() + 4), expected);
        EXPECT_EQ(spec.composeLowresValidMask(0, 5, 4, 1, {0, 255, 255, 255}), expected);
        EXPECT_TRUE(spec.isPixelValid(0, 5, 0.375, 0.5));
        EXPECT_FALSE(spec.isPixelValid(0, 5, 0.625, 0.5));
    }

    TEST(CaptureMaskSlamTest, AutomaticMaskRenderAndHasFlagMatchComposition) {
        constexpr int half = CaptureMaskSpec::kAutomaticSide / 2;
        CaptureMaskSpec spec;
        EXPECT_FALSE(spec.hasAutomaticMasks());
        EXPECT_FALSE(spec.renderAutomaticMask(0, 10, 16, 16).is_valid());

        auto m = automaticMask(10, 0, half);
        m.clip_first = 0;
        m.clip_stop = 50;
        m.max_gap = 12;
        spec.automatic_masks[0] = {m};

        EXPECT_TRUE(spec.hasAutomaticMasks());
        EXPECT_FALSE(spec.renderAutomaticMask(1, 10, 16, 16).is_valid());
        EXPECT_FALSE(spec.renderAutomaticMask(0, 60, 16, 16).is_valid());

        const auto rendered = spec.renderAutomaticMask(0, 12, 16, 8);
        ASSERT_TRUE(rendered.is_valid());
        ASSERT_EQ(rendered.shape(), lfs::core::TensorShape({8, 16}));
        const auto native = spec.composeNativeValidMask(0, 12, 16, 8, {});
        ASSERT_TRUE(native.is_valid());
        EXPECT_TRUE(std::equal(rendered.ptr<uint8_t>(), rendered.ptr<uint8_t>() + rendered.numel(),
                               native.ptr<uint8_t>()));
        // Left half masked (0), right half valid (255).
        EXPECT_EQ(rendered.ptr<uint8_t>()[0], 0u);
        EXPECT_EQ(rendered.ptr<uint8_t>()[15], 255u);
    }

    TEST(CaptureMaskSlamTest, RenderLiveFlowPreviewTintsMaskedPixelsAcrossRotations) {
        constexpr int w = 64, h = 64;
        auto rgb = lfs::core::Tensor::full({size_t(h), size_t(w), 3}, 100.0f, lfs::core::Device::CPU,
                                           lfs::core::DataType::UInt8);
        auto mask = lfs::core::Tensor::full({size_t(h), size_t(w)}, 255.0f, lfs::core::Device::CPU,
                                            lfs::core::DataType::UInt8);
        uint8_t* mptr = mask.ptr<uint8_t>();
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w / 2; ++x)
                mptr[y * w + x] = 0;

        Snapshot snap;
        snap.image_width = w;
        snap.image_height = h;
        MatchPreviewInput match_in;

        for (const int rot : {0, 90}) {
            snap.display_rotation = rot;
            const auto base = renderLiveFlowPreview(rgb, {}, match_in, snap, nullptr);
            const auto tinted = renderLiveFlowPreview(rgb, {}, match_in, snap, &mask);
            ASSERT_TRUE(base.is_valid());
            ASSERT_TRUE(tinted.is_valid());
            ASSERT_EQ(base.shape(), tinted.shape());

            int tinted_pixels = 0;
            int unchanged_pixels = 0;
            const uint8_t* bp = base.ptr<uint8_t>();
            const uint8_t* tp = tinted.ptr<uint8_t>();
            const size_t n = size_t(base.shape()[0]) * size_t(base.shape()[1]);
            for (size_t i = 0; i < n; ++i) {
                if (tp[i * 3] > bp[i * 3] + 20 && tp[i * 3 + 1] < bp[i * 3 + 1])
                    ++tinted_pixels;
                else if (tp[i * 3] == bp[i * 3] && tp[i * 3 + 1] == bp[i * 3 + 1] && tp[i * 3 + 2] == bp[i * 3 + 2])
                    ++unchanged_pixels;
            }
            EXPECT_GT(tinted_pixels, int(n / 3)) << "rot=" << rot;
            EXPECT_GT(unchanged_pixels, int(n / 3)) << "rot=" << rot;
        }
    }

    TEST(CaptureMaskSlamTest, OperatorPreviewTintAndJobLifecycleSafety) {
        auto rgb = lfs::core::Tensor::full({16, 16, 3}, 100.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto mask = lfs::core::Tensor::full({16, 16}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        mask.ptr<uint8_t>()[0] = 0;

        const auto tinted = renderOperatorPreviewWithTint(rgb, mask);
        ASSERT_TRUE(tinted.is_valid());
        const uint8_t* tp = tinted.ptr<uint8_t>();
        EXPECT_GT(tp[0], 140u);
        EXPECT_LT(tp[1], 95u);
        EXPECT_EQ(tp[3], 100u);
        EXPECT_EQ(tp[4], 100u);

        // Partial flag survives clone() and snapshot().
        CaptureMaskSpec spec;
        spec.automatic_masks_partial = true;
        EXPECT_TRUE(spec.clone().automatic_masks_partial);
        EXPECT_TRUE(spec.snapshot()->automatic_masks_partial);

        // CaptureOperatorMaskJob rejects null/non-dual-fisheye sources and handles concurrent wait() safely.
        CaptureOperatorMaskJob job;
        lfs::io::CaptureRange range;
        EXPECT_THROW(job.start(nullptr, range), std::invalid_argument);
        std::thread t1([&] { job.wait(); });
        std::thread t2([&] { job.wait(); });
        t1.join();
        t2.join();
        EXPECT_EQ(job.frameCount(0), 0u);
        EXPECT_EQ(job.maskedPairCount(), 0u);
        EXPECT_TRUE(job.coverage(0).empty());
    }

    TEST(CaptureMaskSlamTest, OperatorWindowPreviewCachePairsBothLensesAndPreservesMasks) {
        auto rgb0 = lfs::core::Tensor::full({16, 16, 3}, 100.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto rgb1 = lfs::core::Tensor::full({16, 16, 3}, 110.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto keep0 = lfs::core::Tensor::full({16, 16}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto keep1 = lfs::core::Tensor::full({16, 16}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        const size_t center = 8u * 16u + 8u;
        keep0.ptr<uint8_t>()[center] = 0;
        keep1.ptr<uint8_t>()[center] = 0;

        OperatorWindowPreviewCache cache(3);
        EXPECT_FALSE(cache.hasAnyLens0Mask());
        EXPECT_EQ(cache.lastLens0MaskedIndex(2), 2u);

        // Pass 1 (Lens 0) caches its per-frame mask; Pass 2 (Lens 1) publishes BOTH masks together.
        cache.recordLens0Mask(1, rgb0, keep0);
        EXPECT_TRUE(cache.hasAnyLens0Mask());
        EXPECT_EQ(cache.lastLens0MaskedIndex(2), 1u);

        const auto both = cache.buildPreview(1, 1, rgb0, rgb1, keep1);
        ASSERT_TRUE(both.preview_left.is_valid());
        ASSERT_TRUE(both.preview_right.is_valid());
        ASSERT_TRUE(both.mask_left.is_valid());
        ASSERT_TRUE(both.mask_right.is_valid());
        EXPECT_EQ(both.mask_left.ptr<uint8_t>()[center], 0u);
        EXPECT_EQ(both.mask_right.ptr<uint8_t>()[center], 0u);
        EXPECT_EQ(both.mask_left.ptr<uint8_t>()[center + 1], 255u);
        EXPECT_EQ(both.mask_right.ptr<uint8_t>()[center + 1], 255u);

        // Rendering both paired previews tints the masked operator pixels on both lenses.
        const auto tinted_l = renderOperatorPreviewWithTint(both.preview_left, both.mask_left);
        const auto tinted_r = renderOperatorPreviewWithTint(both.preview_right, both.mask_right);
        EXPECT_GT(tinted_l.ptr<uint8_t>()[center * 3], 140u);
        EXPECT_GT(tinted_r.ptr<uint8_t>()[center * 3], 140u);

        // When Lens 1 has no operator on a window frame, Lens 0's cached mask is still preserved.
        const auto lens0_only = cache.buildPreview(1, 1, rgb0, rgb1);
        ASSERT_TRUE(lens0_only.mask_left.is_valid());
        EXPECT_FALSE(lens0_only.mask_right.is_valid());
        EXPECT_EQ(lens0_only.mask_left.ptr<uint8_t>()[center], 0u);

        // Persistent live preview merge updates both lenses atomically and ignores progress-only updates.
        lfs::core::Tensor left, right, mleft, mright;
        OperatorMaskProgress paired_update;
        paired_update.preview_left = both.preview_left;
        paired_update.preview_right = both.preview_right;
        paired_update.preview_mask_left = both.mask_left;
        paired_update.preview_mask_right = both.mask_right;
        EXPECT_TRUE(mergeOperatorPreviewUpdate(left, right, mleft, mright, paired_update));
        ASSERT_TRUE(left.is_valid() && right.is_valid() && mleft.is_valid() && mright.is_valid());

        OperatorMaskProgress progress_only;
        EXPECT_FALSE(mergeOperatorPreviewUpdate(left, right, mleft, mright, progress_only));
        EXPECT_TRUE(left.is_valid() && right.is_valid() && mleft.is_valid() && mright.is_valid());

        // Single-sided updates must not clear the other lens's RGB frame or operator mask.
        auto rgb0_next = lfs::core::Tensor::full({16, 16, 3}, 120.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        OperatorMaskProgress left_only;
        left_only.preview_left = rgb0_next;
        left_only.preview_mask_left = both.mask_left;
        EXPECT_TRUE(mergeOperatorPreviewUpdate(left, right, mleft, mright, left_only));
        EXPECT_EQ(left.ptr<uint8_t>()[0], 120u);
        EXPECT_EQ(right.ptr<uint8_t>()[0], 110u);
        ASSERT_TRUE(mleft.is_valid() && mright.is_valid());
        EXPECT_EQ(mright.ptr<uint8_t>()[center], 0u);
    }

    lfs::preprocessing::OperatorView lensView(const float x, const float y) {
        return lfs::preprocessing::make_operator_view(1024, 1024, x, y, {0.5f, 0.5f, 0.5f, 0.5f}, 200, 110, 800);
    }

    TEST(OperatorZoneTest, KeepsThePersistentPersonAndRejectsPassersby) {
        const auto below = lensView(512, 860), ahead = lensView(512, 512);
        const std::array<float, 4> person{250, 200, 550, 700};
        std::vector<OperatorDetection> detections;
        for (size_t probe = 0; probe < 12; ++probe) {
            if (probe % 4 != 3)
                detections.push_back({probe, 0, below, person});
            const float x = 60.0f * float(probe);
            detections.push_back({probe, 0, ahead, {x, 60, x + 90, 220}});
        }
        const OperatorZone zone(detections, 12);
        ASSERT_FALSE(zone.empty());
        EXPECT_TRUE(zone.accepts({0, 0, below, person}));
        EXPECT_FALSE(zone.accepts({0, 0, ahead, {300, 60, 390, 220}}));
        EXPECT_GT(zone.coverage(0, below), 0u);

        std::vector<uint8_t> keep(64 * 64, 255);
        EXPECT_FALSE(zone.touches(0, keep, 64, 64));
        std::ranges::fill(keep, uint8_t{0});
        EXPECT_TRUE(zone.touches(0, keep, 64, 64));
    }

    TEST(OperatorZoneTest, IgnoresSomeoneWhoStaysForOnlyPartOfTheClip) {
        std::vector<OperatorDetection> detections;
        for (size_t probe = 0; probe < 8; ++probe)
            detections.push_back({probe, 0, lensView(512, 860), {250, 200, 550, 700}});
        EXPECT_TRUE(OperatorZone(detections, 12).empty());
        EXPECT_FALSE(OperatorZone(detections, 8).empty());
    }

    TEST(OperatorZoneTest, FollowsAPersonWhoChangesLens) {
        // The seam below the rig is the same rig direction in both lenses.
        std::vector<OperatorDetection> detections;
        for (size_t probe = 0; probe < 12; ++probe)
            detections.push_back({probe, unsigned(probe % 2), lensView(512, 972), {200, 200, 600, 600}});
        EXPECT_FALSE(OperatorZone(detections, 12).empty());
    }

    TEST(CaptureMaskSlamTest, ExternalLensMaskPreservesErasureOfClipPaint) {
        const lfs::test::licht::TemporaryDirectory temporary("lfs-capture-lens-mask");
        const auto mask_path = temporary.path / "lens.png";
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        auto lens = Tensor::full({2, 2, 3}, 255.0f, Device::CPU, DataType::UInt8);
        std::fill_n(lens.ptr<uint8_t>() + 3, 3, 0);
        lfs::core::save_image_u8(mask_path, lens);

        CaptureMaskSpec spec;
        const auto all_valid = Tensor::full({2, 2}, 255.0f, Device::CPU, DataType::UInt8);
        auto clip = all_valid.clone();
        clip.ptr<uint8_t>()[0] = 0;
        spec.clip_masks.push_back({0, 10, 20, clip});
        spec.frame_valid_masks[0][10] = {all_valid, true, true};
        ASSERT_TRUE(spec.setStaticLensMaskFromFile(0, mask_path));

        EXPECT_TRUE(spec.isPixelValid(0, 10, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(0, 11, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(0, 10, 0.75, 0.25));
        EXPECT_EQ(spec.composeLowresValidMask(0, 10, 2, 2, {}), (std::vector<uint8_t>{255, 0, 255, 255}));
        const auto native = spec.composeNativeValidMask(0, 10, 2, 2, {});
        ASSERT_TRUE(native.is_valid());
        EXPECT_EQ(native.ptr<uint8_t>()[0], 255);
        EXPECT_EQ(native.ptr<uint8_t>()[1], 0);
    }

    TEST(CaptureMaskSlamTest, ExternalLensMaskPreservesSingleClipStaticPaintAndErase) {
        const lfs::test::licht::TemporaryDirectory temporary("lfs-capture-static-ext");
        const auto lens_path = temporary.path / "lens.png";
        const auto frame_path = temporary.path / "frame0.png";
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        // External lens mask masks pixel [1] (top-right).
        auto lens = Tensor::full({2, 2, 3}, 255.0f, Device::CPU, DataType::UInt8);
        std::fill_n(lens.ptr<uint8_t>() + 3, 3, 0);
        lfs::core::save_image_u8(lens_path, lens);

        // External frame directory PNG masks pixel [2] (bottom-left).
        auto ext_frame = Tensor::full({2, 2, 3}, 255.0f, Device::CPU, DataType::UInt8);
        std::fill_n(ext_frame.ptr<uint8_t>() + 6, 3, 0);
        lfs::core::save_image_u8(frame_path, ext_frame);

        CaptureMaskSpec spec;
        const auto all_valid = Tensor::full({2, 2}, 255.0f, Device::CPU, DataType::UInt8);
        // Single-clip static paint masks pixel [0] (top-left).
        auto static_paint = all_valid.clone();
        static_paint.ptr<uint8_t>()[0] = 0;
        spec.static_lens_valid_mask[0] = std::move(static_paint);
        ASSERT_TRUE(spec.setStaticLensMaskFromFile(0, lens_path));

        // Frame 1 (unedited): both static paint [0] and external lens mask [1] apply.
        EXPECT_FALSE(spec.isPixelValid(0, 1, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(0, 1, 0.75, 0.25));
        EXPECT_TRUE(spec.isPixelValid(0, 1, 0.25, 0.75));
        const auto native_unedited = spec.composeNativeValidMask(0, 1, 2, 2, {});
        ASSERT_TRUE(native_unedited.is_valid());
        EXPECT_EQ(native_unedited.ptr<uint8_t>()[0], 0);
        EXPECT_EQ(native_unedited.ptr<uint8_t>()[1], 0);
        EXPECT_EQ(native_unedited.ptr<uint8_t>()[2], 255);

        // Frame 2 (erased static paint): pixel [0] restored, external lens mask [1] preserved.
        spec.frame_valid_masks[0][2] = {all_valid, true, true, true};
        EXPECT_TRUE(spec.isPixelValid(0, 2, 0.25, 0.25));
        EXPECT_FALSE(spec.isPixelValid(0, 2, 0.75, 0.25));
        const auto native_erased = spec.composeNativeValidMask(0, 2, 2, 2, {});
        ASSERT_TRUE(native_erased.is_valid());
        EXPECT_EQ(native_erased.ptr<uint8_t>()[0], 255);
        EXPECT_EQ(native_erased.ptr<uint8_t>()[1], 0);

        // Frame 0 (frame_add without erase + external frame PNG): both [2] and [3] apply.
        auto frame_add = all_valid.clone();
        frame_add.ptr<uint8_t>()[3] = 0;
        spec.frame_valid_masks[0][0] = {std::move(frame_add), false, false, true};
        spec.frame_mask_paths[0][0] = frame_path;
        const auto native_added = spec.composeNativeValidMask(0, 0, 2, 2, {});
        ASSERT_TRUE(native_added.is_valid());
        EXPECT_EQ(native_added.ptr<uint8_t>()[0], 0);
        EXPECT_EQ(native_added.ptr<uint8_t>()[1], 0);
        EXPECT_EQ(native_added.ptr<uint8_t>()[2], 0);
        EXPECT_EQ(native_added.ptr<uint8_t>()[3], 0);
    }

    TEST(CaptureMaskSlamTest, StaticUnmaskErasesRimAndDiskFrameMaskWhilePreservingLensCircleAndFrameAdd) {
        const lfs::test::licht::TemporaryDirectory temporary("lfs-capture-static-unmask");
        const auto tmp = temporary.path / "sam_frame0.png";

        // 2x2 disk SAM mask: pixel [0] masked (0), pixel [1] masked (0), pixel [2] valid (255), pixel [3] valid (255).
        auto sam_img = lfs::core::Tensor::full({2, 2, 3}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::fill_n(sam_img.ptr<uint8_t>(), 6, 0); // pixels [0] and [1] masked (0)
        lfs::core::save_image_u8(tmp, sam_img);

        CaptureMaskSpec spec;
        // Optical base lens circle: pixel [1] is outside the circle (0), others valid (255).
        auto base_circle = lfs::core::Tensor::full({2, 2}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        base_circle.ptr<uint8_t>()[1] = 0;

        // Static rim/paint masks pixel [2] too.
        auto static_valid = lfs::core::Tensor::full({2, 2}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        static_valid.ptr<uint8_t>()[2] = 0;
        spec.static_lens_valid_mask[0] = static_valid;
        spec.frame_mask_paths[0][0] = tmp;

        // User erases across all frames on pixels [0], [1], [2].
        auto unmask = lfs::core::Tensor::zeros({2, 2}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        unmask.ptr<uint8_t>()[0] = 255;
        unmask.ptr<uint8_t>()[1] = 255;
        unmask.ptr<uint8_t>()[2] = 255;
        spec.static_lens_unmask_mask[0] = unmask;

        // Per-frame paint explicitly masks pixel [3].
        auto frame_add = lfs::core::Tensor::full({2, 2}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        frame_add.ptr<uint8_t>()[3] = 0;
        spec.frame_valid_masks[0][0] = {frame_add, false, false, true};

        const auto composed = spec.composeNativeValidMask(0, 0, 2, 2, base_circle);
        ASSERT_TRUE(composed.is_valid());
        const uint8_t* px = composed.ptr<uint8_t>();
        EXPECT_EQ(px[0], 255); // Disk SAM mask erased by All-frames unmask!
        EXPECT_EQ(px[1], 0);   // Optical lens circle preserved!
        EXPECT_EQ(px[2], 255); // Static rim/paint erased by All-frames unmask!
        EXPECT_EQ(px[3], 0);   // Explicit per-frame paint preserved!

        EXPECT_TRUE(spec.isPixelValid(0, 0, 0.25, 0.25, base_circle.ptr<uint8_t>(), 2, 2));
        EXPECT_FALSE(spec.isPixelValid(0, 0, 0.75, 0.25, base_circle.ptr<uint8_t>(), 2, 2));
        EXPECT_TRUE(spec.isPixelValid(0, 0, 0.25, 0.75, base_circle.ptr<uint8_t>(), 2, 2));
        EXPECT_FALSE(spec.isPixelValid(0, 0, 0.75, 0.75, base_circle.ptr<uint8_t>(), 2, 2));
    }

    TEST(CaptureMaskSlamTest, SnapshotHygieneAndPhaseNames) {
        EXPECT_STREQ(slamPhaseName(SlamPhase::Idle), "idle");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Opening), "opening");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Initializing), "initializing");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Tracking), "tracking");
        EXPECT_STREQ(slamPhaseName(SlamPhase::LoopClosure), "loop_closure");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Refining), "refining");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Colorizing), "colorizing");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Finished), "finished");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Stopped), "stopped");
        EXPECT_STREQ(slamPhaseName(SlamPhase::Error), "error");

        Snapshot snap;
        EXPECT_EQ(snap.phase, SlamPhase::Idle);
        EXPECT_DOUBLE_EQ(snap.lidar_rmse_m, 0.0);
        EXPECT_DOUBLE_EQ(snap.reprojection_median_px, 0.0);
        EXPECT_EQ(snap.masked_keypoints_rejected, 0u);
        EXPECT_EQ(snap.masked_keypoints_in_mask, 0u);
    }

    TEST(CaptureMaskSlamTest, SingleMaskPreviewPreservesTheEditingView) {
        constexpr size_t width = 32;
        constexpr size_t height = 24;
        const auto frame = lfs::core::Tensor::zeros({height, width, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto paint = lfs::core::Tensor::zeros({height, width}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        stampBrushSegment(paint, 14.0, 12.0, 18.0, 12.0, 4.0, true);
        const CaptureMaskCursor cursor{0.5f, 0.5f, 4.0f};
        CaptureMaskWellStyle style;
        const auto split = composeMaskWell(frame, {}, {}, {}, paint, {}, style, {}, {}, cursor);
        style.show_training_view = false;
        const auto single = composeMaskWell(frame, {}, {}, {}, paint, {}, style, {}, {}, cursor);

        ASSERT_EQ(split.shape()[1], 2 * width);
        ASSERT_EQ(single.shape()[1], width);
        for (size_t y = 0; y < height; ++y) {
            const auto* expected = split.ptr<uint8_t>() + y * 2 * width * 3;
            const auto* actual = single.ptr<uint8_t>() + y * width * 3;
            EXPECT_TRUE(std::equal(actual, actual + width * 3, expected));
        }
    }

    TEST(CaptureMaskSlamTest, CaptureOpsBrushCombineCoverageAndRibbon) {
        auto paint = lfs::core::Tensor::zeros({64, 64}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        EXPECT_FALSE(maskAnyNonzeroU8(paint));

        stampBrushSegment(paint, 16.0, 32.0, 48.0, 32.0, 5.0, true);
        EXPECT_TRUE(maskAnyNonzeroU8(paint));
        EXPECT_EQ(paint.ptr<uint8_t>()[32 * 64 + 32], 255u);
        EXPECT_EQ(paint.ptr<uint8_t>()[0], 0u);

        auto erase = lfs::core::Tensor::zeros({64, 64}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        stampBrushSegment(erase, 32.0, 32.0, 32.0, 32.0, 4.0, true);

        const auto valid = combineMasksToValidU8(64, 64, paint, {}, erase, {});
        ASSERT_TRUE(valid.is_valid());
        EXPECT_EQ(valid.ptr<uint8_t>()[32 * 64 + 16], 0u);   // painted -> masked (0)
        EXPECT_EQ(valid.ptr<uint8_t>()[32 * 64 + 32], 255u); // erased -> valid (255)
        EXPECT_EQ(valid.ptr<uint8_t>()[0], 255u);            // untouched -> valid (255)

        const auto cov = computeMaskCoverage(64, 64, {}, {}, {}, validToMaskedU8(valid, 64, 64));
        EXPECT_GT(cov.paint, 0.0);
        EXPECT_DOUBLE_EQ(cov.masked, cov.paint);

        const auto ribbon = buildPathRibbon({{0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}}, {40, 180, 255}, 5000);
        ASSERT_TRUE(ribbon.has_value());
        EXPECT_EQ(ribbon->first.shape()[0], 2000u);
        EXPECT_EQ(ribbon->second.shape()[0], 2000u);
        EXPECT_NEAR(ribbon->first.ptr<float>()[0], 0.0f, 1e-5f);
        EXPECT_NEAR(ribbon->first.ptr<float>()[(2000 - 1) * 3], 10.0f, 1e-4f);
        EXPECT_EQ(ribbon->second.ptr<uint8_t>()[0], 40u);
        EXPECT_EQ(ribbon->second.ptr<uint8_t>()[1], 180u);
        EXPECT_EQ(ribbon->second.ptr<uint8_t>()[2], 255u);
    }

    TEST(CaptureMaskSlamTest, ComposeMaskWellUsesUnifiedMaskColorForCircleAndRim) {
        constexpr size_t width = 16;
        constexpr size_t height = 16;
        const auto frame = lfs::core::Tensor::full(
            {height, width, 3}, 100.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto circle = lfs::core::Tensor::full(
            {height, width}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto rim = lfs::core::Tensor::zeros(
            {height, width}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto paint = lfs::core::Tensor::zeros(
            {height, width}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);

        // Distinct interior blocks away from edges so we test pure tint color.
        for (size_t y = 2; y <= 5; ++y)
            for (size_t x = 2; x <= 5; ++x)
                circle.ptr<uint8_t>()[y * width + x] = 0;
        for (size_t y = 2; y <= 5; ++y)
            for (size_t x = 10; x <= 13; ++x)
                rim.ptr<uint8_t>()[y * width + x] = 255;
        for (size_t y = 10; y <= 13; ++y)
            for (size_t x = 10; x <= 13; ++x)
                paint.ptr<uint8_t>()[y * width + x] = 255;

        CaptureMaskWellStyle style;
        style.show_training_view = false;
        style.show_overlay = true;
        style.alpha = 0.5f;
        style.error_rgb = {220.0f, 60.0f, 50.0f};

        const auto out = composeMaskWell(frame, circle, rim, {}, paint, {}, style, {}, {}, std::nullopt);
        ASSERT_EQ(out.shape()[0], height);
        ASSERT_EQ(out.shape()[1], width);

        const auto pixel = [&](size_t x, size_t y) {
            const uint8_t* p = out.ptr<uint8_t>() + (y * width + x) * 3;
            return std::array<uint8_t, 3>{p[0], p[1], p[2]};
        };
        const auto valid_px = pixel(8, 8);
        const auto circle_px = pixel(4, 4);
        const auto rim_px = pixel(12, 4);
        const auto paint_px = pixel(12, 12);

        EXPECT_EQ(valid_px, (std::array<uint8_t, 3>{100, 100, 100}));
        EXPECT_EQ(circle_px, paint_px);
        EXPECT_EQ(rim_px, paint_px);
        EXPECT_GT(circle_px[0], 140u);
        EXPECT_LT(circle_px[1], 90u);
    }

    TEST(CaptureMaskSlamTest, CaptureMaskRangeJobStreamsVideoSequentiallyInMemory) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "CUDA device unavailable";
        const auto weights = lfs::preprocessing::ensure_sam2_weights(false);
        if (!weights)
            GTEST_SKIP() << "SAM2.1 weights are not cached";

        const lfs::test::licht::TemporaryDirectory dir("lfs-capture-mask-video");
        const auto mp4_path = dir.path / "synthetic.mp4";
        const auto cache_dir = dir.path / "cache";

        const auto photo = std::filesystem::path(__FILE__).parent_path() / "data/nn/lpips_crop_a.png";
        auto [pixels, w, h, c] = lfs::core::load_image(photo);
        ASSERT_EQ(c, 3);
        const int vw = (w / 2) * 2;
        const int vh = (h / 2) * 2;
        std::vector<float> base_rgb(size_t(vw) * vh * 3);
        for (int y = 0; y < vh; ++y)
            for (int x = 0; x < vw; ++x)
                for (int ch = 0; ch < 3; ++ch)
                    base_rgb[(size_t(y) * vw + x) * 3 + ch] = pixels[(size_t(y) * w + x) * c + ch] / 255.0f;
        lfs::core::free_image(pixels);

        constexpr int kNumFrames = 24;
        lfs::io::video::VideoExportOptions enc_opts;
        enc_opts.preset = lfs::io::video::VideoPreset::CUSTOM;
        enc_opts.width = vw;
        enc_opts.height = vh;
        enc_opts.framerate = 30;
        lfs::io::video::VideoEncoder encoder;
        ASSERT_TRUE(encoder.open(mp4_path, enc_opts).has_value());
        std::vector<float> shifted(base_rgb.size());
        for (int f = 0; f < kNumFrames; ++f) {
            const int dx = f * 2;
            for (int y = 0; y < vh; ++y) {
                for (int x = 0; x < vw; ++x) {
                    const int sx = (x + dx) % vw;
                    for (int ch = 0; ch < 3; ++ch)
                        shifted[(size_t(y) * vw + x) * 3 + ch] = base_rgb[(size_t(y) * vw + sx) * 3 + ch];
                }
            }
            const auto gpu_frame = lfs::core::Tensor::from_vector(
                                       shifted, {size_t(vh), size_t(vw), 3}, lfs::core::Device::CPU)
                                       .to(lfs::core::Device::CUDA);
            const auto ok = encoder.writeFrameGpu(gpu_frame.ptr<float>(), vw, vh, gpu_frame.stream());
            ASSERT_TRUE(ok.has_value()) << ok.error();
        }
        ASSERT_TRUE(encoder.close().has_value());

        const auto source = CaptureSource::open(mp4_path);
        ASSERT_EQ(source->kind(), CaptureSourceKind::Video);
        ASSERT_GE(source->frameCount(0), size_t(kNumFrames));

        lfs::io::CaptureRange range;
        range.in_time = 0.0;
        range.out_time = source->duration();
        range.density = lfs::io::CaptureDensityMode::All;

        CaptureMaskRangeRequest req;
        req.lens = 0;
        req.seed_source_frame = 0;
        req.cache_dir = cache_dir;
        req.keep_subject = true;
        req.dilation_radius = 0;
        req.reviewed_border_offset = 0;
        req.direction = lfs::preprocessing::VideoMaskDirection::Forward;
        req.apply_lens_circle = false;
        std::vector<float> seed_vec(64 * 64, 0.0f);
        for (size_t y = 16; y < 48; ++y)
            for (size_t x = 16; x < 48; ++x)
                seed_vec[y * 64 + x] = 1.0f;
        req.seed_mask = lfs::core::Tensor::from_vector(seed_vec, {1, 1, 64, 64}, lfs::core::Device::CPU);

        const auto job = source->maskRange(range, req);
        job->wait();
        const auto st = job->status();
        ASSERT_TRUE(st.done);
        EXPECT_TRUE(st.error.empty()) << st.error;
        EXPECT_FALSE(st.cancelled);
        const auto paths = job->allMaskPaths();
        const auto previews = job->allPreviewMasks();
        EXPECT_GE(paths.size(), 16u);
        EXPECT_EQ(paths.size(), previews.size());
        for (const auto& [idx, mask_path] : paths) {
            EXPECT_TRUE(lfs::core::native_fs::is_regular_file(mask_path)) << "frame=" << idx;
        }
    }

    TEST(CaptureMaskSlamTest, DISABLED_CaptureVideoStagingAndMaskProfile) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "CUDA device unavailable";
        const auto weights = lfs::preprocessing::ensure_sam2_weights(false);
        if (!weights)
            GTEST_SKIP() << "SAM2.1 weights are not cached";

        const lfs::test::licht::TemporaryDirectory dir("lfs-capture-mask-bench");
        const auto mp4_path = dir.path / "hd60.mp4";
        const auto old_stage_dir = dir.path / "old_stage";
        const auto cache_dir = dir.path / "cache";
        lfs::core::native_fs::create_directories(old_stage_dir);

        constexpr int vw = 1920;
        constexpr int vh = 1080;
        constexpr int kNumFrames = 60;
        std::vector<float> frame_rgb(size_t(vw) * vh * 3);
        lfs::io::video::VideoExportOptions enc_opts;
        enc_opts.preset = lfs::io::video::VideoPreset::CUSTOM;
        enc_opts.width = vw;
        enc_opts.height = vh;
        enc_opts.framerate = 30;
        lfs::io::video::VideoEncoder encoder;
        ASSERT_TRUE(encoder.open(mp4_path, enc_opts).has_value());
        for (int f = 0; f < kNumFrames; ++f) {
            const int cx = 640 + f * 10;
            const int cy = 540;
            for (int y = 0; y < vh; ++y) {
                for (int x = 0; x < vw; ++x) {
                    const bool fg = (x - cx) * (x - cx) + (y - cy) * (y - cy) < 160 * 160;
                    const size_t idx = (size_t(y) * vw + x) * 3;
                    frame_rgb[idx + 0] = fg ? 0.85f : 0.15f + 0.3f * float(x) / float(vw);
                    frame_rgb[idx + 1] = fg ? 0.25f : 0.20f + 0.3f * float(y) / float(vh);
                    frame_rgb[idx + 2] = fg ? 0.20f : 0.35f;
                }
            }
            const auto gpu_frame =
                lfs::core::Tensor::from_vector(frame_rgb, {size_t(vh), size_t(vw), 3}, lfs::core::Device::CPU)
                    .to(lfs::core::Device::CUDA);
            ASSERT_TRUE(encoder.writeFrameGpu(gpu_frame.ptr<float>(), vw, vh, gpu_frame.stream()).has_value());
        }
        ASSERT_TRUE(encoder.close().has_value());

        const auto source = CaptureSource::open(mp4_path);
        ASSERT_EQ(source->kind(), CaptureSourceKind::Video);
        const size_t n = std::min<size_t>(kNumFrames, source->frameCount(0));
        ASSERT_GE(n, 30u);

        // Baseline staging: per-frame random seek readPreview + JPEG disk write.
        const auto t_old0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; ++i) {
            const auto prev = source->readPreview(0, i, 1024);
            ASSERT_TRUE(prev.is_valid()) << "frame=" << i;
            lfs::core::save_image_u8(old_stage_dir / ("f_" + std::to_string(i) + ".jpg"), prev, 95);
        }
        const double old_stage_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_old0).count();

        // Accelerated end-to-end CaptureMaskRangeJob (sequential in-memory decode + FP16 SAM2 + PNG output).
        lfs::io::CaptureRange range;
        range.in_time = 0.0;
        range.out_time = source->duration();
        range.density = lfs::io::CaptureDensityMode::All;

        CaptureMaskRangeRequest req;
        req.lens = 0;
        req.seed_source_frame = 0;
        req.cache_dir = cache_dir;
        req.keep_subject = true;
        req.dilation_radius = 0;
        req.reviewed_border_offset = 0;
        req.direction = lfs::preprocessing::VideoMaskDirection::Forward;
        req.apply_lens_circle = false;
        std::vector<float> seed_vec(64 * 64, 0.0f);
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x)
                if ((x - 21) * (x - 21) + (y - 32) * (y - 32) <= 9 * 9)
                    seed_vec[size_t(y) * 64 + size_t(x)] = 1.0f;
        req.seed_mask = lfs::core::Tensor::from_vector(seed_vec, {1, 1, 64, 64}, lfs::core::Device::CPU);

        const auto t_new0 = std::chrono::steady_clock::now();
        const auto job = source->maskRange(range, req);
        job->wait();
        const double new_e2e_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_new0).count();
        const auto st = job->status();
        ASSERT_TRUE(st.done);
        ASSERT_TRUE(st.error.empty()) << st.error;

        std::printf("\n=== Capture 1080p MP4 Mask Profile (%zu frames) ===\n", n);
        std::printf("legacy_staging_only (readPreview+JPEG): %.1f ms (%.2f ms/frame)\n",
                    old_stage_ms, old_stage_ms / double(n));
        std::printf("new_end_to_end (seq_decode+inmem+FP16_SAM2+PNG): %.1f ms (%.2f ms/frame, masks=%zu)\n",
                    new_e2e_ms, new_e2e_ms / double(n), job->allMaskPaths().size());
    }

    TEST(CaptureMaskSlamTest, CaptureMaskSpecSnapshotIsFrozenAndIsolatedFromMutations) {
        CaptureMaskSpec spec;
        auto mask = lfs::core::Tensor::full({16, 16}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        mask.ptr<uint8_t>()[0] = 0;
        spec.frame_valid_masks[0][5] = {mask, false, false, true, {}};

        const auto snap = spec.snapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_TRUE(snap->isFrozen());
        EXPECT_FALSE(spec.isFrozen());

        // Mutate original spec maps and tensor data in place; snapshot must remain untouched.
        mask.ptr<uint8_t>()[0] = 255;
        spec.frame_valid_masks[0].clear();
        spec.frame_valid_masks[0][99] = {mask, true, true, true, {}};

        const auto* fm = snap->frameMask(0, 5);
        ASSERT_NE(fm, nullptr);
        EXPECT_EQ(fm->valid.ptr<uint8_t>()[0], 0u);
        EXPECT_EQ(snap->frameMask(0, 99), nullptr);
    }

    TEST(CaptureMaskSlamTest, OperatorMaskOrdinalsHonorSingleFrameExclusionsFrameBudgetAndCausality) {
        // 1. One-frame interval at 30 FPS: must resolve only frame 0 and select zero probes (never frame 1).
        OperatorMaskSpan one_frame;
        one_frame.clip_first = 0;
        one_frame.clip_stop = 100;
        one_frame.segments = {{0.0, 0.01}};
        const auto one_ord = resolveOperatorMaskOrdinals(one_frame, SourceFrameClock{0, 30.0});
        ASSERT_EQ(one_ord.size(), 1u);
        EXPECT_EQ(one_ord[0].first, 0u);
        EXPECT_TRUE(selectOperatorProbeOrdinals(one_ord).empty());

        // 2. Excluded middle interval and exact integer max_frames budget.
        OperatorMaskSpan excluded;
        excluded.clip_first = 0;
        excluded.clip_stop = 100;
        excluded.segments = {{0.0, 0.1}, {1.0, 1.2}};
        excluded.max_frames = 5;
        const auto exc_ord = resolveOperatorMaskOrdinals(excluded, SourceFrameClock{0, 30.0});
        ASSERT_EQ(exc_ord.size(), 5u);
        for (const auto& [ord, t] : exc_ord) {
            EXPECT_FALSE(ord > 3 && ord < 30) << "ordinal inside excluded gap: " << ord;
            (void)t;
        }
        const auto exc_probes = selectOperatorProbeOrdinals(exc_ord, 24);
        EXPECT_EQ(exc_probes.size(), 5u); // Never duplicates more probes than distinct frames.

        // 2b. Decoder observation eligibility must reject irregular timestamps outside kept
        // segments even when they round to an eligible ordinal, and must reject unselected
        // ordinals inside kept segments (e.g. skipped by density or max_frames).
        uint64_t matched_ord = 0;
        const SourceFrameClock clk{0, 30.0};
        // Frame 3 is at 0.100s (boundary of [0.0, 0.1]). An irregular timestamp at 0.112s
        // rounds to ordinal 3 (0.112*30 = 3.36) but lies outside [0.0, 0.1] -> MUST reject.
        EXPECT_FALSE(isOperatorObservationEligible(excluded, exc_ord, clk, 0.112, std::nullopt, matched_ord));
        // Frame 31 at 31/30 = 1.0333s lies inside [1.0, 1.2], but max_frames=5 excluded it -> MUST reject.
        EXPECT_FALSE(isOperatorObservationEligible(excluded, exc_ord, clk, 31.0 / 30.0, std::nullopt, matched_ord));
        // Exact eligible frame 30 at 1.000s -> MUST accept.
        EXPECT_TRUE(isOperatorObservationEligible(excluded, exc_ord, clk, 1.0, std::nullopt, matched_ord));
        EXPECT_EQ(matched_ord, 30u);

        // 3. Causal replay must never be overridden by findOperatorMasks.
        RigVideoOptions causal_reader;
        causal_reader.decoding.causal_replay = true;
        OperatorMaskSpan full_span;
        full_span.clip_first = 0;
        full_span.clip_stop = 60;
        full_span.segments = {{0.0, 2.0}};
        std::stop_source stop;
        const auto causal_res = findOperatorMasks(
            causal_reader, SourceFrameClock{0, 30.0}, full_span, {true, true}, stop.get_token());
        EXPECT_EQ(causal_res.status, OperatorMaskStatus::Off);
    }

    TEST(CaptureMaskSlamTest, ImageSequenceCaptureRangeConvertsThroughSourceOrdinalsAtCustomFps) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "CUDA is required by SLAM";
        const lfs::test::licht::TemporaryDirectory root("lfs-imgseq-clock");
        const auto images = root.path / "images";
        lfs::core::native_fs::create_directories(images);
        for (int i = 0; i < 24; ++i) {
            std::vector<uint8_t> rgb(64 * 64 * 3, static_cast<uint8_t>(40 + i * 7));
            ASSERT_TRUE(lfs::core::save_png(
                images / (std::format("{:05d}.png", i)), rgb.data(), 64, 64, 3, 8, 1));
        }
        const auto source = CaptureSource::open(images);
        ASSERT_EQ(source->kind(), CaptureSourceKind::ImageFolder);
        ASSERT_EQ(source->frameCount(0), 24u);
        // CaptureSource uses 2 FPS (image 10 = 5.0s, image 14 = 7.0s).
        ASSERT_NEAR(source->frameTime(0, 10), 5.0, 1e-6);
        ASSERT_NEAR(source->frameTime(0, 14), 7.0, 1e-6);

        // Run SLAM at 15 FPS with the CaptureSource range [image 10 .. image 14].
        // Previously 5.0s at 15 FPS sought to image 75 (> 24) and failed/dropped all frames.
        Options opts;
        opts.video = images;
        opts.capture_source = source;
        opts.target_fps = 15.0;
        opts.processing_width = 640;
        opts.realtime = false;
        opts.no_dense = true;
        opts.range.in_time = source->frameTime(0, 10);
        opts.range.out_time = source->frameTime(0, 14);
        ASSERT_EQ(source->selectFrames(opts.range), (std::vector<size_t>{10, 11, 12, 13, 14}));

        Session session;
        session.start(opts);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        auto state = session.snapshot();
        while (state->running && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            state = session.snapshot();
        }
        session.stop();
        ASSERT_EQ(state->phase, SlamPhase::Finished) << state->error;
        EXPECT_EQ(state->frames, 5u);
    }

    TEST(CaptureMaskSlamTest, PlanOperatorMaskSpansMatchesDecodeThroughFullyExcludedIntermediateClip) {
        // Three 1.0 s clips at 30 FPS (0..1 s, 1..2 s, 2..3 s), 10 FPS target, exclusion [0.99, 2.21],
        // and a 13-frame budget:
        //   - Clip 0 contributes 10 frames (0.0..0.9 s, ordinals 0, 3, ..., 27).
        //   - Clip 1 has ZERO kept segments; entering clip 1 at local_t = 0.0 (global 1.0) triggers
        //     an exclusion seek to 2.21 s inside clip 2 (seek_local = 0.21 s).
        //   - Clip 2 must select local ordinals 7, 10, 13 (NOT 9, 12, 15).
        std::vector<RigClipTimelineInfo> clips = {
            {.start_offset = 0.0, .start_frame = 0, .duration = 1.0, .fps = 30.0, .frame_count = 30},
            {.start_offset = 1.0, .start_frame = 30, .duration = 1.0, .fps = 30.0, .frame_count = 30},
            {.start_offset = 2.0, .start_frame = 60, .duration = 1.0, .fps = 30.0, .frame_count = 30},
        };
        lfs::io::CaptureRange range;
        range.in_time = 0.0;
        range.out_time = 3.0;
        range.excludeSpan(0.99, 2.21, 3.0);

        const auto spans = planOperatorMaskSpans(
            clips, range, /*total_duration=*/3.0, /*initial_seek_time=*/0.0,
            /*target_fps=*/10.0, /*maximum_frames=*/13);
        ASSERT_EQ(spans.size(), 3u);
        EXPECT_EQ(spans[0].eligible_frames, (std::vector<uint64_t>{0, 3, 6, 9, 12, 15, 18, 21, 24, 27}));
        EXPECT_TRUE(spans[1].eligible_frames.empty());
        EXPECT_EQ(spans[2].eligible_frames, (std::vector<uint64_t>{7, 10, 13}));

        // Verify direct RigClipSelectionState offline decode simulation produces the exact same sequence.
        RigClipSelectionState dec;
        dec.reset(clips, range, 3.0, 0.0, 10.0, /*is_realtime=*/false, /*max_frames=*/13);
        std::vector<std::pair<size_t, uint64_t>> decoded;
        while (!dec.reachedLimit() && dec.clip_index < clips.size()) {
            const size_t ci = dec.clip_index;
            bool jumped_or_stopped = false;
            for (uint64_t f = 0; f < clips[ci].frame_count; ++f) {
                const double local_t = double(f) / clips[ci].fps;
                if (local_t + 1e-6 < dec.local_next_time)
                    continue;
                const auto step = dec.evaluateFrame(local_t);
                if (step.decision == RigFrameDecision::Stop) {
                    jumped_or_stopped = true;
                    dec.clip_index = clips.size();
                    break;
                }
                if (step.decision == RigFrameDecision::JumpClip) {
                    jumped_or_stopped = true;
                    break;
                }
                if (step.decision == RigFrameDecision::Keep) {
                    decoded.emplace_back(ci, f);
                    if (dec.reachedLimit()) {
                        jumped_or_stopped = true;
                        dec.clip_index = clips.size();
                        break;
                    }
                }
            }
            if (!jumped_or_stopped && !dec.advanceToNextClip())
                break;
        }
        std::vector<std::pair<size_t, uint64_t>> planned;
        for (size_t ci = 0; ci < spans.size(); ++ci)
            for (const uint64_t ord : spans[ci].eligible_frames)
                planned.emplace_back(ci, ord);
        EXPECT_EQ(planned, decoded);
    }

    TEST(CaptureMaskSlamTest, PlanOperatorMaskSpansMatchesNonuniformPresentationTimestampsAndRejectsUnselectedFrame) {
        // 1. Real VFR container check: readRigPresentationTimes must match RigVideo::next() frame-for-frame
        //    on a real nonuniform-PTS MP4 (320x160 packed side-by-side, frames at 0, 1/60, 2/60, 0.3 s).
        const auto vfr_path = std::filesystem::path(__FILE__).parent_path() / "fixtures" / "panorama-vfr.mp4";
        if (lfs::core::native_fs::exists(vfr_path)) {
            RigVideoOptions ropts;
            ropts.cameras[0].path = vfr_path;
            ropts.cameras[0].video_stream_index = 0;
            ropts.cameras[1].path = vfr_path;
            ropts.cameras[1].video_stream_index = 0;
            ropts.packed_layout = PackedFisheyeLayout::SideBySide;
            ropts.processing_width_per_camera = 160;
            ropts.decoding.decoder = VideoDecoder::Software;
            const auto demux_times = readRigPresentationTimes(ropts);
            ASSERT_EQ(demux_times.size(), 4u);
            RigVideo reader(ropts);
            RigVideoFrame frame;
            std::vector<double> decoded_times;
            while (reader.next(frame, 0.0))
                decoded_times.push_back(frame.timestamp);
            ASSERT_EQ(decoded_times.size(), demux_times.size());
            for (size_t i = 0; i < demux_times.size(); ++i)
                EXPECT_NEAR(demux_times[i], decoded_times[i], 1e-6);

            // Skewed dual-stream pair straddling (target - min_margin): camera 1 offset by +50 us
            // so frame 1 sits at 1/60 s on cam 0 and 1/60 + 50 us on cam 1. Exact-mode decoding
            // must preserve synchronized pairing and reach frame 2 without throwing skew error.
            const lfs::test::licht::TemporaryDirectory skew_dir("lfs-rig-skew-cutoff");
            const auto cam1_copy = skew_dir.path / "cam1.mp4";
            ASSERT_TRUE(lfs::core::native_fs::copy_file(vfr_path, cam1_copy));
            RigVideoOptions skew_opts;
            skew_opts.cameras[0].path = vfr_path;
            skew_opts.cameras[0].video_stream_index = 0;
            skew_opts.cameras[0].source_to_rig_offset_ns = 0;
            skew_opts.cameras[1].path = cam1_copy;
            skew_opts.cameras[1].video_stream_index = 0;
            skew_opts.cameras[1].source_to_rig_offset_ns = 50000; // +50 us skew
            skew_opts.maximum_pair_skew_ns = 50000;
            skew_opts.processing_width_per_camera = 160;
            skew_opts.decoding.decoder = VideoDecoder::Software;
            const auto skew_times = readRigPresentationTimes(skew_opts);
            ASSERT_EQ(skew_times.size(), 4u);
            const double target_t = skew_times[2];
            // Place (target_t - min_margin) squarely between cam0 frame 1 (1/60) and cam1 frame 1 (1/60 + 50 us).
            const double straddling_cutoff = (1.0 / 60.0) + 25e-6;
            const double straddling_margin = target_t - straddling_cutoff;
            RigVideo skew_reader(skew_opts);
            RigVideoFrame target_frame;
            ASSERT_TRUE(decodeOperatorTargetFrame(
                skew_reader, target_t, straddling_margin, /*exact_timestamps=*/true, target_frame));
            EXPECT_NEAR(target_frame.timestamp, target_t, 1e-9);
        }

        // 2. Nonuniform PTS perturbation on the 3-clip fixture:
        //    Give clip 2 local frame 10 a presentation timestamp of 0.331333 instead of 0.333333.
        //    After selecting frame 7 (0.233333), next_time = 0.332333 skips frame 10 and selects 7, 11, 14.
        //    Planner must match decode (7, 11, 14) and detector eligibility must reject frame 10 (0.331333).
        auto make_uniform = [](const size_t n, const double fps) {
            std::vector<double> t(n);
            for (size_t i = 0; i < n; ++i)
                t[i] = double(i) / fps;
            return t;
        };
        std::vector<RigClipTimelineInfo> clips = {
            {.start_offset = 0.0, .start_frame = 0, .duration = 1.0, .fps = 30.0, .frame_count = 30, .frame_times = make_uniform(30, 30.0)},
            {.start_offset = 1.0, .start_frame = 30, .duration = 1.0, .fps = 30.0, .frame_count = 30, .frame_times = make_uniform(30, 30.0)},
            {.start_offset = 2.0, .start_frame = 60, .duration = 1.0, .fps = 30.0, .frame_count = 30, .frame_times = make_uniform(30, 30.0)},
        };
        clips[2].frame_times[10] = 0.331333;

        lfs::io::CaptureRange range;
        range.in_time = 0.0;
        range.out_time = 3.0;
        range.excludeSpan(0.99, 2.21, 3.0);

        const auto spans = planOperatorMaskSpans(
            clips, range, /*total_duration=*/3.0, /*initial_seek_time=*/0.0,
            /*target_fps=*/10.0, /*maximum_frames=*/13);
        ASSERT_EQ(spans.size(), 3u);
        EXPECT_TRUE(spans[2].exact_timestamps);
        EXPECT_EQ(spans[2].eligible_frames, (std::vector<uint64_t>{7, 11, 14}));

        const SourceFrameClock clip2_clock{60, 30.0};
        const auto eligible = resolveOperatorMaskOrdinals(spans[2], clip2_clock);
        ASSERT_EQ(eligible.size(), 3u);

        uint64_t global_ord = 0;
        // Perturbed unselected frame 10 must be rejected even without reader_source_frame_index.
        EXPECT_FALSE(isOperatorObservationEligible(
            spans[2], eligible, clip2_clock, /*timestamp=*/0.331333, std::nullopt, global_ord));
        // Selected frames 7, 11, 14 must be accepted at their exact presentation timestamps.
        EXPECT_TRUE(isOperatorObservationEligible(
            spans[2], eligible, clip2_clock, clips[2].frame_times[7], std::nullopt, global_ord));
        EXPECT_EQ(global_ord, 67u);
        EXPECT_TRUE(isOperatorObservationEligible(
            spans[2], eligible, clip2_clock, clips[2].frame_times[11], std::nullopt, global_ord));
        EXPECT_EQ(global_ord, 71u);
        EXPECT_TRUE(isOperatorObservationEligible(
            spans[2], eligible, clip2_clock, clips[2].frame_times[14], std::nullopt, global_ord));
        EXPECT_EQ(global_ord, 74u);

        // 3. Adjacent distinct 90 kHz PTS values (11.111 us apart: PTS 8909 = 0.098988889 s vs
        //    selected PTS 8910 = 0.099000000 s) must not collide under exact nanosecond matching.
        const auto pts90k = [](const int64_t pts) {
            return double((pts * 1000000000LL + 45000LL) / 90000LL) * 1e-9;
        };
        std::vector<RigClipTimelineInfo> vfr_clips = {{
            .start_offset = 0.0,
            .start_frame = 0,
            .duration = 0.3,
            .fps = 30.0,
            .frame_count = 7,
            .frame_times = {pts90k(0), pts90k(3000), pts90k(6000), pts90k(8909),
                            pts90k(8910), pts90k(12000), pts90k(18000)},
        }};
        lfs::io::CaptureRange full_vfr;
        full_vfr.in_time = 0.0;
        full_vfr.out_time = 0.3;
        const auto vfr_spans = planOperatorMaskSpans(
            vfr_clips, full_vfr, /*total_duration=*/0.3, /*initial_seek_time=*/0.0,
            /*target_fps=*/10.0, /*maximum_frames=*/0);
        ASSERT_EQ(vfr_spans.size(), 1u);
        EXPECT_TRUE(vfr_spans[0].exact_timestamps);
        EXPECT_EQ(vfr_spans[0].eligible_frames, (std::vector<uint64_t>{0, 4, 6}));
        const SourceFrameClock vfr_clock{0, 30.0};
        const auto vfr_eligible = resolveOperatorMaskOrdinals(vfr_spans[0], vfr_clock);
        EXPECT_FALSE(isOperatorObservationEligible(
            vfr_spans[0], vfr_eligible, vfr_clock, pts90k(8909), std::nullopt, global_ord));
        EXPECT_FALSE(isOperatorObservationEligible(
            vfr_spans[0], vfr_eligible, vfr_clock, 0.0989995, std::nullopt, global_ord));
        EXPECT_TRUE(isOperatorObservationEligible(
            vfr_spans[0], vfr_eligible, vfr_clock, pts90k(8910), std::nullopt, global_ord));
        EXPECT_EQ(global_ord, 4u);
    }

    TEST(CaptureMaskSlamTest, RigVideoResyncsDualStreamKeyframesAfterSeek) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "CUDA device unavailable";

        // Nonzero seek landing two dual-stream H.264 cameras on DIFFERENT keyframes (500 ms apart)
        // plus +50 us camera skew: cam0 has keyframes at 0.0 s and 1.0 s (rig 0.0 s, 1.0 s), while
        // cam1 has offset -0.5 s + 50 us so its keyframes sit at rig -0.5 s and 0.5 s. Seeking to
        // 1.05 s lands cam0 at rig 1.0 s and cam1 at rig 0.5 s; exact-mode decoding must resync the
        // lagging stream across keyframes and reach target 1.10 s + 50 us with exact nanosecond match.
        const lfs::test::licht::TemporaryDirectory gop_dir("lfs-rig-keyframe-seek");
        const auto cam0_path = gop_dir.path / "cam0.mp4";
        const auto cam1_path = gop_dir.path / "cam1.mp4";
        constexpr int kW = 160, kH = 160, kFrames = 60;
        lfs::io::video::VideoExportOptions enc_opts;
        enc_opts.preset = lfs::io::video::VideoPreset::CUSTOM;
        enc_opts.width = kW;
        enc_opts.height = kH;
        enc_opts.framerate = 30;
        lfs::io::video::VideoEncoder encoder;
        ASSERT_TRUE(encoder.open(cam0_path, enc_opts).has_value());
        std::vector<float> rgb(size_t(kW) * kH * 3);
        for (int f = 0; f < kFrames; ++f) {
            const float r = float((f * 7) & 0xff) / 255.0f;
            const float g = float((f * 13) & 0xff) / 255.0f;
            const float b = float((f * 19) & 0xff) / 255.0f;
            for (size_t px = 0; px < size_t(kW) * kH; ++px) {
                rgb[px * 3 + 0] = r;
                rgb[px * 3 + 1] = g;
                rgb[px * 3 + 2] = b;
            }
            const auto gpu_frame = lfs::core::Tensor::from_vector(
                                       rgb, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU)
                                       .to(lfs::core::Device::CUDA);
            const auto ok = encoder.writeFrameGpu(gpu_frame.ptr<float>(), kW, kH, gpu_frame.stream());
            ASSERT_TRUE(ok.has_value()) << ok.error();
        }
        ASSERT_TRUE(encoder.close().has_value());
        ASSERT_TRUE(lfs::core::native_fs::copy_file(cam0_path, cam1_path));

        RigVideoOptions gop_opts;
        gop_opts.cameras[0].path = cam0_path;
        gop_opts.cameras[0].video_stream_index = 0;
        gop_opts.cameras[0].source_to_rig_offset_ns = 0;
        gop_opts.cameras[1].path = cam1_path;
        gop_opts.cameras[1].video_stream_index = 0;
        gop_opts.cameras[1].source_to_rig_offset_ns = -500000000LL + 50000LL; // -0.5 s + 50 us skew
        gop_opts.rig_time_origin_ns = 0;
        gop_opts.maximum_pair_skew_ns = 50000;
        gop_opts.processing_width_per_camera = kW;
        gop_opts.decoding.decoder = VideoDecoder::Software;
        const auto gop_times = readRigPresentationTimes(gop_opts);
        ASSERT_EQ(gop_times.size(), 45u);
        const double seek_target = gop_times[33];
        ASSERT_NEAR(seek_target, 1.1 + 50e-6, 1e-6);

        RigVideo gop_reader(gop_opts);
        gop_reader.seek(std::max(0.0, seek_target - 0.5 / 30.0));
        RigVideoFrame sought;
        ASSERT_TRUE(decodeOperatorTargetFrame(
            gop_reader, seek_target, 0.25 / 30.0, /*exact_timestamps=*/true, sought));
        EXPECT_NEAR(sought.timestamp, seek_target, 1e-9);
        EXPECT_EQ(sought.pair_skew_ns, 50000);
    }

    TEST(CaptureMaskSlamTest, SwappedDualLensSpansMapAllMaskLayersConsistently) {
        using namespace lfs::slam;
        CaptureMaskSpec spec;
        spec.ensureLensCount(2);

        // Source lens 0 has automatic operator mask + frame unmask (user erased operator on frame 12).
        // Source lens 1 has static paint mask (bottom half) and no automatic mask.
        CaptureMaskSpec::AutomaticMask auto_mask;
        auto_mask.frame = 12;
        auto_mask.clip_first = 10;
        auto_mask.clip_stop = 20;
        auto_mask.masked.assign(CaptureMaskSpec::kAutomaticWords, ~uint64_t{0}); // All masked
        spec.automatic_masks[0].push_back(auto_mask);

        auto frame_unmask = lfs::core::Tensor::full({16, 16}, 255.0f, lfs::core::Device::CPU).to(lfs::core::DataType::UInt8);
        spec.frame_valid_masks[0][12].unmask = frame_unmask;

        auto static_mask_l1 = lfs::core::Tensor::full({16, 16}, 0.0f, lfs::core::Device::CPU).to(lfs::core::DataType::UInt8);
        spec.static_lens_valid_mask[1] = static_mask_l1;

        // Clip [10, 20) is swapped by fixed calibration ({1, 0}):
        // calibrated lens 1 corresponds to source lens 0, calibrated lens 0 corresponds to source lens 1.
        spec.swapped_dual_lens_spans.push_back({10, 20});

        const auto cloned = spec.clone();
        ASSERT_EQ(cloned.swapped_dual_lens_spans.size(), 1u);
        EXPECT_EQ(cloned.sourceLensFor(1, 12), 0u);
        EXPECT_EQ(cloned.sourceLensFor(0, 12), 1u);
        EXPECT_EQ(cloned.sourceLensFor(0, 5), 0u); // Outside swapped clip stays unswapped.

        // Calibrated lens 1 at frame 12 reads source lens 0 automatic mask AND source lens 0 frame_unmask,
        // so user erasure on source lens 0 clears the operator on calibrated lens 1.
        const auto native_l1 = cloned.composeNativeValidMask(1, 12, 16, 16, {});
        ASSERT_TRUE(native_l1.is_valid());
        EXPECT_EQ(native_l1.ptr<uint8_t>()[0], 255);
        EXPECT_TRUE(cloned.isPixelValid(1, 12, 0.5, 0.5));

        // Calibrated lens 1 at frame 15 (no user unmask) is still masked by source lens 0 automatic mask.
        EXPECT_FALSE(cloned.isPixelValid(1, 15, 0.5, 0.5));

        // Calibrated lens 0 at frame 12 reads source lens 1 static mask (all masked).
        const auto native_l0 = cloned.composeNativeValidMask(0, 12, 16, 16, {});
        ASSERT_TRUE(native_l0.is_valid());
        EXPECT_EQ(native_l0.ptr<uint8_t>()[0], 0);
        EXPECT_FALSE(cloned.isPixelValid(0, 12, 0.5, 0.5));

        // When automatic_masks_in_calibrated_order is true (internal maskOperator after calibration),
        // automatic masks index directly by calibrated lens while user unmask still maps through sourceLensFor.
        auto calibrated_auto = spec.clone();
        calibrated_auto.automatic_masks[0].clear();
        calibrated_auto.automatic_masks[1].push_back(auto_mask);
        calibrated_auto.automatic_masks_in_calibrated_order = true;
        EXPECT_TRUE(calibrated_auto.isPixelValid(1, 12, 0.5, 0.5));  // Source lens 0 unmask clears calibrated lens 1 auto mask.
        EXPECT_FALSE(calibrated_auto.isPixelValid(1, 15, 0.5, 0.5)); // Un-erased frame stays masked on calibrated lens 1.

        // Fewer than 3 eligible frames must return Failed (never falsely NotFound).
        OperatorMaskSpan tiny_span;
        tiny_span.clip_first = 0;
        tiny_span.eligible_frames = {0, 1};
        RigVideoOptions tiny_opts;
        const auto tiny_res = findOperatorMasks(
            tiny_opts, SourceFrameClock{0, 30.0}, tiny_span, {true, true}, {},
            std::function<void(const OperatorMaskProgress&)>{});
        EXPECT_EQ(tiny_res.status, OperatorMaskStatus::Failed);
    }

    TEST(CaptureMaskSlamTest, AddStaticLensMaskFromFileCombinesAdditively) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_capture_mask_additive_test";
        std::filesystem::create_directories(dir);
        struct Cleanup {
            std::filesystem::path p;
            ~Cleanup() {
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
            }
        } cleanup{dir};

        // Mask A (8x8): left half masked (0), right half kept (255).
        std::vector<uint8_t> mask_a(8 * 8, 255);
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 4; ++x)
                mask_a[size_t(y * 8 + x)] = 0;
        // Mask B (16x16): top half masked (0), bottom half kept (255).
        std::vector<uint8_t> mask_b(16 * 16, 255);
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 16; ++x)
                mask_b[size_t(y * 16 + x)] = 0;

        const auto path_a = dir / "mask_a.png";
        const auto path_b = dir / "mask_b.png";
        ASSERT_TRUE(lfs::core::save_png(path_a, mask_a.data(), 8, 8, 1, 8, 0));
        ASSERT_TRUE(lfs::core::save_png(path_b, mask_b.data(), 16, 16, 1, 8, 0));

        CaptureMaskSpec spec;
        ASSERT_TRUE(spec.addStaticLensMaskFromFile(0, path_a));
        ASSERT_TRUE(spec.addStaticLensMaskFromFile(0, path_b));
        EXPECT_TRUE(spec.hasExternalMasksForLens(0));
        EXPECT_FALSE(spec.hasExternalMasksForLens(1));

        // Only bottom-right quadrant (u > 0.5, v > 0.5) remains valid.
        EXPECT_FALSE(spec.isPixelValid(0, 0, 0.25, 0.25)); // masked by both
        EXPECT_FALSE(spec.isPixelValid(0, 0, 0.25, 0.75)); // masked by A
        EXPECT_FALSE(spec.isPixelValid(0, 0, 0.75, 0.25)); // masked by B
        EXPECT_TRUE(spec.isPixelValid(0, 0, 0.75, 0.75));  // kept by both

        // Stacking different resolutions must be order-independent (associative).
        const std::vector<uint8_t> m2{0, 255};
        const std::vector<uint8_t> m3{255, 255, 255};
        const std::vector<uint8_t> m4{255, 255, 255, 255};
        const auto p2 = dir / "w2.png";
        const auto p3 = dir / "w3.png";
        const auto p4 = dir / "w4.png";
        ASSERT_TRUE(lfs::core::save_png(p2, m2.data(), 2, 1, 1, 8, 0));
        ASSERT_TRUE(lfs::core::save_png(p3, m3.data(), 3, 1, 1, 8, 0));
        ASSERT_TRUE(lfs::core::save_png(p4, m4.data(), 4, 1, 1, 8, 0));

        CaptureMaskSpec order_234, order_243;
        ASSERT_TRUE(order_234.addStaticLensMaskFromFile(0, p2));
        ASSERT_TRUE(order_234.addStaticLensMaskFromFile(0, p3));
        ASSERT_TRUE(order_234.addStaticLensMaskFromFile(0, p4));
        ASSERT_TRUE(order_243.addStaticLensMaskFromFile(0, p2));
        ASSERT_TRUE(order_243.addStaticLensMaskFromFile(0, p4));
        ASSERT_TRUE(order_243.addStaticLensMaskFromFile(0, p3));

        const auto nat_234 = order_234.composeNativeValidMask(0, 0, 4, 1, {});
        const auto nat_243 = order_243.composeNativeValidMask(0, 0, 4, 1, {});
        ASSERT_TRUE(nat_234.is_valid() && nat_243.is_valid());
        const std::vector<uint8_t> expected_4{0, 0, 255, 255};
        EXPECT_EQ(std::vector<uint8_t>(nat_234.ptr<uint8_t>(), nat_234.ptr<uint8_t>() + 4), expected_4);
        EXPECT_EQ(std::vector<uint8_t>(nat_243.ptr<uint8_t>(), nat_243.ptr<uint8_t>() + 4), expected_4);
        EXPECT_EQ(order_234.composeLowresValidMask(0, 0, 4, 1, {}), expected_4);
        EXPECT_EQ(order_243.composeLowresValidMask(0, 0, 4, 1, {}), expected_4);
    }

    TEST(CaptureMaskSlamTest, ResolveSlamCameraMaskTargetValidatesLensCountAndAmbiguity) {
        // 2-lens dual-fisheye capture.
        EXPECT_EQ(resolveSlamCameraMaskTarget("lens0", 2).value(), 0u);
        EXPECT_EQ(resolveSlamCameraMaskTarget("cam1", 2).value(), 1u);
        EXPECT_EQ(resolveSlamCameraMaskTarget("front", 2).value(), 0u);
        EXPECT_EQ(resolveSlamCameraMaskTarget("back", 2).value(), 1u);
        EXPECT_FALSE(resolveSlamCameraMaskTarget("lens17", 2).has_value());
        EXPECT_FALSE(resolveSlamCameraMaskTarget("2", 2).has_value());

        // 1-lens mono capture rejects lens1 / back / right.
        EXPECT_EQ(resolveSlamCameraMaskTarget("0", 1).value(), 0u);
        EXPECT_EQ(resolveSlamCameraMaskTarget("lens0", 1).value(), 0u);
        EXPECT_FALSE(resolveSlamCameraMaskTarget("lens1", 1).has_value());
        EXPECT_FALSE(resolveSlamCameraMaskTarget("back", 1).has_value());

        // Multi-camera rig: unique stem matches, shared parent directory is rejected as ambiguous.
        const std::vector<std::string> names{"sensor_left", "sensor_right"};
        const std::vector<std::filesystem::path> paths{
            std::filesystem::path("/capture/rig/camA.mp4"),
            std::filesystem::path("/capture/rig/camB.mp4"),
        };
        EXPECT_EQ(resolveSlamCameraMaskTarget("sensor_left", 2, names, paths).value(), 0u);
        EXPECT_EQ(resolveSlamCameraMaskTarget("camB", 2, names, paths).value(), 1u);
        const auto ambiguous = resolveSlamCameraMaskTarget("rig", 2, names, paths);
        EXPECT_FALSE(ambiguous.has_value());
    }

    TEST(CaptureMaskSlamTest, PhotometricFisheyeApertureRejectsDarkBezelAndIsolatedDarkObject) {
        constexpr int kSide = 256;
        constexpr double cx = 128.0, cy = 128.0;
        auto make_image = [&](auto pixel_fn) {
            std::vector<uint8_t> rgb(static_cast<size_t>(kSide * kSide * 3), 0);
            for (int y = 0; y < kSide; ++y) {
                for (int x = 0; x < kSide; ++x) {
                    const double r = std::hypot(double(x) - cx, double(y) - cy);
                    const double phi = std::atan2(double(y) - cy, double(x) - cx);
                    const uint8_t v = pixel_fn(r, phi);
                    const size_t off = (static_cast<size_t>(y) * kSide + x) * 3u;
                    rgb[off + 0] = v;
                    rgb[off + 1] = v;
                    rgb[off + 2] = v;
                }
            }
            return rgb;
        };

        // 1. Bright scene out to r=118 with a mechanical dark bezel (luma=22..25) extending to r=134
        // (diagonal flares > 20 that fooled naive r95 > 20 detection).
        const auto bezel_img = make_image([](double r, double) -> uint8_t {
            if (r <= 118.0)
                return 140;
            if (r <= 134.0)
                return 23; // Dark mechanical bezel, still > 20
            return 0;
        });
        const auto r_bezel = detectPhotometricFisheyeApertureRadius(bezel_img.data(), kSide, kSide, cx, cy, 0.012);
        ASSERT_TRUE(r_bezel.has_value());
        EXPECT_LT(*r_bezel, 118.5);
        EXPECT_GT(*r_bezel, 110.0);

        // 2. Clean fisheye circle out to r=120 with an isolated dark car occupying one 45-deg sector at r=95..120:
        // multi-sector consensus must NOT shrink the circle to r=95!
        const auto car_img = make_image([](double r, double phi) -> uint8_t {
            if (r > 120.0)
                return 0;
            if (r >= 95.0 && phi >= 0.0 && phi <= 0.75)
                return 10; // Dark object in one sector
            return 145;
        });
        const auto r_car = detectPhotometricFisheyeApertureRadius(car_img.data(), kSide, kSide, cx, cy, 0.012);
        ASSERT_TRUE(r_car.has_value());
        EXPECT_GT(*r_car, 114.0);
        EXPECT_LT(*r_car, 121.0);

        // 3. Full-frame bright pinhole (bright corners) returns nullopt.
        const auto pinhole_img = make_image([](double, double) -> uint8_t { return 120; });
        EXPECT_FALSE(detectPhotometricFisheyeApertureRadius(pinhole_img.data(), kSide, kSide, cx, cy, 0.012).has_value());

        // 4. Night / uniformly dark fisheye scene must abstain rather than misclassifying valid dark pixels as bezel.
        const auto night_img = make_image([](double r, double) -> uint8_t {
            return r <= 120.0 ? uint8_t{22} : uint8_t{0};
        });
        EXPECT_FALSE(detectPhotometricFisheyeApertureRadius(night_img.data(), kSide, kSide, cx, cy, 0.012).has_value());

        // 5. Half-sky (saturated bright top) + half-ground (vignetted bottom) with hard baffle at r=134:
        // per-sector normalized transmission must detect the true usable radius around r=120..124, not 134.
        const auto sky_ground_img = make_image([](double r, double phi) -> uint8_t {
            const bool is_sky = (phi < 0.0); // upper hemisphere
            if (r > 134.0)
                return 0;
            if (r <= 120.0)
                return is_sky ? uint8_t{235} : uint8_t{110};
            // Vignetting drop between r=120 and r=134 (sky stays clipped longer than ground)
            return is_sky ? uint8_t{180} : uint8_t{25};
        });
        const auto r_sg = detectPhotometricFisheyeApertureRadius(sky_ground_img.data(), kSide, kSide, cx, cy, 0.012);
        ASSERT_TRUE(r_sg.has_value());
        EXPECT_LE(*r_sg, 125.5);
        EXPECT_GT(*r_sg, 114.0);
    }

    TEST(CaptureMaskSlamTest, OperatorTrackingTargetsSampleAtTwoHzAcrossOneSecondKeyframes) {
        std::vector<std::pair<uint64_t, double>> eligible;
        for (uint64_t f = 0; f <= 300; ++f) {
            eligible.emplace_back(f, static_cast<double>(f) / 30.0); // 10 seconds at 30 fps
        }
        std::vector<double> keyframes;
        for (int s = 0; s <= 10; ++s) {
            keyframes.push_back(static_cast<double>(s)); // 1-second GOP keyframes
        }
        const auto targets = selectOperatorTrackingTargets(eligible, {}, keyframes);
        ASSERT_GE(targets.size(), 19u); // ~2 Hz across 10s (21 targets) instead of collapsing to 11 (1 Hz)
        double max_gap = 0.0;
        for (size_t i = 1; i < targets.size(); ++i) {
            max_gap = std::max(max_gap, targets[i].second - targets[i - 1].second);
        }
        EXPECT_LE(max_gap, 0.60);

        // 25 FPS unindexed stream must stay phase-locked to 0.5s grid (no cumulative drift).
        std::vector<std::pair<uint64_t, double>> eligible25;
        for (uint64_t f = 0; f <= 250; ++f) {
            eligible25.emplace_back(f, static_cast<double>(f) / 25.0);
        }
        const auto targets25 = selectOperatorTrackingTargets(eligible25, {}, {});
        ASSERT_EQ(targets25.size(), 21u);
        for (size_t i = 0; i < targets25.size(); ++i) {
            EXPECT_NEAR(targets25[i].second, 0.5 * static_cast<double>(i), 0.025);
        }
    }

    TEST(CaptureMaskSlamTest, PartialOperatorFootRecoveredOnExactFrame) {
        auto make_packed = [](const uint64_t frame,
                              const std::vector<std::pair<double, double>>& masked_uvs,
                              const uint64_t clip_first,
                              const uint64_t clip_stop,
                              const uint64_t max_gap,
                              const CaptureMaskSpec::AutomaticMaskState state =
                                  CaptureMaskSpec::AutomaticMaskState::Detected) {
            CaptureMaskSpec::AutomaticMask entry;
            entry.frame = frame;
            entry.clip_first = clip_first;
            entry.clip_stop = clip_stop;
            entry.max_gap = max_gap;
            entry.state = state;
            entry.masked.assign(CaptureMaskSpec::kAutomaticWords, 0);
            constexpr int side = CaptureMaskSpec::kAutomaticSide;
            for (const auto& [u, v] : masked_uvs) {
                const int cx = std::clamp(int(std::lround(u * side)), 0, side - 1);
                const int cy = std::clamp(int(std::lround(v * side)), 0, side - 1);
                for (int dy = -3; dy <= 3; ++dy) {
                    for (int dx = -3; dx <= 3; ++dx) {
                        const int x = std::clamp(cx + dx, 0, side - 1);
                        const int y = std::clamp(cy + dy, 0, side - 1);
                        const size_t bit = size_t(y) * size_t(side) + size_t(x);
                        entry.masked[bit / 64] |= (uint64_t{1} << (bit % 64));
                    }
                }
            }
            return entry;
        };

        // Equidistant 190-deg circular fisheye with nadir along +Y:
        //  - 0 deg from nadir (theta = 90 deg): v = 0.5 + 0.455 * (90 / 95) = 0.93105
        //  - 15 deg from nadir (theta = 75 deg): v = 0.5 + 0.455 * (75 / 95) = 0.85921 (shoe inside 20 deg zone)
        //  - 45 deg from nadir (theta = 45 deg): v = 0.5 + 0.455 * (45 / 95) = 0.71553 (road/scene outside 20 deg zone)
        constexpr double kNadirU = 0.50;
        constexpr double kNadirInnerV = 0.931;
        constexpr double kShoe15DegV = 0.859;
        constexpr double kOuter45DegV = 0.716;
        constexpr double kTorsoU = 0.50;
        constexpr double kTorsoV = 0.885;

        CaptureMaskSpec spec;
        spec.automatic_masks[0] = {
            make_packed(100, {{kTorsoU, kTorsoV}, {kNadirU, kShoe15DegV}}, 0, 300, 20),
            make_packed(115, {{kTorsoU, kTorsoV}, {kNadirU, kShoe15DegV}, {kNadirU, kOuter45DegV}}, 0, 300, 20),
            // Exact frame 130 has a partial silhouette that dropped the shoe at 15 deg from nadir.
            make_packed(130, {{kTorsoU, kTorsoV}}, 0, 300, 20),
            // Frame 145 simulates an empty-segmentation dropout while persistent operator exists.
            make_packed(145, {}, 0, 300, 20, CaptureMaskSpec::AutomaticMaskState::EmptySegmentation),
            make_packed(160, {{kTorsoU, kTorsoV}, {kNadirU, kShoe15DegV}}, 0, 300, 20),
            // Frame 175 explicitly marks confirmed operator absence.
            make_packed(175, {}, 0, 300, 20, CaptureMaskSpec::AutomaticMaskState::ConfirmedAbsent),
        };

        // 1. Without valid gravity OR without persistent operator confirmation, fallback MUST stay disabled
        //    (protecting mounted rigs, vehicles, drones, room scans, and Tersus LiDAR captures).
        spec.configureAutomaticNadirFallback(0, /*valid_gravity=*/false, /*persistent_operator_confirmed=*/true,
                                             {0.0, 1.0, 0.0}, 190.0, 0.5, 0.5, 0.455);
        EXPECT_FALSE(spec.automatic_nadir_fallback[0].enabled);
        EXPECT_TRUE(spec.isPixelValid(0, 130, kNadirU, kShoe15DegV));
        EXPECT_TRUE(spec.isPixelValid(0, 130, kNadirU, kNadirInnerV));

        spec.configureAutomaticNadirFallback(0, /*valid_gravity=*/true, /*persistent_operator_confirmed=*/false,
                                             {0.0, 1.0, 0.0}, 190.0, 0.5, 0.5, 0.455);
        EXPECT_FALSE(spec.automatic_nadir_fallback[0].enabled);
        EXPECT_TRUE(spec.isPixelValid(0, 130, kNadirU, kShoe15DegV));

        // 2. With BOTH valid gravity AND persistent operator confirmed:
        spec.configureAutomaticNadirFallback(0, /*valid_gravity=*/true, /*persistent_operator_confirmed=*/true,
                                             {0.0, 1.0, 0.0}, 190.0, 0.5, 0.5, 0.455, 10.0, 20.0);
        ASSERT_TRUE(spec.automatic_nadir_fallback[0].enabled);

        // Exact frame 130: inner 10 deg nadir excluded, missed shoe at 15 deg RECOVERED from +/-2 neighbors,
        // and outer scene pixel at 45 deg (masked only on frame 115) stays valid!
        EXPECT_FALSE(spec.isPixelValid(0, 130, kNadirU, kNadirInnerV));
        EXPECT_FALSE(spec.isPixelValid(0, 130, kNadirU, kShoe15DegV));
        EXPECT_TRUE(spec.isPixelValid(0, 130, kNadirU, kOuter45DegV));

        // Verify composeNativeValidMask and composeLowresValidMask agree with isPixelValid on frame 130.
        const auto native = spec.composeNativeValidMask(0, 130, 512, 512, {});
        ASSERT_TRUE(native.is_valid());
        const auto* np = native.ptr<uint8_t>();
        EXPECT_EQ(np[size_t(int(kNadirInnerV * 512)) * 512 + size_t(int(kNadirU * 512))], 0);
        EXPECT_EQ(np[size_t(int(kShoe15DegV * 512)) * 512 + size_t(int(kNadirU * 512))], 0);
        EXPECT_EQ(np[size_t(int(kOuter45DegV * 512)) * 512 + size_t(int(kNadirU * 512))], 255);

        const auto lowres = spec.composeLowresValidMask(0, 130, 256, 256, {});
        ASSERT_EQ(lowres.size(), size_t(256 * 256));
        EXPECT_EQ(lowres[size_t(int(kShoe15DegV * 256)) * 256 + size_t(int(kNadirU * 256))], 0);
        EXPECT_EQ(lowres[size_t(int(kOuter45DegV * 256)) * 256 + size_t(int(kNadirU * 256))], 255);

        // EmptySegmentation on frame 145 bridges across neighbors (130, 160), recovering torso & shoe.
        EXPECT_FALSE(spec.isPixelValid(0, 145, kTorsoU, kTorsoV));
        EXPECT_FALSE(spec.isPixelValid(0, 145, kNadirU, kShoe15DegV));

        // ConfirmedAbsent on frame 175 is respected and does NOT synthesize a mask.
        EXPECT_TRUE(spec.isPixelValid(0, 175, kTorsoU, kTorsoV));
        EXPECT_TRUE(spec.isPixelValid(0, 175, kNadirU, kNadirInnerV));
        EXPECT_TRUE(spec.isPixelValid(0, 175, kNadirU, kShoe15DegV));
    }

    TEST(CaptureMaskSlamTest, NadirFallbackPreservesManualRestoreAndClipBounds) {
        auto make_packed = [](const uint64_t frame,
                              const std::vector<std::pair<double, double>>& masked_uvs,
                              const uint64_t clip_first,
                              const uint64_t clip_stop,
                              const uint64_t max_gap) {
            CaptureMaskSpec::AutomaticMask entry;
            entry.frame = frame;
            entry.clip_first = clip_first;
            entry.clip_stop = clip_stop;
            entry.max_gap = max_gap;
            entry.masked.assign(CaptureMaskSpec::kAutomaticWords, 0);
            constexpr int side = CaptureMaskSpec::kAutomaticSide;
            for (const auto& [u, v] : masked_uvs) {
                const int cx = std::clamp(int(std::lround(u * side)), 0, side - 1);
                const int cy = std::clamp(int(std::lround(v * side)), 0, side - 1);
                for (int dy = -3; dy <= 3; ++dy) {
                    for (int dx = -3; dx <= 3; ++dx) {
                        const int x = std::clamp(cx + dx, 0, side - 1);
                        const int y = std::clamp(cy + dy, 0, side - 1);
                        const size_t bit = size_t(y) * size_t(side) + size_t(x);
                        entry.masked[bit / 64] |= (uint64_t{1} << (bit % 64));
                    }
                }
            }
            return entry;
        };

        constexpr double kNadirU = 0.50;
        constexpr double kNadirInnerV = 0.931;
        constexpr double kShoe15DegV = 0.859;
        constexpr double kOutsideApertureV = 0.985; // r = 0.485 > 0.455 aperture boundary.

        CaptureMaskSpec spec;
        // Clip A [0, 200): frames 170 and 185 mask the shoe at 15 deg from nadir.
        // Clip B [200, 400): frame 210 does NOT mask the shoe; frame 260 masks the shoe but exceeds max_gap=20.
        spec.automatic_masks[0] = {
            make_packed(170, {{kNadirU, kShoe15DegV}}, 0, 200, 20),
            make_packed(185, {{kNadirU, kShoe15DegV}}, 0, 200, 20),
            make_packed(210, {{0.50, 0.70}}, 200, 400, 20),
            make_packed(260, {{kNadirU, kShoe15DegV}}, 200, 400, 20),
        };
        spec.configureAutomaticNadirFallback(0, /*valid_gravity=*/true, /*persistent_operator_confirmed=*/true,
                                             {0.0, 1.0, 0.0}, 190.0, 0.5, 0.5, 0.455, 10.0, 20.0);
        ASSERT_TRUE(spec.automatic_nadir_fallback[0].enabled);

        // 1. Clip boundary isolation: Clip A (frame 185) MUST NOT bleed across clip boundary [200, 400)
        //    into Clip B frame 210, and gap-bounded neighbor frame 260 (gap 50 > max_gap 20) MUST NOT bleed either.
        EXPECT_TRUE(spec.isPixelValid(0, 210, kNadirU, kShoe15DegV));
        // Inner 10 deg nadir cone still applies inside Clip B on covered frame 210.
        EXPECT_FALSE(spec.isPixelValid(0, 210, kNadirU, kNadirInnerV));

        // 2. Lens aperture boundary: pixels outside radius_norm=0.455 MUST NOT be set in nadir masks.
        constexpr int side = CaptureMaskSpec::kAutomaticSide;
        const size_t outside_bit =
            size_t(int(kOutsideApertureV * side)) * size_t(side) + size_t(int(kNadirU * side));
        EXPECT_EQ((spec.automatic_nadir_fallback[0].inner_mask[outside_bit / 64] >> (outside_bit % 64)) & 1u, 0u);
        EXPECT_EQ((spec.automatic_nadir_fallback[0].temporal_zone_mask[outside_bit / 64] >> (outside_bit % 64)) & 1u, 0u);

        // 3. Manual user restoration (unmask) MUST override both inner-10-deg nadir exclusion and 20-deg
        //    temporal union while preserving the optical base lens circle floor.
        auto unmask = lfs::core::Tensor::zeros({64, 64}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memset(unmask.ptr<uint8_t>(), 255, unmask.numel());
        spec.frame_valid_masks[0][185].unmask = unmask;

        const auto base_circle = buildFisheyeCircleMask(64, 64, 32.0, 32.0, 0.455);
        const auto native_restored = spec.composeNativeValidMask(0, 185, 64, 64, base_circle);
        ASSERT_TRUE(native_restored.is_valid());
        const uint8_t* rp = native_restored.ptr<uint8_t>();
        // Restored inside aperture (both inner nadir and shoe pixels are valid again):
        EXPECT_EQ(rp[size_t(int(kNadirInnerV * 64)) * 64 + size_t(int(kNadirU * 64))], 255);
        EXPECT_EQ(rp[size_t(int(kShoe15DegV * 64)) * 64 + size_t(int(kNadirU * 64))], 255);
        // Base aperture floor outside the circle stays masked (0) despite manual unmask!
        EXPECT_EQ(rp[size_t(int(kOutsideApertureV * 64)) * 64 + size_t(int(kNadirU * 64))], 0);
        EXPECT_TRUE(spec.isPixelValid(0, 185, kNadirU, kNadirInnerV));
        EXPECT_TRUE(spec.isPixelValid(0, 185, kNadirU, kShoe15DegV));

        // Frame 170 (no manual unmask) remains masked at both nadir and shoe.
        EXPECT_FALSE(spec.isPixelValid(0, 170, kNadirU, kNadirInnerV));
        EXPECT_FALSE(spec.isPixelValid(0, 170, kNadirU, kShoe15DegV));
    }

    TEST(CaptureMaskSlamTest, NadirFallbackIsScopedToConfirmedClipAndLens) {
        auto make_packed = [](const uint64_t frame,
                              const std::vector<std::pair<double, double>>& masked_uvs,
                              const uint64_t clip_first,
                              const uint64_t clip_stop,
                              const uint64_t max_gap) {
            CaptureMaskSpec::AutomaticMask entry;
            entry.frame = frame;
            entry.clip_first = clip_first;
            entry.clip_stop = clip_stop;
            entry.max_gap = max_gap;
            entry.masked.assign(CaptureMaskSpec::kAutomaticWords, 0);
            constexpr int side = CaptureMaskSpec::kAutomaticSide;
            for (const auto& [u, v] : masked_uvs) {
                const int cx = std::clamp(int(std::lround(u * side)), 0, side - 1);
                const int cy = std::clamp(int(std::lround(v * side)), 0, side - 1);
                for (int dy = -3; dy <= 3; ++dy) {
                    for (int dx = -3; dx <= 3; ++dx) {
                        const int x = std::clamp(cx + dx, 0, side - 1);
                        const int y = std::clamp(cy + dy, 0, side - 1);
                        const size_t bit = size_t(y) * size_t(side) + size_t(x);
                        entry.masked[bit / 64] |= (uint64_t{1} << (bit % 64));
                    }
                }
            }
            return entry;
        };

        constexpr double kNadirU = 0.50;
        constexpr double kNadirInnerV = 0.931;
        constexpr double kShoe15DegV = 0.859;

        CaptureMaskSpec spec;
        // Clip 1 [0, 100) has persistent detections on lens 0 only.
        // Clip 2 [100, 200) has only an isolated torso mask (not persistently confirmed) on lens 0,
        // and lens 1 is unconfirmed everywhere.
        spec.automatic_masks[0] = {
            make_packed(10, {{kNadirU, kShoe15DegV}}, 0, 100, 20),
            make_packed(20, {{0.50, 0.70}}, 0, 100, 20),
            make_packed(30, {{kNadirU, kShoe15DegV}}, 0, 100, 20),
            make_packed(110, {{kNadirU, kShoe15DegV}}, 100, 200, 20),
            make_packed(120, {{0.50, 0.70}}, 100, 200, 20),
        };
        spec.automatic_masks[1] = {
            make_packed(10, {{kNadirU, kShoe15DegV}}, 0, 100, 20),
            make_packed(20, {{0.50, 0.70}}, 0, 100, 20),
        };

        // Configure nadir fallback ONLY for lens 0 AND ONLY for Clip 1 [0, 100).
        spec.configureAutomaticNadirFallback(
            0, /*valid_gravity=*/true, /*persistent_operator_confirmed=*/true,
            {0.0, 1.0, 0.0}, 190.0, 0.5, 0.5, 0.455, 10.0, 20.0,
            {{0, 100}});
        spec.configureAutomaticNadirFallback(
            1, /*valid_gravity=*/true, /*persistent_operator_confirmed=*/false,
            {0.0, 1.0, 0.0}, 190.0, 0.5, 0.5, 0.455, 10.0, 20.0,
            {});

        // Lens 0, Clip 1 (confirmed): inner nadir and +/-2 shoe union BOTH activate on frame 20.
        EXPECT_FALSE(spec.isPixelValid(0, 20, kNadirU, kNadirInnerV));
        EXPECT_FALSE(spec.isPixelValid(0, 20, kNadirU, kShoe15DegV));

        // Lens 0, Clip 2 (unconfirmed): neither inner nadir nor +/-2 shoe union activates on frame 120!
        EXPECT_TRUE(spec.isPixelValid(0, 120, kNadirU, kNadirInnerV));
        EXPECT_TRUE(spec.isPixelValid(0, 120, kNadirU, kShoe15DegV));

        // Lens 1 (unconfirmed): neither inner nadir nor +/-2 shoe union activates on frame 20!
        EXPECT_TRUE(spec.isPixelValid(1, 20, kNadirU, kNadirInnerV));
        EXPECT_TRUE(spec.isPixelValid(1, 20, kNadirU, kShoe15DegV));
    }

} // namespace
