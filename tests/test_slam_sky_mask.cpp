/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "colmap_export.hpp"
#include "engine/camera_model.hpp"
#include "sky_mask_tracker.hpp"
#include "submap_merge.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <core/tensor.hpp>
#include <core/uuid.hpp>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <vector>

namespace lfs::slam {
    namespace {

        Calibration makePinholeCal(int w = 640, int h = 480) {
            Calibration c;
            c.model = Calibration::Model::Pinhole;
            c.width = w;
            c.height = h;
            c.fx = 500.0;
            c.fy = 500.0;
            c.cx = 0.5 * double(w);
            c.cy = 0.5 * double(h);
            return c;
        }

        Calibration makeFisheyeCal(int w = 640, int h = 480) {
            Calibration c;
            c.model = Calibration::Model::Fisheye;
            c.width = w;
            c.height = h;
            c.fx = 320.0;
            c.fy = 320.0;
            c.cx = 0.5 * double(w);
            c.cy = 0.5 * double(h);
            c.k = {-0.05, 0.01, -0.002, 0.0};
            return c;
        }

        SkyValidMaskResult makeUpperBandSkyMask(int w, int h, int sky_rows) {
            SkyValidMaskResult r;
            r.width = w;
            r.height = h;
            r.valid_mask.assign(size_t(w) * size_t(h), uint8_t{255});
            const int clamped_rows = std::clamp(sky_rows, 0, h);
            for (int y = 0; y < clamped_rows; ++y) {
                for (int x = 0; x < w; ++x)
                    r.valid_mask[size_t(y) * size_t(w) + size_t(x)] = 0;
            }
            const float frac = h > 0 ? float(clamped_rows) / float(h) : 0.0f;
            r.raw_sky_fraction = frac;
            r.masked_sky_fraction = frac;
            return r;
        }

        core::Tensor makeDummyRgb(int w = 32, int h = 24) {
            return core::Tensor::zeros({size_t(h), size_t(w), 3}, core::Device::CPU, core::DataType::UInt8);
        }

        TEST(SlamSkyMaskTest, BuildSkyValidMaskErodesHorizonAndPreservesIndoorCeiling) {
            const int w = 100;
            const int h = 80;
            std::vector<float> sky_prob(size_t(w * h), 0.05f);
            std::vector<float> raw_depth(size_t(w * h), 4.0f);

            // Top 30 rows are sky (prob >= threshold), plus one isolated 1px speck in ground.
            for (int y = 0; y < 30; ++y) {
                for (int x = 0; x < w; ++x)
                    sky_prob[size_t(y * w + x)] = 0.85f;
            }
            sky_prob[size_t(65 * w + 50)] = 0.90f; // Isolated speck should be suppressed by 3x3 confirmation.

            const auto res = buildSkyValidMask(sky_prob.data(), raw_depth.data(), w, h, 0.5f, 0.025f);
            ASSERT_EQ(res.width, w);
            ASSERT_EQ(res.height, h);
            EXPECT_GT(res.raw_sky_fraction, 0.30f);
            EXPECT_GT(res.masked_sky_fraction, res.raw_sky_fraction);
            // Sky top row is masked (0).
            EXPECT_EQ(res.valid_mask[size_t(5 * w + 50)], 0u);
            // Margin row right below horizon (row 31) is eroded to 0.
            EXPECT_EQ(res.valid_mask[size_t(31 * w + 50)], 0u);
            // Ground row well below horizon (row 65) stays valid (255), including suppressed 1px speck.
            EXPECT_EQ(res.valid_mask[size_t(65 * w + 50)], 255u);
            EXPECT_EQ(res.valid_mask[size_t(75 * w + 10)], 255u);

            // Indoor frame with bright ceiling but low sky head probability produces ~0% sky.
            std::fill(sky_prob.begin(), sky_prob.end(), 0.02f);
            const auto indoor = buildSkyValidMask(sky_prob.data(), raw_depth.data(), w, h, 0.5f, 0.025f);
            EXPECT_NEAR(indoor.raw_sky_fraction, 0.0f, 1e-6f);
            EXPECT_NEAR(indoor.masked_sky_fraction, 0.0f, 1e-6f);
            for (const uint8_t v : indoor.valid_mask)
                EXPECT_EQ(v, 255u);
        }

        TEST(SlamSkyMaskTest, CircularFisheyeExcludesBlackCornersFromSkyDenominator) {
            // 1. 16:9 circular fisheye: black outside-circle border is ~64% of the rectangular frame.
            //    A ~2.9% outdoor sky sliver inside the circle looks like ~1.0% of the full rectangle
            //    (< 2% IndoorSkip threshold) unless black corner border pixels are excluded.
            {
                const int w = 160;
                const int h = 90;
                const size_t total = size_t(w) * size_t(h);
                const double cx = 0.5 * double(w - 1);
                const double cy = 0.5 * double(h - 1);
                const double r = 40.5;
                const double r2 = r * r;

                std::vector<uint8_t> max_rgb(total, uint8_t{0});
                std::vector<float> sky_prob_inside(total, 0.05f);
                std::vector<float> raw_depth(total, 5.0f);
                size_t expected_active = 0;
                size_t expected_sky = 0;
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const size_t idx = size_t(y * w + x);
                        const double dx = double(x) - cx;
                        const double dy = double(y) - cy;
                        if (dx * dx + dy * dy <= r2) {
                            max_rgb[idx] = 128;
                            ++expected_active;
                            if (y >= 5 && y <= 9) {
                                sky_prob_inside[idx] = 0.90f;
                                ++expected_sky;
                            }
                        }
                    }
                }
                // Interior dark shadow inside the lens circle must NOT be excluded by corner BFS.
                for (int y = 48; y <= 52; ++y) {
                    for (int x = 78; x <= 82; ++x)
                        max_rgb[size_t(y * w + x)] = 0;
                }

                const auto active = buildActiveLensPixelMask(max_rgb.data(), w, h);
                ASSERT_EQ(active.size(), total);
                EXPECT_EQ(active[0], 0u);
                EXPECT_EQ(active[size_t(w - 1)], 0u);
                EXPECT_EQ(active[size_t((h - 1) * w)], 0u);
                EXPECT_EQ(active[size_t((h - 1) * w + (w - 1))], 0u);
                EXPECT_EQ(active[size_t(50 * w + 80)], 1u);

                // Also inject spurious high sky probability inside the black top-left border to verify
                // inactive outside-circle pixels are never treated as sky or eroded into the lens rim.
                std::vector<float> sky_prob_with_corner_noise = sky_prob_inside;
                for (int y = 0; y < 10; ++y) {
                    for (int x = 0; x < 10; ++x)
                        sky_prob_with_corner_noise[size_t(y * w + x)] = 0.95f;
                }

                const auto res_full = buildSkyValidMask(sky_prob_inside.data(), raw_depth.data(), w, h, 0.5f, 0.025f);
                const auto res_active = buildSkyValidMask(
                    sky_prob_with_corner_noise.data(), raw_depth.data(), w, h, 0.5f, 0.025f, active.data());

                EXPECT_LT(res_full.raw_sky_fraction, 0.02f);
                EXPECT_GE(res_active.raw_sky_fraction, 0.02f);
                EXPECT_NEAR(res_active.raw_sky_fraction, float(double(expected_sky) / double(expected_active)), 1e-3f);
                EXPECT_GT(res_active.masked_sky_fraction, res_active.raw_sky_fraction);
                EXPECT_EQ(res_active.valid_mask[0], 255u);

                // Verify SkyMaskTracker stays Active across 3 consecutive probes with active denominator,
                // whereas the undiluted full-frame denominator falsely triggers IndoorSkip.
                SkyMaskConfig cfg;
                cfg.enabled = true;
                cfg.indoor_sky_threshold_fraction = 0.02f;
                cfg.indoor_probe_streak_required = 3;
                cfg.min_probe_interval_s = 0.5;
                cfg.min_probe_frame_gap = 15;

                SkyMaskTracker active_tracker(cfg, {}, [&](size_t, const core::Tensor&, int) { return res_active; });
                SkyMaskTracker full_tracker(cfg, {}, [&](size_t, const core::Tensor&, int) { return res_full; });
                for (int k = 0; k < 3; ++k) {
                    const double t = double(k) * 1.0;
                    const uint64_t f = uint64_t(k) * 20u;
                    ASSERT_TRUE(active_tracker.probeFrame(0, makeDummyRgb(), w, h, 0, t, f, Eigen::Matrix3d::Identity()));
                    ASSERT_TRUE(full_tracker.probeFrame(0, makeDummyRgb(), w, h, 0, t, f, Eigen::Matrix3d::Identity()));
                }
                EXPECT_EQ(active_tracker.mode(), SkyMaskTracker::Mode::Active);
                EXPECT_TRUE(active_tracker.hasActiveSkyMask(0));
                EXPECT_EQ(full_tracker.mode(), SkyMaskTracker::Mode::IndoorSkip);
            }

            // 2. 1:1 square circular fisheye (r = 0.455 * side): ~35% black corners.
            {
                const int side = 100;
                const size_t total = size_t(side * side);
                const double c = 0.5 * double(side - 1);
                const double r2 = 45.5 * 45.5;
                std::vector<uint8_t> max_rgb(total, uint8_t{0});
                std::vector<float> sky_prob(total, 0.05f);
                std::vector<float> raw_depth(total, 5.0f);
                for (int y = 0; y < side; ++y) {
                    for (int x = 0; x < side; ++x) {
                        const size_t idx = size_t(y * side + x);
                        const double dx = double(x) - c;
                        const double dy = double(y) - c;
                        if (dx * dx + dy * dy <= r2) {
                            max_rgb[idx] = 110;
                            if (y >= 5 && y <= 9)
                                sky_prob[idx] = 0.88f;
                        }
                    }
                }
                const auto active = buildActiveLensPixelMask(max_rgb.data(), side, side);
                ASSERT_EQ(active.size(), total);
                const auto res_full = buildSkyValidMask(sky_prob.data(), raw_depth.data(), side, side, 0.5f, 0.025f);
                const auto res_active = buildSkyValidMask(
                    sky_prob.data(), raw_depth.data(), side, side, 0.5f, 0.025f, active.data());
                EXPECT_LT(res_full.raw_sky_fraction, 0.02f);
                EXPECT_GE(res_active.raw_sky_fraction, 0.02f);
            }

            // 3. Guardrails: rectilinear frames (bright top corners) and all-black frames return empty mask.
            {
                const int w = 64;
                const int h = 48;
                std::vector<uint8_t> rectilinear(size_t(w * h), uint8_t{160});
                for (int y = h - 12; y < h; ++y) {
                    for (int x = 0; x < 12; ++x)
                        rectilinear[size_t(y * w + x)] = 0;
                    for (int x = w - 12; x < w; ++x)
                        rectilinear[size_t(y * w + x)] = 0;
                }
                EXPECT_TRUE(buildActiveLensPixelMask(rectilinear.data(), w, h).empty());

                std::vector<uint8_t> all_black(size_t(w * h), uint8_t{0});
                EXPECT_TRUE(buildActiveLensPixelMask(all_black.data(), w, h).empty());
            }
        }

        TEST(SlamSkyMaskTest, RotationAtInfinityReprojectionPinholeAndFisheye) {
            const std::array<Calibration, 2> cals = {makePinholeCal(), makeFisheyeCal()};
            for (const auto& cal : cals) {
                const engine::CameraModel cam = engine::CameraModel::fromMono(cal);

                SkyMaskConfig cfg;
                cfg.enabled = true;
                cfg.min_valid_keypoints_guard = 10;
                cfg.max_drop_fraction_guard = 0.90f;

                // Top half (y < 40 of 80) is sky in reference frame R_ref = I.
                SkyMaskTracker tracker(cfg, {}, [](size_t, const core::Tensor&, int) {
                    return makeUpperBandSkyMask(100, 80, 40);
                });
                ASSERT_TRUE(tracker.enabled());
                ASSERT_TRUE(tracker.probeFrame(
                    0, makeDummyRgb(), cal.width, cal.height, 0, 0.0, 0, Eigen::Matrix3d::Identity()));

                // Sample 200 keypoints across the image grid in the current frame.
                std::vector<Eigen::Vector2d> pixels;
                std::vector<Eigen::Vector3d> bearings;
                for (int gy = 0; gy < 10; ++gy) {
                    for (int gx = 0; gx < 20; ++gx) {
                        const Eigen::Vector2d px(
                            (double(gx) + 0.5) * double(cal.width) / 20.0,
                            (double(gy) + 0.5) * double(cal.height) / 10.0);
                        const auto b = cam.unprojectSensor(0, px);
                        ASSERT_TRUE(b.has_value());
                        pixels.push_back(px);
                        bearings.push_back(*b);
                    }
                }

                // 1. At R_cur = I, upper half (y < 240) is rejected, lower half (y > 240) is kept.
                const auto res_id = tracker.filterBearings(0, bearings, Eigen::Matrix3d::Identity(), cam, 0);
                EXPECT_FALSE(res_id.fallback_triggered);
                EXPECT_EQ(res_id.rejected_count, 100u);
                for (size_t i = 0; i < pixels.size(); ++i) {
                    if (pixels[i].y() < 235.0)
                        EXPECT_EQ(res_id.keep[i], 0u);
                    else if (pixels[i].y() > 245.0)
                        EXPECT_EQ(res_id.keep[i], 1u);
                }

                // 2. Pitch camera DOWN by 12 deg (in OpenCV +X right, +Y down, +Z forward,
                // R_cw = AngleAxisd(+12 deg, +X) maps world [0, 0, 1] -> [0, -sin(12), cos(12)],
                // moving the horizon UP in the image so fewer pixels see sky). Previously near-horizon
                // upper pixels now point below the reference horizon and MUST be kept via exact
                // R_ref * R_cur^T bearing rotation at infinity!
                const double angle_rad = +12.0 * std::numbers::pi / 180.0;
                const Eigen::Matrix3d R_pitched_down =
                    Eigen::AngleAxisd(angle_rad, Eigen::Vector3d::UnitX()).toRotationMatrix();
                const auto res_down = tracker.filterBearings(0, bearings, R_pitched_down, cam, 0);
                EXPECT_FALSE(res_down.fallback_triggered);
                // Fewer pixels see sky when camera pitches downward.
                EXPECT_LT(res_down.rejected_count, res_id.rejected_count);
                // Center pixel (y = 216, just above image center) was sky at R=I, but after pitching
                // down 12 deg its world bearing has y_ref > 0 (below horizon) -> MUST be kept!
                for (size_t i = 0; i < pixels.size(); ++i) {
                    const Eigen::Vector3d d_ref = R_pitched_down.transpose() * bearings[i];
                    Eigen::Vector2d uv_ref;
                    const bool in_ref_fov = cam.projectSensor(0, d_ref, uv_ref, true);
                    if (d_ref.z() > 0.2 && d_ref.y() > 0.05)
                        EXPECT_EQ(res_down.keep[i], 1u);
                    if (in_ref_fov && d_ref.z() > 0.2 && d_ref.y() < -0.05)
                        EXPECT_EQ(res_down.keep[i], 0u);
                }

                // 3. Missing current pose on a posed reference MUST NOT silently substitute Identity.
                const auto res_lost = tracker.filterBearings(0, bearings, std::nullopt, cam, 0);
                EXPECT_EQ(res_lost.rejected_count, 0u);
                EXPECT_FALSE(res_lost.fallback_triggered);
                for (const uint8_t k : res_lost.keep)
                    EXPECT_EQ(k, 1u);
            }
        }

        TEST(SlamSkyMaskTest, AdaptiveIndoorFastSkipAndOutdoorWakeUp) {
            SkyMaskConfig cfg;
            cfg.enabled = true;
            cfg.indoor_sky_threshold_fraction = 0.02f;
            cfg.indoor_probe_streak_required = 3;
            cfg.indoor_wake_keyframe_interval = 40;
            cfg.min_probe_interval_s = 0.5;
            cfg.min_probe_frame_gap = 15;

            bool outdoor_now = false;
            SkyMaskTracker tracker(cfg, {}, [&](size_t, const core::Tensor&, int) {
                return makeUpperBandSkyMask(100, 80, outdoor_now ? 24 : 0);
            });

            // Probe 3 consecutive indoor keyframes -> switches into IndoorSkip mode.
            for (int k = 0; k < 3; ++k) {
                const double t = double(k) * 1.0;
                const uint64_t f = uint64_t(k) * 20u;
                tracker.notifyKeyframeInserted();
                EXPECT_TRUE(tracker.shouldProbe(0, true, true, t, f, Eigen::Matrix3d::Identity()));
                ASSERT_TRUE(tracker.probeFrame(0, makeDummyRgb(), 640, 480, 0, t, f, Eigen::Matrix3d::Identity()));
            }
            EXPECT_EQ(tracker.mode(), SkyMaskTracker::Mode::IndoorSkip);
            EXPECT_FALSE(tracker.hasActiveSkyMask(0));

            // For the next 39 keyframes (1..39), shouldProbe must stay FALSE (zero indoor GPU overhead!).
            for (int kf = 1; kf <= 39; ++kf) {
                const double t = 10.0 + double(kf);
                const uint64_t f = 100u + uint64_t(kf) * 20u;
                tracker.notifyKeyframeInserted();
                EXPECT_FALSE(tracker.shouldProbe(0, true, true, t, f, Eigen::Matrix3d::Identity()));
            }

            // On the 40th keyframe since the last probe, indoor wake-up triggers a probe!
            // Simulate walking outdoors: sky is now 30% -> mode must automatically return to Active!
            outdoor_now = true;
            tracker.notifyKeyframeInserted();
            EXPECT_TRUE(tracker.shouldProbe(0, true, true, 60.0, 900u, Eigen::Matrix3d::Identity()));
            ASSERT_TRUE(tracker.probeFrame(0, makeDummyRgb(), 640, 480, 0, 60.0, 900u, Eigen::Matrix3d::Identity()));
            EXPECT_EQ(tracker.mode(), SkyMaskTracker::Mode::Active);
            EXPECT_TRUE(tracker.hasActiveSkyMask(0));
            EXPECT_GT(tracker.lastSkyFraction(), 0.20f);
        }

        TEST(SlamSkyMaskTest, DualLensIndoorWakeUpNoStarvation) {
            SkyMaskConfig cfg;
            cfg.enabled = true;
            cfg.expected_lens_count = 2;
            cfg.indoor_sky_threshold_fraction = 0.02f;
            cfg.indoor_probe_streak_required = 3;
            cfg.indoor_wake_keyframe_interval = 40;
            cfg.min_probe_interval_s = 0.5;
            cfg.min_probe_frame_gap = 15;

            bool lens1_sees_sky = false;
            SkyMaskTracker tracker(cfg, {}, [&](size_t lens_slot, const core::Tensor&, int) {
                const int sky_rows = (lens_slot == 1 && lens1_sees_sky) ? 28 : 0;
                return makeUpperBandSkyMask(100, 80, sky_rows);
            });

            // 2 distinct indoor frames (4 lens probes) must NOT enter IndoorSkip yet (need 3 full cycles!).
            for (int k = 0; k < 2; ++k) {
                const double t = double(k) * 1.0;
                const uint64_t f = uint64_t(k) * 20u;
                tracker.notifyKeyframeInserted();
                for (size_t lens = 0; lens < 2; ++lens) {
                    EXPECT_TRUE(tracker.shouldProbe(lens, true, true, t, f, Eigen::Matrix3d::Identity()));
                    ASSERT_TRUE(tracker.probeFrame(lens, makeDummyRgb(), 640, 480, 0, t, f, Eigen::Matrix3d::Identity()));
                }
                EXPECT_EQ(tracker.mode(), SkyMaskTracker::Mode::Active);
            }

            // 3rd distinct indoor frame completes the 3-cycle streak -> enters IndoorSkip.
            tracker.notifyKeyframeInserted();
            for (size_t lens = 0; lens < 2; ++lens) {
                ASSERT_TRUE(tracker.probeFrame(lens, makeDummyRgb(), 640, 480, 0, 2.0, 40u, Eigen::Matrix3d::Identity()));
            }
            EXPECT_EQ(tracker.mode(), SkyMaskTracker::Mode::IndoorSkip);

            for (int kf = 1; kf <= 39; ++kf) {
                tracker.notifyKeyframeInserted();
                EXPECT_FALSE(tracker.shouldProbe(0, true, true, 10.0 + double(kf), 100u + uint64_t(kf) * 20u,
                                                 Eigen::Matrix3d::Identity()));
                EXPECT_FALSE(tracker.shouldProbe(1, true, true, 10.0 + double(kf), 100u + uint64_t(kf) * 20u,
                                                 Eigen::Matrix3d::Identity()));
            }

            // On KF 40, lens 0 sees 0% sky, lens 1 sees 35% sky -> lens 0 MUST NOT starve lens 1!
            lens1_sees_sky = true;
            tracker.notifyKeyframeInserted();
            EXPECT_TRUE(tracker.shouldProbe(0, true, true, 60.0, 900u, Eigen::Matrix3d::Identity()));
            ASSERT_TRUE(tracker.probeFrame(0, makeDummyRgb(), 640, 480, 0, 60.0, 900u, Eigen::Matrix3d::Identity()));
            EXPECT_TRUE(tracker.shouldProbe(1, true, true, 60.0, 900u, Eigen::Matrix3d::Identity()));
            ASSERT_TRUE(tracker.probeFrame(1, makeDummyRgb(), 640, 480, 0, 60.0, 900u, Eigen::Matrix3d::Identity()));
            EXPECT_EQ(tracker.mode(), SkyMaskTracker::Mode::Active);
            EXPECT_TRUE(tracker.hasActiveSkyMask(1));
        }

        TEST(SlamSkyMaskTest, StarvationSafetyGuardPreventsTrackingCollapse) {
            const Calibration cal = makePinholeCal();
            const engine::CameraModel cam = engine::CameraModel::fromMono(cal);

            SkyMaskConfig cfg;
            cfg.enabled = true;
            cfg.min_valid_keypoints_guard = 80;
            cfg.max_drop_fraction_guard = 0.85f;

            // Camera pointing almost straight up: 90% of image is sky!
            SkyMaskTracker tracker(cfg, {}, [](size_t, const core::Tensor&, int) {
                return makeUpperBandSkyMask(100, 80, 72);
            });
            ASSERT_TRUE(tracker.probeFrame(0, makeDummyRgb(), cal.width, cal.height, 0, 0.0, 0, Eigen::Matrix3d::Identity()));

            std::vector<Eigen::Vector3d> bearings;
            for (int i = 0; i < 100; ++i) {
                const double y = double(i) * double(cal.height - 1) / 99.0;
                const auto b = cam.unprojectSensor(0, {320.0, y});
                ASSERT_TRUE(b.has_value());
                bearings.push_back(*b);
            }

            // Only ~10 points would survive (< 80 and 90% drop > 85%) -> fallback keeps all 100!
            const auto res = tracker.filterBearings(0, bearings, Eigen::Matrix3d::Identity(), cam, 0);
            EXPECT_TRUE(res.fallback_triggered);
            EXPECT_EQ(res.rejected_count, 0u);
            ASSERT_EQ(res.keep.size(), bearings.size());
            for (const uint8_t k : res.keep)
                EXPECT_EQ(k, 1u);
        }

        TEST(SlamSkyMaskTest, ColmapExportDoesNotPolluteMasksWithSlamSkyMask) {
            const auto temp_dir = core::native_fs::temp_directory_path() /
                                  ("lfs_test_sky_export_" + core::generate_uuid_v4().to_string());
            struct Cleanup {
                std::filesystem::path dir;
                ~Cleanup() {
                    std::error_code ec;
                    core::native_fs::remove_all(dir, ec);
                }
            } cleanup{temp_dir};

            Snapshot snap;
            snap.image_width = 64;
            snap.image_height = 48;
            snap.fx = 50.0;
            snap.fy = 50.0;
            snap.cx = 32.0;
            snap.cy = 24.0;
            snap.lens_count = 1;
            snap.sky_masked_keypoints = 4200;
            snap.sky_fraction = 0.42f;
            snap.points = core::Tensor::from_vector(
                {0.0f, 0.0f, 3.0f, 1.0f, 0.0f, 3.0f, 0.0f, 1.0f, 3.0f}, {3, 3}, core::Device::CPU);
            snap.colors = core::Tensor::from_vector(
                {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}, {3, 3}, core::Device::CPU);

            const auto src_dir = temp_dir / "src_imgs";
            const auto out_dir = temp_dir / "colmap_out";
            core::native_fs::create_directories(src_dir);
            const auto img_rgb = core::Tensor::full({48, 64, 3}, 128.0f, core::Device::CPU, core::DataType::UInt8);
            const auto img1_path = src_dir / "frame_0001.jpg";
            const auto img2_path = src_dir / "frame_0002.jpg";
            core::save_image_u8(img1_path, img_rgb, 90);
            core::save_image_u8(img2_path, img_rgb, 90);

            CameraSample cam1;
            cam1.id = 1;
            cam1.timestamp = 0.0;
            cam1.center = glm::dvec3(0.0, 0.0, 0.0);
            cam1.is_slam_keyframe = true;
            cam1.image_width = 64;
            cam1.image_height = 48;
            cam1.image_path = img1_path;
            cam1.image_rgb = img_rgb;
            snap.cameras.push_back(cam1);

            CameraSample cam2 = cam1;
            cam2.id = 2;
            cam2.timestamp = 0.5;
            cam2.center = glm::dvec3(0.5, 0.0, 0.0);
            cam2.image_path = img2_path;
            snap.cameras.push_back(cam2);

            DatasetFrameSelectionOptions sel;
            sel.enabled = false;
            DatasetExportOptions exp_opts;
            exp_opts.binary = false;
            std::vector<core::param::CameraMaskSpec> exported_camera_masks;
            exportColmapDataset(snap, out_dir, 1000, sel, nullptr, exp_opts, &exported_camera_masks);

            EXPECT_TRUE(exported_camera_masks.empty());
            EXPECT_FALSE(core::native_fs::exists(out_dir / "masks"));
            EXPECT_FALSE(core::native_fs::exists(out_dir / "camera_masks"));
            EXPECT_TRUE(core::native_fs::is_regular_file(out_dir / "sparse" / "0" / "cameras.txt"));
            EXPECT_TRUE(core::native_fs::is_regular_file(out_dir / "sparse" / "0" / "images.txt"));
        }

        TEST(SlamSkyMaskTest, SimultaneousTakeGroupsCompleteLinkageNoChaining) {
            // 1. Two clean simultaneous takes: 3 clips at 11:43 UTC + 3 clips at 11:48 UTC.
            const double t_take1 = 1719402180.0;    // 11:43:00 UTC
            const double t_take2 = t_take1 + 300.0; // 11:48:00 UTC
            const std::vector<TakeGroupClipInput> two_takes = {
                {t_take1 + 0.0, 60.0, "camA_1.mp4"},
                {t_take1 + 2.0, 58.0, "camB_1.mp4"},
                {t_take1 + 1.0, 62.0, "camC_1.mp4"},
                {t_take2 + 0.0, 55.0, "camA_2.mp4"},
                {t_take2 + 3.0, 52.0, "camB_2.mp4"},
                {t_take2 + 1.5, 57.0, "camC_2.mp4"},
            };
            const auto res = computeSimultaneousTakeGroups(two_takes);
            ASSERT_TRUE(res.has_simultaneous_groups);
            ASSERT_EQ(res.groups.size(), 2u);
            EXPECT_EQ(res.groups[0].clip_indices, (std::vector<size_t>{0, 1, 2}));
            EXPECT_EQ(res.groups[1].clip_indices, (std::vector<size_t>{3, 4, 5}));
            EXPECT_EQ(res.groups[0].start_label, "11:43");
            EXPECT_EQ(res.groups[1].start_label, "11:48");
            EXPECT_EQ(res.clip_group_index, (std::vector<int>{0, 0, 0, 1, 1, 1}));

            // 2. Single-link chaining guard: A=[0,60], B=[25,85] (overlaps A by 35s >= 50%),
            //    C=[55,115] (overlaps B by 30s >= 50%, overlaps A by only 5s -> must NOT merge with A!).
            const double base = 1719400000.0;
            const std::vector<TakeGroupClipInput> chain = {
                {base + 0.0, 60.0, "a.mp4"},
                {base + 25.0, 60.0, "b.mp4"},
                {base + 55.0, 60.0, "c.mp4"},
            };
            const auto chain_res = computeSimultaneousTakeGroups(chain);
            // A and B overlap >= 50%, C must NOT be in the same group as A!
            if (chain_res.has_simultaneous_groups) {
                EXPECT_NE(chain_res.clip_group_index[0], chain_res.clip_group_index[2]);
            }

            // 3. Strictly sequential clips -> no simultaneous groups, all indices == -1.
            const std::vector<TakeGroupClipInput> sequential = {
                {base + 0.0, 60.0, "s1.mp4"},
                {base + 65.0, 60.0, "s2.mp4"},
                {base + 130.0, 60.0, "s3.mp4"},
            };
            const auto seq_res = computeSimultaneousTakeGroups(sequential);
            EXPECT_FALSE(seq_res.has_simultaneous_groups);
            EXPECT_TRUE(seq_res.groups.empty());
            EXPECT_EQ(seq_res.clip_group_index, (std::vector<int>{-1, -1, -1}));
        }

        TEST(SlamSkyMaskTest, TakeClockOffsetsRequireIndependentZoneEvidenceForDistantClocks) {
            constexpr double t = 1789969433.0;
            std::vector<TakeGroupClipInput> clips = {
                {t, 432.6, "DJI_20260921134352_0009_D.MP4"},
                {t + 449, 538.9, "DJI_20260921135121_0010_D.MP4"},
                {t + 25860, 434.2, "DJI_20260921135453_0113_D.MP4"},
                {t + 26319, 539.3, "DJI_20260921140232_0114_D.MP4"}};
            const std::vector<std::string> sources = {"a", "a", "b", "b"};
            const auto shifts = takeClockShifts(clips, sources);
            ASSERT_EQ(shifts, (std::vector<double>{0, 0, -25865, -25865}));
            EXPECT_EQ(takeClockShifts(clips, {"z", "z", "b", "b"}),
                      (std::vector<double>{25865, 25865, 0, 0}));
            auto aligned = clips;
            for (size_t i = 0; i < clips.size(); ++i)
                aligned[i].start_epoch_s += shifts[i];
            EXPECT_FALSE(computeSimultaneousTakeGroups(clips).has_simultaneous_groups);
            EXPECT_EQ(computeSimultaneousTakeGroups(aligned).clip_group_index, (std::vector<int>{0, 1, 0, 1}));

            const std::vector<double> none(4, 0);
            clips[3].label = "DJI_20260921140192_0114_D.MP4";
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            clips[3].label = "renamed.mp4";
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            clips[3].label = "DJI_20260921150232_0114_D.MP4";
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            clips[3].label = "DJI_20260921140233_0114_D.MP4";
            clips[3].start_epoch_s += 1;
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            clips[3].start_epoch_s -= 1;
            clips[3].duration_s = clips[1].duration_s = 433;
            EXPECT_EQ(takeClockShifts(clips, sources), none);
        }

        TEST(SlamSkyMaskTest, TakeClockOffsetsRequireConsistentDistinctAnchors) {
            std::vector<TakeGroupClipInput> clips = {
                {120, 65, "b"},
                {100, 65.1, "a"},
                {220, 70, "b"},
                {200, 70, "a"},
                {320, 80, "b"},
                {300, 80, "a"},
                {420, 0.3, "b"},
                {400, 0.3, "a"}};
            const std::vector<std::string> sources = {"b", "a", "b", "a", "b", "a", "b", "a"};
            const auto shifts = takeClockShifts(clips, sources);
            EXPECT_EQ(shifts, (std::vector<double>{-20, 0, -20, 0, -20, 0, -20, 0}));
            std::vector<ClipPreScanInput> inputs(2);
            for (size_t i = 0; i < inputs.size(); ++i) {
                inputs[i].start_epoch_s = clips[i + 6].start_epoch_s;
                inputs[i].duration_s = clips[i + 6].duration_s;
            }
            const auto before = preScanClips(inputs);
            EXPECT_TRUE(before.simultaneous_groups.empty());
            inputs[0].take_clock_shift_s = shifts[6];
            const auto after = preScanClips(inputs);
            EXPECT_EQ(after.ordered_indices, before.ordered_indices);
            EXPECT_EQ(after.simultaneous_groups, (std::vector<std::vector<size_t>>{{0, 1}}));

            const std::vector<double> none(clips.size(), 0.0);
            EXPECT_EQ(takeClockShifts(clips, std::vector<std::string>(clips.size(), "one")), none);
            // 1 s spread is tolerated for integer-second MP4 creation-time quantization; 2 s rejects.
            clips[4].start_epoch_s = 321;
            EXPECT_EQ(takeClockShifts(clips, sources), shifts);
            clips[4].start_epoch_s = 322;
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            clips[4].start_epoch_s = 0;
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            clips[4].start_epoch_s = 220;
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            clips[4].start_epoch_s = 320;
            clips[4].duration_s = 81;
            EXPECT_EQ(takeClockShifts(clips, sources), none);
            for (auto& clip : clips)
                clip.duration_s = 65;
            EXPECT_EQ(takeClockShifts(clips, sources), none);
        }

        TEST(SlamSkyMaskTest, ShortClipCannotDisplaceMatchingCameraFromNextTake) {
            const double start = 1719400000.0;
            const std::vector<TakeGroupClipInput> clips = {
                {start, 85.4, "a"},
                {start + 1, 85.3, "b"},
                {start + 2, 7.9, "previous"},
                {start + 20, 85.4, "c"},
            };
            const auto groups = computeSimultaneousTakeGroups(clips);
            ASSERT_EQ(groups.groups.size(), 2u);
            EXPECT_EQ(groups.groups.front().clip_indices, (std::vector<size_t>{0, 1, 3}));
            EXPECT_EQ(groups.groups.back().clip_indices, (std::vector<size_t>{2}));

            std::vector<ClipPreScanInput> inputs(clips.size());
            for (size_t i = 0; i < clips.size(); ++i) {
                inputs[i].start_epoch_s = clips[i].start_epoch_s;
                inputs[i].duration_s = clips[i].duration_s;
            }
            const auto scan = preScanClips(inputs);
            ASSERT_EQ(scan.simultaneous_groups.size(), 1u);
            EXPECT_EQ(scan.simultaneous_groups.front(), (std::vector<size_t>{0, 1, 3}));
            ASSERT_EQ(scan.overlap_edges.size(), 6u);
            for (const auto& edge : scan.overlap_edges) {
                if (edge.clip_a == 2 || edge.clip_b == 2)
                    EXPECT_FALSE(edge.simultaneous);
            }
        }

        TEST(SlamSkyMaskTest, InitFrameReferenceInvalidationPreservesProbeCadence) {
            SkyMaskConfig cfg;
            cfg.enabled = true;
            cfg.init_probe_frame_gap = 5;
            cfg.min_probe_interval_s = 0.5;

            SkyMaskTracker tracker(cfg, {}, [](size_t, const core::Tensor&, int) {
                return makeUpperBandSkyMask(100, 80, 24);
            });
            ASSERT_TRUE(tracker.shouldProbe(0, /*initialized=*/false, false, 0.0, 0, std::nullopt));
            ASSERT_TRUE(tracker.probeFrame(0, makeDummyRgb(), 640, 480, 0, 0.0, 0, std::nullopt));

            // Even if the unposed reference is invalidated during initialization, the init cadence
            // throttle MUST still prevent synchronous DA3 probes on frames 1..4.
            tracker.invalidateReference(0);
            for (uint64_t f = 1; f < 5; ++f) {
                EXPECT_FALSE(tracker.shouldProbe(
                    0, /*initialized=*/false, false, double(f) * 0.033, f, std::nullopt));
            }
            EXPECT_TRUE(tracker.shouldProbe(
                0, /*initialized=*/false, false, 5.0 * 0.033, 5, std::nullopt));
        }

        TEST(SlamSkyMaskTest, IncompleteMultiLensCycleNeverTriggersPrematureIndoorSkip) {
            SkyMaskConfig cfg;
            cfg.enabled = true;
            cfg.expected_lens_count = 2;
            cfg.indoor_sky_threshold_fraction = 0.02f;
            cfg.indoor_probe_streak_required = 3;
            cfg.min_probe_interval_s = 0.5;
            cfg.min_probe_frame_gap = 15;

            SkyMaskTracker tracker(cfg, {}, [](size_t, const core::Tensor&, int) {
                return makeUpperBandSkyMask(100, 80, 0);
            });

            // Probe ONLY lens 0 across 6 distinct frames (lens 1 missing/failing) -> incomplete cycles
            // MUST NEVER accumulate toward indoor suppression!
            for (uint64_t k = 0; k < 6; ++k) {
                const double t = double(k) * 1.0;
                const uint64_t f = k * 20u;
                ASSERT_TRUE(tracker.probeFrame(0, makeDummyRgb(), 640, 480, 0, t, f, Eigen::Matrix3d::Identity()));
                EXPECT_EQ(tracker.mode(), SkyMaskTracker::Mode::Active);
            }
        }

        TEST(SlamSkyMaskTest, CompactCompletedPreviewSnapshotBoundsHugeTrajectoryAndEnforcesByteBudget) {
            Snapshot snap;
            // Simulate a 30-minute @ 30 FPS trajectory (54,000 poses -> >100 MiB raw CameraSample array)
            // plus 60,000 sparse points and 2,000 keyframes with heavy path/tensor payloads.
            constexpr size_t kRawPts = 60000;
            snap.map_points = kRawPts;
            snap.points = core::Tensor::zeros({kRawPts, 3}, core::Device::CPU);
            snap.colors = core::Tensor::zeros({kRawPts, 3}, core::Device::CPU);
            snap.point_normals = core::Tensor::zeros({kRawPts, 3}, core::Device::CPU);
            snap.trajectory.resize(54000);
            for (size_t i = 0; i < snap.trajectory.size(); ++i) {
                snap.trajectory[i].id = uint32_t(i);
                snap.trajectory[i].source_video_path = "/tmp/long_recording_clip_01.mp4";
                snap.trajectory[i].starts_segment = (i == 10000);
            }
            snap.cameras.resize(2000);
            for (size_t i = 0; i < snap.cameras.size(); ++i) {
                snap.cameras[i].id = uint32_t(i + 1);
                snap.cameras[i].image_path = "/tmp/staged_kf.jpg";
            }
            snap.cameras.back().id = UINT32_MAX;

            const auto without_history = estimatePreviewSnapshotBytes(snap);
            auto history = std::make_shared<SubmapTimeline>();
            history->keyframe_timestamps.resize(2000);
            history->fit_trace.resize(9000);
            snap.followed_submap_timeline = std::move(history);
            const size_t raw_bytes = estimatePreviewSnapshotBytes(snap);
            EXPECT_GT(raw_bytes, 100u * 1024u * 1024u);
            EXPECT_GE(raw_bytes - without_history, 2000 * sizeof(double) + 9000 * sizeof(std::pair<double, double>));

            constexpr size_t kBudget = 16u * 1024u * 1024u;
            compactCompletedPreviewSnapshot(snap, kBudget);
            EXPECT_LE(estimatePreviewSnapshotBytes(snap), kBudget);
            EXPECT_LE(snap.trajectory.size(), 2000u);
            EXPECT_LE(snap.cameras.size(), 512u);
            EXPECT_LE(snap.map_points, 40000u);
            EXPECT_FALSE(snap.point_normals.is_valid());
            EXPECT_EQ(snap.cameras.back().id, UINT32_MAX);
            EXPECT_TRUE(snap.trajectory.front().source_video_path.empty());

            // Also enforce tiny budgets strictly (even below default decimation caps).
            constexpr size_t kTinyBudget = 512u * 1024u;
            compactCompletedPreviewSnapshot(snap, kTinyBudget);
            EXPECT_LE(estimatePreviewSnapshotBytes(snap), kTinyBudget);
            ASSERT_TRUE(snap.followed_submap_timeline);
            EXPECT_EQ(snap.followed_submap_timeline->keyframe_timestamps.size(), 2000u);
            EXPECT_EQ(snap.followed_submap_timeline->fit_trace.size(), 9000u);

            compactCompletedPreviewSnapshot(snap, sizeof(Snapshot) + 1024);
            EXPECT_FALSE(snap.followed_submap_timeline);
        }

        TEST(SlamSkyMaskTest, CancelledMergeNeverClassifiesUnattemptedSubmapsAsDisconnected) {
            const Calibration cal = makePinholeCal();
            const engine::CameraModel cam = engine::CameraModel::fromMono(cal);

            std::vector<TrackedSubmap> submaps(2);
            for (uint32_t si = 0; si < 2; ++si) {
                submaps[si].submap_id = si;
                submaps[si].clip_id = si;
                submaps[si].camera = cam;
                submaps[si].map = std::make_unique<engine::SlamMap>();
                auto kf = std::make_shared<engine::Keyframe>();
                kf->id = 1;
                kf->clip_id = si;
                kf->spanning_root = 1;
                (void)submaps[si].map->addKeyframe(kf);
            }

            engine::SlamMap target_map;
            engine::CameraModel target_cam = cam;
            std::stop_source stop_src;
            stop_src.request_stop();
            const auto report = mergeSubmaps(target_map, target_cam, submaps, {}, stop_src.get_token());

            EXPECT_EQ(report.submaps_total, 2u);
            EXPECT_EQ(report.submaps_merged, 0u);
            EXPECT_EQ(report.submaps_disconnected, 0u);
            EXPECT_TRUE(report.disconnected_clip_ids.empty());
            EXPECT_EQ(report.submaps_cancelled, 2u);
            EXPECT_NE(submaps[0].map, nullptr);
            EXPECT_NE(submaps[1].map, nullptr);
        }

        TEST(SlamSkyMaskTest, AdaptiveSubmapAndMergedBaBudgetScaling) {
            // Disabled (0, negative, or non-finite) always returns 0.
            EXPECT_DOUBLE_EQ(computeAdaptiveSubmapBaBudgetSeconds(1200, 0.0), 0.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveSubmapBaBudgetSeconds(1200, -5.0), 0.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(2860, 0.0), 0.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(2860, -1.0), 0.0);
            EXPECT_DOUBLE_EQ(
                computeAdaptiveMergedBaBudgetSeconds(2860, std::numeric_limits<double>::quiet_NaN()),
                0.0);
            EXPECT_DOUBLE_EQ(
                computeAdaptiveMergedBaBudgetSeconds(2860, std::numeric_limits<double>::infinity()),
                0.0);

            // Per-submap budget: small submaps stay at <= 3.5s; tight explicit session caps are respected.
            EXPECT_NEAR(computeAdaptiveSubmapBaBudgetSeconds(100, 85.0), 3.5, 1e-6);
            EXPECT_NEAR(computeAdaptiveSubmapBaBudgetSeconds(150, 85.0), 3.5, 1e-6);
            EXPECT_NEAR(computeAdaptiveSubmapBaBudgetSeconds(100, 5.0), 1.75, 1e-6);
            EXPECT_NEAR(computeAdaptiveSubmapBaBudgetSeconds(1200, 5.0), 1.75, 1e-6);

            // Large submaps scale smoothly with KF count up to min(25.0, session_budget * 0.35).
            EXPECT_NEAR(computeAdaptiveSubmapBaBudgetSeconds(1200, 85.0), 24.5, 1e-6);
            EXPECT_NEAR(computeAdaptiveSubmapBaBudgetSeconds(1500, 85.0), 25.0, 1e-6);
            EXPECT_NEAR(computeAdaptiveSubmapBaBudgetSeconds(1500, 120.0), 25.0, 1e-6);

            // Merged BA budget: tight custom caps (<30s) and normal maps (<=400 KFs) stay unchanged.
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(2000, 10.0), 10.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(300, 85.0), 85.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(400, 85.0), 85.0);

            // Large merged maps scale smoothly up to the 900s adaptive cap.
            EXPECT_NEAR(computeAdaptiveMergedBaBudgetSeconds(2000, 85.0), 213.0, 1e-6);
            EXPECT_NEAR(computeAdaptiveMergedBaBudgetSeconds(2860, 85.0), 281.8, 1e-6);
            EXPECT_NEAR(computeAdaptiveMergedBaBudgetSeconds(2860, 120.0), 316.8, 1e-6);
            EXPECT_NEAR(computeAdaptiveMergedBaBudgetSeconds(5000, 85.0), 453.0, 1e-6);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(11837, 85.0), 900.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(11837, 120.0), 900.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(20000, 85.0), 900.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(11837, 600.0), 900.0);

            // Explicit caller budgets above the 900s adaptive cap are never clamped down.
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(400, 1200.0), 1200.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(2000, 1200.0), 1200.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(5000, 1200.0), 1200.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(11837, 1200.0), 1200.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(20000, 1200.0), 1200.0);
            EXPECT_DOUBLE_EQ(computeAdaptiveMergedBaBudgetSeconds(2860, 900.0), 900.0);
        }

        TEST(SlamSkyMaskTest, ParallelPreviewPublishGuardRejectsStaleGenerationAndOutOfOrderSeq) {
            ParallelPreviewPublishGuard guard;

            // Active worker publishes under generation 1.
            EXPECT_TRUE(guard.acceptPreview(/*follow_generation=*/1, /*preview_seq=*/1));
            EXPECT_TRUE(guard.acceptStatus(/*follow_generation=*/1, /*status_seq=*/1));

            // User clicks a completed submap (generation 2, preview_seq 3) before an in-flight
            // worker preview (generation 1, preview_seq 2) acquires the session publication lock.
            EXPECT_TRUE(guard.acceptPreview(/*follow_generation=*/2, /*preview_seq=*/3));
            EXPECT_FALSE(guard.acceptPreview(/*follow_generation=*/1, /*preview_seq=*/2));
            EXPECT_FALSE(guard.acceptPreview(/*follow_generation=*/1, /*preview_seq=*/4));
            EXPECT_FALSE(guard.acceptPreview(/*follow_generation=*/2, /*preview_seq=*/3));

            // User clicks a queued/tracking submap (generation 3 status arrives first; no cached preview).
            EXPECT_TRUE(guard.acceptStatus(/*follow_generation=*/3, /*status_seq=*/5));
            EXPECT_FALSE(guard.acceptStatus(/*follow_generation=*/2, /*status_seq=*/4));
            EXPECT_FALSE(guard.acceptPreview(/*follow_generation=*/2, /*preview_seq=*/6));
            // Newly followed tracking worker publishes under generation 3 -> accepted!
            EXPECT_TRUE(guard.acceptPreview(/*follow_generation=*/3, /*preview_seq=*/7));
        }

    } // namespace
} // namespace lfs::slam
