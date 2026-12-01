/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "moge_depth.hpp"
#include "rig_depth.hpp"
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <core/image_io.hpp>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <numeric>

namespace {
    using namespace lfs::slam;
    using lfs::core::DataType;
    using lfs::core::Tensor;
    using Json = nlohmann::json;
    const double focal = 256. / std::tan(50. * M_PI / 180.);
    std::filesystem::path recordingPath() {
        const char* configured = std::getenv("LFS_RIG_RECTIFY_CALIBRATION");
        return configured ? std::filesystem::path(configured) : std::filesystem::path{};
    }
    const std::filesystem::path recording = recordingPath();
    std::filesystem::path still(unsigned lens) {
        const char* root = std::getenv("LFS_RIG_RECTIFY_FRAME_ROOT");
        if (!root)
            return {};
        return std::filesystem::path(root) / ("lens" + std::to_string(lens) + "_frame01.png");
    }
    Tensor load(const std::filesystem::path& p) {
        auto [data, w, h, c] = lfs::core::load_image(p);
        if (!data || c < 3)
            throw std::runtime_error("Missing real rectification fixture: " + p.string());
        auto out = Tensor::empty_unpinned({size_t(h), size_t(w), 3}, DataType::UInt8);
        for (size_t i = 0; i < size_t(w) * h; ++i)
            std::copy_n(data + c * i, 3, out.ptr<uint8_t>() + 3 * i);
        lfs::core::free_image(data);
        return out;
    }
    rig::RigFrontendOptions cameras() {
        std::ifstream file(recording);
        const auto j = Json::parse(file);
        rig::RigFrontendOptions out;
        for (unsigned i = 0; i < 2; ++i) {
            auto& c = out.cameras[i];
            const auto& p = j["cameras"][i]["expected_lens_parameters"];
            c.calibration.width = p["width"];
            c.calibration.height = p["height"];
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    c.calibration.camera_matrix(row, col) = p["camera_matrix"][row][col];
            c.calibration.insta360_distortion = p["distortion_k1_k2_k3_p1_p2_xi"].get<std::array<double, 6>>();
            c.inverse_branch = rig::InverseBranch::PlusRoot;
            c.image.scale_x = c.image.scale_y = 1920. / c.calibration.width;
            c.image.offset_x = c.image.offset_y = .5 * c.image.scale_x - .5;
            c.image.output_width = c.image.output_height = 1920;
        }
        return out;
    }
    Eigen::Matrix3d rotation(unsigned face) {
        const std::array<Eigen::Vector3d, 6> directions{{{0, 0, 1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, -1}}};
        const auto forward = directions.at(face);
        const Eigen::Vector3d down = std::abs(forward.y()) > .5 ? Eigen::Vector3d(0, 0, -1) : Eigen::Vector3d(0, 1, 0);
        const Eigen::Vector3d right = down.cross(forward).normalized();
        Eigen::Matrix3d r;
        r.col(0) = right;
        r.col(1) = forward.cross(right);
        r.col(2) = forward;
        return r;
    }
    void record(Json row) {
        std::cout << "RECTIFY " << row.dump() << '\n';
        if (const char* root = std::getenv("LFS_RECTIFY_EVIDENCE_DIRECTORY")) {
            std::filesystem::create_directories(root);
            std::ofstream(std::filesystem::path(root) / "gtest_records.jsonl", std::ios::app) << row.dump() << '\n';
        }
    }
} // namespace

TEST(SlamRigRectify, RealPaddingMaskAndFaceCoverage) {
    if (!std::filesystem::exists(still(0)))
        GTEST_SKIP() << "Real first-frame fixture unavailable";
    const auto options = cameras();
    RigDepthProjector projector(options);
    for (unsigned lens = 0; lens < 2; ++lens) {
        const auto raw = load(still(lens));
        const auto support = deriveRigImageSupport(options.cameras[lens], raw);
        ASSERT_TRUE(support.detected);
        EXPECT_EQ(support.border_color, (std::array<uint8_t, 3>{37, 37, 37}));
        EXPECT_GT(support.padding_pixels, 2700000u);
        EXPECT_LT(support.padding_pixels, 2800000u);
        EXPECT_TRUE(support.contains(1920., 1920.));
        EXPECT_FALSE(support.contains(10., 10.));
        for (unsigned face = 0; face < 5; ++face) {
            auto view = projector.observe({}, lens, face, {});
            projector.rectify(view, raw);
            const auto* mask = view.depth_valid_mask.ptr<uint8_t>();
            size_t valid = 0, numerical = 0, padded = 0;
            for (int y = 0; y < 512; ++y)
                for (int x = 0; x < 512; ++x) {
                    const Eigen::Vector3d ray = rotation(face) * Eigen::Vector3d((x - 255.5) / focal, (y - 255.5) / focal, 1.);
                    const auto p = rig::project(options.cameras[lens].calibration, ray, options.cameras[lens].image, true, rig::InverseBranch::PlusRoot);
                    if (!p)
                        continue;
                    ++numerical;
                    if (!mask[y * 512 + x])
                        continue;
                    ++valid;
                    if (!support.contains((p->x() + .5) * 2 - .5, (p->y() + .5) * 2 - .5))
                        ++padded;
                }
            EXPECT_EQ(padded, 0u);
            if (!face)
                EXPECT_EQ(valid, 512u * 512u);
            else {
                EXPECT_GT(1. - double(valid) / numerical, .11);
                EXPECT_LT(1. - double(valid) / numerical, .18);
            }
            record({{"test", "physical"}, {"lens", lens}, {"face", face}, {"numerical", numerical}, {"valid", valid}, {"padded_valid", padded}, {"padding", support.padding_pixels}});
            if (const char* root = std::getenv("LFS_RECTIFY_EVIDENCE_DIRECTORY")) {
                const auto p = std::filesystem::path(root) / ("mask_" + std::to_string(lens) + "_" + std::to_string(face) + ".u8");
                std::ofstream f(p, std::ios::binary);
                f.write(reinterpret_cast<const char*>(mask), 512 * 512);
            }
        }
    }
}

TEST(SlamRigRectify, PaddingExcludesCalibrationObservationsAndKeepsExposureMasksImmutable) {
    if (!std::filesystem::exists(still(0)))
        GTEST_SKIP() << "Real first-frame fixture unavailable";
    const auto options = cameras();
    RigDepthProjector projector(options);
    const auto raw = load(still(0));
    auto initial = projector.observe({}, 0, 1, {});
    projector.rectify(initial, raw);
    const auto* mask = initial.depth_valid_mask.ptr<uint8_t>();
    std::vector<rig::DepthObservation> observations;
    size_t expected = 0;
    for (int y = 16; y < 496; y += 32)
        for (int x = 16; x < 496; x += 32) {
            const Eigen::Vector3d ray = rotation(1) * Eigen::Vector3d((x - 255.5) / focal, (y - 255.5) / focal, 1.);
            if (!rig::project(options.cameras[0].calibration, ray, options.cameras[0].image, true, rig::InverseBranch::PlusRoot))
                continue;
            rig::DepthObservation o;
            o.landmark_id = observations.size();
            o.keypoint_index = uint32_t(observations.size());
            o.physical_keypoint_index = o.keypoint_index;
            o.bearing = ray.normalized();
            o.position = ray * 5.;
            observations.push_back(o);
            if (mask[y * 512 + x])
                ++expected;
        }
    auto view = projector.observe({}, 0, 1, observations);
    projector.rectify(view, raw);
    EXPECT_LT(view.depthObservations().landmark_ids.size(), observations.size());
    EXPECT_EQ(view.depthObservations().landmark_ids.size(), expected);
    EXPECT_EQ(view.depth_anchors.shape()[0], expected);
    EXPECT_EQ(initial.depth_valid_mask.data_ptr(), view.depth_valid_mask.data_ptr());
    auto changed = raw.clone();
    std::fill_n(changed.ptr<uint8_t>(), changed.numel(), 37);
    auto cached = projector.observe({}, 0, 1, {});
    projector.rectify(cached, changed);
    EXPECT_EQ(std::count(cached.depth_valid_mask.ptr<uint8_t>(), cached.depth_valid_mask.ptr<uint8_t>() + 512 * 512, uint8_t(255)), 0);
    EXPECT_GT(std::count(initial.depth_valid_mask.ptr<uint8_t>(), initial.depth_valid_mask.ptr<uint8_t>() + 512 * 512, uint8_t(255)), 0);
    auto repeated = projector.observe({}, 0, 1, {});
    projector.rectify(repeated, changed);
    EXPECT_EQ(cached.depth_valid_mask.data_ptr(), repeated.depth_valid_mask.data_ptr());
    auto restored = projector.observe({}, 0, 1, {});
    projector.rectify(restored, raw);
    EXPECT_EQ(std::memcmp(initial.depth_valid_mask.data_ptr(), restored.depth_valid_mask.data_ptr(), 512 * 512), 0);
    auto uniform = deriveRigImageSupport(options.cameras[0], changed);
    EXPECT_EQ(std::count(uniform.valid.begin(), uniform.valid.end(), uint8_t(255)), 0);
    auto patch = raw.clone();
    for (int y = 1800; y < 1900; ++y)
        for (int x = 1800; x < 1900; ++x)
            std::fill_n(patch.ptr<uint8_t>() + 3 * (y * 3840 + x), 3, 37);
    EXPECT_TRUE(deriveRigImageSupport(options.cameras[0], patch).contains(1850, 1850));
}

TEST(SlamRigRectify, UnitFootprintIsByteExactOnRealPixels) {
    if (!std::filesystem::exists(still(0)))
        GTEST_SKIP() << "Real first-frame fixture unavailable";
    const auto raw = load(still(0));
    const auto* p = raw.ptr<uint8_t>();
    size_t compared = 0;
    for (int y = 100; y < 3700; y += 17)
        for (int x = 100; x < 3700; x += 19) {
            const double u = x + .375, v = y + .625;
            std::array<uint8_t, 3> out{};
            sampleRigImageArea(p, 3840, 3840, u, v, 1., 1., out.data());
            for (int c = 0; c < 3; ++c) {
                double sum = 0.;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        sum += (dx ? .375 : .625) * (dy ? .625 : .375) * p[3 * ((y + dy) * 3840 + x + dx) + c];
                ASSERT_EQ(out[c], uint8_t(std::lround(sum)));
                ++compared;
            }
        }
    record({{"test", "unit_footprint"}, {"byte_comparisons", compared}, {"mismatches", 0}});
}

TEST(SlamRigRectify, CheckerboardAgainstMappedFaceIntegration) {
    if (!std::filesystem::is_regular_file(recording))
        GTEST_SKIP() << "LFS_RIG_RECTIFY_CALIBRATION is unavailable";
    const auto options = cameras();
    RigDepthProjector projector(options);
    auto checker = Tensor::empty_unpinned({1920, 1920, 3}, DataType::UInt8);
    for (int y = 0; y < 1920; ++y)
        for (int x = 0; x < 1920; ++x)
            std::fill_n(checker.ptr<uint8_t>() + 3 * (y * 1920 + x), 3, uint8_t(((x + y) & 1) * 255));
    for (unsigned lens = 0; lens < 2; ++lens) {
        const auto& c = options.cameras[lens];
        auto view = projector.observe({}, lens, 0, {});
        projector.rectify(view, checker);
        double square = 0., before_square = 0.;
        size_t count = 0;
        for (int y = 224; y < 288; ++y)
            for (int x = 224; x < 288; ++x) {
                double reference = 0.;
                for (int iy = 0; iy < 32; ++iy)
                    for (int ix = 0; ix < 32; ++ix) {
                        const Eigen::Vector3d ray((x + (ix + .5) / 32 - .5 - 255.5) / focal,
                                                  (y + (iy + .5) / 32 - .5 - 255.5) / focal, 1.);
                        const auto uv = rig::project(c.calibration, ray, c.image, true, c.inverse_branch);
                        ASSERT_TRUE(uv);
                        reference += ((int(std::floor(uv->x() + .5)) + int(std::floor(uv->y() + .5))) & 1) * 255. / 1024;
                    }
                const auto uv = rig::project(c.calibration, {(x - 255.5) / focal, (y - 255.5) / focal, 1.}, c.image, true, c.inverse_branch);
                std::array<uint8_t, 3> before{};
                sampleRigImageArea(checker.ptr<uint8_t>(), 1920, 1920, float(uv->x()), float(uv->y()), 1., 1., before.data());
                const double difference = view.image_rgb.ptr<uint8_t>()[3 * (y * 512 + x)] - reference;
                square += difference * difference;
                before_square += std::pow(before[0] - reference, 2);
                ++count;
            }
        const double rms = std::sqrt(square / count), before_rms = std::sqrt(before_square / count);
        record({{"test", "checker"}, {"lens", lens}, {"count", count}, {"rms_before", before_rms}, {"rms_after", rms}});
        EXPECT_GT(before_rms, 38.);
        EXPECT_LT(rms, 5.);
    }
}

TEST(SlamRigRectify, NumericRectangleRoundTripsAndRejection) {
    if (!std::filesystem::is_regular_file(recording))
        GTEST_SKIP() << "LFS_RIG_RECTIFY_CALIBRATION is unavailable";
    const auto options = cameras();
    for (const auto& c : options.cameras) {
        size_t valid = 0;
        for (int edge = 0; edge < 4; ++edge)
            for (int i = 0; i < 1920; i += 4) {
                const Eigen::Vector2d p = edge == 0 ? Eigen::Vector2d(0, i) : edge == 1 ? Eigen::Vector2d(1919, i)
                                                                          : edge == 2   ? Eigen::Vector2d(i, 0)
                                                                                        : Eigen::Vector2d(i, 1919);
                const auto ray = rig::unproject(c.calibration, p, c.image, c.inverse_branch);
                if (!ray)
                    continue;
                const auto q = rig::project(c.calibration, *ray, c.image, true, c.inverse_branch);
                ASSERT_TRUE(q);
                EXPECT_LT((*q - p).norm(), 1e-6);
                EXPECT_TRUE(rig::output_inside(c.image, *q));
                ++valid;
            }
        EXPECT_GT(valid, 500u);
        const auto outside = rig::unproject(c.calibration, {-1e-4, 959.5}, c.image, c.inverse_branch);
        ASSERT_TRUE(outside);
        EXPECT_FALSE(rig::project(c.calibration, *outside, c.image, true, c.inverse_branch));
    }
}

TEST(SlamRigRectify, UnitFootprintFrontFaceImageIsByteExact) {
    if (!std::filesystem::exists(still(0)))
        GTEST_SKIP() << "Real first-frame fixture unavailable";
    auto options = cameras();
    for (auto& c : options.cameras) {
        c.image.output_width = c.image.output_height = 640;
        c.image.scale_x = c.image.scale_y = 640. / c.calibration.width;
        c.image.offset_x = c.image.offset_y = .5 * c.image.scale_x - .5;
    }
    const auto native = load(still(0));
    auto raw = Tensor::empty_unpinned({640, 640, 3}, DataType::UInt8);
    for (int y = 0; y < 640; ++y)
        for (int x = 0; x < 640; ++x)
            std::copy_n(native.ptr<uint8_t>() + 3 * ((y * 6 + 2) * 3840 + x * 6 + 2), 3, raw.ptr<uint8_t>() + 3 * (y * 640 + x));
    RigDepthProjector projector(options);
    auto view = projector.observe({}, 0, 0, {});
    projector.rectify(view, raw);
    const auto& c = options.cameras[0];
    size_t pixels = 0;
    for (int y = 0; y < 512; ++y)
        for (int x = 0; x < 512; ++x) {
            const auto footprint = rigRectificationFootprint(c, Eigen::Matrix3d::Identity(), x, y, focal, focal, 255.5, 255.5);
            ASSERT_EQ(footprint, Eigen::Vector2d::Ones());
            const auto uv = rig::project(c.calibration, {(x - 255.5) / focal, (y - 255.5) / focal, 1.}, c.image, true, c.inverse_branch);
            ASSERT_TRUE(uv);
            std::array<uint8_t, 3> expected{};
            sampleRigImageArea(raw.ptr<uint8_t>(), 640, 640, float(uv->x()), float(uv->y()), 1., 1., expected.data());
            ASSERT_EQ(std::memcmp(expected.data(), view.image_rgb.ptr<uint8_t>() + 3 * (y * 512 + x), 3), 0);
            ++pixels;
        }
    record({{"test", "unit_face"}, {"pixels", pixels}, {"byte_mismatches", 0}});
}

TEST(SlamRigRectify, SessionWritesBothImageAssets) {
    const char* configured = std::getenv("LFS_RIG_RECTIFY_SESSION_ASSETS");
    if (!configured)
        GTEST_SKIP() << "LFS_RIG_RECTIFY_SESSION_ASSETS is unset";
    const auto root = std::filesystem::path(configured);
    if (!std::filesystem::exists(root / "both_files.json"))
        GTEST_SKIP() << "Bounded session asset capture unavailable";
    std::ifstream file(root / "both_files.json");
    const auto pairs = Json::parse(file);
    ASSERT_FALSE(pairs.empty());
    for (const auto& row : pairs) {
        EXPECT_GT(row["png_bytes"].get<size_t>(), 0u);
        EXPECT_GT(row["jpeg_bytes"].get<size_t>(), 0u);
        EXPECT_EQ(row["png_size"], Json::array({512, 512}));
        EXPECT_EQ(row["jpeg_size"], row["png_size"]);
    }
    const auto png = load(root / "both_files_sample.png"), jpeg = load(root / "both_files_sample.jpg");
    ASSERT_EQ(png.numel(), 512u * 512u * 3u);
    ASSERT_EQ(jpeg.numel(), png.numel());
    double difference = 0.;
    for (size_t i = 0; i < png.numel(); ++i)
        difference += std::abs(int(png.ptr<uint8_t>()[i]) - int(jpeg.ptr<uint8_t>()[i]));
    EXPECT_LT(difference / png.numel(), 3.);
    record({{"test", "both_session_assets"}, {"file_pairs", pairs.size()}, {"jpeg_mean_absolute_difference", difference / png.numel()}});
}

TEST(SlamRigRectify, ShiftDomainAndAdaptiveBracketAuditWitnesses) {
    constexpr int side = 64;
    const double f = 32. / std::tan(50. * M_PI / 180.);
    std::vector<float> points(side * side * 3), mask(side * side, 1.f);
    const auto field = [&](double xy_scale) {
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                const size_t p = size_t(y) * side + x;
                points[3 * p] = float((x - 31.5) / f * xy_scale);
                points[3 * p + 1] = float((y - 31.5) / f * xy_scale);
                points[3 * p + 2] = 1.f;
            }
    };
    const auto solve = [&] { return recoverMogeDepthShift(points, mask, side, side, f, f, 31.5, 31.5); };
    for (double expected : {-.8, 0., .5, 20., 200.}) {
        field(1 + expected);
        const auto result = solve();
        ASSERT_TRUE(result.valid) << int(result.status);
        EXPECT_EQ(result.status, MogeDepthCalibrationStatus::Converged);
        EXPECT_NEAR(result.shift, expected, 1e-5);
        EXPECT_GT(result.minimum_shifted_depth, result.positive_margin);
    }
    field(.5);
    const size_t p = 32 * side + 32;
    points[3 * p] = points[3 * p + 1] = 0;
    points[3 * p + 2] = .1f;
    auto result = solve();
    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.status, MogeDepthCalibrationStatus::DomainViolation);
    EXPECT_LE(result.minimum_shifted_depth, result.positive_margin);
    record({{"test", "negative_shift_witness"}, {"shift", result.shift}, {"valid", result.valid}, {"status", int(result.status)}, {"minimum_shifted_depth", result.minimum_shifted_depth}});
    field(-.1);
    result = solve();
    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.status, MogeDepthCalibrationStatus::NoFiniteMinimum);
    record({{"test", "divergent_shift_witness"}, {"shift", result.shift}, {"valid", result.valid}, {"status", int(result.status)}});
    mask.assign(mask.size(), 0.f);
    EXPECT_EQ(solve().status, MogeDepthCalibrationStatus::InsufficientSamples);
    EXPECT_EQ(recoverMogeDepthShift(points, mask, side, side, 0, f, 31.5, 31.5).status,
              MogeDepthCalibrationStatus::InvalidInput);
}

TEST(SlamRigRectify, LaterExposureCannotExpandRecordingSupport) {
    if (!std::filesystem::exists(still(0)))
        GTEST_SKIP() << "Real first-frame fixture unavailable";
    const auto raw = load(still(0));
    auto changed = raw.clone();
    const int width = int(raw.shape()[1]), height = int(raw.shape()[0]);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            auto* p = changed.ptr<uint8_t>() + 3 * (size_t(y) * width + x);
            if (p[0] == 37 && p[1] == 37 && p[2] == 37) {
                p[0] = uint8_t(x % 251 + 1);
                p[1] = uint8_t(y % 251 + 1);
                p[2] = 127;
            }
        }
    const auto options = cameras();
    EXPECT_FALSE(deriveRigImageSupport(options.cameras[0], changed).detected);
    RigDepthProjector projector(options);
    auto initial = projector.observe({}, 0, 1, {});
    projector.rectify(initial, raw);
    auto later = projector.observe({}, 0, 1, {});
    projector.rectify(later, changed);
    EXPECT_EQ(std::memcmp(initial.depth_valid_mask.data_ptr(), later.depth_valid_mask.data_ptr(), 512 * 512), 0);
}
