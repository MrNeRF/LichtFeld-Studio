/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera_types.h"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "licht_test_support.hpp"
#include "preprocessing/lens_lookup.hpp"
#include "preprocessing/lens_views.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <gtest/gtest.h>
#include <numbers>
#include <vector>

namespace {

    using lfs::preprocessing::LensCamera;
    using lfs::preprocessing::LensFace;
    using lfs::preprocessing::LensFaceInference;
    using lfs::preprocessing::LensFaceOutputs;

    constexpr float kRadius = 3.0f;
    constexpr int kFaceSize = 112;

    // Equidistant lens whose image corners see `corner_angle` off axis.
    LensCamera fisheye(const int size, const double corner_angle) {
        LensCamera camera;
        camera.projection.model = static_cast<int>(lfs::core::CameraModelType::FISHEYE);
        camera.width = camera.height = size;
        camera.fx = camera.fy = static_cast<float>(0.5 * size * std::numbers::sqrt2 / corner_angle);
        camera.cx = camera.cy = 0.5f * size;
        return camera;
    }

    LensCamera panorama(const int width) {
        LensCamera camera;
        camera.projection.model = static_cast<int>(lfs::core::CameraModelType::EQUIRECTANGULAR);
        camera.width = width;
        camera.height = width / 2;
        return camera;
    }

    // Every face looks at the inside of a sphere around the camera; face k answers with its scale off by
    // 1 + 0.15 k, as separate monocular estimates do.
    LensFaceInference sphere_inside(const std::vector<LensFace>& faces, int& calls) {
        return [&faces, &calls](const std::vector<float>&, const LensFace& face) {
            EXPECT_FLOAT_EQ(face.focal, faces.at(static_cast<size_t>(calls)).focal);
            const int size = face.size;
            const float focal = face.focal;
            const float scale = 1.0f + 0.15f * static_cast<float>(calls++);
            const float half = 0.5f * static_cast<float>(size);
            LensFaceOutputs out;
            out.points.resize(static_cast<size_t>(size) * size * 3);
            out.normals.resize(out.points.size());
            out.mask.assign(static_cast<size_t>(size) * size, 1.0f);
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const float r[3] = {(x + 0.5f - half) / focal, (y + 0.5f - half) / focal, 1.0f};
                    const float len = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                    for (int c = 0; c < 3; ++c) {
                        out.points[(static_cast<size_t>(y) * size + x) * 3 + c] = scale * kRadius * r[c] / len;
                        out.normals[(static_cast<size_t>(y) * size + x) * 3 + c] = -r[c] / len;
                    }
                }
            }
            return out;
        };
    }

    struct SphereCheck {
        double coverage = 0.0;
        double distance_error_p99 = 0.0;
        double normal_dot_p01 = 0.0;
        int faces = 0;
    };

    SphereCheck gather_sphere(const LensCamera& camera) {
        const auto faces = lfs::preprocessing::plan_lens_faces(camera, kFaceSize);
        int calls = 0;
        const std::vector<float> image(static_cast<size_t>(camera.width) * camera.height * 3, 0.5f);
        const auto priors = lfs::preprocessing::estimate_lens_priors(image, camera, camera, kFaceSize,
                                                                     sphere_inside(faces, calls));
        auto rays_gpu = lfs::core::Tensor::empty(
            {static_cast<size_t>(camera.height), static_cast<size_t>(camera.width), 3}, lfs::core::Device::CUDA);
        lfs::preprocessing::lens_rays(camera, rays_gpu.ptr<float>(), rays_gpu.stream());
        const auto rays = rays_gpu.to_vector();

        size_t valid = 0;
        std::vector<double> errors;
        std::vector<double> dots;
        for (size_t p = 0; p < priors.distance.size(); ++p) {
            if (!std::isfinite(rays[3 * p]))
                continue;
            ++valid;
            if (!(priors.distance[p] > 0.0f))
                continue;
            errors.push_back(std::abs(priors.distance[p] - kRadius) / kRadius);
            double dot = 0.0;
            for (int c = 0; c < 3; ++c)
                dot += priors.normal[3 * p + c] * rays[3 * p + c];
            dots.push_back(dot);
        }
        SphereCheck check;
        check.faces = priors.faces;
        check.coverage = valid ? static_cast<double>(errors.size()) / static_cast<double>(valid) : 0.0;
        if (!errors.empty()) {
            std::sort(errors.begin(), errors.end());
            std::sort(dots.begin(), dots.end(), std::greater<>());
            check.distance_error_p99 = errors[errors.size() * 99 / 100];
            check.normal_dot_p01 = dots[dots.size() * 99 / 100];
        }
        return check;
    }

} // namespace

// Catches faces gathered with the wrong rotation (normals and distances land on other pixels), camera Z stored
// instead of the distance along the ray, faces left at their own scale, and lens regions no face covers.
TEST(LensPriors, WideFisheyeRingRecoversRayDistanceAndNormals) {
    const auto check = gather_sphere(fisheye(256, 95.0 * std::numbers::pi / 180.0));
    EXPECT_EQ(check.faces, 9);
    EXPECT_GT(check.coverage, 0.995);
    EXPECT_LT(check.distance_error_p99, 0.01);
    EXPECT_LT(check.normal_dot_p01, -0.999);
}

// A 3:2 full-frame fisheye reaches far past the front face sideways but barely up and down: faces there would
// be mostly fill around a thin strip of image.
TEST(LensPriors, FullFrameFisheyeSkipsDirectionsTheImageDoesNotReach) {
    LensCamera camera = fisheye(300, 88.0 * std::numbers::pi / 180.0);
    camera.height = 200;
    camera.cy = 100.0f;
    const auto faces = lfs::preprocessing::plan_lens_faces(camera, kFaceSize);
    EXPECT_LT(faces.size(), 9u);
    const auto check = gather_sphere(camera);
    EXPECT_GT(check.coverage, 0.995);
    EXPECT_LT(check.distance_error_p99, 0.01);
}

TEST(LensPriors, ModerateFisheyeUsesOneFace) {
    const auto check = gather_sphere(fisheye(256, 40.0 * std::numbers::pi / 180.0));
    EXPECT_EQ(check.faces, 1);
    EXPECT_GT(check.coverage, 0.995);
    EXPECT_LT(check.distance_error_p99, 0.01);
    EXPECT_LT(check.normal_dot_p01, -0.999);
}

TEST(LensPriors, PanoramaCubeCoversEveryDirection) {
    const auto check = gather_sphere(panorama(256));
    EXPECT_EQ(check.faces, 6);
    EXPECT_GT(check.coverage, 0.995);
    EXPECT_LT(check.distance_error_p99, 0.01);
    EXPECT_LT(check.normal_dot_p01, -0.999);
}

TEST(LensPriors, PanoramaFaceSamplingWrapsLongitudeAndClampsPoles) {
    const auto camera = panorama(16);
    constexpr int size = 17;
    const auto faces = lfs::preprocessing::plan_lens_faces(camera, size);
    std::vector<float> image(static_cast<size_t>(camera.width) * camera.height * 3, 0.2f);
    for (int y = 0; y < camera.height; ++y) {
        const auto last = (static_cast<size_t>(y) * camera.width + camera.width - 1) * 3;
        image[last] = 0.6f;
    }
    int calls = 0;
    const auto infer = sphere_inside(faces, calls);
    const auto result = lfs::preprocessing::estimate_lens_priors(
        image, camera, camera, size, [&](const std::vector<float>& rgb, const LensFace& face) {
            const auto center = (static_cast<size_t>(size / 2) * size + size / 2) * 3;
            if (face.rotation[8] < -0.5f)
                EXPECT_NEAR(rgb[center], 0.4f, 1e-5f);
            if (std::abs(face.rotation[7]) > 0.5f)
                EXPECT_NEAR(rgb[center + 1], 0.2f, 1e-5f);
            return infer(rgb, face);
        });
    EXPECT_EQ(result.faces, 6);
}

TEST(LensPriors, VideoFaceKeepsRgbAndValidityInTheSameProjection) {
    using namespace lfs::core;
    using namespace lfs::preprocessing;
    const auto camera = panorama(16);
    constexpr size_t size = 17;
    const auto faces = plan_lens_faces(camera, size);
    auto rgb = Tensor::empty({8, 16, 3}, Device::CPU, DataType::UInt8);
    auto valid = Tensor::empty({8, 16}, Device::CPU, DataType::UInt8);
    std::fill_n(rgb.ptr<uint8_t>(), 8 * 16 * 3, 73);
    std::fill_n(valid.ptr<uint8_t>(), 8 * 16, 255);
    std::fill_n(valid.ptr<uint8_t>() + 3 * 16, 2 * 16, 0);
    const auto input = rgb.cuda();
    const auto mask = valid.cuda();
    auto output = Tensor::empty({size, size, 3}, Device::CUDA, DataType::UInt8);
    auto projected = Tensor::empty({size, size}, Device::CUDA, DataType::UInt8);

    sample_lens_face_u8(input.ptr<uint8_t>(), mask.ptr<uint8_t>(), camera, faces.back(),
                        output.ptr<uint8_t>(), projected.ptr<uint8_t>(), output.stream());
    const auto rgb_cpu = output.cpu();
    const auto mask_cpu = projected.cpu();
    constexpr size_t center = size / 2 * size + size / 2;
    EXPECT_EQ(rgb_cpu.ptr<uint8_t>()[center * 3], 73);
    EXPECT_EQ(mask_cpu.ptr<uint8_t>()[center], 0);
    EXPECT_EQ(mask_cpu.ptr<uint8_t>()[size / 2], 255);
}

TEST(LensPriors, FullResolutionImageUsesItsPanoramaLens) {
    namespace fs = std::filesystem;
    using namespace lfs::preprocessing;
    lfs::test::licht::TemporaryDirectory dataset;
    const auto full = dataset.path / "images";
    const auto small = dataset.path / "images_2";
    fs::create_directories(full / "a");
    fs::create_directories(small / "a");
    const std::vector<uint8_t> pixels(112 * 56 * 3, 128);
    ASSERT_TRUE(lfs::core::save_png(full / "frame.png", pixels.data(), 112, 56, 3, 8, 1));
    ASSERT_TRUE(lfs::core::save_png(small / "frame.png", pixels.data(), 56, 28, 3, 8, 1));
    fs::copy_file(small / "frame.png", small / "a/b.png");
    fs::copy_file(full / "frame.png", full / "a/b.png");
    fs::copy_file(full / "frame.png", full / "b.png");
    fs::copy_file(full / "frame.png", full / "shared.png");
    fs::copy_file(small / "frame.png", small / "shared.png");
    std::ofstream(dataset.path / "transforms.json") << R"({
        "camera_model":"EQUIRECTANGULAR","w":56,"h":28,"fl_x":28,"fl_y":28,"cx":28,"cy":14,
        "frames":[
            {"file_path":"images_2/frame.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
            {"file_path":"images_2/a/b.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
            {"file_path":"images_2/shared.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
            {"file_path":"images/shared.png","camera_model":"PINHOLE",
             "transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
        ]
    })";

    lfs::core::param::PreprocessParameters params;
    params.dataset_path = dataset.path;
    for (const auto& path : {small / "frame.png", full / "frame.png", full / "a/b.png"}) {
        SCOPED_TRACE(path);
        const auto lens = lookup_lens_source(params, path);
        ASSERT_TRUE(lens);
        EXPECT_EQ(lens->projection.model, static_cast<int>(lfs::core::CameraModelType::EQUIRECTANGULAR));
    }
    EXPECT_FALSE(lookup_lens_source(params, full / "shared.png"));
    EXPECT_FALSE(lookup_lens_source(params, full / "b.png"));
    ASSERT_TRUE(fs::remove(full / "a/b.png"));
    EXPECT_FALSE(lookup_lens_source(params, full / "a/b.png"));
}

// Fails if a lens without a single valid ray is handed to the face estimate, which then throws and ends the
// batch for every image. Such an image is estimated as it is.
TEST(LensPriors, LensWithoutValidRayIsEstimatedRaw) {
    namespace fs = std::filesystem;
    using namespace lfs::preprocessing;
    lfs::test::licht::TemporaryDirectory dataset;
    fs::create_directories(dataset.path / "images");
    const std::vector<uint8_t> pixels(56 * 28 * 3, 128);
    ASSERT_TRUE(lfs::core::save_png(dataset.path / "images/frame.png", pixels.data(), 56, 28, 3, 8, 1));
    // Every pixel lies further than pi off the axis of this equidistant lens.
    std::ofstream(dataset.path / "transforms.json") << R"({
        "camera_model":"OPENCV_FISHEYE","w":56,"h":28,"fl_x":0.1,"fl_y":0.1,"cx":28,"cy":14,
        "k1":0,"k2":0,"k3":0,"k4":0,
        "frames":[{"file_path":"images/frame.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]
    })";
    lfs::core::param::PreprocessParameters params;
    params.dataset_path = dataset.path;
    const auto lens = lookup_lens_source(params, dataset.path / "images/frame.png");
    EXPECT_FALSE(lens);
    if (lens)
        EXPECT_THROW((void)plan_lens_faces(*lens, 64), std::runtime_error);
}

TEST(LensPriors, PanoramaCallbackReceivesExactFaceFocal) {
    using namespace lfs::preprocessing;
    const auto camera = panorama(32);
    constexpr int size = 32;
    const float expected_focal = 0.5f * static_cast<float>(size) / std::tan(50.0f * (3.14159265358979323846f / 180.0f));
    const std::vector<float> image(static_cast<size_t>(camera.width) * camera.height * 3, 0.5f);
    int seen_faces = 0;
    const auto result = estimate_lens_priors(
        image, camera, camera, size, [&](const std::vector<float>&, const LensFace& face) {
            ++seen_faces;
            EXPECT_EQ(face.size, size);
            EXPECT_NEAR(face.focal, expected_focal, 1e-4f);
            LensFaceOutputs out;
            out.points.assign(static_cast<size_t>(size) * size * 3, 0.0f);
            out.normals.assign(static_cast<size_t>(size) * size * 3, 0.0f);
            out.mask.assign(static_cast<size_t>(size) * size, 1.0f);
            for (size_t i = 0; i < static_cast<size_t>(size) * size; ++i) {
                out.points[i * 3 + 2] = 2.0f;
                out.normals[i * 3 + 2] = -1.0f;
            }
            return out;
        });
    EXPECT_EQ(seen_faces, 6);
    EXPECT_EQ(result.faces, 6);
}

TEST(LensPriors, LookupPinholeSourceReturnsCalibratedPinholeIntrinsics) {
    namespace fs = std::filesystem;
    using namespace lfs::preprocessing;
    lfs::test::licht::TemporaryDirectory dataset;
    fs::create_directories(dataset.path / "images");
    const std::vector<uint8_t> pixels(120 * 80 * 3, 128);
    ASSERT_TRUE(lfs::core::save_png(dataset.path / "images/pinhole.png", pixels.data(), 120, 80, 3, 8, 1));
    std::ofstream(dataset.path / "transforms.json") << R"({
        "camera_model":"PINHOLE","w":120,"h":80,"fl_x":95.5,"fl_y":96.25,"cx":61.0,"cy":39.5,
        "frames":[{"file_path":"images/pinhole.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]
    })";
    lfs::core::param::PreprocessParameters params;
    params.dataset_path = dataset.path;
    const auto path = dataset.path / "images/pinhole.png";
    EXPECT_FALSE(lookup_lens_source(params, path));
    const auto pinhole = lookup_pinhole_source(params, path);
    ASSERT_TRUE(pinhole);
    EXPECT_NEAR(pinhole->fx, 95.5f, 1e-4f);
    EXPECT_NEAR(pinhole->fy, 96.25f, 1e-4f);
    EXPECT_NEAR(pinhole->cx, 61.0f, 1e-4f);
    EXPECT_NEAR(pinhole->cy, 39.5f, 1e-4f);
}

TEST(LensPriors, GpuBatchedMatchesSphereDepthAndNormals) {
    using namespace lfs::core;
    using namespace lfs::preprocessing;
    const auto camera = panorama(256);
    const auto faces = plan_lens_faces(camera, kFaceSize);
    ASSERT_EQ(faces.size(), 6u);

    const std::vector<float> image(static_cast<size_t>(camera.width) * camera.height * 3, 0.5f);

    int batch_calls = 0;
    auto make_batch_infer = [&](const bool need_normals) -> LensFaceBatchGpuInference {
        return [&, need_normals](const Tensor& batch_nchw, const std::vector<LensFace>& req_faces) -> LensFaceBatchGpu {
            ++batch_calls;
            EXPECT_EQ(batch_nchw.shape(), TensorShape({req_faces.size(), 3, kFaceSize, kFaceSize}));
            const size_t B = req_faces.size();
            const size_t pix = static_cast<size_t>(kFaceSize) * kFaceSize;
            std::vector<float> depth(B * pix);
            std::vector<float> mask(B * pix, 1.0f);
            std::vector<float> normal;
            if (need_normals)
                normal.resize(B * pix * 3);
            const float half = 0.5f * static_cast<float>(kFaceSize);
            for (size_t b = 0; b < B; ++b) {
                const float focal = req_faces[b].focal;
                const float scale = 1.0f + 0.15f * static_cast<float>(b);
                for (int y = 0; y < kFaceSize; ++y) {
                    for (int x = 0; x < kFaceSize; ++x) {
                        const size_t idx = b * pix + static_cast<size_t>(y) * kFaceSize + x;
                        const float rx = (x + 0.5f - half) / focal;
                        const float ry = (y + 0.5f - half) / focal;
                        const float len = std::sqrt(rx * rx + ry * ry + 1.0f);
                        depth[idx] = scale * kRadius / len;
                        if (need_normals) {
                            normal[idx * 3 + 0] = -rx / len;
                            normal[idx * 3 + 1] = -ry / len;
                            normal[idx * 3 + 2] = -1.0f / len;
                        }
                    }
                }
            }
            LensFaceBatchGpu out;
            out.depth = Tensor::from_vector(depth, TensorShape({B, kFaceSize, kFaceSize}), Device::CUDA);
            out.mask = Tensor::from_vector(mask, TensorShape({B, kFaceSize, kFaceSize}), Device::CUDA);
            if (need_normals)
                out.normals = Tensor::from_vector(normal, TensorShape({B, kFaceSize, kFaceSize, 3}), Device::CUDA);
            return out;
        };
    };

    const auto full = estimate_lens_priors_gpu(image, camera, camera, faces,
                                               /*need_depth=*/true, /*need_normals=*/true,
                                               make_batch_infer(true));
    EXPECT_EQ(batch_calls, 1);
    EXPECT_EQ(full.faces, 6);
    ASSERT_EQ(full.distance.size(), static_cast<size_t>(camera.width) * camera.height);
    ASSERT_EQ(full.normal.size(), static_cast<size_t>(camera.width) * camera.height * 3);

    auto rays_gpu = Tensor::empty({static_cast<size_t>(camera.height), static_cast<size_t>(camera.width), 3},
                                  Device::CUDA);
    lens_rays(camera, rays_gpu.ptr<float>(), rays_gpu.stream());
    const auto rays = rays_gpu.to_vector();

    std::vector<double> errors, dots;
    for (size_t p = 0; p < full.distance.size(); ++p) {
        if (!std::isfinite(rays[3 * p]) || !(full.distance[p] > 0.0f))
            continue;
        errors.push_back(std::abs(full.distance[p] - kRadius) / kRadius);
        const double dot = full.normal[3 * p + 0] * rays[3 * p + 0] +
                           full.normal[3 * p + 1] * rays[3 * p + 1] +
                           full.normal[3 * p + 2] * rays[3 * p + 2];
        dots.push_back(dot);
    }
    std::sort(errors.begin(), errors.end());
    std::sort(dots.begin(), dots.end(), std::greater<>());
    ASSERT_FALSE(errors.empty());
    EXPECT_LT(errors[errors.size() * 99 / 100], 0.01);
    EXPECT_LT(dots[dots.size() * 99 / 100], -0.999);

    // Normals-only mode skips depth scale alignment and still produces exact unit normals.
    const auto normals_only = estimate_lens_priors_gpu(image, camera, camera, faces,
                                                       /*need_depth=*/false, /*need_normals=*/true,
                                                       make_batch_infer(true));
    EXPECT_TRUE(normals_only.distance.empty());
    ASSERT_EQ(normals_only.normal.size(), full.normal.size());
    for (size_t i = 0; i < normals_only.normal.size(); ++i)
        EXPECT_NEAR(normals_only.normal[i], full.normal[i], 1e-4f);
}
