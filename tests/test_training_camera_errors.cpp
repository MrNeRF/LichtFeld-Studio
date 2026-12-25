/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/error_envelope.hpp"
#include "core/error_latch.hpp"
#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "io/project_document.hpp"
#include "licht_test_support.hpp"
#include "training/components/temporal_motion_state.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/strategies/mcmc.hpp"
#include "training/strategies/mrnf.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"

#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stop_token>
#include <string>
#include <string_view>

namespace lfs::training {
    struct TrainerCameraErrorTestAccess {
        static auto step(Trainer& trainer, core::Camera& camera,
                         bool headless, bool gut = false, bool undistort = false,
                         bool surface_consistent_depth = false) {
            trainer.params_.optimization.headless = headless;
            trainer.params_.optimization.gut = gut;
            trainer.params_.optimization.undistort = undistort;
            trainer.params_.optimization.surface_consistent_depth = surface_consistent_depth;
            Trainer::CameraBatch batch;
            return trainer.train_step(1, &camera, {}, batch, {});
        }

        // A step whose stop was already requested returns Stop once the camera passed its checks.
        static std::string camera_check_error(const std::shared_ptr<core::Camera>& camera, const bool undistort,
                                              const bool surface_consistent_depth = false) {
            core::Scene s;
            s.addCamera("camera.png", s.addGroup("Cameras"), camera);
            Trainer trainer(s);
            trainer.params_.optimization.headless = true;
            trainer.params_.optimization.gut = false;
            trainer.params_.optimization.undistort = undistort;
            trainer.params_.optimization.surface_consistent_depth = surface_consistent_depth;
            Trainer::CameraBatch batch;
            batch.completed = 1;
            std::stop_source stop;
            stop.request_stop();
            const auto result = trainer.train_step(1, camera.get(), {}, batch, stop.get_token());
            if (!result)
                return std::string(result.error().user_message());
            return *result == Trainer::StepDisposition::Stop ? std::string{} : "the step ran";
        }

        static core::Tensor random_background(Trainer& trainer, int width, int height, int iteration) {
            return trainer.get_random_background_for_camera(width, height, iteration);
        }
    };
} // namespace lfs::training

namespace {
    using namespace lfs::core;

    class TrainingCameraErrors : public testing::Test {
    protected:
        Scene scene;

        static std::shared_ptr<Camera> make_camera(const CameraModelType model, Tensor radial, Tensor tangential) {
            return std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 100.0f,
                                            100.0f, 32.0f, 32.0f, std::move(radial), std::move(tangential), model,
                                            "camera.png", std::filesystem::path{}, std::filesystem::path{}, 64, 64, 0);
        }

        // A COLMAP OPENCV pinhole lens, k1 k2 p1 p2, which FastGS projects without undistorting its images.
        static std::shared_ptr<Camera> opencv_camera() {
            return make_camera(CameraModelType::PINHOLE, Tensor::from_vector({-0.05f, 0.01f}, {2}, Device::CPU),
                               Tensor::from_vector({0.001f, -0.001f}, {2}, Device::CPU));
        }

        void check(bool headless, bool radial, bool tangential, CameraModelType model,
                   std::string_view expected, std::string_view expected_key = {},
                   bool gut = false, bool undistort = false, bool surface_consistent_depth = false) {
            check(make_camera(model, radial ? Tensor::full({4}, 0.01f, Device::CPU) : Tensor{},
                              tangential ? Tensor::full({2}, 0.01f, Device::CPU) : Tensor{}),
                  headless, expected, expected_key, gut, undistort, surface_consistent_depth);
        }

        void check(const std::shared_ptr<Camera>& camera, bool headless, std::string_view expected,
                   std::string_view expected_key = {}, bool gut = false, bool undistort = false,
                   bool surface_consistent_depth = false) {
            Scene test_scene;
            test_scene.addCamera("camera.png", test_scene.addGroup("Cameras"), camera);
            lfs::training::Trainer trainer(test_scene);
            const auto result = lfs::training::TrainerCameraErrorTestAccess::step(
                trainer, *camera, headless, gut, undistort, surface_consistent_depth);
            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
            EXPECT_EQ(result.error().domain(), lfs::ErrorDomain::Training);
            EXPECT_EQ(result.error().user_message(), expected);
            // The stored error, log formatter and MCP envelope must remain readable.
            lfs::core::ErrorLatch stored;
            stored.set(result.error());
            ASSERT_TRUE(stored.get().has_value());
            EXPECT_EQ(stored.get()->user_message(), expected);
            EXPECT_EQ(lfs::format_for_developer(result.error()).find("messages.err_"), std::string::npos);
            const auto wire = lfs::core::to_wire_envelope(result.error());
            EXPECT_EQ(wire["message"].get<std::string>(), expected);
            EXPECT_EQ(wire.dump().find("messages.err_"), std::string::npos);
            std::string_view key;
            for (const auto& field : result.error().frames().front().fields.entries()) {
                if (field.key == "message_key") {
                    const auto* value = std::get_if<std::string>(&field.value);
                    ASSERT_NE(value, nullptr);
                    key = *value;
                }
            }
            EXPECT_EQ(key, expected_key);
            EXPECT_EQ(trainer.get_current_iteration(), 0);
        }
    };

    TEST_F(TrainingCameraErrors, GuiRadialDistortionPointsToPanel) {
        check(false, true, false, CameraModelType::PINHOLE,
              "Distorted images detected. Enable GUT or Undistort in the Training panel to train on cameras with distortion.", "messages.err_distorted_images");
    }

    TEST_F(TrainingCameraErrors, GuiTangentialDistortionPointsToPanel) {
        // OpenCV has no third tangential coefficient, so FastGS cannot project this lens.
        check(make_camera(CameraModelType::PINHOLE, Tensor{}, Tensor::full({3}, 0.01f, Device::CPU)), false,
              "Distorted images detected. Enable GUT or Undistort in the Training panel to train on cameras with distortion.", "messages.err_distorted_images");
    }

    TEST_F(TrainingCameraErrors, GuiNonPinholePointsToPanel) {
        check(false, false, false, CameraModelType::EQUIRECTANGULAR,
              "Enable GUT or Undistort in the Training panel to train on cameras with a non-pinhole model.", "messages.err_non_pinhole");
    }

    TEST_F(TrainingCameraErrors, HeadlessDistortionKeepsFlags) {
        check(true, true, false, CameraModelType::PINHOLE,
              "Distorted images detected. Use --gut or --undistort to train on cameras with distortion.");
    }

    TEST_F(TrainingCameraErrors, HeadlessNonPinholeKeepsFlags) {
        check(true, false, false, CameraModelType::EQUIRECTANGULAR,
              "Use --gut or --undistort to train on cameras with non-pinhole model.");
    }

    TEST_F(TrainingCameraErrors, UnpreparedNativeLensesRejectedUnderUndistort) {
        check(true, false, false, CameraModelType::FISHEYE,
              "Use --gut or --undistort to train on cameras with non-pinhole model.", {}, false, true);
        check(opencv_camera(), true,
              "Distorted images detected. Use --gut or --undistort to train on cameras with distortion.", {}, false, true);
    }

    TEST_F(TrainingCameraErrors, NativeLensesAcceptSurfaceConsistentDepth) {
        if (lfs::core::default_gpu_backend() == lfs::core::GpuBackend::Vulkan)
            GTEST_SKIP() << "The Vulkan rasterizer draws pinhole cameras only";
        using Access = lfs::training::TrainerCameraErrorTestAccess;
        for (const auto& cam : {make_camera(CameraModelType::FISHEYE, Tensor::full({4}, 0.01f, Device::CPU), {}),
                                make_camera(CameraModelType::THIN_PRISM_FISHEYE, Tensor::full({4}, 0.01f, Device::CPU),
                                            Tensor::full({4}, 0.001f, Device::CPU)),
                                opencv_camera()}) {
            EXPECT_EQ(Access::camera_check_error(cam, false, true), "");
        }
    }

    TEST_F(TrainingCameraErrors, SupportedNativePinholeLensesPassCameraChecks) {
        if (lfs::core::default_gpu_backend() == lfs::core::GpuBackend::Vulkan)
            GTEST_SKIP() << "The Vulkan rasterizer draws pinhole cameras only";
        using Access = lfs::training::TrainerCameraErrorTestAccess;
        const auto opencv = opencv_camera();
        ASSERT_TRUE(lfs::training::resolve_fastgs_lens(*opencv).has_value());
        EXPECT_EQ(lfs::training::resolve_fastgs_lens(*opencv)->kind, lfs::core::ProjectionKind::DistortedPerspective);
        EXPECT_EQ(Access::camera_check_error(opencv, false), "");

        for (const size_t radial_n : {size_t{2}, size_t{6}}) {
            const auto zero_opencv = make_camera(CameraModelType::PINHOLE, Tensor::zeros({radial_n}, Device::CPU), Tensor::zeros({2}, Device::CPU));
            ASSERT_TRUE(lfs::training::resolve_fastgs_lens(*zero_opencv).has_value());
            EXPECT_EQ(lfs::training::resolve_fastgs_lens(*zero_opencv)->kind, lfs::core::ProjectionKind::Pinhole);
            for (const bool undistort : {false, true})
                EXPECT_EQ(Access::camera_check_error(zero_opencv, undistort), "") << "radial=" << radial_n << " undistort=" << undistort;
        }
    }

    TEST_F(TrainingCameraErrors, UnpreparedUndistortionStillRejectsDistortion) {
        check(true, true, false, CameraModelType::PINHOLE,
              "Distorted images detected. Use --gut or --undistort to train on cameras with distortion.", {}, false, true);
    }

    TEST_F(TrainingCameraErrors, GutOrthoRejectionIsUnchanged) {
        check(false, false, false, CameraModelType::ORTHO,
              "Training on cameras with ortho model is not supported yet.", {}, true);
    }

    TEST_F(TrainingCameraErrors, RandomBackgroundFollowsCameraShapeAtEqualPixelCount) {
        scene.addCamera("camera.png", scene.addGroup("Cameras"),
                        std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                                                 100.0f, 100.0f, 4.0f, 3.0f, Tensor{}, Tensor{},
                                                 CameraModelType::PINHOLE, "camera.png", std::filesystem::path{},
                                                 std::filesystem::path{}, 8, 6, 0));
        lfs::training::Trainer trainer(scene);
        using Access = lfs::training::TrainerCameraErrorTestAccess;
        EXPECT_EQ(Access::random_background(trainer, 8, 6, 1).shape(), TensorShape({3, 6, 8}));
        EXPECT_EQ(Access::random_background(trainer, 6, 8, 2).shape(), TensorShape({3, 8, 6}));
    }

    TEST_F(TrainingCameraErrors, MrnfTemporalExportExcludesDeletedRowsAndTheirMotion) {
        if (lfs::core::default_gpu_backend() == lfs::core::GpuBackend::Vulkan)
            GTEST_SKIP() << "Vulkan has no operations for splats that move over time";
        using namespace lfs::training;
        const lfs::test::licht::TemporaryDirectory directory("mrnf-temporal-export");
        SplatData model(
            0, Tensor::from_vector(std::vector<float>{1.f, 0.f, 2.f, 2.f, 0.f, 2.f, 3.f, 0.f, 2.f}, {3, 3}, Device::CUDA),
            Tensor::full({3, 1, 3}, 0.2f, Device::CUDA),
            Tensor{}, Tensor::full({3, 3}, -2.f, Device::CUDA),
            Tensor::from_vector(std::vector<float>{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f},
                                {3, 4}, Device::CUDA),
            Tensor::zeros({3, 1}, Device::CUDA), 1.f);
        auto strategy = std::make_unique<MRNF>(model);
        auto options = param::OptimizationParameters::mrnf_defaults();
        options.max_cap = 3;
        options.gut = false;
        strategy->initialize(options);
        const std::array motion{
            TemporalMotion{.center_seconds = 0.25},
            TemporalMotion{.center_seconds = 0.50},
            TemporalMotion{.center_seconds = 0.75},
        };
        strategy->initialize_temporal_motion(motion);
        param::TrainingParameters params;
        params.temporal_training = true;
        params.apply_temporal_defaults();
        params.optimization.max_cap = 3;
        params.optimization.sh_degree = 0;
        params.dataset.output_path = directory.path;
        params.dataset.output_name = "temporal";
        params.export_formats = {param::OutputFormat::PLY};
        std::stringstream checkpoint;
        const auto written = serialize_checkpoint(checkpoint, 1, *strategy, params, nullptr, nullptr, nullptr);
        ASSERT_TRUE(written) << lfs::format_for_developer(written.error());

        const auto image = directory.path / "view.png";
        lfs::test::licht::write_file_bytes(image, lfs::test::licht::one_pixel_png());
        const auto group = scene.addGroup("Cameras");
        for (int i = 0; i < 4; ++i) {
            auto camera = std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                32.f, 32.f, 16.f, 16.f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                std::to_string(i), image, std::filesystem::path{}, 32, 32, i);
            camera->set_capture_seconds(i * 0.25);
            const auto id = scene.addCamera(std::to_string(i), group, camera);
            scene.setCameraTrainingEnabled(id, i == 1 || i == 2);
        }
        scene.setTrainingModelNode(scene.addSplat("Model", std::make_unique<SplatData>(model.clone())));
        Trainer trainer(scene);
        auto active = scene.getActiveCameras();
        ASSERT_EQ(active.size(), 2u);
        const auto checkpoint_path = directory.path / "temporal.resume";
        lfs::test::licht::write_file_bytes(checkpoint_path, std::as_bytes(std::span(checkpoint.view())));
        auto initialized = trainer.initialize(params, active);
        ASSERT_TRUE(initialized) << initialized.error();
        const auto saved_time = active.front()->capture_seconds();
        active.front()->set_capture_seconds(std::nullopt);
        EXPECT_FALSE(trainer.load_checkpoint(checkpoint, written->bytes));
        EXPECT_FALSE(trainer.temporal_observation_range());
        active.front()->set_capture_seconds(saved_time);
        params.resume_checkpoint = checkpoint_path;
        auto restored = trainer.initialize(params);
        ASSERT_TRUE(restored) << restored.error();
        auto static_params = params;
        static_params.temporal_training = false;
        EXPECT_FALSE(trainer.initialize(static_params, active, Trainer::TemporalInitialization{motion}));
        EXPECT_EQ(trainer.get_current_iteration(), 1);
        ASSERT_TRUE(trainer.temporal_observation_range());
        EXPECT_DOUBLE_EQ(trainer.temporal_observation_range()->first_seconds, 0.25);
        EXPECT_DOUBLE_EQ(trainer.temporal_observation_range()->last_seconds, 0.5);
        ASSERT_EQ(trainer.get_strategy().get_model().size(), 3u);
        auto& restored_model = trainer.get_strategy_mutable().get_model();
        restored_model.deleted() = Tensor::from_vector(std::vector<int>{0, 1, 0}, {3}, Device::CUDA).to(DataType::Bool);
        const auto saved = export_final_splats(trainer, params);
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());
        EXPECT_EQ(restored_model.size(), 3u);
        const auto output = directory.path / "temporal.ply";

        std::ifstream ply(output, std::ios::binary);
        ASSERT_TRUE(ply.is_open());
        std::vector<std::string> properties;
        bool selected_time_range = false;
        bool two_vertices = false;
        for (std::string line; std::getline(ply, line) && line != "end_header";) {
            selected_time_range |= line == "comment lichtfeld_time_range 0.25 0.5";
            two_vertices |= line == "element vertex 2";
            if (line.starts_with("property float "))
                properties.push_back(line.substr(15));
        }
        EXPECT_TRUE(selected_time_range);
        ASSERT_TRUE(two_vertices);
        const auto x = std::ranges::find(properties, "x");
        const auto time = std::ranges::find(properties, "time_seconds");
        ASSERT_NE(x, properties.end());
        ASSERT_NE(time, properties.end());
        std::vector<float> row(properties.size());
        for (const size_t source : {0, 2}) {
            ASSERT_TRUE(ply.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float)));
            EXPECT_FLOAT_EQ(row[x - properties.begin()], static_cast<float>(source + 1));
            EXPECT_FLOAT_EQ(row[time - properties.begin()], static_cast<float>(motion[source].center_seconds));
        }
        EXPECT_EQ(ply.peek(), std::char_traits<char>::eof());

        auto invalid_motion = motion;
        invalid_motion.front().center_seconds = std::numeric_limits<double>::max();
        dynamic_cast<MRNF&>(trainer.get_strategy_mutable()).restore_temporal_motion(std::make_unique<TemporalMotionState>(invalid_motion));
        params.dataset.output_name = "invalid-motion";
        const auto failed = export_final_splats(trainer, params);
        ASSERT_FALSE(failed);
        EXPECT_EQ(failed.error().code(), lfs::ErrorCode::InvalidArgument);
        EXPECT_FALSE(native_fs::exists(directory.path / "invalid-motion.ply"));
    }
} // namespace
