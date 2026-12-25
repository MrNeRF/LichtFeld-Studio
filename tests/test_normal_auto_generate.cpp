/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "io/loader.hpp"
#include "preprocessing/preprocess.hpp"
#include "training/normal_auto_generate.hpp"

#include "core/error.hpp"
#include "core/source_site.hpp"
#include <array>
#include <expected>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

    class LogHandlerGuard {
    public:
        explicit LogHandlerGuard(lfs::core::LogHandler handler)
            : token_(lfs::core::Logger::get().add_log_handler(std::move(handler))) {}

        ~LogHandlerGuard() {
            lfs::core::Logger::get().remove_log_handler(token_);
        }

        LogHandlerGuard(const LogHandlerGuard&) = delete;
        LogHandlerGuard& operator=(const LogHandlerGuard&) = delete;

    private:
        lfs::core::LogHandlerToken token_;
    };

    std::shared_ptr<lfs::core::Camera> make_camera(const std::string& name,
                                                   const fs::path& image_path,
                                                   const fs::path& normal_path = {}) {
        auto cam = std::make_shared<lfs::core::Camera>(
            lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
            lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
            100.0f, 100.0f, 32.0f, 32.0f,
            lfs::core::Tensor(), lfs::core::Tensor(),
            lfs::core::CameraModelType::PINHOLE,
            name, image_path, fs::path{}, 64, 64, 0);
        if (!normal_path.empty())
            cam->set_normal_path(normal_path);
        return cam;
    }

    void write_file(const fs::path& path, const std::string& contents = "x") {
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out.is_open()) << path;
        out << contents;
    }

    void write_png_2x2(const fs::path& path, const unsigned char seed = 128) {
        fs::create_directories(path.parent_path());
        std::array<unsigned char, 2 * 2 * 3> pixels{};
        pixels.fill(seed);
        ASSERT_TRUE(lfs::core::save_png(path, pixels.data(), 2, 2, 3, 8, 6)) << path;
    }

    void write_transforms_dataset(const fs::path& root, const std::vector<std::string>& frame_paths) {
        const nlohmann::json identity = {
            {1, 0, 0, 0},
            {0, 1, 0, 0},
            {0, 0, 1, 0},
            {0, 0, 0, 1}};
        nlohmann::json frames = nlohmann::json::array();
        for (const auto& frame_path : frame_paths) {
            frames.push_back({{"file_path", frame_path}, {"transform_matrix", identity}});
        }
        write_file(root / "transforms.json",
                   nlohmann::json{{"w", 2}, {"h", 2}, {"fl_x", 2}, {"fl_y", 2}, {"frames", std::move(frames)}}.dump());
        write_file(root / "pointcloud.ply",
                   "ply\nformat ascii 1.0\nelement vertex 2\n"
                   "property float x\nproperty float y\nproperty float z\n"
                   "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                   "end_header\n0 0 -2 255 0 0\n1 0 -2 0 255 0\n");
    }

} // namespace

TEST(NormalAutoGenerateIntegration, GeneratesOnlyMissingAndAssociatesCameras) {
    const auto root = fs::temp_directory_path() / "lfs_normal_auto_generate_missing";
    fs::remove_all(root);
    const auto images = root / "images";
    const auto normals = root / "normals";
    fs::create_directories(images);

    const auto img_a = images / "a.jpg";
    const auto img_b = images / "b.jpg";
    const auto img_c = images / "c.jpg";
    write_file(img_a);
    write_file(img_b);
    write_file(img_c);
    write_file(normals / "a.png");

    auto cam_a = make_camera("a.jpg", img_a, normals / "a.png");
    auto cam_b = make_camera("b.jpg", img_b);
    auto cam_c = make_camera("c.jpg", img_c);
    ASSERT_TRUE(cam_a->has_normal());
    ASSERT_FALSE(cam_b->has_normal());
    ASSERT_FALSE(cam_c->has_normal());

    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_a, cam_b, cam_c};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.dataset.images = "images";
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<fs::path> requested;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress& progress)
            -> std::expected<void, lfs::Error> {
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                requested.push_back(jobs[i].image_path);
                write_file(jobs[i].normal_output_path, "normal");
                if (progress)
                    progress(i + 1, jobs.size(), jobs[i].image_path.filename().string());
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    EXPECT_TRUE(outcome.generated);
    ASSERT_EQ(requested.size(), 2u);
    EXPECT_EQ(requested[0], img_b);
    EXPECT_EQ(requested[1], img_c);
    EXPECT_TRUE(cam_a->has_normal());
    EXPECT_TRUE(cam_b->has_normal());
    EXPECT_TRUE(cam_c->has_normal());
    EXPECT_TRUE(fs::is_regular_file(normals / "b.jpg"));
    EXPECT_TRUE(fs::is_regular_file(normals / "c.jpg"));

    requested.clear();
    const auto second = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&)
            -> std::expected<void, lfs::Error> {
            for (const auto& job : jobs)
                requested.push_back(job.image_path);
            return {};
        });
    EXPECT_FALSE(second.generated);
    EXPECT_TRUE(requested.empty());
    EXPECT_EQ(second.normal.existing, 3u);

    fs::remove_all(root);
}

TEST(NormalAutoGenerateIntegration, FailingEstimatorLeavesTrainingWithoutPrior) {
    const auto root = fs::temp_directory_path() / "lfs_normal_auto_generate_fail";
    fs::remove_all(root);
    const auto images = root / "images";
    fs::create_directories(images);
    const auto img = images / "only.jpg";
    write_file(img);

    auto cam = make_camera("only.jpg", img);
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.dataset.images = "images";
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<std::string> warnings;
    LogHandlerGuard guard([&](lfs::core::LogLevel level, const lfs::core::SourceSite&,
                              const std::string_view message) {
        if (level >= lfs::core::LogLevel::Warn)
            warnings.emplace_back(message);
    });

    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [](const std::span<const lfs::training::PriorMapJob>,
           const lfs::training::PriorMapProgress&)
            -> std::expected<void, lfs::Error> {
            return std::unexpected(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "ONNX Runtime cannot initialise",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        });

    EXPECT_TRUE(outcome.failed);
    EXPECT_FALSE(outcome.generated);
    EXPECT_FALSE(cam->has_normal());
    ASSERT_FALSE(warnings.empty());
    EXPECT_NE(outcome.warning.find("Continuing without the prior"), std::string::npos);
    bool saw_warning = false;
    for (const auto& line : warnings) {
        if (line.find("Continuing without the prior") != std::string::npos &&
            line.find("ONNX Runtime cannot initialise") != std::string::npos) {
            saw_warning = true;
        }
    }
    EXPECT_TRUE(saw_warning);

    fs::remove_all(root);
}

TEST(NormalAutoGenerateIntegration, PrefersFullResolutionImagesFolder) {
    const auto root = fs::temp_directory_path() / "lfs_normal_auto_generate_fullres";
    fs::remove_all(root);
    const auto original = root / "images";
    const auto training = root / "images_8";
    fs::create_directories(original);
    fs::create_directories(training);

    const auto orig_a = original / "a.jpg";
    const auto train_a = training / "a.jpg";
    write_file(orig_a, "full");
    write_file(train_a, "small");

    auto cam = make_camera("a.jpg", train_a);
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.dataset.images = "images_8";
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<lfs::training::PriorMapJob> seen;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&)
            -> std::expected<void, lfs::Error> {
            for (const auto& job : jobs) {
                seen.push_back(job);
                write_file(job.normal_output_path, "normal");
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    EXPECT_TRUE(outcome.generated);
    ASSERT_EQ(seen.size(), 1u);
    EXPECT_EQ(seen[0].image_path, orig_a);
    EXPECT_EQ(seen[0].normal_output_path, root / "normals" / "a.jpg");
    EXPECT_TRUE(cam->has_normal());

    fs::remove_all(root);
}

TEST(NormalAutoGenerateIntegration, FallsBackToTrainingFolderWhenImagesMissing) {
    const auto root = fs::temp_directory_path() / "lfs_normal_auto_generate_no_fullres";
    fs::remove_all(root);
    const auto training = root / "images_8";
    fs::create_directories(training);
    const auto train_a = training / "a.jpg";
    write_file(train_a);

    auto cam = make_camera("a.jpg", train_a);
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.dataset.images = "images_8";
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<fs::path> requested;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&)
            -> std::expected<void, lfs::Error> {
            for (const auto& job : jobs) {
                requested.push_back(job.image_path);
                write_file(job.normal_output_path, "normal");
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    ASSERT_EQ(requested.size(), 1u);
    EXPECT_EQ(requested[0], train_a);

    fs::remove_all(root);
}

TEST(NormalAutoGenerateIntegration, OverwritesExistingMapWhenCameraHasNone) {
    const auto root = fs::temp_directory_path() / "lfs_normal_auto_generate_overwrite";
    fs::remove_all(root);
    const auto images = root / "images";
    const auto normals = root / "normals";
    fs::create_directories(images);
    const auto img = images / "stale.jpg";
    write_file(img);
    write_file(normals / "stale.jpg", "stale");

    auto cam = make_camera("stale.jpg", img);
    ASSERT_FALSE(cam->has_normal());
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.dataset.images = "images";
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<fs::path> outputs;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&)
            -> std::expected<void, lfs::Error> {
            for (const auto& job : jobs) {
                outputs.push_back(job.normal_output_path);
                write_file(job.normal_output_path, "fresh");
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0], normals / "stale.jpg");
    EXPECT_TRUE(cam->has_normal());
    std::ifstream in(normals / "stale.jpg");
    std::string body;
    in >> body;
    EXPECT_EQ(body, "fresh");
    in.close(); // Windows cannot remove a file that is still open.

    fs::remove_all(root);
}

TEST(NormalAutoGenerate, PriorLoadingEnabledForBothBackends) {
    lfs::core::param::OptimizationParameters opt;
    opt.use_normal_loss = true;
    opt.normal_loss_weight = 0.05f;
    opt.gut = false;
    EXPECT_TRUE(lfs::training::training_normal_priors_enabled(opt));
    opt.gut = true;
    EXPECT_TRUE(lfs::training::training_normal_priors_enabled(opt));
    EXPECT_TRUE(opt.use_normal_loss);
    opt.gut = false;
    opt.normal_loss_weight = 0.0f;
    EXPECT_FALSE(lfs::training::training_normal_priors_enabled(opt));
    opt.normal_loss_weight = 0.05f;
    opt.use_normal_loss = false;
    EXPECT_FALSE(lfs::training::training_normal_priors_enabled(opt));
}

TEST(NormalAutoGenerateIntegration, GutGeneratesMissingPriorsAndKeepsConfig) {
    const auto root = fs::temp_directory_path() / "lfs_normal_generate_gut";
    fs::remove_all(root);
    write_file(root / "images/missing.jpg");
    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.optimization.gut = true;
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{
        make_camera("missing.jpg", root / "images/missing.jpg")};
    bool called = false;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            called = true;
            for (const auto& job : jobs)
                write_file(job.normal_output_path);
            return {};
        });
    EXPECT_TRUE(called);
    EXPECT_TRUE(outcome.attempted);
    EXPECT_TRUE(outcome.generated);
    EXPECT_FALSE(outcome.failed);
    EXPECT_TRUE(cameras.front()->has_normal());
    EXPECT_TRUE(params.optimization.use_normal_loss);
    EXPECT_FLOAT_EQ(params.optimization.normal_loss_weight, 0.05f);
    fs::remove_all(root);
}

TEST(PriorAutoGenerateIntegration, GeneratesMissingDepthIntoExistingDepthsFolder) {
    const auto root = fs::temp_directory_path() / "lfs_depth_auto_generate_missing";
    fs::remove_all(root);
    write_file(root / "images/a.jpg");
    write_file(root / "images/b.jpg");
    write_file(root / "depths/a.png", "depth");

    auto cam_a = make_camera("a.jpg", root / "images/a.jpg");
    cam_a->set_depth_path(root / "depths/a.png");
    auto cam_b = make_camera("b.jpg", root / "images/b.jpg");
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_a, cam_b};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.optimization.use_depth_loss = true;
    params.optimization.depth_loss_weight = 0.5f;
    params.optimization.depth_auto_generate = true;

    std::vector<lfs::training::PriorMapJob> seen;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            for (const auto& job : jobs) {
                seen.push_back(job);
                write_file(job.depth_output_path, "depth");
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    EXPECT_TRUE(outcome.generated);
    ASSERT_EQ(seen.size(), 1u);
    EXPECT_EQ(seen[0].image_path, root / "images/b.jpg");
    EXPECT_EQ(seen[0].depth_output_path, root / "depths" / "b.png");
    EXPECT_TRUE(seen[0].normal_output_path.empty());
    EXPECT_EQ(cam_a->depth_path(), root / "depths/a.png");
    EXPECT_TRUE(cam_b->has_depth());
    EXPECT_EQ(outcome.depth.existing, 2u);
    EXPECT_EQ(outcome.depth.missing, 0u);
    EXPECT_FALSE(cam_b->has_normal());

    fs::remove_all(root);
}

TEST(PriorAutoGenerateIntegration, OneJobPerImageCarriesOnlyMissingMaps) {
    const auto root = fs::temp_directory_path() / "lfs_prior_auto_generate_both";
    fs::remove_all(root);
    write_file(root / "images/a.jpg");
    write_file(root / "images/b.jpg");
    write_file(root / "normals/a.png", "normal");

    auto cam_a = make_camera("a.jpg", root / "images/a.jpg", root / "normals/a.png");
    auto cam_b = make_camera("b.jpg", root / "images/b.jpg");
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_a, cam_b};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.optimization.use_depth_loss = true;
    params.optimization.depth_loss_weight = 0.5f;
    params.optimization.use_normal_loss = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<lfs::training::PriorMapJob> seen;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            for (const auto& job : jobs) {
                seen.push_back(job);
                if (!job.depth_output_path.empty())
                    write_file(job.depth_output_path, "depth");
                if (!job.normal_output_path.empty())
                    write_file(job.normal_output_path, "normal");
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].depth_output_path, root / "depth" / "a.png");
    EXPECT_TRUE(seen[0].normal_output_path.empty());
    EXPECT_EQ(seen[1].depth_output_path, root / "depth" / "b.png");
    EXPECT_EQ(seen[1].normal_output_path, root / "normals" / "b.jpg");
    for (const auto& cam : cameras) {
        EXPECT_TRUE(cam->has_depth()) << cam->image_name();
        EXPECT_TRUE(cam->has_normal()) << cam->image_name();
    }
    std::ifstream kept(root / "normals/a.png");
    std::string body;
    kept >> body;
    EXPECT_EQ(body, "normal");
    kept.close(); // Windows cannot remove a file that is still open.

    fs::remove_all(root);
}

TEST(PriorAutoGenerateIntegration, DepthAutoGenerateOffKeepsDepthMissing) {
    const auto root = fs::temp_directory_path() / "lfs_depth_auto_generate_off";
    fs::remove_all(root);
    write_file(root / "images/a.jpg");
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{make_camera("a.jpg", root / "images/a.jpg")};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.optimization.use_depth_loss = true;
    params.optimization.depth_loss_weight = 0.5f;
    params.optimization.depth_auto_generate = false;

    bool called = false;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](std::span<const lfs::training::PriorMapJob>,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            called = true;
            return {};
        });

    EXPECT_FALSE(called);
    EXPECT_FALSE(outcome.attempted);
    EXPECT_EQ(outcome.depth.missing, 1u);
    EXPECT_FALSE(cameras.front()->has_depth());

    fs::remove_all(root);
}

TEST(NormalAutoGenerateIntegration, DefaultImagesConfigWithoutImagesDirUsesDatasetRelativePaths) {
    const auto root = fs::temp_directory_path() / "lfs_normal_auto_generate_custom_dir";
    fs::remove_all(root);
    const auto img_a = root / "rgb/a.jpg";
    const auto img_b = root / "rgb/b.jpg";
    write_file(img_a);
    write_file(img_b);

    auto cam_a = make_camera("a.jpg", img_a);
    auto cam_b = make_camera("b.jpg", img_b);
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_a, cam_b};

    lfs::core::param::TrainingParameters params;
    ASSERT_EQ(params.dataset.images, "images");
    params.dataset.data_path = root / "";
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    lfs::core::param::PreprocessParameters pp;
    pp.dataset_path = params.dataset.data_path;
    pp.images_folder = params.dataset.images;
    pp.mode = lfs::core::param::PreprocessOutputMode::Normals;
    pp.overwrite = true;
    pp.image_paths = {img_a, img_b};
    const auto plan = lfs::preprocessing::build_preprocess_plan(pp);
    ASSERT_EQ(plan.jobs.size(), 2u);
    EXPECT_EQ(plan.jobs[0].normals_path, root / "normals/rgb/a.jpg");
    EXPECT_EQ(plan.jobs[1].normals_path, root / "normals/rgb/b.jpg");

    std::vector<lfs::training::PriorMapJob> seen;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            for (const auto& job : jobs) {
                seen.push_back(job);
                write_file(job.normal_output_path, "normal");
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    EXPECT_TRUE(outcome.generated);
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].image_path, img_a);
    EXPECT_EQ(seen[0].normal_output_path, root / "normals/rgb/a.jpg");
    EXPECT_EQ(seen[1].image_path, img_b);
    EXPECT_EQ(seen[1].normal_output_path, root / "normals/rgb/b.jpg");
    EXPECT_EQ(cam_a->normal_path(), root / "normals/rgb/a.jpg");
    EXPECT_EQ(cam_b->normal_path(), root / "normals/rgb/b.jpg");

    fs::remove_all(root);
}

TEST(NormalAutoGenerateIntegration, MultiFolderImagesUseConsistentRelativeKeysAcrossConfigsAndReload) {
    for (const bool empty_images_config : {false, true}) {
        for (const bool create_empty_images_dir : {false, true}) {
            const auto root = fs::temp_directory_path() /
                              std::format("lfs_normal_auto_generate_multi_{}_{}",
                                          empty_images_config ? "empty" : "default",
                                          create_empty_images_dir ? "with_dir" : "no_dir");
            SCOPED_TRACE(lfs::core::path_to_utf8(root));
            fs::remove_all(root);
            if (create_empty_images_dir)
                fs::create_directories(root / "images");

            const auto img_0 = root / "rgb/session/cam0/frame.png";
            const auto img_1 = root / "rgb/session/cam1/frame.png";
            write_png_2x2(img_0, 32);
            write_png_2x2(img_1, 64);
            write_transforms_dataset(root, {"rgb/session/cam0/frame.png", "rgb/session/cam1/frame.png"});

            auto cam_0 = make_camera("frame.png", img_0);
            auto cam_1 = make_camera("frame.png", img_1);
            std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_0, cam_1};

            lfs::core::param::TrainingParameters params;
            params.dataset.data_path = root;
            if (empty_images_config)
                params.dataset.images.clear();
            params.optimization.use_normal_loss = true;
            params.optimization.normal_auto_generate = true;
            params.optimization.normal_loss_weight = 0.05f;

            lfs::core::param::PreprocessParameters pp;
            pp.dataset_path = root;
            pp.images_folder = empty_images_config ? "" : "images";
            pp.mode = lfs::core::param::PreprocessOutputMode::Normals;
            pp.overwrite = true;
            pp.image_paths = {img_0, img_1};
            const auto plan = lfs::preprocessing::build_preprocess_plan(pp);
            ASSERT_EQ(plan.jobs.size(), 2u);
            EXPECT_EQ(plan.jobs[0].normals_path, root / "normals/rgb/session/cam0/frame.jpg");
            EXPECT_EQ(plan.jobs[1].normals_path, root / "normals/rgb/session/cam1/frame.jpg");

            std::vector<lfs::training::PriorMapJob> seen;
            const auto outcome = lfs::training::ensure_training_prior_maps(
                params, cameras,
                [&](const std::span<const lfs::training::PriorMapJob> jobs,
                    const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
                    for (std::size_t i = 0; i < jobs.size(); ++i) {
                        seen.push_back(jobs[i]);
                        write_png_2x2(jobs[i].normal_output_path, static_cast<unsigned char>(10 + i));
                    }
                    return {};
                });

            ASSERT_FALSE(outcome.failed);
            EXPECT_TRUE(outcome.generated);
            ASSERT_EQ(seen.size(), 2u);
            EXPECT_EQ(seen[0].normal_output_path, plan.jobs[0].normals_path);
            EXPECT_EQ(seen[1].normal_output_path, plan.jobs[1].normals_path);
            EXPECT_EQ(cam_0->normal_path(), plan.jobs[0].normals_path);
            EXPECT_EQ(cam_1->normal_path(), plan.jobs[1].normals_path);

            auto reloaded = lfs::io::Loader::create()->load(root, {.load_normals = true});
            ASSERT_TRUE(reloaded) << reloaded.error().format();
            const auto& loaded_cams = std::get<lfs::io::LoadedScene>(reloaded->data).cameras;
            ASSERT_EQ(loaded_cams.size(), 2u);
            EXPECT_EQ(loaded_cams[0]->normal_path(), plan.jobs[0].normals_path);
            EXPECT_EQ(loaded_cams[1]->normal_path(), plan.jobs[1].normals_path);

            fs::remove_all(root);
        }
    }
}

TEST(NormalAutoGenerateIntegration, ExplicitMultiComponentImagesFolderAssociatesAndReloads) {
    const auto root = fs::temp_directory_path() / "lfs_normal_auto_generate_explicit_nested";
    fs::remove_all(root);
    const auto img_0 = root / "rgb/session/cam0/frame.png";
    const auto img_1 = root / "rgb/session/cam1/frame.png";
    write_png_2x2(img_0, 32);
    write_png_2x2(img_1, 64);
    write_transforms_dataset(root, {"rgb/session/cam0/frame.png", "rgb/session/cam1/frame.png"});

    auto cam_0 = make_camera("frame.png", img_0);
    auto cam_1 = make_camera("frame.png", img_1);
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_0, cam_1};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.dataset.images = "rgb/session";
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<lfs::training::PriorMapJob> seen;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                seen.push_back(jobs[i]);
                write_png_2x2(jobs[i].normal_output_path, static_cast<unsigned char>(20 + i));
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    EXPECT_TRUE(outcome.generated);
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].normal_output_path, root / "normals/cam0/frame.jpg");
    EXPECT_EQ(seen[1].normal_output_path, root / "normals/cam1/frame.jpg");
    EXPECT_EQ(cam_0->normal_path(), root / "normals/cam0/frame.jpg");
    EXPECT_EQ(cam_1->normal_path(), root / "normals/cam1/frame.jpg");

    auto reloaded = lfs::io::Loader::create()->load(root, {.load_normals = true});
    ASSERT_TRUE(reloaded) << reloaded.error().format();
    const auto& loaded_cams = std::get<lfs::io::LoadedScene>(reloaded->data).cameras;
    ASSERT_EQ(loaded_cams.size(), 2u);
    EXPECT_EQ(loaded_cams[0]->normal_path(), root / "normals/cam0/frame.jpg");
    EXPECT_EQ(loaded_cams[1]->normal_path(), root / "normals/cam1/frame.jpg");

    fs::remove_all(root);
}

TEST(NormalAutoGenerateIntegration, ExternalImagePathsPreserveDistinctOutputsAndReload) {
    const auto base = fs::temp_directory_path() / "lfs_normal_auto_generate_external";
    const auto root = base / "dataset";
    fs::remove_all(base);
    const auto img_0 = base / "photos/cam0/frame.png";
    const auto img_1 = base / "photos/cam1/frame.png";
    write_png_2x2(img_0, 10);
    write_png_2x2(img_1, 20);
    write_transforms_dataset(root, {"../photos/cam0/frame.png", "../photos/cam1/frame.png"});

    lfs::core::param::PreprocessParameters pp;
    pp.dataset_path = root;
    pp.images_folder = "images";
    pp.mode = lfs::core::param::PreprocessOutputMode::Normals;
    pp.overwrite = true;
    pp.image_paths = {img_0, img_1};
    const auto plan = lfs::preprocessing::build_preprocess_plan(pp);
    ASSERT_EQ(plan.jobs.size(), 2u);
    EXPECT_NE(plan.jobs[0].normals_path, plan.jobs[1].normals_path);
    const auto rel_0 = plan.jobs[0].normals_path.lexically_relative(root / "normals");
    const auto rel_1 = plan.jobs[1].normals_path.lexically_relative(root / "normals");
    ASSERT_FALSE(rel_0.empty());
    ASSERT_FALSE(rel_1.empty());
    EXPECT_EQ(lfs::core::path_to_utf8(*rel_0.begin()), "_external");
    EXPECT_EQ(lfs::core::path_to_utf8(*rel_1.begin()), "_external");

    auto cam_0 = make_camera("frame.png", img_0);
    auto cam_1 = make_camera("frame.png", img_1);
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_0, cam_1};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    std::vector<lfs::training::PriorMapJob> seen;
    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                seen.push_back(jobs[i]);
                write_png_2x2(jobs[i].normal_output_path, static_cast<unsigned char>(100 + i));
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    EXPECT_TRUE(outcome.generated);
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].normal_output_path, plan.jobs[0].normals_path);
    EXPECT_EQ(seen[1].normal_output_path, plan.jobs[1].normals_path);
    EXPECT_NE(cam_0->normal_path(), cam_1->normal_path());
    EXPECT_EQ(cam_0->normal_path(), plan.jobs[0].normals_path);
    EXPECT_EQ(cam_1->normal_path(), plan.jobs[1].normals_path);

    pp.overwrite = false;
    const auto rerun = lfs::preprocessing::run_preprocess_ex(pp);
    EXPECT_TRUE(rerun.ok) << rerun.error;
    EXPECT_EQ(rerun.processed, 0u);
    EXPECT_EQ(rerun.skipped, 2u);

    auto reloaded = lfs::io::Loader::create()->load(root, {.load_normals = true});
    ASSERT_TRUE(reloaded) << reloaded.error().format();
    const auto& loaded_cams = std::get<lfs::io::LoadedScene>(reloaded->data).cameras;
    ASSERT_EQ(loaded_cams.size(), 2u);
    EXPECT_EQ(loaded_cams[0]->normal_path(), plan.jobs[0].normals_path);
    EXPECT_EQ(loaded_cams[1]->normal_path(), plan.jobs[1].normals_path);

    fs::remove_all(base);
}

TEST(NormalAutoGenerateIntegration, FlatSharedNormalMapRemainsSupportedForExternalCameras) {
    const auto base = fs::temp_directory_path() / "lfs_normal_shared_flat_external";
    const auto root = base / "dataset";
    fs::remove_all(base);
    write_png_2x2(base / "photos/cam0/frame.png", 10);
    write_png_2x2(base / "photos/cam1/frame.png", 20);
    write_png_2x2(root / "normals/frame.png", 99);
    write_transforms_dataset(root, {"../photos/cam0/frame.png", "../photos/cam1/frame.png"});

    auto reloaded = lfs::io::Loader::create()->load(root, {.load_normals = true});
    ASSERT_TRUE(reloaded) << reloaded.error().format();
    const auto& loaded_cams = std::get<lfs::io::LoadedScene>(reloaded->data).cameras;
    ASSERT_EQ(loaded_cams.size(), 2u);
    EXPECT_EQ(loaded_cams[0]->normal_path(), root / "normals/frame.png");
    EXPECT_EQ(loaded_cams[1]->normal_path(), root / "normals/frame.png");

    fs::remove_all(base);
}

TEST(NormalAutoGenerateIntegration, MixedImagesAndExtraFolderKeepDistinctNormalMaps) {
    const auto root = fs::temp_directory_path() / "lfs_normal_mixed_images_extra";
    fs::remove_all(root);
    const auto img_images = root / "images/frame.png";
    const auto img_extra = root / "extra/frame.png";
    write_png_2x2(img_images, 10);
    write_png_2x2(img_extra, 20);
    write_transforms_dataset(root, {"images/frame.png", "extra/frame.png"});

    lfs::core::param::PreprocessParameters pp;
    pp.dataset_path = root;
    pp.images_folder = "images";
    pp.mode = lfs::core::param::PreprocessOutputMode::Normals;
    pp.overwrite = true;
    pp.image_paths = {img_images, img_extra};
    const auto plan = lfs::preprocessing::build_preprocess_plan(pp);
    ASSERT_EQ(plan.jobs.size(), 2u);
    EXPECT_EQ(plan.jobs[0].normals_path, root / "normals/extra/frame.jpg");
    EXPECT_EQ(plan.jobs[1].normals_path, root / "normals/frame.jpg");

    auto cam_images = make_camera("frame.png", img_images);
    auto cam_extra = make_camera("frame.png", img_extra);
    std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam_images, cam_extra};

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = root;
    params.optimization.use_normal_loss = true;
    params.optimization.normal_auto_generate = true;
    params.optimization.normal_loss_weight = 0.05f;

    const auto outcome = lfs::training::ensure_training_prior_maps(
        params, cameras,
        [&](const std::span<const lfs::training::PriorMapJob> jobs,
            const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                write_png_2x2(jobs[i].normal_output_path, static_cast<unsigned char>(40 + i));
            }
            return {};
        });

    ASSERT_FALSE(outcome.failed);
    EXPECT_TRUE(outcome.generated);
    EXPECT_EQ(cam_images->normal_path(), root / "normals/frame.jpg");
    EXPECT_EQ(cam_extra->normal_path(), root / "normals/extra/frame.jpg");

    auto reloaded = lfs::io::Loader::create()->load(root, {.load_normals = true});
    ASSERT_TRUE(reloaded) << reloaded.error().format();
    const auto& loaded_cams = std::get<lfs::io::LoadedScene>(reloaded->data).cameras;
    ASSERT_EQ(loaded_cams.size(), 2u);
    EXPECT_EQ(loaded_cams[0]->normal_path(), root / "normals/frame.jpg");
    EXPECT_EQ(loaded_cams[1]->normal_path(), root / "normals/extra/frame.jpg");

    fs::remove_all(root);
}

TEST(PriorAutoGenerateIntegration, MetricModeSkipsDepthAutoGenerateUnlessLidarActive) {
    const auto root = fs::temp_directory_path() / "lfs_metric_depth_auto_generate";
    fs::remove_all(root);
    write_file(root / "images/a.jpg");

    {
        auto cam = make_camera("a.jpg", root / "images/a.jpg");
        std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam};
        lfs::core::param::TrainingParameters params;
        params.dataset.data_path = root;
        params.optimization.use_depth_loss = true;
        params.optimization.depth_loss_weight = 0.5f;
        params.optimization.depth_auto_generate = true;
        params.optimization.depth_loss_mode = "metric";
        params.optimization.use_lidar_priors = false;

        EXPECT_FALSE(lfs::training::training_depth_auto_generate_enabled(params.optimization));

        bool called = false;
        const auto outcome = lfs::training::ensure_training_prior_maps(
            params, cameras,
            [&](std::span<const lfs::training::PriorMapJob>,
                const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
                called = true;
                return {};
            });
        EXPECT_FALSE(called);
        EXPECT_FALSE(outcome.attempted);
        EXPECT_FALSE(cam->has_depth());
    }

    {
        auto cam = make_camera("a.jpg", root / "images/a.jpg");
        std::vector<std::shared_ptr<lfs::core::Camera>> cameras{cam};
        lfs::core::param::TrainingParameters params;
        params.dataset.data_path = root;
        params.optimization.use_depth_loss = true;
        params.optimization.depth_loss_weight = 0.5f;
        params.optimization.depth_auto_generate = true;
        params.optimization.depth_loss_mode = "metric";
        params.optimization.use_lidar_priors = true;

        EXPECT_TRUE(lfs::training::training_depth_auto_generate_enabled(params.optimization));

        std::vector<lfs::training::PriorMapJob> seen;
        const auto outcome = lfs::training::ensure_training_prior_maps(
            params, cameras,
            [&](const std::span<const lfs::training::PriorMapJob> jobs,
                const lfs::training::PriorMapProgress&) -> std::expected<void, lfs::Error> {
                for (const auto& job : jobs) {
                    seen.push_back(job);
                    if (!job.depth_output_path.empty())
                        write_file(job.depth_output_path, "depth");
                }
                return {};
            });
        ASSERT_FALSE(outcome.failed);
        EXPECT_TRUE(outcome.generated);
        ASSERT_EQ(seen.size(), 1u);
        EXPECT_EQ(seen[0].depth_output_path, root / "depth/a.png");
        EXPECT_TRUE(cam->has_depth());
    }

    fs::remove_all(root);
}
