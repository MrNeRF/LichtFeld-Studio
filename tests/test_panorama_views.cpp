/* SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera_views.hpp"
#include "core/cuda_error.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "io/cache_image_loader.hpp"
#include "io/exporter.hpp"
#include "io/pipelined_image_loader.hpp"
#include "licht_test_support.hpp"
#include "training/components/calibration_correction.hpp"
#include "training/components/holdout_appearance.hpp"
#include "training/dataset.hpp"
#include "training/depth_anchor/depth_anchor_cache.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/multiview.hpp"
#include "training/kernels/parent_projection.cuh"
#include "training/normal_auto_generate.hpp"
#include "training/popspa_cameras.hpp"
#include "training/strategies/strategy_factory.hpp"
#include "training/trainer.hpp"
#include <bit>
#include <chrono>
#include <format>
#include <glm/geometric.hpp>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>

namespace lfs::training {
    struct TrainerCameraLossTestAccess {
        // Records one loss per drawn camera and publishes the colours.
        static void record(Trainer& trainer, const std::vector<std::shared_ptr<core::Camera>>& drawn,
                           const std::vector<float>& losses) {
            ASSERT_TRUE(trainer.initialize_camera_loss_heatmap(drawn));
            for (size_t i = 0; i < drawn.size(); ++i)
                trainer.update_camera_loss_heatmap(*drawn[i], 1, core::Tensor::full({1}, losses[i], core::Device::CUDA));
            trainer.publish_camera_loss_heatmap(*trainer.getCameraLossHeatmap(), 1, /*wait=*/true);
        }
    };

    struct TrainerViewIdTestAccess {
        static void check_retained_mass(Trainer& trainer, const std::vector<std::shared_ptr<core::Camera>>& cameras) {
            Trainer::ParentCharts group;
            trainer.params_.dataset.resize_factor = 1;
            trainer.params_.dataset.max_width = 0;
            auto& opt = trainer.params_.optimization;
            opt.mask_mode = core::param::MaskMode::Ignore;
            opt.mask_threshold = .5f;
            opt.invert_masks = false;
            for (auto& camera : cameras) {
                group.cameras.push_back(camera.get());
                group.lenses.push_back(camera->undistort_params());
            }
            group.domain_area = parent_domain_area(group.lenses);
            const auto& source = group.lenses.front();
            const size_t h = source.src_height, w = source.src_width;
            std::vector<float> mask(w * h);
            for (size_t j = 0; j < w * h; ++j)
                mask[j] = j % w < w / 2;
            for (auto& camera : cameras)
                camera->set_mask_tensor(core::Tensor::from_vector(mask, {h, w}, core::Device::CPU));
            trainer.update_mask_area(group, opt);
            EXPECT_NEAR(group.retained_scale, 2.f, .05f);
            for (auto& camera : cameras)
                camera->set_mask_tensor(core::Tensor::ones({h, w}, core::Device::CPU));
            trainer.update_mask_area(group, opt);
            EXPECT_NEAR(group.retained_scale, 1.f, 1.e-5f);
        }

        // Expands `cameras` as training does and makes them the training set.
        static void train_through_views(Trainer& trainer, std::vector<std::shared_ptr<core::Camera>>& cameras) {
            trainer.params_.optimization.use_bilateral_grid = true;
            trainer.params_.optimization.use_ppisp = true;
            ASSERT_TRUE(expand_camera_views(*trainer.scene_, cameras, &trainer.legacy_view_uids_));
            trainer.train_dataset_ = std::make_shared<CameraDataset>(cameras, DatasetConfig{});
        }
        static std::unique_ptr<BilateralGrid>& grid(Trainer& trainer) { return trainer.bilateral_grid_; }
        static std::unique_ptr<PPISP>& ppisp(Trainer& trainer) { return trainer.ppisp_; }
        static const std::unordered_map<int, int>& legacy(const Trainer& trainer) { return trainer.legacy_view_uids_; }
        static void adopt(Trainer& trainer) { trainer.adopt_legacy_view_uids(); }
        static std::expected<void, std::string> init_ppisp(Trainer& trainer, const bool exposure_correction,
                                                           const bool lidar_priors) {
            trainer.params_.optimization.use_ppisp = !exposure_correction;
            trainer.params_.optimization.use_exposure_correction = exposure_correction;
            trainer.params_.optimization.use_lidar_priors = lidar_priors;
            trainer.params_.optimization.ppisp_exposure_from_exif = false;
            return trainer.initialize_ppisp();
        }
        static int frame_uid(const Trainer& trainer, const core::Camera& camera) {
            return trainer.ppisp_frame_uid(camera);
        }
        // Leaves the views of `photograph` out of the training set, as a held-out split does.
        static void hold_out(Trainer& trainer, const int photograph) {
            auto cameras = trainer.train_dataset_->get_cameras();
            std::erase_if(cameras, [&](const auto& camera) { return camera->photograph_uid() == photograph; });
            trainer.train_dataset_ = std::make_shared<CameraDataset>(cameras, DatasetConfig{});
        }
        static std::vector<size_t> drawn_views(Trainer& t, const std::vector<std::shared_ptr<core::Camera>>& views, core::param::MaskMode mode) {
            t.params_.dataset.resize_factor = 1, t.params_.dataset.max_width = 0;
            t.params_.optimization.mask_mode = mode, t.params_.optimization.mask_threshold = .5f, t.params_.optimization.invert_masks = false;
            t.train_dataset_ = std::make_shared<CameraDataset>(views, DatasetConfig{});
            t.parent_charts_.clear(), t.parent_mask_area_cache_.clear();
            for (const auto& v : views) {
                auto& g = t.parent_charts_[v->photograph_uid()];
                g.lenses.push_back(v->undistort_params()), g.views.push_back(v->uid()), g.cameras.push_back(v.get());
            }
            for (auto& [_, g] : t.parent_charts_)
                g.domain_area = parent_domain_area(g.lenses), g.lens_group_id = 0;
            return t.drawn_training_views();
        }
        static core::param::OptimizationParameters& optimization(Trainer& t) { return t.params_.optimization; }
        static const Trainer::ParentCharts& charts(const Trainer& t, int p) { return t.parent_charts_.at(p); }
        static std::uint8_t active_faces(Trainer& t, int p) { return t.update_mask_area(t.parent_charts_.at(p), t.params_.optimization), t.parent_charts_.at(p).active_faces; }
    };

    struct TrainerSkyVoteTestAccess {
        static void give(Trainer& t, std::unique_ptr<IStrategy>& s, std::unique_ptr<BackgroundSH>& sky, const std::vector<int>& vis, const std::vector<int>& sh, const std::vector<int>& fg, int n) {
            t.params_.optimization.bg_mode = core::param::BackgroundMode::Skysphere, t.strategy_ = std::move(s), t.skybox_ = std::move(sky), vote(t, vis, sh, fg, n);
        }
        static void vote(Trainer& t, const std::vector<int>& vis, const std::vector<int>& sh, const std::vector<int>& fg, int n) {
            t.skybox_->sky_votes() = {core::Tensor::from_vector(vis, {vis.size()}, core::Device::CUDA), core::Tensor::from_vector(sh, {vis.size()}, core::Device::CUDA), core::Tensor::from_vector(fg, {vis.size()}, core::Device::CUDA), n};
        }
        static void take(Trainer& t, std::unique_ptr<IStrategy>& s, std::unique_ptr<BackgroundSH>& sky) { s = std::move(t.strategy_), sky = std::move(t.skybox_); }
        static bool due(const Trainer& t, int it, bool ref) { return t.sky_floater_prune_due(it, ref, t.params_.optimization); }
        static void spend(Trainer& t, int it, bool ref) { t.spend_sky_votes(it, ref, t.params_.optimization); }
        static int views(const Trainer& t) { return t.skybox_->sky_votes().views; }
    };

    struct TrainerDepthAnchorTestAccess {
        // Fits the anchors of the drawn cameras as training does at start; the strategy is handed back.
        static std::unordered_map<int, kernels::DepthAnchor> fit(
            Trainer& trainer, const core::param::TrainingParameters& params,
            std::vector<std::shared_ptr<core::Camera>> drawn, std::unique_ptr<IStrategy>& strategy) {
            trainer.params_ = params;
            trainer.train_dataset_ = std::make_shared<CameraDataset>(drawn, DatasetConfig{});
            trainer.strategy_ = std::move(strategy);
            trainer.fitDepthAnchors(drawn.size());
            strategy = std::move(trainer.strategy_);
            return trainer.depth_anchors_;
        }
        static void resume(Trainer& trainer, std::optional<std::uint64_t> seed) {
            trainer.current_iteration_ = 5;
            trainer.depth_anchor_seed_ = seed;
        }
        static auto snapshot_params(const Trainer& trainer) {
            return trainer.params_for_project_snapshot();
        }
    };
} // namespace lfs::training

namespace {
    using namespace lfs::core;
    constexpr float pi = std::numbers::pi_v<float>;

    std::shared_ptr<Camera> prior_panorama(const std::filesystem::path& image_path, int width = 128, int height = 64) {
        return std::make_shared<Camera>(
            Tensor::from_vector({0.f, -1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU),
            Tensor::zeros({3}, Device::CPU), 0, 0, 0, 0, Tensor{}, Tensor{},
            CameraModelType::EQUIRECTANGULAR, "source.png", image_path, std::filesystem::path{}, width, height, 0);
    }

    std::vector<PinholeView> panorama_plan(int width, int height) {
        return plan_camera_views(*prior_panorama({}, width, height), 0);
    }

    UndistortParams seam_test_lens(float cx, float dst_f = 4.0f) {
        return {.src_fx = 120.f, .src_fy = 120.f, .src_cx = 64.f, .src_cy = 32.f, .dst_fx = dst_f, .dst_fy = dst_f, .dst_cx = cx, .dst_cy = 2.f, .src_width = 128, .src_height = 64, .dst_width = 8, .dst_height = 4, .model_type = CameraModelType::PINHOLE};
    }
    float center_chart_support(const UndistortParams& lens, float2* out_px = nullptr) {
        float3 d{};
        float2 px{};
        EXPECT_TRUE(lfs::training::parent::unproject(lens, 64.5f, 32.5f, fisheye_radial_limit(lens.distortion), d));
        const float z = lfs::training::parent::project(lens, d, px);
        if (out_px)
            *out_px = px;
        return lfs::training::parent::chart_support(lens, px, z / std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z));
    }
    UndistortParams seam_lens_aligned_at(float target_x, float dst_f = 4.0f) {
        auto l = seam_test_lens(4.0f, dst_f);
        float2 px{};
        (void)center_chart_support(l, &px);
        l.dst_cx += target_x - px.x, l.dst_cy += 2.0f - px.y;
        return l;
    }

    Tensor direction_panorama(const int width, const int height) {
        std::vector<float> pixels(3 * width * height);
        for (int y = 0; y < height; ++y) {
            const float lat = ((y + 0.5f) / height - 0.5f) * pi;
            for (int x = 0; x < width; ++x) {
                const float lon = ((x + 0.5f) / width - 0.5f) * (2 * pi);
                const glm::vec3 ray{std::cos(lat) * std::sin(lon), std::sin(lat), std::cos(lat) * std::cos(lon)};
                for (int c = 0; c < 3; ++c)
                    pixels[(c * height + y) * width + x] = 0.5f + 0.5f * ray[c];
            }
        }
        return Tensor::from_vector(pixels, {3, size_t(height), size_t(width)}, Device::CUDA);
    }

    TEST(PanoramaUndistort, EachPixelCarriesItsOwnRay) {
        constexpr int w = 256, h = 128;
        const auto source = direction_panorama(w, h);
        const auto views = panorama_plan(w, h);
        for (int i = 0; i < kPanoramaViewCount; ++i) {
            const auto& p = views[i].params;
            const auto pixels = undistort_image(source, p, nullptr).cpu().to_vector();
            float worst = 0;
            for (int y = 0; y < p.dst_height; ++y) {
                for (int x = 0; x < p.dst_width; ++x) {
                    const float u = (x + 0.5f - p.dst_cx) / p.dst_fx;
                    const float v = (y + 0.5f - p.dst_cy) / p.dst_fy;
                    const std::array<glm::vec3, 6> rays{{{1, v, -u}, {-1, v, u}, {-u, 1, v}, {u, -1, v}, {u, v, 1}, {-u, v, -1}}};
                    const auto ray = glm::normalize(rays[i]);
                    for (int c = 0; c < 3; ++c) {
                        const float value = pixels[(c * p.dst_height + y) * p.dst_width + x];
                        ASSERT_TRUE(std::isfinite(value));
                        worst = std::max(worst, std::abs(value - (0.5f + 0.5f * ray[c])));
                    }
                }
            }
            EXPECT_LT(worst, 0.001f) << i;
        }
    }

    TEST(PanoramaUndistort, ConstantSurvivesSeamsAndPoles) {
        const auto source = Tensor::full({1, 64, 128}, 0.625f, Device::CUDA);
        for (const auto& view : panorama_plan(128, 64)) {
            const auto& p = view.params;
            auto face = undistort_image(source, p, nullptr).cpu().to_vector();
            for (float value : face)
                ASSERT_NEAR(value, 0.625f, 2e-6f);
        }
    }

    TEST(PanoramaUndistort, AttenuatesFrequenciesAboveFaceNyquist) {
        constexpr int w = 2048, h = 1024;
        std::vector<float> pixels(w * h);
        for (int x = 0; x < w; ++x) {
            const float lon = ((x + 0.5f) / w - 0.5f) * (2 * pi);
            // Eight columns per period: above the Nyquist rate of every pixel of a 64 pixel polar face.
            const float value = 0.5f + 0.5f * std::sin(256 * lon);
            for (int y = 0; y < h; ++y)
                pixels[y * w + x] = value;
        }
        const auto source = Tensor::from_vector(pixels, {1, h, w}, Device::CUDA);
        const auto p = prepare_undistort_params(panorama_plan(w, h)[4].params, w, h, 1, 64);
        const auto face = undistort_image(source, p, nullptr).cpu().to_vector();
        double squared = 0;
        for (float value : face)
            squared += (value - 0.5) * (value - 0.5);
        EXPECT_LT(std::sqrt(squared / face.size()), 0.10);
    }

    TEST(PanoramaUndistort, MaskFollowsImage) {
        const auto source = direction_panorama(128, 64).slice(0, 0, 1).contiguous();
        for (const auto& view : panorama_plan(128, 64)) {
            const auto& p = view.params;
            const auto image = undistort_image(source, p, nullptr).cpu().to_vector();
            const auto mask = undistort_mask_area(source.squeeze(0), p, nullptr).cpu().to_vector();
            ASSERT_EQ(image.size(), mask.size());
            for (size_t i = 0; i < mask.size(); ++i)
                ASSERT_NEAR(mask[i], image[i], 0.001);
        }
    }

    TEST(PanoramaUndistort, MatchesAngularRateAtFaceCentre) {
        const auto p = panorama_plan(3840, 1920)[0].params;
        EXPECT_EQ(p.dst_width, 1358);
        EXPECT_EQ(panorama_plan(2048, 1024)[0].params.dst_width, 724);
        EXPECT_FLOAT_EQ(focal2fov(p.dst_fx, p.dst_width) * 180 / pi, kPanoramaViewFovDegrees);
    }

    TEST(PanoramaUndistort, CamerasShareCentreAndSourceMetadata) {
        lfs::test::licht::TemporaryDirectory temp;
        auto path = temp.path / "source.png";
        std::vector<uint8_t> pixels(128 * 63);
        ASSERT_TRUE(save_png(path, pixels.data(), 128, 63, 1, 8, 0));
        Camera panorama(Tensor::from_vector({0.f, -1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU),
                        Tensor::from_vector({1.f, 2.f, 3.f}, {3}, Device::CPU), 1, 1, 128, 64, {}, {},
                        CameraModelType::EQUIRECTANGULAR, "dir/source.png", path, "mask.png", 256, 128, 9, 42,
                        "depth.png", "normal.png");
        panorama.set_has_alpha(true);
        panorama.set_split(CameraSplit::Eval);
        panorama.set_mask_tensor(Tensor::ones({63, 128}, Device::CPU));
        panorama.set_sfm_observations({{1, 2, 3, 4, 5}});
        const auto views = make_camera_views(panorama, plan_camera_views(panorama, 0), 70);
        ASSERT_EQ(views.size(), 6u);
        const std::array names{"px", "nx", "py", "ny", "pz", "nz"};
        const auto source_r = panorama.R().to_vector();
        const auto source_t = panorama.T().to_vector();
        for (int i = 0; i < 6; ++i) {
            const auto& view = *views[i];
            EXPECT_EQ(view.uid(), 70 + i);
            EXPECT_EQ(view.camera_id(), 42);
            EXPECT_EQ(view.split(), CameraSplit::Eval);
            EXPECT_EQ(view.image_name(), std::string("dir/source_") + names[i] + ".png");
            EXPECT_EQ(photograph_image_name(view.image_name()), panorama.image_name());
            EXPECT_EQ(view.image_path(), panorama.image_path());
            EXPECT_EQ(view.mask_path(), panorama.mask_path());
            EXPECT_EQ(view.raw_mask_tensor().data_ptr(), panorama.raw_mask_tensor().data_ptr());
            EXPECT_TRUE(view.has_alpha());
            ASSERT_EQ(view.sfm_observation_count(), 1u);
            EXPECT_EQ(view.sfm_observations().front().z, 5);
            EXPECT_EQ(view.depth_path(), panorama.depth_path());
            EXPECT_EQ(view.normal_path(), panorama.normal_path());
            EXPECT_EQ(view.camera_model_type(), CameraModelType::PINHOLE);
            EXPECT_FALSE(view.has_distortion());
            EXPECT_TRUE(view.is_undistort_prepared());
            const auto& p = view.undistort_params();
            EXPECT_TRUE(is_view(p));
            EXPECT_EQ(p.src_width, 256);
            EXPECT_EQ(p.dst_width, 46);
            EXPECT_EQ(view.image_height(), 45);
            EXPECT_FLOAT_EQ(view.FoVx(), 96 * pi / 180);
            EXPECT_EQ(view.cam_position().cpu().to_vector(), panorama.cam_position().cpu().to_vector());
            const auto r = view.R().cpu().to_vector();
            const auto t = view.T().cpu().to_vector();
            const auto w2c = view.world_view_transform().cpu().to_vector();
            for (int j = 0; j < 3; ++j) {
                float translation = 0;
                for (int k = 0; k < 3; ++k)
                    translation += p.view_rotation[3 * k + j] * source_t[k];
                EXPECT_EQ(t[j], translation);
                EXPECT_EQ(w2c[4 * j + 3], translation);
                for (int k = 0; k < 3; ++k) {
                    float dot = 0, rotation = 0;
                    for (int l = 0; l < 3; ++l) {
                        dot += r[3 * j + l] * r[3 * k + l];
                        rotation += p.view_rotation[3 * l + j] * source_r[3 * l + k];
                    }
                    EXPECT_EQ(dot, j == k ? 1 : 0);
                    EXPECT_EQ(r[3 * j + k], rotation);
                    EXPECT_EQ(w2c[4 * j + k], rotation);
                }
            }
            const auto scaled = prepare_undistort_params(p, 128, 63, 2, 20);
            EXPECT_EQ(scaled.dst_width, 20);
            EXPECT_EQ(scaled.dst_height, 20);
            EXPECT_FLOAT_EQ(scaled.src_fx, 128 / (2 * pi));
            EXPECT_FLOAT_EQ(scaled.src_fy, 63 / pi);
            EXPECT_FLOAT_EQ(scaled.dst_fx, p.dst_fx * (20.f / p.dst_width));
        }
    }

    TEST(PanoramaUndistort, EachRotationHasSeparateImageAndSidecarCacheEntries) {
        constexpr int w = 256, h = 128;
        lfs::test::licht::TemporaryDirectory temp;
        const auto path = temp.path / "source.png";
        std::vector<uint8_t> pixels(w * h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                pixels[y * w + x] = x < w / 2 ? 64 : 192;
        ASSERT_TRUE(save_png(path, pixels.data(), w, h, 1, 8, 0));
        const auto views = panorama_plan(w, h);
        lfs::io::PipelinedImageLoader loader;
        lfs::io::ImageRequest request{};
        request.path = path;
        request.depth_path = path;
        request.aux_target_width = request.aux_target_height = views.front().params.dst_width;
        for (const int face : {0, 1, 0}) {
            request.params.undistort = request.undistort = &views[face].params;
            ++request.sequence_id;
            loader.prefetch({request});
            auto ready = loader.get();
            ASSERT_TRUE(ready.error.empty()) << ready.error;
            ASSERT_TRUE(ready.depth.has_value());
            if (ready.depth_ready_event) {
                ASSERT_EQ(cudaEventSynchronize(ready.depth_ready_event), cudaSuccess);
                cudaEventDestroy(ready.depth_ready_event);
            }
            const float expected = face == 0 ? 192.f / 255 : 64.f / 255;
            const auto rgb = ready.tensor.to(DataType::Float32);
            const float scale = ready.tensor.dtype() == DataType::UInt8 ? 255.f : 1.f;
            EXPECT_NEAR(rgb.mean().item<float>() / scale, expected, 0.005);
            EXPECT_NEAR(ready.depth->mean().item<float>(), expected, 0.005);
        }
        EXPECT_GE(loader.get_stats().hot_path_hits, 2u);
    }

    TEST(PanoramaPriors, GeneratesOnceForThePhotographAndUpdatesEveryView) {
        using namespace lfs::training;
        lfs::test::licht::TemporaryDirectory temp;
        const auto images = temp.path / "images";
        std::filesystem::create_directory(images);
        const auto photo = prior_panorama(images / "source.png");
        std::vector<uint8_t> pixels(128 * 64);
        ASSERT_TRUE(save_png(photo->image_path(), pixels.data(), 128, 64, 1, 8, 0));
        const auto views = make_camera_views(*photo, plan_camera_views(*photo, 0), 10);
        param::TrainingParameters params;
        params.dataset.data_path = temp.path;
        params.optimization.undistort = true;
        params.optimization.use_depth_loss = params.optimization.use_normal_loss = true;
        params.optimization.depth_auto_generate = params.optimization.normal_auto_generate = true;
        params.optimization.depth_loss_weight = params.optimization.normal_loss_weight = 1;
        size_t jobs_seen = 0;
        const auto sources = prepare_training_prior_maps(
            params, views, views, std::array{photo},
            [&](std::span<const PriorMapJob> jobs, const PriorMapProgress&) {
                jobs_seen += jobs.size();
                for (const auto& job : jobs) {
                    EXPECT_EQ(job.image_path, photo->image_path());
                    for (const auto& path : {job.depth_output_path, job.normal_output_path}) {
                        std::filesystem::create_directories(path.parent_path());
                        EXPECT_TRUE(save_png(path, pixels.data(), 128, 64, 1, 8, 0));
                    }
                }
                return lfs::Status{}.into_expected();
            });
        ASSERT_TRUE(sources);
        EXPECT_EQ(*sources, std::vector{photo});
        EXPECT_EQ(jobs_seen, 1u);
        ASSERT_TRUE(photo->has_depth() && photo->has_normal());
        for (const auto& view : views) {
            EXPECT_EQ(view->depth_path(), photo->depth_path());
            EXPECT_EQ(view->normal_path(), photo->normal_path());
        }
    }

    TEST(PanoramaPriors, DecodesCameraAndWorldNormalFieldsInEveryViewFrame) {
        using namespace lfs::training;
        lfs::test::licht::TemporaryDirectory temp;
        const auto photo = prior_panorama(temp.path / "source.png");
        constexpr size_t w = 128, h = 64;
        const auto directions = direction_panorama(w, h).cpu().to_vector();
        std::vector<uint16_t> pixels(3 * w * h);
        ASSERT_TRUE(save_png(photo->image_path(), pixels.data(), w, h, 3, 16, 0));
        for (const bool world : {false, true}) {
            for (size_t i = 0; i < w * h; ++i) {
                glm::vec3 n;
                for (int c = 0; c < 3; ++c)
                    n[c] = 1 - 2 * directions[c * w * h + i];
                if (world)
                    n = {n.y, -n.x, n.z}; // Undo the photograph's quarter turn.
                n = {n.x, -n.y, -n.z};
                for (int c = 0; c < 3; ++c)
                    pixels[3 * i + c] = std::lround((0.5f + 0.5f * n[c]) * 65535);
            }
            photo->set_normal_path(temp.path / (world ? "world.png" : "camera.png"));
            ASSERT_TRUE(save_png(photo->normal_path(), pixels.data(), w, h, 3, 16, 0));
            const auto views = make_camera_views(*photo, plan_camera_views(*photo, 0), 10);
            auto dataset = std::make_shared<CameraDataset>(
                views, DatasetConfig{});
            PipelinedAuxiliaryImageConfig aux{.load_normals = true, .normal_flip_yz = true, .normal_world_space = world};
            PipelinedDataLoader loader(dataset, RandomSampler(views.size(), 13), {}, aux);
            for (size_t face = 0; face < views.size(); ++face) {
                auto example = loader.next();
                ASSERT_TRUE(example && example->normal);
                if (example->normal_ready_event) {
                    ASSERT_EQ(cudaEventSynchronize(example->normal_ready_event), cudaSuccess);
                    cudaEventDestroy(example->normal_ready_event);
                }
                auto& camera = *example->data.camera;
                const auto direct = camera.load_and_get_normal(1, 0, {.flip_yz = true, .world_space = world});
                const auto& p = camera.undistort_params();
                for (const auto& map : {*example->normal, direct}) {
                    const auto values = map.cpu().to_vector();
                    ASSERT_EQ(values.size(), 3u * p.dst_width * p.dst_height);
                    for (int y = 0; y < p.dst_height; ++y)
                        for (int x = 0; x < p.dst_width; ++x) {
                            const auto expected = -glm::normalize(glm::vec3{
                                (x + 0.5f - p.dst_cx) / p.dst_fx, (y + 0.5f - p.dst_cy) / p.dst_fy, 1});
                            for (int c = 0; c < 3; ++c)
                                ASSERT_NEAR(values[(c * p.dst_height + y) * p.dst_width + x], expected[c], 0.002f);
                        }
                }
            }
        }
    }

    TEST(PanoramaPriors, FitsAffineRayDistanceAndDifferentiatesTileDepth) {
        using namespace lfs::training;
        using namespace lfs::training::kernels;
        const auto photo = prior_panorama({});
        for (const auto& view : make_camera_views(*photo, plan_camera_views(*photo, 0), 10)) {
            const auto& p = view->undistort_params();
            const auto R = view->R().cpu().to_vector();
            const int w = p.dst_width - 8, h = p.dst_height - 4;
            const auto grid = depth_prior_ray_grid(*view, 7, 3);
            ASSERT_TRUE(grid);
            const auto& tile = *grid;
            ASSERT_FLOAT_EQ(tile.cx, p.dst_cx - 7);
            ASSERT_FLOAT_EQ(tile.cy, p.dst_cy - 3);
            const size_t count = static_cast<size_t>(w) * h;
            const float lo[]{-10, -10, -10}, hi[]{10, 10, 10};
            std::vector<float2> pairs;
            // Several concentric spheres make both affine coefficients observable.
            for (const float encoded : {0.125f, 0.5f, 0.875f}) {
                const float radius = 4 * encoded + 2;
                const auto prior = undistort_depth_area(Tensor::full({64, 128}, encoded, Device::CUDA), p, nullptr);
                std::vector<float> points;
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        const auto local = radius * glm::normalize(glm::vec3{
                                                        (x + 0.5f - tile.cx) / tile.fx, (y + 0.5f - tile.cy) / tile.fy, 1});
                        for (int c = 0; c < 3; ++c)
                            points.push_back(R[c] * local.x + R[3 + c] * local.y + R[6 + c] * local.z);
                    }
                const auto xyz = Tensor::from_vector(points, {count, 3}, Device::CUDA);
                auto samples = collect_depth_anchor_samples(
                    xyz.ptr<float>(), count, view->world_view_transform_ptr(), p.dst_fx, p.dst_fy, p.dst_cx, p.dst_cy,
                    prior.ptr<float>(), p.dst_width, p.dst_height, 0.01f, lo, hi, nullptr, depth_camera_projection(*view));
                ASSERT_EQ(samples.size(), count);
                pairs.insert(pairs.end(), samples.begin(), samples.end());
            }
            const auto anchor = fit_depth_anchor_from_samples(pairs);
            ASSERT_TRUE(anchor.valid);
            ASSERT_EQ(anchor.model, 1);
            EXPECT_NEAR(anchor.scale, 4, 0.002);
            EXPECT_NEAR(anchor.shift, 2, 0.001);
            const auto alpha = Tensor::full({count}, 0.8f, Device::CUDA);
            auto dz = Tensor::empty({count}, Device::CUDA);
            auto da = Tensor::empty({count}, Device::CUDA);
            auto loss = Tensor::empty({1}, Device::CUDA);
            auto scratch = Tensor::empty({depth_loss_partial_count(count)}, Device::CUDA);
            std::vector<float> lengths(count), accum(count);
            for (size_t i = 0; i < count; ++i)
                lengths[i] = glm::length(glm::vec3{(i % w + 0.5f - tile.cx) / tile.fx,
                                                   (i / w + 0.5f - tile.cy) / tile.fy, 1});
            for (const float encoded : {0.125f, 0.5f, 0.875f}) {
                const float radius = 4 * encoded + 2;
                const auto prior = undistort_depth_area(Tensor::full({64, 128}, encoded, Device::CUDA), p, nullptr)
                                       .slice(0, 3, 3 + h)
                                       .slice(1, 7, 7 + w)
                                       .contiguous();
                const auto run = [&](const DepthRayGrid* grid) {
                    const auto z = Tensor::from_vector(accum, {count}, Device::CUDA);
                    launch_depth_loss(z.ptr<float>(), alpha.ptr<float>(), prior.ptr<float>(), dz.ptr<float>(),
                                      da.ptr<float>(), loss.ptr<float>(), scratch.ptr<float>(), w, h, 1, 0.2f,
                                      1.f / 255, &anchor, nullptr, nullptr, grid);
                    return loss.item<float>();
                };
                for (size_t i = 0; i < count; ++i)
                    accum[i] = 0.8f * radius / lengths[i];
                EXPECT_EQ(run(&tile), 0);
                EXPECT_GT(run(nullptr), 0.01f);

                for (size_t i = 0; i < count; ++i)
                    accum[i] *= i % 3 == 0 ? 1.1f : 0.95f;
                const float tile_loss = run(&tile);
                const auto tile_dz = dz.cpu().to_vector(), tile_da = da.cpu().to_vector();
                for (size_t i = 0; i < count; ++i)
                    accum[i] *= lengths[i];
                EXPECT_NEAR(run(nullptr), tile_loss, 2e-5);
                const auto radial_grad = dz.cpu().to_vector(), radial_alpha = da.cpu().to_vector();
                for (size_t i = 0; i < count; ++i) {
                    ASSERT_NEAR(tile_dz[i], lengths[i] * radial_grad[i], 1e-6);
                    ASSERT_NEAR(tile_da[i], radial_alpha[i], 1e-6);
                }
            }
        }
    }

    TEST(DepthPriors, PinholeAndLensCorrectionKeepCameraZLossAndGradients) {
        using namespace lfs::training;
        using namespace lfs::training::kernels;
        const auto z = Tensor::from_vector({1.5f, 3.f, 2.5f, 4.f}, {2, 2}, Device::CUDA);
        const auto alpha = Tensor::ones({2, 2}, Device::CUDA);
        const auto target = Tensor::from_vector({0.25f, 0.75f, 0.5f, 0.625f}, {2, 2}, Device::CUDA);
        auto dz = Tensor::empty_like(z), da = Tensor::empty_like(z);
        auto loss = Tensor::empty({1}, Device::CUDA);
        auto scratch = Tensor::empty({depth_loss_partial_count(4)}, Device::CUDA);
        const DepthAnchor anchor{.valid = true, .model = 1, .scale = 4, .shift = 1, .floor = 0.25f};
        for (const bool corrected : {false, true}) {
            Camera camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                          32, 32, 32, 32, corrected ? Tensor::from_vector({0.05f}, {1}, Device::CPU) : Tensor{},
                          {}, CameraModelType::PINHOLE, "source.png", {}, {}, 64, 64, 0);
            if (corrected)
                camera.prepare_undistortion();
            EXPECT_EQ(camera.is_undistort_prepared(), corrected);
            EXPECT_FALSE(depth_camera_projection(camera).pinhole_ray_distance);
            const auto grid = depth_prior_ray_grid(camera, 3, 2);
            EXPECT_FALSE(grid);
            launch_depth_loss(z.ptr<float>(), alpha.ptr<float>(), target.ptr<float>(), dz.ptr<float>(), da.ptr<float>(),
                              loss.ptr<float>(), scratch.ptr<float>(), 2, 2, 1, 0, 0, &anchor, nullptr, nullptr,
                              grid ? &*grid : nullptr);
            EXPECT_NEAR(loss.item<float>(), 0.043123675f, 2e-6);
            EXPECT_NEAR(dz.cpu().to_vector()[0], -0.104663450f, 2e-6);
            EXPECT_NEAR(da.cpu().to_vector()[3], -0.026876469f, 2e-6);
        }
    }

    TEST(DepthPriors, UnsplitPreparedFisheyeUsesRayDistanceAndRayGrid) {
        using namespace lfs::training;
        Camera fisheye(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                       32.f, 32.f, 32.f, 32.f, Tensor::from_vector({0.02f, -0.01f, 0.f, 0.f}, {4}, Device::CPU),
                       {}, CameraModelType::FISHEYE, "fisheye.png", {}, {}, 64, 64, 0);
        fisheye.prepare_undistortion();
        ASSERT_TRUE(fisheye.is_undistort_prepared());
        ASSERT_FALSE(fisheye.undistort_params().view);
        EXPECT_TRUE(keeps_ray_distance(fisheye.undistort_params()));
        const auto proj = depth_camera_projection(fisheye);
        EXPECT_TRUE(proj.pinhole_ray_distance);
        EXPECT_EQ(proj.model, static_cast<int>(CameraModelType::PINHOLE));
        const auto grid = depth_prior_ray_grid(fisheye, 4, 3);
        ASSERT_TRUE(grid.has_value());
        EXPECT_GT(grid->fx, 0.f);
        EXPECT_GT(grid->fy, 0.f);
    }

    TEST(DepthPriors, DepthTargetAlignmentTruthTable) {
        using namespace lfs::training;
        // LiDAR targets are always calibrated metric regardless of mode or quantization.
        EXPECT_EQ(depth_target_alignment(true, true, 0.f), DepthTargetAlignment::Identity);
        EXPECT_EQ(depth_target_alignment(true, false, 0.f), DepthTargetAlignment::Identity);
        EXPECT_EQ(depth_target_alignment(true, true, 1.f / 255.f), DepthTargetAlignment::Identity);
        // Non-LiDAR SSI mode always uses the per-camera fitted affine anchor.
        EXPECT_EQ(depth_target_alignment(false, false, 0.f), DepthTargetAlignment::FittedAnchor);
        EXPECT_EQ(depth_target_alignment(false, false, 1.f / 65535.f), DepthTargetAlignment::FittedAnchor);
        // Non-LiDAR metric mode accepts continuous float maps (quantization_step == 0),
        // but skips integer-encoded [0, 1] PNGs (quantization_step > 0).
        EXPECT_EQ(depth_target_alignment(false, true, 0.f), DepthTargetAlignment::Identity);
        EXPECT_EQ(depth_target_alignment(false, true, 1.f / 255.f), DepthTargetAlignment::Skip);
        EXPECT_EQ(depth_target_alignment(false, true, 1.f / 65535.f), DepthTargetAlignment::Skip);
    }

    TEST(UndistortResampling, PreservesRadialAndFisheyeSamples) {
        std::vector<float> pixels(41 * 23);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = ((i * 37 + 11) % 251) / 256.f;
        const auto source = Tensor::from_vector(pixels, {1, 23, 41}, Device::CUDA);
        constexpr std::array indices{0, 30, 97, 294, 588};
        // Reference samples from the original 8x8 midpoint forward kernel at borders and in the interior.
        // Adaptive Gauss-Legendre quadrature agrees within <0.5/255 even on this white-noise pattern.
        constexpr float expected[][5] = {{0.072956346f, 0.865408838f, 0.853603005f, 0.465974718f, 0.856731296f},
                                         {0.853362024f, 0.383154958f, 0.241991267f, 0.465973735f, 0.063703813f}};
        for (int i = 0; i < 2; ++i) {
            UndistortParams p{
                .src_fx = 24,
                .src_fy = 21,
                .src_cx = 20.5f,
                .src_cy = 11.5f,
                .dst_fx = 16.5f,
                .dst_fy = 15,
                .dst_cx = 15.5f,
                .dst_cy = 9.5f,
                .src_width = 41,
                .src_height = 23,
                .dst_width = 31,
                .dst_height = 19,
                .model_type = i == 0 ? CameraModelType::PINHOLE : CameraModelType::FISHEYE,
                .distortion = {-.11f, .03f, -.005f},
                .num_distortion = 3,
            };
            const auto output = undistort_image(source, p, nullptr).cpu().to_vector();
            for (size_t k = 0; k < indices.size(); ++k)
                EXPECT_NEAR(output[indices[k]], expected[i][k], 2.e-3f);
        }
    }

    std::shared_ptr<Camera> ordinary_camera(const std::filesystem::path& image_path, const std::string& name, int uid) {
        return std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 64, 64, 64, 32,
                                        Tensor{}, Tensor{}, CameraModelType::PINHOLE, name, image_path,
                                        std::filesystem::path{}, 128, 64, uid);
    }

    // Fails if evaluating on all images, which hands the same cameras in as training and validation lists, lists an
    // ordinary photograph twice and generates its maps twice.
    TEST(PanoramaPriors, EvaluatingAllImagesListsEachPhotographOnce) {
        using namespace lfs::training;
        lfs::test::licht::TemporaryDirectory temp;
        const auto images = temp.path / "images";
        std::filesystem::create_directory(images);
        const auto photo = prior_panorama(images / "source.png");
        const auto ordinary = ordinary_camera(images / "plain.png", "plain.png", 1);
        std::vector<uint8_t> pixels(128 * 64);
        for (const auto& camera : {photo, ordinary})
            ASSERT_TRUE(save_png(camera->image_path(), pixels.data(), 128, 64, 1, 8, 0));
        auto cameras = make_camera_views(*photo, plan_camera_views(*photo, 0), 10);
        cameras.push_back(ordinary);
        param::TrainingParameters params;
        params.dataset.data_path = temp.path;
        params.optimization.use_depth_loss = true;
        params.optimization.depth_auto_generate = true;
        params.optimization.depth_loss_weight = 1;
        std::vector<std::filesystem::path> generated;
        const auto sources = prepare_training_prior_maps(
            params, cameras, cameras, std::array{photo, ordinary},
            [&](std::span<const PriorMapJob> jobs, const PriorMapProgress&) {
                for (const auto& job : jobs) {
                    generated.push_back(job.image_path);
                    std::filesystem::create_directories(job.depth_output_path.parent_path());
                    EXPECT_TRUE(save_png(job.depth_output_path, pixels.data(), 128, 64, 1, 8, 0));
                }
                return lfs::Status{}.into_expected();
            });
        ASSERT_TRUE(sources);
        EXPECT_EQ(*sources, (std::vector{photo, ordinary}));
        EXPECT_EQ(generated, (std::vector{photo->image_path(), ordinary->image_path()}));
    }

    // Fails if views are matched to their photograph by image path: of two scene cameras with one path, the views of
    // the second would be attributed to the first.
    TEST(PanoramaViews, ViewsFindTheirOwnPhotographWhenPathsAreShared) {
        const auto first = prior_panorama("shared.png");
        const auto second = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::from_vector({1.f, 0.f, 0.f}, {3}, Device::CPU), 0, 0, 0, 0, Tensor{},
            Tensor{}, CameraModelType::EQUIRECTANGULAR, "source.png", "shared.png", std::filesystem::path{}, 128, 64, 1);
        auto drawn = make_camera_views(*first, plan_camera_views(*first, 0), 10);
        const auto more = make_camera_views(*second, plan_camera_views(*second, 0), 16);
        drawn.insert(drawn.end(), more.begin(), more.end());
        const auto groups = group_camera_views(drawn, std::array{first, second});
        ASSERT_TRUE(groups);
        ASSERT_EQ(groups->size(), 2u);
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_EQ((*groups)[i].photograph, i == 0 ? first : second);
            EXPECT_EQ((*groups)[i].drawn, std::vector(drawn.begin() + 6 * i, drawn.begin() + 6 * (i + 1)));
        }
    }

    // Fails if the loss colours stay keyed by the views a photograph is trained through: the scene asks with the
    // photograph, which then never gets a colour. Its colour comes from the mean of its views' losses; ordinary
    // cameras keep the colour of their own loss.
    TEST(PanoramaViews, PhotographTrainedThroughViewsShowsTheMeanLossOfItsViews) {
        Scene scene;
        const auto photo = prior_panorama({});
        const auto best = ordinary_camera({}, "best.png", 1);
        const auto worst = ordinary_camera({}, "worst.png", 2);
        for (const auto& camera : {photo, best, worst})
            scene.addCamera(camera->image_name(), NULL_NODE, camera);
        auto drawn = make_camera_views(*photo, plan_camera_views(*photo, 0), 10);
        drawn.push_back(best);
        drawn.push_back(worst);
        lfs::training::Trainer trainer(scene);
        ASSERT_NO_FATAL_FAILURE(lfs::training::TrainerCameraLossTestAccess::record(
            trainer, drawn, {.1f, .2f, .3f, .1f, .2f, .3f, .1f, .3f}));
        std::vector<std::array<float, 3>> colors;
        ASSERT_TRUE(trainer.fillCameraLossColors({photo, best, worst}, colors));
        ASSERT_EQ(colors.size(), 3u);
        const std::array<std::array<float, 3>, 3> expected{{{.5f, .5f, .2f}, {.1f, .84f, .24f}, {.9f, .16f, .16f}}};
        for (size_t i = 0; i < 3; ++i)
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(colors[i][c], expected[i][c], 1e-5) << i;
    }

    // Fails if the anchors of a run with views are fingerprinted and fitted over the views: the cache prepared over
    // the photographs never matches and the run overwrites it. A view takes its photograph's anchor.
    TEST(PanoramaPriors, ViewsReuseTheAnchorCacheOfTheirPhotographs) {
        using namespace lfs::training;
        lfs::test::licht::TemporaryDirectory temp;
        const auto photo = prior_panorama(temp.path / "images" / "source.png");
        std::filesystem::create_directories(temp.path / "images");
        const std::vector<uint8_t> rgb(128 * 64 * 3, 127);
        ASSERT_TRUE(save_png(temp.path / "images" / "source.png", rgb.data(), 128, 64, 3, 8, 0));
        photo->set_depth_path(temp.path / "depth" / "source.png");
        std::filesystem::create_directories(photo->depth_path().parent_path());
        std::vector<uint16_t> depth(128 * 64);
        for (size_t i = 0; i < depth.size(); ++i)
            depth[i] = static_cast<uint16_t>(20000 + 7 * (i % 128) + 60 * (i / 128));
        ASSERT_TRUE(save_png(photo->depth_path(), depth.data(), 128, 64, 1, 16, 0));
        Scene scene;
        scene.addCamera(photo->image_name(), NULL_NODE, photo);

        std::mt19937 rng(3);
        std::normal_distribution<float> gauss;
        std::vector<float> points;
        for (int i = 0; i < 2000; ++i) {
            const glm::vec3 p = 3.f * glm::normalize(glm::vec3{gauss(rng), gauss(rng), gauss(rng)});
            points.insert(points.end(), {p.x, p.y, p.z});
        }
        const auto means = Tensor::from_vector(points, {2000, 3}, Device::CUDA);
        SplatData model(0, means, Tensor::zeros({2000, 1, 3}, Device::CUDA), Tensor::zeros({2000, 0, 3}, Device::CUDA),
                        Tensor::zeros({2000, 3}, Device::CUDA), Tensor::zeros({2000, 4}, Device::CUDA),
                        Tensor::zeros({2000}, Device::CUDA), 1.0f);
        auto created = StrategyFactory::instance().create("mcmc", model);
        ASSERT_TRUE(created) << created.error();
        auto strategy = std::move(*created);

        // What `preprocess` writes over the scene's photographs, with an anchor no fit would produce.
        const auto sidecar = depthAnchorSidecarPath({photo});
        kernels::DepthAnchor marker{.valid = true, .model = 0, .scale = 7, .shift = .5f, .corr = .9f, .samples = 999};
        marker.disparity = {.valid = true, .scale = 7, .shift = .5f, .corr = .9f, .samples = 999};
        ASSERT_TRUE(writeDepthAnchorSidecar(sidecar, {{photo->image_name(), marker}}, computeAnchorFingerprint(means, {photo})));
        const auto prepared = lfs::test::licht::read_file_bytes(sidecar);

        param::TrainingParameters params;
        params.optimization.use_depth_loss = true;
        params.optimization.depth_loss_weight = 1;
        params.optimization.depth_loss_mode = "ssi-disparity";
        const auto views = make_camera_views(*photo, plan_camera_views(*photo, 0), 10);
        std::optional<std::uint64_t> saved_seed;
        {
            Trainer trainer(scene);
            for (const auto& drawn : {views, views, std::vector{photo}}) {
                const auto anchors = TrainerDepthAnchorTestAccess::fit(trainer, params, drawn, strategy);
                EXPECT_EQ(lfs::test::licht::read_file_bytes(sidecar), prepared);
                ASSERT_EQ(anchors.size(), drawn.size());
                for (const auto& camera : drawn) {
                    ASSERT_TRUE(anchors.contains(camera->uid()));
                    EXPECT_EQ(anchors.at(camera->uid()).disparity.scale, 7);
                    EXPECT_EQ(anchors.at(camera->uid()).disparity.samples, 999);
                }
            }

            saved_seed = TrainerDepthAnchorTestAccess::snapshot_params(trainer).depth_anchor_seed_v1;
            ASSERT_TRUE(saved_seed);
        }

        // A checkpoint contains optimized positions, while the cache belongs to the initial cloud.
        strategy->get_model().means() = means + 1.0f;

        {
            // Old checkpoints can reuse the same sidecar if the original geometry is recovered.
            const auto seed_path = temp.path / "init.ply";
            const PointCloud seed_cloud(means.cpu(), Tensor::zeros({2000, 3}, Device::CPU));
            ASSERT_TRUE(lfs::io::save_ply(seed_cloud, {.output_path = seed_path}));
            auto legacy_params = params;
            legacy_params.init_path = path_to_utf8(seed_path);
            Trainer legacy(scene);
            TrainerDepthAnchorTestAccess::resume(legacy, std::nullopt);
            const auto recovered = TrainerDepthAnchorTestAccess::fit(legacy, legacy_params, {photo}, strategy);
            ASSERT_TRUE(recovered.contains(photo->uid()));
            EXPECT_EQ(recovered.at(photo->uid()).disparity.samples, 999);
            EXPECT_EQ(lfs::test::licht::read_file_bytes(sidecar), prepared);
        }

        Trainer resumed(scene);
        TrainerDepthAnchorTestAccess::resume(resumed, saved_seed);
        const auto loaded = TrainerDepthAnchorTestAccess::fit(resumed, params, {photo}, strategy);
        ASSERT_TRUE(loaded.contains(photo->uid()));
        EXPECT_EQ(loaded.at(photo->uid()).disparity.samples, 999);
        EXPECT_EQ(lfs::test::licht::read_file_bytes(sidecar), prepared);

        // Changed depth bytes invalidate the cache. With no source cloud, fall
        // back to the restored model and persist the geometry actually used.
        depth[0] += 1;
        ASSERT_TRUE(save_png(photo->depth_path(), depth.data(), 128, 64, 1, 16, 0));
        TrainerDepthAnchorTestAccess::fit(resumed, params, {photo}, strategy);
        const auto restored_seed = computeAnchorSeedFingerprint(strategy->get_model().means());
        EXPECT_EQ(TrainerDepthAnchorTestAccess::snapshot_params(resumed).depth_anchor_seed_v1, restored_seed);
        EXPECT_TRUE(readDepthAnchorSidecar(sidecar, computeAnchorFingerprint(restored_seed, {photo})));

        ASSERT_TRUE(std::filesystem::remove(sidecar));
        // A checkpoint without a seed can initialize depth against the original cloud
        // when its sidecar is missing or stale.
        auto first_depth_params = params;
        first_depth_params.init_path = path_to_utf8(temp.path / "init.ply");
        TrainerDepthAnchorTestAccess::resume(resumed, std::nullopt);
        TrainerDepthAnchorTestAccess::fit(resumed, first_depth_params, {photo}, strategy);
        EXPECT_EQ(TrainerDepthAnchorTestAccess::snapshot_params(resumed).depth_anchor_seed_v1, saved_seed);
        EXPECT_TRUE(readDepthAnchorSidecar(sidecar, computeAnchorFingerprint(means, {photo})));
        EXPECT_FALSE(readDepthAnchorSidecar(sidecar, computeAnchorFingerprint(strategy->get_model().means(), {photo})));

        // The checkpoint still refers to the old seed if the first run stopped
        // after replacing the sidecar but before writing its next checkpoint.
        const auto old_write_time = std::filesystem::last_write_time(sidecar) - std::chrono::seconds(10);
        std::filesystem::last_write_time(sidecar, old_write_time);
        TrainerDepthAnchorTestAccess::resume(resumed, restored_seed);
        TrainerDepthAnchorTestAccess::fit(resumed, first_depth_params, {photo}, strategy);
        EXPECT_EQ(std::filesystem::last_write_time(sidecar), old_write_time);
        EXPECT_EQ(TrainerDepthAnchorTestAccess::snapshot_params(resumed).depth_anchor_seed_v1, saved_seed);

        auto capped_legacy_params = first_depth_params;
        capped_legacy_params.optimization.max_cap = 1000;
        TrainerDepthAnchorTestAccess::resume(resumed, std::nullopt);
        TrainerDepthAnchorTestAccess::fit(resumed, capped_legacy_params, {photo}, strategy);
        EXPECT_EQ(TrainerDepthAnchorTestAccess::snapshot_params(resumed).depth_anchor_seed_v1, saved_seed);
        EXPECT_EQ(std::filesystem::last_write_time(sidecar), old_write_time);
    }

    // Fails if area resampling takes a fixed number of samples per face pixel: toward a pole one face pixel spans
    // 1 / cos(latitude) times as many columns of the panorama, so a pattern along the longitude that the samples
    // average out on the equator aliases there. Measured where cos(latitude) < 0.25, where every face pixel spans
    // several periods of the pattern and its exact average is the mean.
    TEST(PanoramaUndistort, PolarFacesAttenuateFrequenciesAboveFaceNyquist) {
        constexpr int w = 2048, h = 1024;
        std::vector<float> pixels(w * h);
        for (int x = 0; x < w; ++x) {
            const float lon = ((x + 0.5f) / w - 0.5f) * (2 * pi);
            const float value = 0.5f + 0.5f * std::sin(256 * lon);
            for (int y = 0; y < h; ++y)
                pixels[y * w + x] = value;
        }
        const auto source = Tensor::from_vector(pixels, {h, w}, Device::CUDA);
        for (const int face : {2, 3}) {
            const auto p = prepare_undistort_params(panorama_plan(w, h)[face].params, w, h, 1, 64);
            const auto mask = undistort_mask_area(source, p, nullptr).cpu().to_vector();
            double squared = 0, worst = 0;
            int count = 0;
            for (int y = 0; y < p.dst_height; ++y)
                for (int x = 0; x < p.dst_width; ++x) {
                    const float u = (x + 0.5f - p.dst_cx) / p.dst_fx;
                    const float v = (y + 0.5f - p.dst_cy) / p.dst_fy;
                    const auto* r = p.view_rotation;
                    const glm::vec3 ray{r[0] * u + r[1] * v + r[2], r[3] * u + r[4] * v + r[5], r[6] * u + r[7] * v + r[8]};
                    if (std::hypot(ray.x, ray.z) / glm::length(ray) >= 0.25f)
                        continue;
                    const double error = mask[y * p.dst_width + x] - 0.5;
                    squared += error * error;
                    worst = std::max(worst, std::abs(error));
                    ++count;
                }
            ASSERT_GT(count, 100);
            std::cout << "face " << face << ": " << count << " pixels, rms " << std::sqrt(squared / count) << ", worst "
                      << worst << "\n";
            EXPECT_LT(std::sqrt(squared / count), 0.01) << face;
            EXPECT_LT(worst, 0.02) << face;
        }
    }

    std::shared_ptr<Camera> photograph(const CameraModelType model, const int uid, int camera_id = 0) {
        const bool fisheye = model == CameraModelType::FISHEYE;
        // An equidistant fisheye whose image circle reaches 90 degrees at the border.
        const float focal = fisheye ? 128 / (pi / 2) : 0;
        const auto name = std::format("photo{}.png", uid);
        return std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), focal, focal,
                                        fisheye ? 128.f : 0.f, fisheye ? 128.f : 0.f,
                                        fisheye ? Tensor::zeros({4}, Device::CPU) : Tensor{}, Tensor{}, model, name,
                                        name, std::filesystem::path{}, 256, fisheye ? 256 : 128, uid, camera_id);
    }

    TEST(PanoramaViews, LatePoseNeighborReachesEverySibling) {
        using namespace lfs::training;
        auto a = photograph(CameraModelType::EQUIRECTANGULAR, 0, 1);
        auto b = photograph(CameraModelType::EQUIRECTANGULAR, 1, 2);
        auto train = make_camera_views(*a, plan_camera_views_default(*a), 10);
        auto query = make_camera_views(*b, plan_camera_views_default(*b), 20);
        std::vector<HoldoutAppearanceFrame> frames;
        for (auto& c : train)
            frames.push_back({c.get(), true});
        for (auto& c : query)
            frames.push_back({c.get(), false});
        std::reverse(frames.begin(), frames.end());
        HoldoutAppearanceIndex index(frames);
        EXPECT_FALSE(index.lookup(25));
        index.add_pose_neighbors(frames, 1);
        for (auto& c : query) {
            auto pick = index.lookup(c->uid());
            ASSERT_TRUE(pick);
            EXPECT_EQ(pick->left_uid, 10);
            EXPECT_EQ(pick->right_uid, 10);
        }
    }

    TEST(PanoramaViews, MixedEpochBalancesPhotographs) {
        using namespace lfs::training;
        auto a = photograph(CameraModelType::EQUIRECTANGULAR, 0);
        auto views = make_camera_views(*a, plan_camera_views_default(*a), 10);
        views.push_back(photograph(CameraModelType::FISHEYE, 1));
        CameraDataset data(views, DatasetConfig{}, CameraDataset::Split::ALL);
        auto sampler = photograph_sampler(data, 42, 0);
        auto epoch = sampler.next(12);
        ASSERT_TRUE(epoch);
        EXPECT_EQ(std::ranges::count(*epoch, 6u), 6);
        for (int i = 0; i < 6; ++i)
            EXPECT_EQ(std::ranges::count(*epoch, i), 1);
    }

    TEST(PanoramaViews, FoldRejectionAndSensorArea) {
        using namespace lfs::training;
        UndistortParams p{};
        p.view = true;
        p.model_type = CameraModelType::THIN_PRISM_FISHEYE;
        p.src_fx = p.src_fy = 100;
        p.src_cx = p.src_cy = 200;
        p.src_width = p.src_height = 400;
        p.dst_fx = p.dst_fy = 10;
        p.dst_width = p.dst_height = 1;
        p.dst_cx = .5f - 10.f * std::tan(1.f);
        p.dst_cy = .5f;
        p.num_distortion = 10;
        p.distortion[6] = -.6f;
        ASSERT_LT(parent::jacobian(p, 1, 0).determinant(), 0.f);
        const std::array folded{p};
        const auto invalid = face_weights(folded, 0, 1, 0, 0, 1, 1);
        EXPECT_EQ(invalid.validity.item<float>(), 0);
        EXPECT_EQ(invalid.measure.item<float>(), 0);
        p.distortion[6] = -.1f;
        const std::array valid{p};
        const float expected = 100.f * .8f * std::pow(std::cos(1.f), 3) / std::sin(1.f);
        EXPECT_NEAR(parent_domain_area(valid), expected, 1.e-4f);
        float3 d;
        ASSERT_TRUE(parent::unproject(p, 290, 200, 2.f, d));
        EXPECT_NEAR(d.z, std::cos(1.f), 1.e-5f);
        EXPECT_FALSE(parent::unproject(p, 450, 200, 2.f, d));
    }

    TEST(PanoramaViews, RetainedMassAndActiveErrorMean) {
        using namespace lfs::training;
        Scene scene;
        const auto reference = photograph(CameraModelType::EQUIRECTANGULAR, 0);
        scene.addCamera(reference->image_name(), NULL_NODE, reference);
        Trainer trainer(scene);
        for (auto model : {CameraModelType::EQUIRECTANGULAR, CameraModelType::FISHEYE}) {
            const auto source = photograph(model, 1);
            auto plan = plan_camera_views_default(*source);
            TrainerViewIdTestAccess::check_retained_mass(trainer, make_camera_views(*source, plan, 10));
        }
        for (int n : {5, 6}) {
            // Only the last chart carries supervision.
            const float retained = .75f;
            EXPECT_NEAR(retained_scale(n, retained) * retained / n, 1.f, 1.e-6f);
            EXPECT_TRUE(std::isfinite(retained_scale(n, 0)));
        }
        const auto weight = Tensor::from_vector(std::vector<float>{0, 0, .25f, 1.f}, {2, 2}, Device::CUDA);
        const auto weighted = Tensor::from_vector(std::vector<float>{0, 0, .5f, 3.f}, {2, 2}, Device::CUDA);
        EXPECT_NEAR(owned_error_mean(weighted, weight).item<float>(), 2.8f, 1.e-6f);
        const auto empty = Tensor::zeros_like(weight);
        EXPECT_EQ(owned_error_mean(empty, empty).item<float>(), 0);
    }

    TEST(PanoramaViews, IgnoreMaskNeverDrawsFacesWithoutKeptPixels) {
        using namespace lfs::training;
        using A = TrainerViewIdTestAccess;
        using M = lfs::core::param::MaskMode;
        lfs::io::CacheLoader::getInstance(false);
        if (!has_image_loader())
            set_image_loader([](const ImageLoadParams& p) { return lfs::io::CacheLoader::getInstance().load_cached_image(p.path, {.resize_factor = p.resize_factor, .max_width = p.max_width, .cuda_stream = p.stream, .output_uint8 = p.output_uint8, .skip_blob_cache = p.skip_blob_cache, .mask_grayscale = p.mask_grayscale}); });
        const auto wide_views = [](int uid, int first_uid) {
            const float f = 128 / (95 * pi / 180);
            const auto name = std::format("photo{}.png", uid);
            const Camera src(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), f, f, 128.f, 128.f, Tensor::zeros({4}, Device::CPU), Tensor{}, CameraModelType::FISHEYE, name, name, {}, 256, 256, uid);
            return make_camera_views(src, plan_camera_views_default(src), first_uid);
        };
        const auto keep_circle = [](const auto& vs, float r, const std::filesystem::path& file = {}) {
            std::vector<std::uint8_t> m(256 * 256);
            for (int y = 0; y < 256; ++y)
                for (int x = 0; x < 256; ++x)
                    m[y * 256 + x] = std::hypot(x + .5f - 128, y + .5f - 128) <= r ? 255 : 0;
            if (!file.empty())
                ASSERT_TRUE(save_png(file, m.data(), 256, 256, 1, 8, 0));
            for (const auto& v : vs)
                file.empty() ? v->set_mask_tensor(Tensor::from_vector(std::vector<float>(m.begin(), m.end()), {256, 256}, Device::CPU) / 255.f) : v->set_mask_path(file);
        };
        lfs::test::licht::TemporaryDirectory temp;
        Scene scene;
        const auto ref = photograph(CameraModelType::EQUIRECTANGULAR, 0);
        scene.addCamera(ref->image_name(), NULL_NODE, ref);
        Trainer trainer(scene);
        const auto masked = wide_views(1, 10);
        ASSERT_EQ(masked.size(), 6u);
        ASSERT_TRUE(masked.back()->image_name().ends_with("_nz.png"));
        auto views = masked;
        std::ranges::copy(wide_views(2, 20), std::back_inserter(views));

        EXPECT_TRUE(A::drawn_views(trainer, views, M::Ignore).empty());
        keep_circle(masked, 1.e6f, temp.path / "all.png");
        EXPECT_TRUE(A::drawn_views(trainer, views, M::Ignore).empty());
        EXPECT_EQ(A::charts(trainer, 1).active_faces, 0x3f);

        keep_circle(masked, 128, temp.path / "circle.png");
        const auto drawn = A::drawn_views(trainer, views, M::Ignore);
        const std::vector<size_t> expected{0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11};
        const auto& g1 = A::charts(trainer, 1);
        EXPECT_EQ(drawn, expected);
        EXPECT_TRUE(g1.active_faces == 0x1f && g1.drawn_faces == 0x1f);
        EXPECT_FLOAT_EQ(g1.drawn_share(), 5.f / 6.f);
        EXPECT_EQ(A::charts(trainer, 2).drawn_share(), 1.f);

        CameraDataset data(views, DatasetConfig{}, CameraDataset::Split::ALL);
        for (const uint64_t seed : {42ull, 7ull}) {
            const auto epoch = photograph_sampler(data, seed, 0, drawn).next(60);
            ASSERT_TRUE(epoch);
            for (size_t i = 0; i < views.size(); ++i)
                EXPECT_EQ(std::ranges::count(*epoch, i), i < 5 ? 6 : (i == 5 ? 0 : 5)) << i;
        }
        EXPECT_EQ(std::ranges::count(*InfiniteRandomSampler(drawn, 7, 3).next(drawn.size()), size_t{5}), 0);

        for (const auto mode : {M::Segment, M::SegmentAndIgnore, M::AlphaConsistent})
            EXPECT_TRUE(A::drawn_views(trainer, views, mode).empty() && A::active_faces(trainer, 1) == 0x3f && A::charts(trainer, 1).drawn_share() == 1.f);
        A::optimization(trainer).use_alpha_as_mask = true;
        EXPECT_EQ(A::drawn_views(trainer, views, M::Ignore), expected);
        auto alpha_only = wide_views(3, 30);
        for (const auto& v : alpha_only)
            v->set_has_alpha(true);
        EXPECT_TRUE(A::drawn_views(trainer, alpha_only, M::Ignore).empty());
        A::optimization(trainer).use_alpha_as_mask = false;
        keep_circle(masked, 128);
        EXPECT_TRUE(A::drawn_views(trainer, views, M::Ignore).empty());
        EXPECT_EQ(A::charts(trainer, 1).drawn_faces, 0x3f);
        EXPECT_EQ(A::active_faces(trainer, 1), 0x1f);
    }

    TEST(PanoramaViews, SkyVotesRetireFloatersAndRestartOnRefinementOnEveryStepPath) {
        using namespace lfs::training;
        using S = TrainerSkyVoteTestAccess;
        Scene scene;
        const auto ref = photograph(CameraModelType::EQUIRECTANGULAR, 0);
        scene.addCamera(ref->image_name(), NULL_NODE, ref);
        Trainer trainer(scene);
        SplatData model(0, Tensor::from_vector({0, 0, 5, 1, 0, 5, 0, 1, 5}, {3, 3}, Device::CUDA), Tensor::zeros({3, 1, 3}, Device::CUDA),
                        Tensor::zeros({3, 0, 3}, Device::CUDA), Tensor::zeros({3, 3}, Device::CUDA), Tensor::zeros({3, 4}, Device::CUDA), Tensor::full({3}, 2.f, Device::CUDA), 1.0f);
        auto created = StrategyFactory::instance().create("mcmc", model);
        ASSERT_TRUE(created) << created.error();
        auto strategy = std::move(*created);
        auto sky = std::make_unique<BackgroundSH>(3);
        S::give(trainer, strategy, sky, {4, 4, 6}, {4, 0, 6}, {0, 4, 6}, 23);

        EXPECT_FALSE(S::due(trainer, 4000, false));
        S::spend(trainer, 4000, false);
        EXPECT_EQ(S::views(trainer), 23);
        S::vote(trainer, {4, 4, 6}, {4, 0, 6}, {0, 4, 6}, 24);
        EXPECT_TRUE(!S::due(trainer, 3000, false) && S::due(trainer, 3000, true) && S::due(trainer, 4000, false));
        S::spend(trainer, 4000, false);
        EXPECT_EQ(S::views(trainer), 0);
        EXPECT_EQ(model.opacity_raw().cpu().to_vector(), (std::vector<float>{2.f, 2.f, 2.f}));
        S::vote(trainer, {4, 4, 6}, {4, 0, 6}, {0, 4, 6}, 24);
        S::spend(trainer, 2000, true);
        const auto op = model.opacity_raw().cpu().to_vector();
        EXPECT_TRUE(op[0] < -9.f && op[1] == 2.f && op[2] == 2.f);
        S::vote(trainer, {0, 5, 0}, {0, 5, 0}, {0, 0, 0}, 10);
        EXPECT_FALSE(S::due(trainer, 2163, true));
        S::spend(trainer, 2163, true);
        EXPECT_TRUE(S::views(trainer) == 0 && model.opacity_raw().cpu().to_vector()[1] == 2.f);
        S::vote(trainer, {5, 5}, {5, 5}, {0, 0}, 600);
        EXPECT_FALSE(S::due(trainer, 4000, false));
        S::take(trainer, strategy, sky);
    }

    TEST(PanoramaViews, RayCreditRespectsOwnership) {
        using namespace lfs::training;
        auto labels = Tensor::full({3}, -1.f, Device::CUDA);
        auto alpha = Tensor::full({3}, .5f, Device::CUDA);
        auto grad = Tensor::zeros_like(alpha), error = Tensor::zeros_like(alpha);
        auto rgb = Tensor::zeros({3, 3}, Device::CUDA);
        auto support = Tensor::from_vector({0.f, .5f, 1.f}, {3}, Device::CUDA);
        kernels::launch_sfm_ray_gradients(labels.ptr<float>(), alpha.ptr<float>(), rgb.ptr<float>(), grad.ptr<float>(), error.ptr<float>(), 3, 1.f, getCurrentCUDAStream(), support.ptr<float>());
        for (auto v : {grad.to_vector(), error.to_vector()}) {
            EXPECT_EQ(v[0], 0);
            EXPECT_NE(v[2], 0);
            EXPECT_FLOAT_EQ(v[1] * 2, v[2]);
        }
    }

    TEST(PanoramaViews, UndatedHoldoutInterpolatesOneExposureAndColor) {
        using namespace lfs::training;
        std::vector<std::shared_ptr<Camera>> views;
        std::vector<HoldoutAppearanceFrame> frames;
        for (int i = 0; i < 3; ++i) {
            auto photo = photograph(CameraModelType::EQUIRECTANGULAR, i);
            for (auto& view : make_camera_views(*photo, plan_camera_views_default(*photo), 10 + 6 * i)) {
                frames.push_back({view.get(), i != 1});
                views.push_back(view);
            }
        }
        std::reverse(frames.begin(), frames.end());
        HoldoutAppearanceIndex index(frames);
        PPISP model(100);
        const auto id = views[0]->camera_id();
        model.register_frame(10, id);
        model.register_frame(22, id);
        model.finalize();
        model.exposure_params().copy_from(Tensor::from_vector({-.5f, .5f}, {2}, Device::CUDA));
        std::vector<float> colors(16);
        for (int i = 0; i < 16; ++i)
            colors[i] = .002f * (i - 8);
        model.color_params().copy_from(Tensor::from_vector(colors, {16}, Device::CUDA));
        const auto rgb = Tensor::full({3, 8, 8}, .25f, Device::CUDA);
        const auto expected = model.apply_interpolated_frames(rgb, id, 10, 22, .5f).to_vector();
        for (int i = 6; i < 12; ++i) {
            const auto s = index.lookup(views[i]->uid());
            ASSERT_TRUE(s);
            EXPECT_FLOAT_EQ(s->fraction, .5f);
            EXPECT_EQ(model.apply_interpolated_frames(rgb, s->camera_id, s->left_uid, s->right_uid, s->fraction).to_vector(), expected);
        }
    }

    TEST(PanoramaViews, CacheKeepsDerivedBytesAndFloatNormals) {
        lfs::test::licht::TemporaryDirectory temp;
        const auto path = temp.path / "signal.png";
        std::vector<uint8_t> signal(3 * 256 * 128);
        for (size_t i = 0; i < signal.size(); ++i)
            signal[i] = uint8_t(i * 101 + i / 37);
        ASSERT_TRUE(save_png(path, signal.data(), 256, 128, 3, 8, 0));
        const auto lens = panorama_plan(256, 128).front().params;
        lfs::io::PipelinedImageLoader loader;
        lfs::io::ImageRequest request{};
        request.path = path;
        request.normal_path = path;
        request.params.undistort = request.undistort = &lens;
        request.aux_target_width = request.aux_target_height = lens.dst_width;
        for (bool bytes : {true, false}) {
            request.params.output_uint8 = bytes;
            request.params.decode_float = !bytes;
            std::vector<float> rgb, normals;
            for (int pass = 0; pass < 2; ++pass) {
                ++request.sequence_id;
                loader.prefetch({request});
                auto ready = loader.get();
                ASSERT_TRUE(ready.error.empty()) << ready.error;
                ASSERT_TRUE(ready.normal);
                if (ready.normal_ready_event) {
                    LFS_CUDA_CHECK(cudaEventSynchronize(ready.normal_ready_event));
                    LFS_CUDA_CHECK(cudaEventDestroy(ready.normal_ready_event));
                }
                const auto pixels = ready.tensor.to(DataType::Float32).to_vector();
                if (pass == 0) {
                    rgb = pixels;
                    normals = ready.normal->to_vector();
                } else {
                    if (bytes) {
                        ASSERT_EQ(rgb.size(), pixels.size());
                        double sum_abs = 0.0;
                        for (size_t i = 0; i < rgb.size(); ++i)
                            sum_abs += std::abs(rgb[i] - pixels[i]);
                        // UInt8 tensor converted to Float32 has range [0, 255]; JPEG Q95 on
                        // synthetic pixel-frequency noise stays within a few byte levels.
                        EXPECT_LT(sum_abs / static_cast<double>(rgb.size()), 5.0);
                    } else {
                        EXPECT_EQ(rgb, pixels);
                    }
                    const auto hot_normals = ready.normal->to_vector();
                    ASSERT_EQ(normals.size(), hot_normals.size());
                    for (size_t i = 0; i < normals.size(); ++i)
                        EXPECT_NEAR(normals[i], hot_normals[i], 2e-4f);
                }
            }
        }
        EXPECT_GE(loader.get_stats().hot_path_hits, 4u);
    }

    TEST(PanoramaViews, StitchProjectionAndFaceWeightsRejectInvalidInputs) {
        using namespace lfs::training;
        const auto base = seam_test_lens(4.0f);
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        const auto expect_bad = [](const UndistortParams& l) {
            EXPECT_THROW(stitch_faces(std::array{FaceImage{.lens = l}}), std::invalid_argument);
            EXPECT_THROW(face_weights(std::array{l}, 0, 0.0f, 0, 0, 1, 1), std::invalid_argument);
            EXPECT_THROW(parent_domain_area(std::array{l}), std::invalid_argument);
        };
        for (const float bad : {-1.0f, 0.0f, nan, inf}) {
            auto a = base, b = base;
            a.src_fx = b.dst_fy = bad;
            expect_bad(a), expect_bad(b);
        }
        for (auto fn : {+[](UndistortParams& l) { l.src_width = 0; }, +[](UndistortParams& l) { l.dst_height = -1; }, +[](UndistortParams& l) { l.dst_cx = std::numeric_limits<float>::quiet_NaN(); }}) {
            auto l = base;
            fn(l), expect_bad(l);
        }
        auto big_dst = base, big_src = base, mismatch = base;
        big_dst.dst_width = big_dst.dst_height = big_src.src_width = big_src.src_height = 1'000'000, ++mismatch.src_width;
        EXPECT_THROW(face_weights(std::array{base}, 0, 0.0f, 0, 0, 0, 1), std::invalid_argument);
        EXPECT_THROW(face_weights(std::array{base}, 0, 0.0f, 0, 0, 1'000'000, 1'000'000), std::invalid_argument);
        EXPECT_THROW(parent_domain_area(std::array{big_dst}), std::invalid_argument);
        EXPECT_THROW(stitch_faces(std::array{FaceImage{.lens = base}, FaceImage{.lens = mismatch}}), std::invalid_argument);
        EXPECT_THROW(stitch_faces(std::array{FaceImage{.lens = big_src}}), std::invalid_argument);

        EXPECT_TRUE(parent::projection_in_chart(base, 1.0f, {1.0f, 1.0f}));
        for (const auto [z, p] : {std::pair{nan, float2{1, 1}}, {inf, float2{1, 1}}, {1.f, float2{nan, 1}}, {1.f, float2{1, inf}}})
            EXPECT_FALSE(parent::projection_in_chart(base, z, p));
        float2 px{};
        EXPECT_FALSE(parent::project(base, {0, 0, nan}, px) > 0.0f);
        EXPECT_EQ(px.x, (std::numeric_limits<float>::max)());
        EXPECT_EQ(parent::project(base, {0, 0, inf}, px), inf);
        EXPECT_EQ(px.y, (std::numeric_limits<float>::max)());
        auto eq = base;
        eq.model_type = CameraModelType::EQUIRECTANGULAR, eq.src_fx = 0.0f;
        float3 dir{};
        EXPECT_FALSE(parent::unproject(eq, 1, 1, 1, dir));
        eq.src_fx = base.src_fx;
        EXPECT_FALSE(parent::unproject(eq, inf, 1, 1, dir));
    }

    TEST(PanoramaViews, DirectionOwnershipAndSolidAngle) {
        using namespace lfs::training;
        std::vector<UndistortParams> lenses;
        for (const auto& f : panorama_plan(1024, 512))
            lenses.push_back(f.params);
        const auto total = parent_domain_area(lenses);
        EXPECT_NEAR(total, 4 * pi, .06f);
        double normalized = 0;
        for (int j = 0; j < 6; ++j) {
            const auto& p = lenses[j];
            const int n = p.dst_width;
            const auto weights = face_weights(lenses, j, total, 0, 0, n, n);
            const auto mass = weights.measure.to_vector();
            normalized += weights.measure.mean().item<float>() / 6.;
            EXPECT_EQ(mass[0], 0);
            EXPECT_EQ(weights.validity.min().item<float>(), 1);
            const int center = n / 2;
            for (int i : {center, n / 4, 3 * n / 4}) {
                const float u = (i + .5f - p.dst_cx) / p.dst_fx, v = (center + .5f - p.dst_cy) / p.dst_fy;
                const float expected = 6.f * n * n / (total * p.dst_fx * p.dst_fy * std::pow(1 + u * u + v * v, 1.5f));
                EXPECT_NEAR(mass[center * n + i], expected, 1.e-5f);
            }
        }
        EXPECT_NEAR(normalized, 1, 1.e-6);
        // At a direction inside both filter margins the chart with
        // larger depth gets a larger share, even away from either fade.
        float dominant = 0, secondary = 0, total_share = 0;
        for (int j = 0; j < 6; ++j) {
            const float share = parent::ownership(lenses.data(), 6, j, {.99f, 0, 1});
            total_share += share;
            secondary = std::max(secondary, std::min(dominant, share));
            dominant = std::max(dominant, share);
        }
        EXPECT_GT(dominant, .5f);
        EXPECT_GT(secondary, 0.f);
        EXPECT_NEAR(total_share, 1.f, 1.e-6f);
        for (const float3 d : {float3{1, 0, 1}, float3{1, 1, 1}, float3{-1, -1, -1}}) {
            float sum = 0;
            for (int j = 0; j < 6; ++j) {
                float2 q;
                const auto& p = lenses[j];
                if (parent::project(p, d, q) <= 0)
                    continue;
                const auto ray = parent::ray(p, q.x, q.y);
                const float share = parent::ownership(lenses.data(), 6, j, ray);
                EXPECT_NEAR(share, d.y == 0 ? .5f : 1.f / 3, 1.e-6f);
                // The sum is defined at a single ray. A separate round trip
                // through each chart perturbs ties differently.
                sum += parent::ownership(lenses.data(), 6, j, d);
            }
            EXPECT_NEAR(sum, 1.f, 1.e-6f);
        }
    }

    TEST(PanoramaViews, StitchesRawAndCorrectedInSourceCoordinates) {
        using namespace lfs::training;
        std::vector<FaceImage> images;
        const auto signal = direction_panorama(256, 128);
        for (const auto& f : panorama_plan(256, 128)) {
            auto rgb = undistort_image(signal, f.params, nullptr);
            images.push_back({f.params, rgb, Tensor::full(rgb.shape(), .1f * images.size(), Device::CUDA)});
        }
        const auto result = stitch_faces(images);
        EXPECT_EQ(result.covered, 256 * 128);
        EXPECT_GT(result.pairs, 0);
        EXPECT_LT(result.corrected_error / result.pairs, .003);
        EXPECT_GT(result.raw_error / result.pairs, .2);
        EXPECT_LT((signal - result.rgb).abs().max().item<float>(), .002f);
    }

    TEST(PanoramaViews, StitchSupportBlendingFallbackAuxiliaryAndMaskedSeamStats) {
        using namespace lfs::training;
        constexpr size_t kPixels = 128u * 64u, kSel = 32u * 128u + 64u;
        const TensorShape rgb_s{3, 4, 8}, sc_s{4, 8};

        // 1. Support-weighted blending + unmasked and user-masked seam statistics (UInt8/Bool/Float32 + empty).
        const std::array lenses{seam_test_lens(4.0f), seam_test_lens(3.0f)};
        const std::array images{FaceImage{lenses[0], Tensor::full(rgb_s, 0.2f, Device::CUDA), Tensor::full(rgb_s, 0.1f, Device::CUDA)},
                                FaceImage{lenses[1], Tensor::full(rgb_s, 0.8f, Device::CUDA), Tensor::full(rgb_s, 0.4f, Device::CUDA)}};
        const auto res = stitch_faces(images);
        const float s0 = center_chart_support(lenses[0]), s1 = center_chart_support(lenses[1]);
        ASSERT_TRUE(s0 > 0.0f && s1 > 0.0f);
        EXPECT_NEAR(res.rgb.cpu().contiguous().to_vector()[kSel], (s0 * 0.2f + s1 * 0.8f) / (s0 + s1), 1.0e-5f);
        EXPECT_EQ(res.pairs, 128.0 * 64.0);
        EXPECT_NEAR(res.raw_error / res.pairs, 0.9, 1.0e-5);
        EXPECT_NEAR(res.corrected_error / res.pairs, 1.8, 1.0e-5);
        auto fmask = Tensor::zeros({64, 128}, Device::CUDA, DataType::Bool);
        fmask.slice(0, 0, 32).fill_(true);
        const auto bmask = fmask.to(DataType::UInt8);
        for (const auto& mask : {bmask, bmask.to(DataType::Bool), bmask.to(DataType::Float32).unsqueeze(0)}) {
            const auto m = stitch_faces(images, mask);
            EXPECT_EQ(m.masked_pairs, m.pairs / 2.0);
            for (int c = 0; c < 3; ++c)
                EXPECT_TRUE(std::abs(m.masked_raw_error[c] / m.masked_pairs - 0.3) < 1.0e-6 && std::abs(m.masked_corrected_error[c] / m.masked_pairs - 0.6) < 1.0e-6);
        }
        const auto empty = stitch_faces(images, Tensor::zeros({64, 128}, Device::CUDA, DataType::UInt8));
        EXPECT_TRUE(empty.masked_pairs == 0.0 && empty.masked_raw_error == (std::array<double, 3>{}) && empty.masked_corrected_error == (std::array<double, 3>{}));

        // 2. Dominant chart fallback when support vanishes.
        const auto dom_l = seam_lens_aligned_at(0.5f, 20.0f);
        ASSERT_EQ(center_chart_support(dom_l), 0.0f);
        const FaceImage dom0{dom_l, Tensor::full(rgb_s, 0.1234567f, Device::CUDA)}, dom1{dom_l, Tensor::full(rgb_s, 0.9f, Device::CUDA)};
        const float blended = stitch_faces(std::array{dom0, dom1}).rgb.cpu().contiguous().to_vector()[kSel], single = stitch_faces(std::array{dom0}).rgb.cpu().contiguous().to_vector()[kSel];
        EXPECT_NEAR(blended, 0.1234567f, 1.0e-6f);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(blended), std::bit_cast<std::uint32_t>(single));

        // 3. Zero-support invalid auxiliary planes ignored + tiny-support normal stays unit length.
        const auto l0 = seam_lens_aligned_at(4.0f), l1 = seam_lens_aligned_at(0.1f), tiny_l = seam_lens_aligned_at(0.16009f);
        ASSERT_TRUE(center_chart_support(l0) > 0.0f && center_chart_support(l1) == 0.0f && center_chart_support(tiny_l) > 0.0f && center_chart_support(tiny_l) < 1.0e-8f);
        auto unit_x = Tensor::zeros(rgb_s, Device::CUDA);
        unit_x.slice(0, 0, 1).fill_(1.0f);
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        const FaceImage f0{.lens = l0, .rgb = Tensor::full(rgb_s, 0.25f, Device::CUDA), .alpha = Tensor::full(sc_s, 0.6f, Device::CUDA), .depth = Tensor::full(sc_s, 4.0f, Device::CUDA), .normal = unit_x};
        const FaceImage f1{.lens = l1, .rgb = Tensor::full(rgb_s, 0.75f, Device::CUDA), .alpha = Tensor::full(sc_s, nan, Device::CUDA), .depth = Tensor::full(sc_s, inf, Device::CUDA), .normal = Tensor::full(rgb_s, nan, Device::CUDA)};
        const auto base = stitch_faces(std::array{f0}), comb = stitch_faces(std::array{f0, f1});
        for (const auto& [et, at, ch] : std::array<std::tuple<const Tensor*, const Tensor*, size_t>, 4>{{{&base.rgb, &comb.rgb, 3}, {&base.alpha, &comb.alpha, 1}, {&base.depth, &comb.depth, 1}, {&base.normal, &comb.normal, 3}}}) {
            const auto e = et->cpu().contiguous().to_vector(), a = at->cpu().contiguous().to_vector();
            for (size_t c = 0; c < ch; ++c)
                EXPECT_TRUE(std::isfinite(a[c * kPixels + kSel]) && std::bit_cast<std::uint32_t>(a[c * kPixels + kSel]) == std::bit_cast<std::uint32_t>(e[c * kPixels + kSel]));
        }
        const auto nrm = stitch_faces(std::array{FaceImage{.lens = tiny_l, .rgb = Tensor::full(rgb_s, 0.5f, Device::CUDA), .normal = unit_x}}).normal.cpu().contiguous().to_vector();
        EXPECT_TRUE(std::abs(nrm[kSel] - 1.0f) < 1.0e-6f && std::abs(nrm[kPixels + kSel]) < 1.0e-6f && std::abs(nrm[2 * kPixels + kSel]) < 1.0e-6f);
    }

    TEST(PanoramaViews, PeriodicGridWrapsBothValuesAndGradients) {
        using namespace lfs::training;
        for (auto mode : {BilateralGridParameterization::Affine, BilateralGridParameterization::ExposureChroma}) {
            BilateralGrid grid(1, 4, 4, 2, 100, {}, mode);
            auto& coefficients = grid.grids();
            for (size_t i = 0; i < coefficients.numel(); ++i)
                coefficients.ptr<float>()[i] += .02f * (i % 4);
            const auto rgb = Tensor::full({3, 1, 1}, .25f, Device::CUDA);
            std::vector<float> value, gradient;
            for (float u : {0.f, 1.f, .999999f}) {
                auto uv = Tensor::from_vector({u, .5f}, {1, 1, 2}, Device::CUDA);
                const kernels::GridCoordinates coords{reinterpret_cast<const float2*>(uv.ptr<float>()), true};
                const auto color = grid.apply(rgb, 0, coords).to_vector();
                const auto input_grad = grid.backward(rgb, Tensor::ones_like(rgb), 0, coords);
                const auto slice = grid.grad_slice().to_vector();
                if (u == 0.f) {
                    value = color;
                    gradient = slice;
                } else {
                    for (size_t i = 0; i < value.size(); ++i)
                        EXPECT_NEAR(value[i], color[i], 1.e-5f);
                    for (size_t i = 0; i < gradient.size(); ++i)
                        EXPECT_NEAR(gradient[i], slice[i], 1.e-5f);
                }
            }
        }
    }

    TEST(PanoramaViews, SharedCorrectionAcrossOverlap) {
        using namespace lfs::training;
        for (auto model : {CameraModelType::EQUIRECTANGULAR, CameraModelType::FISHEYE}) {
            const auto plan = plan_camera_views_default(*photograph(model, 0));
            std::vector<UndistortParams> lenses;
            for (const auto& f : plan) {
                auto p = f.params;
                p.dst_width = p.dst_height = 145;
                p.dst_fx = p.dst_fy = 64;
                p.dst_cx = p.dst_cy = 72.5f;
                lenses.push_back(p);
            }
            CalibrationCorrection fit(1);
            std::vector<float> field(fit.field().numel());
            for (size_t i = 0; i < field.size(); ++i)
                field[i] = 2.f + float(i / 2 % 9) * .25f;
            fit.field().copy_from(Tensor::from_vector(field, fit.field().shape(), Device::CUDA));
            BilateralGrid grid(1, 4, 4, 2, 100);
            auto& coefficients = grid.grids();
            for (size_t i = 0; i < coefficients.numel(); ++i)
                coefficients.ptr<float>()[i] += .005f * (i % 16);
            std::vector<float> prev_color, prev_ray, prev_grad, prev_slice;
            for (int face : {model == CameraModelType::FISHEYE ? 0 : 4, model == CameraModelType::FISHEYE ? 1 : 0}) {
                auto& p = lenses[face];
                float2 q;
                ASSERT_GT(parent::project(p, {1, 0, 1}, q), 0);
                // Place the common ray at an exact pixel center on the
                // tilted chart as well as on the forward chart.
                p.dst_cx += std::floor(q.x) + .5f - q.x;
                p.dst_cy += std::floor(q.y) + .5f - q.y;
                const int x = int(q.x), y = int(q.y), n = p.dst_width;
                const auto w = face_weights(lenses, face, 1, x, y, 1, 1);
                const kernels::GridCoordinates coords{reinterpret_cast<const float2*>(w.uv.ptr<float>()), w.periodic};
                const auto rgb = Tensor::full({3, 1, 1}, .3f, Device::CUDA);
                const auto color = grid.apply(rgb, 0, coords).to_vector();
                const auto grad = grid.backward(rgb, Tensor::ones_like(rgb), 0, coords).to_vector();
                std::vector<float> rays(3 * n * n);
                for (int i = 0; i < n * n; ++i) {
                    const auto d = parent::ray(p, i % n + .5f, i / n + .5f);
                    const float scale = .5f / std::hypot(d.x, d.y, d.z);
                    rays[i] = .5f + scale * d.x;
                    rays[i + n * n] = .5f + scale * d.y;
                    rays[i + 2 * n * n] = .5f + scale * d.z;
                }
                auto photo = Tensor::from_vector(rays, {3, size_t(n), size_t(n)}, Device::CUDA);
                Tensor mask, structure, edge;
                const auto warped = fit.warp(0, 64, 64, x, y, photo, rgb, mask, structure, edge, true, nullptr, false, &p).to_vector();
                ASSERT_EQ(warped.size(), 3u);
                EXPECT_GT(std::abs(warped[1] - .5f), .0005f);
                if (!prev_color.empty()) {
                    EXPECT_EQ(prev_color, color);
                    // The tilted view round-trips through a non-integral
                    // principal point. Allow float interpolation roundoff.
                    ASSERT_EQ(prev_grad.size(), grad.size());
                    for (size_t i = 0; i < grad.size(); ++i)
                        EXPECT_FLOAT_EQ(prev_grad[i], grad[i]);
                    const auto slice = grid.grad_slice().to_vector();
                    ASSERT_EQ(prev_slice.size(), slice.size());
                    for (size_t i = 0; i < slice.size(); ++i)
                        EXPECT_NEAR(prev_slice[i], slice[i], std::numeric_limits<float>::epsilon());
                    for (int c = 0; c < 3; ++c)
                        EXPECT_NEAR(warped[c], prev_ray[c], 1.e-5f);
                }
                prev_color = color;
                prev_ray = warped;
                prev_grad = grad;
                prev_slice = grid.grad_slice().to_vector();
            }
        }
    }

    // Fails if view ids are spaced by the photograph uid (first + 6 * uid): everything sized by the largest camera id
    // then holds up to six unused slots per camera. Every scene photograph that is split, trained or not, takes a
    // block of exactly its view count, in ascending uid order, after the largest scene uid.
    TEST(PanoramaViews, ViewIdsAreConsecutiveBlocksOfTheScenePhotographs) {
        Scene scene;
        std::vector<std::shared_ptr<Camera>> all;
        for (const auto& [model, uid] : std::initializer_list<std::pair<CameraModelType, int>>{
                 {CameraModelType::EQUIRECTANGULAR, 0},
                 {CameraModelType::FISHEYE, 1},
                 {CameraModelType::PINHOLE, 2},
                 {CameraModelType::EQUIRECTANGULAR, 3},
                 {CameraModelType::PINHOLE, 4}}) {
            all.push_back(photograph(model, uid));
            scene.addCamera(all.back()->image_name(), NULL_NODE, all.back());
        }
        std::vector<std::shared_ptr<Camera>> cameras(all.begin() + 1, all.end());
        ASSERT_TRUE(lfs::training::expand_camera_views(scene, cameras));
        std::vector<int> uids;
        for (const auto& camera : cameras)
            uids.push_back(camera->uid());
        EXPECT_EQ(uids, (std::vector<int>{11, 12, 13, 14, 15, 2, 16, 17, 18, 19, 20, 21, 4}));
        for (const auto& camera : cameras) {
            // Ids 11 to 15 are views of photograph 1, 16 to 21 of photograph 3.
            const int uid = camera->uid();
            EXPECT_EQ(camera->photograph_uid(), uid >= 16 ? 3 : (uid >= 11 ? 1 : uid));
        }
    }

    // Fails if per-camera state of a checkpoint whose views carry the ids of earlier versions is used as is: the
    // bilateral grid would give views the rows of other cameras, PPISP and POPSpa would not find their frames. PPISP
    // frames are renamed and keep their parameters, the bilateral grid restarts, the POPSpa fingerprint matches.
    TEST(PanoramaViews, CheckpointWithEarlierViewIdsMapsOrRestartsPerCameraState) {
        using lfs::training::TrainerViewIdTestAccess;
        Scene scene;
        std::vector<std::shared_ptr<Camera>> all;
        for (const auto& [model, uid] : std::initializer_list<std::pair<CameraModelType, int>>{
                 {CameraModelType::EQUIRECTANGULAR, 0},
                 {CameraModelType::FISHEYE, 1},
                 {CameraModelType::PINHOLE, 2},
                 {CameraModelType::EQUIRECTANGULAR, 3},
                 {CameraModelType::PINHOLE, 4}}) {
            all.push_back(photograph(model, uid));
            scene.addCamera(all.back()->image_name(), NULL_NODE, all.back());
        }
        // The views of photograph 3 had ids 5 + 6 * 3 + view; those of photograph 1 keep theirs.
        const std::unordered_map<int, int> earlier{{16, 23}, {17, 24}, {18, 25}, {19, 26}, {20, 27}, {21, 28}};
        constexpr int earlier_slots = 29, slots = 5;
        const auto rgb = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA);

        for (const bool written_before : {true, false}) {
            SCOPED_TRACE(written_before);
            lfs::training::Trainer trainer(scene);
            std::vector<std::shared_ptr<Camera>> cameras(all.begin() + 1, all.end());
            ASSERT_NO_FATAL_FAILURE(TrainerViewIdTestAccess::train_through_views(trainer, cameras));
            EXPECT_EQ(TrainerViewIdTestAccess::legacy(trainer), earlier);
            const auto saved_id = [&](const Camera& camera) {
                return written_before && earlier.contains(camera.uid()) ? earlier.at(camera.uid()) : camera.uid();
            };
            // What a load of the checkpoint leaves: its grid and its PPISP with its frame ids, each frame with its
            // own exposure.
            auto& grid = TrainerViewIdTestAccess::grid(trainer);
            grid = std::make_unique<lfs::training::BilateralGrid>(written_before ? earlier_slots : slots, 4, 4, 2, 100);
            auto& ppisp = TrainerViewIdTestAccess::ppisp(trainer);
            ppisp = std::make_unique<lfs::training::PPISP>(100);
            std::vector<std::pair<int, float>> exposures;
            for (const auto& camera : cameras) {
                ppisp->register_frame(saved_id(*camera), camera->camera_id());
                exposures.emplace_back(saved_id(*camera), 0.1f * static_cast<float>(exposures.size()));
            }
            ppisp->finalize();
            ppisp->seed_exposure(exposures);
            std::vector<std::vector<float>> colours;
            for (const auto& camera : cameras)
                colours.push_back(ppisp->apply(rgb, camera->camera_id(), saved_id(*camera)).cpu().to_vector());
            const auto* loaded_ppisp = ppisp.get();

            TrainerViewIdTestAccess::adopt(trainer);
            ASSERT_TRUE(grid);
            EXPECT_EQ(grid->num_images(), slots);
            // The loaded grid is 4 cells wide, a restarted one takes the run's size.
            EXPECT_EQ(grid->grid_width() == 4, !written_before);
            ASSERT_EQ(ppisp.get(), loaded_ppisp);
            for (size_t i = 0; i < cameras.size(); ++i) {
                ASSERT_TRUE(ppisp->is_known_frame(cameras[i]->uid())) << cameras[i]->uid();
                EXPECT_EQ(ppisp->apply(rgb, cameras[i]->camera_id(), cameras[i]->uid()).cpu().to_vector(), colours[i]);
            }

            // The POPSpa fingerprint saved over the cameras with the checkpoint's ids.
            const auto saved_views = make_camera_views(*all[3], plan_camera_views(*all[3], 0), written_before ? 23 : 16);
            std::vector<Camera*> current, saved;
            for (const auto& camera : cameras) {
                current.push_back(camera.get());
                saved.push_back(camera->photograph_uid() == 3 ? saved_views[camera->uid() - 16].get() : camera.get());
            }
            const auto saved_fingerprint = lfs::training::sort_and_fingerprint_popspa_cameras(saved);
            EXPECT_EQ(lfs::training::sort_and_fingerprint_popspa_cameras(current) == saved_fingerprint, !written_before);
            EXPECT_EQ(lfs::training::sort_and_fingerprint_popspa_cameras(current, &TrainerViewIdTestAccess::legacy(trainer)) ==
                          saved_fingerprint,
                      written_before);
        }
    }

    // A resumed run may hold out photographs its checkpoint trained on. Their frames are renamed with the others:
    // left alone, the earlier ids of one photograph's views are the ids the next photograph's views have now.
    TEST(PanoramaViews, CheckpointFramesOfHeldOutViewsAreRenamedToo) {
        using lfs::training::TrainerViewIdTestAccess;
        Scene scene;
        std::vector<std::shared_ptr<Camera>> cameras;
        for (const int uid : {0, 1, 2, 3}) {
            cameras.push_back(photograph(uid == 0 ? CameraModelType::PINHOLE : CameraModelType::EQUIRECTANGULAR, uid));
            scene.addCamera(cameras.back()->image_name(), NULL_NODE, cameras.back());
        }
        lfs::training::Trainer trainer(scene);
        ASSERT_NO_FATAL_FAILURE(TrainerViewIdTestAccess::train_through_views(trainer, cameras));
        const auto& earlier = TrainerViewIdTestAccess::legacy(trainer);
        // Photograph 1 had the ids 10..15, which photograph 2 has now.
        ASSERT_EQ(earlier.size(), 18u);
        ASSERT_EQ(earlier.at(4), 10);
        ASSERT_EQ(earlier.at(10), 16);
        const auto saved_id = [&](const Camera& camera) {
            const auto it = earlier.find(camera.uid());
            return it == earlier.end() ? camera.uid() : it->second;
        };
        const auto rgb = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA);
        auto& ppisp = TrainerViewIdTestAccess::ppisp(trainer);
        ppisp = std::make_unique<lfs::training::PPISP>(100);
        std::vector<std::pair<int, float>> exposures;
        for (const auto& camera : cameras) {
            ppisp->register_frame(saved_id(*camera), camera->camera_id());
            exposures.emplace_back(saved_id(*camera), 0.1f * static_cast<float>(exposures.size()));
        }
        ppisp->finalize();
        ppisp->seed_exposure(exposures);
        std::vector<std::vector<float>> colours;
        for (const auto& camera : cameras)
            colours.push_back(ppisp->apply(rgb, camera->camera_id(), saved_id(*camera)).cpu().to_vector());
        const auto* loaded = ppisp.get();

        TrainerViewIdTestAccess::hold_out(trainer, 1);
        TrainerViewIdTestAccess::adopt(trainer);
        ASSERT_EQ(ppisp.get(), loaded);
        for (size_t i = 0; i < cameras.size(); ++i) {
            ASSERT_TRUE(ppisp->is_known_frame(cameras[i]->uid())) << cameras[i]->uid();
            EXPECT_EQ(ppisp->apply(rgb, cameras[i]->camera_id(), cameras[i]->uid()).cpu().to_vector(), colours[i])
                << cameras[i]->uid();
        }
    }

    // Views split from a wide-FOV or equirectangular photograph share one PPISP frame per source
    // photograph and keep off-axis radial vignetting disabled even without LiDAR priors. Plain
    // pinhole datasets keep per-view frames with vignetting enabled.
    TEST(PanoramaViews, SplitViewsSharePPISPFramesAndDisableVignettingWithoutLidar) {
        using lfs::training::TrainerViewIdTestAccess;
        {
            Scene scene;
            std::vector<std::shared_ptr<Camera>> cameras;
            for (const auto& [model, uid] : std::initializer_list<std::pair<CameraModelType, int>>{
                     {CameraModelType::FISHEYE, 1},
                     {CameraModelType::PINHOLE, 2},
                     {CameraModelType::EQUIRECTANGULAR, 3}}) {
                cameras.push_back(photograph(model, uid));
                scene.addCamera(cameras.back()->image_name(), NULL_NODE, cameras.back());
            }
            lfs::training::Trainer trainer(scene);
            ASSERT_NO_FATAL_FAILURE(TrainerViewIdTestAccess::train_through_views(trainer, cameras));
            ASSERT_GT(cameras.size(), 3u);

            const auto init = TrainerViewIdTestAccess::init_ppisp(trainer, /*exposure_correction=*/true,
                                                                  /*lidar_priors=*/false);
            ASSERT_TRUE(init.has_value()) << init.error();
            const auto& ppisp = TrainerViewIdTestAccess::ppisp(trainer);
            ASSERT_TRUE(ppisp);
            EXPECT_EQ(ppisp->num_frames(), 3);
            EXPECT_FALSE(ppisp->train_vignetting());
            for (const auto& cam : cameras) {
                const int fuid = TrainerViewIdTestAccess::frame_uid(trainer, *cam);
                EXPECT_EQ(fuid, cam->photograph_uid());
                EXPECT_TRUE(ppisp->is_known_frame(fuid));
            }
        }
        {
            Scene scene;
            std::vector<std::shared_ptr<Camera>> cameras;
            for (const int uid : {1, 2}) {
                cameras.push_back(photograph(CameraModelType::PINHOLE, uid));
                scene.addCamera(cameras.back()->image_name(), NULL_NODE, cameras.back());
            }
            lfs::training::Trainer trainer(scene);
            ASSERT_NO_FATAL_FAILURE(TrainerViewIdTestAccess::train_through_views(trainer, cameras));
            ASSERT_EQ(cameras.size(), 2u);

            const auto init = TrainerViewIdTestAccess::init_ppisp(trainer, /*exposure_correction=*/true,
                                                                  /*lidar_priors=*/false);
            ASSERT_TRUE(init.has_value()) << init.error();
            const auto& ppisp = TrainerViewIdTestAccess::ppisp(trainer);
            ASSERT_TRUE(ppisp);
            EXPECT_EQ(ppisp->num_frames(), 2);
            EXPECT_TRUE(ppisp->train_vignetting());
        }
    }

    TEST(PanoramaUndistort, OddWidthPoleUsesBothAntipodalColumns) {
        constexpr int w = 9, h = 4;
        std::vector<float> ramp(w * h);
        for (int i = 0; i < w * h; ++i)
            ramp[i] = float(i % w) / (w - 1);
        const auto source = Tensor::from_vector(ramp, {h, w}, Device::CUDA);
        for (int face : {2, 3}) {
            auto p = panorama_plan(w, h)[face].params;
            p.dst_width = p.dst_height = 1;
            p.dst_fx = p.dst_fy = 1.e6f;
            p.dst_cx = .5f;
            p.dst_cy = -99.5f;
            // Longitude zero sees column four. The reflected half of the
            // filter spans the last and first columns with equal weights.
            EXPECT_NEAR(undistort_mask_area(source, p, nullptr).item<float>(), .5f, .003f);
        }
    }

    // Crossing a pole moves a tap by half the width, which for an odd width falls between two columns. So close to
    // the pole that offset spans a negligible angle: each pixel of the polar faces still carries its own ray.
    TEST(PanoramaUndistort, OddWidthPolarFacesCarryTheirOwnRays) {
        constexpr int w = 255, h = 128;
        const auto source = direction_panorama(w, h);
        const auto views = panorama_plan(w, h);
        for (const int face : {2, 3}) {
            const auto& p = views[face].params;
            const auto pixels = undistort_image(source, p, nullptr).cpu().to_vector();
            float worst = 0;
            for (int y = 0; y < p.dst_height; ++y)
                for (int x = 0; x < p.dst_width; ++x) {
                    const float u = (x + 0.5f - p.dst_cx) / p.dst_fx;
                    const float v = (y + 0.5f - p.dst_cy) / p.dst_fy;
                    const auto ray = glm::normalize(face == 2 ? glm::vec3{-u, 1, v} : glm::vec3{u, -1, v});
                    for (int c = 0; c < 3; ++c)
                        worst = std::max(worst, std::abs(pixels[(c * p.dst_height + y) * p.dst_width + x] -
                                                         (0.5f + 0.5f * ray[c])));
                }
            EXPECT_LT(worst, 0.001f) << face;
        }
    }

    TEST(PanoramaUndistort, DepthAnchorVisibilityRejectsBackWallAndSchemaV4HashesParams) {
        using namespace lfs::training::kernels;
        constexpr int w = 64, h = 64;
        // Front wall at z = 2.0m and back wall at z = 8.0m overlapping the exact same pixels.
        std::vector<float> pts;
        for (int iy = -10; iy < 10; ++iy) {
            for (int ix = -10; ix < 10; ++ix) {
                const float nx = (ix + 0.5f) * 0.03f;
                const float ny = (iy + 0.5f) * 0.03f;
                pts.push_back(nx * 2.0f);
                pts.push_back(ny * 2.0f);
                pts.push_back(2.0f);
                pts.push_back(nx * 8.0f);
                pts.push_back(ny * 8.0f);
                pts.push_back(8.0f);
            }
        }
        const size_t n = pts.size() / 3;
        const auto pts_gpu = Tensor::from_vector(pts, {n, 3}, Device::CUDA);
        const auto w2c_gpu = Tensor::eye(4, Device::CUDA);
        const auto prior = Tensor::full({size_t{h}, size_t{w}}, 0.5f, Device::CUDA);
        const float lo[3] = {-100.f, -100.f, -100.f};
        const float hi[3] = {100.f, 100.f, 100.f};

        const auto vis_samples = collect_depth_anchor_samples(
            pts_gpu.ptr<float>(), n, w2c_gpu.ptr<float>(),
            50.0f, 50.0f, 32.0f, 32.0f, prior.ptr<float>(), w, h, 0.1f, lo, hi,
            nullptr, {}, DepthAnchorCollectOptions{.visibility = true, .min_samples = 64});
        ASSERT_GE(vis_samples.size(), 200u);
        int back_wall_hits = 0;
        for (const auto& s : vis_samples) {
            if (s.y > 4.0f) {
                ++back_wall_hits;
            }
        }
        EXPECT_EQ(back_wall_hits, 0) << "visibility Z-buffer must reject occluded back-wall points";

        // Schema v4 fingerprint must distinguish effective resized dimensions (while
        // treating no-op max_width >= camera_width identically so full-res preprocess
        // sidecars remain reusable by training).
        lfs::test::licht::TemporaryDirectory temp;
        const auto depth_file = temp.path / "depth.png";
        const std::vector<uint16_t> depth_img(16 * 16, 20000);
        ASSERT_TRUE(save_png(depth_file, depth_img.data(), 16, 16, 1, 16, 0));
        auto cam = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            3000.0f, 3000.0f, 2000.0f, 1500.0f,
            Tensor(), Tensor(), CameraModelType::PINHOLE,
            "highres.png", temp.path / "highres.png", std::filesystem::path{},
            4000, 3000, 1);
        cam->set_depth_path(depth_file);
        const auto fp_full = lfs::training::computeAnchorFingerprint(pts_gpu, {cam}, -1, 0);
        const auto fp_noop = lfs::training::computeAnchorFingerprint(pts_gpu, {cam}, -1, 4096);
        const auto fp_a = lfs::training::computeAnchorFingerprint(pts_gpu, {cam}, 2, 1600);
        const auto fp_b = lfs::training::computeAnchorFingerprint(pts_gpu, {cam}, 4, 1600);
        const auto fp_c = lfs::training::computeAnchorFingerprint(pts_gpu, {cam}, 2, 3200);
        EXPECT_EQ(fp_a.version, 6);
        EXPECT_EQ(fp_full.hash, fp_noop.hash);
        EXPECT_NE(fp_a.hash, fp_b.hash);
        EXPECT_NE(fp_a.hash, fp_c.hash);

        // Unmasked cameras produce identical fingerprints for MaskMode::None and default Ignore,
        // so Trainer with default mask_mode=None reuses sidecars written by preprocess.
        const lfs::training::DepthAnchorMaskPolicy pol_none{
            .mode = lfs::core::param::MaskMode::None,
            .invert_masks = false,
            .mask_threshold = 0.5f};
        const auto fp_unmasked_none = lfs::training::computeAnchorFingerprint(pts_gpu, {cam}, -1, 0, pol_none);
        EXPECT_EQ(fp_full.hash, fp_unmasked_none.hash);

        // Once a camera has a mask, changing mode, inversion, or threshold invalidates the cache.
        const auto mask_file = temp.path / "mask.png";
        const std::vector<uint8_t> mask_img(16 * 16, 255);
        ASSERT_TRUE(save_png(mask_file, mask_img.data(), 16, 16, 1, 8, 0));
        auto masked_cam = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            3000.0f, 3000.0f, 2000.0f, 1500.0f,
            Tensor(), Tensor(), CameraModelType::PINHOLE,
            "highres.png", temp.path / "highres.png", mask_file,
            4000, 3000, 1);
        masked_cam->set_depth_path(depth_file);
        const lfs::training::DepthAnchorMaskPolicy pol_inv{
            .mode = lfs::core::param::MaskMode::Ignore,
            .invert_masks = true,
            .mask_threshold = 0.5f};
        const lfs::training::DepthAnchorMaskPolicy pol_thr{
            .mode = lfs::core::param::MaskMode::Ignore,
            .invert_masks = false,
            .mask_threshold = 0.25f};
        const lfs::training::DepthAnchorMaskPolicy pol_3c{
            .mode = lfs::core::param::MaskMode::SegmentAndIgnore,
            .invert_masks = false,
            .mask_threshold = 0.5f};
        const auto fp_masked_default = lfs::training::computeAnchorFingerprint(pts_gpu, {masked_cam}, -1, 0);
        const auto fp_none = lfs::training::computeAnchorFingerprint(pts_gpu, {masked_cam}, -1, 0, pol_none);
        const auto fp_inv = lfs::training::computeAnchorFingerprint(pts_gpu, {masked_cam}, -1, 0, pol_inv);
        const auto fp_thr = lfs::training::computeAnchorFingerprint(pts_gpu, {masked_cam}, -1, 0, pol_thr);
        const auto fp_3c = lfs::training::computeAnchorFingerprint(pts_gpu, {masked_cam}, -1, 0, pol_3c);
        EXPECT_NE(fp_masked_default.hash, fp_none.hash);
        EXPECT_NE(fp_masked_default.hash, fp_inv.hash);
        EXPECT_NE(fp_masked_default.hash, fp_thr.hash);
        EXPECT_NE(fp_masked_default.hash, fp_3c.hash);
    }
} // namespace
