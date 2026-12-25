/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/distortion_model.hpp"
#include "core/point_cloud.hpp"
#include "io/error.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loader.hpp"
#include "io/loaders/opf_loader.hpp"
#include "io/project_document.hpp"
#include "io/project_operations.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <stb_image_write.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

    void write_text_file(const fs::path& path, const std::string& content) {
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open()) << "Failed to write " << path.string();
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        ASSERT_TRUE(out.good());
    }

    void write_json_file(const fs::path& path, const json& doc) {
        write_text_file(path, doc.dump(2));
    }

    void write_binary_file(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open()) << "Failed to write " << path.string();
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        ASSERT_TRUE(out.good());
    }

    void write_test_png(const fs::path& path, const int width, const int height, const int channels = 3) {
        fs::create_directories(path.parent_path());
        std::vector<std::uint8_t> pixels(static_cast<size_t>(width) * height * channels, 128);
        const int ok = stbi_write_png(path.string().c_str(), width, height, channels,
                                      pixels.data(), width * channels);
        ASSERT_NE(ok, 0) << "Failed to write PNG " << path.string();
    }

    class ScopedCurrentPath {
    public:
        explicit ScopedCurrentPath(const fs::path& target)
            : previous_(fs::current_path()) {
            fs::current_path(target);
        }
        ~ScopedCurrentPath() {
            std::error_code ec;
            fs::current_path(previous_, ec);
        }

    private:
        fs::path previous_;
    };

    struct SyntheticOpfConfig {
        std::string model = "perspective";
        std::optional<std::string> distortion_type = "radial3_tangential2";
        double input_focal = 1000.0;
        double calibrated_focal = 985.5;
        std::array<double, 2> calibrated_pp{322.25, 238.75};
        std::vector<double> radial{0.12, -0.25, 0.08};
        std::vector<double> tangential{-0.0012, 0.0008};
        bool include_input_cameras = true;
        bool include_sparse_cloud = true;
        bool include_dense_cloud = false;
        bool include_georef = true;
        std::array<double, 3> georef_scale{1.0, 1.0, 1.0};
        std::array<double, 3> georef_shift{-500000.0, -4500000.0, -100.0};
        bool georef_swap_xy = false;
        bool include_extensions = false;
        bool include_unused_fisheye_sensor = false;
        bool create_images = true;
    };

    void write_gltf_point_cloud(const fs::path& gltf_path,
                                const std::vector<std::array<float, 3>>& points_opf_zup,
                                const std::vector<std::array<std::uint8_t, 4>>& colors_rgba) {
        ASSERT_EQ(points_opf_zup.size(), colors_rgba.size());
        const fs::path dir = gltf_path.parent_path();
        fs::create_directories(dir);

        std::vector<std::uint8_t> pos_bytes(points_opf_zup.size() * 3 * sizeof(float));
        for (size_t i = 0; i < points_opf_zup.size(); ++i) {
            std::memcpy(pos_bytes.data() + i * 3 * sizeof(float), points_opf_zup[i].data(), 3 * sizeof(float));
        }
        std::vector<std::uint8_t> col_bytes(colors_rgba.size() * 4);
        for (size_t i = 0; i < colors_rgba.size(); ++i) {
            std::memcpy(col_bytes.data() + i * 4, colors_rgba[i].data(), 4);
        }

        write_binary_file(dir / "positions.glbin", pos_bytes);
        write_binary_file(dir / "colors.glbin", col_bytes);

        const json gltf = {
            {"asset", {{"version", "2.0"}}},
            {"scene", 0},
            {"scenes", json::array({{{"nodes", json::array({0})}}})},
            {"nodes", json::array({{
                          {"mesh", 0},
                          {"matrix", json::array({1.0, 0.0, 0.0, 0.0,
                                                  0.0, 0.0, -1.0, 0.0,
                                                  0.0, 1.0, 0.0, 0.0,
                                                  0.0, 0.0, 0.0, 1.0})},
                      }})},
            {"meshes", json::array({{
                           {"primitives", json::array({{
                                              {"mode", 0},
                                              {"attributes", {{"POSITION", 0}, {"COLOR_0", 1}}},
                                          }})},
                       }})},
            {"buffers", json::array({
                            {{"uri", "positions.glbin"}, {"byteLength", pos_bytes.size()}},
                            {{"uri", "colors.glbin"}, {"byteLength", col_bytes.size()}},
                        })},
            {"bufferViews", json::array({
                                {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", pos_bytes.size()}},
                                {{"buffer", 1}, {"byteOffset", 0}, {"byteLength", col_bytes.size()}},
                            })},
            {"accessors", json::array({
                              {{"bufferView", 0},
                               {"componentType", 5126},
                               {"count", points_opf_zup.size()},
                               {"type", "VEC3"}},
                              {{"bufferView", 1},
                               {"componentType", 5121},
                               {"count", colors_rgba.size()},
                               {"normalized", true},
                               {"type", "VEC4"}},
                          })},
        };
        write_json_file(gltf_path, gltf);
    }

    fs::path build_synthetic_opf_project(const fs::path& root, const SyntheticOpfConfig& cfg = {}) {
        fs::create_directories(root / "opf_files");
        if (cfg.create_images) {
            write_test_png(root / "images" / "cam0.png", 640, 480);
            write_test_png(root / "images" / "cam1.png", 640, 480);
        }

        constexpr std::uint64_t kSensorId = 1234567890123456789ULL;
        constexpr std::uint64_t kUnusedSensorId = 9876543210987654321ULL;
        constexpr std::uint64_t kCam0Id = 16271110201831410558ULL;
        constexpr std::uint64_t kCam1Id = 15848034100466641523ULL;

        write_json_file(root / "opf_files" / "camera_list.json", {
                                                                     {"format", "application/opf-camera-list+json"},
                                                                     {"version", "1.2"},
                                                                     {"cameras", json::array({
                                                                                     {{"id", kCam0Id}, {"uri", "../images/cam0.png"}},
                                                                                     {{"id", kCam1Id}, {"uri", "../images/cam1.png"}},
                                                                                 })},
                                                                 });

        json input_internals = {
            {"type", cfg.model},
            {"focal_length_px", cfg.input_focal},
            {"principal_point_px", json::array({320.0, 240.0})},
            {"radial_distortion", json::array({0.0, 0.0, 0.0})},
            {"tangential_distortion", json::array({0.0, 0.0})},
        };
        json cal_internals = {
            {"type", cfg.model},
            {"focal_length_px", cfg.calibrated_focal},
            {"principal_point_px", json::array({cfg.calibrated_pp[0], cfg.calibrated_pp[1]})},
            {"radial_distortion", cfg.radial},
            {"tangential_distortion", cfg.tangential},
        };
        if (cfg.distortion_type) {
            input_internals["distortion_type"] = *cfg.distortion_type;
            cal_internals["distortion_type"] = *cfg.distortion_type;
        }

        json input_sensors = json::array({{
            {"id", kSensorId},
            {"name", "TestCamera"},
            {"image_size_px", json::array({640, 480})},
            {"internals", input_internals},
        }});
        json cal_sensors = json::array({{
            {"id", kSensorId},
            {"internals", cal_internals},
        }});
        if (cfg.include_unused_fisheye_sensor) {
            input_sensors.push_back({
                {"id", kUnusedSensorId},
                {"image_size_px", json::array({640, 480})},
                {"internals", {{"type", "fisheye"}}},
            });
            cal_sensors.push_back({
                {"id", kUnusedSensorId},
                {"internals", {{"type", "fisheye"}}},
            });
        }

        if (cfg.include_input_cameras) {
            write_json_file(root / "opf_files" / "input_cameras.json", {
                                                                           {"format", "application/opf-input-cameras+json"},
                                                                           {"version", "1.2"},
                                                                           {"sensors", input_sensors},
                                                                           {"captures", json::array()},
                                                                       });
        }

        write_json_file(root / "opf_files" / "calibrated_cameras.json", {
                                                                            {"format", "application/opf-calibrated-cameras+json"},
                                                                            {"version", "1.2"},
                                                                            {"sensors", cal_sensors},
                                                                            {"cameras", json::array({
                                                                                            {
                                                                                                {"id", kCam0Id},
                                                                                                {"sensor_id", kSensorId},
                                                                                                {"position", json::array({2.0, -3.0, 15.0})},
                                                                                                {"orientation_deg", json::array({5.0, -7.5, 32.0})},
                                                                                            },
                                                                                            {
                                                                                                {"id", kCam1Id},
                                                                                                {"sensor_id", kSensorId},
                                                                                                {"position", json::array({6.0, 1.0, 14.5})},
                                                                                                {"orientation_deg", json::array({-3.0, 4.0, -45.0})},
                                                                                            },
                                                                                        })},
                                                                        });

        json items = json::array();

        if (cfg.include_georef) {
            write_json_file(root / "opf_files" / "scene_reference_frame.json",
                            {
                                {"format", "application/opf-scene-reference-frame+json"},
                                {"version", "1.2"},
                                {"crs", {{"definition", "EPSG:32618"}}},
                                {"base_to_canonical", {
                                                          {"scale", json::array({cfg.georef_scale[0], cfg.georef_scale[1], cfg.georef_scale[2]})},
                                                          {"shift", json::array({cfg.georef_shift[0], cfg.georef_shift[1], cfg.georef_shift[2]})},
                                                          {"swap_xy", cfg.georef_swap_xy},
                                                      }},
                            });
            items.push_back({
                {"id", "item-srf"},
                {"type", "scene_reference_frame"},
                {"sources", json::array()},
                {"resources", json::array({{
                                  {"format", "application/opf-scene-reference-frame+json"},
                                  {"uri", "opf_files/scene_reference_frame.json"},
                              }})},
            });
        }

        items.push_back({
            {"id", "item-camlist"},
            {"type", "camera_list"},
            {"sources", json::array()},
            {"resources", json::array({{
                              {"format", "application/opf-camera-list+json"},
                              {"uri", "opf_files/camera_list.json"},
                          }})},
        });

        if (cfg.include_input_cameras) {
            items.push_back({
                {"id", "item-input"},
                {"type", "input_cameras"},
                {"sources", json::array({{{"id", "item-camlist"}, {"type", "camera_list"}}})},
                {"resources", json::array({{
                                  {"format", "application/opf-input-cameras+json"},
                                  {"uri", "opf_files/input_cameras.json"},
                              }})},
            });
        }

        json cal_resources = json::array({{
            {"format", "application/opf-calibrated-cameras+json"},
            {"uri", "opf_files/calibrated_cameras.json"},
        }});

        if (cfg.include_sparse_cloud) {
            write_gltf_point_cloud(
                root / "point_clouds" / "sparse" / "pcl.gltf",
                {
                    {1.5f, -2.5f, 0.0f},
                    {3.0f, -1.0f, 1.2f},
                    {0.5f, -4.0f, -0.5f},
                },
                {
                    {200, 100, 50, 255},
                    {50, 200, 100, 255},
                    {100, 50, 200, 255},
                });
            cal_resources.push_back({{"format", "model/gltf+json"}, {"uri", "point_clouds/sparse/pcl.gltf"}});
            cal_resources.push_back({{"format", "application/gltf-buffer+bin"}, {"uri", "point_clouds/sparse/positions.glbin"}});
            cal_resources.push_back({{"format", "application/gltf-buffer+bin"}, {"uri", "point_clouds/sparse/colors.glbin"}});
        }

        items.push_back({
            {"id", "item-cal"},
            {"type", "calibration"},
            {"sources", json::array()},
            {"resources", cal_resources},
        });

        if (cfg.include_dense_cloud) {
            std::vector<std::array<float, 3>> dense_pts;
            std::vector<std::array<std::uint8_t, 4>> dense_cols;
            for (int i = 0; i < 25; ++i) {
                dense_pts.push_back({static_cast<float>(i) * 0.1f, 0.0f, 0.0f});
                dense_cols.push_back({10, 20, 30, 255});
            }
            write_gltf_point_cloud(root / "point_clouds" / "dense" / "pcl.gltf", dense_pts, dense_cols);
            items.push_back({
                {"id", "item-dense"},
                {"type", "point_cloud"},
                {"sources", json::array()},
                {"resources", json::array({
                                  {{"format", "model/gltf+json"}, {"uri", "point_clouds/dense/pcl.gltf"}},
                                  {{"format", "application/gltf-buffer+bin"}, {"uri", "point_clouds/dense/positions.glbin"}},
                                  {{"format", "application/gltf-buffer+bin"}, {"uri", "point_clouds/dense/colors.glbin"}},
                              })},
            });
        }

        if (cfg.include_extensions) {
            items.push_back({
                {"id", "item-ext-depth"},
                {"type", "ext_vendor_computed_depth_map"},
                {"sources", json::array()},
                {"resources", json::array({{
                                  {"format", "application/ext-vendor-depth+json"},
                                  {"uri", "nonexistent_vendor_dir/depth.json"},
                              }})},
            });
            items.push_back({
                {"id", "item-ext-custom"},
                {"type", "unknown_future_item_type"},
                {"sources", json::array()},
                {"resources", json::array({{
                                  {"format", "application/x-future-custom+bin"},
                                  {"uri", "future/blob.bin"},
                              }})},
            });
        }

        const fs::path project_path = root / "project.opf";
        write_json_file(project_path, {
                                          {"format", "application/opf-project+json"},
                                          {"version", "1.2"},
                                          {"id", "11111111-2222-3333-4444-555555555555"},
                                          {"name", "Synthetic OPF Fixture"},
                                          {"description", "Unit test fixture"},
                                          {"items", items},
                                      });
        return project_path;
    }

    class OpfLoaderTest : public ::testing::Test {
    protected:
        void SetUp() override {
            const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
            temp_dir_ = fs::temp_directory_path() /
                        ("lfs_opf_test_" + std::string(info->name()));
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
            fs::create_directories(temp_dir_);
        }

        void TearDown() override {
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
        }

        fs::path temp_dir_;
    };

} // namespace

TEST_F(OpfLoaderTest, LoadsViaAbsoluteDirectoryAndRelativePathsWithoutWrapperHijack) {
    const fs::path wrapper = temp_dir_ / "datasets_parent";
    const fs::path opf_dir = wrapper / "opf";
    const fs::path project_file = build_synthetic_opf_project(opf_dir);

    auto loader = lfs::io::Loader::create();

    // Wrapper folder containing an opf/ subdirectory must NOT hijack parent batch directories.
    EXPECT_FALSE(lfs::io::Loader::isDatasetPath(wrapper));
    EXPECT_EQ(lfs::io::Loader::getDatasetType(wrapper), lfs::io::DatasetType::Unknown);

    for (const fs::path& entry : {project_file, opf_dir}) {
        EXPECT_TRUE(lfs::io::Loader::isDatasetPath(entry)) << entry.string();
        EXPECT_EQ(lfs::io::Loader::getDatasetType(entry), lfs::io::DatasetType::OPF) << entry.string();
        EXPECT_TRUE(loader->canLoad(entry)) << entry.string();

        auto result = loader->load(entry);
        ASSERT_TRUE(result.has_value()) << (result ? "" : result.error().format());
        EXPECT_EQ(result->loader_used, "OPF");

        const auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
        ASSERT_NE(scene, nullptr);
        ASSERT_EQ(scene->cameras.size(), 2u);
        ASSERT_NE(scene->point_cloud, nullptr);
        EXPECT_EQ(scene->point_cloud->size(), 3);
        EXPECT_EQ(scene->cameras[0]->uid(), 0);
        EXPECT_EQ(scene->cameras[1]->uid(), 1);
        EXPECT_EQ(scene->cameras[0]->camera_id(), 0);
        EXPECT_EQ(scene->cameras[0]->image_name(), "cam0.png");
    }

    // Relative paths: "./project.opf", "project.opf", and "." must all load cleanly.
    {
        ScopedCurrentPath cwd(opf_dir);
        for (const fs::path& rel : {fs::path("./project.opf"), fs::path("project.opf"), fs::path(".")}) {
            auto result = loader->load(rel);
            ASSERT_TRUE(result.has_value()) << rel.string() << ": " << (result ? "" : result.error().format());
            EXPECT_EQ(std::get<lfs::io::LoadedScene>(result->data).cameras.size(), 2u);
        }
    }
}

TEST_F(OpfLoaderTest, UsesCalibratedIntrinsicsAndAcceptsOpf10WithoutDistortionType) {
    SyntheticOpfConfig cfg;
    cfg.distortion_type = std::nullopt; // OPF 1.0 omits distortion_type
    cfg.input_focal = 0.0;              // uncalibrated input focal overridden by calibrated_cameras
    cfg.calibrated_focal = 985.5;
    cfg.calibrated_pp = {322.25, 238.75};
    cfg.radial = {0.12, -0.25, 0.08};
    cfg.tangential = {-0.0012, 0.0008};

    const fs::path project_file = build_synthetic_opf_project(temp_dir_ / "cal_intr", cfg);
    lfs::io::OpfLoader loader;
    auto result = loader.load(project_file);
    ASSERT_TRUE(result.has_value()) << (result ? "" : result.error().format());

    const auto& cam = *std::get<lfs::io::LoadedScene>(result->data).cameras[0];
    EXPECT_FLOAT_EQ(cam.focal_x(), 985.5f);
    EXPECT_FLOAT_EQ(cam.focal_y(), 985.5f);
    EXPECT_FLOAT_EQ(cam.center_x(), 322.25f);
    EXPECT_FLOAT_EQ(cam.center_y(), 238.75f);
    EXPECT_EQ(cam.camera_model_type(), lfs::core::CameraModelType::PINHOLE);
    EXPECT_EQ(cam.camera_width(), 640);
    EXPECT_EQ(cam.camera_height(), 480);

    const auto rad = cam.radial_distortion().cpu();
    const auto tan = cam.tangential_distortion().cpu();
    ASSERT_EQ(rad.numel(), 3u);
    ASSERT_EQ(tan.numel(), 2u);
    EXPECT_NEAR(rad.ptr<float>()[0], 0.12f, 1e-6f);
    EXPECT_NEAR(rad.ptr<float>()[1], -0.25f, 1e-6f);
    EXPECT_NEAR(rad.ptr<float>()[2], 0.08f, 1e-6f);
    EXPECT_NEAR(tan.ptr<float>()[0], -0.0012f, 1e-6f);
    EXPECT_NEAR(tan.ptr<float>()[1], 0.0008f, 1e-6f);

    for (const auto& camera : std::get<lfs::io::LoadedScene>(result->data).cameras) {
        EXPECT_TRUE(camera->is_undistort_precomputed());
        EXPECT_FALSE(camera->is_undistort_prepared());
        EXPECT_FLOAT_EQ(camera->undistort_params().src_fx, 985.5f);
        EXPECT_GT(camera->undistort_params().dst_width, 0);
        EXPECT_GT(camera->undistort_params().dst_height, 0);
    }
}

TEST_F(OpfLoaderTest, PoseAndPointCloudProjectionMatchesOpfSpecExactly) {
    SyntheticOpfConfig cfg;
    const fs::path project_file = build_synthetic_opf_project(temp_dir_ / "math_check", cfg);

    lfs::io::OpfLoader loader;
    auto result = loader.load(project_file);
    ASSERT_TRUE(result.has_value()) << (result ? "" : result.error().format());

    const auto& scene = std::get<lfs::io::LoadedScene>(result->data);
    ASSERT_EQ(scene.cameras.size(), 2u);
    ASSERT_EQ(scene.point_cloud->size(), 3);

    const double d2r = std::numbers::pi / 180.0;
    const double w = 5.0 * d2r, p = -7.5 * d2r, k = 32.0 * d2r;
    const double co = std::cos(w), so = std::sin(w);
    const double cp = std::cos(p), sp = std::sin(p);
    const double ck = std::cos(k), sk = std::sin(k);

    const double R_opk[3][3] = {
        {cp * ck, -cp * sk, sp},
        {co * sk + so * sp * ck, co * ck - so * sp * sk, -so * cp},
        {so * sk - co * sp * ck, so * ck + co * sp * sk, co * cp},
    };
    const double X_opf[3] = {1.5, -2.5, 0.0};
    const double C_opf[3] = {2.0, -3.0, 15.0};
    const double d[3] = {X_opf[0] - C_opf[0], X_opf[1] - C_opf[1], X_opf[2] - C_opf[2]};

    const double xc_ref = R_opk[0][0] * d[0] + R_opk[1][0] * d[1] + R_opk[2][0] * d[2];
    const double yc_ref = -(R_opk[0][1] * d[0] + R_opk[1][1] * d[1] + R_opk[2][1] * d[2]);
    const double zc_ref = -(R_opk[0][2] * d[0] + R_opk[1][2] * d[1] + R_opk[2][2] * d[2]);
    ASSERT_GT(zc_ref, 0.0);

    const auto means_cpu = scene.point_cloud->means.cpu().contiguous();
    const float* pt0 = means_cpu.ptr<float>();
    const auto R_cpu = scene.cameras[0]->R().cpu().contiguous();
    const auto T_cpu = scene.cameras[0]->T().cpu().contiguous();
    const float* R = R_cpu.ptr<float>();
    const float* T = T_cpu.ptr<float>();

    const double xc_lfs = R[0] * pt0[0] + R[1] * pt0[1] + R[2] * pt0[2] + T[0];
    const double yc_lfs = R[3] * pt0[0] + R[4] * pt0[1] + R[5] * pt0[2] + T[1];
    const double zc_lfs = R[6] * pt0[0] + R[7] * pt0[1] + R[8] * pt0[2] + T[2];

    EXPECT_NEAR(xc_lfs, xc_ref, 1e-4);
    EXPECT_NEAR(yc_lfs, yc_ref, 1e-4);
    EXPECT_NEAR(zc_lfs, zc_ref, 1e-4);

    const float dist[5] = {
        static_cast<float>(cfg.radial[0]),
        static_cast<float>(cfg.radial[1]),
        static_cast<float>(cfg.radial[2]),
        static_cast<float>(cfg.tangential[0]),
        static_cast<float>(cfg.tangential[1]),
    };
    float dx_ref = 0.0f, dy_ref = 0.0f, dx_lfs = 0.0f, dy_lfs = 0.0f;
    lfs::core::detail::apply_distortion_pinhole<float>(
        static_cast<float>(xc_ref / zc_ref), static_cast<float>(yc_ref / zc_ref), dist, 5, dx_ref, dy_ref);
    lfs::core::detail::apply_distortion_pinhole<float>(
        static_cast<float>(xc_lfs / zc_lfs), static_cast<float>(yc_lfs / zc_lfs), dist, 5, dx_lfs, dy_lfs);
    EXPECT_NEAR(scene.cameras[0]->focal_x() * dx_lfs + scene.cameras[0]->center_x(),
                static_cast<float>(cfg.calibrated_focal) * dx_ref + static_cast<float>(cfg.calibrated_pp[0]), 1e-3f);
    EXPECT_NEAR(scene.cameras[0]->focal_y() * dy_lfs + scene.cameras[0]->center_y(),
                static_cast<float>(cfg.calibrated_focal) * dy_ref + static_cast<float>(cfg.calibrated_pp[1]), 1e-3f);

    // Upright visualizer convention: OPF Z=+15 maps to data-world Y=-15 (visualizer Y=+15).
    const auto cam_pos = scene.cameras[0]->cam_position().cpu();
    EXPECT_NEAR(cam_pos.ptr<float>()[0], 2.0f, 1e-4f);
    EXPECT_NEAR(cam_pos.ptr<float>()[1], -15.0f, 1e-4f);
    EXPECT_NEAR(cam_pos.ptr<float>()[2], -3.0f, 1e-4f);
}

TEST_F(OpfLoaderTest, GeoreferenceRoundTripSwapXyScaleOrderAndCentralization) {
    lfs::io::OpfLoader loader;

    // 1. Standard UTM georeference + .licht ProjectDocument round-trip.
    {
        const fs::path project_file = build_synthetic_opf_project(temp_dir_ / "georef");
        auto result = loader.load(project_file);
        ASSERT_TRUE(result.has_value()) << (result ? "" : result.error().format());
        ASSERT_TRUE(result->georeference.has_value());
        ASSERT_TRUE(result->georeference->crs.has_value());
        EXPECT_EQ(*result->georeference->crs, "EPSG:32618");
        EXPECT_DOUBLE_EQ(result->georeference->world_origin[0], 500000.0);
        EXPECT_DOUBLE_EQ(result->georeference->world_origin[1], 4500000.0);
        EXPECT_DOUBLE_EQ(result->georeference->world_origin[2], 100.0);
        EXPECT_EQ(result->georeference->world_origin_provenance, lfs::io::ImportWorldOriginProvenance::Import);

        const auto project_uuid = lfs::core::Uuid::from_string("76000000-0000-4000-8000-000000000101");
        ASSERT_TRUE(project_uuid);
        auto doc = lfs::io::project::ProjectDocument::create(*project_uuid, 100);
        ASSERT_TRUE(doc.has_value());
        ASSERT_TRUE(doc->edit_project().set_georeference(lfs::io::project::ProjectGeoreference{
                                                             .crs = result->georeference->crs,
                                                             .world_origin = result->georeference->world_origin,
                                                             .world_unit_scale = result->georeference->world_unit_scale,
                                                             .world_origin_provenance = lfs::io::project::WorldOriginProvenance::Import})
                        .has_value());
        const fs::path project_licht = temp_dir_ / "opf_georef.licht";
        ASSERT_TRUE(doc->save(
                           project_licht,
                           lfs::io::project::ProjectDocumentSaveOptions{
                               .commit = {.kind = lfs::io::project::CommitKind::Explicit,
                                          .commit_uuid = *lfs::core::Uuid::from_string("76000000-0000-4000-8000-000000000102"),
                                          .snapshot_uuid = *lfs::core::Uuid::from_string("76000000-0000-4000-8000-000000000103"),
                                          .wallclock_unix_ns = 200},
                               .file_uuid = *lfs::core::Uuid::from_string("76000000-0000-4000-8000-000000000104"),
                               .index_compression = lfs::io::project::IndexCompression::StoredForDeterministicTests,
                               .disk_reserve_bytes = 0})
                        .has_value());
        auto reopened = lfs::io::project::ProjectDocument::open(project_licht);
        ASSERT_TRUE(reopened.has_value());
        auto stored = reopened->project().georeference();
        ASSERT_TRUE(stored.has_value());
        ASSERT_TRUE(stored->crs.has_value());
        EXPECT_EQ(*stored->crs, "EPSG:32618");
        EXPECT_EQ(stored->world_origin, result->georeference->world_origin);
        EXPECT_EQ(stored->world_origin_provenance, lfs::io::project::WorldOriginProvenance::Import);
    }

    // 2. Anisotropic scale + swap_xy: forward is scale -> swap_xy -> +shift.
    //    p_can = [4*y + 10, 2*x + 20, 1*z - 5] => canonical (0,0,0) maps to base (-10, -2.5, +5).
    {
        SyntheticOpfConfig cfg;
        cfg.georef_scale = {2.0, 4.0, 1.0};
        cfg.georef_shift = {10.0, 20.0, -5.0};
        cfg.georef_swap_xy = true;
        const fs::path p = build_synthetic_opf_project(temp_dir_ / "georef_swap", cfg);
        auto res = loader.load(p);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        ASSERT_TRUE(res->georeference.has_value());
        EXPECT_DOUBLE_EQ(res->georeference->world_origin[0], -10.0);
        EXPECT_DOUBLE_EQ(res->georeference->world_origin[1], -2.5);
        EXPECT_DOUBLE_EQ(res->georeference->world_origin[2], 5.0);
    }

    // 3. Centralization supersedes OPF CRS rather than stamping UTM CRS onto a local data-world offset.
    {
        const fs::path p = build_synthetic_opf_project(temp_dir_ / "georef_centralize");
        lfs::io::LoadOptions opts;
        opts.centralize = lfs::io::CentralizeDataset::ByCameras;
        auto res = loader.load(p, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        ASSERT_TRUE(res->georeference.has_value());
        EXPECT_FALSE(res->georeference->crs.has_value());
        EXPECT_EQ(res->georeference->world_origin_provenance, lfs::io::ImportWorldOriginProvenance::CentralizeByCameras);
        EXPECT_NEAR(res->georeference->world_origin[0], 4.0, 1e-4);
        EXPECT_NEAR(res->georeference->world_origin[1], -14.75, 1e-4);
        EXPECT_NEAR(res->georeference->world_origin[2], -1.0, 1e-4);
        EXPECT_FALSE(res->warnings.empty());
    }
}

TEST_F(OpfLoaderTest, PrefersSparseCloudAndLeavesMissingCloudEmptyForTrainingSetup) {
    lfs::io::OpfLoader loader;

    // Both sparse (3 pts) and dense (25 pts) -> sparse preferred.
    {
        SyntheticOpfConfig cfg;
        cfg.include_sparse_cloud = true;
        cfg.include_dense_cloud = true;
        auto res = loader.load(build_synthetic_opf_project(temp_dir_ / "both_clouds", cfg));
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(std::get<lfs::io::LoadedScene>(res->data).point_cloud->size(), 3);
    }

    // Only dense -> dense fallback.
    {
        SyntheticOpfConfig cfg;
        cfg.include_sparse_cloud = false;
        cfg.include_dense_cloud = true;
        auto res = loader.load(build_synthetic_opf_project(temp_dir_ / "dense_only", cfg));
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(std::get<lfs::io::LoadedScene>(res->data).point_cloud->size(), 25);
    }

    // Neither -> empty PointCloud (matches ColmapLoader) so ByPointCloud centralization does not shift cameras.
    {
        SyntheticOpfConfig cfg;
        cfg.include_sparse_cloud = false;
        cfg.include_dense_cloud = false;
        lfs::io::LoadOptions opts;
        opts.centralize = lfs::io::CentralizeDataset::ByPointCloud;
        auto res = loader.load(build_synthetic_opf_project(temp_dir_ / "no_cloud", cfg), opts);
        ASSERT_TRUE(res.has_value());
        const auto& scene = std::get<lfs::io::LoadedScene>(res->data);
        EXPECT_EQ(scene.point_cloud->size(), 0);
        EXPECT_NEAR(scene.cameras[0]->cam_position().cpu().ptr<float>()[1], -15.0f, 1e-4f);
        EXPECT_FALSE(res->warnings.empty());
    }
}

TEST_F(OpfLoaderTest, IgnoresUnknownExtensionsAndUnusedUnsupportedSensors) {
    SyntheticOpfConfig cfg;
    cfg.include_extensions = true;
    cfg.include_unused_fisheye_sensor = true;
    const fs::path project_file = build_synthetic_opf_project(temp_dir_ / "extensions", cfg);

    lfs::io::OpfLoader loader;
    auto result = loader.load(project_file);
    ASSERT_TRUE(result.has_value()) << (result ? "" : result.error().format());
    EXPECT_FALSE(result->warnings.empty());
    EXPECT_EQ(std::get<lfs::io::LoadedScene>(result->data).cameras.size(), 2u);
}

TEST_F(OpfLoaderTest, RejectsUnsupportedCameraAndDistortionModelsWithTypedError) {
    lfs::io::OpfLoader loader;

    for (const std::string_view unsupported_model : {"fisheye", "spherical", "custom_poly"}) {
        SyntheticOpfConfig cfg;
        cfg.model = std::string(unsupported_model);
        auto res = loader.load(build_synthetic_opf_project(temp_dir_ / ("model_" + cfg.model), cfg));
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
        EXPECT_NE(res.error().message.find(unsupported_model), std::string::npos);
    }

    {
        SyntheticOpfConfig cfg;
        cfg.distortion_type = "rational_8";
        auto res = loader.load(build_synthetic_opf_project(temp_dir_ / "dist_rational8", cfg));
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
        EXPECT_NE(res.error().message.find("rational_8"), std::string::npos);
    }
}

TEST_F(OpfLoaderTest, RejectsMalformedIncompleteTraversalAndOverflowProjects) {
    lfs::io::OpfLoader loader;

    // Malformed JSON
    {
        const fs::path bad = temp_dir_ / "malformed" / "project.opf";
        write_text_file(bad, "{ not valid json");
        auto res = loader.load(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::MALFORMED_JSON);
    }

    // Wrong format string
    {
        const fs::path wrong_fmt = temp_dir_ / "wrong_fmt" / "project.opf";
        write_json_file(wrong_fmt, {{"format", "application/something-else+json"}, {"items", json::array()}});
        auto res = loader.load(wrong_fmt);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
    }

    // Path traversal via bare relative "project.opf" must still be rejected.
    {
        const fs::path trav_dir = temp_dir_ / "traversal" / "sub";
        write_text_file(temp_dir_ / "traversal" / "outside.json", "{}");
        write_json_file(trav_dir / "project.opf", {
                                                      {"format", "application/opf-project+json"},
                                                      {"items", json::array({{
                                                                    {"id", "cl"},
                                                                    {"type", "camera_list"},
                                                                    {"resources", json::array({{
                                                                                      {"format", "application/opf-camera-list+json"},
                                                                                      {"uri", "../outside.json"},
                                                                                  }})},
                                                                }})},
                                                  });
        ScopedCurrentPath cwd(trav_dir);
        auto res = loader.load("project.opf");
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }

    // All images missing -> EMPTY_DATASET
    {
        SyntheticOpfConfig cfg;
        cfg.create_images = false;
        auto res = loader.load(build_synthetic_opf_project(temp_dir_ / "missing_imgs", cfg));
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::EMPTY_DATASET);
    }

    // Multiple .opf files in directory -> INVALID_DATASET
    {
        const fs::path multi = temp_dir_ / "multi_opf";
        build_synthetic_opf_project(multi);
        write_text_file(multi / "second.opf", "{}");
        auto res = loader.load(multi);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }
}

TEST_F(OpfLoaderTest, GltfInterleavedU16TrsOmittedModeSparseAndOverflowHardening) {
    const fs::path root = temp_dir_ / "gltf_hardening";
    const fs::path project_file = build_synthetic_opf_project(root);
    const fs::path sparse_dir = root / "point_clouds" / "sparse";
    lfs::io::OpfLoader loader;

    // 1. Interleaved bufferView (byteStride=20: 12B float XYZ + 8B uint16 RGBA) + TRS + NaN drop + omitted mode.
    {
        struct Vertex {
            float x, y, z;
            std::uint16_t r, g, b, a;
        };
        static_assert(sizeof(Vertex) == 20);
        const std::array<Vertex, 2> verts = {{
            {1.0f, 2.0f, 3.0f, 65535, 32768, 0, 65535},
            {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0, 0, 0, 65535},
        }};
        std::vector<std::uint8_t> buf(16 + sizeof(verts), 0); // 16-byte header padding
        std::memcpy(buf.data() + 16, verts.data(), sizeof(verts));
        write_binary_file(sparse_dir / "interleaved.glbin", buf);

        // Omitted "mode" defaults to 4 (TRIANGLES) per glTF 2.0 and emits a warning.
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"scene", 0},
                                                     {"scenes", json::array({{{"nodes", json::array({0})}}})},
                                                     {"nodes", json::array({{{"mesh", 0}, {"translation", json::array({10.0, 20.0, 30.0})}}})},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"attributes", {{"POSITION", 0}, {"COLOR_0", 1}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "interleaved.glbin"}, {"byteLength", buf.size()}}})},
                                                     {"bufferViews", json::array({{
                                                                         {"buffer", 0},
                                                                         {"byteOffset", 16},
                                                                         {"byteLength", sizeof(verts)},
                                                                         {"byteStride", 20},
                                                                     }})},
                                                     {"accessors", json::array({
                                                                       {{"bufferView", 0}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 2}, {"type", "VEC3"}},
                                                                       {{"bufferView", 0}, {"byteOffset", 12}, {"componentType", 5123}, {"count", 2}, {"normalized", true}, {"type", "VEC4"}},
                                                                   })},
                                                 });

        auto res = loader.load(project_file);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& pc = std::get<lfs::io::LoadedScene>(res->data).point_cloud;
        ASSERT_EQ(pc->size(), 1);
        const auto means = pc->means.cpu().contiguous();
        const auto colors = pc->colors.cpu().contiguous();
        EXPECT_NEAR(means.ptr<float>()[0], 11.0f, 1e-5f);
        EXPECT_NEAR(means.ptr<float>()[1], -22.0f, 1e-5f);
        EXPECT_NEAR(means.ptr<float>()[2], -33.0f, 1e-5f);
        EXPECT_EQ(colors.ptr<std::uint8_t>()[0], 255);
        EXPECT_EQ(colors.ptr<std::uint8_t>()[1], 128);
        EXPECT_EQ(colors.ptr<std::uint8_t>()[2], 0);
        EXPECT_FALSE(res->warnings.empty()); // omitted mode + NaN warning
    }

    // 2. Wrong JSON field type returns INVALID_DATASET instead of throwing json::type_error.
    {
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", "points"}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "interleaved.glbin"}, {"byteLength", 56}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", "bad"}, {"byteLength", 12}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}}})},
                                                 });
        auto res = loader.load(project_file);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }

    // 3. Sparse glTF accessor rejected cleanly with UNSUPPORTED_FORMAT.
    {
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "interleaved.glbin"}, {"byteLength", 56}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 12}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}, {"sparse", {{"count", 1}}}}})},
                                                 });
        auto res = loader.load(project_file);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
    }

    // 4. Overflowing byteOffset / count rejected cleanly without UB.
    {
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "interleaved.glbin"}, {"byteLength", 56}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", std::numeric_limits<std::uint64_t>::max() - 4}, {"byteLength", 12}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}}})},
                                                 });
        auto res = loader.load(project_file);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }
}

TEST_F(OpfLoaderTest, PreservesSubfolderNamesNoCrossFolderMisbindAndCachesMissingInputDims) {
    const fs::path root = temp_dir_ / "subfolders";
    SyntheticOpfConfig cfg;
    cfg.include_input_cameras = false; // forces header dimension probe cached per sensor_id
    cfg.create_images = false;
    const fs::path project_file = build_synthetic_opf_project(root, cfg);

    // Only flight_1/shared.png exists; flight_2/shared.png is missing and must NOT bind to flight_1.
    write_test_png(root / "images" / "flight_1" / "shared.png", 640, 480);
    write_json_file(root / "opf_files" / "camera_list.json",
                    {
                        {"format", "application/opf-camera-list+json"},
                        {"version", "1.2"},
                        {"cameras", json::array({
                                        {{"id", 16271110201831410558ULL}, {"uri", "../images/flight_1/shared.png"}},
                                        {{"id", 15848034100466641523ULL}, {"uri", "../images/flight_2/shared.png"}},
                                    })},
                    });

    lfs::io::OpfLoader loader;
    auto res = loader.load(project_file);
    ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
    const auto& cams = std::get<lfs::io::LoadedScene>(res->data).cameras;
    ASSERT_EQ(cams.size(), 2u);
    EXPECT_TRUE(cams[0]->has_image());
    EXPECT_EQ(cams[0]->image_name(), "flight_1/shared.png");
    EXPECT_EQ(cams[0]->camera_width(), 640);
    EXPECT_EQ(cams[0]->camera_height(), 480);
    EXPECT_FALSE(cams[1]->has_image());
    EXPECT_EQ(cams[1]->camera_width(), 640); // cached from sensor's available image
}

TEST_F(OpfLoaderTest, ValidateOnlySidecarsAndEmbeddableContainment) {
    const fs::path root = temp_dir_ / "validate_and_masks" / "proj";
    const fs::path project_file = build_synthetic_opf_project(root);
    write_test_png(root / "masks" / "cam0.png", 640, 480, 1);

    lfs::io::OpfLoader loader;

    // validate_only skips heavy loading while validating manifest & georeference.
    {
        lfs::io::LoadOptions opts;
        opts.validate_only = true;
        auto res = loader.load(project_file, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& scene = std::get<lfs::io::LoadedScene>(res->data);
        EXPECT_TRUE(scene.cameras.empty());
        EXPECT_EQ(scene.point_cloud, nullptr);
        ASSERT_TRUE(res->georeference.has_value());
    }

    // Opt-in mask discovery resolves matching mask.
    {
        lfs::io::LoadOptions opts;
        opts.load_masks = true;
        auto res = loader.load(project_file, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& cams = std::get<lfs::io::LoadedScene>(res->data).cameras;
        EXPECT_FALSE(cams[0]->mask_path().empty());
        EXPECT_TRUE(cams[1]->mask_path().empty());
    }

    // Embeddable collection includes in-root files and excludes out-of-root images (no ".." traversal).
    {
        const fs::path external_img = root.parent_path() / "external_img.png";
        write_test_png(external_img, 640, 480);
        write_json_file(root / "opf_files" / "camera_list.json",
                        {
                            {"format", "application/opf-camera-list+json"},
                            {"version", "1.2"},
                            {"cameras", json::array({
                                            {{"id", 16271110201831410558ULL}, {"uri", "../images/cam0.png"}},
                                            {{"id", 15848034100466641523ULL}, {"uri", "../../external_img.png"}},
                                        })},
                        });
        const auto files = lfs::io::collect_opf_embeddable_files(root);
        EXPECT_GE(files.size(), 8u);
        for (const auto& [file_path, kind] : files) {
            const auto rel = file_path.lexically_relative(root);
            EXPECT_FALSE(rel.empty()) << file_path.string();
            EXPECT_NE(*rel.begin(), "..") << file_path.string();
        }
    }

    // Mismatched mask dimensions fail with MASK_SIZE_MISMATCH when load_masks is enabled.
    {
        write_test_png(root / "masks" / "cam0.png", 320, 240, 1);
        lfs::io::LoadOptions opts;
        opts.load_masks = true;
        auto res = loader.load(project_file, opts);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::MASK_SIZE_MISMATCH);
    }
}

TEST_F(OpfLoaderTest, BareRelativeProjectPathWorksForLoadDetectAndEmbed) {
    const fs::path root = temp_dir_ / "bare_relative";
    build_synthetic_opf_project(root);
    write_test_png(root / "masks" / "cam0.png", 640, 480, 1);

    ScopedCurrentPath cwd(root);
    EXPECT_EQ(lfs::io::Loader::getDatasetType("project.opf"), lfs::io::DatasetType::OPF);
    const auto info = lfs::io::detect_dataset_info("project.opf");
    EXPECT_EQ(info.base_path, fs::path("."));
    EXPECT_EQ(info.image_count, 2);
    EXPECT_TRUE(info.has_masks);

    auto loader = lfs::io::Loader::create();
    lfs::io::LoadOptions opts;
    opts.load_masks = true;
    auto loaded = loader->load("project.opf", opts);
    ASSERT_TRUE(loaded.has_value()) << (loaded ? "" : loaded.error().format());
    const auto& cams = std::get<lfs::io::LoadedScene>(loaded->data).cameras;
    ASSERT_EQ(cams.size(), 2u);
    EXPECT_FALSE(cams[0]->mask_path().empty());

    const auto embeddable = lfs::io::collect_opf_embeddable_files("project.opf");
    EXPECT_GE(embeddable.size(), 8u);
    for (const auto& [file_path, kind] : embeddable) {
        const auto rel = file_path.lexically_relative(".");
        EXPECT_FALSE(rel.empty()) << file_path.string();
        EXPECT_NE(*rel.begin(), "..") << file_path.string();
    }
}

TEST_F(OpfLoaderTest, FileUriDecodingImagesOverrideAndRelocatedFallback) {
    const fs::path root = temp_dir_ / "uri_and_override";
    SyntheticOpfConfig cfg;
    cfg.create_images = false;
    const fs::path project_file = build_synthetic_opf_project(root, cfg);

    // 1. file:/// with percent-encoded space & #fragment, plus file://localhost/.
    const fs::path spaced_dir = root / "flight folder";
    write_test_png(spaced_dir / "cam 0.png", 640, 480);
    write_test_png(root / "images" / "cam1.png", 640, 480);

    auto encode_spaces = [](std::string s) {
        std::string out;
        for (const char ch : s) {
            if (ch == ' ')
                out += "%20";
            else
                out.push_back(ch);
        }
        return out;
    };
    const std::string uri0 = "FILE://" + encode_spaces((spaced_dir / "cam 0.png").generic_string()) + "#frame0";
    const std::string uri1 = "file://localhost" + (root / "images" / "cam1.png").generic_string();
    write_json_file(root / "opf_files" / "camera_list.json",
                    {
                        {"format", "application/opf-camera-list+json"},
                        {"version", "1.2"},
                        {"cameras", json::array({
                                        {{"id", 16271110201831410558ULL}, {"uri", uri0}},
                                        {{"id", 15848034100466641523ULL}, {"uri", uri1}},
                                    })},
                    });

    lfs::io::OpfLoader loader;
    {
        auto res = loader.load(project_file);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& cams = std::get<lfs::io::LoadedScene>(res->data).cameras;
        ASSERT_EQ(cams.size(), 2u);
        EXPECT_TRUE(cams[0]->has_image());
        EXPECT_TRUE(cams[1]->has_image());
    }

    // 2. --images override remaps BOTH absolute file:// URIs and non-images/ subfolders.
    write_test_png(root / "images_2" / "cam 0.png", 640, 480);
    write_test_png(root / "images_2" / "cam1.png", 640, 480);
    {
        lfs::io::LoadOptions opts;
        opts.images_folder = "images_2";
        auto res = loader.load(project_file, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& cams = std::get<lfs::io::LoadedScene>(res->data).cameras;
        ASSERT_EQ(cams.size(), 2u);
        EXPECT_EQ(cams[0]->image_path().parent_path().filename(), "images_2");
        EXPECT_EQ(cams[1]->image_path().parent_path().filename(), "images_2");
    }

    // 3. Relocated dataset: unreachable absolute URI falls back to root/images/.
    write_test_png(root / "images" / "relocated_cam0.png", 640, 480);
    write_json_file(root / "opf_files" / "camera_list.json",
                    {
                        {"format", "application/opf-camera-list+json"},
                        {"version", "1.2"},
                        {"cameras", json::array({
                                        {{"id", 16271110201831410558ULL}, {"uri", "file:///nonexistent_host_dir/sub/relocated_cam0.png"}},
                                        {{"id", 15848034100466641523ULL}, {"uri", "../images/cam1.png"}},
                                    })},
                    });
    {
        auto res = loader.load(project_file);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& cams = std::get<lfs::io::LoadedScene>(res->data).cameras;
        ASSERT_EQ(cams.size(), 2u);
        EXPECT_TRUE(cams[0]->has_image());
        EXPECT_EQ(cams[0]->image_path().filename(), "relocated_cam0.png");
    }
}

TEST_F(OpfLoaderTest, GltfFloatColorEmptySceneCycleAndDiamondDagHardening) {
    const fs::path root = temp_dir_ / "gltf_graph_hardening";
    const fs::path project_file = build_synthetic_opf_project(root);
    const fs::path sparse_dir = root / "point_clouds" / "sparse";
    lfs::io::OpfLoader loader;

    // 1. FLOAT VEC3 COLOR_0 + single vertex.
    {
        struct FloatVert {
            float x, y, z, r, g, b;
        };
        const FloatVert v{1.0f, 2.0f, 3.0f, 0.5f, 1.0f, 0.0f};
        std::vector<std::uint8_t> buf(sizeof(FloatVert));
        std::memcpy(buf.data(), &v, sizeof(FloatVert));
        write_binary_file(sparse_dir / "float_col.glbin", buf);

        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"scene", 0},
                                                     {"scenes", json::array({{{"nodes", json::array({0})}}})},
                                                     {"nodes", json::array({{{"mesh", 0}}})},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}, {"COLOR_0", 1}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "float_col.glbin"}, {"byteLength", buf.size()}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", buf.size()}, {"byteStride", 24}}})},
                                                     {"accessors", json::array({
                                                                       {{"bufferView", 0}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}},
                                                                       {{"bufferView", 0}, {"byteOffset", 12}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}},
                                                                   })},
                                                 });
        auto res = loader.load(project_file);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& pc = std::get<lfs::io::LoadedScene>(res->data).point_cloud;
        ASSERT_EQ(pc->size(), 1);
        const auto colors = pc->colors.cpu().contiguous();
        EXPECT_EQ(colors.ptr<std::uint8_t>()[0], 128);
        EXPECT_EQ(colors.ptr<std::uint8_t>()[1], 255);
        EXPECT_EQ(colors.ptr<std::uint8_t>()[2], 0);
    }

    // 2. Explicitly empty default scene yields 0 points (does not fall back to orphan nodes).
    {
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"scene", 0},
                                                     {"scenes", json::array({{{"nodes", json::array()}}})},
                                                     {"nodes", json::array({{{"mesh", 0}}})},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "float_col.glbin"}, {"byteLength", 24}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 12}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}}})},
                                                 });
        auto res = loader.load(project_file);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        EXPECT_EQ(std::get<lfs::io::LoadedScene>(res->data).point_cloud->size(), 0);
    }

    // 3. Cyclic no-scene node graph rejected with INVALID_DATASET.
    {
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"nodes", json::array({
                                                                   {{"mesh", 0}, {"children", json::array({1})}},
                                                                   {{"children", json::array({0})}},
                                                               })},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "float_col.glbin"}, {"byteLength", 24}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 12}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}}})},
                                                 });
        auto res = loader.load(project_file);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }

    // 4. Diamond DAG (shared child node) violates glTF tree forest and is rejected cleanly.
    {
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"scene", 0},
                                                     {"scenes", json::array({{{"nodes", json::array({0})}}})},
                                                     {"nodes", json::array({
                                                                   {{"children", json::array({1, 2})}},
                                                                   {{"children", json::array({3})}},
                                                                   {{"children", json::array({3})}},
                                                                   {{"mesh", 0}},
                                                               })},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "float_col.glbin"}, {"byteLength", 24}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 12}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}}})},
                                                 });
        auto res = loader.load(project_file);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }
}

TEST_F(OpfLoaderTest, DeterministicDualMarkerPriorityAndAppleDoubleIgnored) {
    // 1. macOS AppleDouble ._project.opf is ignored during directory OPF discovery.
    {
        const fs::path dir = temp_dir_ / "apple_double";
        const fs::path real_opf = build_synthetic_opf_project(dir);
        write_text_file(dir / "._project.opf", "macOS resource fork");
        const auto found = lfs::io::find_opf_project_file(dir);
        ASSERT_TRUE(found.found());
        EXPECT_EQ(found.path.filename(), real_opf.filename());
    }

    // 2. Dual-marker directory (transforms.json + project.opf) dispatches identically to getDatasetType (Transforms > OPF),
    //    while passing project.opf directly loads OPF.
    {
        const fs::path dir = temp_dir_ / "dual_marker";
        const fs::path opf_file = build_synthetic_opf_project(dir);
        write_json_file(dir / "transforms.json", {
                                                     {"fl_x", 500.0},
                                                     {"fl_y", 500.0},
                                                     {"cx", 320.0},
                                                     {"cy", 240.0},
                                                     {"w", 640},
                                                     {"h", 480},
                                                     {"frames", json::array({{
                                                                    {"file_path", "images/cam0.png"},
                                                                    {"transform_matrix", json::array({
                                                                                             json::array({1, 0, 0, 0}),
                                                                                             json::array({0, 1, 0, 0}),
                                                                                             json::array({0, 0, 1, 2}),
                                                                                             json::array({0, 0, 0, 1}),
                                                                                         })},
                                                                }})},
                                                 });
        EXPECT_EQ(lfs::io::Loader::getDatasetType(dir), lfs::io::DatasetType::Transforms);
        auto loader = lfs::io::Loader::create();
        auto dir_res = loader->load(dir);
        ASSERT_TRUE(dir_res.has_value()) << (dir_res ? "" : dir_res.error().format());
        EXPECT_EQ(dir_res->loader_used, "Blender/NeRF");

        auto file_res = loader->load(opf_file);
        ASSERT_TRUE(file_res.has_value()) << (file_res ? "" : file_res.error().format());
        EXPECT_EQ(file_res->loader_used, "OPF");
    }
}

TEST_F(OpfLoaderTest, LichtProjectReferenceEmbedAndPreviewWithOpfFilePath) {
    const fs::path dir = temp_dir_ / "licht_opf_multi";
    const fs::path opf_file = build_synthetic_opf_project(dir);
    // Add a second dummy .opf so embedding MUST honor the explicit manifest in parameters.dataset.data_path.
    write_text_file(dir / "other.opf", "{}");
    write_test_png(dir / "masks" / "cam0.png", 640, 480, 1);

    // first_dataset_image resolves .opf file path to its parent directory.
    {
        lfs::core::param::DatasetConfig ds_cfg;
        ds_cfg.data_path = opf_file;
        const auto preview_img = lfs::io::project::first_dataset_image(ds_cfg);
        ASSERT_TRUE(preview_img.has_value());
        EXPECT_TRUE(fs::is_regular_file(*preview_img));
    }

    // write_training_project accepts a .opf file path, normalizes REFS to the folder, and embeds OPF assets.
    const fs::path licht_path = temp_dir_ / "opf_training.licht";
    auto default_doc = lfs::io::project::ProjectDocument::create(lfs::core::generate_uuid_v4());
    ASSERT_TRUE(default_doc.has_value());
    auto default_snap = default_doc->parameters().snapshot();
    ASSERT_TRUE(default_snap.has_value());
    auto snapshot = *default_snap;
    snapshot.dataset.data_path = opf_file;
    auto written = lfs::io::project::write_training_project(licht_path, snapshot, opf_file);
    ASSERT_TRUE(written.has_value()) << (written ? "" : lfs::format_for_developer(written.error()));
    EXPECT_GE(written->images_embedded, 2u);
    EXPECT_GE(written->masks_embedded, 1u);
    EXPECT_GE(written->sparse_embedded, 2u); // pcl.gltf + pcl.glbin

    // set_dataset_reference with the .opf file path is idempotent (no spurious FailedPrecondition).
    auto same_ref = lfs::io::project::set_dataset_reference(licht_path, opf_file, false);
    ASSERT_TRUE(same_ref.has_value()) << (same_ref ? "" : lfs::format_for_developer(same_ref.error()));
    EXPECT_FALSE(same_ref->content_replaced);

    // Legacy .licht with a file REFS["dataset"] upgrades cleanly via set_dataset_reference(..., false).
    const fs::path legacy_licht = temp_dir_ / "opf_legacy_ref.licht";
    {
        auto doc = lfs::io::project::ProjectDocument::create(lfs::core::generate_uuid_v4());
        ASSERT_TRUE(doc.has_value());
        auto ref_uuid = lfs::io::project::upsert_path_reference(
            doc->edit_references(), legacy_licht.parent_path(), opf_file, "dataset", "dataset");
        ASSERT_TRUE(ref_uuid.has_value());
        ASSERT_TRUE(doc->edit_project().set_dataset_reference(*ref_uuid).has_value());
        auto legacy_snap = *default_snap;
        legacy_snap.dataset.data_path = opf_file;
        ASSERT_TRUE(doc->edit_parameters().set_snapshot(legacy_snap).has_value());
        lfs::io::project::ProjectDocumentSaveOptions opts;
        opts.regenerate_dataset_preview = false;
        ASSERT_TRUE(doc->save(legacy_licht, opts).has_value());
    }
    auto upgraded = lfs::io::project::set_dataset_reference(legacy_licht, dir, false);
    ASSERT_TRUE(upgraded.has_value()) << (upgraded ? "" : lfs::format_for_developer(upgraded.error()));
    EXPECT_FALSE(upgraded->content_replaced);

    auto embedded_legacy = lfs::io::project::embed_dataset_file(legacy_licht);
    ASSERT_TRUE(embedded_legacy.has_value()) << (embedded_legacy ? "" : lfs::format_for_developer(embedded_legacy.error()));
    EXPECT_GE(embedded_legacy->sparse_embedded, 2u);
}

TEST_F(OpfLoaderTest, CrossOsFileUrisWindowsTraversalNoneDistortionAndDeepGltfStack) {
    lfs::io::OpfLoader loader;

    // 1. Root-relative & Windows-drive manifest URIs rejected as traversal on all platforms.
    for (const std::string_view bad_uri : {"/Windows/win.ini", "file:///Windows/win.ini", "C:/Windows/win.ini"}) {
        const fs::path bad_dir = temp_dir_ / "win_trav";
        write_json_file(bad_dir / "project.opf", {
                                                     {"format", "application/opf-project+json"},
                                                     {"items", json::array({{
                                                                   {"id", "cl"},
                                                                   {"type", "camera_list"},
                                                                   {"resources", json::array({{
                                                                                     {"format", "application/opf-camera-list+json"},
                                                                                     {"uri", std::string(bad_uri)},
                                                                                 }})},
                                                               }})},
                                                 });
        auto res = loader.load(bad_dir / "project.opf");
        ASSERT_FALSE(res.has_value()) << "Expected rejection for " << bad_uri;
        EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }

    // 2. Cross-OS Windows file:///C:/... with ?query & #fragment + unnormalized a/../../images/ URI.
    {
        const fs::path root = temp_dir_ / "cross_os_uri";
        const fs::path project_file = build_synthetic_opf_project(root);
        write_test_png(root / "images_2" / "cam0.png", 640, 480);
        write_test_png(root / "images_2" / "cam1.png", 640, 480);
        write_json_file(root / "opf_files" / "camera_list.json",
                        {
                            {"format", "application/opf-camera-list+json"},
                            {"version", "1.2"},
                            {"cameras", json::array({
                                            {{"id", 16271110201831410558ULL},
                                             {"uri", "file:///C:/Users/Photographer/Photos/cam0.png?rev=2#top"}},
                                            {{"id", 15848034100466641523ULL},
                                             {"uri", "a/../../images/cam1.png"}},
                                        })},
                        });
        // Default relocated fallback finds cam0.png in root/images/.
        {
            auto res = loader.load(project_file);
            ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
            const auto& cams = std::get<lfs::io::LoadedScene>(res->data).cameras;
            ASSERT_EQ(cams.size(), 2u);
            EXPECT_TRUE(cams[0]->has_image());
            EXPECT_EQ(cams[0]->image_path().filename(), "cam0.png");
            EXPECT_TRUE(cams[1]->has_image());
        }
        // --images override resolves both inside images_2/ without escaping.
        {
            lfs::io::LoadOptions opts;
            opts.images_folder = "images_2";
            auto res = loader.load(project_file, opts);
            ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
            const auto& cams = std::get<lfs::io::LoadedScene>(res->data).cameras;
            ASSERT_EQ(cams.size(), 2u);
            EXPECT_EQ(cams[0]->image_path().parent_path().filename(), "images_2");
            EXPECT_EQ(cams[1]->image_path().parent_path().filename(), "images_2");
        }
    }

    // 3. distortion_type == "none" ignores radial/tangential distortion arrays.
    {
        SyntheticOpfConfig cfg;
        cfg.distortion_type = "none";
        const fs::path project_file = build_synthetic_opf_project(temp_dir_ / "none_dist", cfg);
        auto res = loader.load(project_file);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error().format());
        const auto& cam = std::get<lfs::io::LoadedScene>(res->data).cameras[0];
        EXPECT_FALSE(cam->has_distortion());
        EXPECT_FALSE(cam->is_undistort_precomputed());
        EXPECT_FALSE(cam->is_undistort_prepared());
    }

    // 4. Deep glTF linear chain (1500 nodes) walks iteratively without stack overflow,
    //    and overflowing quaternion norm is rejected cleanly.
    {
        const fs::path root = temp_dir_ / "gltf_deep_and_quat";
        const fs::path project_file = build_synthetic_opf_project(root);
        const fs::path sparse_dir = root / "point_clouds" / "sparse";

        const std::array<float, 3> pt{1.0f, 2.0f, 3.0f};
        std::vector<std::uint8_t> buf(sizeof(pt));
        std::memcpy(buf.data(), pt.data(), sizeof(pt));
        write_binary_file(sparse_dir / "one.glbin", buf);

        constexpr size_t DEPTH = 1500;
        json nodes = json::array();
        for (size_t i = 0; i < DEPTH; ++i) {
            json node = json::object();
            if (i + 1 < DEPTH) {
                node["children"] = json::array({i + 1});
            } else {
                node["mesh"] = 0;
            }
            nodes.push_back(std::move(node));
        }
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"scene", 0},
                                                     {"scenes", json::array({{{"nodes", json::array({0})}}})},
                                                     {"nodes", std::move(nodes)},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "one.glbin"}, {"byteLength", buf.size()}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", buf.size()}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}}})},
                                                 });
        auto deep_res = loader.load(project_file);
        ASSERT_TRUE(deep_res.has_value()) << (deep_res ? "" : deep_res.error().format());
        EXPECT_EQ(std::get<lfs::io::LoadedScene>(deep_res->data).point_cloud->size(), 1);

        // Overflowing quaternion components (> 1e154) must be rejected cleanly.
        write_json_file(sparse_dir / "pcl.gltf", {
                                                     {"asset", {{"version", "2.0"}}},
                                                     {"scene", 0},
                                                     {"scenes", json::array({{{"nodes", json::array({0})}}})},
                                                     {"nodes", json::array({{{"mesh", 0}, {"rotation", json::array({1e200, 0.0, 0.0, 0.0})}}})},
                                                     {"meshes", json::array({{{"primitives", json::array({{{"mode", 0}, {"attributes", {{"POSITION", 0}}}}})}}})},
                                                     {"buffers", json::array({{{"uri", "one.glbin"}, {"byteLength", buf.size()}}})},
                                                     {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", buf.size()}}})},
                                                     {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 1}, {"type", "VEC3"}}})},
                                                 });
        auto quat_res = loader.load(project_file);
        ASSERT_FALSE(quat_res.has_value());
        EXPECT_EQ(quat_res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    }
}

TEST_F(OpfLoaderTest, LichtEmbeddingAnchorsBareRelativeAndExcludesDualMarkersAndFullRes) {
    const fs::path dir = temp_dir_ / "licht_dual_and_rel";
    const fs::path opf_file = build_synthetic_opf_project(dir);
    write_test_png(dir / "images_2" / "cam0.png", 320, 240);
    write_test_png(dir / "images_2" / "cam1.png", 320, 240);
    // Add competing Transforms and COLMAP markers in the same folder.
    write_json_file(dir / "transforms.json", {{"frames", json::array()}});
    write_text_file(dir / "sparse" / "0" / "cameras.bin", "dummy");

    auto default_doc = lfs::io::project::ProjectDocument::create(lfs::core::generate_uuid_v4());
    ASSERT_TRUE(default_doc.has_value());
    auto default_snap = default_doc->parameters().snapshot();
    ASSERT_TRUE(default_snap.has_value());

    // 1. Bare-relative "project.opf" + configured images_2 embeds cleanly without dual-marker pollution or full-res images/.
    const fs::path licht_path = temp_dir_ / "bare_rel_embed.licht";
    {
        ScopedCurrentPath cwd(dir);
        auto snap = *default_snap;
        snap.dataset.data_path = "project.opf";
        snap.dataset.images = "images_2";
        auto written = lfs::io::project::write_training_project(licht_path, snap, "project.opf");
        ASSERT_TRUE(written.has_value()) << (written ? "" : lfs::format_for_developer(written.error()));
        EXPECT_EQ(written->images_embedded, 2u);
    }

    auto opened = lfs::io::project::ProjectDocument::open(licht_path);
    ASSERT_TRUE(opened.has_value());
    auto manifest = opened->parameters().embedded_dataset();
    ASSERT_TRUE(manifest.has_value() && manifest->has_value());
    bool has_opf = false;
    bool has_images_2 = false;
    for (const auto& entry : (**manifest).entries) {
        EXPECT_FALSE(entry.rel_path.empty());
        EXPECT_NE(entry.rel_path, "transforms.json");
        EXPECT_EQ(entry.rel_path.find("sparse/0/"), std::string::npos);
        EXPECT_EQ(entry.rel_path.find("images/"), std::string::npos) << "Full-res images/ leaked: " << entry.rel_path;
        if (entry.rel_path == "project.opf")
            has_opf = true;
        if (entry.rel_path.starts_with("images_2/"))
            has_images_2 = true;
    }
    EXPECT_TRUE(has_opf);
    EXPECT_TRUE(has_images_2);
    (void)opf_file;
}
