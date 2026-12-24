/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/parameters.hpp"
#include "io/camera_mask_resolver.hpp"
#include "licht_test_support.hpp"
#include "training/training_setup.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {
    using lfs::core::Camera;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::core::param::CameraMaskSpec;
    using Specs = std::vector<CameraMaskSpec>;

    constexpr int WIDTH = 64;
    constexpr int HEIGHT = 48;

    class CameraMaskDataset : public ::testing::Test {
    protected:
        void writeImage(const std::filesystem::path& path, const int channels, const int width = WIDTH,
                        const int height = HEIGHT) {
            std::filesystem::create_directories(path.parent_path());
            const std::vector<std::uint8_t> pixels(static_cast<size_t>(width) * height * channels, 255);
            ASSERT_TRUE(lfs::core::save_png(path, pixels.data(), width, height, channels, 8, 0));
        }

        std::filesystem::path writeMask(const std::string& name, const int width = WIDTH) {
            const auto path = root / "camera_masks" / name;
            writeImage(path, 1, width);
            return path;
        }

        void writeManifest(const std::string& text) {
            std::filesystem::create_directories(root / "camera_masks");
            std::ofstream(root / "camera_masks" / "camera_masks.json", std::ios::binary) << text;
        }

        lfs::io::CameraMaskLayoutEntry writeEntry(const std::string& name, const int camera_id) {
            const auto path = root / "images" / name;
            writeImage(path, 3);
            return {.lookup_name = name, .camera_id = camera_id, .image_path = path};
        }

        std::shared_ptr<Camera> writeCamera(const std::string& name, const int camera_id) {
            const auto path = root / "images" / name;
            writeImage(path, 3);
            return std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 50.f, 50.f, WIDTH / 2.f, HEIGHT / 2.f,
                Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE, name, path, std::filesystem::path{},
                WIDTH, HEIGHT, next_uid_++, camera_id);
        }

        lfs::io::Result<size_t> syncStrictly(const std::vector<std::shared_ptr<Camera>>& cameras, const Specs& masks) {
            return lfs::io::sync_camera_masks_on_cameras(cameras, masks, root, root / "images",
                                                         /*check_dimensions=*/true, /*tolerate_invalid_specs=*/false);
        }

        size_t prune(Specs& masks, const std::vector<std::shared_ptr<Camera>>& cameras) {
            return lfs::io::prune_orphaned_camera_masks(masks, cameras, root, root / "images");
        }

        // A two-lens COLMAP text model as Capture exports it, with lens<N>.png masks.
        void writeColmapDataset() {
            const auto sparse = root / "sparse" / "0";
            std::filesystem::create_directories(sparse);
            std::ofstream(sparse / "cameras.txt") << "1 PINHOLE 64 48 50 50 32 24\n2 PINHOLE 64 48 50 50 32 24\n";
            std::ofstream(sparse / "images.txt") << "1 1 0 0 0 0 0 0 1 rig_0_lens1.png\n\n"
                                                    "2 1 0 0 0 0 0 0 2 rig_0_lens2.png\n\n";
            std::ofstream(sparse / "points3D.txt") << "1 0 0 1 255 255 255 0.1\n";
            writeEntry("rig_0_lens1.png", 1);
            writeEntry("rig_0_lens2.png", 2);
            writeMask("lens1.png");
            writeMask("lens2.png");
        }

        lfs::test::licht::TemporaryDirectory temp{"camera-mask-dataset"};
        const std::filesystem::path root = temp.path / "dataset";

    private:
        int next_uid_ = 0;
    };

    TEST_F(CameraMaskDataset, PruningFollowsRemovedCameraIds) {
        const auto first = writeCamera("rig_0_lens1.png", 1);
        const auto second = writeCamera("rig_0_lens2.png", 2);
        const CameraMaskSpec first_mask{.camera = "1", .file = writeMask("lens1.png")};
        const CameraMaskSpec second_mask{.camera = "2", .file = writeMask("lens2.png")};
        const CameraMaskSpec global{.camera = "", .file = writeMask("global.png")};
        Specs masks{first_mask, second_mask, global};
        EXPECT_EQ(prune(masks, {first, second}), 0u);
        EXPECT_EQ(masks, (Specs{first_mask, second_mask, global}));
        ASSERT_TRUE(syncStrictly({first, second}, masks));

        // Without pruning, the mask of the deleted camera blocks every later mask edit.
        const auto rejected = syncStrictly({first}, masks);
        ASSERT_FALSE(rejected);
        EXPECT_EQ(rejected.error().code, lfs::io::ErrorCode::INVALID_DATASET);

        EXPECT_EQ(prune(masks, {first}), 1u);
        EXPECT_EQ(masks, (Specs{first_mask, global}));
        const auto synced = syncStrictly({first}, masks);
        ASSERT_TRUE(synced) << synced.error().format();
        EXPECT_EQ(*synced, 1u);
        EXPECT_EQ(first->extra_mask_paths(),
                  (std::vector<std::filesystem::path>{first_mask.file, global.file}));
    }

    TEST_F(CameraMaskDataset, PruningFollowsRemovedCameraFolders) {
        // Folder datasets name cameras by folder, even where a camera id reads the same.
        const auto front_a = writeCamera("front/0001.png", 1);
        const auto front_b = writeCamera("front/0002.png", 1);
        const auto back = writeCamera("back/0001.png", 2);
        const CameraMaskSpec front_mask{.camera = "front", .file = writeMask("front.png")};
        const CameraMaskSpec back_mask{.camera = "back", .file = writeMask("back.png")};
        const CameraMaskSpec global{.camera = "", .file = writeMask("global.png")};
        Specs masks{back_mask, front_mask, global};

        EXPECT_EQ(prune(masks, {front_b, back}), 0u) << "front still has an image";
        EXPECT_EQ(prune(masks, {front_a, front_b}), 1u);
        EXPECT_EQ(masks, (Specs{front_mask, global}));
        const auto synced = syncStrictly({front_a, front_b}, masks);
        ASSERT_TRUE(synced) << synced.error().format();
        EXPECT_EQ(*synced, 2u);
    }

    TEST_F(CameraMaskDataset, PruningWithoutCamerasDropsEveryMask) {
        Specs masks{{.camera = "1", .file = root / "a.png"}, {.camera = "", .file = root / "b.png"}};
        EXPECT_EQ(prune(masks, {}), 2u);
        EXPECT_TRUE(masks.empty());
        EXPECT_EQ(prune(masks, {}), 0u);
    }

    TEST_F(CameraMaskDataset, WrittenManifestIsDiscovered) {
        const std::vector entries{writeEntry("a.png", 1), writeEntry("b.png", 2)};
        const Specs written{{.camera = "1", .file = writeMask("lens2.png")},
                            {.camera = "2", .file = writeMask("lens1.png")}};
        const auto saved = lfs::io::write_camera_masks_manifest(root / "camera_masks", written);
        ASSERT_TRUE(saved) << saved.error().format();
        // Taken from the list, not from the file names.
        EXPECT_EQ(lfs::io::discover_dataset_camera_masks(root, entries), written);
    }

    TEST_F(CameraMaskDataset, ManifestEntriesThatDoNotFitAreLeftOut) {
        const std::vector entries{writeEntry("a.png", 1), writeEntry("b.png", 2)};
        const auto good = writeMask("good.png");
        writeMask("wide.png", WIDTH * 2);
        writeImage(root / "outside.png", 1);
        writeManifest(R"([
            {"camera": "1", "file": "good.png"},
            {"camera": "2", "file": "wide.png"},
            {"camera": "3", "file": "good.png"},
            {"camera": "2", "file": "missing.png"},
            {"camera": "2", "file": "../outside.png"},
            {"camera": 2, "file": "good.png"},
            "good.png"
        ])");
        EXPECT_EQ(lfs::io::discover_dataset_camera_masks(root, entries), (Specs{{.camera = "1", .file = good}}));

        // An empty list says there are no masks; the file names are not consulted.
        writeMask("lens1.png");
        writeManifest("[]");
        EXPECT_TRUE(lfs::io::discover_dataset_camera_masks(root, entries).empty());
    }

    TEST_F(CameraMaskDataset, ExportsWithoutAManifestAreMatchedByFileName) {
        const auto lens1 = writeMask("lens1.png");
        const auto lens2 = writeMask("lens2.png");
        const auto camera3 = writeMask("camera_3.png");
        writeMask("notes.png");
        const std::vector entries{writeEntry("a.png", 1), writeEntry("b.png", 2), writeEntry("c.png", 3)};
        const Specs expected{{.camera = "1", .file = lens1}, {.camera = "2", .file = lens2}, {.camera = "3", .file = camera3}};
        EXPECT_EQ(lfs::io::discover_dataset_camera_masks(root, entries), expected);

        writeManifest("not json");
        EXPECT_EQ(lfs::io::discover_dataset_camera_masks(root, entries), expected);
    }

    TEST_F(CameraMaskDataset, LensMasksFollowTheLensInTheImageNames) {
        // The first exported frame came from lens 2, so COLMAP camera 1 is lens 2.
        const auto lens1 = writeMask("lens1.png");
        const auto lens2 = writeMask("lens2.png");
        const std::vector entries{writeEntry("rig_0_lens2.png", 1), writeEntry("rig_1_lens1.png", 2)};
        EXPECT_EQ(lfs::io::discover_dataset_camera_masks(root, entries),
                  (Specs{{.camera = "1", .file = lens2}, {.camera = "2", .file = lens1}}));
    }

    TEST_F(CameraMaskDataset, OneCameraGetsOneMaskForAllImages) {
        const std::vector entries{writeEntry("a.png", 4), writeEntry("b.png", 4)};
        const auto lens1 = writeMask("lens1.png");
        EXPECT_EQ(lfs::io::discover_dataset_camera_masks(root, entries), (Specs{{.camera = "", .file = lens1}}));
    }

    TEST_F(CameraMaskDataset, MasksOfAnotherSizeAreRejected) {
        const std::vector entries{writeEntry("a.png", 1), writeEntry("b.png", 2)};
        writeMask("lens1.png", WIDTH * 2);
        const auto lens2 = writeMask("lens2.png");
        EXPECT_EQ(lfs::io::discover_dataset_camera_masks(root, entries), (Specs{{.camera = "2", .file = lens2}}));
    }

    TEST_F(CameraMaskDataset, DatasetWithoutMaskFolderHasNoMasks) {
        const std::vector entries{writeEntry("a.png", 1)};
        EXPECT_TRUE(lfs::io::discover_dataset_camera_masks(root, entries).empty());
    }

    TEST_F(CameraMaskDataset, OpeningADatasetFindsMasksUnlessTheyWereChosen) {
        using lfs::core::param::ExplicitTrainingOverrides;
        using lfs::core::param::MaskMode;
        writeColmapDataset();
        lfs::core::param::TrainingParameters params;
        params.dataset.data_path = root;
        const Specs expected{{.camera = "1", .file = root / "camera_masks" / "lens1.png"},
                             {.camera = "2", .file = root / "camera_masks" / "lens2.png"}};
        const auto discover = [&](const ExplicitTrainingOverrides& overrides = {}) {
            return lfs::training::discoverCameraMasks(params, overrides);
        };
        ASSERT_EQ(discover(), expected);

        // They load like --camera-mask.
        auto masked = params;
        masked.dataset.camera_masks = expected;
        const auto valid = lfs::training::validateDatasetPath(masked);
        EXPECT_TRUE(valid) << valid.error();

        {
            SCOPED_TRACE("--camera-mask=none");
            ExplicitTrainingOverrides overrides;
            overrides.dataset_json = R"({"camera_masks":[]})";
            EXPECT_TRUE(discover(overrides).empty());
        }
        {
            SCOPED_TRACE("--mask-mode none");
            ExplicitTrainingOverrides overrides;
            overrides.optimization_json = R"({"mask_mode":"none"})";
            params.optimization.mask_mode = MaskMode::None;
            EXPECT_TRUE(discover(overrides).empty());
            params.optimization.mask_mode = MaskMode::Segment;
            EXPECT_EQ(discover(overrides), expected);
            params.optimization.mask_mode = MaskMode::None;
        }
        {
            SCOPED_TRACE("masks already set");
            params.dataset.camera_masks = {expected.front()};
            EXPECT_TRUE(discover().empty());
            params.dataset.camera_masks.clear();
        }
        {
            SCOPED_TRACE("project");
            params.dataset_project = temp.path / "saved.licht";
            EXPECT_TRUE(discover().empty());
            params.dataset_project.reset();
        }
        EXPECT_EQ(discover(), expected);
    }
} // namespace
