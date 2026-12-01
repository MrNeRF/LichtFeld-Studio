/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "training/components/corner_wedges.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <numbers>
#include <optional>
#include <vector>

namespace {

    using lfs::core::DataType;
    using lfs::core::Tensor;
    using lfs::training::corner_wedge_weight;
    using lfs::training::find_corner_wedges;
    using lfs::training::kResampledPhotoReach;

    constexpr int kChannels = 3;
    constexpr int kHeight = 30;
    constexpr int kWidth = 40;
    constexpr float kScene = 0.4f;
    constexpr double kLeftInLimit = 0.01;
    constexpr double kSceneMaskedLimit = 0.05;

    using PixelSet = std::function<bool(int row, int column)>;

    bool cuda_available() {
        int devices = 0;
        return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
    }

    struct Photo {
        std::vector<float> values = std::vector<float>(static_cast<size_t>(kChannels) * kHeight * kWidth, kScene);

        float& at(const int channel, const int row, const int column) {
            return values[(static_cast<size_t>(channel) * kHeight + row) * kWidth + column];
        }

        void black_where(const PixelSet& black) {
            for (int row = 0; row < kHeight; ++row)
                for (int column = 0; column < kWidth; ++column)
                    if (black(row, column))
                        for (int c = 0; c < kChannels; ++c)
                            at(c, row, column) = 0.0f;
        }

        [[nodiscard]] Tensor tensor() const {
            return Tensor::from_vector(values, {size_t{kChannels}, size_t{kHeight}, size_t{kWidth}});
        }
    };

    std::vector<float> full_weight(const Photo& photo) {
        const auto wedges = find_corner_wedges(photo.tensor(), 0);
        if (!wedges)
            return std::vector<float>(static_cast<size_t>(kHeight) * kWidth, 1.0f);
        return corner_wedge_weight(*wedges, 0, 0, kWidth, kHeight).cpu().to_vector();
    }

    void expect_masked(const Photo& photo, const PixelSet& masked) {
        const auto weight = full_weight(photo);
        ASSERT_EQ(weight.size(), static_cast<size_t>(kHeight) * kWidth);
        for (int row = 0; row < kHeight; ++row)
            for (int column = 0; column < kWidth; ++column)
                EXPECT_EQ(weight[static_cast<size_t>(row) * kWidth + column], masked(row, column) ? 0.0f : 1.0f)
                    << "row " << row << " column " << column;
    }

    bool corner_triangles(const int row, const int column) {
        const int from_bottom = kHeight - 1 - row;
        const int from_right = kWidth - 1 - column;
        return row + column < 4 || row + from_right < 3 || from_bottom + column < 4 || from_bottom + from_right < 2;
    }

    bool top_left_triangle(const int row, const int column) { return row + column < 4; }

    // A straightened photo: a black top row and black side columns, and the scene's bowed top edge leaving black
    // between them that no side run reaches.
    bool bordered(const int row, const int column) {
        return row == 0 || column == 0 || column == kWidth - 1 || (row < 3 && column >= 10 && column < 14);
    }

    struct HostPhoto {
        int width = 0;
        int height = 0;
        std::vector<float> values; // [3, height, width]

        [[nodiscard]] size_t pixel(const int row, const int column) const {
            return static_cast<size_t>(row) * width + column;
        }

        [[nodiscard]] bool black(const size_t pixel) const {
            const size_t plane = static_cast<size_t>(width) * height;
            return values[pixel] == 0.0f && values[plane + pixel] == 0.0f && values[2 * plane + pixel] == 0.0f;
        }

        [[nodiscard]] Tensor tensor() const {
            return Tensor::from_vector(values, {size_t{3}, static_cast<size_t>(height), static_cast<size_t>(width)});
        }
    };

    std::optional<HostPhoto> load_real_photo(const std::filesystem::path& name) {
        const auto path = std::filesystem::path(TEST_DATA_DIR) / name;
        if (!std::filesystem::exists(path))
            return std::nullopt;
        auto [pixels, width, height, channels] = lfs::core::load_image(path);
        if (pixels == nullptr || channels < 3) {
            if (pixels)
                lfs::core::free_image(pixels);
            return std::nullopt;
        }
        HostPhoto photo{.width = width, .height = height, .values = std::vector<float>(static_cast<size_t>(3) * width * height)};
        const size_t plane = static_cast<size_t>(width) * height;
        for (size_t pixel = 0; pixel < plane; ++pixel)
            for (int c = 0; c < 3; ++c)
                photo.values[c * plane + pixel] = static_cast<float>(pixels[pixel * channels + c]) / 255.0f;
        lfs::core::free_image(pixels);
        return photo;
    }

    // The photo turned about its centre, nearest pixel, black where the turned photo leaves the frame: what
    // straightening a photo without cropping leaves.
    HostPhoto straightened(const HostPhoto& photo, const double degrees) {
        HostPhoto turned{.width = photo.width, .height = photo.height, .values = std::vector<float>(photo.values.size(), 0.0f)};
        const double angle = degrees * std::numbers::pi / 180.0;
        const double cx = (photo.width - 1) / 2.0;
        const double cy = (photo.height - 1) / 2.0;
        const size_t plane = static_cast<size_t>(photo.width) * photo.height;
        for (int row = 0; row < photo.height; ++row)
            for (int column = 0; column < photo.width; ++column) {
                const auto x = std::lround(std::cos(angle) * (column - cx) + std::sin(angle) * (row - cy) + cx);
                const auto y = std::lround(-std::sin(angle) * (column - cx) + std::cos(angle) * (row - cy) + cy);
                if (x < 0 || x >= photo.width || y < 0 || y >= photo.height)
                    continue;
                for (size_t c = 0; c < 3; ++c)
                    turned.values[c * plane + turned.pixel(row, column)] =
                        photo.values[c * plane + photo.pixel(static_cast<int>(y), static_cast<int>(x))];
            }
        return turned;
    }

    // The black pixels a 4-connected path of black pixels joins to an image corner.
    std::vector<bool> corner_components(const HostPhoto& photo) {
        std::vector<bool> reached(static_cast<size_t>(photo.width) * photo.height, false);
        std::vector<std::pair<int, int>> open;
        const auto reach = [&](const int row, const int column) {
            if (row < 0 || row >= photo.height || column < 0 || column >= photo.width)
                return;
            const size_t pixel = photo.pixel(row, column);
            if (reached[pixel] || !photo.black(pixel))
                return;
            reached[pixel] = true;
            open.emplace_back(row, column);
        };
        for (const int row : {0, photo.height - 1})
            for (const int column : {0, photo.width - 1})
                reach(row, column);
        while (!open.empty()) {
            const auto [row, column] = open.back();
            open.pop_back();
            reach(row - 1, column);
            reach(row + 1, column);
            reach(row, column - 1);
            reach(row, column + 1);
        }
        return reached;
    }

} // namespace

TEST(CornerWedges, MasksTheFourCornerWedgesExactly) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    photo.black_where(corner_triangles);
    expect_masked(photo, corner_triangles);
}

TEST(CornerWedges, PhotoWithoutBlackEdgesHasNoWedges) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    EXPECT_FALSE(find_corner_wedges(Photo{}.tensor(), 0).has_value());
}

TEST(CornerWedges, MasksTheBorderOfAStraightenedPhotoAndTheBlackItsBowedEdgeLeaves) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    photo.black_where(bordered);
    expect_masked(photo, bordered);
}

TEST(CornerWedges, KeepsABlackObjectAwayFromTheEdges) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    photo.black_where([](const int row, const int column) {
        return row >= 10 && row < 18 && column >= 12 && column < 25;
    });
    EXPECT_FALSE(find_corner_wedges(photo.tensor(), 0).has_value());
}

TEST(CornerWedges, KeepsBlackThatTouchesAnEdgeAwayFromTheCorners) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    const auto edge_shadows = [](const int row, const int column) {
        const bool sides = row >= 12 && row < 16 && (column < 3 || column >= kWidth - 2);
        const bool top_and_bottom = (row < 2 || row >= kHeight - 3) && column >= 15 && column < 22;
        return sides || top_and_bottom;
    };
    photo.black_where(edge_shadows);
    EXPECT_FALSE(find_corner_wedges(photo.tensor(), 0).has_value());

    photo.black_where(corner_triangles);
    expect_masked(photo, corner_triangles);
}

TEST(CornerWedges, StopsWhereTheSceneReachesTheEdge) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    photo.black_where(top_left_triangle);
    photo.black_where([](const int row, const int column) { return row == 5 && column < 2; });
    photo.black_where([](const int row, const int column) { return row < 2 && column == 6; });
    expect_masked(photo, top_left_triangle);
}

TEST(CornerWedges, MasksLetterboxAndPillarboxBars) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo letterbox;
    const auto bars = [](const int row, int) { return row == 0 || row == kHeight - 1; };
    letterbox.black_where(bars);
    expect_masked(letterbox, bars);

    Photo pillarbox;
    const auto pillars = [](int, const int column) { return column == 0 || column >= kWidth - 2; };
    pillarbox.black_where(pillars);
    expect_masked(pillarbox, pillars);
}

TEST(CornerWedges, KeepsNearBlackAndBlackInSomeChannelsOnly) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo near_black;
    near_black.black_where(corner_triangles);
    near_black.at(0, 0, 0) = 1.0f / 255.0f;
    expect_masked(near_black, [](const int row, const int column) {
        return corner_triangles(row, column) && !top_left_triangle(row, column);
    });

    Photo coloured;
    for (int row = 0; row < kHeight; ++row)
        for (int column = 0; column < kWidth; ++column)
            if (corner_triangles(row, column))
                for (int c = 1; c < kChannels; ++c)
                    coloured.at(c, row, column) = 0.0f;
    EXPECT_FALSE(find_corner_wedges(coloured.tensor(), 0).has_value());
}

TEST(CornerWedges, LeavesPhotosWithUnderAThousandthOrOverATenthCornerBlack) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo stray;
    stray.black_where([](const int row, const int column) { return row == 0 && column == 0; });
    EXPECT_FALSE(find_corner_wedges(stray.tensor(), 0).has_value());

    Photo night;
    night.black_where([](const int row, int) { return row < 4; });
    EXPECT_FALSE(find_corner_wedges(night.tensor(), 0).has_value());

    Photo black;
    black.black_where([](int, int) { return true; });
    EXPECT_FALSE(find_corner_wedges(black.tensor(), 0).has_value());

    Photo under_a_tenth;
    under_a_tenth.black_where([](const int row, int) { return row < 2; });
    EXPECT_TRUE(find_corner_wedges(under_a_tenth.tensor(), 0).has_value());
}

TEST(CornerWedges, WindowIsTheSliceOfTheFullWeight) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    photo.black_where(corner_triangles);
    photo.black_where(bordered);
    const auto wedges = find_corner_wedges(photo.tensor(), 0);
    ASSERT_TRUE(wedges.has_value());
    const auto full = full_weight(photo);
    constexpr int x0 = 25;
    constexpr int y0 = 22;
    constexpr int width = 15;
    constexpr int height = 8;
    const auto window = corner_wedge_weight(*wedges, x0, y0, width, height).cpu().to_vector();
    ASSERT_EQ(window.size(), static_cast<size_t>(width) * height);
    for (int row = 0; row < height; ++row)
        for (int column = 0; column < width; ++column)
            EXPECT_EQ(window[static_cast<size_t>(row) * width + column],
                      full[static_cast<size_t>(y0 + row) * kWidth + x0 + column])
                << "row " << row << " column " << column;
}

TEST(CornerWedges, ReachGrowsEachCornerRunAndBlackIncludesValuesBelowZero) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    const auto ringing = [](const int row, const int column) { return row + column < 4; };
    for (int row = 0; row < kHeight; ++row)
        for (int column = 0; column < kWidth; ++column)
            if (ringing(row, column))
                for (int c = 0; c < kChannels; ++c)
                    photo.at(c, row, column) = (row + column) % 2 == 0 ? -0.04f : 0.4f / 255.0f;
    expect_masked(photo, ringing);

    const auto wedges = find_corner_wedges(photo.tensor(), 2);
    ASSERT_TRUE(wedges.has_value());
    EXPECT_EQ(wedges->left.cpu().to_vector_int()[0], 6);
    EXPECT_EQ(wedges->top.cpu().to_vector_int()[3], 3);
    EXPECT_EQ(wedges->left.cpu().to_vector_int()[4], 0);
    EXPECT_EQ(wedges->right.cpu().to_vector_int()[0], 0);
}

TEST(CornerWedges, BytePhotoFindsTheWedgesOfItsFloatPhoto) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    Photo photo;
    photo.black_where(corner_triangles);
    photo.black_where(bordered);
    const auto from_bytes = find_corner_wedges((photo.tensor() * 255.0f).to(DataType::UInt8), 0);
    const auto from_floats = find_corner_wedges(photo.tensor(), 0);
    ASSERT_TRUE(from_bytes.has_value());
    ASSERT_TRUE(from_floats.has_value());
    EXPECT_EQ(corner_wedge_weight(*from_bytes, 0, 0, kWidth, kHeight).cpu().to_vector(),
              corner_wedge_weight(*from_floats, 0, 0, kWidth, kHeight).cpu().to_vector());
}

TEST(CornerWedges, RealPhotoHasNoWedgesAndItsStraightenedCopyLosesExactlyItsCornerBlack) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const auto photo = load_real_photo("bicycle/images_4/_DSC8679.JPG");
    if (!photo)
        GTEST_SKIP() << "missing data/bicycle/images_4/_DSC8679.JPG";
    EXPECT_FALSE(find_corner_wedges(photo->tensor(), 0).has_value());

    const auto turned = straightened(*photo, 3.0);
    const auto expected = corner_components(turned);
    const auto wedges = find_corner_wedges(turned.tensor(), 0);
    ASSERT_TRUE(wedges.has_value());
    const auto weight = corner_wedge_weight(*wedges, 0, 0, turned.width, turned.height).cpu().to_vector();
    ASSERT_EQ(weight.size(), expected.size());
    size_t masked = 0;
    size_t wrong = 0;
    for (size_t pixel = 0; pixel < weight.size(); ++pixel) {
        masked += expected[pixel] ? 1 : 0;
        wrong += (weight[pixel] == 0.0f) != expected[pixel] ? 1 : 0;
    }
    EXPECT_GT(masked, static_cast<size_t>(turned.width + turned.height));
    EXPECT_EQ(wrong, 0u) << "of " << masked << " corner pixels";
}

TEST(CornerWedges, RealPhotosWithDarkCornerShadowKeepEveryPixel) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    for (const char* name : {"room/images_4/DSCF4742.JPG", "room/images_4/DSCF4878.JPG", "room/images/DSCF4878.JPG"}) {
        const auto photo = load_real_photo(name);
        if (!photo)
            GTEST_SKIP() << "missing data/" << name;
        const auto corner_black = corner_components(*photo);
        EXPECT_GT(std::count(corner_black.begin(), corner_black.end(), true), 0) << name;
        EXPECT_FALSE(find_corner_wedges(photo->tensor(), kResampledPhotoReach).has_value()) << name;
    }
}

TEST(CornerWedges, ResampledRealPhotoLosesTheWedgeUpToTheResizeReach) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const auto photo = load_real_photo("bicycle/images/_DSC8679.JPG");
    if (!photo)
        GTEST_SKIP() << "missing data/bicycle/images/_DSC8679.JPG";
    const auto turned = straightened(*photo, 3.0);
    const int height = turned.height / 4;
    const int width = turned.width / 4;
    const auto hwc = turned.tensor().permute({1, 2, 0}).contiguous();
    const auto resized = lfs::core::lanczos_resize(hwc, height, width, 2);
    const auto expected = corner_components(turned);
    std::vector<float> source_black(expected.size());
    for (size_t pixel = 0; pixel < expected.size(); ++pixel)
        source_black[pixel] = expected[pixel] ? 1.0f : 0.0f;
    const auto black_weight =
        lfs::core::lanczos_resize_grayscale(
            Tensor::from_vector(source_black, {static_cast<size_t>(turned.height), static_cast<size_t>(turned.width)}),
            height, width, 2)
            .clamp(0.0f, 1.0f)
            .cpu()
            .to_vector();

    const auto wedges = find_corner_wedges(resized, kResampledPhotoReach);
    ASSERT_TRUE(wedges.has_value());
    const auto weight = corner_wedge_weight(*wedges, 0, 0, width, height).cpu().to_vector();
    ASSERT_EQ(weight.size(), black_weight.size());
    double wedge = 0.0;
    double left_in = 0.0;
    double scene_masked = 0.0;
    for (size_t pixel = 0; pixel < weight.size(); ++pixel) {
        wedge += black_weight[pixel];
        left_in += weight[pixel] * black_weight[pixel];
        scene_masked += (1.0f - weight[pixel]) * (1.0f - black_weight[pixel]);
    }
    EXPECT_GT(wedge, static_cast<double>(width + height));
    EXPECT_LT(left_in / wedge, kLeftInLimit) << "of the wedge's black left in the loss";
    EXPECT_LT(scene_masked / wedge, kSceneMaskedLimit) << "of the wedge's size in scene masked";
}
