/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "kernels/blob_seeding.hpp"
#include "strategies/blob_seeding.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <stop_token>
#include <utility>
#include <vector>

namespace {
    using lfs::core::Camera;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using Vec3 = std::array<float, 3>;

    constexpr int WIDTH = 160;
    constexpr int HEIGHT = 120;
    constexpr float FOCAL = 140.0f;
    constexpr float BACKGROUND = 0.5f;

    Tensor grey_image() {
        return Tensor::full({3, HEIGHT, WIDTH}, BACKGROUND, Device::CPU);
    }

    void draw_square(Tensor& image, const int x, const int y, const float value) {
        float* data = image.ptr<float>();
        for (int c = 0; c < 3; ++c)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (x + dx >= 0 && x + dx < WIDTH && y + dy >= 0 && y + dy < HEIGHT)
                        data[(c * HEIGHT + y + dy) * WIDTH + x + dx] = value;
    }

    Vec3 normalized(const Vec3& v) {
        const float n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        return {v[0] / n, v[1] / n, v[2] / n};
    }

    Vec3 cross(const Vec3& a, const Vec3& b) {
        return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    }

    struct RingView {
        std::shared_ptr<Camera> camera;
        std::array<float, 9> R;
        Vec3 t;
    };

    // Looks at the origin from a ring of radius 6; rows of R are the camera axes in world space.
    RingView ring_view(const int index, const int count, Tensor radial = Tensor()) {
        const float angle = 2.0f * static_cast<float>(M_PI) * static_cast<float>(index) / static_cast<float>(count);
        const Vec3 center{6.0f * std::cos(angle), 0.8f, 6.0f * std::sin(angle)};
        const Vec3 z = normalized({-center[0], -center[1], -center[2]});
        const Vec3 x = normalized(cross({0.0f, -1.0f, 0.0f}, z));
        const Vec3 y = cross(z, x);
        RingView view;
        view.R = {x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]};
        for (int r = 0; r < 3; ++r)
            view.t[r] = -(view.R[r * 3] * center[0] + view.R[r * 3 + 1] * center[1] + view.R[r * 3 + 2] * center[2]);
        auto R = Tensor::from_vector(std::vector<float>(view.R.begin(), view.R.end()), {3, 3}, Device::CPU);
        auto T = Tensor::from_vector(std::vector<float>(view.t.begin(), view.t.end()), {3}, Device::CPU);
        view.camera = std::make_shared<Camera>(R, T, FOCAL, FOCAL, WIDTH / 2.0f, HEIGHT / 2.0f, radial, Tensor(), lfs::core::CameraModelType::PINHOLE,
                                               "view.png", std::filesystem::path{}, std::filesystem::path{},
                                               WIDTH, HEIGHT, index);
        view.camera->set_image_dimensions(WIDTH, HEIGHT);
        return view;
    }

    bool project(const RingView& view, const Vec3& p, int& x, int& y) {
        float c[3];
        for (int r = 0; r < 3; ++r)
            c[r] = view.R[r * 3] * p[0] + view.R[r * 3 + 1] * p[1] + view.R[r * 3 + 2] * p[2] + view.t[r];
        if (c[2] <= 0.1f)
            return false;
        x = static_cast<int>(std::floor(FOCAL * c[0] / c[2] + WIDTH / 2.0f));
        y = static_cast<int>(std::floor(FOCAL * c[1] / c[2] + HEIGHT / 2.0f));
        return x >= 0 && x < WIDTH && y >= 0 && y < HEIGHT;
    }

    Tensor shell_points(const std::vector<Vec3>& extra) {
        std::mt19937 rng(7);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::uniform_real_distribution<float> radius(2.0f, 2.5f);
        std::vector<float> points;
        for (int i = 0; i < 600; ++i) {
            const Vec3 d = normalized({gauss(rng), gauss(rng), gauss(rng)});
            const float r = radius(rng);
            points.insert(points.end(), {d[0] * r, d[1] * r, d[2] * r});
        }
        for (const auto& p : extra)
            points.insert(points.end(), p.begin(), p.end());
        return Tensor::from_vector(points, {points.size() / 3, 3}, Device::CPU);
    }

    float distance(const float* a, const Vec3& b) {
        return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
    }
} // namespace

TEST(BlobSeeding, RejectsPeaksOnTheFoldedBranch) {
    if (lfs::core::default_gpu_backend() == lfs::core::GpuBackend::Vulkan)
        GTEST_SKIP() << "Blobs are only looked for in pinhole photos on Vulkan";
    namespace bs = lfs::training::kernels::blob_seeding;
    auto image = grey_image();
    draw_square(image, 40, 60, 1.f);
    draw_square(image, 125, 60, 1.f);
    lfs::core::UndistortParams lens{};
    lens.view = true;
    lens.model_type = lfs::core::CameraModelType::THIN_PRISM_FISHEYE;
    lens.src_width = lens.src_height = 200;
    lens.src_cx = lens.src_cy = 100;
    lens.src_fx = lens.src_fy = 50;
    lens.dst_cx = 40.5f;
    lens.dst_cy = 60.5f;
    lens.dst_fx = lens.dst_fy = 50;
    lens.num_distortion = 10;
    lens.distortion[6] = -.6f;
    bs::DetectionWorkspace workspace;
    const auto peaks = bs::detect_peaks(image.cuda(), 0, workspace, &lens);
    ASSERT_EQ(peaks.peaks.numel(), bs::PeakFieldCount);
    EXPECT_EQ(peaks.peaks.to_vector()[bs::PeakX], 40.f);
}

TEST(BlobSeeding, DetectsBrightAndDarkBlobsWithDilatedBitmap) {
    namespace bs = lfs::training::kernels::blob_seeding;
    auto image = grey_image();
    draw_square(image, 40, 30, 1.0f);
    draw_square(image, 100, 70, 0.0f);
    bs::DetectionWorkspace workspace;
    const auto peaks = bs::detect_peaks(image.gpu(), 3, workspace);

    const auto rows = peaks.peaks.cpu();
    ASSERT_EQ(rows.ndim(), 2u);
    ASSERT_EQ(rows.shape()[0], 2u);
    std::array<bool, 2> found{};
    for (size_t i = 0; i < 2; ++i) {
        const float* row = rows.ptr<float>() + i * bs::PeakFieldCount;
        EXPECT_EQ(row[bs::PeakView], 3.0f);
        const int polarity = static_cast<int>(row[bs::PeakPolarity]);
        found[polarity] = true;
        EXPECT_EQ(row[bs::PeakX], polarity == 0 ? 40.0f : 100.0f);
        EXPECT_EQ(row[bs::PeakY], polarity == 0 ? 30.0f : 70.0f);
        EXPECT_EQ(row[bs::PeakR], polarity == 0 ? 1.0f : 0.0f);
    }
    EXPECT_TRUE(found[0] && found[1]);

    const auto bitmap = peaks.bitmap.cpu();
    ASSERT_EQ(bitmap.numel(), static_cast<size_t>(WIDTH * HEIGHT + 15) / 16);
    const auto bit = [&](const int x, const int y, const int polarity) {
        const size_t i = static_cast<size_t>(y) * WIDTH + x;
        return (bitmap.ptr<uint32_t>()[i / 16] >> (2 * (i % 16) + polarity)) & 1u;
    };
    EXPECT_EQ(bit(41, 31, 0), 1u);
    EXPECT_EQ(bit(42, 30, 0), 0u);
    EXPECT_EQ(bit(99, 69, 1), 1u);
    EXPECT_EQ(bit(99, 69, 0), 0u);
    EXPECT_FLOAT_EQ(peaks.density[0], 9.0f / (WIDTH * HEIGHT));
    EXPECT_FLOAT_EQ(peaks.density[1], 9.0f / (WIDTH * HEIGHT));
}

// Fails if the sweep or the back-projection mixes up world and camera frames (seeds miss the blobs),
// if the reference filter is skipped (the explained blob gets a seed) or if detections are not merged
// across views (one seed per view instead of one per blob). A cancelled triangulation must return no seeds.
TEST(BlobSeeding, SeedsTriangulatedBlobsThatReferencePointsMiss) {
    const std::vector<Vec3> bright{{0.3f, 0.2f, -0.4f}, {-0.5f, -0.1f, 0.6f}, {0.7f, 0.4f, 0.2f}};
    const Vec3 dark{-0.2f, -0.3f, -0.7f};
    const Vec3 explained{0.1f, -0.5f, 0.1f};
    lfs::training::BlobSeeder seeder(shell_points({explained}));

    constexpr int VIEWS = 24;
    for (int i = 0; i < VIEWS; ++i) {
        const auto view = ring_view(i, VIEWS);
        auto image = grey_image();
        int x = 0, y = 0;
        for (const auto& p : bright)
            if (project(view, p, x, y))
                draw_square(image, x, y, 1.0f);
        if (project(view, explained, x, y))
            draw_square(image, x, y, 1.0f);
        if (project(view, dark, x, y))
            draw_square(image, x, y, 0.0f);
        seeder.capture(*view.camera, image.gpu());
        seeder.capture(*view.camera, image.gpu());
    }
    ASSERT_EQ(seeder.captured_views(), static_cast<size_t>(VIEWS));

    const auto seeds = seeder.triangulate();
    std::vector<Vec3> expected = bright;
    expected.push_back(dark);
    ASSERT_EQ(seeds.size(), expected.size());
    for (size_t i = 0; i < seeds.size(); ++i) {
        const float* m = seeds.means.data() + i * 3;
        EXPECT_GT(distance(m, explained), 0.3f);
        size_t nearest = 0;
        for (size_t e = 1; e < expected.size(); ++e)
            if (distance(m, expected[e]) < distance(m, expected[nearest]))
                nearest = e;
        EXPECT_LT(distance(m, expected[nearest]), 0.1f) << "seed " << i;
        const float colour = nearest < bright.size() ? 1.0f : 0.0f;
        EXPECT_FLOAT_EQ(seeds.colors[i * 3], colour);
        EXPECT_NEAR(std::exp(seeds.log_scales[i]), 1.5f * 6.0f / FOCAL, 0.03f);
        expected[nearest] = {1e3f, 1e3f, 1e3f};
    }

    std::stop_source cancelled;
    cancelled.request_stop();
    EXPECT_EQ(seeder.triangulate(cancelled.get_token()).size(), 0u);
}

// Fails if detection on block-averaged images keeps the full-resolution intrinsics (seeds miss the blobs and get
// the full-resolution footprint) or if uint8 targets are not normalised before detection.
TEST(BlobSeeding, CappedDetectionResolutionKeepsSeedsOnTheBlobs) {
    const std::vector<Vec3> bright{{0.3f, 0.2f, -0.4f}, {-0.5f, -0.1f, 0.6f}, {0.7f, 0.4f, 0.2f}};
    lfs::training::BlobSeeder seeder(shell_points({}), WIDTH * HEIGHT / 4);

    constexpr int VIEWS = 24;
    for (int i = 0; i < VIEWS; ++i) {
        const auto view = ring_view(i, VIEWS);
        auto image = grey_image();
        int x = 0, y = 0;
        for (const auto& p : bright)
            if (project(view, p, x, y))
                draw_square(image, x, y, 1.0f);
        seeder.capture(*view.camera, (image * 255.0f).to(DataType::UInt8).gpu());
    }
    ASSERT_EQ(seeder.captured_views(), static_cast<size_t>(VIEWS));

    // One detection pixel spans more depth here than the merge radius, so a blob may get several seeds.
    const auto seeds = seeder.triangulate();
    ASSERT_GE(seeds.size(), bright.size());
    std::vector<bool> covered(bright.size(), false);
    for (size_t i = 0; i < seeds.size(); ++i) {
        const float* m = seeds.means.data() + i * 3;
        size_t nearest = 0;
        for (size_t b = 1; b < bright.size(); ++b)
            if (distance(m, bright[b]) < distance(m, bright[nearest]))
                nearest = b;
        EXPECT_LT(distance(m, bright[nearest]), 0.1f) << "seed " << i;
        covered[nearest] = true;
        EXPECT_NEAR(std::exp(seeds.log_scales[i]), 2.0f * 1.5f * 6.0f / FOCAL, 0.03f);
    }
    EXPECT_TRUE(std::ranges::all_of(covered, [](const bool c) { return c; }));
}

TEST(BlobSeeding, IgnoresViewsWithoutPinholeImages) {
    lfs::training::BlobSeeder seeder(shell_points({}));
    const auto distorted = ring_view(0, 8, Tensor::from_vector(std::vector<float>{0.1f}, {1}, Device::CPU));
    auto image = grey_image();
    draw_square(image, 40, 30, 1.0f);
    seeder.capture(*distorted.camera, image.gpu());
    EXPECT_EQ(seeder.captured_views(), 0u);
}

// Fails if a view without any contrast peak throws instead of contributing an empty peak list.
TEST(BlobSeeding, ViewWithoutPeaksYieldsEmptyPeakList) {
    namespace bs = lfs::training::kernels::blob_seeding;
    bs::DetectionWorkspace workspace;
    const auto peaks = bs::detect_peaks(grey_image().gpu(), 0, workspace);
    EXPECT_EQ(peaks.peaks.numel(), 0u);
    EXPECT_FLOAT_EQ(peaks.density[0], 0.0f);
    EXPECT_FLOAT_EQ(peaks.density[1], 0.0f);
}

// Fails if a view whose centre coincides with the swept view's counts as its neighbour: views cut from one photograph
// share its centre, so a point on a ray of one lands on the same pixel of the other at every depth.
TEST(BlobSeeding, ViewsSharingACentreDoNotSupportEachOther) {
    namespace bs = lfs::training::kernels::blob_seeding;
    const float c = std::cos(0.5f), s = std::sin(0.5f);
    const auto view = [](const std::array<float, 9>& R, const Vec3& centre) {
        bs::SweepView v{};
        std::copy(R.begin(), R.end(), v.R);
        for (int r = 0; r < 3; ++r)
            v.t[r] = -(R[3 * r] * centre[0] + R[3 * r + 1] * centre[1] + R[3 * r + 2] * centre[2]);
        v.fx = v.fy = FOCAL;
        v.z_min = 1.0f;
        v.z_max = 10.0f;
        return v;
    };
    const std::array<float, 9> forward{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const std::array<float, 9> turned{c, 0, -s, 0, 1, 0, s, 0, c};
    // Two views of one centre that overlap, and a view beside them.
    const std::array views{view(forward, {0, 0, 0}), view(turned, {1e-7f, 0, 0}), view(forward, {0.5f, 0, 0})};
    const std::vector<uint64_t> visible(3, ~uint64_t{0});
    const auto neighbors = lfs::training::select_sweep_neighbors(views, visible, 1, 2);
    EXPECT_EQ(neighbors, (std::vector<int>{2, -1, 2, -1, 0, 1}));
}

namespace {
    using Cells = std::vector<std::pair<int, int>>;

    // Reference search over host maps; the GPU search has to return the same pixels in the same order.
    Cells expected_void_cells(const Tensor& seal, const Tensor& alpha, const Tensor& mask, const Tensor& roi,
                              const lfs::training::kernels::blob_seeding::VoidCellQuery& q) {
        const auto* s = seal.ptr<uint8_t>();
        const auto kept = [&](const size_t i) {
            if (!mask.is_valid())
                return true;
            if (mask.dtype() == DataType::Float32)
                return q.mask_is_seg_ignore ? mask.ptr<float>()[i] > q.mask_keep_min : mask.ptr<float>()[i] >= 0.5f;
            return mask.ptr<uint8_t>()[i] > (q.mask_is_seg_ignore ? 250 : 0);
        };
        Cells cells;
        for (int y = q.pitch; y < q.height - q.pitch; y += q.pitch)
            for (int x = q.pitch; x < q.width - q.pitch; x += q.pitch) {
                const size_t i = static_cast<size_t>(y) * q.width + x;
                const size_t up = static_cast<size_t>(q.pitch) * q.width;
                if (s[i] == 255 && s[i - q.pitch] == 255 && s[i + q.pitch] == 255 && s[i - up] == 255 && s[i + up] == 255 &&
                    alpha.ptr<float>()[i] < 0.25f && (!roi.is_valid() || roi.ptr<float>()[i] > 0.0f) && kept(i))
                    cells.emplace_back(x, y);
            }
        return cells;
    }
} // namespace

// Fails if the GPU search for unfilled sealed pixels picks other pixels, or another order, than a scan over host maps.
TEST(BlobSeeding, VoidCellSearchMatchesHostScan) {
    namespace bs = lfs::training::kernels::blob_seeding;
    std::mt19937 rng(11);
    // Sizes on both sides of a grid multiple, odd ones included, since bytes are packed into words on some backends.
    for (const auto& [width, height, pitch] : {std::array{64, 64, 16}, std::array{161, 113, 16}, std::array{97, 66, 5},
                                               std::array{33, 49, 16}, std::array{176, 80, 16}}) {
        SCOPED_TRACE(testing::Message() << width << "x" << height << " pitch " << pitch);
        const size_t n = static_cast<size_t>(width) * height;
        const auto h = static_cast<size_t>(height), w = static_cast<size_t>(width);
        auto seal = Tensor::empty({h, w}, Device::CPU, DataType::UInt8);
        auto alpha = Tensor::empty({1, h, w}, Device::CPU);
        auto byte_mask = Tensor::empty({h, w}, Device::CPU, DataType::UInt8);
        auto bool_mask = Tensor::empty({h, w}, Device::CPU, DataType::Bool);
        auto float_mask = Tensor::empty({h, w}, Device::CPU);
        auto roi = Tensor::empty({h, w}, Device::CPU);
        constexpr std::array<uint8_t, 4> bytes{0, 1, 251, 255};
        constexpr std::array<float, 5> alphas{0.0f, 0.1f, 0.2499f, 0.25f, 0.9f};
        constexpr std::array<float, 5> weights{0.0f, 0.4f, 0.5f, 0.98f, 1.0f};
        for (size_t i = 0; i < n; ++i) {
            seal.ptr<uint8_t>()[i] = rng() % 16 == 0 ? 254 : 255;
            alpha.ptr<float>()[i] = alphas[rng() % alphas.size()];
            byte_mask.ptr<uint8_t>()[i] = bytes[rng() % bytes.size()];
            bool_mask.ptr<uint8_t>()[i] = rng() % 2;
            float_mask.ptr<float>()[i] = weights[rng() % weights.size()];
            roi.ptr<float>()[i] = rng() % 3 == 0 ? 0.0f : 0.5f;
        }
        size_t found = 0;
        for (const auto& mask : {Tensor(), byte_mask, bool_mask, float_mask})
            for (const auto& region : {Tensor(), roi})
                for (const bool seg_ignore : {false, true}) {
                    const bs::VoidCellQuery query{.width = width, .height = height, .pitch = pitch, .mask_is_seg_ignore = seg_ignore, .mask_keep_min = 0.975f};
                    const auto expected = expected_void_cells(seal, alpha, mask, region, query);
                    const auto on_gpu = [](const Tensor& map) { return map.is_valid() ? map.gpu() : Tensor(); };
                    EXPECT_EQ(bs::collect_void_seed_cells(seal.gpu(), alpha.gpu(), on_gpu(mask), on_gpu(region), query), expected)
                        << "mask " << (mask.is_valid() ? static_cast<int>(mask.dtype()) : -1) << " roi " << region.is_valid()
                        << " seg_ignore " << seg_ignore;
                    found += expected.size();
                }
        EXPECT_GT(found, 0u);
    }
}

// Fails if a frame with fewer hits than asked for returns them, or a frame with exactly enough returns none.
TEST(BlobSeeding, VoidCellSearchReturnsNothingBelowTheMinimum) {
    namespace bs = lfs::training::kernels::blob_seeding;
    constexpr size_t size = 96;
    const auto seal = Tensor::full({size, size}, 255.0f, Device::CPU, DataType::UInt8).gpu();
    const auto alpha = Tensor::zeros({size, size}, Device::GPU);
    bs::VoidCellQuery query{.width = size, .height = size, .min_cells = 16};
    const auto cells = bs::collect_void_seed_cells(seal, alpha, {}, {}, query);
    ASSERT_EQ(cells.size(), 16u);
    EXPECT_EQ(cells.front(), (std::pair{16, 16}));
    EXPECT_EQ(cells[1], (std::pair{32, 16}));
    EXPECT_EQ(cells.back(), (std::pair{64, 64}));
    query.min_cells = 17;
    EXPECT_TRUE(bs::collect_void_seed_cells(seal, alpha, {}, {}, query).empty());
    query.width = query.height = 32;
    EXPECT_TRUE(bs::collect_void_seed_cells(Tensor::full({32, 32}, 255.0f, Device::CPU, DataType::UInt8).gpu(),
                                            Tensor::zeros({32, 32}, Device::GPU), {}, {}, query)
                    .empty());
}
