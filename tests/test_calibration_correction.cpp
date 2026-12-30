// SPDX-License-Identifier: GPL-3.0-or-later
#include "training/components/calibration_correction.hpp"
#include "training/losses/photometric_loss.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

namespace {
    using namespace lfs::core;
    using namespace lfs::training;
    Tensor warp(CalibrationCorrection& fit, int slot, const Tensor& photo, const Tensor& render, float fx, float fy, int x = 0, int y = 0) {
        Tensor mask, structure, edge;
        return fit.warp(slot, fx, fy, x, y, photo, render, mask, structure, edge);
    }
} // namespace
TEST(CalibrationCorrectionTest, UpdatesAnnealAndStopForFinalQuarter) {
    EXPECT_EQ(CalibrationCorrection::update_scale(500, 1000), 1.f);
    EXPECT_EQ(CalibrationCorrection::update_scale(625, 1000), 0.5f);
    EXPECT_GT(CalibrationCorrection::update_scale(749, 1000), 0.f);
    EXPECT_EQ(CalibrationCorrection::update_scale(750, 1000), 0.f);
    EXPECT_EQ(CalibrationCorrection::update_scale(1000, 1000), 0.f);
}

TEST(CalibrationCorrectionTest, ZeroRowPreservesPixels) {
    CalibrationCorrection fit(1);
    std::vector<float> pixels(3 * 31 * 67);
    for (size_t i = 0; i < pixels.size(); ++i)
        pixels[i] = static_cast<float>(i % 511) / 510.f;
    pixels[0] = -0.f;
    auto image = Tensor::from_vector(pixels, {3, 31, 67}, Device::CUDA);
    auto bytes = (image * 255.f).to(DataType::UInt8);
    const auto actual = warp(fit, 0, image, image, 300, 270).to_vector();
    EXPECT_EQ(std::memcmp(actual.data(), pixels.data(), pixels.size() * sizeof(float)), 0);
    auto normalized = bytes.to(DataType::Float32) * (1.f / 255.f);
    EXPECT_EQ(warp(fit, 0, bytes, image, 300, 270).to_vector(), normalized.to_vector());
}

namespace {
    Tensor texture(int w, int h) {
        std::vector<float> data(3 * w * h);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    // Distinct wave directions constrain both components of the displacement.
                    data[(c * h + y) * w + x] = .5f + .28f * std::sin(.59f * x + .17f * y + 2.1f * c) + .19f * std::cos(.21f * x - .61f * y + 1.7f * c);
                }
        return Tensor::from_vector(data, {3, size_t(h), size_t(w)}, Device::CUDA);
    }
    void set_field(CalibrationCorrection& fit, const std::vector<float>& row) {
        fit.field() = Tensor::from_vector(row, fit.field().shape(), Device::CUDA);
    }
} // namespace
TEST(CalibrationCorrectionTest, AngularDisplacementScalesWithResolutionAndUsesFullImageCoordinates) {
    CalibrationCorrection fit(1);
    std::vector<float> field(162);
    for (int i = 0; i < 81; ++i) {
        field[2 * i] = 2.5f;
        field[2 * i + 1] = -1.25f;
    }
    set_field(fit, field);
    for (int scale : {1, 2}) {
        const int w = 80 / scale, h = 64 / scale, x0 = 7, y0 = 6;
        std::vector<float> ramp(3 * w * h);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    ramp[(c * h + y) * w + x] = .001f * x + .005f * y + .1f * c;
        auto photo = Tensor::from_vector(ramp, {3, size_t(h), size_t(w)}, Device::CUDA);
        auto tile = Tensor::zeros({3, 9, 13}, Device::CUDA);
        auto structure = photo.slice(0, 0, 1).squeeze(0), edge = structure;
        std::vector<float> bands(w * h);
        for (int i = 0; i < w * h; ++i)
            bands[i] = static_cast<float>((i * 13) % 251);
        auto mask = Tensor::from_vector(bands, {size_t(h), size_t(w)}, Device::CUDA).to(DataType::UInt8);
        const auto out = fit.warp(0, 800.f / scale, 1200.f / scale, x0, y0, photo, tile, mask, structure, edge).to_vector();
        const auto mask_values = mask.to(DataType::Float32).to_vector(), edges = edge.to_vector(), ridges = structure.to_vector();
        for (int y = 0; y < 9; ++y)
            for (int x = 0; x < 13; ++x) {
                const float px = x + x0 + 2.f / scale, py = y + y0 - 1.5f / scale;
                const int i = y * 13 + x;
                for (int c = 0; c < 3; ++c)
                    EXPECT_NEAR(out[c * 9 * 13 + i], .001f * px + .005f * py + .1f * c, 1e-6);
                EXPECT_NEAR(edges[i], .001f * px + .005f * py, 1e-6);
                EXPECT_EQ(ridges[i], edges[i]);
                EXPECT_EQ(mask_values[i], bands[int(py + .5f) * w + int(px + .5f)]);
            }
    }
}
// The curvature carries each pixel's weight, like the loss gradient, and leaves out the loss's valid padding.
TEST(CalibrationCorrectionTest, MaskedTileEquationsMatchHostAndHaveFixedReductionOrder) {
    for (const int margin : {0, 5}) {
        SCOPED_TRACE(margin);
        constexpr int w = 65, h = 47, tw = 31, th = 27, x0 = 11, y0 = 9;
        auto photo = texture(w, h), render = texture(tw, th);
        auto g = texture(tw, th) * .00002f;
        const float values = 3 * tw * th;
        const auto grad = g.to_vector(), target = render.to_vector(), source = photo.to_vector();
        // Masked, soft, thin-structure and crop-box weights.
        constexpr float weights[] = {0.f, .35f, 1.f, 2.5f, .8f};
        std::vector<float> mask(tw * th);
        for (int i = 0; i < tw * th; ++i)
            mask[i] = weights[i % 5];
        auto weight = Tensor::from_vector(mask, {th, tw}, Device::CUDA);
        double sums[81][5]{};
        for (int y = 1; y < th - 1; ++y)
            for (int x = 1; x < tw - 1; ++x) {
                const int i = y * tw + x, p = (y + y0) * w + x + x0;
                if (!mask[i])
                    continue;
                const bool counted = x >= margin && y >= margin && x < tw - margin && y < th - margin;
                double q[5]{}, ss = 0;
                for (int c = 0; c < 3; ++c) {
                    const auto* src = source.data() + c * w * h;
                    const double gx = .4 * (src[p + 1] - src[p - 1]), gy = .6 * (src[p + w] - src[p - w]);
                    const double residual = src[p] - target[c * tw * th + i];
                    const double v = -.03 * values * grad[c * tw * th + i];
                    ss += residual * residual;
                    q[0] += gx * v;
                    q[1] += gy * v;
                    q[2] += gx * gx;
                    q[3] += gx * gy;
                    q[4] += gy * gy;
                }
                const double rho = .03 / std::sqrt(ss / 3 + .03 * .03);
                const double u = (x + x0 + .5) * 8 / w, v = (y + y0 + .5) * 8 / h;
                for (int j = int(v); j <= int(v) + 1; ++j)
                    for (int k = int(u); k <= int(u) + 1; ++k) {
                        const double b = (1 - std::abs(u - k)) * (1 - std::abs(v - j));
                        for (int f = 0; f < 5; ++f)
                            sums[j * 9 + k][f] += b * q[f] * (f < 2 ? 1 : counted ? rho * mask[i]
                                                                                  : 0);
                    }
            }
        double mean = 0;
        for (auto& q : sums)
            mean += (q[2] + q[4]) / 162;
        std::vector<float> previous;
        for (int repeat = 0; repeat < 2; ++repeat) {
            CalibrationCorrection fit(1);
            warp(fit, 0, photo, render, 800, 1200, x0, y0);
            fit.accumulate(render, g, weight, values, margin);
            // A second, entirely masked tile must preserve the first tile's equations.
            auto next = texture(17, 9);
            auto excluded = Tensor::zeros({9, 17}, Device::CUDA);
            Tensor mask_map, structure, edge;
            fit.warp(0, 800, 1200, 45, 0, photo, next, mask_map, structure, edge, false);
            auto next_gradient = next.clone();
            fit.accumulate(next, next_gradient, excluded, next.numel());
            fit.update();
            const auto actual = fit.field().to_vector();
            fit.update(CalibrationCorrection::update_scale(750, 1000));
            EXPECT_EQ(fit.field().to_vector(), actual);
            if (repeat)
                EXPECT_EQ(std::memcmp(actual.data(), previous.data(), actual.size() * sizeof(float)), 0);
            previous = actual;
            for (int i = 0; i < 81; ++i) {
                int degree = 4 - (i % 9 == 0 || i % 9 == 8) - (i / 9 == 0 || i / 9 == 8);
                const auto& q = sums[i];
                double d = mean * (.1 * degree + .11), a = q[2] + d, c = q[4] + d, b = q[3];
                const double det = a * c - b * b;
                double dx = (c * q[0] - b * q[1]) / det, dy = (a * q[1] - b * q[0]) / det;
                const double factor = -.5 * std::min(1., 1.5 / std::hypot(.8 * dx, 1.2 * dy));
                EXPECT_NEAR(actual[2 * i], factor * dx, 3e-6);
                EXPECT_NEAR(actual[2 * i + 1], factor * dy, 3e-6);
            }
        }
    }
}
TEST(CalibrationCorrectionTest, PhotometricLossRecoversSmoothDisplacement) {
    constexpr int w = 256, h = 192;
    auto photo = texture(w, h);
    std::vector<float> planted(162);
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) {
            planted[2 * (y * 9 + x)] = 2.5f + .45f * std::sin(x * .45f);
            planted[2 * (y * 9 + x) + 1] = .4f * std::cos(y * .4f);
        }
    CalibrationCorrection known(1);
    set_field(known, planted);
    const auto render = warp(known, 0, photo, photo, 1000, 1000);
    for (float mix : {0.f, .2f}) {
        CalibrationCorrection fit(2);
        losses::PhotometricLoss loss;
        for (int iteration = 0; iteration < 30; ++iteration) {
            const auto target = warp(fit, 0, photo, render, 1000, 1000);
            auto result = loss.forward(render, target, {.lambda_dssim = mix});
            ASSERT_TRUE(result) << result.error();
            fit.accumulate(render, result->second.grad_image, {}, mix == 0 ? 3 * w * h : 3 * (w - 10) * (h - 10));
            fit.update();
        }
        auto estimated = fit.field().to_vector();
        double sq = 0;
        for (int i = 0; i < 162; ++i) {
            sq += std::pow(estimated[i] - planted[i], 2);
            EXPECT_EQ(estimated[i + 162], 0.f);
        }
        const double rms = std::sqrt(sq / 81);
        RecordProperty(mix == 0 ? "l1_rms_px" : "mixed_rms_px", std::to_string(rms));
        EXPECT_LT(rms, .1) << "DSSIM weight " << mix;
    }
}
TEST(CalibrationCorrectionTest, IdentityExclusionsAndStepLimit) {
    CalibrationCorrection fit(1);
    auto photo = texture(73, 57);
    losses::PhotometricLoss loss;
    for (float mix : {0.f, .2f}) {
        auto target = warp(fit, 0, photo, photo, 1000, 700);
        auto result = loss.forward(photo, target, {.lambda_dssim = mix});
        ASSERT_TRUE(result);
        fit.accumulate(photo, result->second.grad_image, {}, photo.numel());
        fit.update();
        EXPECT_EQ(fit.field().to_vector(), std::vector<float>(162));
    }
    auto render = photo * .8f;
    auto gradient = photo * 10;
    auto mask = Tensor::zeros({57, 73}, Device::CUDA);
    warp(fit, 0, photo, render, 1000, 700);
    fit.accumulate(render, gradient, mask, photo.numel());
    fit.update();
    EXPECT_EQ(fit.field().to_vector(), std::vector<float>(162));
    warp(fit, 0, photo, render, 1000, 700);
    fit.accumulate(render, gradient, {}, photo.numel());
    fit.update();
    auto moved = fit.field().to_vector();
    float largest = 0;
    for (int i = 0; i < 81; ++i)
        largest = std::max(largest, std::hypot(moved[2 * i], .7f * moved[2 * i + 1]));
    EXPECT_NEAR(largest, .75f, 1e-5);
    std::vector<float> outside(162, 1000.f);
    set_field(fit, outside);
    EXPECT_EQ(warp(fit, 0, photo, render, 1000, 700).to_vector(), render.to_vector());
    fit.accumulate(render, gradient, {}, photo.numel());
    fit.update();
    EXPECT_EQ(fit.field().to_vector(), outside);
}

namespace {
    constexpr int scoring_width = 512, scoring_height = 384;

    // Evaluate the continuous texture separately at the render and photograph coordinates.
    float scene_value(float x, float y, int c) {
        return .5f + .19f * std::sin(.103f * x + .047f * y + 1.7f * c) +
               .17f * std::cos(.035f * x - .139f * y + 2.1f * c) +
               .09f * std::sin(.161f * x + .093f * y + c);
    }

    std::array<float, 2> planted_shift(int x, int y) {
        const float a = (x + .5f) * 6.2831853f / scoring_width;
        const float b = (y + .5f) * 6.2831853f / scoring_height;
        return {4.f + 2.7f * std::sin(a) * std::cos(b), 1.1f * std::cos(a) * std::sin(b)};
    }

    Tensor scoring_image(bool shifted, bool contradict = false) {
        std::vector<float> pixels(3 * scoring_width * scoring_height);
        for (int y = 0; y < scoring_height; ++y)
            for (int x = 0; x < scoring_width; ++x) {
                const auto [dx, dy] = shifted ? planted_shift(x, y) : std::array<float, 2>{};
                for (int c = 0; c < 3; ++c)
                    pixels[(c * scoring_height + y) * scoring_width + x] =
                        scene_value(x + (contradict && x > 256 ? -dx : dx), y + dy, c);
            }
        return Tensor::from_vector(pixels, {3, scoring_height, scoring_width}, Device::CUDA);
    }
} // namespace

TEST(CalibrationScoring, RecoversTranslationAndSmoothWarp) {
    auto image = scoring_image(false), target = scoring_image(true);
    Tensor field;
    auto aligned = CalibrationCorrection::align_for_scoring(image, target, {}, field);
    constexpr int side = CalibrationCorrection::grid;
    ASSERT_EQ(field.numel(), size_t(2 * side * side));
    const auto grid = field.to_vector();
    double squared = 0;
    for (int y = 0; y < scoring_height; ++y)
        for (int x = 0; x < scoring_width; ++x) {
            const float u = (x + .5f) * (side - 1) / scoring_width, v = (y + .5f) * (side - 1) / scoring_height;
            const auto shift = planted_shift(x, y);
            for (int c = 0; c < 2; ++c) {
                double d = 0;
                for (int j = int(v); j <= int(v) + 1; ++j)
                    for (int i = int(u); i <= int(u) + 1; ++i)
                        d += (1 - std::abs(u - i)) * (1 - std::abs(v - j)) * grid[2 * (side * j + i) + c];
                squared += (d - shift[c]) * (d - shift[c]);
            }
        }
    const double rms = std::sqrt(squared / (scoring_width * scoring_height));
    const auto mse = [&](const Tensor& a) {
        const auto residual = a - target;
        return (residual * residual).mean().item<float>();
    };
    const double gain = 10 * std::log10(mse(image) / mse(aligned));
    // The training grid holds the planted field to .05 px rms at best; the pull to zero, strongest at the border where
    // fewer pixels constrain the control points, costs the rest.
    EXPECT_LT(rms, .2);
    EXPECT_GE(gain, 10.);
    RecordProperty("rms_px", std::to_string(rms));
    RecordProperty("gain_db", std::to_string(gain));
}

TEST(CalibrationScoring, IdenticalImagesAreBitExact) {
    auto image = scoring_image(false);
    Tensor field;
    const auto actual = CalibrationCorrection::align_for_scoring(image, image, {}, field).to_vector();
    const auto expected = image.to_vector();
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)), 0);
    EXPECT_EQ(field.abs().max().item<float>(), 0.f);
}

TEST(CalibrationScoring, ContradictionOutsideMaskHasNoInfluenceAtAnyLevel) {
    auto image = scoring_image(false);
    std::vector<float> pixels(scoring_width * scoring_height);
    for (size_t i = 0; i < pixels.size(); ++i)
        pixels[i] = i % scoring_width <= 256;
    auto mask = Tensor::from_vector(pixels, {scoring_height, scoring_width}, Device::CUDA);
    Tensor baseline, contradicted;
    CalibrationCorrection::align_for_scoring(image, scoring_image(true), mask, baseline);
    CalibrationCorrection::align_for_scoring(image, scoring_image(true, true), mask, contradicted);
    EXPECT_GT(baseline.abs().max().item<float>(), 4.f);
    EXPECT_EQ(baseline.to_vector(), contradicted.to_vector());
}

// A brightness difference over a weak gradient is not misalignment, and no fit may run away.
TEST(CalibrationScoring, BrightnessOffsetIsNotAShiftAndDisplacementIsBounded) {
    std::vector<float> sky(3 * scoring_width * scoring_height), shifted(sky.size());
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < scoring_height; ++y)
            for (int x = 0; x < scoring_width; ++x) {
                const size_t i = (static_cast<size_t>(c) * scoring_height + y) * scoring_width + x;
                sky[i] = .45f + .1f * x / scoring_width + .05f * y / scoring_height;
                shifted[i] = scene_value(x + 60.f, y, c);
            }
    const auto ramp = Tensor::from_vector(sky, {3, scoring_height, scoring_width}, Device::CUDA);
    Tensor field;
    CalibrationCorrection::align_for_scoring(ramp, ramp + .05f, {}, field);
    EXPECT_LT(field.abs().max().item<float>(), .5f);

    CalibrationCorrection::align_for_scoring(
        scoring_image(false), Tensor::from_vector(shifted, {3, scoring_height, scoring_width}, Device::CUDA), {}, field);
    const auto moved = field.to_vector();
    float reach = 0;
    for (size_t i = 0; i < moved.size(); i += 2)
        reach = std::max(reach, std::hypot(moved[i], moved[i + 1]));
    EXPECT_LE(reach, .05f * scoring_height * 1.0001f);
}

// The alignment may correct what training can correct, not more: it fits the training grid.
TEST(CalibrationScoring, DisplacementHasTheTrainingGrid) {
    Tensor field;
    CalibrationCorrection::align_for_scoring(scoring_image(false), scoring_image(true), {}, field);
    EXPECT_EQ(field.shape().str(), TensorShape({1, CalibrationCorrection::grid, CalibrationCorrection::grid, 2}).str());
}

namespace {
    void set_uniform(CalibrationCorrection& fit, float dx, float dy) {
        std::vector<float> row(fit.field().numel());
        for (size_t i = 0; i < row.size(); i += 2) {
            row[i] = dx;
            row[i + 1] = dy;
        }
        set_field(fit, row);
    }
    Tensor checkerboard(int w, int h) {
        std::vector<float> pixels(3 * w * h);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    pixels[(c * h + y) * w + x] = (x >= w / 2) == (y >= h / 2) ? 1.f : 0.f;
        return Tensor::from_vector(pixels, {3, size_t(h), size_t(w)}, Device::CUDA);
    }
} // namespace

// Catmull-Rom alone overshoots next to a hard edge, to values no render can reach.
TEST(CalibrationCorrectionTest, CubicResamplingStaysWithinTheNearestTaps) {
    constexpr int w = 40, h = 24;
    auto photo = checkerboard(w, h);
    CalibrationCorrection fit(1);
    set_uniform(fit, .37f, .29f);
    const auto in_range = [](const Tensor& image, const char* what) {
        EXPECT_GE(image.min().item<float>(), 0.f) << what;
        EXPECT_LE(image.max().item<float>(), 1.f) << what;
    };
    in_range(warp(fit, 0, photo, photo * .5f, 1000, 1000), "photograph");

    auto alpha = Tensor::ones({size_t(h), size_t(w)}, Device::CUDA);
    auto color = Tensor::from_vector({.1f, .2f, .3f}, {3}, Device::CUDA);
    auto stable = Tensor::zeros({3, size_t(h), size_t(w)}, Device::CUDA);
    const CalibrationCorrection::Composite composite{&alpha, &color, &color, &stable};
    Tensor mask, structure, edge;
    in_range(fit.warp(0, 1000, 1000, 0, 0, photo, photo * .5f, mask, structure, edge, true, &composite), "composited");
    in_range(stable, "stable target");

    // A band of hard edges that both images share, inside a textured image with a planted shift.
    auto render = scoring_image(false), target = scoring_image(true);
    for (auto* image : {&render, &target}) {
        auto pixels = image->to_vector();
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < scoring_height; ++y)
                for (int x = 380; x < 440; ++x)
                    pixels[(c * scoring_height + y) * scoring_width + x] = x >= 410 ? .9f : .1f;
        *image = Tensor::from_vector(pixels, image->shape(), Device::CUDA);
    }
    Tensor field;
    const auto aligned = CalibrationCorrection::align_for_scoring(render, target, {}, field).to_vector();
    EXPECT_GT(field.abs().max().item<float>(), 1.f);
    for (int c = 0; c < 3; ++c)
        for (int y = 8; y < scoring_height - 8; ++y)
            for (int x = 395; x <= 425; ++x) {
                const float value = aligned[(c * scoring_height + y) * scoring_width + x];
                ASSERT_GE(value, .1f) << x << ", " << y;
                ASSERT_LE(value, .9f) << x << ", " << y;
            }
}

TEST(CalibrationCorrectionTest, TrainingFieldStaysWithinFivePercentOfTheShortSide) {
    CalibrationCorrection fit(1);
    auto photo = texture(73, 57);
    set_uniform(fit, 5.f, 0.f);
    auto render = photo * .8f;
    auto gradient = photo * 10;
    warp(fit, 0, photo, render, 1000, 1000);
    fit.accumulate(render, gradient, {}, photo.numel());
    fit.update();
    const auto moved = fit.field().to_vector();
    float reach = 0;
    for (size_t i = 0; i < moved.size(); i += 2)
        reach = std::max(reach, std::hypot(moved[i], moved[i + 1]));
    EXPECT_LE(reach, .05f * 57 * 1.0001f);
}

TEST(CalibrationCorrectionTest, ReportStartsWithTheField) {
    EXPECT_FALSE(CalibrationCorrection::report_due(500, 7500, 1000));
    EXPECT_FALSE(CalibrationCorrection::report_due(1001, 7500, 1000));
    EXPECT_TRUE(CalibrationCorrection::report_due(1000, 7500, 1000));
    EXPECT_TRUE(CalibrationCorrection::report_due(1500, 7500, 1000));
    EXPECT_TRUE(CalibrationCorrection::report_due(7500, 7500, 1000));
}

// A per-pixel background (random or image) stays where the render has it; only foreground and alpha move.
TEST(CalibrationCorrectionTest, AlphaTargetKeepsThePerPixelBackgroundInPlace) {
    constexpr int w = 24, h = 16;
    auto photo = texture(w, h);
    std::vector<float> alpha_pixels(w * h), background_pixels(3 * w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            alpha_pixels[y * w + x] = float((x / 3 + y / 2) % 3) / 2.f;
            for (int c = 0; c < 3; ++c) {
                const float v = .37f * x + .61f * y + .2f * c;
                background_pixels[(c * h + y) * w + x] = v - std::floor(v);
            }
        }
    auto alpha = Tensor::from_vector(alpha_pixels, {h, w}, Device::CUDA);
    auto background = Tensor::from_vector(background_pixels, {3, h, w}, Device::CUDA);
    auto color = Tensor::from_vector({.1f, .2f, .3f}, {3}, Device::CUDA);
    auto stable = Tensor::zeros({3, h, w}, Device::CUDA);
    auto render = Tensor::zeros({3, h, w}, Device::CUDA);
    CalibrationCorrection fit(1);
    set_uniform(fit, 2.f, 1.f);
    const CalibrationCorrection::Composite composite{&alpha, &background, &color, &stable};
    Tensor mask, structure, edge;
    const auto out = fit.warp(0, 1000, 1000, 0, 0, photo, render, mask, structure, edge, true, &composite).to_vector();
    const auto fg = photo.to_vector(), still = stable.to_vector();
    const float colors[] = {.1f, .2f, .3f};
    int checked = 0;
    for (int y = 0; y + 1 < h; ++y)
        for (int x = 0; x + 2 < w; ++x) {
            const int s = (y + 1) * w + x + 2;
            const float a = alpha_pixels[s];
            for (int c = 0; c < 3; ++c) {
                const int i = (c * h + y) * w + x;
                EXPECT_NEAR(out[i], fg[c * w * h + s] * a + background_pixels[i] * (1 - a), 1e-5) << x << ", " << y;
                EXPECT_NEAR(still[i], fg[c * w * h + s] * a + colors[c] * (1 - a), 1e-5) << x << ", " << y;
            }
            checked += a < 1;
        }
    EXPECT_GT(checked, 100);
}

TEST(CalibrationCorrectionTest, GradientsAreClearedWhereTheSampleLeavesThePhoto) {
    constexpr int w = 40, h = 30;
    auto photo = texture(w, h);
    CalibrationCorrection fit(1);
    set_uniform(fit, 6.5f, 0.f);
    warp(fit, 0, photo, photo * .5f, 1000, 1000);
    auto gradient = Tensor::ones({3, h, w}, Device::CUDA);
    fit.clear_outside(gradient);
    const auto cleared = gradient.to_vector();
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                EXPECT_EQ(cleared[(c * h + y) * w + x], x >= 33 ? 0.f : 1.f) << x << ", " << y;
}

// With the raw render equal to the corrected one, the decoupled loss is the plain loss: the fit must see the same
// gradient, which needs the contrast and structure part as well.
TEST(CalibrationCorrectionTest, DecoupledLossGivesTheFitThePlainLossGradient) {
    constexpr int w = 256, h = 192;
    constexpr float mix = .2f;
    auto photo = texture(w, h);
    std::vector<float> planted(162);
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) {
            planted[2 * (y * 9 + x)] = .5f + .15f * std::sin(x * .45f);
            planted[2 * (y * 9 + x) + 1] = .2f * std::cos(y * .4f);
        }
    CalibrationCorrection known(1);
    set_field(known, planted);
    const auto render = warp(known, 0, photo, photo, 1000, 1000).clone();
    const float values = 3 * (w - 10) * (h - 10);
    losses::PhotometricLoss loss;

    CalibrationCorrection plain(1);
    auto target = warp(plain, 0, photo, render, 1000, 1000).clone();
    auto result = loss.forward(render, target, {.lambda_dssim = mix});
    ASSERT_TRUE(result) << result.error();
    plain.accumulate(render, result->second.grad_image, {}, values, 5);
    plain.update();
    const auto expected = plain.field().to_vector();

    CalibrationCorrection decoupled(1);
    warp(decoupled, 0, photo, render, 1000, 1000);
    auto& workspace = loss.arena().decoupled();
    auto [value, context] = kernels::decoupled_fused_l1_ssim_forward(render, render, target, mix, workspace, true);
    auto gradients = kernels::decoupled_fused_l1_ssim_backward(context, workspace);
    const auto raw = kernels::decoupled_raw_gradient(context);
    decoupled.accumulate(render, gradients.grad_corrected.squeeze(0), {}, values, 5, &raw);
    decoupled.update();
    const auto actual = decoupled.field().to_vector();

    // Precomputing raw gradient into scratch must match the unprecomputed path bit-for-bit.
    CalibrationCorrection decoupled_pre(1);
    warp(decoupled_pre, 0, photo, render, 1000, 1000);
    auto raw_pre = raw;
    auto pre_buf = Tensor::full(gradients.grad_corrected.squeeze(0).shape(), 1234.0f, Device::CUDA);
    kernels::compute_decoupled_raw_gradient(raw_pre, pre_buf);
    raw_pre.precomputed = pre_buf;
    decoupled_pre.accumulate(render, gradients.grad_corrected.squeeze(0), {}, values, 5, &raw_pre);
    decoupled_pre.update();
    const auto actual_pre = decoupled_pre.field().to_vector();
    ASSERT_EQ(actual_pre.size(), actual.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual_pre[i], actual[i], 1e-6f) << "idx=" << i;
    }

    auto sum_ref = gradients.grad_corrected.squeeze(0).clone();
    auto sum_pre = gradients.grad_corrected.squeeze(0).clone();
    kernels::accumulate_decoupled_raw_gradient(raw, sum_ref);
    kernels::accumulate_decoupled_raw_gradient(raw_pre, sum_pre);
    const auto ref_v = sum_ref.cpu().to_vector();
    const auto pre_v = sum_pre.cpu().to_vector();
    ASSERT_EQ(ref_v.size(), pre_v.size());
    for (size_t i = 0; i < ref_v.size(); ++i) {
        EXPECT_NEAR(pre_v[i], ref_v[i], 1e-6f) << "grad idx=" << i;
    }

    float largest = 0, difference = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        largest = std::max(largest, std::abs(expected[i]));
        difference = std::max(difference, std::abs(actual[i] - expected[i]));
    }
    EXPECT_GT(largest, .1f);
    EXPECT_LT(difference, .01f * largest);
}

// An equirectangular camera carries a placeholder focal length; its field is in milliradians of longitude and
// latitude, and the panorama continues across the seam.
TEST(CalibrationCorrectionTest, PanoramaShiftAcrossTheSeamIsRecoveredInMilliradians) {
    constexpr int w = 256, h = 128;
    constexpr float two_pi = 6.2831853f;
    const auto lens = CalibrationCorrection::lens(CameraModelType::EQUIRECTANGULAR, 20.f, 20.f, w, h);
    EXPECT_NEAR(lens.fx, w / two_pi, 1e-3);
    EXPECT_NEAR(lens.fy, h / (two_pi / 2), 1e-3);
    EXPECT_TRUE(lens.wrap);
    const auto pano = [&](float x, float y, int c) {
        // Whole periods around the panorama, so the texture continues across the seam.
        return .5f + .28f * std::sin(two_pi * 24 * x / w + .17f * y + 2.1f * c) +
               .19f * std::cos(two_pi * 9 * x / w - .61f * y + 1.7f * c);
    };
    constexpr float longitude = 60.f, latitude = 25.f; // milliradians
    std::vector<float> photo_pixels(3 * w * h), render_pixels(3 * w * h);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const int i = (c * h + y) * w + x;
                photo_pixels[i] = pano(float(x), float(y), c);
                render_pixels[i] = pano(x + longitude * .001f * w / two_pi, y + latitude * .001f * h / (two_pi / 2), c);
            }
    auto photo = Tensor::from_vector(photo_pixels, {3, h, w}, Device::CUDA);
    auto render = Tensor::from_vector(render_pixels, {3, h, w}, Device::CUDA);
    CalibrationCorrection fit(1);
    losses::PhotometricLoss loss;
    for (int iteration = 0; iteration < 40; ++iteration) {
        Tensor mask, structure, edge;
        const auto target = fit.warp(0, lens.fx, lens.fy, 0, 0, photo, render, mask, structure, edge, true, nullptr, lens.wrap);
        auto result = loss.forward(render, target, {.lambda_dssim = 0.f});
        ASSERT_TRUE(result) << result.error();
        fit.accumulate(render, result->second.grad_image, {}, 3 * w * h);
        fit.update();
    }
    const auto field = fit.field().to_vector();
    double squared = 0, seam = 0, lon = 0, lat = 0;
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) {
            const int i = 2 * (y * 9 + x);
            squared += std::pow(field[i] - longitude, 2) + std::pow(field[i + 1] - latitude, 2);
            seam += x == 0 ? std::pow(field[i] - longitude, 2) + std::pow(field[i + 1] - latitude, 2) : 0;
            lon += (field[i] - longitude) / 81;
            lat += (field[i + 1] - latitude) / 81;
            EXPECT_NEAR(field[i], longitude, 6.f) << x << ", " << y;
            EXPECT_NEAR(field[i + 1], latitude, 6.f) << x << ", " << y;
            if (x == 0) {
                EXPECT_EQ(field[i], field[i + 16]) << "seam column, row " << y;
                EXPECT_EQ(field[i + 1], field[i + 17]) << "seam column, row " << y;
            }
        }
    const double rms = std::sqrt(squared / 81);
    RecordProperty("rms_mrad", std::to_string(rms));
    RecordProperty("seam_rms_mrad", std::to_string(std::sqrt(seam / 9)));
    RecordProperty("mean_error_mrad", std::to_string(lon) + " " + std::to_string(lat));
    EXPECT_LT(rms, 2.5);
}

// Depth and normal priors are read through the field at their own resolution; a zero field leaves them untouched.
TEST(CalibrationCorrectionTest, PriorsFollowThePhotoThroughTheField) {
    constexpr int w = 40, h = 30, pw = 20, ph = 15;
    auto photo = texture(w, h);
    std::vector<float> depth(pw * ph), normal(3 * pw * ph);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x) {
            const int i = y * pw + x;
            depth[i] = (x * 7 + y * 3) % 5 == 0 ? 0.f : 1 + .1f * x + .05f * y;
            const float n[3] = {.3f + .05f * x, -.2f + .03f * y, 1.f - .01f * x};
            for (int c = 0; c < 3; ++c)
                normal[c * pw * ph + i] = (x + y) % 6 == 0 ? 0.f : n[c] * 1.1f;
        }
    auto depth_map = Tensor::from_vector(depth, {ph, pw}, Device::CUDA);
    auto normal_map = Tensor::from_vector(normal, {3, ph, pw}, Device::CUDA);

    CalibrationCorrection fit(1);
    warp(fit, 0, photo, photo, 1000, 1000);
    const auto same_depth = fit.follow(depth_map, false).to_vector(), same_normal = fit.follow(normal_map, true).to_vector();
    EXPECT_EQ(std::memcmp(same_depth.data(), depth.data(), depth.size() * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(same_normal.data(), normal.data(), normal.size() * sizeof(float)), 0);

    // 2.5 photo pixels are 1.25 prior pixels: taps x + 1 and x + 2 weigh .75 and .25.
    set_uniform(fit, 2.5f, 0.f);
    warp(fit, 0, photo, photo, 1000, 1000);
    const auto moved_depth = fit.follow(depth_map, false).to_vector(), moved_normal = fit.follow(normal_map, true).to_vector();
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x) {
            const int i = y * pw + x;
            if (x + 1.25f > pw - 1) {
                EXPECT_EQ(moved_depth[i], 0.f) << "outside " << x;
                for (int c = 0; c < 3; ++c)
                    EXPECT_EQ(moved_normal[c * pw * ph + i], 0.f) << "outside " << x;
                continue;
            }
            const int a = i + 1, b = i + 2;
            const float da = depth[a], db = depth[b];
            const float total = (da > 0 ? .75f : 0) + (db > 0 ? .25f : 0);
            const float expected = total > 0 ? ((da > 0 ? .75f * da : 0) + (db > 0 ? .25f * db : 0)) / total : 0;
            EXPECT_NEAR(moved_depth[i], expected, 1e-5) << x << ", " << y;

            float blend[3]{}, length = 0;
            for (int c = 0; c < 3; ++c) {
                const float na = normal[c * pw * ph + a], nb = normal[c * pw * ph + b];
                blend[c] = (normal[a] != 0 || normal[pw * ph + a] != 0 ? .75f * na : 0) +
                           (normal[b] != 0 || normal[pw * ph + b] != 0 ? .25f * nb : 0);
                length += blend[c] * blend[c];
            }
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(moved_normal[c * pw * ph + i], length > 0 ? blend[c] / std::sqrt(length) : 0.f, 1e-5)
                    << x << ", " << y;
        }
}

// Mapped split-view accumulation exercises both uniform-cell and mixed-cell 32x16 tiles without warp divergence deadlocks.
TEST(CalibrationCorrectionTest, MappedFisheyeViewAccumulatesAcrossUniformAndMixedTiles) {
    constexpr int w = 160, h = 128;
    UndistortParams view{};
    view.src_fx = view.src_fy = 120.f;
    view.src_cx = 0.5f * w;
    view.src_cy = 0.5f * h;
    view.dst_fx = view.dst_fy = 110.f;
    view.dst_cx = 0.5f * w;
    view.dst_cy = 0.5f * h;
    view.src_width = view.dst_width = w;
    view.src_height = view.dst_height = h;
    view.model_type = CameraModelType::FISHEYE;
    view.distortion[0] = -0.05f;
    view.distortion[1] = 0.01f;
    view.num_distortion = 4;
    view.view = true;

    const auto sample_pattern = [](float x, float y, int c) {
        return 0.5f + 0.25f * std::sin(0.18f * x + 0.11f * y + 1.9f * c) +
               0.18f * std::cos(0.09f * x - 0.21f * y + 0.7f * c);
    };
    std::vector<float> photo_pixels(3 * w * h), render_pixels(3 * w * h);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const int i = (c * h + y) * w + x;
                photo_pixels[i] = sample_pattern(float(x), float(y), c);
                render_pixels[i] = sample_pattern(float(x) + 1.25f, float(y) - 0.75f, c);
            }
    auto photo = Tensor::from_vector(photo_pixels, {3, h, w}, Device::CUDA);
    auto render = Tensor::from_vector(render_pixels, {3, h, w}, Device::CUDA);

    CalibrationCorrection fit(1);
    losses::PhotometricLoss loss;
    float initial_loss = 0.f, final_loss = 0.f;
    for (int iteration = 0; iteration < 12; ++iteration) {
        Tensor mask, structure, edge;
        const auto target = fit.warp(0, view.dst_fx, view.dst_fy, 0, 0, photo, render, mask, structure, edge, true, nullptr, false, &view);
        auto result = loss.forward(render, target, {.lambda_dssim = 0.f});
        ASSERT_TRUE(result) << result.error();
        const float current_loss = result->first.item();
        if (iteration == 0)
            initial_loss = current_loss;
        final_loss = current_loss;
        fit.accumulate(render, result->second.grad_image, {}, 3 * w * h);
        fit.update();
    }

    const auto field = fit.field().to_vector();
    float max_abs = 0.f;
    for (float v : field) {
        ASSERT_TRUE(std::isfinite(v));
        max_abs = std::max(max_abs, std::abs(v));
    }
    EXPECT_GT(max_abs, 1.f);
    EXPECT_LT(final_loss, initial_loss * 0.6f);
}

// Validity tracks warped photo coverage, and accumulate's central-difference stencil ignores the
// render-substituted seam so perturbing off-edge render pixels cannot perturb the calibration update.
TEST(CalibrationCorrectionTest, ValidityAndAccumulateStencilIgnoreOffEdgeRenderSeam) {
    constexpr int w = 48, h = 36;
    constexpr int kValidCols = 44; // +4 px shift leaves columns [44, 48) outside the photograph.
    auto photo = texture(w, h);
    auto render_a = texture(w, h) * 0.8f;
    auto render_b = render_a.clone();
    render_b.slice(2, kValidCols, w).fill_(0.95f);

    std::vector<float> shifted(162, 0.f);
    for (int i = 0; i < 81; ++i)
        shifted[2 * i] = 4.f;

    auto grad = texture(w, h) * 1e-4f;
    auto run_once = [&](const Tensor& render) {
        CalibrationCorrection fit(1);
        set_field(fit, shifted);
        Tensor mask, structure, edge;
        fit.warp(0, 1000.f, 1000.f, 0, 0, photo, render, mask, structure, edge);
        const auto valid = fit.validity().to(DataType::Float32).cpu().to_vector();
        EXPECT_EQ(valid.size(), static_cast<size_t>(w * h));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                EXPECT_EQ(valid[static_cast<size_t>(y * w + x)], x < kValidCols ? 1.f : 0.f);
        fit.accumulate(render, grad, fit.validity(), static_cast<float>(3 * kValidCols * h));
        fit.update();
        return fit.field().to_vector();
    };

    const auto field_a = run_once(render_a);
    const auto field_b = run_once(render_b);
    EXPECT_EQ(std::memcmp(field_a.data(), field_b.data(), field_a.size() * sizeof(float)), 0);
}

TEST(CalibrationCorrectionTest, SharedPerLensPoolsMiniBatchAndRemovesMeanShift) {
    EXPECT_FLOAT_EQ(CalibrationCorrection::shared_update_scale(400, 1000), 1.f);
    EXPECT_FLOAT_EQ(CalibrationCorrection::shared_update_scale(500, 1000), 0.5f);
    EXPECT_GT(CalibrationCorrection::shared_update_scale(599, 1000), 0.f);
    EXPECT_FLOAT_EQ(CalibrationCorrection::shared_update_scale(600, 1000), 0.f);
    EXPECT_FLOAT_EQ(CalibrationCorrection::shared_update_scale(1000, 1000), 0.f);

    constexpr int w = 256, h = 192;
    auto photo = texture(w, h);
    std::vector<float> planted(162, 0.f);
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x < 9; ++x) {
            const float nx = (x - 4.f) / 4.f;
            const float ny = (y - 4.f) / 4.f;
            planted[2 * (y * 9 + x)] = 0.25f * nx * (nx * nx + ny * ny);
            planted[2 * (y * 9 + x) + 1] = 0.25f * ny * (nx * nx + ny * ny);
        }
    }
    CalibrationCorrection oracle(1);
    set_field(oracle, planted);
    const auto render = warp(oracle, 0, photo, photo, 1000.f, 1000.f);

    // 4 photographs mapped to 2 physical lenses, batch_size = 4.
    CalibrationCorrection fit(2, std::vector<int>{0, 1, 0, 1}, /*batch_size=*/4);
    EXPECT_TRUE(fit.is_shared());
    EXPECT_EQ(fit.slot_for(0), 0);
    EXPECT_EQ(fit.slot_for(1), 1);
    EXPECT_EQ(fit.slot_for(2), 0);
    EXPECT_EQ(fit.slot_for(3), 1);

    losses::PhotometricLoss loss;
    for (int step = 0; step < 3; ++step) {
        const int photo_uid = (step % 2 == 0) ? 0 : 2;
        const auto target = warp(fit, photo_uid, photo, render, 1000.f, 1000.f);
        auto res = loss.forward(render, target, {.lambda_dssim = 0.f});
        ASSERT_TRUE(res);
        fit.accumulate(render, res->second.grad_image, {}, static_cast<float>(3 * w * h));
        fit.update(1.f);
    }
    // Before completing the 4-frame mini-batch, both lens slots remain at zero.
    const auto before_batch = fit.field().to_vector();
    EXPECT_TRUE(std::all_of(before_batch.begin(), before_batch.end(), [](float v) { return v == 0.f; }));

    // Completing the 4-frame batch updates lens 0 while leaving lens 1 untouched and zero-mean.
    for (int round = 0; round < 30; ++round) {
        for (int k = 0; k < 4; ++k) {
            const int photo_uid = (k % 2 == 0) ? 0 : 2;
            const auto target = warp(fit, photo_uid, photo, render, 1000.f, 1000.f);
            auto res = loss.forward(render, target, {.lambda_dssim = 0.f});
            ASSERT_TRUE(res);
            fit.accumulate(render, res->second.grad_image, {}, static_cast<float>(3 * w * h));
            fit.update(1.f);
        }
    }
    const auto after = fit.field().to_vector();
    ASSERT_EQ(after.size(), 324u);
    double mean_x = 0.0, mean_y = 0.0, err_sq = 0.0;
    for (int i = 0; i < 81; ++i) {
        mean_x += after[2 * i];
        mean_y += after[2 * i + 1];
        err_sq += std::pow(after[2 * i] - planted[2 * i], 2) +
                  std::pow(after[2 * i + 1] - planted[2 * i + 1], 2);
        EXPECT_EQ(after[162 + 2 * i], 0.f);
        EXPECT_EQ(after[162 + 2 * i + 1], 0.f);
    }
    EXPECT_NEAR(mean_x / 81.0, 0.0, 1e-4);
    EXPECT_NEAR(mean_y / 81.0, 0.0, 1e-4);
    EXPECT_LT(std::sqrt(err_sq / 81.0), 0.15);
}

TEST(CalibrationCorrectionTest, PhysicalLensCalibrationRecoversSyntheticThinPrismAndPinholeError) {
    // 1) THIN_PRISM_FISHEYE (6-element tangential preserving sx2, sy2 untouched)
    {
        CalibrationCorrection::PhysicalLensParams truth{};
        truth.model = CameraModelType::THIN_PRISM_FISHEYE;
        truth.width = 3840;
        truth.height = 3840;
        truth.fx = 1138.8;
        truth.fy = 1139.1;
        truth.cx = 1920.3;
        truth.cy = 1919.6;
        truth.radial = {0.064f, -0.029f, 0.014f, -0.004f};
        truth.tangential = {0.0004f, -0.0003f, 0.0005f, -0.0002f, 0.00011f, -0.00009f};

        CalibrationCorrection::PhysicalLensParams nominal = truth;
        nominal.fx += 1.4;
        nominal.fy += 1.1;
        nominal.cx -= 0.4;
        nominal.cy += 0.3;
        nominal.radial[0] -= 0.0012f;
        nominal.radial[1] += 0.0004f;
        nominal.tangential[0] -= 0.00025f;
        nominal.tangential[2] += 0.0003f;

        auto project_tp = [](const CalibrationCorrection::PhysicalLensParams& p, double a, double b) {
            const double s = a * a + b * b;
            const double s2 = s * s, s3 = s2 * s, s4 = s2 * s2;
            const double h = 1.0 + p.radial[0] * s + p.radial[1] * s2 + p.radial[2] * s3 + p.radial[3] * s4;
            const double p1 = p.tangential[0], p2 = p.tangential[1];
            const double sx1 = p.tangential[2], sy1 = p.tangential[3];
            const double sx2 = p.tangential[4], sy2 = p.tangential[5];
            const double dx = a * h + 2.0 * p1 * a * b + p2 * (s + 2.0 * a * a) + sx1 * s + sx2 * s2;
            const double dy = b * h + 2.0 * p2 * a * b + p1 * (s + 2.0 * b * b) + sy1 * s + sy2 * s2;
            return std::array<double, 2>{p.fx * dx + p.cx, p.fy * dy + p.cy};
        };

        auto unproject_tp = [&](const CalibrationCorrection::PhysicalLensParams& p, double px, double py,
                                double& out_a, double& out_b) {
            double a = (px - p.cx) / p.fx;
            double b = (py - p.cy) / p.fy;
            for (int it = 0; it < 12; ++it) {
                const auto q = project_tp(p, a, b);
                const double ex = (q[0] - px) / p.fx;
                const double ey = (q[1] - py) / p.fy;
                if (std::hypot(ex * p.fx, ey * p.fy) < 1e-6)
                    break;
                constexpr double eps = 1e-5;
                const auto qa = project_tp(p, a + eps, b);
                const auto qb = project_tp(p, a, b + eps);
                const double jxx = (qa[0] - q[0]) / (eps * p.fx);
                const double jyx = (qa[1] - q[1]) / (eps * p.fy);
                const double jxy = (qb[0] - q[0]) / (eps * p.fx);
                const double jyy = (qb[1] - q[1]) / (eps * p.fy);
                const double det = jxx * jyy - jxy * jyx;
                if (!(det > 0.1))
                    return false;
                a -= (jyy * ex - jxy * ey) / det;
                b -= (-jyx * ex + jxx * ey) / det;
            }
            out_a = a;
            out_b = b;
            return std::hypot(a, b) <= 1.35;
        };

        CalibrationCorrection::PhysicalLensParams current = nominal;
        std::array<float, CalibrationCorrection::grid * CalibrationCorrection::grid> weights{};
        weights.fill(1.0f);

        for (int iter = 0; iter < 40; ++iter) {
            std::array<float, 2 * CalibrationCorrection::grid * CalibrationCorrection::grid> delta_u{};
            for (int gy = 0; gy < CalibrationCorrection::grid; ++gy) {
                for (int gx = 0; gx < CalibrationCorrection::grid; ++gx) {
                    const double px = (static_cast<double>(gx) * current.width) / (CalibrationCorrection::grid - 1);
                    const double py = (static_cast<double>(gy) * current.height) / (CalibrationCorrection::grid - 1);
                    const int idx = gy * CalibrationCorrection::grid + gx;
                    double a = 0.0, b = 0.0;
                    if (!unproject_tp(current, px, py, a, b)) {
                        weights[static_cast<size_t>(idx)] = 0.0f;
                        continue;
                    }
                    weights[static_cast<size_t>(idx)] = 1.0f;
                    const auto p_true = project_tp(truth, a, b);
                    const auto p_cur = project_tp(current, a, b);
                    delta_u[static_cast<size_t>(2 * idx)] =
                        static_cast<float>((p_true[0] - p_cur[0]) / (0.001 * current.fx));
                    delta_u[static_cast<size_t>(2 * idx + 1)] =
                        static_cast<float>((p_true[1] - p_cur[1]) / (0.001 * current.fy));
                }
            }
            float step_px = 0.f, total_px = 0.f;
            ASSERT_TRUE(CalibrationCorrection::fit_physical_intrinsics_step(
                nominal, current, delta_u, weights, &step_px, &total_px));
            EXPECT_LE(step_px, 0.36f);
        }

        double max_err_px = 0.0;
        double sq_err = 0.0;
        int n_eval = 0;
        for (int gy = 1; gy < CalibrationCorrection::grid - 1; ++gy) {
            for (int gx = 1; gx < CalibrationCorrection::grid - 1; ++gx) {
                const double px = (static_cast<double>(gx) * truth.width) / (CalibrationCorrection::grid - 1);
                const double py = (static_cast<double>(gy) * truth.height) / (CalibrationCorrection::grid - 1);
                double a = 0.0, b = 0.0;
                if (!unproject_tp(truth, px, py, a, b) || std::hypot(a, b) > 1.25)
                    continue;
                const auto p_true = project_tp(truth, a, b);
                const auto p_cur = project_tp(current, a, b);
                const double e = std::hypot(p_true[0] - p_cur[0], p_true[1] - p_cur[1]);
                max_err_px = std::max(max_err_px, e);
                sq_err += e * e;
                ++n_eval;
            }
        }
        ASSERT_GT(n_eval, 20);
        const double rms_px = std::sqrt(sq_err / n_eval);
        EXPECT_LT(rms_px, 0.08);
        EXPECT_LT(max_err_px, 0.15);
        // Untouched sx2, sy2 preserved exactly
        ASSERT_EQ(current.tangential.size(), 6u);
        EXPECT_FLOAT_EQ(current.tangential[4], truth.tangential[4]);
        EXPECT_FLOAT_EQ(current.tangential[5], truth.tangential[5]);
    }

    // 1b) PINHOLE with OpenCV radial+tangential distortion recovery
    {
        CalibrationCorrection::PhysicalLensParams truth{};
        truth.model = CameraModelType::PINHOLE;
        truth.width = 1600;
        truth.height = 1200;
        truth.fx = 1000.0;
        truth.fy = 1002.0;
        truth.cx = 800.0;
        truth.cy = 600.0;
        truth.radial = {-0.08f, 0.015f, 0.0f};
        truth.tangential = {0.0005f, -0.0004f};

        CalibrationCorrection::PhysicalLensParams nominal = truth;
        nominal.fx += 1.5;
        nominal.fy += 1.2;
        nominal.radial[0] += 0.0012f;

        auto project_pin = [](const CalibrationCorrection::PhysicalLensParams& p, double a, double b) {
            const double r2 = a * a + b * b;
            const double rad = 1.0 + p.radial[0] * r2 + p.radial[1] * r2 * r2 + p.radial[2] * r2 * r2 * r2;
            const double p1 = p.tangential[0], p2 = p.tangential[1];
            const double xd = a * rad + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a);
            const double yd = b * rad + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b;
            return std::array<double, 2>{p.fx * xd + p.cx, p.fy * yd + p.cy};
        };

        CalibrationCorrection::PhysicalLensParams current = nominal;
        std::array<float, CalibrationCorrection::grid * CalibrationCorrection::grid> weights{};
        weights.fill(1.0f);
        for (int iter = 0; iter < 30; ++iter) {
            std::array<float, 2 * CalibrationCorrection::grid * CalibrationCorrection::grid> delta_u{};
            for (int gy = 0; gy < CalibrationCorrection::grid; ++gy) {
                for (int gx = 0; gx < CalibrationCorrection::grid; ++gx) {
                    const double px = (static_cast<double>(gx) * current.width) / (CalibrationCorrection::grid - 1);
                    const double py = (static_cast<double>(gy) * current.height) / (CalibrationCorrection::grid - 1);
                    const double a = (px - current.cx) / current.fx;
                    const double b = (py - current.cy) / current.fy;
                    const int idx = gy * CalibrationCorrection::grid + gx;
                    const auto p_true = project_pin(truth, a, b);
                    const auto p_cur = project_pin(current, a, b);
                    delta_u[static_cast<size_t>(2 * idx)] =
                        static_cast<float>((p_true[0] - p_cur[0]) / (0.001 * current.fx));
                    delta_u[static_cast<size_t>(2 * idx + 1)] =
                        static_cast<float>((p_true[1] - p_cur[1]) / (0.001 * current.fy));
                }
            }
            ASSERT_TRUE(CalibrationCorrection::fit_physical_intrinsics_step(nominal, current, delta_u, weights));
        }
        EXPECT_NEAR(current.fx, truth.fx, 0.25);
        EXPECT_NEAR(current.fy, truth.fy, 0.25);
    }

    // 2) Zeroed shared slot is a strict bit-exact no-op for apply_shared_to_render/target.
    {
        CalibrationCorrection fit(2, std::vector<int>{0, 1}, /*batch_size=*/1);
        EXPECT_TRUE(fit.shared_slot_is_zero(0));
        EXPECT_TRUE(fit.shared_slot_is_zero(1));
        auto img = texture(32, 24);
        auto w = Tensor::ones({24, 32}, Device::CUDA);
        const auto rendered = fit.apply_shared_to_render(0, 500.f, 500.f, img);
        const auto targeted = fit.apply_shared_to_target(0, 500.f, 500.f, img, w);
        const auto orig_v = img.to_vector();
        const auto rend_v = rendered.to_vector();
        const auto targ_v = targeted.to_vector();
        EXPECT_EQ(std::memcmp(orig_v.data(), rend_v.data(), orig_v.size() * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(orig_v.data(), targ_v.data(), orig_v.size() * sizeof(float)), 0);

        // After an update, consume_updated_shared_slot reports the updated slot and zero_shared_slot clears it.
        fit.warp(0, 500.f, 500.f, 0, 0, img, img * 0.8f, w, w, w);
        fit.accumulate(img * 0.8f, img * 0.01f, {}, static_cast<float>(img.numel()));
        fit.update(1.f);
        EXPECT_EQ(fit.consume_updated_shared_slot(), 0);
        EXPECT_EQ(fit.consume_updated_shared_slot(), -1);
        EXPECT_FALSE(fit.shared_slot_is_zero(0));
        std::array<float, 2 * CalibrationCorrection::grid * CalibrationCorrection::grid> du{};
        std::array<float, CalibrationCorrection::grid * CalibrationCorrection::grid> cw{};
        EXPECT_TRUE(fit.download_shared_slot_and_weights(0, du, cw));
        fit.zero_shared_slot(0);
        EXPECT_TRUE(fit.shared_slot_is_zero(0));
    }

    // 3) Central-only weights must NOT allow high-order distortion terms to extrapolate outside
    //    the step/total bounds at valid outer sensor angles.
    {
        CalibrationCorrection::PhysicalLensParams nom{};
        nom.model = CameraModelType::FISHEYE;
        nom.width = 2000;
        nom.height = 2000;
        nom.fx = 1000.0;
        nom.fy = 1000.0;
        nom.cx = 1000.0;
        nom.cy = 1000.0;
        nom.radial = {0.0f, 0.0f, 0.0f, 0.0f};
        CalibrationCorrection::PhysicalLensParams cur = nom;

        std::array<float, CalibrationCorrection::grid * CalibrationCorrection::grid> weights{};
        std::array<float, 2 * CalibrationCorrection::grid * CalibrationCorrection::grid> delta_u{};
        for (int gy = 3; gy <= 5; ++gy) {
            for (int gx = 3; gx <= 5; ++gx) {
                const int idx = gy * CalibrationCorrection::grid + gx;
                weights[static_cast<size_t>(idx)] = 1.0f;
                const float nx = static_cast<float>(gx - 4);
                const float ny = static_cast<float>(gy - 4);
                delta_u[static_cast<size_t>(2 * idx)] = 2.0f * nx * (nx * nx + ny * ny);
                delta_u[static_cast<size_t>(2 * idx + 1)] = 2.0f * ny * (nx * nx + ny * ny);
            }
        }
        float step_px = 0.f, total_px = 0.f;
        const bool ok = CalibrationCorrection::fit_physical_intrinsics_step(
            nom, cur, delta_u, weights, &step_px, &total_px);
        if (ok) {
            EXPECT_LE(step_px, 0.36f);
            EXPECT_LE(total_px, CalibrationCorrection::kSharedReach * 2000.0f + 1e-3f);
            // Explicitly check outer ray at theta = 1.3 rad stays within step bound.
            const double th = 1.3;
            const double s = th * th;
            const double h = 1.0 + cur.radial[0] * s + cur.radial[1] * s * s +
                             cur.radial[2] * s * s * s + cur.radial[3] * s * s * s * s;
            const double moved = std::abs(cur.fx * th * h + cur.cx - (nom.fx * th + nom.cx));
            EXPECT_LE(moved, 0.50);
        }
    }
}
