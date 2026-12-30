/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/argument_parser.hpp"
#include "core/image_io.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "io/project_document.hpp"
#include "licht_test_support.hpp"
#include "training/kernels/gradient_residual.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

using namespace lfs::core;
using namespace lfs::training::kernels;

namespace {
    constexpr int SIDE = 32;
    constexpr int PIXELS = SIDE * SIDE;

    bool has_real_data() {
        return std::getenv("LFS_THIN_STRUCTURE_TEST_IMAGE") && std::getenv("LFS_THIN_STRUCTURE_TEST_OUTPUT");
    }

    Tensor real_crop(int offset = 680) {
        auto [data, width, height, channels] = load_image(std::getenv("LFS_THIN_STRUCTURE_TEST_IMAGE"));
        const std::unique_ptr<void, decltype(&free_image)> owner(data, free_image);
        if (!data || width < offset + SIDE || height < SIDE || channels != 3)
            throw std::runtime_error("A real RGB crop is required");
        std::vector<float> values(3 * PIXELS);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < SIDE; ++y)
                for (int x = 0; x < SIDE; ++x)
                    values[c * PIXELS + y * SIDE + x] = data[(y * width + offset + x) * 3 + c] / 255.0f;
        return Tensor::from_vector(values, {3, SIDE, SIDE}, Device::CUDA);
    }

    void exact(const Tensor& actual, const Tensor& expected) {
        ASSERT_EQ(actual.is_valid(), expected.is_valid());
        if (actual.is_valid()) {
            const auto values = actual.cpu().to_vector();
            const auto reference = expected.cpu().to_vector();
            ASSERT_EQ(values.size(), reference.size());
            EXPECT_EQ(std::memcmp(values.data(), reference.data(), values.size() * sizeof(float)), 0);
        }
    }

    double cpu_loss(const std::vector<float>& image, const std::vector<float>& target,
                    const std::vector<float>& mask, float weight) {
        double sum = 0, denominator = 0;
        for (int y = 1; y < SIDE - 1; ++y)
            for (int x = 1; x < SIDE - 1; ++x) {
                double gx = 0, gy = 0;
                bool valid = true;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int i = (y + dy) * SIDE + x + dx;
                        valid = valid && (mask.empty() || mask[i] > 0);
                        const double r = .2126 * (image[i] - target[i]) +
                                         .7152 * (image[PIXELS + i] - target[PIXELS + i]) +
                                         .0722 * (image[2 * PIXELS + i] - target[2 * PIXELS + i]);
                        gx += dx * (dy == 0 ? 2 : 1) * .125 * r;
                        gy += dy * (dx == 0 ? 2 : 1) * .125 * r;
                    }
                if (valid) {
                    const double confidence = mask.empty() ? 1 : mask[y * SIDE + x];
                    sum += confidence * (std::hypot(gx, double(GRADIENT_LOSS_EPSILON)) +
                                         std::hypot(gy, double(GRADIENT_LOSS_EPSILON)) - 2 * GRADIENT_LOSS_EPSILON);
                    denominator += 2 * confidence;
                }
            }
        return denominator > 0 ? weight * sum / denominator : 0;
    }

    float value(const Tensor& image, const Tensor& target, const Tensor& mask,
                GradientResidualWorkspace& workspace, float weight = 1.8f) {
        auto gradient = Tensor::zeros_like(image);
        return gradient_residual_loss_gradient(image, target, mask, gradient, weight, workspace).item<float>();
    }

    void real_scene(Scene& scene) {
        param::TrainingParameters params;
        params.dataset.data_path = std::filesystem::path(std::getenv("LFS_THIN_STRUCTURE_TEST_IMAGE")).parent_path().parent_path();
        params.dataset.output_path = std::getenv("LFS_THIN_STRUCTURE_TEST_OUTPUT");
        const auto loaded = lfs::training::loadTrainingDataIntoScene(params, scene);
        if (!loaded)
            throw std::runtime_error(loaded.error());
    }
} // namespace

namespace lfs::training {
    struct TrainerGradientResidualTestAccess {
        static bool allocated(const Trainer& trainer) {
            return trainer.gradient_residual_workspace_.partial.is_valid() ||
                   trainer.gradient_residual_workspace_.totals.is_valid() ||
                   trainer.gradient_residual_workspace_.loss.is_valid();
        }
        struct FinishedLoss {
            Tensor loss;
            Tensor grad_corrected;
            Tensor grad_raw;
        };
        // Adds the raw-render terms the training step applies after the appearance backward.
        template <typename Result>
        static std::expected<FinishedLoss, std::string> finish(Trainer& trainer, const Result& result,
                                                               const param::OptimizationParameters& params) {
            if (!result)
                return std::unexpected(result.error());
            FinishedLoss finished{.loss = result->loss, .grad_corrected = result->grad_corrected};
            if (!result->raw_gradient && !result->raw_residual)
                return finished;
            finished.grad_raw = Tensor::zeros_like(result->grad_corrected);
            if (result->raw_gradient)
                lfs::training::kernels::accumulate_decoupled_raw_gradient(*result->raw_gradient, finished.grad_raw);
            if (result->raw_residual)
                finished.loss = finished.loss + gradient_residual_loss_gradient(
                                                    result->raw_residual->raw, result->raw_residual->target,
                                                    result->raw_residual->pixel_weight, finished.grad_raw,
                                                    params.gradient_loss_weight, trainer.gradient_residual_workspace_);
            return finished;
        }
        static auto loss(Trainer& trainer, const Tensor& image, const Tensor& target,
                         const param::OptimizationParameters& params, const Tensor& raw, int iteration) {
            return finish(trainer, trainer.compute_photometric_loss_with_gradient(image, target, params, raw, iteration),
                          params);
        }
        static auto masked(Trainer& trainer, const Tensor& image, const Tensor& target,
                           const Tensor& mask, const param::OptimizationParameters& params,
                           const Tensor& raw, const Tensor& ridge, int iteration) {
            return finish(trainer,
                          trainer.compute_photometric_loss_with_mask(image, target, mask, {}, {}, params, raw, ridge,
                                                                     iteration),
                          params);
        }
    };
} // namespace lfs::training

TEST(GradientResidual, ZeroWeightIdenticalInputAndEmptyDomains) {
    if (!has_real_data())
        GTEST_SKIP() << "set real-image and output paths";
    auto image = real_crop(), target = real_crop(681), gradient = image.clone();
    const auto original = gradient.clone();
    GradientResidualWorkspace workspace;
    EXPECT_FALSE(gradient_residual_loss_gradient(image, target, {}, gradient, 0, workspace).is_valid());
    exact(gradient, original);
    EXPECT_FALSE(workspace.partial.is_valid());
    EXPECT_FALSE(workspace.totals.is_valid());
    EXPECT_FALSE(workspace.loss.is_valid());
    for (const Tensor& mask : {Tensor{}, Tensor::zeros({SIDE, SIDE}, Device::CUDA)}) {
        auto zero = Tensor::zeros_like(image);
        auto loss = gradient_residual_loss_gradient(image, image, mask, zero, 1.8f, workspace);
        EXPECT_EQ(loss.item<float>(), 0);
        EXPECT_EQ(zero.abs().max().item<float>(), 0);
    }
    auto tiny = image.slice(1, 0, 1).slice(2, 0, 2).contiguous();
    auto zero = Tensor::zeros_like(tiny);
    EXPECT_EQ(gradient_residual_loss_gradient(tiny, tiny, {}, zero, 1.8f, workspace).item<float>(), 0);
    EXPECT_EQ(zero.abs().max().item<float>(), 0);
}

TEST(GradientResidual, RealCropMatchesSignedCpuReferenceAndByteTargets) {
    if (!has_real_data())
        GTEST_SKIP() << "set real-image and output paths";
    const auto image = real_crop(), target = real_crop(681);
    auto mask = Tensor::full({SIDE, SIDE}, .4f, Device::CUDA);
    mask.slice(0, 10, 13).slice(1, 11, 14).fill_(0);
    GradientResidualWorkspace workspace;
    const auto weights = mask.cpu().to_vector();
    const double reference = cpu_loss(image.cpu().to_vector(), target.cpu().to_vector(), weights, 1.8f);
    EXPECT_NEAR(value(image, target, mask, workspace), reference, 2e-7);
    const auto byte_target = (target * 255.0f).to(DataType::UInt8);
    const auto rounded_target = byte_target.to(DataType::Float32) / 255.0f;
    EXPECT_NEAR(value(image, byte_target, mask, workspace), value(image, rounded_target, mask, workspace), 2e-7);
    const auto opposite = target * 2.0f - image;
    EXPECT_GT(value(opposite, image, {}, workspace), value(target, image, {}, workspace));
    const auto binary = mask > 0.0f;
    EXPECT_NEAR(value(image, target, binary, workspace), value(image, target, binary.to(DataType::UInt8), workspace), 1e-7);
}

TEST(GradientResidual, FiniteDifferencesWithSoftMaskAndBoundaryGather) {
    if (!has_real_data())
        GTEST_SKIP() << "set real-image and output paths";
    const auto image = real_crop(), target = real_crop(681);
    const auto pixels = image.cpu().to_vector();
    auto mask = Tensor::full({SIDE, SIDE}, .7f, Device::CUDA);
    mask.slice(0, 10, 13).slice(1, 11, 14).fill_(0);
    GradientResidualWorkspace workspace;
    auto gradient = Tensor::zeros_like(image);
    static_cast<void>(gradient_residual_loss_gradient(image, target, mask, gradient, 1.8f, workspace));
    const auto analytical = gradient.cpu().to_vector();
    // At 0.0005, loss changes approach single-precision output resolution.
    constexpr float epsilon = .002f;
    for (const size_t index : {size_t{0}, size_t{16 * SIDE + 16}, size_t{PIXELS + 14 * SIDE + 17}, size_t{2 * PIXELS + 18 * SIDE + 15}, size_t{11 * SIDE + 12}}) {
        auto plus = pixels, minus = pixels;
        plus[index] += epsilon;
        minus[index] -= epsilon;
        const auto a = Tensor::from_vector(plus, image.shape(), Device::CUDA);
        const auto b = Tensor::from_vector(minus, image.shape(), Device::CUDA);
        const float numerical = (value(a, target, mask, workspace) - value(b, target, mask, workspace)) / (2 * epsilon);
        EXPECT_NEAR(analytical[index], numerical, 4e-6f + .01f * std::abs(numerical));
    }
    EXPECT_EQ(analytical[11 * SIDE + 12], 0);
}

TEST(GradientResidual, TrainerOffPreStartAndExposureRouting) {
    if (!has_real_data())
        GTEST_SKIP() << "set real-image and output paths";
    using lfs::training::TrainerGradientResidualTestAccess;
    auto image = real_crop(), target = real_crop(681), raw = real_crop(682);
    Scene scene;
    real_scene(scene);
    lfs::training::Trainer trainer(scene);
    for (const float lambda : {0.0f, .22f}) {
        for (const Tensor& raw_input : {Tensor{}, raw}) {
            param::OptimizationParameters params;
            params.lambda_dssim = lambda;
            const auto baseline = TrainerGradientResidualTestAccess::loss(trainer, image, target, params, raw_input, 2000);
            ASSERT_TRUE(baseline);
            const auto base_loss = baseline->loss.clone(), base_corrected = baseline->grad_corrected.clone();
            const auto base_raw = baseline->grad_raw.is_valid() ? baseline->grad_raw.clone() : Tensor{};
            params.gradient_loss_weight = 1.8f;
            const auto before = TrainerGradientResidualTestAccess::loss(trainer, image, target, params, raw_input, 1999);
            ASSERT_TRUE(before);
            exact(before->loss, base_loss);
            exact(before->grad_corrected, base_corrected);
            exact(before->grad_raw, base_raw);
            if (lambda == 0 && !raw_input.is_valid())
                EXPECT_FALSE(TrainerGradientResidualTestAccess::allocated(trainer));
            const auto active = TrainerGradientResidualTestAccess::loss(trainer, image, target, params, raw_input, 2000);
            ASSERT_TRUE(active);
            auto expected = Tensor::zeros_like(image);
            GradientResidualWorkspace workspace;
            const auto term = gradient_residual_loss_gradient(raw_input.is_valid() ? raw_input : image, target, {}, expected, 1.8f, workspace);
            EXPECT_NEAR(active->loss.item<float>(), base_loss.item<float>() + term.item<float>(), 1e-6);
            const auto actual = (raw_input.is_valid() ? active->grad_raw : active->grad_corrected).cpu().to_vector();
            const auto original = (raw_input.is_valid() ? base_raw : base_corrected).is_valid() ? (raw_input.is_valid() ? base_raw : base_corrected).cpu().to_vector() : std::vector<float>(3 * PIXELS, 0);
            const auto derivative = expected.cpu().to_vector();
            for (size_t i = 0; i < actual.size(); ++i)
                EXPECT_NEAR(actual[i], original[i] + derivative[i], 2e-7);
            if (raw_input.is_valid())
                exact(active->grad_corrected, base_corrected);
            else
                EXPECT_FALSE(active->grad_raw.is_valid());
        }
    }
}

TEST(GradientResidual, MaskedTermUsesBaseConfidenceWithRidgeAndAlphaModes) {
    if (!has_real_data())
        GTEST_SKIP() << "set real-image and output paths";
    using lfs::training::TrainerGradientResidualTestAccess;
    const auto image = real_crop(), target = real_crop(681), raw = real_crop(682);
    auto mask = Tensor::full({SIDE, SIDE}, .3f, Device::CUDA);
    mask.slice(0, 12, 15).slice(1, 12, 15).fill_(0);
    Scene scene;
    real_scene(scene);
    lfs::training::Trainer trainer(scene);
    for (const auto mode : {param::MaskMode::Segment, param::MaskMode::AlphaConsistent}) {
        for (const Tensor& ridge : {Tensor{}, Tensor::ones({SIDE, SIDE}, Device::CUDA)}) {
            param::OptimizationParameters params;
            params.mask_mode = mode;
            params.thin_structure_weight = .5f;
            const auto baseline = TrainerGradientResidualTestAccess::masked(trainer, image, target, mask, params, raw, ridge, 2000);
            ASSERT_TRUE(baseline);
            const auto corrected = baseline->grad_corrected.clone(), base_raw = baseline->grad_raw.clone();
            const float old_loss = baseline->loss.item<float>();
            params.gradient_loss_weight = 1.8f;
            const auto active = TrainerGradientResidualTestAccess::masked(trainer, image, target, mask, params, raw, ridge, 2000);
            ASSERT_TRUE(active);
            exact(active->grad_corrected, corrected);
            auto expected = Tensor::zeros_like(raw);
            GradientResidualWorkspace workspace;
            const auto term = gradient_residual_loss_gradient(raw, target, mode == param::MaskMode::Segment ? mask : Tensor{}, expected, 1.8f, workspace);
            EXPECT_NEAR(active->loss.item<float>(), old_loss + term.item<float>(), 1e-6);
            const auto actual = active->grad_raw.cpu().to_vector(), base = base_raw.cpu().to_vector(), extra = expected.cpu().to_vector();
            for (size_t i = 0; i < actual.size(); ++i)
                EXPECT_NEAR(actual[i], base[i] + extra[i], 2e-7);
        }
    }
}

TEST(GradientResidual, ParameterJsonCliBoundsAndProjectRoundTrip) {
    if (!has_real_data())
        GTEST_SKIP() << "set real-image and output paths";
    for (const auto* strategy : {"mrnf", "mcmc", "igs+"}) {
        auto params = param::OptimizationParameters::defaults_for_strategy(strategy);
        EXPECT_FLOAT_EQ(params.gradient_loss_weight, param::is_mrnf_strategy(strategy) ? 1.8f : 0);
        for (const float value : {0.0f, 1.8f, 8.0f}) {
            params.gradient_loss_weight = value;
            EXPECT_FLOAT_EQ(param::OptimizationParameters::from_json(params.to_json()).gradient_loss_weight, value);
            EXPECT_TRUE(params.validate().empty());
        }
        for (const float invalid : {-.1f, 8.1f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            params.gradient_loss_weight = invalid;
            EXPECT_FALSE(params.validate().empty());
        }
    }
    const auto* output = std::getenv("LFS_THIN_STRUCTURE_TEST_OUTPUT");
    const auto data = std::filesystem::path(std::getenv("LFS_THIN_STRUCTURE_TEST_IMAGE")).parent_path().parent_path().string();
    for (const auto* number : {"0", "1.8", "8"}) {
        const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data.c_str(), "--output-path", output, "--log-file", "/dev/null", "--gradient-loss-weight", number};
        const auto parsed = args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        param::TrainingParameters target;
        target.optimization.gradient_loss_weight = 2;
        param::apply_explicit_training_overrides(target, (*parsed)->overrides);
        EXPECT_FLOAT_EQ(target.optimization.gradient_loss_weight, std::stof(number));
    }
    using namespace lfs::io::project;
    using namespace lfs::test::licht;
    auto document = require_result(ProjectDocument::create(fixed_uuid(4237), 1'700'000'000'000'000'000));
    auto params = require_result(document.parameters().snapshot());
    params.mrnf_current.gradient_loss_weight = 2.3f;
    params.mrnf_session.gradient_loss_weight = 2.3f;
    require_status(document.edit_parameters().set_snapshot(params));
    ProjectDocumentSaveOptions options;
    options.file_uuid = fixed_uuid(4238);
    options.disk_reserve_bytes = 0;
    const auto path = std::filesystem::path(output) / (generate_uuid_v4().to_string() + ".licht");
    std::filesystem::create_directories(path.parent_path());
    static_cast<void>(require_result(document.save(path, options)));
    const auto restored = require_result(ProjectDocument::open(path));
    EXPECT_FLOAT_EQ(require_result(restored.parameters().snapshot()).active_optimization().gradient_loss_weight, 2.3f);
    std::filesystem::remove(path);
}

// The crop box loss report evaluates the residual without a gradient; it must equal the training call.
TEST(GradientResidual, LossOnlyMatchesTheTrainingLoss) {
    Tensor::manual_seed(7);
    const auto image = Tensor::rand({3, 40, 56}, Device::CUDA);
    const auto target = Tensor::rand({3, 40, 56}, Device::CUDA);
    auto region = Tensor::zeros({40, 56}, Device::CUDA);
    region.slice(0, 8, 30).slice(1, 10, 44).fill_(1.0f);
    GradientResidualWorkspace training, report;
    auto gradient = Tensor::zeros_like(image);
    for (const auto& weights : {region, Tensor{}}) {
        const float trained = gradient_residual_loss_gradient(image, target, weights, gradient, 1.8f, training).item<float>();
        EXPECT_EQ(gradient_residual_loss(image, target, weights, 1.8f, report).item<float>(), trained);
    }
    EXPECT_FALSE(gradient_residual_loss(image, target, region, 0.0f, report).is_valid());
}

TEST(GradientResidual, OverlapContextReceivesTheOwnedSobelGradient) {
    constexpr int center = 16 * SIDE + 16;
    std::vector<float> values(3 * PIXELS, .25f), measure(PIXELS);
    values[center + 1] = .75f;
    measure[center] = 1;
    const auto prediction = Tensor::from_vector(values, {3, SIDE, SIDE}, Device::CUDA);
    const auto target = Tensor::full(prediction.shape(), .25f, Device::CUDA);
    const auto valid = Tensor::ones({SIDE, SIDE}, Device::CUDA);
    const auto weight = Tensor::from_vector(measure, {SIDE, SIDE}, Device::CUDA);
    GradientResidualWorkspace workspace;
    auto gradient = Tensor::zeros_like(target);
    const auto loss = gradient_residual_loss_gradient(prediction, target, valid, gradient, 1.f, workspace, weight).item<float>();
    const auto g = gradient.to_vector();
    EXPECT_GT(loss, 0.f);
    EXPECT_GT(g[center + 1], 0.f);
    EXPECT_EQ(g[center - 1], -g[center + 1]);
    EXPECT_EQ(g[center + 2], 0.f);
    gradient.fill_(0.f);
    const auto doubled = gradient_residual_loss_gradient(prediction, target, valid, gradient, 1.f, workspace, weight * 2.f);
    EXPECT_FLOAT_EQ(doubled.item<float>(), 2 * loss);
    EXPECT_FLOAT_EQ(gradient.to_vector()[center + 1], 2 * g[center + 1]);
}

TEST(GradientResidual, HaarDetailLossFiniteDifferencesZeroDcOddDimsAndMeasure) {
    // 1. Constant white (1.0) prediction vs constant white target -> exact zero loss and zero gradient.
    {
        constexpr int h = 36, w = 36;
        const auto white = Tensor::ones({3, h, w}, Device::CUDA);
        auto grad = Tensor::zeros_like(white);
        GradientResidualWorkspace ws;
        const auto loss = haar_detail_loss_gradient(white, white, {}, grad, 1.5f, ws);
        ASSERT_TRUE(loss.is_valid());
        EXPECT_FLOAT_EQ(loss.item<float>(), 0.0f);
        EXPECT_FLOAT_EQ(grad.abs().max().item<float>(), 0.0f);

        // Even against a textured target, a flat constant white region (gradient of DC = 0) has exact 0 gradient.
        Tensor::manual_seed(11);
        const auto textured = Tensor::rand({3, h, w}, Device::CUDA);
        grad.zero_();
        const auto flat_loss = haar_detail_loss_gradient(white, textured, {}, grad, 1.5f, ws);
        ASSERT_TRUE(flat_loss.is_valid());
        EXPECT_GT(flat_loss.item<float>(), 0.0f);
        EXPECT_FLOAT_EQ(grad.abs().max().item<float>(), 0.0f);
    }

    // 2. Finite-difference gradient check on odd dimensions (35x37) with UInt8 mask + Float32 measure (2 octaves).
    {
        constexpr int h = 35, w = 37;
        constexpr int pix = h * w;
        Tensor::manual_seed(42);
        const auto pred = Tensor::rand({3, h, w}, Device::CUDA);
        const auto tgt = Tensor::rand({3, h, w}, Device::CUDA);
        std::vector<int> mask_host(pix, 255);
        for (int y = 4; y < 8; ++y)
            for (int x = 6; x < 10; ++x)
                mask_host[y * w + x] = 0;
        const auto mask_u8 = Tensor::from_vector(mask_host, {h, w}, Device::CUDA).to(DataType::UInt8);
        const auto measure = Tensor::full({h, w}, 0.65f, Device::CUDA);

        GradientResidualWorkspace ws;
        auto grad = Tensor::zeros_like(pred);
        const auto base_loss = haar_detail_loss_gradient(pred, tgt, mask_u8, grad, 1.5f, ws, measure);
        ASSERT_TRUE(base_loss.is_valid());
        EXPECT_TRUE(std::isfinite(base_loss.item<float>()));
        const auto analytical = grad.cpu().to_vector();
        const auto pixels = pred.cpu().to_vector();

        constexpr float eps = 1e-3f;
        const std::array<size_t, 5> probes = {
            static_cast<size_t>(16 * w + 18),
            static_cast<size_t>(pix + 17 * w + 19),
            static_cast<size_t>(2 * pix + 14 * w + 21),
            static_cast<size_t>(5 * w + 7),      // inside masked-out hole -> must be 0
            static_cast<size_t>((h - 1) * w + 5) // odd trailing row -> must be 0
        };
        for (const size_t idx : probes) {
            auto plus = pixels, minus = pixels;
            plus[idx] += eps;
            minus[idx] -= eps;
            auto gp = Tensor::zeros_like(pred);
            auto gm = Tensor::zeros_like(pred);
            const float lp = haar_detail_loss_gradient(
                                 Tensor::from_vector(plus, pred.shape(), Device::CUDA), tgt, mask_u8, gp, 1.5f, ws, measure)
                                 .item<float>();
            const float lm = haar_detail_loss_gradient(
                                 Tensor::from_vector(minus, pred.shape(), Device::CUDA), tgt, mask_u8, gm, 1.5f, ws, measure)
                                 .item<float>();
            const float numerical = (lp - lm) / (2.0f * eps);
            EXPECT_NEAR(analytical[idx], numerical, 5e-5f + 0.02f * std::abs(numerical)) << "idx=" << idx;
        }
        EXPECT_FLOAT_EQ(analytical[5 * w + 7], 0.0f);
        EXPECT_FLOAT_EQ(analytical[(h - 1) * w + 5], 0.0f);
    }
}

TEST(GradientResidual, HaarDetailLossSignedMixThreeOctavesFiniteDiffAndFlatMudGradient) {
    // 1. Constant white vs constant white stays exact zero loss & gradient; flat grey vs textured
    //    target receives a strong non-zero phase-locked gradient (solving flat-mud gradient vanishing).
    {
        constexpr int h = 64, w = 64;
        const auto white = Tensor::ones({3, h, w}, Device::CUDA);
        auto grad = Tensor::zeros_like(white);
        GradientResidualWorkspace ws;
        const auto zero_loss = haar_detail_loss_gradient(white, white, {}, grad, 1.5f, ws, {}, 0.55f);
        ASSERT_TRUE(zero_loss.is_valid());
        EXPECT_FLOAT_EQ(zero_loss.item<float>(), 0.0f);
        EXPECT_FLOAT_EQ(grad.abs().max().item<float>(), 0.0f);

        Tensor::manual_seed(17);
        const auto textured = Tensor::rand({3, h, w}, Device::CUDA);
        const auto flat = Tensor::full({3, h, w}, 0.5f, Device::CUDA);
        grad.zero_();
        const auto mud_loss = haar_detail_loss_gradient(flat, textured, {}, grad, 1.5f, ws, {}, 0.55f);
        ASSERT_TRUE(mud_loss.is_valid());
        EXPECT_GT(mud_loss.item<float>(), 0.0f);
        EXPECT_GT(grad.abs().max().item<float>(), 1e-4f);
    }

    // 2. Finite-difference gradient check across all 3 octaves (67x71 -> 33x35 -> 16x17 -> 8x8)
    //    with odd dimensions, masked-out hole, and Float32 measure.
    {
        constexpr int h = 67, w = 71;
        constexpr int pix = h * w;
        Tensor::manual_seed(99);
        const auto pred = Tensor::rand({3, h, w}, Device::CUDA);
        const auto tgt = Tensor::rand({3, h, w}, Device::CUDA);
        std::vector<int> mask_host(pix, 255);
        for (int y = 8; y < 16; ++y)
            for (int x = 10; x < 18; ++x)
                mask_host[y * w + x] = 0;
        const auto mask_u8 = Tensor::from_vector(mask_host, {h, w}, Device::CUDA).to(DataType::UInt8);
        const auto measure = Tensor::full({h, w}, 0.8f, Device::CUDA);

        GradientResidualWorkspace ws;
        auto grad = Tensor::zeros_like(pred);
        const auto base_loss = haar_detail_loss_gradient(pred, tgt, mask_u8, grad, 1.5f, ws, measure, 0.55f);
        ASSERT_TRUE(base_loss.is_valid());
        EXPECT_TRUE(std::isfinite(base_loss.item<float>()));
        const auto analytical = grad.cpu().to_vector();
        const auto pixels = pred.cpu().to_vector();

        constexpr float eps = 1e-3f;
        const std::array<size_t, 6> probes = {
            static_cast<size_t>(32 * w + 36),
            static_cast<size_t>(pix + 34 * w + 38),
            static_cast<size_t>(2 * pix + 28 * w + 41),
            static_cast<size_t>(20 * w + 24),
            static_cast<size_t>(11 * w + 13),      // inside masked-out hole -> must be 0
            static_cast<size_t>((h - 1) * w + 11), // odd trailing row -> must be 0
        };
        for (const size_t idx : probes) {
            auto plus = pixels, minus = pixels;
            plus[idx] += eps;
            minus[idx] -= eps;
            auto gp = Tensor::zeros_like(pred);
            auto gm = Tensor::zeros_like(pred);
            const float lp = haar_detail_loss_gradient(
                                 Tensor::from_vector(plus, pred.shape(), Device::CUDA), tgt, mask_u8, gp, 1.5f, ws, measure, 0.55f)
                                 .item<float>();
            const float lm = haar_detail_loss_gradient(
                                 Tensor::from_vector(minus, pred.shape(), Device::CUDA), tgt, mask_u8, gm, 1.5f, ws, measure, 0.55f)
                                 .item<float>();
            const float numerical = (lp - lm) / (2.0f * eps);
            EXPECT_NEAR(analytical[idx], numerical, 5e-5f + 0.02f * std::abs(numerical)) << "idx=" << idx;
        }
        EXPECT_FLOAT_EQ(analytical[11 * w + 13], 0.0f);
        EXPECT_FLOAT_EQ(analytical[(h - 1) * w + 11], 0.0f);
    }
}

TEST(GradientResidual, ContrastDeficitErrorMapBoostsBlurAndRespectsMask) {
    constexpr int h = 24, w = 24;
    constexpr int pix = h * w;
    // Target has crisp checkerboard texture; pred is flat gray (maximum contrast deficit).
    std::vector<float> tgt_host(3 * pix, 0.2f);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                tgt_host[c * pix + y * w + x] = ((x + y) % 2 == 0) ? 0.9f : 0.1f;
    const auto tgt = Tensor::from_vector(tgt_host, {3, h, w}, Device::CUDA);
    const auto flat = Tensor::full({3, h, w}, 0.5f, Device::CUDA);
    std::vector<int> mask_host(pix, 1);
    mask_host[12 * w + 12] = 0;
    const auto mask = Tensor::from_vector(mask_host, {h, w}, Device::CUDA).to(DataType::UInt8);

    auto err = Tensor::zeros({h, w}, Device::CUDA);
    add_contrast_deficit_error_map(flat, tgt, &mask, err, 0.5f);
    const auto e_flat = err.cpu().to_vector();
    EXPECT_GT(e_flat[6 * w + 6], 0.1f);
    EXPECT_FLOAT_EQ(e_flat[12 * w + 12], 0.0f); // masked out
    EXPECT_FLOAT_EQ(e_flat[0], 0.0f);           // border outside 5x5 interior

    // Identical target & pred -> zero contrast deficit.
    auto err_same = Tensor::zeros({h, w}, Device::CUDA);
    add_contrast_deficit_error_map(tgt, tgt, &mask, err_same, 0.5f);
    EXPECT_FLOAT_EQ(err_same.abs().max().item<float>(), 0.0f);
}
