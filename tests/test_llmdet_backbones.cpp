/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/image_io.hpp"
#include "core/nn/models/bert_text.hpp"
#include "core/nn/models/llmdet.hpp"
#include "core/nn/models/llmdet_encoder.hpp"
#include "core/nn/models/sam2.hpp"
#include "core/nn/models/semantic_mask.hpp"
#include "core/nn/models/swin_tiny.hpp"
#include "core/path_utils.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "cuda_backend_test.hpp"
#include "preprocessing/preprocess.hpp"
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <optional>

using namespace lfs::core;
using nn::models::BertText;
using nn::models::LlmDetEncoder;
using nn::models::SwinTiny;

namespace {
    void expect_reference(const Tensor& feature, const nlohmann::json& expected, double& largest_error) {
        ASSERT_EQ(feature.shape(), TensorShape(expected.at("shape").get<std::vector<size_t>>()));
        const auto values = feature.to(Device::CPU).to_vector();
        for (size_t i = 0; i < expected.at("indices").size(); ++i) {
            const auto index = expected.at("indices")[i].get<size_t>();
            ASSERT_LT(index, values.size());
            const auto reference = expected.at("values")[i].get<double>();
            largest_error = std::max(largest_error, std::abs(values[index] - reference));
            EXPECT_NEAR(values[index], reference, 1e-3);
        }
        const double sum = std::accumulate(values.begin(), values.end(), 0.0);
        const double squared = std::inner_product(values.begin(), values.end(), values.begin(), 0.0);
        EXPECT_NEAR(sum / values.size(), expected.at("mean").get<double>(), 1e-4);
        EXPECT_NEAR(squared, expected.at("squared_norm").get<double>(), squared * 1e-4);
    }
} // namespace

TEST(BertTextContract, RejectsMissingWeights) {
    const BertText unloaded;
    const nn::WeightFile missing;
    EXPECT_FALSE(BertText::load(missing, "", Device::CPU));
    EXPECT_FALSE(BertText::load(missing, "", Device::GPU));
    const std::vector<int> tokens{101, 2711, 102}, positions{0, 0, 0};
    std::vector<float> mask(9, 0);
    EXPECT_FALSE(unloaded.encode(tokens, positions, mask));
}

TEST(SwinTinyContract, RejectsMissingWeights) {
    const SwinTiny unloaded;
    const nn::WeightFile missing;
    EXPECT_FALSE(SwinTiny::load(missing, Device::CPU));
    EXPECT_FALSE(SwinTiny::load(missing, Device::GPU));
    EXPECT_FALSE(unloaded.encode(Tensor{}));
}

TEST(LlmDetEncoderContract, RejectsMissingWeights) {
    const LlmDetEncoder unloaded;
    const nn::WeightFile missing;
    EXPECT_FALSE(LlmDetEncoder::load(missing, Device::CPU));
    EXPECT_FALSE(LlmDetEncoder::load(missing, Device::GPU));
    EXPECT_FALSE(unloaded.encode({}, Tensor{}, {}, {}));
}

TEST(LlmDetContract, ResizeGeometryMatchesHuggingFaceAndRejectsTooFewProposals) {
    using nn::models::LlmDet;
    EXPECT_EQ(LlmDet::input_size(1600, 3840), (std::array{555, 1333}));
    EXPECT_EQ(LlmDet::input_size(3840, 1600), (std::array{1333, 555}));
    EXPECT_EQ(LlmDet::input_size(3000, 4000), (std::array{800, 1066}));
    EXPECT_EQ(LlmDet::input_size(800, 1066), (std::array{800, 1066}));
    EXPECT_FALSE(LlmDet::input_size(0, 800));
    EXPECT_FALSE(LlmDet::input_size(60, 3000));
    EXPECT_FALSE(LlmDet::input_size(3000, 60));
    EXPECT_TRUE(LlmDet::input_size(74, 3000));
}

TEST(LlmDetContract, StaysSmallEnoughForWorkerThreadStacks) {
    using nn::models::LlmDet;
    using nn::models::LlmDetDecoder;
    EXPECT_LT(sizeof(BertText), 4096u);
    EXPECT_LT(sizeof(SwinTiny), 4096u);
    EXPECT_LT(sizeof(LlmDetEncoder), 4096u);
    EXPECT_LT(sizeof(LlmDetDecoder), 8192u);
    EXPECT_LT(sizeof(LlmDet), 16384u);
}

TEST(LlmDetContract, RejectsMissingWeightsAndUnboundedDescriptions) {
    using nn::models::LlmDet;
    const LlmDet unloaded;
    const nn::WeightFile missing;
    EXPECT_FALSE(LlmDet::load(missing, Device::CPU));
    EXPECT_FALSE(nn::models::LlmDetDecoder::load(missing, Device::GPU));
    EXPECT_FALSE(unloaded.forward(Tensor{}, {}));
    std::vector<std::vector<int>> phrases{{101, 2711, 1012, 102}};
    EXPECT_TRUE(LlmDet::valid_phrases(phrases));
    EXPECT_FALSE(unloaded.encode(phrases));
    phrases.assign(17, phrases.front());
    EXPECT_FALSE(LlmDet::valid_phrases(phrases));
    phrases = {{101, 1012, 1012, 102}};
    EXPECT_FALSE(LlmDet::valid_phrases(phrases));
    phrases = {std::vector<int>(255, 2711), std::vector<int>{101, 2711, 1012, 102}};
    phrases[0].front() = 101;
    phrases[0][253] = 1012;
    phrases[0].back() = 102;
    EXPECT_FALSE(LlmDet::valid_phrases(phrases)); // Context cap is shared across descriptions.
}

TEST(SemanticMaskContract, RejectsInvalidOptionsAndTensorContracts) {
    using namespace nn::models;
    const LlmDet unloaded_detector;
    Sam2 unloaded_sam;
    const LlmDetText empty_text;
    const Tensor cpu_rgb = Tensor::zeros({1, 3, 64, 64}, Device::CPU, DataType::Float32);

    const auto expect_invalid = [](const auto& result) {
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
    };

    expect_invalid(detect_semantic_boxes(unloaded_detector, cpu_rgb, empty_text, 0, 64, nullptr));
    expect_invalid(detect_semantic_boxes(unloaded_detector, cpu_rgb, empty_text, 64, -1, nullptr));
    expect_invalid(detect_semantic_boxes(unloaded_detector, Tensor{}, empty_text, 64, 64, nullptr));
    expect_invalid(detect_semantic_boxes(unloaded_detector, cpu_rgb, empty_text, 64, 64, nullptr));

    for (const float confidence : {0.f, 1.f, -0.25f, std::numeric_limits<float>::quiet_NaN()}) {
        SemanticMaskOptions options;
        options.confidence = confidence;
        expect_invalid(detect_semantic_boxes(unloaded_detector, cpu_rgb, empty_text, 64, 64, nullptr, options));
        expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, cpu_rgb, empty_text, nullptr, options));
    }

    {
        SemanticMaskOptions options;
        options.max_instances = 0;
        expect_invalid(detect_semantic_boxes(unloaded_detector, cpu_rgb, empty_text, 64, 64, nullptr, options));
        expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, cpu_rgb, empty_text, nullptr, options));
    }
    for (const float nms_iou : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
        SemanticMaskOptions options;
        options.nms_iou = nms_iou;
        expect_invalid(detect_semantic_boxes(unloaded_detector, cpu_rgb, empty_text, 64, 64, nullptr, options));
        expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, cpu_rgb, empty_text, nullptr, options));
    }

    expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, Tensor{}, empty_text, nullptr));
    expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, cpu_rgb, empty_text, nullptr));

    const SemanticDetections empty_boxes;
    expect_invalid(segment_semantic_boxes(unloaded_sam, empty_boxes, 0, 64, nullptr));
    expect_invalid(segment_semantic_boxes(unloaded_sam, empty_boxes, 64, 0, nullptr));

    SemanticDetections invalid_box;
    invalid_box.boxes = {{10.f, 10.f, 10.f, 20.f}};
    expect_invalid(segment_semantic_boxes(unloaded_sam, invalid_box, 64, 64, nullptr));
    invalid_box.boxes = {{0.f, 0.f, std::numeric_limits<float>::quiet_NaN(), 20.f}};
    expect_invalid(segment_semantic_boxes(unloaded_sam, invalid_box, 64, 64, nullptr));

    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0) {
        const Tensor bad_rank = Tensor::zeros({3, 64, 64}, Device::CUDA, DataType::Float32);
        const Tensor bad_channels = Tensor::zeros({1, 4, 64, 64}, Device::CUDA, DataType::Float32);
        const Tensor bad_dtype = Tensor::zeros({1, 3, 64, 64}, Device::CUDA, DataType::UInt8);
        expect_invalid(detect_semantic_boxes(unloaded_detector, bad_rank, empty_text, 64, 64, nullptr));
        expect_invalid(detect_semantic_boxes(unloaded_detector, bad_channels, empty_text, 64, 64, nullptr));
        expect_invalid(detect_semantic_boxes(unloaded_detector, bad_dtype, empty_text, 64, 64, nullptr));
        expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, bad_rank, empty_text, nullptr));
        expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, bad_channels, empty_text, nullptr));
        expect_invalid(segment_semantic_frame(unloaded_detector, unloaded_sam, bad_dtype, empty_text, nullptr));
    }
}

TEST(SemanticMaskContract, EmptyDetectionsAndCancellationSkipSam2WithoutCuda) {
    using namespace nn::models;
    Sam2 unloaded_sam;
    int progress_calls = 0;
    const auto empty = segment_semantic_boxes(
        unloaded_sam, SemanticDetections{{}, false}, 640, 268, nullptr,
        [] { return false; }, [&](float) { ++progress_calls; });
    ASSERT_TRUE(empty);
    ASSERT_TRUE(empty->has_value());
    EXPECT_EQ((*empty)->matched_objects, 0);
    EXPECT_FLOAT_EQ((*empty)->quality, 0.f);
    EXPECT_FALSE((*empty)->limited);
    EXPECT_FALSE((*empty)->mask.is_valid());
    EXPECT_FALSE((*empty)->low_res_logits.is_valid());
    EXPECT_EQ(progress_calls, 0);

    const auto empty_limited = segment_semantic_boxes(
        unloaded_sam, SemanticDetections{{}, true}, 640, 268, nullptr);
    ASSERT_TRUE(empty_limited);
    ASSERT_TRUE(empty_limited->has_value());
    EXPECT_TRUE((*empty_limited)->limited);

    const SemanticDetections one_box{{{10.f, 10.f, 50.f, 50.f}}, false};
    const auto cancelled = segment_semantic_boxes(
        unloaded_sam, one_box, 640, 268, nullptr, [] { return true; });
    ASSERT_TRUE(cancelled);
    EXPECT_FALSE(cancelled->has_value());
}

class LlmDetBackboneParity : public ::testing::Test {
protected:
    std::optional<nn::WeightFile> archive;
    void SetUp() override {
        const auto cached = lfs::preprocessing::inspect_cached_model(lfs::preprocessing::CachedModel::LlmDet);
        ASSERT_TRUE(cached);
        if (!cached->present)
            GTEST_SKIP() << "LLMDet model is not installed";
        auto opened = nn::WeightFile::open(cached->path);
        ASSERT_TRUE(opened);
        archive.emplace(std::move(*opened));
    }
};

// The semantic mask helpers take a CUDA stream.
class LlmDetSemanticMask : public LlmDetBackboneParity {
protected:
    std::optional<lfs::test::DefaultGpuBackendForTesting> backend;
    cudaStream_t stream = nullptr;
    void SetUp() override {
        LlmDetBackboneParity::SetUp();
        if (IsSkipped() || HasFatalFailure())
            return;
        if (!gpu_backend_available(GpuBackend::CUDA))
            GTEST_SKIP() << "CUDA device unavailable";
        backend.emplace(GpuBackend::CUDA);
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    }
    void TearDown() override {
        if (!stream)
            return;
        release_cuda_stream(stream);
        EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
        stream = nullptr;
    }
};

TEST_F(LlmDetBackboneParity, RealPeopleImageDistinguishesPresentAndAbsentCategories) {
    auto model = nn::models::LlmDet::load(*archive, Device::GPU);
    ASSERT_TRUE(model);
    auto [pixels, width, height, channels] = load_image(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/semantic_people.png");
    ASSERT_EQ(channels, 3);
    std::vector<float> rgb(size_t(width) * height * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = pixels[i] / 255.f;
    free_image(pixels);
    const auto image = Tensor::from_vector(rgb, {1, size_t(height), size_t(width), 3}, Device::CPU)
                           .to(Device::GPU)
                           .permute({0, 3, 1, 2})
                           .contiguous();
    for (const int token : {2711, 2482, 3899, 3712}) {
        const std::vector<std::vector<int>> phrases{{101, token, 1012, 102}};
        auto text = model->encode(phrases);
        ASSERT_TRUE(text);
        auto predictions = model->forward(image, *text);
        ASSERT_TRUE(predictions);
        const auto logits = predictions->logits.to(Device::CPU).to_vector();
        const size_t length = text->positions.size();
        float score = 0;
        for (size_t i = 0; i < 900; ++i)
            score = std::max(score, 1.f / (1.f + std::exp(-logits[i * length + 1])));
        SCOPED_TRACE("BERT category token " + std::to_string(token));
        // Official LLMDet Tiny detection threshold; absent classes must not
        // generate image-wide SAM proposals on this real two-person frame.
        if (token == 2711)
            EXPECT_GT(score, .4f);
        else
            EXPECT_LT(score, .4f);
    }
}

TEST_F(LlmDetSemanticMask, SemanticMaskFrameParityMatchesPresentAndSkipsSamOnAbsent) {
    auto sam_weights = lfs::preprocessing::ensure_sam2_video_weights(false);
    if (!sam_weights)
        GTEST_SKIP() << "Cached SAM2 weights absent";
    CUDAStreamGuard guard(stream);
    auto detector = nn::models::LlmDet::load(*archive, Device::CUDA);
    ASSERT_TRUE(detector);
    auto sam = nn::models::Sam2::load(*sam_weights, Device::CUDA, DataType::Float32);
    ASSERT_TRUE(sam);
    sam->set_encoder_dtype(DataType::Float16);

    auto [pixels, width, height, channels] = load_image(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/semantic_people.png");
    ASSERT_EQ(channels, 3);
    std::vector<float> rgb(size_t(width) * height * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = pixels[i] / 255.f;
    free_image(pixels);
    const auto image = Tensor::from_vector(rgb, {1, size_t(height), size_t(width), 3}, Device::CPU)
                           .to(Device::CUDA)
                           .permute({0, 3, 1, 2})
                           .contiguous();

    const std::vector<std::vector<int>> absent_phrases{{101, 2482, 1012, 102}}; // car
    auto absent_text = detector->encode(absent_phrases);
    ASSERT_TRUE(absent_text);
    int sam_encodes = 0;
    const auto absent = nn::models::segment_semantic_frame(
        *detector, *sam, image, *absent_text, stream, {}, {}, {}, true, [&] { ++sam_encodes; });
    ASSERT_TRUE(absent) << absent.error().detail();
    ASSERT_TRUE(absent->has_value());
    EXPECT_EQ((*absent)->matched_objects, 0);
    EXPECT_FLOAT_EQ((*absent)->quality, 0.f);
    EXPECT_FALSE((*absent)->limited);
    EXPECT_FALSE((*absent)->mask.is_valid());
    EXPECT_FALSE((*absent)->low_res_logits.is_valid());
    EXPECT_EQ(sam_encodes, 0);

    const std::vector<std::vector<int>> person_phrases{{101, 2711, 1012, 102}}; // person
    auto person_text = detector->encode(person_phrases);
    ASSERT_TRUE(person_text);

    const auto cancelled = nn::models::segment_semantic_frame(
        *detector, *sam, image, *person_text, stream, {}, [] { return true; }, {}, true, [&] { ++sam_encodes; });
    ASSERT_TRUE(cancelled);
    EXPECT_FALSE(cancelled->has_value());
    EXPECT_EQ(sam_encodes, 0);

    int progress_steps = 0;
    const auto present = nn::models::segment_semantic_frame(
        *detector, *sam, image, *person_text, stream, {}, {}, [&](float) { ++progress_steps; }, true, [&] { ++sam_encodes; });
    ASSERT_TRUE(present) << present.error().detail();
    ASSERT_TRUE(present->has_value());
    EXPECT_EQ(sam_encodes, 1);
    EXPECT_GE((*present)->matched_objects, 2);
    EXPECT_EQ(progress_steps, (*present)->matched_objects);
    EXPECT_FALSE((*present)->limited);
    EXPECT_GT((*present)->quality, nn::models::kSam2MinIou);
    ASSERT_TRUE((*present)->mask.is_valid());
    ASSERT_EQ((*present)->mask.shape(), TensorShape({1, size_t(height), size_t(width)}));
    ASSERT_EQ((*present)->mask.device(), Device::CUDA);
    ASSERT_EQ((*present)->mask.dtype(), DataType::Float32);
    ASSERT_TRUE((*present)->low_res_logits.is_valid());
    ASSERT_EQ((*present)->low_res_logits.shape(), TensorShape({1, 256, 256}));

    const auto mask_values = (*present)->mask.to(Device::CPU).contiguous();
    const auto low_res_values = (*present)->low_res_logits.to(Device::CPU).contiguous();
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const auto mask_span = std::span(mask_values.ptr<float>(), mask_values.numel());
    EXPECT_TRUE(std::ranges::all_of(mask_span, [](float v) { return v == 0.f || v == 1.f; }));
    EXPECT_FLOAT_EQ(mask_span[100 * width + 275], 1.f); // Left person's face.
    EXPECT_FLOAT_EQ(mask_span[120 * width + 520], 1.f); // Right person's face.
    EXPECT_FLOAT_EQ(mask_span[174 * width + 485], 1.f); // Left person's raised hand.
    EXPECT_FLOAT_EQ(mask_span[60 * width + 20], 0.f);   // Background lamp.
    const auto low_span = std::span(low_res_values.ptr<float>(), low_res_values.numel());
    EXPECT_TRUE(std::ranges::all_of(low_span, [](float v) { return std::isfinite(v) && v >= -32.f && v <= 32.f; }));

    // Fast single-pass mode reusing cached SAM2 embeddings (e.g. SLAM keyframe masking).
    nn::models::SemanticMaskOptions fast_options;
    fast_options.refine_boxes = false;
    const auto fast = nn::models::segment_semantic_frame(
        *detector, *sam, image, *person_text, stream, fast_options, {}, {}, false, [&] { ++sam_encodes; });
    ASSERT_TRUE(fast) << fast.error().detail();
    ASSERT_TRUE(fast->has_value());
    EXPECT_EQ(sam_encodes, 1);
    EXPECT_GE((*fast)->matched_objects, 2);
    const auto fast_mask = (*fast)->mask.to(Device::CPU).contiguous();
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_FLOAT_EQ(fast_mask.ptr<float>()[100 * width + 275], 1.f);
    EXPECT_FLOAT_EQ(fast_mask.ptr<float>()[120 * width + 520], 1.f);
    EXPECT_FLOAT_EQ(fast_mask.ptr<float>()[60 * width + 20], 0.f);
}

TEST_F(LlmDetSemanticMask, Float16MatchesFloat32BoxesScoresAndAbsentCategories) {
    CUDAStreamGuard guard(stream);
    auto fp32 = nn::models::LlmDet::load(*archive, Device::CUDA, DataType::Float32);
    ASSERT_TRUE(fp32) << fp32.error().detail();
    auto fp16 = nn::models::LlmDet::load(*archive, Device::CUDA, DataType::Float16);
    ASSERT_TRUE(fp16) << fp16.error().detail();
    EXPECT_EQ(fp32->compute_dtype(), DataType::Float32);
    EXPECT_EQ(fp16->compute_dtype(), DataType::Float16);
    EXPECT_LT(fp16->weights_bytes(), fp32->weights_bytes());

    auto [pixels, width, height, channels] = load_image(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/semantic_people.png");
    ASSERT_EQ(channels, 3);
    std::vector<float> rgb(size_t(width) * height * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = pixels[i] / 255.f;
    free_image(pixels);
    const auto image = Tensor::from_vector(rgb, {1, size_t(height), size_t(width), 3}, Device::CPU)
                           .to(Device::CUDA)
                           .permute({0, 3, 1, 2})
                           .contiguous();

    const auto box_iou = [](const std::array<float, 4>& a, const std::array<float, 4>& b) {
        const float inter = std::max(0.f, std::min(a[2], b[2]) - std::max(a[0], b[0])) *
                            std::max(0.f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
        const float area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]);
        return inter / std::max(area - inter, 1e-9f);
    };

    const std::vector<std::vector<int>> person_phrases{{101, 2711, 1012, 102}};
    auto text32 = fp32->encode(person_phrases);
    auto text16 = fp16->encode(person_phrases);
    ASSERT_TRUE(text32 && text16);

    auto raw32 = nn::models::detect_semantic_raw(*fp32, image, *text32, width, height, stream);
    auto raw16 = nn::models::detect_semantic_raw(*fp16, image, *text16, width, height, stream);
    ASSERT_TRUE(raw32) << raw32.error().detail();
    ASSERT_TRUE(raw16) << raw16.error().detail();

    // Arena must stay compact after forward (well below 256 MiB for 1333x558).
    EXPECT_GT(fp16->arena_bytes(), 0u);
    EXPECT_LT(fp16->arena_bytes(), size_t(256) << 20);

    auto det32 = nn::models::filter_semantic_detections(*raw32);
    auto det16 = nn::models::filter_semantic_detections(*raw16);
    ASSERT_TRUE(det32 && det16);
    ASSERT_GE(det32->boxes.size(), 2u);
    ASSERT_EQ(det16->boxes.size(), det32->boxes.size());

    const auto best_score_for_box = [&](const nn::models::SemanticRawDetections& raw, const std::array<float, 4>& target) {
        float best = -1.f;
        for (const auto& c : raw.candidates) {
            if (box_iou(c.box, target) > 0.99f)
                best = std::max(best, c.score);
        }
        return best;
    };

    for (size_t i = 0; i < det32->boxes.size(); ++i) {
        const auto& b32 = det32->boxes[i];
        const auto& b16 = det16->boxes[i];
        for (int axis = 0; axis < 4; ++axis)
            EXPECT_LT(std::abs(b16[axis] - b32[axis]), 1.5f) << "box[" << i << "] axis " << axis;
        EXPECT_GT(box_iou(b16, b32), 0.99f) << "box[" << i << "]";
        const float s32 = best_score_for_box(*raw32, b32);
        const float s16 = best_score_for_box(*raw16, b16);
        EXPECT_GT(s32, 0.4f);
        EXPECT_GT(s16, 0.4f);
        EXPECT_LT(std::abs(s16 - s32), 0.02f) << "box[" << i << "]";
    }

    // Raw cache filtering must reproduce detect_semantic_boxes exactly across thresholds.
    for (const float threshold : {0.25f, 0.4f, 0.6f}) {
        nn::models::SemanticMaskOptions opts;
        opts.confidence = threshold;
        auto filtered = nn::models::filter_semantic_detections(*raw16, opts);
        auto direct = nn::models::detect_semantic_boxes(*fp16, image, *text16, width, height, stream, opts);
        ASSERT_TRUE(filtered && direct);
        EXPECT_EQ(filtered->boxes, direct->boxes);
        EXPECT_EQ(filtered->limited, direct->limited);
    }

    // Absent categories must remain below 0.4 in FP16.
    for (const int token : {2482, 3899, 3712}) {
        const std::vector<std::vector<int>> phrases{{101, token, 1012, 102}};
        auto text = fp16->encode(phrases);
        ASSERT_TRUE(text);
        auto raw = nn::models::detect_semantic_raw(*fp16, image, *text, width, height, stream);
        ASSERT_TRUE(raw) << raw.error().detail();
        const float top = raw->candidates.empty() ? 0.f : raw->candidates.front().score;
        SCOPED_TRACE("FP16 absent BERT category token " + std::to_string(token));
        EXPECT_LT(top, 0.4f);
    }
}

TEST_F(LlmDetSemanticMask, SemanticMaskFrameParityInFloat16) {
    auto sam_weights = lfs::preprocessing::ensure_sam2_video_weights(false);
    if (!sam_weights)
        GTEST_SKIP() << "Cached SAM2 weights absent";
    CUDAStreamGuard guard(stream);
    auto detector = nn::models::LlmDet::load(*archive, Device::CUDA, DataType::Float16);
    ASSERT_TRUE(detector) << detector.error().detail();
    auto sam = nn::models::Sam2::load(*sam_weights, Device::CUDA, DataType::Float32);
    ASSERT_TRUE(sam);
    sam->set_encoder_dtype(DataType::Float16);

    auto [pixels, width, height, channels] = load_image(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/semantic_people.png");
    ASSERT_EQ(channels, 3);
    std::vector<float> rgb(size_t(width) * height * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = pixels[i] / 255.f;
    free_image(pixels);
    const auto image = Tensor::from_vector(rgb, {1, size_t(height), size_t(width), 3}, Device::CPU)
                           .to(Device::CUDA)
                           .permute({0, 3, 1, 2})
                           .contiguous();

    int sam_encodes = 0;
    const auto absent_text = detector->encode(std::vector<std::vector<int>>{{101, 2482, 1012, 102}});
    ASSERT_TRUE(absent_text);
    const auto absent = nn::models::segment_semantic_frame(
        *detector, *sam, image, *absent_text, stream, {}, {}, {}, true, [&] { ++sam_encodes; });
    ASSERT_TRUE(absent && absent->has_value());
    EXPECT_EQ((*absent)->matched_objects, 0);
    EXPECT_EQ(sam_encodes, 0);

    const auto person_text = detector->encode(std::vector<std::vector<int>>{{101, 2711, 1012, 102}});
    ASSERT_TRUE(person_text);
    const auto present = nn::models::segment_semantic_frame(
        *detector, *sam, image, *person_text, stream, {}, {}, {}, true, [&] { ++sam_encodes; });
    ASSERT_TRUE(present && present->has_value());
    EXPECT_EQ(sam_encodes, 1);
    EXPECT_GE((*present)->matched_objects, 2);
    EXPECT_GT((*present)->quality, nn::models::kSam2MinIou);

    const auto mask_values = (*present)->mask.to(Device::CPU).contiguous();
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const auto mask_span = std::span(mask_values.ptr<float>(), mask_values.numel());
    EXPECT_FLOAT_EQ(mask_span[100 * width + 275], 1.f);
    EXPECT_FLOAT_EQ(mask_span[120 * width + 520], 1.f);
    EXPECT_FLOAT_EQ(mask_span[174 * width + 485], 1.f);
    EXPECT_FLOAT_EQ(mask_span[60 * width + 20], 0.f);
}

TEST_F(LlmDetBackboneParity, BertMatchesFloat64ReferenceForIsolatedCategorySpans) {
    std::ifstream input(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/bert_text_ref_fixture.json");
    ASSERT_TRUE(input);
    nlohmann::json fixture;
    input >> fixture;
    ASSERT_EQ(archive->meta().at("source_sha256"), fixture.at("checkpoint_sha256"));
    auto model = BertText::load(*archive, "model.text_backbone.", Device::GPU);
    ASSERT_TRUE(model);
    for (const auto& item : fixture.at("cases")) {
        const auto tokens = item.at("tokens").get<std::vector<int>>();
        const auto positions = item.at("positions").get<std::vector<int>>();
        std::vector<float> mask(tokens.size() * tokens.size(), -INFINITY);
        for (const auto& block : item.at("blocks"))
            for (size_t row = block[0]; row < block[1]; ++row)
                for (size_t col = block[0]; col < block[1]; ++col)
                    mask[row * tokens.size() + col] = 0;
        auto result = model->encode(tokens, positions, mask);
        ASSERT_TRUE(result);
        const auto values = result->to(Device::CPU).to_vector();
        ASSERT_EQ(values.size(), tokens.size() * 768);
        for (size_t i = 0; i < item.at("indices").size(); ++i) {
            const auto index = item.at("indices")[i].get<size_t>();
            ASSERT_LT(index, values.size());
            EXPECT_NEAR(values[index], item.at("values")[i].get<double>(), 3e-4);
        }
        const double sum = std::accumulate(values.begin(), values.end(), 0.0);
        const double squared = std::inner_product(values.begin(), values.end(), values.begin(), 0.0);
        EXPECT_NEAR(sum / values.size(), item.at("mean").get<double>(), 1e-5);
        EXPECT_NEAR(squared, item.at("squared_norm").get<double>(), squared * 1e-4);
        // An entirely masked row must be rejected before attention produces NaN.
        mask[0] = -INFINITY;
        EXPECT_FALSE(model->encode(tokens, positions, mask));
        mask[0] = 0;
        auto invalid_positions = positions;
        invalid_positions[0] = 512;
        EXPECT_FALSE(model->encode(tokens, invalid_positions, mask));
    }
}

TEST_F(LlmDetBackboneParity, SwinMatchesFloat64ReferenceWithOddPaddingAndShiftedBorders) {
    std::ifstream input(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/swin_tiny_ref_fixture.json");
    ASSERT_TRUE(input);
    nlohmann::json fixture;
    input >> fixture;
    ASSERT_EQ(archive->meta().at("source_sha256"), fixture.at("checkpoint_sha256"));
    auto model = SwinTiny::load(*archive, Device::GPU);
    ASSERT_TRUE(model);
    double largest_error = 0;
    for (const auto& item : fixture.at("cases")) {
        const auto height = item.at("height").get<size_t>(), width = item.at("width").get<size_t>();
        std::vector<float> pixels(3 * height * width);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = float(int(i * 37 % 251) - 125) / 127.f;
        const auto image = Tensor::from_vector(pixels, {1, 3, height, width}, Device::CPU).to(Device::GPU);
        auto result = model->encode(image);
        ASSERT_TRUE(result);
        ASSERT_EQ(item.at("outputs").size(), result->size());
        for (size_t stage = 0; stage < result->size(); ++stage) {
            const auto& expected = item.at("outputs")[stage];
            const auto& feature = (*result)[stage];
            expect_reference(feature, expected, largest_error);
        }
    }
    RecordProperty("maximum_sample_error", largest_error);
}

TEST_F(LlmDetBackboneParity, EncoderMatchesFloat64MultimodalReferenceAcrossSixLayers) {
    std::ifstream input(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/llmdet_encoder_ref_fixture.json");
    ASSERT_TRUE(input);
    nlohmann::json fixture;
    input >> fixture;
    ASSERT_EQ(archive->meta().at("source_sha256"), fixture.at("checkpoint_sha256"));
    auto model = LlmDetEncoder::load(*archive, Device::GPU);
    ASSERT_TRUE(model);
    const auto synthetic = [](const TensorShape& shape) {
        std::vector<float> data(shape.elements());
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = float(int(i * 37 % 251) - 125) / 128.f;
        return Tensor::from_vector(data, shape, Device::CPU).to(Device::GPU);
    };
    const std::array<Tensor, 3> features{synthetic({1, 192, 3, 5}), synthetic({1, 384, 2, 3}), synthetic({1, 768, 1, 2})};
    const auto text = synthetic({1, 6, 768});
    const std::vector<int> positions{0, 0, 1, 0, 1, 0};
    std::vector<float> mask(36, -INFINITY);
    for (const auto [first, last] : {std::pair{0, 1}, {1, 3}, {3, 5}, {5, 6}})
        for (int row = first; row < last; ++row)
            for (int col = first; col < last; ++col)
                mask[row * 6 + col] = 0;
    auto result = model->encode(features, text, positions, mask);
    ASSERT_TRUE(result);
    for (size_t i = 0; i < result->spatial_shapes.size(); ++i) {
        EXPECT_EQ(result->spatial_shapes[i].first, fixture.at("spatial_shapes")[i][0].get<int>());
        EXPECT_EQ(result->spatial_shapes[i].second, fixture.at("spatial_shapes")[i][1].get<int>());
    }
    double largest_error = 0;
    expect_reference(result->vision, fixture.at("vision"), largest_error);
    expect_reference(result->text, fixture.at("text"), largest_error);
    RecordProperty("maximum_sample_error", largest_error);
    mask[0] = -INFINITY;
    EXPECT_FALSE(model->encode(features, text, positions, mask));
}

TEST_F(LlmDetBackboneParity, DecoderMatchesIndependentReferenceThroughFinalBoxRefinement) {
    std::ifstream input(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/llmdet_decoder_ref_fixture.json");
    ASSERT_TRUE(input);
    nlohmann::json fixture;
    input >> fixture;
    ASSERT_EQ(archive->meta().at("source_sha256"), fixture.at("checkpoint_sha256"));
    auto model = nn::models::LlmDetDecoder::load(*archive, Device::GPU);
    ASSERT_TRUE(model);
    nn::models::LlmDetEncoded encoded;
    size_t count = 0;
    for (size_t i = 0; i < 4; ++i) {
        encoded.spatial_shapes[i] = {fixture.at("spatial_shapes")[i][0].get<int>(), fixture.at("spatial_shapes")[i][1].get<int>()};
        count += size_t(encoded.spatial_shapes[i].first) * encoded.spatial_shapes[i].second;
    }
    const auto source_rows = fixture.at("source_rows").get<std::vector<size_t>>();
    ASSERT_EQ(source_rows.size(), count);
    const auto synthetic = [](const std::vector<size_t>& rows) {
        std::vector<float> values(rows.size() * 256);
        for (size_t row = 0; row < rows.size(); ++row)
            for (size_t c = 0; c < 256; ++c) {
                const auto bits = uint32_t((rows[row] * 256 + c) * 1664525ull + 1013904223ull);
                values[row * 256 + c] = float(int((bits >> 8) & 65535) - 32768) / 32768.f;
            }
        return Tensor::from_vector(values, {1, rows.size(), 256}, Device::CPU).to(Device::GPU);
    };
    encoded.vision = synthetic(source_rows);
    encoded.text = synthetic({0, 1, 2, 3, 4, 5});
    auto result = model->forward(encoded);
    ASSERT_TRUE(result);
    double largest_error = 0;
    expect_reference(result->boxes, fixture.at("boxes"), largest_error);
    expect_reference(result->logits, fixture.at("logits"), largest_error);
    RecordProperty("maximum_sample_error", largest_error);
    encoded.spatial_shapes[0].first += 1;
    EXPECT_FALSE(model->forward(encoded));
}
