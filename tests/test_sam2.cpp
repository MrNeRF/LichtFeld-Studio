/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_io.hpp"
#include "core/nn/models/sam2.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <optional>
#include <vector>

namespace {
    using namespace lfs::core;
    const auto photo = std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/lpips_crop_a.png";
    struct TestStream {
        cudaStream_t value = nullptr;
        TestStream() { EXPECT_EQ(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), cudaSuccess); }
        ~TestStream() {
            cudaStreamSynchronize(value);
            CudaMemoryPool::instance().release_stream(value);
            cudaStreamDestroy(value);
        }
    };

} // namespace

TEST(Sam2Morphology, RealImageComponentsAndDiskDilation) {
    ::testing::Test::RecordProperty("catches", "Wrong component polarity, connectivity, size cutoff or square dilation changes real-image mask pixels");
    TestStream stream;
    CUDAStreamGuard guard(stream.value);
    auto [pixels, width, height, channels] = load_image(photo);
    ASSERT_EQ(channels, 3);
    std::vector<float> scores(size_t(width) * height);
    for (size_t i = 0; i < scores.size(); ++i)
        scores[i] = float(pixels[i * 3]) - 127.5f;
    free_image(pixels);
    const auto tensor = Tensor::from_vector(scores, {1, 1, size_t(height), size_t(width)}, Device::CPU).to(Device::CUDA, stream.value);
    for (const bool foreground : {false, true}) {
        std::vector<bool> visited(scores.size());
        auto expected = scores;
        size_t changed = 0;
        for (size_t first = 0; first < scores.size(); ++first) {
            if (visited[first] || (scores[first] > 0) != foreground)
                continue;
            std::vector<size_t> component{first};
            visited[first] = true;
            for (size_t cursor = 0; cursor < component.size(); ++cursor) {
                const int x = component[cursor] % width, y = component[cursor] / width;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx, ny = y + dy;
                        if (nx < 0 || ny < 0 || nx >= width || ny >= height)
                            continue;
                        const size_t next = size_t(ny) * width + nx;
                        if (!visited[next] && (scores[next] > 0) == foreground) {
                            visited[next] = true;
                            component.push_back(next);
                        }
                    }
            }
            if (component.size() <= 8)
                for (const auto index : component) {
                    expected[index] = foreground ? -0.1f : 0.1f;
                    ++changed;
                }
        }
        ASSERT_GT(changed, 0u);
        const auto actual = (foreground ? nn::remove_small_foreground(tensor, -0.1f) : nn::fill_small_background(tensor, 0.1f)).to(Device::CPU).to_vector();
        EXPECT_EQ(actual, expected);
    }
    const auto actual = nn::dilate_binary_disk(tensor.gt(0).to(DataType::Float32), 3).to(Device::CPU).to_vector();
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            bool expected = false;
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if (dx * dx + dy * dy <= 9 && nx >= 0 && ny >= 0 && nx < width && ny < height)
                        expected |= scores[size_t(ny) * width + nx] > 0;
                }
            ASSERT_EQ(actual[size_t(y) * width + x], float(expected)) << x << ',' << y;
        }
}

TEST(Sam2Morphology, SignedDiskOffsetUsesPositiveForeground) {
    TestStream stream;
    CUDAStreamGuard guard(stream.value);
    std::vector<float> pixels(25, -2.0f);
    for (int y = 1; y <= 3; ++y)
        for (int x = 1; x <= 3; ++x)
            pixels[size_t(y * 5 + x)] = 1.0f;
    const auto mask = Tensor::from_vector(pixels, {1, 1, 5, 5}, Device::CPU).to(Device::CUDA, stream.value);
    EXPECT_EQ(nn::offset_binary_disk(mask, 0).cpu().to_vector(), pixels);
    EXPECT_FLOAT_EQ(nn::offset_binary_disk(mask, 1).sum().item<float>(), 21.0f);
    std::vector<float> eroded(25, 0.0f);
    eroded[12] = 1.0f;
    EXPECT_EQ(nn::offset_binary_disk(mask, -1).cpu().to_vector(), eroded);
}

TEST(Sam2Predict, MasksDoNotDependOnEarlierPrompts) {
    ::testing::Test::RecordProperty("catches", "Decoder scratch shared with a later predict's activations changing its masks, as a workspace "
                                               "taken from the activation arena did after the Float16 encoder");
    const auto weights = [] {
        if (const char* env = std::getenv("LFS_SAM2_WEIGHTS"); env && env[0])
            return std::filesystem::path(env);
        const char* home = std::getenv("HOME");
        return home ? std::filesystem::path(home) / ".lichtfeld/onnx/sam2.1-hiera-base-plus.lfw" : std::filesystem::path{};
    }();
    if (weights.empty() || !std::filesystem::is_regular_file(weights))
        GTEST_SKIP() << "SAM2 weights absent: " << weights;
    TestStream stream;
    CUDAStreamGuard guard(stream.value);
    auto [pixels, width, height, channels] = load_image(photo);
    ASSERT_EQ(channels, 3);
    auto cpu = Tensor::empty({size_t(height), size_t(width), 3}, Device::CPU, DataType::UInt8);
    std::memcpy(cpu.data_ptr(), pixels, cpu.bytes());
    free_image(pixels);
    const auto image = cpu.to(Device::CUDA, stream.value).to(DataType::Float32).div(255.0f).permute({2, 0, 1}).contiguous().unsqueeze(0);
    const float w = float(width), h = float(height);
    const std::vector<nn::models::Sam2PointPrompt> one{{0.5f * w, 0.55f * h, 1}};
    const std::array<float, 4> box{0.3f * w, 0.3f * h, 0.7f * w, 0.8f * h};
    const std::vector<nn::models::Sam2PointPrompt> four{
        {0.35f * w, 0.4f * h, 1},
        {0.65f * w, 0.4f * h, 1},
        {0.4f * w, 0.7f * h, 1},
        {0.6f * w, 0.7f * h, 1}};
    const std::array<float, 4> wide{0.2f * w, 0.2f * h, 0.8f * w, 0.9f * h};
    for (const auto encoder : {DataType::Float32, DataType::Float16}) {
        SCOPED_TRACE(encoder == DataType::Float16 ? "Float16 encoder" : "Float32 encoder");
        auto model = nn::models::Sam2::load(weights, Device::CUDA, DataType::Float32);
        ASSERT_TRUE(model.has_value());
        if (encoder == DataType::Float16)
            model->set_encoder_dtype(DataType::Float16);
        ASSERT_TRUE(model->set_image(image).has_value());
        const auto alone = model->predict(one, box, true);
        ASSERT_TRUE(alone.has_value());
        const auto expected = alone->low_res_logits.to(Device::CPU).contiguous().to_vector();
        const auto expected_masks = alone->masks.to(Device::CPU).contiguous().to_vector();
        const auto deferred = model->predict(one, box, true, nullptr, nn::models::Sam2MaskOutput::RawLowResolution);
        ASSERT_TRUE(deferred.has_value());
        EXPECT_FALSE(deferred->masks.is_valid());
        ASSERT_TRUE(model->predict(four, wide, true).has_value());
        ASSERT_TRUE(model->predict(four, std::nullopt, true).has_value());
        // Deferred raw logits must survive arena reuse, and preserve original-resolution edges.
        const auto restored = model->postprocess_masks(deferred->low_res_logits);
        ASSERT_TRUE(restored.has_value());
        const auto restored_masks = restored->to(Device::CPU).contiguous().to_vector();
        ASSERT_EQ(restored_masks.size(), expected_masks.size());
        for (size_t i = 0; i < restored_masks.size(); ++i)
            ASSERT_NEAR(restored_masks[i], expected_masks[i], 1e-3f);
        const auto again = model->predict(one, box, true);
        ASSERT_TRUE(again.has_value());
        const auto actual = again->low_res_logits.to(Device::CPU).contiguous().to_vector();
        ASSERT_EQ(actual.size(), expected.size());
        float maximum_error = 0;
        for (size_t i = 0; i < actual.size(); ++i)
            maximum_error = std::max(maximum_error, std::abs(actual[i] - expected[i]));
        EXPECT_LE(maximum_error, 1e-3f);
    }
}

TEST(Sam2VideoParity, Float16MatchesFloat32AcrossMultiFrameTrackingAndKeepsArenaCompact) {
    ::testing::Test::RecordProperty(
        "catches",
        "Float16 video memory attention/encoder/decoder or d=256 FlashAttention drifting from Float32 masks or inflating activation arena VRAM");
    const auto weights = [] {
        if (const char* env = std::getenv("LFS_SAM2_VIDEO_WEIGHTS"); env && env[0])
            return std::filesystem::path(env);
        const char* home = std::getenv("HOME");
        return home ? std::filesystem::path(home) / ".lichtfeld/onnx/sam2.1-hiera-base-plus-video-v2.lfw"
                    : std::filesystem::path{};
    }();
    if (weights.empty() || !std::filesystem::is_regular_file(weights))
        GTEST_SKIP() << "SAM2 video weights absent: " << weights;

    TestStream stream;
    CUDAStreamGuard guard(stream.value);

    auto [pixels, width, height, channels] = load_image(photo);
    ASSERT_EQ(channels, 3);
    auto base_cpu = Tensor::empty({size_t(height), size_t(width), 3}, Device::CPU, DataType::UInt8);
    std::memcpy(base_cpu.data_ptr(), pixels, base_cpu.bytes());
    free_image(pixels);
    const auto* base_ptr = base_cpu.ptr<uint8_t>();

    // Build a 10-frame translating sequence so the 7-slot temporal memory bank saturates.
    constexpr int kFrames = 10;
    std::vector<float> first_mask;
    std::vector<Tensor> frames;
    frames.reserve(kFrames);
    for (int f = 0; f < kFrames; ++f) {
        auto frame_cpu = Tensor::empty({size_t(height), size_t(width), 3}, Device::CPU, DataType::UInt8);
        auto* dst = frame_cpu.ptr<uint8_t>();
        const int shift = f * 3;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int sx = (x + shift) % width;
                const size_t di = (size_t(y) * width + x) * 3;
                const size_t si = (size_t(y) * width + sx) * 3;
                dst[di + 0] = base_ptr[si + 0];
                dst[di + 1] = base_ptr[si + 1];
                dst[di + 2] = base_ptr[si + 2];
            }
        }
        frames.push_back(frame_cpu.to(Device::CUDA, stream.value)
                             .to(DataType::Float32)
                             .div(255.0f)
                             .permute({2, 0, 1})
                             .contiguous()
                             .unsqueeze(0));
    }

    auto ref_model = nn::models::Sam2::load(weights, Device::CUDA, DataType::Float32);
    ASSERT_TRUE(ref_model.has_value());
    ref_model->set_encoder_dtype(DataType::Float16);

    auto fp16_model = nn::models::Sam2::load(weights, Device::CUDA, DataType::Float16);
    ASSERT_TRUE(fp16_model.has_value());
    EXPECT_LT(fp16_model->weights_bytes(), ref_model->weights_bytes());

    // Obtain a realistic binary seed on frame 0 from the reference model.
    ASSERT_TRUE(ref_model->set_image(frames[0]).has_value());
    const auto seed_pred = ref_model->predict({{0.5f * float(width), 0.55f * float(height), 1}}, std::nullopt, false);
    ASSERT_TRUE(seed_pred.has_value());
    const auto seed_mask = seed_pred->masks.gt(0).to(DataType::Float32).unsqueeze(0).contiguous();

    // Recovery must match a standalone image prompt and leave the video features
    // intact for a new seed, including after a rejected input.
    const std::array<float, 4> box{0.f, 0.f, float(width - 1), float(height - 1)};
    const auto prompt = seed_pred->low_res_logits.unsqueeze(0);
    ASSERT_TRUE(fp16_model->set_image(frames[0]));
    const auto standalone = fp16_model->predict({}, box, false, &prompt);
    ASSERT_TRUE(standalone);
    ASSERT_TRUE(fp16_model->set_video_image(frames[0]));
    const auto original = fp16_model->seed_video(seed_mask, 0, kFrames, false);
    ASSERT_TRUE(original);
    const auto wrong_channels = frames[0].slice(1, 0, 1);
    EXPECT_FALSE(fp16_model->predict_video_recovery(wrong_channels, box, prompt));
    const auto after_failure = fp16_model->seed_video(seed_mask, 0, kFrames, false);
    ASSERT_TRUE(after_failure);
    EXPECT_EQ(after_failure->object_pointer.to(DataType::Float32).to(Device::CPU).to_vector(),
              original->object_pointer.to(DataType::Float32).to(Device::CPU).to_vector());
    const auto recovered = fp16_model->predict_video_recovery(frames[0], box, prompt);
    ASSERT_TRUE(recovered);
    EXPECT_EQ(recovered->masks.to(Device::CPU).to_vector(), standalone->masks.to(Device::CPU).to_vector());
    const auto reseeded = fp16_model->seed_video(seed_mask, 0, kFrames, false);
    ASSERT_TRUE(reseeded);
    EXPECT_EQ(reseeded->object_pointer.to(DataType::Float32).to(Device::CPU).to_vector(),
              original->object_pointer.to(DataType::Float32).to(Device::CPU).to_vector());

    ASSERT_TRUE(ref_model->set_video_image(frames[0]).has_value());
    ASSERT_TRUE(ref_model->seed_video(seed_mask, 0, kFrames, false).has_value());
    ASSERT_TRUE(fp16_model->set_video_image(frames[0]).has_value());
    ASSERT_TRUE(fp16_model->seed_video(seed_mask, 0, kFrames, false).has_value());

    for (int f = 1; f < kFrames; ++f) {
        SCOPED_TRACE("frame=" + std::to_string(f));
        ASSERT_TRUE(ref_model->set_video_image(frames[size_t(f)]).has_value());
        auto ref_res = ref_model->track_video(f);
        ASSERT_TRUE(ref_res.has_value());

        ASSERT_TRUE(fp16_model->set_video_image(frames[size_t(f)]).has_value());
        auto fp16_res = fp16_model->track_video(f);
        ASSERT_TRUE(fp16_res.has_value());

        ASSERT_TRUE(fp16_res->iou_value.has_value());
        ASSERT_TRUE(fp16_res->object_score_value.has_value());
        EXPECT_NEAR(*fp16_res->iou_value, fp16_res->iou.to(DataType::Float32).item<float>(), 1e-5f);
        EXPECT_NEAR(*fp16_res->object_score_value, fp16_res->object_score_logits.to(DataType::Float32).item<float>(), 1e-5f);

        const float ref_iou = ref_res->iou.to(DataType::Float32).item<float>();
        const float ref_obj = ref_res->object_score_logits.to(DataType::Float32).item<float>();
        EXPECT_NEAR(*fp16_res->iou_value, ref_iou, 0.01f);
        EXPECT_NEAR(*fp16_res->object_score_value, ref_obj, 0.15f);

        const auto ref_m = ref_res->masks.to(Device::CPU).contiguous().to_vector();
        const auto fp16_m = fp16_res->masks.to(Device::CPU).contiguous().to_vector();
        if (f == 1)
            first_mask = fp16_m;
        ASSERT_EQ(ref_m.size(), fp16_m.size());
        size_t inter = 0, uni = 0;
        for (size_t i = 0; i < ref_m.size(); ++i) {
            const bool a = ref_m[i] > 0.0f;
            const bool b = fp16_m[i] > 0.0f;
            inter += (a && b);
            uni += (a || b);
        }
        const double mask_iou = uni > 0 ? double(inter) / double(uni) : 1.0;
        EXPECT_GE(mask_iou, 0.995);
    }

    // Reject nonempty candidates with a tiny area cap. Exercise reverse tracking past
    // both history windows, then verify that re-seeding starts a fresh sequence.
    constexpr int kReverseFrames = 19;
    ASSERT_TRUE(fp16_model->set_video_image(frames[0]));
    ASSERT_TRUE(fp16_model->seed_video(seed_mask, kReverseFrames - 1, kReverseFrames, true, 1e-8f));
    for (int f = kReverseFrames - 2; f >= 0; --f) {
        ASSERT_TRUE(fp16_model->set_video_image(frames[size_t(kReverseFrames - 1 - f) % frames.size()]));
        const auto tracked = fp16_model->track_video(f);
        ASSERT_TRUE(tracked);
        EXPECT_TRUE(tracked->object_pointer.is_valid());
        EXPECT_TRUE(std::isfinite(tracked->iou_value.value()));
    }
    ASSERT_TRUE(fp16_model->set_video_image(frames[0]));
    ASSERT_TRUE(fp16_model->seed_video(seed_mask, 0, kFrames, false));
    ASSERT_TRUE(fp16_model->set_video_image(frames[1]));
    const auto restarted = fp16_model->track_video(1);
    ASSERT_TRUE(restarted);
    EXPECT_EQ(restarted->masks.to(Device::CPU).contiguous().to_vector(), first_mask);

    constexpr size_t kMaxCompactArenaBytes = size_t(300) << 20;
    EXPECT_LE(fp16_model->arena_bytes(), kMaxCompactArenaBytes);
    EXPECT_LE(ref_model->arena_bytes(), kMaxCompactArenaBytes);
}
