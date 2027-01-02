/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/nn/models/sam2.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/source_site.hpp"
#include "internal/cuda_stream_context.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <utility>

namespace lfs::core::nn::models {
    namespace {
        constexpr int kGrid = 64, kImage = 1024, kMemoryFrames = 7, kPointerFrames = 16;

        Error video_error(std::string detail) {
            return make_error({.code = ErrorCode::FailedPrecondition,
                               .domain = ErrorDomain::Core,
                               .user_message = "SAM2 video inference failed",
                               .detail = std::move(detail),
                               .detection = LFS_SOURCE_SITE_CURRENT()});
        }

        Tensor sequence(const Tensor& image) {
            return image.reshape(TensorShape{std::vector<size_t>{1, image.size(1), image.size(2) * image.size(3)}})
                .permute({0, 2, 1})
                .contiguous();
        }

        struct VideoArenaCloser {
            ActivationArena& arena;
            ~VideoArenaCloser() { arena.end(); }
        };

        void recapture_video(Tensor& slot, const Tensor& src) {
            if (!slot.is_valid() || slot.dtype() != src.dtype() || slot.device() != src.device() ||
                slot.shape() != src.shape()) {
                slot = src.clone();
                return;
            }
            slot.set_stream(src.stream());
            if (slot.data_ptr() != src.data_ptr() && src.bytes() > 0) {
                LFS_CUDA_CHECK(cudaMemcpyAsync(slot.data_ptr(), src.data_ptr(), src.bytes(),
                                               cudaMemcpyDeviceToDevice, src.stream()));
            }
        }

        Tensor sine_grid(int channels, Device device, float scale = 1.0f) {
            std::vector<float> values(size_t(channels) * kGrid * kGrid);
            const int half = channels / 2;
            for (int c = 0; c < channels; ++c) {
                const int frequency = c % half;
                const float divisor = std::pow(10000.0f, float(2 * (frequency / 2)) / half);
                for (int y = 0; y < kGrid; ++y)
                    for (int x = 0; x < kGrid; ++x) {
                        const float position = float((c < half ? y : x) + 1) / (float(kGrid) + 1e-6f);
                        const float angle = position * (2 * std::numbers::pi_v<float>) / divisor;
                        values[size_t(c * kGrid + y) * kGrid + x] =
                            (frequency % 2 == 0 ? std::sin(angle) : std::cos(angle)) * scale;
                    }
            }
            return Tensor::from_vector(values, {1, size_t(channels), kGrid, kGrid}, Device::CPU)
                .to(device, getCurrentCUDAStream());
        }
    } // namespace

    bool Sam2::supports_video() const {
        return weights_.contains("memory_encoder.out_proj.weight") &&
               weights_.contains("memory_attention.layers.3.cross_attn_image.q_proj.weight") &&
               weights_.contains("obj_ptr_tpos_proj.weight") && weights_.contains("maskmem_tpos_enc");
    }

    void Sam2::reset_video() {
        video_bank_.clear();
        video_seed_ = video_last_ = -1;
        video_frame_count_ = 0;
    }

    lfs::Result<void> Sam2::set_video_image(const Tensor& image) {
        if (!supports_video())
            return lfs::Result<void>::failure(video_error("SAM2.1 video weights are required"));
        auto encoded = run_encoder(image, true);
        if (!encoded)
            return encoded;
        const CUDAStreamGuard guard(image.stream());
        if (!video_image_position_.is_valid() || video_image_position_.dtype() != compute_) {
            auto img_pos = sequence(sine_grid(256, device_, 0.1f));
            auto mem_pos = sequence(sine_grid(64, device_));
            video_image_position_ = img_pos.dtype() == compute_ ? std::move(img_pos) : img_pos.to(compute_);
            video_memory_position_ = mem_pos.dtype() == compute_ ? std::move(mem_pos) : mem_pos.to(compute_);
        }
        return {};
    }

    lfs::Result<Sam2Prediction> Sam2::predict_video_recovery(const Tensor& image, const std::array<float, 4>& box,
                                                             const Tensor& mask_logits) {
        if (!video_image_ || !image_set_ || !image.is_valid() || image.ndim() != 4 ||
            image.size(2) != size_t(orig_h_) || image.size(3) != size_t(orig_w_) || image.stream() != image_stream_)
            return video_error("Recovery requires the current video frame on its original stream");

        // Image and video preprocessing use different resamplers. Preserve the video
        // decoder inputs across set_image(), which otherwise overwrites them in place.
        struct RestoreVideo {
            Sam2& model;
            Tensor embedding, high0, high1;
            ~RestoreVideo() {
                model.image_embed_hold_ = std::move(embedding);
                model.high_res0_hold_ = std::move(high0);
                model.high_res1_hold_ = std::move(high1);
                model.image_set_ = model.video_image_ = true;
            }
        } restore{*this, std::exchange(image_embed_hold_, Tensor{}),
                  std::exchange(high_res0_hold_, Tensor{}), std::exchange(high_res1_hold_, Tensor{})};
        if (const auto encoded = set_image(image); !encoded)
            return encoded.error();
        return predict({}, box, false, &mask_logits);
    }

    Tensor Sam2::video_attention(const Tensor& query, const Tensor& key, const Tensor& value,
                                 std::string_view prefix, int pointer_tokens, const Tensor* residual) {
        auto q = lin(query, std::format("{}.q_proj.weight", prefix), std::format("{}.q_proj.bias", prefix));
        auto k = lin(key, std::format("{}.k_proj.weight", prefix), std::format("{}.k_proj.bias", prefix));
        auto v = lin(value, std::format("{}.v_proj.weight", prefix), std::format("{}.v_proj.bias", prefix));
        q = rotary_embedding_2d(q.unsqueeze(1), kGrid, kGrid);
        k = rotary_embedding_2d(k.unsqueeze(1), kGrid, kGrid, pointer_tokens);
        auto attended = attention(q, k, v.unsqueeze(1)).squeeze(1);
        return lin(attended, std::format("{}.out_proj.weight", prefix), std::format("{}.out_proj.bias", prefix),
                   Activation::None, residual);
    }

    int Sam2::choose_video_candidate(const float* areas, const float* iou, int num_candidates) {
        int best = -1;
        for (int candidate = 1; candidate < num_candidates; ++candidate)
            if (areas[candidate] <= video_max_area_ && (best < 0 || iou[candidate] > iou[best]))
                best = candidate;
        video_oversized_ = best < 0;
        if (video_oversized_)
            best = int(std::min_element(areas + 1, areas + num_candidates) - areas);
        return best;
    }

    std::vector<int> Sam2::reliable_memories(int frame_index) const {
        std::vector<int> recent;
        const auto take = [&](const auto& entry) {
            if (entry.first != video_seed_ && entry.first != frame_index && entry.second.features.is_valid() &&
                recent.size() < size_t(kMemoryFrames - 1))
                recent.push_back(entry.first);
        };
        if (video_reverse_)
            for (auto entry = video_bank_.begin(); entry != video_bank_.end(); ++entry)
                take(*entry);
        else
            for (auto entry = video_bank_.rbegin(); entry != video_bank_.rend(); ++entry)
                take(*entry);
        return recent;
    }

    Tensor Sam2::video_memory_attention(int frame_index) {
        const cudaStream_t stream = raw_image_embed_.stream();
        ActivationArenaGuard arena_guard(arena_);
        arena_.begin(stream);
        VideoArenaCloser arena_closer{arena_};

        std::vector<Tensor> memories, positions;
        memories.reserve(kMemoryFrames + 1);
        positions.reserve(kMemoryFrames + 1);
        const auto append_memory = [&](int index, int temporal_position) {
            const auto found = video_bank_.find(index);
            if (found == video_bank_.end())
                return;
            memories.push_back(found->second.features);
            positions.push_back(video_memory_position_.add(
                w("maskmem_tpos_enc").slice(0, temporal_position, temporal_position + 1).reshape(TensorShape{std::vector<size_t>{1, 1, 64}})));
        };
        append_memory(video_seed_, kMemoryFrames - 1);
        const int direction = video_reverse_ ? -1 : 1;
        const auto recent = reliable_memories(frame_index);
        for (int rank = int(recent.size()); rank >= 1; --rank)
            append_memory(recent[size_t(rank - 1)], rank - 1);
        std::vector<int> pointer_indices{video_seed_};
        const int maximum_pointers = std::min(video_frame_count_, kPointerFrames);
        for (int distance = 1; distance < maximum_pointers; ++distance) {
            const int index = frame_index - direction * distance;
            if (index != video_seed_ && video_bank_.contains(index))
                pointer_indices.push_back(index);
        }
        std::vector<Tensor> pointers;
        pointers.reserve(pointer_indices.size());
        std::vector<float> temporal_values(pointer_indices.size() * 256);
        for (size_t i = 0; i < pointer_indices.size(); ++i) {
            pointers.push_back(video_bank_.at(pointer_indices[i]).pointer.reshape(TensorShape{std::vector<size_t>{1, 4, 64}}));
            const float distance = float((frame_index - pointer_indices[i]) * direction) / (maximum_pointers - 1);
            for (int j = 0; j < 128; ++j) {
                const float angle = distance / std::pow(10000.0f, float(2 * (j / 2)) / 128);
                temporal_values[i * 256 + j] = std::sin(angle);
                temporal_values[i * 256 + 128 + j] = std::cos(angle);
            }
        }
        auto temporal = Tensor::from_vector(temporal_values, {pointer_indices.size(), 256}, Device::CPU)
                            .to(device_, stream);
        if (temporal.dtype() != compute_)
            temporal = temporal.to(compute_);
        temporal = lin(temporal, "obj_ptr_tpos_proj.weight", "obj_ptr_tpos_proj.bias");
        temporal = temporal.reshape(TensorShape{std::vector<size_t>{1, pointer_indices.size(), 1, 64}})
                       .expand(TensorShape{std::vector<size_t>{1, pointer_indices.size(), 4, 64}})
                       .contiguous()
                       .reshape(TensorShape{std::vector<size_t>{1, pointer_indices.size() * 4, 64}});
        memories.push_back(Tensor::cat(pointers, 1));
        positions.push_back(temporal);
        const auto memory = Tensor::cat(memories, 1);
        const auto memory_position = Tensor::cat(positions, 1);
        // Materialize deferred Float32 binary ops before capturing layer_mark so
        // arena_.rewind(layer_mark) cannot overwrite memory_with_pos on later layers.
        const auto memory_with_pos = memory.add(memory_position).contiguous();
        auto output = sequence(raw_image_embed_).add(video_image_position_).contiguous();
        const int pointer_tokens = int(pointer_indices.size() * 4);
        for (int layer = 0; layer < 4; ++layer) {
            const std::size_t layer_mark = arena_.mark();
            const auto prefix = std::format("memory_attention.layers.{}", layer);
            auto normalized = layer_norm(output, w(prefix + ".norm1.weight"), w(prefix + ".norm1.bias"));
            output = video_attention(normalized, normalized, normalized, prefix + ".self_attn", 0, &output);
            normalized = layer_norm(output, w(prefix + ".norm2.weight"), w(prefix + ".norm2.bias"));
            output = video_attention(normalized, memory_with_pos, memory,
                                     prefix + ".cross_attn_image", pointer_tokens, &output);
            normalized = layer_norm(output, w(prefix + ".norm3.weight"), w(prefix + ".norm3.bias"));
            auto hidden = lin(normalized, prefix + ".linear1.weight", prefix + ".linear1.bias", Activation::Relu);
            output = lin(hidden, prefix + ".linear2.weight", prefix + ".linear2.bias", Activation::None, &output);
            ActivationArena::bind(nullptr);
            recapture_video(video_layer_hold_, output);
            ActivationArena::bind(&arena_);
            arena_.rewind(layer_mark);
            output = video_layer_hold_;
        }
        output = layer_norm(output, w("memory_attention.norm.weight"), w("memory_attention.norm.bias"));
        ActivationArena::bind(nullptr);
        return output.permute({0, 2, 1}).contiguous().reshape(TensorShape{std::vector<size_t>{1, 256, kGrid, kGrid}});
    }

    Tensor Sam2::video_memory_encoder(const Tensor& high_res_mask, bool binary, bool object_present) {
        const cudaStream_t stream = raw_image_embed_.stream();
        ActivationArenaGuard arena_guard(arena_);
        arena_.begin(stream);
        VideoArenaCloser arena_closer{arena_};

        auto mask = binary ? high_res_mask.gt(0).to(DataType::Float32) : sigmoid(high_res_mask);
        mask = mask.mul(20.0f).sub(10.0f);
        if (mask.dtype() != compute_)
            mask = mask.to(compute_);
        Conv2dParams downsample;
        downsample.stride_h = downsample.stride_w = 2;
        downsample.pad_h = downsample.pad_w = 1;
        for (int layer = 0; layer < 4; ++layer) {
            const auto prefix = std::format("memory_encoder.mask_downsampler.encoder.{}", layer * 3);
            mask = conv_k(mask, prefix + ".weight", prefix + ".bias", downsample);
            const auto norm = std::format("memory_encoder.mask_downsampler.encoder.{}", layer * 3 + 1);
            mask = layer_norm_2d(mask, w(norm + ".weight"), w(norm + ".bias"));
            mask = gelu(mask);
        }
        mask = conv1x1(mask, "memory_encoder.mask_downsampler.encoder.12.weight",
                       "memory_encoder.mask_downsampler.encoder.12.bias");
        auto pixels = conv1x1(raw_image_embed_, "memory_encoder.pix_feat_proj.weight", "memory_encoder.pix_feat_proj.bias");
        auto output = pixels.add(mask);
        for (int layer = 0; layer < 2; ++layer) {
            const auto prefix = std::format("memory_encoder.fuser.layers.{}", layer);
            Conv2dParams depthwise;
            depthwise.pad_h = depthwise.pad_w = 3;
            depthwise.groups = 256;
            auto hidden = conv_k(output, prefix + ".dwconv.weight", prefix + ".dwconv.bias", depthwise);
            hidden = hidden.permute({0, 2, 3, 1}).contiguous();
            hidden = layer_norm(hidden, w(prefix + ".norm.weight"), w(prefix + ".norm.bias"), 1e-6f);
            hidden = lin(hidden, prefix + ".pwconv1.weight", prefix + ".pwconv1.bias", Activation::GeluErf);
            hidden = gemm(hidden, w(prefix + ".pwconv2.weight"), false, true, &w(prefix + ".pwconv2.bias"),
                          Activation::None, nullptr, &w(prefix + ".gamma"));
            output = output.add(hidden.permute({0, 3, 1, 2}).contiguous());
        }
        output = conv1x1(output, "memory_encoder.out_proj.weight", "memory_encoder.out_proj.bias");
        if (!object_present)
            output = output.add(w("no_obj_embed_spatial").reshape(TensorShape{std::vector<size_t>{1, 64, 1, 1}}));
        if (output.dtype() == DataType::Float32)
            output = round_bfloat16(output);
        ActivationArena::bind(nullptr);
        return sequence(output);
    }

    Sam2Prediction Sam2::video_output(Tensor low_res, Tensor pointer, Tensor object_score,
                                      Tensor iou, std::optional<float> iou_value,
                                      std::optional<float> object_score_value) {
        low_res = fill_small_background(low_res.reshape(TensorShape{std::vector<size_t>{1, 1, 256, 256}}), 0.1f);
        low_res = remove_small_foreground(low_res, -0.1f);
        return {.masks = resize2d(low_res, orig_h_, orig_w_, ResizeMode::Bilinear, CoordTransform::HalfPixel).squeeze(0),
                .iou = std::move(iou),
                .low_res_logits = low_res.squeeze(0),
                .object_pointer = std::move(pointer),
                .object_score_logits = std::move(object_score),
                .iou_value = iou_value,
                .object_score_value = object_score_value};
    }

    lfs::Result<Sam2Prediction> Sam2::seed_video(const Tensor& mask, int frame_index, int frame_count,
                                                 bool reverse, const float max_area) {
        if (!video_image_ || !image_set_ || !supports_video() || frame_count < 1 || frame_index < 0 || frame_index >= frame_count)
            return video_error("A video image and valid seed frame are required");
        if (mask.ndim() != 4 || mask.size(0) != 1 || mask.size(1) != 1)
            return video_error("The seed mask must have shape 1 by 1 by height by width");
        if (!std::isfinite(max_area) || max_area <= 0 || max_area > 1)
            return video_error("The video mask area limit must be greater than zero and at most one");
        reset_video();
        const CUDAStreamGuard guard(raw_image_embed_.stream());
        video_seed_ = video_last_ = frame_index;
        video_frame_count_ = frame_count;
        video_reverse_ = reverse;
        video_max_area_ = max_area;
        auto seed = resize2d_bilinear_antialiased(mask.to(DataType::Float32), kImage, kImage).ge(0.5f).to(DataType::Float32);
        image_embed_hold_ = raw_image_embed_.clone();
        Conv2dParams downsample;
        downsample.stride_h = downsample.stride_w = 4;
        const auto seed_compute = seed.dtype() == compute_ ? seed : seed.to(compute_);
        const auto prompt = conv_k(seed_compute, "mask_downsample.weight", "mask_downsample.bias", downsample);
        auto decoded = run_decoder({}, std::nullopt, false, true, &prompt);
        if (!decoded)
            return decoded;
        const bool present = seed.sum().item<float>() > 0;
        const float score_val = present ? 10.0f : -10.0f;
        auto pointer = present ? decoded->object_pointer : w("no_obj_ptr");
        auto score = Tensor::full({1, 1}, score_val, device_);
        auto low = resize2d_bilinear_antialiased(seed.mul(20).sub(10), 256, 256);
        auto result = video_output(low, pointer, score, Tensor::ones({1}, device_), 1.0f, score_val);
        const auto high = resize2d(result.low_res_logits.unsqueeze(0), kImage, kImage,
                                   ResizeMode::Bilinear, CoordTransform::HalfPixel);
        auto memory = video_memory_encoder(high, true, present);
        video_bank_.emplace(frame_index, VideoMemory{std::move(memory), std::move(pointer)});
        return result;
    }

    lfs::Result<Sam2Prediction> Sam2::track_video(int frame_index) {
        const int direction = video_reverse_ ? -1 : 1;
        if (!video_image_ || !image_set_ || video_seed_ < 0 || frame_index != video_last_ + direction ||
            frame_index < 0 || frame_index >= video_frame_count_)
            return video_error("Video frames must follow the seed consecutively in the selected direction");
        const CUDAStreamGuard guard(raw_image_embed_.stream());
        image_embed_hold_ = video_memory_attention(frame_index);
        video_oversized_ = false;
        auto decoded = run_decoder({}, std::nullopt, true, true);
        if (!decoded)
            return decoded;
        const float obj_val = decoded->object_score_value.value_or(0.0f);
        const float iou_val = decoded->iou_value.value_or(0.0f);
        const bool present = obj_val > 0.0f;
        const bool reliable = present && !video_oversized_ && iou_val >= kSam2MinIou;
        // Unreliable frames still supply object pointers, but never spatial memory.
        Tensor memory;
        if (reliable) {
            const auto high = resize2d(decoded->low_res_logits.unsqueeze(0), kImage, kImage,
                                       ResizeMode::Bilinear, CoordTransform::HalfPixel);
            memory = video_memory_encoder(high, false, present);
        }
        auto result = video_output(decoded->low_res_logits, decoded->object_pointer, decoded->object_score_logits,
                                   decoded->iou, iou_val, obj_val);
        video_bank_.emplace(frame_index, VideoMemory{std::move(memory), decoded->object_pointer});
        video_last_ = frame_index;
        const auto kept = reliable_memories(frame_index + direction);
        for (auto entry = video_bank_.begin(); entry != video_bank_.end();) {
            // Tracking is consecutive in one direction. Displaced features cannot re-enter the window.
            if (entry->first != video_seed_ && std::find(kept.begin(), kept.end(), entry->first) == kept.end()) {
                if (std::abs(frame_index - entry->first) >= kPointerFrames) {
                    entry = video_bank_.erase(entry);
                    continue;
                }
                entry->second.features = Tensor{};
            }
            ++entry;
        }
        return result;
    }
} // namespace lfs::core::nn::models
