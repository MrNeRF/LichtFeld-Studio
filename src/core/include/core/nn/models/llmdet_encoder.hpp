/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/nn/weight_file.hpp"
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace lfs::core::nn::models {
    struct LlmDetEncoded {
        Tensor vision, text;
        std::array<std::pair<int, int>, 4> spatial_shapes;
    };

    // Multi-scale projection and six multimodal encoder layers of LLMDet Tiny.
    // Caller owns the inference stream and drains archive uploads before closing.
    class LFS_CORE_API LlmDetEncoder {
    public:
        static lfs::Result<LlmDetEncoder> load(const WeightFile& archive, Device device,
                                               DataType compute_dtype = DataType::Float32);
        lfs::Result<LlmDetEncoded> encode(const std::array<Tensor, 3>& swin_features,
                                          const Tensor& bert_features, std::span<const int> positions,
                                          std::span<const float> attention_mask,
                                          const Tensor* precomputed_text_mask = nullptr,
                                          const Tensor* precomputed_text_positions = nullptr) const;
        [[nodiscard]] Tensor compute_text_positions(std::span<const int> positions) const;
        [[nodiscard]] size_t weights_bytes() const;
        [[nodiscard]] DataType compute_dtype() const { return compute_dtype_; }

    private:
        struct NormWeights {
            Tensor weight, bias;
        };
        struct LinearWeights {
            Tensor weight, bias;
        };
        struct InputProj {
            Tensor conv_weight, conv_bias;
            NormWeights norm;
        };
        struct LayerWeights {
            NormWeights fusion_norm_vision, fusion_norm_text;
            Tensor vision_param, text_param;
            LinearWeights vision_proj, text_proj, values_vision_proj, values_text_proj;
            LinearWeights out_vision_proj, out_text_proj;
            LinearWeights text_q, text_k, text_v, text_out;
            NormWeights text_norm_before, text_norm_after;
            LinearWeights text_fc1, text_fc2;
            LinearWeights deform_value, deform_out, deform_offsets, deform_attn_weights;
            NormWeights deform_norm_attn, deform_norm_final;
            LinearWeights deform_fc1, deform_fc2;
        };
        struct GeometryCache {
            std::array<std::pair<int, int>, 4> spatial_shapes{};
            Tensor vision_positions;
            Tensor reference; // Float32 [1, spatial, 2]
            cudaStream_t stream = nullptr;
        };

        Tensor level_embed_;
        LinearWeights text_projection_;
        std::vector<InputProj> input_proj_;
        std::vector<LayerWeights> layers_;
        Tensor sine_divisors_vision_;
        Tensor sine_divisors_text_;
        mutable std::unordered_map<uint64_t, GeometryCache> geom_cache_;
        DataType compute_dtype_ = DataType::Float32;
        size_t weights_bytes_ = 0;
    };
} // namespace lfs::core::nn::models
