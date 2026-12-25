/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/nn/models/llmdet_encoder.hpp"
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lfs::core::nn::models {
    struct LlmDetPredictions {
        Tensor boxes;  // [1,900,4] normalized cx,cy,w,h
        Tensor logits; // [1,900,text_length], before sigmoid
    };

    class LFS_CORE_API LlmDetDecoder {
    public:
        static lfs::Result<LlmDetDecoder> load(const WeightFile& archive, Device device,
                                               DataType compute_dtype = DataType::Float32);
        lfs::Result<LlmDetPredictions> forward(const LlmDetEncoded& encoded) const;
        [[nodiscard]] size_t weights_bytes() const;
        [[nodiscard]] DataType compute_dtype() const { return compute_dtype_; }

    private:
        struct NormWeights {
            Tensor weight, bias;
        };
        struct LinearWeights {
            Tensor weight, bias;
        };
        struct BboxHead {
            LinearWeights l0, l1, l2; // always Float32 for exact normalized box coordinates
        };
        struct MhaWeights {
            LinearWeights q, k, v, out;
        };
        struct LayerWeights {
            BboxHead bbox;
            MhaWeights self_attn;
            MhaWeights text_attn;
            NormWeights self_norm, text_norm, deform_norm, final_norm;
            LinearWeights deform_value, deform_out, deform_offsets, deform_attn_weights;
            LinearWeights fc1, fc2;
        };
        struct ProposalCache {
            std::array<std::pair<int, int>, 4> spatial_shapes{};
            Tensor proposal; // Float32 [1, spatial, 4]
            Tensor keep;     // compute_dtype [1, spatial, 1]
            cudaStream_t stream = nullptr;
        };

        LinearWeights enc_output_;
        NormWeights enc_output_norm_;
        BboxHead enc_bbox_;
        Tensor enc_class_bias_;
        Tensor final_class_bias_;
        Tensor query_pos_embed_;
        NormWeights final_norm_;
        LinearWeights ref_head_0_, ref_head_1_;
        std::vector<LayerWeights> layers_;
        Tensor sine_divisors_;
        mutable std::unordered_map<uint64_t, ProposalCache> proposal_cache_;
        DataType compute_dtype_ = DataType::Float32;
        size_t weights_bytes_ = 0;
    };
} // namespace lfs::core::nn::models
