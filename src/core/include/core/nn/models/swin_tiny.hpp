/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/nn/weight_file.hpp"
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lfs::core::nn::models {
    // LLMDet's Swin-T backbone. The inference owner serializes operations on its
    // stream and retains the archive until asynchronous uploads have drained.
    class LFS_CORE_API SwinTiny {
    public:
        static lfs::Result<SwinTiny> load(const WeightFile& archive, Device device,
                                          DataType compute_dtype = DataType::Float32);
        // One normalized RGB NCHW image, with each dimension in [1,1333].
        // Returns normalized NCHW stage2/3/4 maps (192/384/768 channels).
        lfs::Result<std::array<Tensor, 3>> encode(const Tensor& image) const;
        [[nodiscard]] size_t weights_bytes() const;
        [[nodiscard]] DataType compute_dtype() const { return compute_dtype_; }

    private:
        struct NormWeights {
            Tensor weight, bias;
        };
        struct LinearWeights {
            Tensor weight, bias;
        };
        struct BlockWeights {
            NormWeights norm_before, norm_after;
            LinearWeights qkv, attn_out;
            Tensor rel_pos_bias; // [1, heads, 49, 49] precomputed static bias
            LinearWeights fc1, fc2;
        };
        struct StageWeights {
            std::vector<BlockWeights> blocks;
            NormWeights downsample_norm;
            Tensor downsample_reduction;
            NormWeights out_norm;
        };
        struct ShiftedWindows {
            Tensor order, restore, mask;
            int interior_count = 0;
            cudaStream_t stream = nullptr;
        };

        Tensor patch_weight_, patch_bias_;
        NormWeights embed_norm_;
        std::array<StageWeights, 4> stages_{};
        mutable std::unordered_map<uint64_t, ShiftedWindows> shifted_cache_;
        DataType compute_dtype_ = DataType::Float32;
        size_t weights_bytes_ = 0;
    };
} // namespace lfs::core::nn::models
