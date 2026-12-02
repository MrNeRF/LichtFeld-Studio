/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/nn/models/moge_default.hpp"
#include "core/nn/ops.hpp"
#include "core/nn/weight_file.hpp"
#include "core/tensor.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::core::nn::models {

    struct MogeConfig {
        std::string architecture = "moge3";
        int architecture_schema = 1;
        int patch_size = 14;
        int embed_dim = 1024;
        int num_blocks = 24;
        int num_heads = 16;
        int head_dim = 64;
        int mlp_hidden_dim = 4096;
        int num_register_tokens = 0;
        int pos_grid = 37;
        float norm_eps = 1e-6f;
        float output_norm_eps = 1e-12f;
        float position_offset = 0.0f;
        bool position_antialias = false;
        bool image_antialias = false;
        bool round_tokens_to_even = false;
        bool fp32_transformer_state = false;
        bool fp32_decoder_accumulation = false;
        std::vector<int> tap_indices{5, 11, 17, 23};
        std::array<int, 5> neck_widths{1024, 256, 128, 64, 32};
        std::array<int, 5> neck_input_widths{1026, 2, 2, 2, 2};
        std::array<int, 5> neck_residual_counts{0, 2, 2, 2, 0};
        std::array<int, 5> head_residual_counts{0, 1, 1, 1, 0};
        std::array<int, 3> head_output_channels{3, 3, 1};
        std::array<bool, 3> fp32_output_projection{false, false, false};
        int default_tokens = kMogeProductionTokens;
    };

    struct MogeOutputs {
        Tensor points;
        Tensor normal;
        Tensor mask;
        Tensor metric_scale;
    };

    // Named activations used by real-frame parity tests.
    struct MogeTaps {
        Tensor preprocess;
        Tensor input_tokens;
        Tensor patch_embed;
        std::vector<Tensor> blocks;
        Tensor encoder_feat;
        std::array<Tensor, 5> neck{};
        Tensor points_head;
        Tensor normal_head;
        Tensor mask_head;
    };

    // One native MoGe-3 dense runner for the selected ViT-L base archive.
    class LFS_CORE_API Moge {
    public:
        static lfs::Result<Moge> load(const std::filesystem::path& weights, Device device,
                                      std::optional<DataType> compute = std::nullopt);
        static lfs::Result<Moge> load(const WeightFile& file, Device device,
                                      std::optional<DataType> compute = std::nullopt);

        // `image` is NCHW RGB in [0, 1].
        // Outputs match the torch heads after postprocess (points remapped with
        // exp, normals L2-normalized, mask sigmoid, metric_scale exp).
        lfs::Result<MogeOutputs> forward(const Tensor& image, std::int64_t num_tokens);

        lfs::Result<std::pair<MogeOutputs, MogeTaps>>
        forward_with_taps(const Tensor& image, std::int64_t num_tokens);

        // Diagnostic replay from a recorded transformer input, with each
        // arithmetic boundary retained for native/reference comparison.
        std::pair<Tensor, std::unordered_map<std::string, Tensor>>
        forward_block_with_taps(const Tensor& input, int index);

        [[nodiscard]] DataType compute_dtype() const { return compute_; }
        [[nodiscard]] Device device() const { return device_; }
        [[nodiscard]] const MogeConfig& config() const { return config_; }
        [[nodiscard]] std::size_t weights_bytes() const;
        [[nodiscard]] std::size_t arena_bytes() const { return arena_.capacity(); }
        [[nodiscard]] std::size_t workspace_bytes() const {
            return workspace_.is_valid() ? workspace_.bytes() : 0;
        }

        static void token_grid(int image_h, int image_w, std::int64_t num_tokens, int& token_h,
                               int& token_w);

    private:
        lfs::Result<MogeOutputs> run(const Tensor& image, std::int64_t num_tokens,
                                     MogeTaps* taps);

        const Tensor& w(std::string_view name) const;
        Tensor add_conv_bias(Tensor output, const Tensor& bias);
        Tensor conv1x1(const Tensor& x, std::string_view weight, std::string_view bias);
        Tensor conv3x3(const Tensor& x, std::string_view weight, std::string_view bias);
        Tensor conv_transpose2x(const Tensor& x, std::string_view weight, std::string_view bias);
        Tensor gemm_nn(const Tensor& x, std::string_view weight, std::string_view bias);
        Tensor transformer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias);
        Tensor resize_model(const Tensor& x, int height, int width, ResizeMode mode);
        Tensor res_block(const Tensor& x, std::string_view w1, std::string_view b1,
                         std::string_view w2, std::string_view b2);
        Tensor vit_block(const Tensor& x, int index,
                         std::unordered_map<std::string, Tensor>* taps = nullptr);
        Tensor interpolate_pos_embed(int batch, int token_h, int token_w, DataType dtype,
                                     cudaStream_t stream);
        Tensor uv_map(int height, int width, float aspect, DataType dtype, Device device,
                      cudaStream_t stream) const;
        Tensor ensure_workspace(std::size_t bytes, const Tensor& like);

        MogeConfig config_;
        std::unordered_map<std::string, Tensor> weights_;
        std::unordered_map<std::string, Tensor> weight_taps_;
        Tensor workspace_;
        Tensor position_cache_;
        int position_cache_h_ = 0;
        int position_cache_w_ = 0;
        Tensor feat_hold_;
        Tensor cls_hold_;
        Tensor block_hold_[2];
        std::vector<Tensor> encoder_hold_;
        Tensor head_hold_[3];
        ActivationArena arena_;
        bool weights_on_stream_ = false;
        bool mempool_trimmed_ = false;
        Device device_ = Device::CUDA;
        DataType compute_ = DataType::Float16;
    };

} // namespace lfs::core::nn::models
