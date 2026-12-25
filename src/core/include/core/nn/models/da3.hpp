/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/nn/models/da3_default.hpp"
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

    struct Da3Config {
        std::string architecture = "da3_metric";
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
        float position_offset = 0.1f;
        bool position_antialias = false;
        bool image_antialias = true;
        bool fp32_transformer_state = true;
        std::vector<int> tap_indices{4, 11, 17, 23};
        int head_features = 256;
        std::array<int, 4> head_out_channels{256, 512, 1024, 1024};
        bool use_sky_head = true;
        float sky_threshold = 0.3f;
        float canonical_focal = 300.0f;
        int default_tokens = kDa3ProductionTokens;
    };

    struct Da3Intrinsics {
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;

        [[nodiscard]] bool valid() const {
            return fx > 0.0f && fy > 0.0f;
        }
    };

    struct Da3ForwardOptions {
        std::int64_t num_tokens = 0; // 0 -> config_.default_tokens
        int exact_enc_h = 0;         // Optional exact encoder height (multiple of patch_size)
        int exact_enc_w = 0;         // Optional exact encoder width (multiple of patch_size)
        Da3Intrinsics intrinsics{};  // Optional intrinsics for metric scaling & normal derivation
        // Optional per-batch-item intrinsics (length B). Overrides `intrinsics` when non-empty.
        std::vector<Da3Intrinsics> batch_intrinsics{};
        bool compute_normal = true;      // Compute edge-aware OpenCV camera-space unit normals on GPU
        bool compute_global_desc = true; // Compute final-layer CLS + mean patch global descriptor
        float normal_edge_rel_thresh = 0.06f;
        bool suppress_depth_edges = false; // Optional 4-neighbor depth-discontinuity mask attenuation
    };

    struct Da3Outputs {
        Tensor depth;                           // [1, H, W] float32: metric depth (meters) if intrinsics.valid(), else canonical depth (f=300)
        Tensor mask;                            // [1, H, W] float32 in [0, 1]: non-sky validity mask
        Tensor sky;                             // [1, H, W] float32 >= 0: raw sky head response (< 0.3 is non-sky)
        Tensor normal;                          // [1, H, W, 3] float32: camera-space OpenCV unit normals (if compute_normal)
        Tensor global_desc;                     // [2, embed_dim] float32: row 0 = final CLS token, row 1 = mean patch token
        float canonical_to_metric_scale = 1.0f; // Applied factor (f_proc / 300.0 if intrinsics.valid(), else 1.0)
        int enc_h = 0;
        int enc_w = 0;
    };

    // Native C++/CUDA runner for Apache-2.0 Depth Anything 3 Metric Large (DA3METRIC-LARGE).
    class LFS_CORE_API Da3Metric {
    public:
        Da3Metric() = default;
        ~Da3Metric();
        Da3Metric(Da3Metric&&) noexcept = default;
        Da3Metric& operator=(Da3Metric&&) noexcept = default;
        Da3Metric(const Da3Metric&) = delete;
        Da3Metric& operator=(const Da3Metric&) = delete;

        static lfs::Result<Da3Metric> load(const std::filesystem::path& weights, Device device,
                                           std::optional<DataType> compute = std::nullopt);
        static lfs::Result<Da3Metric> load(const WeightFile& file, Device device,
                                           std::optional<DataType> compute = std::nullopt);

        // `image` is [B, 3, H, W] (B >= 1) RGB in [0, 1] on CUDA.
        lfs::Result<Da3Outputs> forward(const Tensor& image,
                                        const Da3ForwardOptions& options = {});

        // Encoder-only DINOv2-ViT-L global descriptor extraction (skips DPT head).
        // Returns [2, embed_dim] float32: row 0 = final CLS token, row 1 = mean patch token.
        lfs::Result<Tensor> encode_global_descriptor(const Tensor& image,
                                                     std::int64_t num_tokens = 256);

        [[nodiscard]] DataType compute_dtype() const { return compute_; }
        [[nodiscard]] Device device() const { return device_; }
        [[nodiscard]] const Da3Config& config() const { return config_; }
        [[nodiscard]] std::size_t weights_bytes() const;
        [[nodiscard]] std::size_t arena_bytes() const { return arena_.capacity(); }
        [[nodiscard]] std::size_t workspace_bytes() const {
            return workspace_.is_valid() ? workspace_.bytes() : 0;
        }

        static void token_grid(int image_h, int image_w, std::int64_t num_tokens, int& token_h,
                               int& token_w);

    private:
        struct BlockWeights {
            const Tensor* norm1_w = nullptr;
            const Tensor* norm1_b = nullptr;
            const Tensor* qkv_w = nullptr;
            const Tensor* qkv_b = nullptr;
            const Tensor* proj_w = nullptr;
            const Tensor* proj_b = nullptr;
            const Tensor* ls1_gamma = nullptr;
            const Tensor* norm2_w = nullptr;
            const Tensor* norm2_b = nullptr;
            const Tensor* fc1_w = nullptr;
            const Tensor* fc1_b = nullptr;
            const Tensor* fc2_w = nullptr;
            const Tensor* fc2_b = nullptr;
            const Tensor* ls2_gamma = nullptr;
        };

        void ensure_block_weights();
        const Tensor& w(std::string_view name) const;
        Tensor conv1x1(const Tensor& x, std::string_view weight, std::string_view bias,
                       Activation activation = Activation::None);
        Tensor conv3x3(const Tensor& x, std::string_view weight, std::string_view bias,
                       Activation activation = Activation::None, int stride = 1);
        Tensor conv_transpose(const Tensor& x, std::string_view weight, std::string_view bias,
                              int stride);
        Tensor gemm_nn(const Tensor& x, std::string_view weight, std::string_view bias,
                       Activation activation = Activation::None);
        Tensor transformer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias);
        Tensor res_conv_unit(const Tensor& x, std::string_view prefix);
        Tensor vit_block(const Tensor& x, int index, Tensor* out_slot = nullptr);
        Tensor interpolate_pos_embed(int batch, int token_h, int token_w, DataType dtype,
                                     cudaStream_t stream);
        Tensor ensure_workspace(std::size_t bytes, const Tensor& like);

        Da3Config config_;
        std::unordered_map<std::string, Tensor> weights_;
        std::unordered_map<std::string, Tensor> weight_taps_;
        std::vector<BlockWeights> block_weights_;
        Tensor workspace_;
        Tensor position_cache_;
        int position_cache_h_ = 0;
        int position_cache_w_ = 0;
        Tensor block_hold_[2];
        std::vector<Tensor> encoder_hold_;
        std::array<Tensor, 4> rn_hold_;
        ActivationArena arena_;
        cudaStream_t weights_stream_ = nullptr;
        bool weights_stream_set_ = false;
        bool mempool_trimmed_ = false;
        Device device_ = Device::CUDA;
        DataType compute_ = DataType::Float16;
    };

} // namespace lfs::core::nn::models
