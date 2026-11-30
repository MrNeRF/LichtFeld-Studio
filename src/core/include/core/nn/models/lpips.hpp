/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/nn/lpips_dispatch.hpp"
#include "core/nn/ops.hpp"
#include "core/nn/weight_file.hpp"
#include "core/tensor.hpp"

#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::core::nn::models {

    [[nodiscard]] LFS_CORE_API std::size_t default_lpips_activation_budget();

    enum class InputScaling {
        Identity,
        Normalize,
    };

    struct LpipsTaps {
        std::array<Tensor, 5> normalized_features{};
        std::array<float, 5> scalars{};
    };

    // LPIPS v0.1 with the VGG16 ImageNet backbone, matching the lpips package.
    class LFS_CORE_API Lpips {
    public:
        static lfs::Result<Lpips> load(const std::filesystem::path& weights, Device device,
                                       std::optional<DataType> compute = std::nullopt,
                                       InputScaling scaling = InputScaling::Identity,
                                       std::size_t activation_budget_bytes = 1536ULL * 1024ULL * 1024ULL);
        static lfs::Result<Lpips> load(const WeightFile& file, Device device,
                                       std::optional<DataType> compute = std::nullopt,
                                       InputScaling scaling = InputScaling::Identity,
                                       std::size_t activation_budget_bytes = 1536ULL * 1024ULL * 1024ULL);

        // RGB fp32 [0,1] on the model's GPU backend, as [3,H,W] or [1,3,H,W].
        lfs::Result<float> forward(const Tensor& pred, const Tensor& target,
                                   std::optional<InputScaling> scaling = std::nullopt);

        // Mean over the masked area only: every layer's distance map is weighted by the mask
        // area-pooled to that layer's resolution. mask is CUDA [H,W] with values in [0,1].
        lfs::Result<float> forward(const Tensor& pred, const Tensor& target, const Tensor& mask,
                                   std::optional<InputScaling> scaling = std::nullopt);

        lfs::Result<LpipsTaps> forward_with_taps(const Tensor& pred, const Tensor& target,
                                                 std::optional<InputScaling> scaling = std::nullopt);

        // Two predictions against one target: the scores forward(pred_a, target) and forward(pred_b, target) give,
        // bit for bit. On the fused fast path and where the model tiles on the generic ops the target goes through the
        // network once per tile; on the fast path a non-finite score comes back as it is, not failing the other.
        lfs::Result<std::array<float, 2>> forward_pair(const Tensor& pred_a, const Tensor& pred_b, const Tensor& target,
                                                       std::optional<InputScaling> scaling = std::nullopt);
        lfs::Result<std::array<float, 2>> forward_pair(const Tensor& pred_a, const Tensor& pred_b, const Tensor& target,
                                                       const Tensor& mask,
                                                       std::optional<InputScaling> scaling = std::nullopt);

        [[nodiscard]] DataType compute_dtype() const { return compute_; }
        [[nodiscard]] Device device() const { return device_; }
        [[nodiscard]] std::size_t weights_bytes() const;
        [[nodiscard]] std::size_t arena_bytes() const { return arena_.capacity(); }
        [[nodiscard]] std::size_t workspace_bytes() const { return workspace_.bytes(); }
        [[nodiscard]] std::size_t activation_budget_bytes() const { return activation_budget_bytes_; }
        [[nodiscard]] std::size_t tile_size_for(int height, int width) const;
        // Extra free VRAM needed for the next call; includes allocator rounding.
        [[nodiscard]] std::size_t estimated_peak_bytes(int height, int width, bool masked = false) const;
        [[nodiscard]] bool prefers_independent_queue() const {
            return dispatch_ && dispatch_->prefer_independent_queue;
        }
        void release_activations();
        // The binding must outlive this model; training tables have static lifetime.
        void set_dispatch(const LpipsDispatch& dispatch) { dispatch_ = &dispatch; }

    private:
        struct MaskWeights {
            std::array<Tensor, 5> maps;
            std::array<double, 5> sums{};
        };

        lfs::Result<float> run(const Tensor& pred, const Tensor& target, InputScaling scaling,
                               LpipsTaps* taps, const MaskWeights* mask = nullptr);
        lfs::Result<float> run_untiled(const Tensor& pred, const Tensor& target,
                                       InputScaling scaling, LpipsTaps* taps,
                                       const MaskWeights* mask);
        lfs::Result<float> run_tiled(const Tensor& pred, const Tensor& target,
                                     InputScaling scaling, const MaskWeights* mask);
        lfs::Result<std::vector<float>> run_tiled(std::span<const Tensor* const> preds, const Tensor& target,
                                                  InputScaling scaling, const MaskWeights* mask);
        lfs::Result<std::array<float, 2>> run_pair(const Tensor& pred_a, const Tensor& pred_b, const Tensor& target,
                                                   InputScaling scaling, const Tensor* mask);
        lfs::Result<MaskWeights> mask_weights(const Tensor& mask, const Tensor& pred) const;
        [[nodiscard]] bool takes_fast_path() const;
        // Bytes a call holds per crop pixel and whatever the crop.
        [[nodiscard]] std::pair<std::size_t, std::size_t> crop_bytes() const;
        lfs::Result<std::array<Tensor, 5>> extract_normalized_features(
            const Tensor& input, InputScaling scaling);
        // Fast mode without taps: fused kernels writing ping-pong feature buffers,
        // no activation arena, no intermediate copies.
        lfs::Result<float> run_fast(const Tensor& pred, const Tensor& target,
                                    InputScaling scaling, const MaskWeights* mask);
        lfs::Result<std::vector<float>> run_fast(std::span<const Tensor* const> preds, const Tensor& target,
                                                 InputScaling scaling, const MaskWeights* mask);
        struct FastTaps {
            std::array<Tensor, 13> views;
            const unsigned char* base = nullptr;
        };
        lfs::Result<FastTaps> fast_taps(cudaStream_t stream, bool cuda_backend, const Tensor& like);
        std::optional<lfs::Error> validate_pair(const Tensor& pred, const Tensor& target) const;
        void bind_weights_to_stream(cudaStream_t stream);
        const Tensor& w(std::string_view name) const;
        Tensor conv(const Tensor& x, std::string_view weight, std::string_view bias = {});
        Tensor conv(const Tensor& x, const Tensor& weight);
        Tensor normalize_feature(const Tensor& x);
        Tensor ensure_workspace(std::size_t bytes, const Tensor& like);

        std::unordered_map<std::string, Tensor> weights_;
        Tensor workspace_;
        Tensor feature_x_hold_;
        Tensor feature_y_hold_;
        Tensor normalized_x_hold_;
        Tensor normalized_y_hold_;
        std::array<Tensor, 4> fast_features_;
        Tensor fast_scores_;
        Tensor fast_weight_taps_;
        const LpipsDispatch* dispatch_ = nullptr;
        std::array<std::size_t, 13> fast_weight_tap_offsets_{};
        std::array<float, 3> scaling_shift_{};
        std::array<float, 3> scaling_scale_{};
        ActivationArena arena_;
        bool weights_on_stream_ = false;
        Device device_ = Device::GPU;
        DataType compute_ = DataType::Float32;
        InputScaling scaling_ = InputScaling::Identity;
        std::size_t activation_budget_bytes_ = 1536ULL * 1024ULL * 1024ULL;
    };

} // namespace lfs::core::nn::models
