/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/cuda_types.hpp"
#include "core/error.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/source_site.hpp"
#include "core/tensor.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

// Building blocks of the model runners. CUDA tensors take the fused kernels of nn_kernels.hpp; tensors of the
// other backends take the same computation composed from neural-network and tensor ops.
namespace lfs::core::nn::model_ops {

    using SpatialShapes = std::array<std::pair<int, int>, 4>;

    // True when both tensors live on the same GPU backend.
    [[nodiscard]] bool same_backend(const Tensor& a, const Tensor& b);

    // Lets the CUDA driver pool return freed blocks, since the arena keeps the activations of a warm model.
    void release_unused_pool_memory();

    // Ends the forward pass of `arena` and trims the driver pool once after the arena has committed its buffer.
    struct ArenaCloser {
        ActivationArena& arena;
        bool& trimmed;
        ~ArenaCloser();
    };

    // Copies `src` into the reusable `slot`, on `stream` when given and on the stream of `src` otherwise.
    void recapture(Tensor& slot, const Tensor& src, std::optional<cudaStream_t> stream = std::nullopt);

    // Concatenation of two tensors whose dimensions before `dim` are all one.
    [[nodiscard]] Tensor concat_contiguous(const Tensor& a, const Tensor& b, int dim);

    // Blocks until the work writing `tensor` has finished.
    void wait_for(const Tensor& tensor);
    // Blocks until `stream` is idle and reports a CUDA failure as an error.
    [[nodiscard]] lfs::Result<void> synchronize(cudaStream_t stream, std::string_view message,
                                                SourceSite site = LFS_SOURCE_SITE_CURRENT());
    // Makes `stream` follow the pending writes of `tensor`; other backends order their work themselves.
    void follow(cudaStream_t stream, const Tensor& tensor);

    // Tap-major copy of an OIHW Float16 3x3 weight for the tensor-core convolution, or an invalid tensor when the
    // backend or device has none.
    [[nodiscard]] Tensor conv3x3_weight_taps(const Tensor& weight);

    // (image - mean) / stddev of Float32 [B, 3, H, W] with three-element statistics.
    [[nodiscard]] Tensor normalize_rgb(const Tensor& image, const Tensor& mean, const Tensor& stddev, DataType dtype);
    // Bicubic resampling of NCHW at (i + 0.5) * inverse_scale - 0.5.
    [[nodiscard]] Tensor resize_bicubic_scaled(const Tensor& input, int height, int width, float inverse_scale_h,
                                               float inverse_scale_w);

    // Float32 layer norm of [B, N, C] with the running statistics of PyTorch's CUDA kernel, stored as `dtype`.
    [[nodiscard]] Tensor layer_norm_welford(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps,
                                            DataType dtype = DataType::Float32);
    // x + residual * gamma in Float32, with the shape of `x` and gamma along the last dimension. The fused kernel
    // writes into `slot` when that already matches the result; the return value holds the result either way.
    [[nodiscard]] Tensor add_scaled_residual(const Tensor& x, const Tensor& residual, const Tensor& gamma,
                                             const Tensor* slot = nullptr);
    // Puts the [1, 1, C] class token in front of [B, N, C] tokens and adds the [1, 1 + N, C] position embedding.
    // Writes into `slot`, which is allocated when it does not match the result.
    void embed_tokens(const Tensor& class_token, const Tensor& tokens, const Tensor& positions, Tensor& slot);
    // Multiplies every item of Float32 [B, ...] by its own factor.
    void scale_items(Tensor& data, const std::vector<float>& factors);
    // x @ weight^T + bias, summed in two halves in Float16 as PyTorch's autocast schedule does.
    [[nodiscard]] Tensor linear_split_k(const Tensor& x, const Tensor& weight, const Tensor& bias);

    // ---- SAM2 ----------------------------------------------------------------

    struct SingleMask {
        Tensor logits; // [1, H, W] Float32
        Tensor iou;    // [1] Float32
    };
    // Picks one of the four [1, 4, H, W] candidates: the first unless it is unstable, else the best of the others.
    [[nodiscard]] SingleMask select_single_mask(const Tensor& low_res, const Tensor& iou, float stability_delta,
                                                float min_stability, Tensor& index_scratch);
    // The candidate with the higher predicted IoU; a NaN in `iou_b` carries over.
    [[nodiscard]] SingleMask select_better_mask(const Tensor& logits_a, const Tensor& iou_a, const Tensor& logits_b,
                                                const Tensor& iou_b);

    struct VideoScalars {
        std::array<float, 4> iou{};
        std::array<float, 4> areas{}; // foreground fraction per candidate, with `all_candidates`
        float object_score = 0.0f;
    };
    // Reads the decoder's scalars back in one synchronization.
    [[nodiscard]] VideoScalars read_video_scalars(const Tensor& low_res, const Tensor& iou, const Tensor& object_score,
                                                  bool all_candidates, Tensor& host_scratch, Tensor& device_scratch);

    // ---- Swin ----------------------------------------------------------------

    // Pads [1, H, W, C] to multiples of 7, rolls it by -shift and splits it into [windows, 49, C], in `order` if valid.
    [[nodiscard]] Tensor shift_window_partition(const Tensor& x, int shift, const Tensor& order);
    // Inverse of shift_window_partition, cropped to `residual` and added to it.
    [[nodiscard]] Tensor unwindow_shift_add(const Tensor& windows, const Tensor& residual, int shift,
                                            const Tensor& restore);
    // Concatenates the 2x2 neighborhoods of [1, H, W, C] into [1, ceil(H / 2), ceil(W / 2), 4 C].
    [[nodiscard]] Tensor merge_patches_2x2(const Tensor& x);

    // ---- LLMDet --------------------------------------------------------------

    // Buffers of the fused kernels. Callers without an arena keep one instance for all layers.
    struct BiAttentionScratch {
        Tensor scores;
        Tensor maxima;
        Tensor partial_text;
        Tensor vision_context;
        Tensor text_context;
    };
    // Cross attention in both directions between [1, S, H * 256] vision and [1, T, H * 256] text projections.
    // Returns the vision and the text context.
    [[nodiscard]] std::pair<Tensor, Tensor> bi_attention(const Tensor& vision_query, const Tensor& vision_value,
                                                         const Tensor& text_key, const Tensor& text_value, int heads,
                                                         BiAttentionScratch& scratch);

    // Multi-scale deformable attention with 8 heads and 4 points per level. `reference` is Float32 [1, Q, 2] centers
    // or [1, Q, 4] boxes. Writes [1, Q, 256] into `out`, which is allocated when invalid.
    void deformable_attention(const Tensor& value, const Tensor& offsets, const Tensor& logits,
                              const Tensor& reference, const SpatialShapes& shapes, Tensor& out);

} // namespace lfs::core::nn::model_ops
