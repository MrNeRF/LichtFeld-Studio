/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>

namespace lfs::core::nn {

    // Epilogue applied to GEMM/linear results after bias (if any).
    // GeluErf is the exact 0.5*x*(1+erf(x/sqrt(2))) form; GeluTanh is the
    // BERT/GPT tanh approximation.
    enum class Activation : int {
        None = 0,
        Relu = 1,
        GeluTanh = 2,
        GeluErf = 3,
        Silu = 4,
    };

    enum class GELUApprox : int {
        Erf = 0,
        Tanh = 1,
    };

    enum class ResizeMode : int {
        Nearest = 0,
        Bilinear = 1,
        Cubic = 2,
    };

    enum class ConvPadMode : int {
        Zeros = 0,
        Replicate = 1,
    };

    // Matches ONNX Resize coordinate_transformation_mode for the subset we
    // implement: half_pixel, asymmetric, align_corners.
    enum class CoordTransform : int {
        HalfPixel = 0,
        Asymmetric = 1,
        AlignCorners = 2,
    };

    struct Conv2dParams {
        int stride_h = 1;
        int stride_w = 1;
        int pad_h = 0;
        int pad_w = 0;
        int dilation_h = 1;
        int dilation_w = 1;
        int groups = 1;
        int output_pad_h = 0;
        int output_pad_w = 0;
        ConvPadMode pad_mode = ConvPadMode::Zeros;
        Activation activation = Activation::None;
    };

    // C = op(A) @ op(B) [+ bias] [+ activation].
    // A, B, C are fp32 or fp16 (fp16 uses tensor cores with fp32 accumulate).
    // Leading dimensions of A/B collapse into a GEMM batch. trans_b defaults
    // to true so C = A @ Bᵀ matches linear (weight stored as [N, K]).
    // residual, if given, must match the [..., M, N] output and is added after
    // (acc [+ bias] [+ activation]) * scale. scale, if given, has N elements.
    [[nodiscard]] LFS_CORE_API Tensor gemm(const Tensor& a, const Tensor& b,
                                           bool trans_a = false, bool trans_b = true,
                                           const Tensor* bias = nullptr,
                                           Activation activation = Activation::None,
                                           const Tensor* residual = nullptr,
                                           const Tensor* scale = nullptr);

    // y = x @ Wᵀ [+ bias] [+ activation] [+ residual]. x is [..., K], W is [N, K],
    // bias [N]. residual, if given, matches the output and is added after the
    // activation (same epilogue order as gemm).
    [[nodiscard]] LFS_CORE_API Tensor linear(const Tensor& input, const Tensor& weight,
                                             const Tensor* bias = nullptr,
                                             Activation activation = Activation::None,
                                             const Tensor* residual = nullptr);

    // Batched GEMM. a is [B, M, K], b is [B, N, K] if trans_b else [B, K, N].
    // A rank-2 b is broadcast across the batch.
    [[nodiscard]] LFS_CORE_API Tensor bmm(const Tensor& a, const Tensor& b,
                                          bool trans_a = false, bool trans_b = false,
                                          const Tensor* bias = nullptr,
                                          Activation activation = Activation::None);

    // LayerNorm over the last dimension: y = (x - mean) / sqrt(var + eps) * weight + bias.
    [[nodiscard]] LFS_CORE_API Tensor layer_norm(const Tensor& input, const Tensor& weight,
                                                 const Tensor& bias, float eps = 1e-5f);

    // NCHW GroupNorm: population variance over C/groups,H,W; per-channel affine.
    [[nodiscard]] LFS_CORE_API Tensor group_norm(const Tensor& input, const Tensor& weight,
                                                 const Tensor& bias, int groups, float eps = 1e-5f);

    // RMSNorm over the last dimension: y = x / sqrt(mean(x²) + eps) * weight.
    [[nodiscard]] LFS_CORE_API Tensor rms_norm(const Tensor& input, const Tensor& weight,
                                               float eps = 1e-6f);

    // Softmax over the last dimension. mask, if present, is added before the
    // softmax (broadcastable to input).
    [[nodiscard]] LFS_CORE_API Tensor softmax(const Tensor& input, const Tensor* mask = nullptr);

    // Scaled dot-product attention on [B, H, N, d] (or [B, H, Nq, d] vs [B, H, Nk, d]).
    // Online-softmax tiling; does not materialise the N×N score matrix.
    // scale <= 0 selects 1/sqrt(d). mask is additive and broadcastable to [B, H, Nq, Nk].
    [[nodiscard]] LFS_CORE_API Tensor attention(const Tensor& query, const Tensor& key,
                                                const Tensor& value, const Tensor* mask = nullptr,
                                                float scale = 0.0f, bool autocast_schedule = false);

    // Bilinear, zero-padded sampling with align_corners=false. Value is [B,S,H,D],
    // locations [B,Q,H,L,P,2] in normalized xy coordinates, weights [B,Q,H,L,P].
    // Spatial shapes are (height,width), concatenated in value's S dimension;
    // supports 1..4 levels. Accumulates in Float32; returns [B,Q,H*D].
    [[nodiscard]] LFS_CORE_API Tensor deformable_attention(
        const Tensor& value, const Tensor& locations, const Tensor& weights,
        std::span<const std::pair<int, int>> spatial_shapes);

    // Fold sequence dim N into windows: [B, H, N, d] -> [B * n_windows, H, window, d],
    // padding N up to a multiple of window with zeros.
    [[nodiscard]] LFS_CORE_API Tensor window_partition(const Tensor& input, int window_size);

    // Inverse of window_partition. original_n is the unpadded sequence length.
    [[nodiscard]] LFS_CORE_API Tensor window_unpartition(const Tensor& windows, int window_size,
                                                         int original_n);

    // 2D window partition for Hiera: [B, H, W, C] -> [B * nH * nW, ws, ws, C],
    // padding H/W up to a multiple of window_size with zeros (bottom/right).
    struct Window2d {
        Tensor windows;
        int pad_h = 0;
        int pad_w = 0;
    };

    [[nodiscard]] LFS_CORE_API Window2d window_partition_2d(const Tensor& input, int window_size);

    // Inverse of window_partition_2d. Crops back to orig_h x orig_w.
    [[nodiscard]] LFS_CORE_API Tensor window_unpartition_2d(const Tensor& windows, int window_size,
                                                            int pad_h, int pad_w, int orig_h,
                                                            int orig_w);

    [[nodiscard]] LFS_CORE_API std::pair<int, int> conv2d_output_hw(
        int height, int width, int kernel_h, int kernel_w, const Conv2dParams& params);

    [[nodiscard]] LFS_CORE_API std::pair<int, int> conv_transpose2d_output_hw(
        int height, int width, int kernel_h, int kernel_w, const Conv2dParams& params);

    [[nodiscard]] LFS_CORE_API std::size_t conv2d_workspace_bytes(
        const TensorShape& input_shape, const TensorShape& weight_shape,
        const Conv2dParams& params, DataType dtype);

    [[nodiscard]] LFS_CORE_API std::size_t conv_transpose2d_workspace_bytes(
        const TensorShape& input_shape, const TensorShape& weight_shape,
        const Conv2dParams& params, DataType dtype);

    // NCHW conv. weight is [C_out, C_in/groups, kH, kW]. workspace, if given, must
    // be a CUDA tensor of at least conv2d_workspace_bytes(); otherwise one is
    // allocated for this call.
    [[nodiscard]] LFS_CORE_API Tensor conv2d(const Tensor& input, const Tensor& weight,
                                             const Tensor* bias, const Conv2dParams& params,
                                             Tensor* workspace = nullptr,
                                             const Tensor* weight_taps = nullptr);

    [[nodiscard]] LFS_CORE_API Tensor conv_transpose2d(const Tensor& input, const Tensor& weight,
                                                       const Tensor* bias,
                                                       const Conv2dParams& params,
                                                       Tensor* workspace = nullptr);

    // NCHW resize. nearest uses floor(x_orig) after the coordinate transform
    // (ONNX nearest_mode=floor). bilinear is the ONNX linear mode. cubic is
    // the ONNX cubic kernel with cubic_coeff_a = -0.75.
    [[nodiscard]] LFS_CORE_API Tensor resize2d(const Tensor& input, int out_h, int out_w,
                                               ResizeMode mode, CoordTransform coord);

    // Separable bilinear downsampling with antialiasing, NCHW input.
    [[nodiscard]] LFS_CORE_API Tensor resize2d_bilinear_antialiased(const Tensor& input,
                                                                    int out_h, int out_w);

    // PIL RGB bilinear/bicubic resampling, with byte rounding after each axis.
    // Input is NCHW in [0,1]; the default retains SAM video preprocessing.
    [[nodiscard]] LFS_CORE_API Tensor resize2d_pil(const Tensor& input, int out_h, int out_w,
                                                   ResizeMode mode = ResizeMode::Cubic);

    inline Tensor resize2d_pil_bicubic(const Tensor& input, int height, int width) {
        return resize2d_pil(input, height, width, ResizeMode::Cubic);
    }

    // Round to the bfloat16 storage grid while retaining Float32 tensor storage.
    [[nodiscard]] LFS_CORE_API Tensor round_bfloat16(const Tensor& input);

    [[nodiscard]] LFS_CORE_API Tensor dilate_binary_disk(const Tensor& input, int radius);
    // Signed disk offset for binary Float32 NCHW tensors.
    [[nodiscard]] LFS_CORE_API Tensor offset_binary_disk(const Tensor& input, int offset);

    // Maps (keep_subject ? object : !object) && circle to UInt8 {0, 255} in one kernel.
    [[nodiscard]] LFS_CORE_API Tensor bool_mask_to_u8(const Tensor& object, const Tensor& circle,
                                                      bool keep_subject);

    // Sets background (score <= 0) components of at most eight 8-connected pixels to `fill`, per NCHW plane.
    [[nodiscard]] LFS_CORE_API Tensor fill_small_background(const Tensor& scores, float fill);

    // Sets foreground (score > 0) components of at most eight 8-connected pixels to `fill`, per NCHW plane.
    [[nodiscard]] LFS_CORE_API Tensor remove_small_foreground(const Tensor& scores, float fill);

    // Axial rotary position encoding on [B, heads, N, d]; trailing pointer tokens are not rotated.
    [[nodiscard]] LFS_CORE_API Tensor rotary_embedding_2d(const Tensor& input, int height, int width,
                                                          int excluded_tokens = 0);

    [[nodiscard]] LFS_CORE_API Tensor max_pool2d(const Tensor& input, int kernel_h, int kernel_w,
                                                 int stride_h, int stride_w, int pad_h, int pad_w);

    // count_include_pad matches ONNX AveragePool (true) vs PyTorch (false).
    [[nodiscard]] LFS_CORE_API Tensor avg_pool2d(const Tensor& input, int kernel_h, int kernel_w,
                                                 int stride_h, int stride_w, int pad_h, int pad_w,
                                                 bool count_include_pad = true);

    [[nodiscard]] LFS_CORE_API Tensor gelu(const Tensor& input,
                                           GELUApprox approx = GELUApprox::Erf);
    [[nodiscard]] LFS_CORE_API Tensor silu(const Tensor& input);
    [[nodiscard]] LFS_CORE_API Tensor relu(const Tensor& input);
    [[nodiscard]] LFS_CORE_API Tensor sigmoid(const Tensor& input);

    // Channel-wise LayerNorm on NCHW (SAM LayerNorm2d): permute + layer_norm.
    [[nodiscard]] LFS_CORE_API Tensor layer_norm_2d(const Tensor& input, const Tensor& weight,
                                                    const Tensor& bias, float eps = 1e-6f);

    // Random-Fourier PE: coords [..., 2] in [0, 1], gaussian [2, F], out [..., 2F].
    [[nodiscard]] LFS_CORE_API Tensor fourier_pe(const Tensor& coords, const Tensor& gaussian);

    // Dense grid PE as NCHW [1, 2F, H, W], matching PositionEmbeddingRandom.forward.
    [[nodiscard]] LFS_CORE_API Tensor fourier_pe_grid(int height, int width, const Tensor& gaussian,
                                                      DataType dtype, Device device,
                                                      cudaStream_t stream);

    [[nodiscard]] LFS_CORE_API Tensor cast(const Tensor& input, DataType dtype);

    // qkv is [B, S, 3*H*D] or [B, S, 3, H, D]. Returns Q,K,V each [B, H, S, D].
    [[nodiscard]] LFS_CORE_API std::array<Tensor, 3> split_qkv(const Tensor& qkv, int heads);

    // qkv is BHWC [B, H, W, 3*heads*d] packed as [3, heads, d] on the last dim.
    // Returns Q,K,V each [B*nH*nW, heads, window*window, d], with bottom/right
    // pad zeros (same padding as window_partition_2d).
    [[nodiscard]] LFS_CORE_API std::array<Tensor, 3>
    split_qkv_window_2d(const Tensor& qkv, int heads, int window, const Tensor* bias = nullptr);

    // context [B, H, S, D] -> [B, S, H*D].
    [[nodiscard]] LFS_CORE_API Tensor merge_heads(const Tensor& context);

    // context [B*nH*nW, heads, window*window, d] -> [B, orig_h, orig_w, heads*d].
    // orig_h/orig_w are the unpadded spatial size (pad is cropped).
    [[nodiscard]] LFS_CORE_API Tensor merge_heads_unwindow_2d(const Tensor& context, int window,
                                                              int orig_h, int orig_w);

    // Max-pool 2x2 stride-2 over the spatial sequence of [B, heads, H*W, D].
    // height*width must equal S. Output is [B, heads, (H/2)*(W/2), D].
    [[nodiscard]] LFS_CORE_API Tensor max_pool_heads_2d(const Tensor& input, int height,
                                                        int width);

    // Max-pool 2x2 stride-2 on BHWC [B, H, W, C] -> [B, H/2, W/2, C].
    [[nodiscard]] LFS_CORE_API Tensor max_pool2d_bhwc(const Tensor& input);

    // Unit-circle UV coordinate grid as NCHW [1, 2, H, W].
    [[nodiscard]] LFS_CORE_API Tensor uv_grid(int height, int width, float aspect, DataType dtype,
                                              Device device, cudaStream_t stream);

    // y = x + hidden * gamma with gamma broadcast on the last dimension.
    [[nodiscard]] LFS_CORE_API Tensor residual_scale(const Tensor& x, const Tensor& hidden,
                                                     const Tensor& gamma);

    // Edge-aware camera-space OpenCV unit normals [1, H, W, 3] (pointing toward the camera)
    // from depth [1, H, W] (float32 CUDA) and optional validity mask [1, H, W] (float32 CUDA).
    [[nodiscard]] LFS_CORE_API Tensor depth_to_normal(const Tensor& depth,
                                                      const Tensor* mask,
                                                      float fx, float fy, float cx, float cy,
                                                      float edge_rel_thresh = 0.06f);

    // Suppress mask values along 4-neighbor depth discontinuities (linear ramp 1 -> 0 over [rel_lo, rel_hi]).
    // depth and mask are [1, H, W] float32 CUDA tensors.
    [[nodiscard]] LFS_CORE_API Tensor suppress_depth_edges(const Tensor& depth,
                                                           const Tensor& mask,
                                                           float rel_lo = 0.06f,
                                                           float rel_hi = 0.12f);

    // 3x3 convex upsampling of [1, 2, lh, lw] tangent coords with [1, 9*up*up, lh, lw] logits,
    // mapped to unit sphere rays [1, lh*up, lw*up, 3] (and optional tangent [1, lh*up, lw*up, 2]).
    [[nodiscard]] LFS_CORE_API std::pair<Tensor, Tensor>
    convex_upsample_expmap(const Tensor& tangent_low, const Tensor& weight_logits, int up_factor);

} // namespace lfs::core::nn
