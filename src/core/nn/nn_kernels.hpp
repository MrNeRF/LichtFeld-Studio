/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/tensor_fwd.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::core::nn::kernels {
    void layer_norm_fp32_welford(const float* x, const float* weight, const float* bias,
                                 float* y, int rows, int cols, float eps, cudaStream_t stream);
    void layer_norm_fp32_welford_to_fp16(const float* x, const float* weight, const float* bias,
                                         void* y_f16, int rows, int cols, float eps,
                                         cudaStream_t stream);
    void residual_add_scaled_fp16_to_fp32(const float* x, const void* res_f16, const float* gamma,
                                          float* y_f32, int rows, int cols, cudaStream_t stream);
    void concat_cls_add_pe(const void* cls, const void* tokens, const void* pe, void* out,
                           int batch, int num_patches, int embed_dim, DataType dtype,
                           cudaStream_t stream);
    void scale_batch_slices_f32(float* data, const float* scales, int batch, int slice_elems,
                                cudaStream_t stream);
    void hwc_to_nchw_f32(const float* hwc, float* nchw, int batch, int height, int width,
                         cudaStream_t stream);
    void gemm_fp16_splitk2(const void* x, const void* weight, const void* bias, void* y,
                           int rows, int cols, int inner, cudaStream_t stream);
    void add_channel_bias_half(void* values, const void* bias, int channels, int pixels,
                               cudaStream_t stream);
    void normalize_rgb(const float* input, const float* mean, const float* stddev,
                       void* output, int pixels, DataType dtype, cudaStream_t stream,
                       int batch = 1);
    struct DeformableLevels {
        int height[4]{};
        int width[4]{};
        long long offset[4]{};
        int count = 0;
    };
    void deformable_attention(const void* value, const void* locations, const void* weights,
                              void* output, long long batch, long long spatial, long long queries,
                              long long heads, long long channels, long long points,
                              DeformableLevels levels, DataType dtype, cudaStream_t stream);
    void llmdet_fusion_bi_attention(const void* qv, const void* vv, const void* kt, const void* vt,
                                    void* ctx_v, void* ctx_t, float* scores_buf, int* max_buf,
                                    float* partial_t_buf, int spatial, int text_len, int heads,
                                    int k_splits, DataType dtype, cudaStream_t stream);
    void llmdet_deformable_attention_fused(const void* value, const void* offsets,
                                           const void* attn_logits, const float* reference,
                                           void* output, long long batch, long long spatial,
                                           long long queries, DeformableLevels levels,
                                           bool ref_is_4d, DataType dtype, cudaStream_t stream);
    void swin_shift_window_partition(const void* input, void* output, int h, int w, int hp, int wp,
                                     int c, int shift, const int* window_order, DataType dtype,
                                     cudaStream_t stream);
    void swin_unwindow_shift_add(const void* windows, const void* residual, void* output, int h,
                                 int w, int hp, int wp, int c, int shift, const int* window_restore,
                                 DataType dtype, cudaStream_t stream);
    void swin_downsample_2x2(const void* input, void* output, int h, int w, int c, DataType dtype,
                             cudaStream_t stream);
    void resample_pil_axis(const float* input, float* output, const int* bounds, const int* coefficients,
                           int taps, int planes, int in_h, int in_w, int out_h, int out_w,
                           bool horizontal, cudaStream_t stream);
    void round_bfloat16(const float* input, float* output, size_t count, cudaStream_t stream);
    void dilate_binary_disk(const float* input, float* horizontal_distance, float* output,
                            int planes, int height, int width, int radius, cudaStream_t stream);
    void fill_small_background(const float* input, float* output, int planes, int height, int width, float fill,
                               cudaStream_t stream);
    void remove_small_foreground(const float* input, float* output, int planes, int height, int width, float fill,
                                 cudaStream_t stream);
    void rotary_embedding_2d(const void* input, void* output, int sequences, int tokens, int dim,
                             int height, int width, int excluded_tokens, DataType dtype, cudaStream_t stream);

    // Activation integers match lfs::core::nn::Activation.
    // Coord/resize integers match CoordTransform / ResizeMode.

    // trans_c stores C as [N, M] (column-major / NCHW) instead of [M, N].
    // Bias is always along N (added to every M row of a given column).
    // residual, if non-null, is [M, N] row-major added after scale.
    // scale, if non-null, is [N] multiplied after bias/activation.
    // scatter_h > 0 selects a 2x2 stride-2 conv-transpose store: M = Nimg*H*W,
    // N = Cout*4, C is NCHW [Cout, 2H, 2W].
    void gemm(const void* a, const void* b, void* c, int m, int n, int k,
              long long stride_a, long long stride_b, long long stride_c, int batch,
              bool trans_a, bool trans_b, const void* bias, int activation,
              DataType dtype, cudaStream_t stream, bool trans_c = false,
              const void* residual = nullptr, const void* scale = nullptr,
              int scatter_h = 0, int scatter_w = 0);

    // Implicit GEMM conv: A is gathered from NCHW input (never materialised).
    // Output is NCHW. Weight is OIHW. Bias, if non-null, is [C_out]. The
    // tensor-core path needs a tap-major weight copy: either a prebuilt
    // weight_taps, or weight_scratch of conv2d_weight_scratch_bytes() to build
    // one per call. With neither the WMMA path runs.
    void conv2d_implicit(const void* input, const void* weight, const void* weight_taps,
                         const void* bias, void* output, void* weight_scratch, int n, int cin,
                         int h, int w, int cout, int kh, int kw, int out_h, int out_w,
                         int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w,
                         int pad_mode, int activation, DataType dtype, cudaStream_t stream);

    std::size_t conv2d_weight_scratch_bytes(int cout, int cin, DataType dtype);

    // sm_80+ tensor-core path for the 3x3 implicit conv on tap-major
    // ([9][C_out][C_in]) fp16 weights built by conv3x3_weight_taps from OIHW.
    bool conv3x3_mma_available();
    void conv3x3_weight_taps(const void* weight, void* weight_taps, int cout, int cin,
                             cudaStream_t stream);
    void conv2d_implicit_3x3_mma(const void* input, const void* weight_taps, const void* bias,
                                 void* output, int n, int cin, int h, int w, int cout, int out_h,
                                 int out_w, int pad_mode, int activation, cudaStream_t stream);

    // LPIPS layer 1: fp32 RGB [N][3][H][W], per-channel ((2x-1 | x) - shift) / scale
    // folded into the gather, 3x3 zero-padded conv with 64 fp16 OIHW filters,
    // bias and ReLU, fp16 NCHW output.
    void lpips_rgb_conv3x3(const float* input, const void* weight, const void* bias, void* output,
                           const float* shift, const float* scale, bool official_scaling, int n,
                           int h, int w, cudaStream_t stream);

    // LPIPS block tail: channel-normalised, lin-weighted squared distance of two
    // fp16 NCHW feature maps accumulated into *result (caller zeroes it), with
    // an optional fused 2x2 stride-2 max pool of both maps into pooled_x/y.
    // Optional per-position weights (row stride weights_width) are addressed at
    // (row + weights_y0, col + weights_x0).
    void lpips_pool_reduce(const void* x, const void* y, const void* lin_weight, float* result,
                           void* pooled_x, void* pooled_y, int n, int channels, int h, int w,
                           int interior_y0, int interior_y1, int interior_x0, int interior_x1,
                           float inv_count, const float* weights, int weights_width,
                           int weights_y0, int weights_x0, cudaStream_t stream);

    void layer_norm(const void* x, const void* weight, const void* bias, void* y,
                    int rows, int cols, float eps, DataType dtype, cudaStream_t stream);

    void layer_norm_2d(const void* x, const void* weight, const void* bias, void* y,
                       int n, int c, int h, int w, float eps, DataType dtype, cudaStream_t stream);

    void sam2_candidate_areas(const void* low_res, float* areas_out, int num_candidates,
                              int pixels, DataType dtype, cudaStream_t stream);

    void sam2_select_single_mask(const void* low_res, const void* iou, float* out_mask_f32,
                                 float* out_iou_f32, int* scratch_idx, int pixels,
                                 float stability_delta, float min_stability, DataType dtype,
                                 cudaStream_t stream);

    void select_better_mask_f32(const float* low_a, const float* iou_a,
                                const float* low_b, const float* iou_b,
                                float* out_low, float* out_iou, int pixels,
                                cudaStream_t stream);

    void bool_mask_to_u8(const bool* object, const bool* circle, std::uint8_t* out,
                         std::size_t count, bool keep_subject, cudaStream_t stream);

    void rms_norm(const void* x, const void* weight, void* y, int rows, int cols,
                  float eps, DataType dtype, cudaStream_t stream);

    void softmax(const void* x, const void* mask, void* y, int rows, int cols,
                 long long mask_stride_row, long long mask_stride_col, bool has_mask,
                 DataType dtype, cudaStream_t stream);

    void attention(const void* q, const void* k, const void* v, const void* mask, void* o,
                   int batch, int heads, int n_q, int n_k, int d, float scale,
                   long long mask_sb, long long mask_sh, long long mask_sq, long long mask_sk,
                   bool has_mask, DataType dtype, cudaStream_t stream,
                   bool autocast_schedule = false);

    void im2col(const void* input, void* col, int n, int c, int h, int w, int k_h, int k_w,
                int out_h, int out_w, int stride_h, int stride_w, int pad_h, int pad_w,
                int dil_h, int dil_w, int c_start, int c_count, int pad_mode, DataType dtype,
                cudaStream_t stream);

    // Convolution with one input and one output channel per group; weight [C, 1, k_h, k_w], NCHW in and out.
    void depthwise_conv2d(const void* input, const void* weight, const void* bias, void* output, int n, int c,
                          int h, int w, int k_h, int k_w, int out_h, int out_w, int stride_h, int stride_w, int pad_h,
                          int pad_w, int dil_h, int dil_w, int pad_mode, DataType dtype, cudaStream_t stream);

    void col2im(const void* col, void* output, int n, int c, int h, int w, int k_h, int k_w,
                int in_h, int in_w, int stride_h, int stride_w, int pad_h, int pad_w,
                int dil_h, int dil_w, int c_start, int c_count, DataType dtype,
                cudaStream_t stream);

    void resize_bilinear_antialiased_axis(const void* input, void* output, int planes,
                                          int in_h, int in_w, int out_h, int out_w,
                                          bool horizontal, DataType dtype, cudaStream_t stream);

    void resize2d(const void* input, void* output, int n, int c, int in_h, int in_w,
                  int out_h, int out_w, int mode, int coord, DataType dtype,
                  cudaStream_t stream);
    void resize2d_scaled(const void* input, void* output, int n, int c, int in_h, int in_w,
                         int out_h, int out_w, int mode, float inverse_scale_h,
                         float inverse_scale_w, DataType dtype, cudaStream_t stream);
    void resize_bilinear_aa(const float* input, float* output, float* workspace, int n, int c,
                            int in_h, int in_w, int out_h, int out_w, cudaStream_t stream);

    void max_pool2d(const void* input, void* output, int n, int c, int in_h, int in_w,
                    int out_h, int out_w, int k_h, int k_w, int stride_h, int stride_w,
                    int pad_h, int pad_w, DataType dtype, cudaStream_t stream);

    void avg_pool2d(const void* input, void* output, int n, int c, int in_h, int in_w,
                    int out_h, int out_w, int k_h, int k_w, int stride_h, int stride_w,
                    int pad_h, int pad_w, bool count_include_pad, DataType dtype,
                    cudaStream_t stream);

    void gelu(const void* x, void* y, std::size_t n, int approx, DataType dtype,
              cudaStream_t stream);

    void silu(const void* x, void* y, std::size_t n, DataType dtype, cudaStream_t stream);

    void relu(const void* x, void* y, std::size_t n, DataType dtype, cudaStream_t stream);

    void sigmoid(const void* x, void* y, std::size_t n, DataType dtype, cudaStream_t stream);

    void window_partition_2d(const void* input, void* output, int batch, int height, int width,
                             int channels, int window, int n_h, int n_w, DataType dtype,
                             cudaStream_t stream);

    void window_unpartition_2d(const void* windows, void* output, int batch, int height, int width,
                               int channels, int window, int n_h, int n_w, DataType dtype,
                               cudaStream_t stream);

    void fourier_pe_coords(const void* coords, const void* gaussian, void* output, int count,
                           int feats, DataType dtype, cudaStream_t stream);

    void fourier_pe_grid(const void* gaussian, void* output, int height, int width, int feats,
                         DataType dtype, cudaStream_t stream);

    void channel_bias(void* nchw, const void* bias, int n, int c, int spatial, DataType dtype,
                      cudaStream_t stream);

    // qkv is [B, S, 3, H, D] packed; q/k/v are [B, H, S, D].
    void split_qkv(const void* qkv, void* q, void* k, void* v, int batch, int seq, int heads,
                   int d, DataType dtype, cudaStream_t stream);

    // qkv is [B, H, W, 3*heads*d] packed as [3, heads, d] on the last dim.
    // Writes Q/K/V as windowed [B*nH*nW, heads, window*window, d], zero-filling
    // the bottom/right pad so H/W need not be multiples of `window`.
    void split_qkv_window_2d(const void* qkv, void* q, void* k, void* v, int batch, int height,
                             int width, int heads, int d, int window, int n_h, int n_w,
                             const void* bias, DataType dtype, cudaStream_t stream);

    // context [B, H, S, D] -> packed [B, S, H, D].
    void merge_heads(const void* context, void* packed, int batch, int heads, int seq, int d,
                     DataType dtype, cudaStream_t stream);

    // Inverse of split_qkv_window_2d on the Q layout: [B*nH*nW, heads, ws*ws, d]
    // -> [B, orig_h, orig_w, heads*d], cropping pad.
    void merge_heads_unwindow_2d(const void* context, void* packed, int batch, int orig_h,
                                 int orig_w, int heads, int d, int window, int n_h, int n_w,
                                 DataType dtype, cudaStream_t stream);

    // 2x2 stride-2 max-pool over the spatial sequence of [B, heads, H*W, D].
    void max_pool_heads_2d(const void* input, void* output, int batch, int heads, int height,
                           int width, int d, DataType dtype, cudaStream_t stream);

    // 2x2 stride-2 max-pool on BHWC [B, H, W, C] -> [B, H/2, W/2, C].
    void max_pool2d_bhwc(const void* input, void* output, int batch, int height, int width,
                         int channels, DataType dtype, cudaStream_t stream);

    void uv_grid(void* output, int height, int width, float u0, float u1, float v0, float v1,
                 DataType dtype, cudaStream_t stream);

    // y = x + hidden * gamma, gamma has `cols` elements.
    void residual_scale(const void* x, const void* hidden, const void* gamma, void* y, int rows,
                        int cols, DataType dtype, cudaStream_t stream);

    // Edge-aware OpenCV camera-space unit normals [B, H, W, 3] from metric/canonical depth [B, H, W].
    // Normals point toward the camera (dot(n, ray) < 0); invalid/sky pixels output (0, 0, 0).
    void depth_to_normal(const float* depth, const float* mask, float* normal,
                         int height, int width, float fx, float fy, float cx, float cy,
                         float edge_rel_thresh, cudaStream_t stream, int batch = 1);

    // Suppress mask values along 4-neighbor depth discontinuities (linear ramp 1 -> 0 over [rel_lo, rel_hi]).
    void suppress_depth_edges(const float* depth, const float* mask_in, float* mask_out,
                              int height, int width, float rel_lo, float rel_hi,
                              cudaStream_t stream, int batch = 1);

    // 3x3 convex upsampling (up_factor x up_factor) of 2D tangent coordinates + Unit3 expmap at (0,0,1).
    // tangent_low: [1, 2, lh, lw] fp32; weight_logits: [1, 9*up*up, lh, lw] fp32.
    // rays_out: [1, lh*up, lw*up, 3] fp32; tangent_out (optional): [1, lh*up, lw*up, 2] fp32.
    void convex_upsample_expmap(const float* tangent_low, const float* weight_logits,
                                float* rays_out, float* tangent_out,
                                int lh, int lw, int up_factor, cudaStream_t stream);

} // namespace lfs::core::nn::kernels
