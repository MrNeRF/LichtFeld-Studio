/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/nn/models/sam2.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/source_site.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_execution.hpp"
#include "model_ops.hpp"
#include "nn_nvtx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <utility>
#include <vector>

namespace lfs::core::nn::models {
    namespace {

        constexpr int kImage = 1024;
        constexpr int kEmbed = 64;
        constexpr int kDim = 256;
        constexpr int kDepth = 24;
        constexpr int kDecDepth = 2;
        constexpr int kDecHeads = 8;
        constexpr float kHieraEps = 1e-6f;
        constexpr float kDecLnEps = 1e-5f;
        constexpr float kLn2dEps = 1e-6f;
        constexpr std::array<int, kDepth> kWindow = {
            8, 8, 8, 4, 4, 4, 14, 14, 14, 14, 14, 14, 0, 14, 14, 14, 0, 14, 14, 14, 0, 14, 7, 7};
        constexpr std::array<int, 3> kQPool = {2, 5, 21};
        constexpr std::array<int, 4> kStageEnds = {1, 4, 20, 23};

        TensorShape shape_of(std::initializer_list<std::size_t> dims) {
            return TensorShape(std::vector<std::size_t>(dims));
        }

        lfs::Error sam_error(const lfs::ErrorCode code, std::string detail) {
            return lfs::make_error({
                .code = code,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "SAM2 inference failed",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        Tensor as_compute(Tensor t, DataType dtype) {
            if (t.dtype() != dtype) {
                t = t.to(dtype);
            }
            return t;
        }

        bool is_q_pool(int index) {
            return index == kQPool[0] || index == kQPool[1] || index == kQPool[2];
        }

        int hiera_heads(int dim_out) {
            LFS_ASSERT_MSG(dim_out % 56 == 0, "unexpected Hiera dim_out");
            return dim_out / 56;
        }

        std::string blk(int index, std::string_view suffix) {
            return std::format("image_encoder.trunk.blocks.{}.{}", index, suffix);
        }

        std::string dec_layer(int layer, std::string_view suffix) {
            return std::format("sam_mask_decoder.transformer.layers.{}.{}", layer, suffix);
        }

    } // namespace

    lfs::Result<Tensor> Sam2::postprocess_masks(const Tensor& logits) const {
        if (!image_set_ || !logits.is_valid() || logits.device() != device_ ||
            logits.dtype() != DataType::Float32 || logits.ndim() != 3 || !logits.size(0) ||
            logits.size(1) != kEmbed * 4 || logits.size(2) != kEmbed * 4)
            return sam_error(lfs::ErrorCode::InvalidArgument, "SAM2 mask postprocessing requires an encoded image and float32 decoder logits");
        const core::CUDAStreamGuard stream_guard(image_stream_);
        return resize2d(logits.unsqueeze(1), orig_h_, orig_w_, ResizeMode::Bilinear,
                        CoordTransform::HalfPixel)
            .squeeze(1)
            .contiguous();
    }

    lfs::Result<Sam2> Sam2::load(const std::filesystem::path& weights, Device device,
                                 std::optional<DataType> compute) {
        auto file = WeightFile::open(weights);
        if (!file) {
            return std::move(file.error());
        }
        return load(*file, device, compute);
    }

    lfs::Result<Sam2> Sam2::load(const WeightFile& file, Device device,
                                 std::optional<DataType> compute) {
        if (device != Device::GPU) {
            return sam_error(lfs::ErrorCode::InvalidArgument, "SAM2 requires a GPU device");
        }
        DataType dtype = DataType::Float32;
        if (compute) {
            dtype = *compute;
        } else {
            for (const auto& name : file.names()) {
                const auto* info = file.info(name);
                if (info && info->dtype == DataType::Float16) {
                    dtype = DataType::Float16;
                    break;
                }
            }
        }
        if (dtype != DataType::Float16 && dtype != DataType::Float32) {
            return sam_error(lfs::ErrorCode::InvalidArgument,
                             "SAM2 compute dtype must be float16 or float32");
        }
        auto loaded = file.load_all(device, dtype);
        if (!loaded) {
            return std::move(loaded.error());
        }
        Sam2 model;
        model.device_ = device;
        model.compute_ = dtype;
        model.encoder_compute_ = dtype;
        model.weights_ = std::move(*loaded);
        model_ops::release_unused_pool_memory();
        const std::array<const char*, 8> required = {
            "image_encoder.trunk.patch_embed.proj.weight",
            "image_encoder.trunk.pos_embed",
            "image_encoder.neck.convs.0.conv.weight",
            "no_mem_embed",
            "sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
            "sam_mask_decoder.transformer.norm_final_attn.weight",
            "sam_mask_decoder.conv_s0.weight",
            "sam_mask_decoder.mask_tokens.weight",
        };
        for (const char* name : required) {
            if (!model.weights_.contains(name)) {
                return sam_error(lfs::ErrorCode::NotFound,
                                 std::format("weight file is missing {}", name));
            }
        }
        model.mean_ = Tensor::from_vector({0.485f, 0.456f, 0.406f}, shape_of({1, 3, 1, 1}), device);
        model.std_ = Tensor::from_vector({0.229f, 0.224f, 0.225f}, shape_of({1, 3, 1, 1}), device);
        return model;
    }

    std::size_t Sam2::weights_bytes() const {
        std::size_t bytes = 0;
        for (const auto* weights : {&weights_, &encoder_weights_}) {
            for (const auto& [name, tensor] : *weights) {
                (void)name;
                if (tensor.is_valid()) {
                    bytes += tensor.bytes();
                }
            }
        }
        return bytes;
    }

    void Sam2::set_encoder_dtype(const DataType dtype) {
        LFS_ASSERT_MSG(dtype == DataType::Float16 || dtype == DataType::Float32, "SAM2 encoder dtype must be float16 or float32");
        if (encoder_compute_ == dtype)
            return;
        encoder_compute_ = dtype;
        encoder_weights_.clear();
        pos_embed_ = Tensor();
        if (dtype == compute_)
            return;
        for (const auto& [name, tensor] : weights_)
            if (name.starts_with("image_encoder.") ||
                name.starts_with("sam_mask_decoder.conv_s0.") ||
                name.starts_with("sam_mask_decoder.conv_s1."))
                encoder_weights_.emplace(name, tensor.to(dtype));
    }

    const Tensor& Sam2::w(std::string_view name) const {
        if (encoding_ && !encoder_weights_.empty())
            if (const auto half = encoder_weights_.find(std::string(name)); half != encoder_weights_.end())
                return half->second;
        const auto it = weights_.find(std::string(name));
        LFS_ASSERT_MSG(it != weights_.end(), std::format("SAM2 weight {} is not loaded", name));
        return it->second;
    }

    Tensor Sam2::ensure_workspace(std::size_t bytes, const Tensor& like) {
        if (bytes == 0) {
            return like;
        }
        if (workspace_.is_valid() && workspace_.bytes() >= bytes &&
            workspace_.dtype() == like.dtype() && workspace_.device() == like.device()) {
            workspace_.set_stream(like.stream());
            return workspace_;
        }
        const std::size_t elem = dtype_size(like.dtype());
        const std::size_t count = (bytes + elem - 1) / elem;
        // The workspace outlives the forward pass, so it must not come from the activation arena, which every forward
        // rewinds and hands out again: the next predict's activations would alias the convolutions' scratch.
        ActivationArena* prev = ActivationArena::current();
        ActivationArena::bind(nullptr);
        workspace_ = Tensor::empty(shape_of({count}), like.device(), like.dtype());
        ActivationArena::bind(prev);
        workspace_.set_stream(like.stream());
        return workspace_;
    }

    void Sam2::capture_tap(Tensor& slot, const Tensor& src) {
        ActivationArena::bind(nullptr);
        slot = src.to(DataType::Float32);
        ActivationArena::bind(&arena_);
    }

    Tensor Sam2::conv1x1(const Tensor& x, std::string_view weight, std::string_view bias) {
        Conv2dParams p;
        return conv_k(x, weight, bias, p);
    }

    Tensor Sam2::conv_k(const Tensor& x, std::string_view weight, std::string_view bias,
                        const Conv2dParams& params) {
        const auto& ww = w(weight);
        const auto bytes = conv2d_workspace_bytes(x.shape(), ww.shape(), params, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        return conv2d(x, ww, &w(bias), params, &ws);
    }

    Tensor Sam2::conv_transpose2x(const Tensor& x, std::string_view weight, std::string_view bias) {
        Conv2dParams p;
        p.stride_h = 2;
        p.stride_w = 2;
        const auto& ww = w(weight);
        const auto bytes = conv_transpose2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        return conv_transpose2d(x, ww, &w(bias), p, &ws);
    }

    Tensor Sam2::lin(const Tensor& x, std::string_view weight, std::string_view bias,
                     Activation activation, const Tensor* residual) {
        return linear(x, w(weight), &w(bias), activation, residual);
    }

    Tensor Sam2::pool_bhwc(const Tensor& x) {
        return max_pool2d_bhwc(x);
    }

    Tensor Sam2::lin_conv1x1(const Tensor& bhwc, std::string_view weight, std::string_view bias) {
        const auto& ww = w(weight);
        auto w2d = ww.reshape(shape_of({ww.shape()[0], ww.shape()[1]}));
        return linear(bhwc, w2d, &w(bias));
    }

    Tensor Sam2::hiera_pos_embed(int token_h, int token_w, cudaStream_t stream) {
        NvtxRange nvtx("sam2/pos_embed");
        if (pos_embed_.is_valid() && pos_embed_h_ == token_h && pos_embed_w_ == token_w) {
            pos_embed_.set_stream(stream);
            return pos_embed_;
        }
        ActivationArena* prev = ActivationArena::current();
        ActivationArena::bind(nullptr);
        auto pe = w("image_encoder.trunk.pos_embed");
        pe.set_stream(stream);
        auto resized = resize2d(pe, token_h, token_w, ResizeMode::Cubic, CoordTransform::HalfPixel);
        auto win = w("image_encoder.trunk.pos_embed_window");
        const int wh = static_cast<int>(win.shape()[2]);
        const int ww = static_cast<int>(win.shape()[3]);
        LFS_ASSERT_MSG(token_h % wh == 0 && token_w % ww == 0, "pos_embed_window does not tile");
        const int nh = token_h / wh;
        const int nw = token_w / ww;
        auto tiled =
            win.reshape(shape_of({1, win.shape()[1], 1, static_cast<std::size_t>(wh), 1,
                                  static_cast<std::size_t>(ww)}))
                .expand(shape_of({1, win.shape()[1], static_cast<std::size_t>(nh),
                                  static_cast<std::size_t>(wh), static_cast<std::size_t>(nw),
                                  static_cast<std::size_t>(ww)}))
                .contiguous()
                .reshape(shape_of({1, win.shape()[1], static_cast<std::size_t>(token_h),
                                   static_cast<std::size_t>(token_w)}));
        auto pos = resized.add(tiled);
        pos_embed_ = pos.permute({0, 2, 3, 1}).contiguous();
        pos_embed_h_ = token_h;
        pos_embed_w_ = token_w;
        ActivationArena::bind(prev);
        return pos_embed_;
    }

    Tensor Sam2::hiera_block(const Tensor& x, int index) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "sam2/block%d", index);
        NvtxRange block_nvtx(tag);
        const std::size_t block_mark = ActivationArena::current() ? ActivationArena::current()->mark() : 0;
        auto shortcut = x;
        auto xn = layer_norm(x, w(blk(index, "norm1.weight")), w(blk(index, "norm1.bias")),
                             kHieraEps);
        const bool q_pool = is_q_pool(index);
        if (q_pool) {
            shortcut = pool_bhwc(lin(xn, blk(index, "proj.weight"), blk(index, "proj.bias")));
        }
        const int orig_win = kWindow[static_cast<std::size_t>(index)];
        int H = static_cast<int>(xn.shape()[1]);
        int W = static_cast<int>(xn.shape()[2]);
        const bool fuse_win = orig_win > 0;

        Tensor xa;
        if (fuse_win) {
            auto qkv = lin(xn, blk(index, "attn.qkv.weight"), blk(index, "attn.qkv.bias"));
            const int dim_out = static_cast<int>(qkv.shape()[3]) / 3;
            const int heads = hiera_heads(dim_out);
            const auto& qkv_bias = w(blk(index, "attn.qkv.bias"));
            auto split = split_qkv_window_2d(qkv, heads, orig_win, &qkv_bias);
            Tensor q = std::move(split[0]);
            Tensor k = std::move(split[1]);
            Tensor v = std::move(split[2]);
            int used_win = orig_win;
            if (q_pool) {
                q = max_pool_heads_2d(q, orig_win, orig_win);
                used_win = orig_win / 2;
                H = static_cast<int>(shortcut.shape()[1]);
                W = static_cast<int>(shortcut.shape()[2]);
            }
            auto ctx = attention(q, k, v);
            xa = merge_heads_unwindow_2d(ctx, used_win, H, W);
            xa = lin(xa, blk(index, "attn.proj.weight"), blk(index, "attn.proj.bias"),
                     Activation::None, &shortcut);
        } else {
            const int b = static_cast<int>(xn.shape()[0]);
            auto qkv = lin(xn, blk(index, "attn.qkv.weight"), blk(index, "attn.qkv.bias"));
            const int dim_out = static_cast<int>(qkv.shape()[3]) / 3;
            const int heads = hiera_heads(dim_out);
            auto packed = qkv.reshape(shape_of({static_cast<std::size_t>(b),
                                                static_cast<std::size_t>(H) *
                                                    static_cast<std::size_t>(W),
                                                static_cast<std::size_t>(dim_out) * 3}));
            auto split = split_qkv(packed, heads);
            auto ctx = merge_heads(attention(split[0], split[1], split[2]));
            auto spatial =
                ctx.reshape(shape_of({static_cast<std::size_t>(b), static_cast<std::size_t>(H),
                                      static_cast<std::size_t>(W),
                                      static_cast<std::size_t>(dim_out)}));
            xa = lin(spatial, blk(index, "attn.proj.weight"), blk(index, "attn.proj.bias"),
                     Activation::None, &shortcut);
        }
        auto y = xa;
        if (auto* arena = ActivationArena::current()) {
            ActivationArena::bind(nullptr);
            model_ops::recapture(token_hold_, y);
            ActivationArena::bind(arena);
            arena->rewind(block_mark);
            y = token_hold_;
        }
        auto n2 = layer_norm(y, w(blk(index, "norm2.weight")), w(blk(index, "norm2.bias")),
                             kHieraEps);
        auto h = lin(n2, blk(index, "mlp.layers.0.weight"), blk(index, "mlp.layers.0.bias"),
                     Activation::GeluErf);
        return lin(h, blk(index, "mlp.layers.1.weight"), blk(index, "mlp.layers.1.bias"),
                   Activation::None, &y);
    }

    Tensor Sam2::two_way_attn(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in,
                              std::string_view prefix, const Tensor* residual) {
        auto q = lin(q_in, std::format("{}.q_proj.weight", prefix),
                     std::format("{}.q_proj.bias", prefix));
        auto k = lin(k_in, std::format("{}.k_proj.weight", prefix),
                     std::format("{}.k_proj.bias", prefix));
        auto v = lin(v_in, std::format("{}.v_proj.weight", prefix),
                     std::format("{}.v_proj.bias", prefix));
        const int b = static_cast<int>(q.shape()[0]);
        const int nq = static_cast<int>(q.shape()[1]);
        const int nk = static_cast<int>(k.shape()[1]);
        const int internal = static_cast<int>(q.shape()[2]);
        const int d = internal / kDecHeads;
        auto qh = q.reshape(shape_of({static_cast<std::size_t>(b), static_cast<std::size_t>(nq),
                                      static_cast<std::size_t>(kDecHeads), static_cast<std::size_t>(d)}))
                      .permute({0, 2, 1, 3})
                      .contiguous();
        auto kh = k.reshape(shape_of({static_cast<std::size_t>(b), static_cast<std::size_t>(nk),
                                      static_cast<std::size_t>(kDecHeads), static_cast<std::size_t>(d)}))
                      .permute({0, 2, 1, 3})
                      .contiguous();
        auto vh = v.reshape(shape_of({static_cast<std::size_t>(b), static_cast<std::size_t>(nk),
                                      static_cast<std::size_t>(kDecHeads), static_cast<std::size_t>(d)}))
                      .permute({0, 2, 1, 3})
                      .contiguous();
        auto ctx = merge_heads(attention(qh, kh, vh));
        return lin(ctx, std::format("{}.out_proj.weight", prefix),
                   std::format("{}.out_proj.bias", prefix), Activation::None, residual);
    }

    std::pair<Tensor, Tensor> Sam2::two_way_block(const Tensor& queries, const Tensor& keys,
                                                  const Tensor& query_pe, const Tensor& key_pe,
                                                  int layer) {
        Tensor qy = queries;
        if (layer == 0) {
            qy = two_way_attn(qy, qy, qy, dec_layer(layer, "self_attn"));
        } else {
            auto q = qy.add(query_pe);
            qy = two_way_attn(q, q, qy, dec_layer(layer, "self_attn"), &qy);
        }
        qy = layer_norm(qy, w(dec_layer(layer, "norm1.weight")), w(dec_layer(layer, "norm1.bias")),
                        kDecLnEps);

        {
            auto q = qy.add(query_pe);
            auto k = keys.add(key_pe);
            qy = two_way_attn(q, k, keys, dec_layer(layer, "cross_attn_token_to_image"), &qy);
            qy = layer_norm(qy, w(dec_layer(layer, "norm2.weight")), w(dec_layer(layer, "norm2.bias")),
                            kDecLnEps);
        }
        {
            qy = mlp(qy, dec_layer(layer, "mlp"), 2, Activation::Relu, false, &qy);
            qy = layer_norm(qy, w(dec_layer(layer, "norm3.weight")), w(dec_layer(layer, "norm3.bias")),
                            kDecLnEps);
        }
        Tensor ky = keys;
        {
            auto q = qy.add(query_pe);
            auto k = ky.add(key_pe);
            ky = two_way_attn(k, q, qy, dec_layer(layer, "cross_attn_image_to_token"), &ky);
            ky = layer_norm(ky, w(dec_layer(layer, "norm4.weight")), w(dec_layer(layer, "norm4.bias")),
                            kDecLnEps);
        }
        return {std::move(qy), std::move(ky)};
    }

    std::pair<Tensor, Tensor> Sam2::two_way_transformer(const Tensor& image, const Tensor& image_pe_seq,
                                                        const Tensor& tokens) {
        NvtxRange nvtx("sam2/transformer");
        const int b = static_cast<int>(image.shape()[0]);
        const int c = static_cast<int>(image.shape()[1]);
        const int h = static_cast<int>(image.shape()[2]);
        const int ww = static_cast<int>(image.shape()[3]);
        auto keys = image.reshape(shape_of({static_cast<std::size_t>(b), static_cast<std::size_t>(c),
                                            static_cast<std::size_t>(h) * static_cast<std::size_t>(ww)}))
                        .permute({0, 2, 1})
                        .contiguous();
        const auto& key_pe = image_pe_seq;
        auto queries = tokens;
        for (int layer = 0; layer < kDecDepth; ++layer) {
            auto out = two_way_block(queries, keys, tokens, key_pe, layer);
            queries = std::move(out.first);
            keys = std::move(out.second);
        }
        auto q = queries.add(tokens);
        auto k = keys.add(key_pe);
        queries = two_way_attn(q, k, keys, "sam_mask_decoder.transformer.final_attn_token_to_image", &queries);
        queries = layer_norm(queries, w("sam_mask_decoder.transformer.norm_final_attn.weight"),
                             w("sam_mask_decoder.transformer.norm_final_attn.bias"), kDecLnEps);
        return {std::move(queries), std::move(keys)};
    }

    Tensor Sam2::mlp(const Tensor& x, std::string_view prefix, int n_layers, Activation hidden_act,
                     bool sigmoid_out, const Tensor* residual) {
        Tensor y = x;
        for (int i = 0; i < n_layers; ++i) {
            const bool last = i + 1 == n_layers;
            y = lin(y, std::format("{}.layers.{}.weight", prefix, i),
                    std::format("{}.layers.{}.bias", prefix, i),
                    last ? Activation::None : hidden_act,
                    (last && !sigmoid_out) ? residual : nullptr);
        }
        if (sigmoid_out) {
            y = sigmoid(y);
            if (residual) {
                y = y.add(*residual);
            }
        }
        return y;
    }

    Tensor Sam2::encode_points(const std::vector<Sam2PointPrompt>& points,
                               const std::optional<std::array<float, 4>>& box) {
        NvtxRange nvtx("sam2/prompt");
        std::vector<Sam2PointPrompt> all;
        all.reserve(points.size() + 3);
        if (box) {
            all.push_back({(*box)[0], (*box)[1], 2});
            all.push_back({(*box)[2], (*box)[3], 3});
        }
        all.insert(all.end(), points.begin(), points.end());
        all.push_back({0.0f, 0.0f, -1});
        const int n = static_cast<int>(all.size());
        std::vector<float> coords(static_cast<std::size_t>(n) * 2);
        const float ow = static_cast<float>(std::max(orig_w_, 1));
        const float oh = static_cast<float>(std::max(orig_h_, 1));
        for (int i = 0; i < n; ++i) {
            const float x = all[static_cast<std::size_t>(i)].x / ow * static_cast<float>(kImage);
            const float y = all[static_cast<std::size_t>(i)].y / oh * static_cast<float>(kImage);
            coords[static_cast<std::size_t>(i) * 2 + 0] = (x + 0.5f) / static_cast<float>(kImage);
            coords[static_cast<std::size_t>(i) * 2 + 1] = (y + 0.5f) / static_cast<float>(kImage);
        }
        // Prompt uploads must follow earlier users of the same activation arena storage.
        auto coord_t = Tensor::from_vector(coords, shape_of({1, static_cast<std::size_t>(n), 2}), Device::CPU)
                           .to(device_, getCurrentCUDAStream());
        coord_t = as_compute(std::move(coord_t), compute_);
        auto pe = fourier_pe(coord_t, w("sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"));
        std::vector<Tensor> rows;
        rows.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            const int label = all[static_cast<std::size_t>(i)].label;
            if (label == -1) {
                rows.push_back(w("sam_prompt_encoder.not_a_point_embed.weight")
                                   .reshape(shape_of({1, 1, static_cast<std::size_t>(kDim)})));
            } else {
                LFS_ASSERT_MSG(label >= 0 && label <= 3, "point label must be -1 or 0..3");
                auto row = pe.slice(1, static_cast<std::size_t>(i), static_cast<std::size_t>(i + 1))
                               .contiguous();
                auto emb = w(std::format("sam_prompt_encoder.point_embeddings.{}.weight", label))
                               .reshape(shape_of({1, 1, static_cast<std::size_t>(kDim)}));
                rows.push_back(row.add(emb));
            }
        }
        return Tensor::cat(rows, 1);
    }

    lfs::Result<void> Sam2::set_image(const Tensor& image) {
        return run_encoder(image, nullptr);
    }

    lfs::Result<Sam2Taps> Sam2::set_image_with_taps(const Tensor& image) {
        Sam2Taps taps;
        auto st = run_encoder(image, &taps);
        if (!st) {
            return std::move(st.error());
        }
        encoder_taps_ = taps;
        encoder_taps_valid_ = true;
        return taps;
    }

    lfs::Result<Sam2Prediction> Sam2::predict(const std::vector<Sam2PointPrompt>& points,
                                              const std::optional<std::array<float, 4>>& box,
                                              bool multimask, const Tensor* mask_logits, const Sam2MaskOutput output) {
        if (mask_logits) {
            LFS_ASSERT_MSG(mask_logits->ndim() == 4 && mask_logits->size(0) == 1 && mask_logits->size(1) == 1 &&
                               mask_logits->size(2) == 256 && mask_logits->size(3) == 256,
                           "SAM2 mask prompts are 1 x 1 x 256 x 256 logits");
            const auto prompt = mask_logits->dtype() == compute_ ? *mask_logits : mask_logits->to(compute_);
            return run_decoder(points, box, multimask, nullptr, false, &prompt, output);
        }
        return run_decoder(points, box, multimask, nullptr, false, nullptr, output);
    }

    lfs::Result<std::pair<Sam2Prediction, Sam2Taps>>
    Sam2::predict_with_taps(const std::vector<Sam2PointPrompt>& points,
                            const std::optional<std::array<float, 4>>& box, bool multimask) {
        Sam2Taps taps = encoder_taps_valid_ ? encoder_taps_ : Sam2Taps{};
        auto pred = run_decoder(points, box, multimask, &taps);
        if (!pred) {
            return std::move(pred.error());
        }
        return std::make_pair(std::move(*pred), std::move(taps));
    }

    lfs::Result<void> Sam2::run_encoder(const Tensor& image, Sam2Taps* taps, bool video) {
        if (!image.is_valid() || image.ndim() != 4 || image.shape()[1] != 3) {
            return lfs::Result<void>::failure(
                sam_error(lfs::ErrorCode::InvalidArgument,
                          "SAM2 image must be NCHW with 3 channels"));
        }
        if (image.device() != Device::GPU) {
            return lfs::Result<void>::failure(
                sam_error(lfs::ErrorCode::InvalidArgument, "SAM2 image must be on the GPU"));
        }
        if (image.shape()[0] != 1) {
            return lfs::Result<void>::failure(
                sam_error(lfs::ErrorCode::InvalidArgument, "SAM2 set_image expects batch size 1"));
        }

        orig_h_ = static_cast<int>(image.shape()[2]);
        orig_w_ = static_cast<int>(image.shape()[3]);
        image_set_ = false;
        encoder_taps_valid_ = false;

        NvtxRange forward_nvtx("sam2/set_image");
        if (gpu_backend_of(image) != gpu_backend_of(weights_.begin()->second))
            return lfs::Result<void>::failure(sam_error(lfs::ErrorCode::InvalidArgument, "Image and model weights must use the same GPU backend"));
        GpuBackendScope backend_scope(*gpu_backend_of(image));
        const cudaStream_t fwd_stream = image.stream();
        image_stream_ = fwd_stream;
        lfs::core::CUDAStreamGuard stream_guard(fwd_stream);
        if (!weights_on_stream_) {
            for (auto& [name, tensor] : weights_) {
                (void)name;
                tensor.set_stream(fwd_stream);
            }
            for (auto& [name, tensor] : encoder_weights_) {
                (void)name;
                tensor.set_stream(fwd_stream);
            }
            mean_.sync_to_stream(fwd_stream);
            std_.sync_to_stream(fwd_stream);
            mean_.set_stream(fwd_stream);
            std_.set_stream(fwd_stream);
            weights_on_stream_ = true;
        }
        ActivationArenaGuard arena_guard(arena_);
        arena_.begin(fwd_stream);
        const model_ops::ArenaCloser arena_closer{arena_, mempool_trimmed_};
        StageProfile profile(fwd_stream, TensorExecutionTarget::current().backend() == GpuBackend::CUDA);

        Tensor img;
        {
            NvtxRange nvtx("sam2/preprocess");
            profile.mark("preprocess");
            img = image.contiguous();
            if (img.dtype() != DataType::Float32) {
                img = img.to(DataType::Float32);
            }
            img = video ? resize2d_pil(img, kImage, kImage)
                        : resize2d_bilinear_antialiased(img, kImage, kImage);
            img = model_ops::normalize_rgb(img, mean_, std_, encoder_compute_);
        }
        struct EncodingScope {
            bool& flag;
            explicit EncodingScope(bool& f) : flag(f) { flag = true; }
            ~EncodingScope() { flag = false; }
        } encoding_scope{encoding_};

        Tensor x;
        {
            NvtxRange nvtx("sam2/patch_embed");
            profile.mark("patch_embed");
            Conv2dParams patch;
            patch.stride_h = 4;
            patch.stride_w = 4;
            patch.pad_h = 3;
            patch.pad_w = 3;
            auto conv = conv_k(img, "image_encoder.trunk.patch_embed.proj.weight",
                               "image_encoder.trunk.patch_embed.proj.bias", patch);
            x = conv.permute({0, 2, 3, 1}).contiguous();
        }
        if (taps) {
            capture_tap(taps->patch_embed, x);
        }

        {
            NvtxRange nvtx("sam2/pos_embed_add");
            profile.mark("pos_embed");
            const int th = static_cast<int>(x.shape()[1]);
            const int tw = static_cast<int>(x.shape()[2]);
            auto pe = hiera_pos_embed(th, tw, img.stream());
            x = x.add(pe).contiguous();
        }
        ActivationArena::bind(nullptr);
        model_ops::recapture(token_hold_, x);
        ActivationArena::bind(&arena_);
        arena_.rewind(0);
        x = token_hold_;

        std::array<Tensor, 4> stages{};
        int stage_i = 0;
        for (int i = 0; i < kDepth; ++i) {
            char mark_name[16];
            std::snprintf(mark_name, sizeof(mark_name), "block%d", i);
            profile.mark(mark_name);
            const std::size_t block_mark = arena_.mark();
            x = hiera_block(x, i);
            if (taps) {
                capture_tap(taps->blocks[static_cast<std::size_t>(i)], x);
            }
            if (i == kStageEnds[static_cast<std::size_t>(stage_i)]) {
                // Keep stages in BHWC so FPN 1x1 convs and conv_s0/s1 hit aligned NT GEMM
                // and skip transposing 256x256x112 and 128x128x224 feature maps to NCHW.
                if (taps) {
                    capture_tap(taps->trunk_stage[static_cast<std::size_t>(stage_i)], x.permute({0, 3, 1, 2}).contiguous());
                }
                ActivationArena::bind(nullptr);
                model_ops::recapture(stage_hold_[static_cast<std::size_t>(stage_i)], x);
                ActivationArena::bind(&arena_);
                stages[static_cast<std::size_t>(stage_i)] = stage_hold_[static_cast<std::size_t>(stage_i)];
                ++stage_i;
            }
            ActivationArena::bind(nullptr);
            model_ops::recapture(token_hold_, x);
            ActivationArena::bind(&arena_);
            arena_.rewind(block_mark);
            x = token_hold_;
        }

        Tensor fpn2;
        Tensor hr0;
        Tensor hr1;
        Tensor embed;
        {
            NvtxRange nvtx("sam2/fpn_neck");
            profile.mark("fpn_neck");
            // Top-down fusion only connects stage 3 (32x32) -> stage 2 (64x64).
            auto lat3 = lin_conv1x1(stages[3], "image_encoder.neck.convs.0.conv.weight",
                                    "image_encoder.neck.convs.0.conv.bias")
                            .permute({0, 3, 1, 2})
                            .contiguous();
            auto lat2 = lin_conv1x1(stages[2], "image_encoder.neck.convs.1.conv.weight",
                                    "image_encoder.neck.convs.1.conv.bias")
                            .permute({0, 3, 1, 2})
                            .contiguous();
            const int oh = static_cast<int>(lat3.shape()[2]) * 2;
            const int ow = static_cast<int>(lat3.shape()[3]) * 2;
            fpn2 = lat2.add(resize2d(lat3, oh, ow, ResizeMode::Nearest, CoordTransform::Asymmetric));

            auto lat1 = lin_conv1x1(stages[1], "image_encoder.neck.convs.2.conv.weight",
                                    "image_encoder.neck.convs.2.conv.bias");
            hr1 = lin_conv1x1(lat1, "sam_mask_decoder.conv_s1.weight", "sam_mask_decoder.conv_s1.bias")
                      .permute({0, 3, 1, 2})
                      .contiguous();

            auto lat0 = lin_conv1x1(stages[0], "image_encoder.neck.convs.3.conv.weight",
                                    "image_encoder.neck.convs.3.conv.bias");
            hr0 = lin_conv1x1(lat0, "sam_mask_decoder.conv_s0.weight", "sam_mask_decoder.conv_s0.bias")
                      .permute({0, 3, 1, 2})
                      .contiguous();

            if (taps) {
                capture_tap(taps->fpn[0], lat0.permute({0, 3, 1, 2}).contiguous());
                capture_tap(taps->fpn[1], lat1.permute({0, 3, 1, 2}).contiguous());
                capture_tap(taps->fpn[2], fpn2);
            }

            fpn2 = as_compute(std::move(fpn2), compute_);
            hr1 = as_compute(std::move(hr1), compute_);
            hr0 = as_compute(std::move(hr0), compute_);
            if (!video) {
                auto nme = w("no_mem_embed").reshape(shape_of({1, static_cast<std::size_t>(kDim), 1, 1}));
                embed = fpn2.add(nme);
            }
        }
        if (taps) {
            capture_tap(taps->high_res_feats0, hr0);
            capture_tap(taps->high_res_feats1, hr1);
            capture_tap(taps->image_embed, embed);
        }

        if (!dense_pe_.is_valid()) {
            ActivationArena::bind(nullptr);
            dense_pe_ = fourier_pe_grid(
                kEmbed, kEmbed, w("sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"),
                compute_, device_, fwd_stream);
            dense_pe_seq_ = dense_pe_
                                .reshape(shape_of({1, static_cast<std::size_t>(kDim),
                                                   static_cast<std::size_t>(kEmbed) * static_cast<std::size_t>(kEmbed)}))
                                .permute({0, 2, 1})
                                .contiguous();
            ActivationArena::bind(&arena_);
        }
        if (taps) {
            capture_tap(taps->dense_pe, dense_pe_);
        }

        {
            ActivationArena::bind(nullptr);
            if (video) {
                model_ops::recapture(raw_image_embed_, fpn2);
            } else {
                model_ops::recapture(image_embed_hold_, embed);
            }
            model_ops::recapture(high_res0_hold_, hr0);
            model_ops::recapture(high_res1_hold_, hr1);
            ActivationArena::bind(&arena_);
        }

        image_set_ = true;
        video_image_ = video;
        profile.mark("end");
        profile.dump();
        return {};
    }

    lfs::Result<Sam2Prediction> Sam2::run_decoder(const std::vector<Sam2PointPrompt>& points,
                                                  const std::optional<std::array<float, 4>>& box,
                                                  bool multimask, Sam2Taps* taps, bool video,
                                                  const Tensor* mask_input, const Sam2MaskOutput output) {
        if (!image_set_) {
            return sam_error(lfs::ErrorCode::FailedPrecondition,
                             "set_image must be called before predict");
        }
        if (points.empty() && !box && !video) {
            return sam_error(lfs::ErrorCode::InvalidArgument,
                             "predict requires at least one point or a box");
        }

        NvtxRange forward_nvtx("sam2/predict");
        const GpuBackendScope backend_scope(*gpu_backend_of(weights_.begin()->second));
        const cudaStream_t fwd_stream = image_embed_hold_.is_valid() ? image_embed_hold_.stream() : image_stream_;
        lfs::core::CUDAStreamGuard stream_guard(fwd_stream);
        ActivationArenaGuard arena_guard(arena_);
        arena_.begin(fwd_stream);
        const model_ops::ArenaCloser arena_closer{arena_, mempool_trimmed_};
        StageProfile profile(fwd_stream, TensorExecutionTarget::current().backend() == GpuBackend::CUDA);

        if (!base_tokens_.is_valid() || base_tokens_.dtype() != compute_) {
            ActivationArena::bind(nullptr);
            auto obj = w("sam_mask_decoder.obj_score_token.weight")
                           .reshape(shape_of({1, 1, static_cast<std::size_t>(kDim)}));
            auto iou_tok = w("sam_mask_decoder.iou_token.weight")
                               .reshape(shape_of({1, 1, static_cast<std::size_t>(kDim)}));
            auto mask_toks = w("sam_mask_decoder.mask_tokens.weight")
                                 .reshape(shape_of({1, 4, static_cast<std::size_t>(kDim)}));
            base_tokens_ = Tensor::cat({obj, iou_tok, mask_toks}, 1);
            auto nap = w("sam_prompt_encoder.not_a_point_embed.weight")
                           .reshape(shape_of({1, 1, static_cast<std::size_t>(kDim)}));
            video_sparse_ = Tensor::cat({nap, nap}, 1);
            auto no_mask = w("sam_prompt_encoder.no_mask_embed.weight")
                               .reshape(shape_of({1, static_cast<std::size_t>(kDim), 1, 1}));
            no_mask_dense_ = no_mask
                                 .expand(shape_of({1, static_cast<std::size_t>(kDim),
                                                   static_cast<std::size_t>(kEmbed),
                                                   static_cast<std::size_t>(kEmbed)}))
                                 .contiguous();
            ActivationArena::bind(&arena_);
        }
        base_tokens_.set_stream(fwd_stream);
        video_sparse_.set_stream(fwd_stream);
        no_mask_dense_.set_stream(fwd_stream);
        dense_pe_seq_.set_stream(fwd_stream);

        Tensor sparse;
        Tensor dense;
        {
            profile.mark("prompt");
            sparse = video ? video_sparse_ : encode_points(points, box);
            if (mask_input) {
                Conv2dParams downsample;
                downsample.stride_h = downsample.stride_w = 2;
                dense = conv_k(*mask_input, "sam_prompt_encoder.mask_downscaling.0.weight",
                               "sam_prompt_encoder.mask_downscaling.0.bias", downsample);
                dense = gelu(layer_norm_2d(dense, w("sam_prompt_encoder.mask_downscaling.1.weight"),
                                           w("sam_prompt_encoder.mask_downscaling.1.bias"), kLn2dEps));
                dense = conv_k(dense, "sam_prompt_encoder.mask_downscaling.3.weight",
                               "sam_prompt_encoder.mask_downscaling.3.bias", downsample);
                dense = gelu(layer_norm_2d(dense, w("sam_prompt_encoder.mask_downscaling.4.weight"),
                                           w("sam_prompt_encoder.mask_downscaling.4.bias"), kLn2dEps));
                dense = conv1x1(dense, "sam_prompt_encoder.mask_downscaling.6.weight",
                                "sam_prompt_encoder.mask_downscaling.6.bias");
            } else {
                dense = no_mask_dense_;
            }
        }
        if (taps) {
            capture_tap(taps->sparse_embeddings, sparse);
            capture_tap(taps->dense_embeddings, dense);
        }

        Tensor tokens;
        {
            NvtxRange nvtx("sam2/tokens");
            profile.mark("tokens");
            tokens = model_ops::concat_contiguous(base_tokens_, sparse, 1);
        }

        Tensor hs;
        Tensor src_tokens;
        {
            profile.mark("transformer");
            auto src = image_embed_hold_.add(dense);
            auto tr = two_way_transformer(src, dense_pe_seq_, tokens);
            hs = std::move(tr.first);
            src_tokens = std::move(tr.second);
        }
        if (taps) {
            capture_tap(taps->transformer_tokens, hs);
        }

        Tensor upscaled;
        {
            NvtxRange nvtx("sam2/upscale");
            profile.mark("upscale");
            const int b = static_cast<int>(src_tokens.shape()[0]);
            auto src = src_tokens.permute({0, 2, 1})
                           .contiguous()
                           .reshape(shape_of({static_cast<std::size_t>(b), static_cast<std::size_t>(kDim),
                                              static_cast<std::size_t>(kEmbed),
                                              static_cast<std::size_t>(kEmbed)}));
            auto dc1 = conv_transpose2x(src, "sam_mask_decoder.output_upscaling.0.weight",
                                        "sam_mask_decoder.output_upscaling.0.bias");
            auto ln1 = layer_norm_2d(dc1.add(high_res1_hold_),
                                     w("sam_mask_decoder.output_upscaling.1.weight"),
                                     w("sam_mask_decoder.output_upscaling.1.bias"), kLn2dEps);
            auto act1 = gelu(ln1, GELUApprox::Erf);
            auto dc2 = conv_transpose2x(act1, "sam_mask_decoder.output_upscaling.3.weight",
                                        "sam_mask_decoder.output_upscaling.3.bias");
            upscaled = gelu(dc2.add(high_res0_hold_), GELUApprox::Erf);
        }
        if (taps) {
            capture_tap(taps->upscaled_embedding, upscaled);
        }

        Tensor low_res;
        Tensor iou;
        Tensor obj_logits;
        {
            NvtxRange nvtx("sam2/heads");
            profile.mark("heads");
            const int s = 1;
            auto iou_tok = hs.slice(1, static_cast<std::size_t>(s), static_cast<std::size_t>(s + 1))
                               .squeeze(1)
                               .contiguous();
            auto mask_toks = hs.slice(1, static_cast<std::size_t>(s + 1),
                                      static_cast<std::size_t>(s + 1 + 4));
            std::vector<Tensor> hyper_rows;
            hyper_rows.reserve(4);
            for (int i = 0; i < 4; ++i) {
                auto tok = mask_toks.slice(1, static_cast<std::size_t>(i),
                                           static_cast<std::size_t>(i + 1))
                               .squeeze(1)
                               .contiguous();
                auto h = mlp(tok, std::format("sam_mask_decoder.output_hypernetworks_mlps.{}", i), 3,
                             Activation::Relu, false);
                hyper_rows.push_back(h.reshape(shape_of({1, 1, h.shape()[h.ndim() - 1]})));
            }
            auto hyper_in = Tensor::cat(hyper_rows, 1);
            const int uh = static_cast<int>(upscaled.shape()[2]);
            const int uw = static_cast<int>(upscaled.shape()[3]);
            const int uc = static_cast<int>(upscaled.shape()[1]);
            auto up_flat =
                upscaled
                    .reshape(shape_of({1, static_cast<std::size_t>(uc),
                                       static_cast<std::size_t>(uh) * static_cast<std::size_t>(uw)}));
            auto masks = bmm(hyper_in, up_flat, false, false);
            low_res = masks.reshape(shape_of(
                {1, 4, static_cast<std::size_t>(uh), static_cast<std::size_t>(uw)}));
            iou = mlp(iou_tok, "sam_mask_decoder.iou_prediction_head", 3, Activation::Relu, true);
            auto obj_tok = hs.slice(1, 0, 1).squeeze(1).contiguous();
            obj_logits = mlp(obj_tok, "sam_mask_decoder.pred_obj_score_head", 3, Activation::Relu,
                             false);
        }

        // Fast zero-sync GPU selection for single-mask image/semantic predictions (!multimask && !video).
        if (!multimask && !video) {
            constexpr float kStabilityDelta = 0.05f;
            constexpr float kMinimumStability = 0.98f;
            Tensor masks_up;
            Tensor low_out;
            Tensor iou_out;
            Tensor obj_out;
            {
                NvtxRange nvtx("sam2/postprocess");
                profile.mark("postprocess");
                ActivationArena::bind(nullptr);
                auto single = model_ops::select_single_mask(low_res, iou, kStabilityDelta, kMinimumStability,
                                                            dev_select_idx_);
                low_out = std::move(single.logits);
                iou_out = std::move(single.iou);
                if (output == Sam2MaskOutput::OriginalResolution) {
                    auto up = postprocess_masks(low_out);
                    if (!up)
                        return std::move(up.error());
                    masks_up = std::move(*up);
                }
                if (output != Sam2MaskOutput::RawLowResolution) {
                    low_out = low_out.clamp(-32.0f, 32.0f);
                }
                obj_out = obj_logits.dtype() == DataType::Float32 ? obj_logits.clone()
                                                                  : obj_logits.to(DataType::Float32);
                ActivationArena::bind(&arena_);
            }
            if (taps) {
                capture_tap(taps->low_res_logits, low_out);
                capture_tap(taps->iou_predictions, iou_out);
                capture_tap(taps->object_score_logits, obj_logits);
            }
            profile.mark("end");
            profile.dump();
            Sam2Prediction pred;
            pred.masks = std::move(masks_up);
            pred.iou = std::move(iou_out);
            pred.low_res_logits = std::move(low_out);
            pred.object_score_logits = std::move(obj_out);
            return pred;
        }

        int start = multimask ? 1 : 0;
        std::optional<float> cached_iou_val;
        std::optional<float> cached_obj_val;
        Tensor pointer;

        if (video) {
            ActivationArena::bind(nullptr);
            const auto scalars = model_ops::read_video_scalars(low_res, iou, obj_logits, multimask, host_scalars_, dev_areas_);
            ActivationArena::bind(&arena_);
            if (multimask)
                start = choose_video_candidate(scalars.areas.data(), scalars.iou.data(), 4);
            cached_iou_val = scalars.iou[static_cast<std::size_t>(start)];
            cached_obj_val = scalars.object_score;
        }

        const int count = multimask && !video ? 3 : 1;
        Tensor sel;
        if (video && *cached_obj_val <= 0.0f) {
            pointer = w("no_obj_ptr");
            sel = Tensor::full(shape_of({1, 1, static_cast<std::size_t>(kEmbed * 4),
                                         static_cast<std::size_t>(kEmbed * 4)}),
                               -1024.0f, device_, compute_);
        } else {
            sel = low_res.slice(1, static_cast<std::size_t>(start),
                                static_cast<std::size_t>(start + count))
                      .contiguous();
            if (video) {
                const int pointer_token = multimask ? start : 0;
                pointer = mlp(hs.slice(1, size_t(2 + pointer_token), size_t(3 + pointer_token)).squeeze(1).contiguous(),
                              "obj_ptr_proj", 3, Activation::Relu, false);
            }
        }
        auto iou_sel = iou.slice(iou.ndim() == 1 ? 0 : 1, static_cast<std::size_t>(start),
                                 static_cast<std::size_t>(start + count))
                           .contiguous();

        Tensor masks_up;
        Tensor low_out;
        Tensor iou_out;
        Tensor obj_out;
        Tensor ptr_out;
        {
            NvtxRange nvtx("sam2/postprocess");
            profile.mark("postprocess");
            ActivationArena::bind(nullptr);
            auto sel_3d = sel.reshape(shape_of({static_cast<std::size_t>(count),
                                                static_cast<std::size_t>(kEmbed * 4),
                                                static_cast<std::size_t>(kEmbed * 4)}));
            low_out = sel_3d.dtype() == DataType::Float32 ? sel_3d.clone() : sel_3d.to(DataType::Float32);
            if (output == Sam2MaskOutput::OriginalResolution) {
                auto up = postprocess_masks(low_out);
                if (!up)
                    return std::move(up.error());
                masks_up = std::move(*up);
            }
            if (!video && output != Sam2MaskOutput::RawLowResolution)
                low_out = low_out.clamp(-32.0f, 32.0f);
            iou_out = iou_sel.dtype() == DataType::Float32 ? iou_sel.clone() : iou_sel.to(DataType::Float32);
            if (iou_out.ndim() > 1) {
                iou_out = iou_out.reshape(shape_of({static_cast<std::size_t>(count)}));
            }
            if (video)
                ptr_out = pointer.clone();
            obj_out = obj_logits.dtype() == DataType::Float32 ? obj_logits.clone()
                                                              : obj_logits.to(DataType::Float32);
            ActivationArena::bind(&arena_);
        }
        if (taps) {
            capture_tap(taps->low_res_logits, low_out);
            capture_tap(taps->iou_predictions, iou_out);
            capture_tap(taps->object_score_logits, obj_logits);
        }
        profile.mark("end");
        profile.dump();

        Sam2Prediction pred;
        pred.masks = std::move(masks_up);
        pred.iou = std::move(iou_out);
        pred.low_res_logits = std::move(low_out);
        pred.object_pointer = std::move(ptr_out);
        pred.object_score_logits = std::move(obj_out);
        pred.iou_value = cached_iou_val;
        pred.object_score_value = cached_obj_val;
        return pred;
    }

} // namespace lfs::core::nn::models
