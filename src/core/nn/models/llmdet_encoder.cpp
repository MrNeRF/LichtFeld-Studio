/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn/models/llmdet_encoder.hpp"
#include "../nn_kernels.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/nn/models/bert_text.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "llmdet_math.hpp"
#include <algorithm>
#include <map>

namespace lfs::core::nn::models {
    namespace {
        lfs::Error encoder_error(std::string detail) {
            return lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                    .domain = lfs::ErrorDomain::Core,
                                    .user_message = "Image encoding failed",
                                    .detail = std::move(detail),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        }

        std::map<std::string, TensorShape> expected_weights() {
            std::map<std::string, TensorShape> result;
            const auto add = [&](const std::string& p, std::initializer_list<size_t> shape) {
                result.emplace(p, TensorShape(std::vector<size_t>(shape)));
            };
            const auto norm = [&](const std::string& p) {
                add(p + ".weight", {256});
                add(p + ".bias", {256});
            };
            const auto dense = [&](const std::string& p, size_t in, size_t out) {
                add(p + ".weight", {out, in});
                add(p + ".bias", {out});
            };
            add("level_embed", {4, 256});
            dense("text_projection", 768, 256);
            for (int s = 0; s < 4; ++s) {
                const auto p = "input_proj_vision." + std::to_string(s);
                const size_t channels[]{192, 384, 768, 768};
                const size_t k = s == 3 ? 3 : 1;
                add(p + ".0.weight", {256, channels[s], k, k});
                add(p + ".0.bias", {256});
                norm(p + ".1");
            }
            for (int i = 0; i < 6; ++i) {
                const auto p = "encoder.layers." + std::to_string(i);
                const auto f = p + ".fusion_layer";
                norm(f + ".layer_norm_vision");
                norm(f + ".layer_norm_text");
                add(f + ".vision_param", {256});
                add(f + ".text_param", {256});
                for (const auto* name : {"vision_proj", "text_proj", "values_vision_proj", "values_text_proj"})
                    dense(f + ".attn." + name, 256, 1024);
                dense(f + ".attn.out_vision_proj", 1024, 256);
                dense(f + ".attn.out_text_proj", 1024, 256);
                const auto t = p + ".text_enhancer_layer";
                for (const auto* name : {"query", "key", "value", "out_proj"})
                    dense(t + ".self_attn." + name, 256, 256);
                norm(t + ".layer_norm_before");
                norm(t + ".layer_norm_after");
                dense(t + ".fc1", 256, 1024);
                dense(t + ".fc2", 1024, 256);
                const auto d = p + ".deformable_layer";
                for (const auto* name : {"value_proj", "output_proj", "sampling_offsets"})
                    dense(d + ".self_attn." + name, 256, 256);
                dense(d + ".self_attn.attention_weights", 256, 128);
                norm(d + ".self_attn_layer_norm");
                norm(d + ".final_layer_norm");
                dense(d + ".fc1", 256, 2048);
                dense(d + ".fc2", 2048, 256);
            }
            return result;
        }

        using llmdet_detail::heads;
        using llmdet_detail::make_sine_divisors;
        using llmdet_detail::sine_positions;

        uint64_t geometry_key(const std::array<std::pair<int, int>, 4>& shapes) {
            uint64_t key = 0;
            for (const auto [h, w] : shapes)
                key = (key << 16) ^ (uint64_t(uint16_t(h)) << 8) ^ uint64_t(uint16_t(w));
            return key;
        }
    } // namespace

    lfs::Result<LlmDetEncoder> LlmDetEncoder::load(const WeightFile& archive, Device device,
                                                   DataType compute_dtype) {
        if (device != Device::CUDA)
            return encoder_error("LLMDet encoder requires CUDA");
        if (compute_dtype != DataType::Float32 && compute_dtype != DataType::Float16)
            return encoder_error("LLMDet encoder compute dtype must be float32 or float16");
        const auto expected = expected_weights();
        for (const auto& [name, shape] : expected) {
            const auto* info = archive.info("model." + name);
            if (!info || info->shape != shape || info->dtype != DataType::Float32)
                return encoder_error("Invalid LLMDet encoder weight: " + name);
        }
        LlmDetEncoder model;
        model.compute_dtype_ = compute_dtype;
        auto load_t = [&](const std::string& name, DataType dtype) -> lfs::Result<Tensor> {
            auto value = archive.load("model." + name, device, dtype);
            if (value)
                model.weights_bytes_ += value->bytes();
            return value;
        };
        auto load_norm = [&](const std::string& p, LlmDetEncoder::NormWeights& out, DataType dtype) -> lfs::Result<void> {
            auto w = load_t(p + ".weight", dtype);
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_t(p + ".bias", dtype);
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };
        auto load_lin = [&](const std::string& p, LlmDetEncoder::LinearWeights& out, DataType dtype) -> lfs::Result<void> {
            auto w = load_t(p + ".weight", dtype);
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_t(p + ".bias", dtype);
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };

        auto le = load_t("level_embed", DataType::Float32);
        if (!le)
            return std::move(le.error());
        model.level_embed_ = std::move(*le);
        if (auto r = load_lin("text_projection", model.text_projection_, compute_dtype); !r)
            return std::move(r.error());
        model.input_proj_.resize(4);
        for (int s = 0; s < 4; ++s) {
            const auto p = "input_proj_vision." + std::to_string(s);
            auto cw = load_t(p + ".0.weight", compute_dtype);
            if (!cw)
                return std::move(cw.error());
            auto cb = load_t(p + ".0.bias", compute_dtype);
            if (!cb)
                return std::move(cb.error());
            model.input_proj_[size_t(s)].conv_weight = std::move(*cw);
            model.input_proj_[size_t(s)].conv_bias = std::move(*cb);
            if (auto r = load_norm(p + ".1", model.input_proj_[size_t(s)].norm, compute_dtype); !r)
                return std::move(r.error());
        }
        model.layers_.resize(6);
        for (int i = 0; i < 6; ++i) {
            const auto p = "encoder.layers." + std::to_string(i);
            auto& layer = model.layers_[size_t(i)];
            const auto f = p + ".fusion_layer";
            if (auto r = load_norm(f + ".layer_norm_vision", layer.fusion_norm_vision, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(f + ".layer_norm_text", layer.fusion_norm_text, compute_dtype); !r)
                return std::move(r.error());
            auto vp = load_t(f + ".vision_param", compute_dtype);
            if (!vp)
                return std::move(vp.error());
            auto tp = load_t(f + ".text_param", compute_dtype);
            if (!tp)
                return std::move(tp.error());
            layer.vision_param = std::move(*vp);
            layer.text_param = std::move(*tp);
            // Fold 1/16 fusion query scale into vision_proj weight & bias once at load time.
            LinearWeights vproj_f32;
            if (auto r = load_lin(f + ".attn.vision_proj", vproj_f32, DataType::Float32); !r)
                return std::move(r.error());
            vproj_f32.weight = vproj_f32.weight.mul(1.f / 16.f);
            vproj_f32.bias = vproj_f32.bias.mul(1.f / 16.f);
            if (compute_dtype != DataType::Float32) {
                layer.vision_proj = {vproj_f32.weight.to(compute_dtype), vproj_f32.bias.to(compute_dtype)};
            } else {
                layer.vision_proj = std::move(vproj_f32);
            }
            if (auto r = load_lin(f + ".attn.text_proj", layer.text_proj, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(f + ".attn.values_vision_proj", layer.values_vision_proj, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(f + ".attn.values_text_proj", layer.values_text_proj, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(f + ".attn.out_vision_proj", layer.out_vision_proj, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(f + ".attn.out_text_proj", layer.out_text_proj, compute_dtype); !r)
                return std::move(r.error());

            const auto t = p + ".text_enhancer_layer";
            if (auto r = load_lin(t + ".self_attn.query", layer.text_q, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(t + ".self_attn.key", layer.text_k, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(t + ".self_attn.value", layer.text_v, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(t + ".self_attn.out_proj", layer.text_out, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(t + ".layer_norm_before", layer.text_norm_before, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(t + ".layer_norm_after", layer.text_norm_after, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(t + ".fc1", layer.text_fc1, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(t + ".fc2", layer.text_fc2, compute_dtype); !r)
                return std::move(r.error());

            const auto d = p + ".deformable_layer";
            if (auto r = load_lin(d + ".self_attn.value_proj", layer.deform_value, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(d + ".self_attn.output_proj", layer.deform_out, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(d + ".self_attn.sampling_offsets", layer.deform_offsets, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(d + ".self_attn.attention_weights", layer.deform_attn_weights, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(d + ".self_attn_layer_norm", layer.deform_norm_attn, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(d + ".final_layer_norm", layer.deform_norm_final, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(d + ".fc1", layer.deform_fc1, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(d + ".fc2", layer.deform_fc2, compute_dtype); !r)
                return std::move(r.error());
        }
        model.sine_divisors_vision_ = make_sine_divisors(128, 20.f, device);
        model.sine_divisors_text_ = make_sine_divisors(256, 10000.f, device);
        return model;
    }

    Tensor LlmDetEncoder::compute_text_positions(std::span<const int> positions) const {
        const auto ids = Tensor::from_vector(std::vector<int>(positions.begin(), positions.end()),
                                             {positions.size(), 1}, Device::CUDA)
                             .to(DataType::Float32);
        Tensor pe = sine_positions(ids, sine_divisors_text_).reshape({1, int(positions.size()), 256});
        return compute_dtype_ == DataType::Float32 ? pe : pe.to(compute_dtype_);
    }

    lfs::Result<LlmDetEncoded> LlmDetEncoder::encode(const std::array<Tensor, 3>& swin_features,
                                                     const Tensor& bert_features, std::span<const int> positions,
                                                     std::span<const float> attention_mask,
                                                     const Tensor* precomputed_text_mask,
                                                     const Tensor* precomputed_text_positions) const {
        if (!bert_features.is_valid() || bert_features.device() != Device::CUDA ||
            (bert_features.dtype() != DataType::Float32 && bert_features.dtype() != DataType::Float16) ||
            bert_features.ndim() != 3 || bert_features.size(0) != 1 || bert_features.size(2) != 768 ||
            bert_features.size(1) != positions.size() ||
            !BertText::valid_attention(positions, attention_mask))
            return encoder_error("Invalid LLMDet text features or attention shape");
        for (size_t i = 0; i < swin_features.size(); ++i) {
            const auto& f = swin_features[i];
            if (!f.is_valid() || f.device() != Device::CUDA ||
                (f.dtype() != DataType::Float32 && f.dtype() != DataType::Float16) || f.ndim() != 4 ||
                f.size(0) != 1 || f.size(1) != (size_t(192) << i) || f.size(2) < 1 || f.size(3) < 1 ||
                f.size(2) > 167 || f.size(3) > 167)
                return encoder_error("Invalid LLMDet Swin feature shape or type");
        }
        if (!level_embed_.is_valid() || input_proj_.size() != 4 || layers_.size() != 6)
            return encoder_error("LLMDet encoder weights are not loaded");

        const cudaStream_t stream = getCurrentCUDAStream();
        const auto norm = [](const Tensor& x, const NormWeights& nw) {
            return layer_norm(x, nw.weight, nw.bias, 1e-5f);
        };
        const auto dense = [](const Tensor& x, const LinearWeights& lw, Activation act = Activation::None,
                              const Tensor* residual = nullptr) {
            return linear(x, lw.weight, &lw.bias, act, residual);
        };

        ActivationArena* const arena = ActivationArena::current();
        const size_t entry_mark = arena ? arena->mark() : 0;

        std::vector<Tensor> flattened;
        flattened.reserve(4);
        LlmDetEncoded result;
        for (int s = 0; s < 4; ++s) {
            const auto& proj = input_proj_[size_t(s)];
            Conv2dParams params;
            if (s == 3) {
                params.stride_h = params.stride_w = 2;
                params.pad_h = params.pad_w = 1;
            }
            const Tensor& src = swin_features[std::min(s, 2)];
            const Tensor in_t = src.dtype() == compute_dtype_ ? src : src.to(compute_dtype_);
            Tensor f = conv2d(in_t, proj.conv_weight, &proj.conv_bias, params);
            f = group_norm(f, proj.norm.weight, proj.norm.bias, 32);
            const int h = int(f.size(2)), width = int(f.size(3));
            result.spatial_shapes[size_t(s)] = {h, width};
            {
                const llmdet_detail::ScopedArenaUnbind unbind(arena);
                flattened.push_back(f.permute({0, 2, 3, 1}).contiguous().reshape({1, h * width, 256}));
            }
            if (arena)
                arena->rewind(entry_mark);
        }

        const uint64_t gkey = geometry_key(result.spatial_shapes);
        auto& geom = geom_cache_[gkey];
        if (!geom.vision_positions.is_valid() || geom.spatial_shapes != result.spatial_shapes || geom.stream != stream) {
            const llmdet_detail::ScopedArenaUnbind unbind(arena);
            std::vector<Tensor> position_levels, reference_levels;
            position_levels.reserve(4);
            reference_levels.reserve(4);
            for (int s = 0; s < 4; ++s) {
                const auto [h, width] = result.spatial_shapes[size_t(s)];
                std::vector<float> y_vec(static_cast<size_t>(h));
                std::vector<float> x_vec(static_cast<size_t>(width));
                for (int y = 0; y < h; ++y)
                    y_vec[static_cast<size_t>(y)] = float(y);
                for (int x = 0; x < width; ++x)
                    x_vec[static_cast<size_t>(x)] = float(x);
                const auto ys = Tensor::from_vector(y_vec, {static_cast<size_t>(h), 1, 1}, Device::CUDA);
                const auto xs = Tensor::from_vector(x_vec, {1, static_cast<size_t>(width), 1}, Device::CUDA);
                const Tensor y_positions = (ys + 1.f) / (h + 1e-6f);
                const Tensor x_positions = (xs + 1.f) / (width + 1e-6f);
                const auto py = sine_positions(y_positions, sine_divisors_vision_).expand({h, width, 128});
                const auto px = sine_positions(x_positions, sine_divisors_vision_).expand({h, width, 128});
                const Tensor pe = Tensor::cat({py, px}, -1).reshape({1, h * width, 256}) + level_embed_.slice(0, s, s + 1);
                position_levels.push_back(pe);
                const Tensor ref_x = (xs + .5f) / float(width);
                const Tensor ref_y = (ys + .5f) / float(h);
                reference_levels.push_back(Tensor::cat({ref_x.expand({h, width, 1}), ref_y.expand({h, width, 1})}, -1)
                                               .reshape({1, h * width, 2}));
            }
            Tensor vp = Tensor::cat(position_levels, 1);
            Tensor ref = Tensor::cat(reference_levels, 1).contiguous();
            if (compute_dtype_ != DataType::Float32)
                vp = vp.to(compute_dtype_);
            geom.spatial_shapes = result.spatial_shapes;
            geom.vision_positions = std::move(vp);
            geom.reference = std::move(ref);
            geom.stream = stream;
        }

        Tensor vision_hold, text_hold;
        Tensor vision;
        Tensor text;
        {
            const Tensor bert_in = bert_features.dtype() == compute_dtype_ ? bert_features : bert_features.to(compute_dtype_);
            const Tensor proj_text = dense(bert_in, text_projection_);
            if (arena) {
                {
                    const llmdet_detail::ScopedArenaUnbind unbind(arena);
                    vision_hold = Tensor::cat(flattened, 1);
                }
                vision = vision_hold;
                text = llmdet_detail::recapture_outside_arena(text_hold, proj_text, arena);
                flattened.clear();
                arena->rewind(entry_mark);
            } else {
                vision = Tensor::cat(flattened, 1);
                text = proj_text;
                flattened.clear();
            }
        }
        const int spatial = int(vision.size(1));
        const int text_len = int(text.size(1));

        Tensor text_mask_owned;
        const Tensor* text_mask_ptr = nullptr;
        if (precomputed_text_mask && precomputed_text_mask->is_valid() &&
            precomputed_text_mask->dtype() == compute_dtype_ &&
            precomputed_text_mask->size(2) == positions.size()) {
            text_mask_ptr = precomputed_text_mask;
        } else {
            text_mask_owned = Tensor::from_vector(std::vector<float>(attention_mask.begin(), attention_mask.end()),
                                                  {1, 1, positions.size(), positions.size()}, Device::CUDA);
            if (compute_dtype_ != DataType::Float32)
                text_mask_owned = text_mask_owned.to(compute_dtype_);
            text_mask_ptr = &text_mask_owned;
        }

        Tensor text_positions_owned;
        const Tensor* text_positions_ptr = nullptr;
        if (precomputed_text_positions && precomputed_text_positions->is_valid() &&
            precomputed_text_positions->dtype() == compute_dtype_ &&
            precomputed_text_positions->size(1) == positions.size()) {
            text_positions_ptr = precomputed_text_positions;
        } else {
            text_positions_owned = compute_text_positions(positions);
            text_positions_ptr = &text_positions_owned;
        }

        const size_t layer_mark = arena ? arena->mark() : 0;
        const int k_splits = std::min(64, std::max(1, (spatial + 255) / 256));

        // When running standalone without an arena, allocate reusable scratch once;
        // when arena-bound, sub-stage allocations bump and rewind to share peak VRAM.
        Tensor standalone_fusion_scores, standalone_fusion_max, standalone_fusion_partial_t;
        Tensor standalone_ctx_v, standalone_ctx_t, standalone_attended;
        if (!arena) {
            standalone_fusion_scores = Tensor::empty({4, size_t(spatial), size_t(text_len)}, Device::CUDA, DataType::Float32);
            standalone_fusion_max = Tensor::empty({size_t(1 + 4 * text_len)}, Device::CUDA, DataType::Int32);
            standalone_fusion_partial_t = Tensor::empty({size_t(k_splits), 4, size_t(text_len), 257}, Device::CUDA, DataType::Float32);
            standalone_ctx_v = Tensor::empty({1, size_t(spatial), 1024}, Device::CUDA, compute_dtype_);
            standalone_ctx_t = Tensor::empty({1, size_t(text_len), 1024}, Device::CUDA, compute_dtype_);
            standalone_attended = Tensor::empty({1, size_t(spatial), 256}, Device::CUDA, compute_dtype_);
        }

        kernels::DeformableLevels deform_levels;
        deform_levels.count = 4;
        long long level_off = 0;
        for (int s = 0; s < 4; ++s) {
            deform_levels.height[s] = result.spatial_shapes[size_t(s)].first;
            deform_levels.width[s] = result.spatial_shapes[size_t(s)].second;
            deform_levels.offset[s] = level_off;
            level_off += static_cast<long long>(deform_levels.height[s]) * deform_levels.width[s];
        }

        for (const auto& layer : layers_) {
            {
                Tensor fusion_scores = arena ? Tensor::empty({4, size_t(spatial), size_t(text_len)}, Device::CUDA, DataType::Float32) : standalone_fusion_scores;
                Tensor fusion_max = arena ? Tensor::empty({size_t(1 + 4 * text_len)}, Device::CUDA, DataType::Int32) : standalone_fusion_max;
                Tensor fusion_partial_t = arena ? Tensor::empty({size_t(k_splits), 4, size_t(text_len), 257}, Device::CUDA, DataType::Float32) : standalone_fusion_partial_t;
                Tensor ctx_v = arena ? Tensor::empty({1, size_t(spatial), 1024}, Device::CUDA, compute_dtype_) : standalone_ctx_v;
                Tensor ctx_t = arena ? Tensor::empty({1, size_t(text_len), 1024}, Device::CUDA, compute_dtype_) : standalone_ctx_t;

                vision = norm(vision, layer.fusion_norm_vision);
                text = norm(text, layer.fusion_norm_text);
                const auto qv = dense(vision, layer.vision_proj).contiguous();
                const auto kt = dense(text, layer.text_proj).contiguous();
                const auto vv = dense(vision, layer.values_vision_proj).contiguous();
                const auto vt = dense(text, layer.values_text_proj).contiguous();
                kernels::llmdet_fusion_bi_attention(qv.data_ptr(), vv.data_ptr(), kt.data_ptr(), vt.data_ptr(),
                                                    ctx_v.data_ptr(), ctx_t.data_ptr(),
                                                    fusion_scores.ptr<float>(), fusion_max.ptr<int>(),
                                                    fusion_partial_t.ptr<float>(),
                                                    spatial, text_len, 4, k_splits, compute_dtype_, stream);
                vision = gemm(ctx_v, layer.out_vision_proj.weight, false, true, &layer.out_vision_proj.bias,
                              Activation::None, &vision, &layer.vision_param);
                text = gemm(ctx_t, layer.out_text_proj.weight, false, true, &layer.out_text_proj.bias,
                            Activation::None, &text, &layer.text_param);

                const Tensor text_queries = text + *text_positions_ptr;
                const auto q = heads(dense(text_queries, layer.text_q), 4);
                const auto k = heads(dense(text_queries, layer.text_k), 4);
                const auto v = heads(dense(text, layer.text_v), 4);
                text = norm(dense(merge_heads(attention(q, k, v, text_mask_ptr)), layer.text_out, Activation::None, &text),
                            layer.text_norm_before);
                text = norm(dense(dense(text, layer.text_fc1, Activation::Relu), layer.text_fc2, Activation::None, &text),
                            layer.text_norm_after);
            }
            if (arena) {
                vision = llmdet_detail::recapture_outside_arena(vision_hold, vision, arena);
                text = llmdet_detail::recapture_outside_arena(text_hold, text, arena);
                arena->rewind(layer_mark);
            }

            {
                Tensor attended = arena ? Tensor::empty({1, size_t(spatial), 256}, Device::CUDA, compute_dtype_) : standalone_attended;
                const Tensor queries = vision + geom.vision_positions;
                const auto offsets = dense(queries, layer.deform_offsets).contiguous();
                const auto attn_logits = dense(queries, layer.deform_attn_weights).contiguous();
                const auto values = dense(vision, layer.deform_value).contiguous();
                kernels::llmdet_deformable_attention_fused(values.data_ptr(), offsets.data_ptr(), attn_logits.data_ptr(),
                                                           geom.reference.ptr<float>(), attended.data_ptr(),
                                                           1, spatial, spatial, deform_levels, false, compute_dtype_, stream);
                vision = norm(dense(attended, layer.deform_out, Activation::None, &vision), layer.deform_norm_attn);
            }
            if (arena) {
                vision = llmdet_detail::recapture_outside_arena(vision_hold, vision, arena);
                arena->rewind(layer_mark);
            }

            vision = norm(dense(dense(vision, layer.deform_fc1, Activation::Relu), layer.deform_fc2, Activation::None, &vision),
                          layer.deform_norm_final);
            if (arena) {
                vision = llmdet_detail::recapture_outside_arena(vision_hold, vision, arena);
                arena->rewind(layer_mark);
            }
        }
        result.vision = std::move(vision);
        result.text = std::move(text);
        return result;
    }

    size_t LlmDetEncoder::weights_bytes() const {
        return weights_bytes_;
    }
} // namespace lfs::core::nn::models
