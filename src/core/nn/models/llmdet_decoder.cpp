/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn/models/llmdet_decoder.hpp"
#include "../nn_kernels.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "llmdet_math.hpp"
#include <cmath>
#include <limits>
#include <map>

namespace lfs::core::nn::models {
    namespace {
        using llmdet_detail::heads;
        using llmdet_detail::make_sine_divisors;
        using llmdet_detail::sine_positions;
        lfs::Error decoder_error(std::string detail) {
            return lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                    .domain = lfs::ErrorDomain::Core,
                                    .user_message = "Object detection failed",
                                    .detail = std::move(detail),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        }
        std::string bbox_prefix(int layer) {
            return layer == 0 ? "bbox_embed.0" : "model.decoder.bbox_embed." + std::to_string(layer);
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
            const auto bbox = [&](const std::string& p) {
                dense(p + ".layers.0", 256, 256);
                dense(p + ".layers.1", 256, 256);
                dense(p + ".layers.2", 256, 4);
            };
            dense("model.enc_output", 256, 256);
            norm("model.enc_output_norm");
            bbox("model.encoder_output_bbox_embed");
            add("model.encoder_output_class_embed.bias", {});
            add("model.decoder.class_embed.5.bias", {});
            add("model.query_position_embeddings.weight", {900, 256});
            norm("model.decoder.layer_norm");
            dense("model.decoder.reference_points_head.layers.0", 512, 256);
            dense("model.decoder.reference_points_head.layers.1", 256, 256);
            for (int i = 0; i < 6; ++i) {
                bbox(bbox_prefix(i));
                const auto p = "model.decoder.layers." + std::to_string(i);
                for (const auto* attention : {"self_attn", "encoder_attn_text"})
                    for (const auto* name : {"query", "key", "value", "out_proj"})
                        dense(p + "." + attention + "." + name, 256, 256);
                for (const auto* name : {"self_attn_layer_norm", "encoder_attn_text_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"})
                    norm(p + "." + name);
                for (const auto* name : {"value_proj", "output_proj", "sampling_offsets"})
                    dense(p + ".encoder_attn." + name, 256, 256);
                dense(p + ".encoder_attn.attention_weights", 256, 128);
                dense(p + ".fc1", 256, 2048);
                dense(p + ".fc2", 2048, 256);
            }
            return result;
        }
        Tensor logit(const Tensor& x) {
            const auto bounded = x.clamp(1e-5f, 1.f - 1e-5f);
            const Tensor complement = bounded * -1.f + 1.f;
            const Tensor result = (bounded / complement).log();
            return result;
        }
        uint64_t spatial_key(const std::array<std::pair<int, int>, 4>& shapes) {
            uint64_t key = 0;
            for (const auto [h, w] : shapes)
                key = (key << 16) ^ (uint64_t(uint16_t(h)) << 8) ^ uint64_t(uint16_t(w));
            return key;
        }
    } // namespace

    lfs::Result<LlmDetDecoder> LlmDetDecoder::load(const WeightFile& archive, Device device,
                                                   DataType compute_dtype) {
        if (device != Device::CUDA)
            return decoder_error("LLMDet decoder requires CUDA");
        if (compute_dtype != DataType::Float32 && compute_dtype != DataType::Float16)
            return decoder_error("LLMDet decoder compute dtype must be float32 or float16");
        const auto expected = expected_weights();
        for (const auto& [name, shape] : expected) {
            const auto* info = archive.info(name);
            if (!info || info->shape != shape || info->dtype != DataType::Float32)
                return decoder_error("Invalid LLMDet decoder weight: " + name);
        }
        LlmDetDecoder model;
        model.compute_dtype_ = compute_dtype;
        auto load_t = [&](const std::string& name, DataType dtype) -> lfs::Result<Tensor> {
            auto value = archive.load(name, device, dtype);
            if (value)
                model.weights_bytes_ += value->bytes();
            return value;
        };
        auto load_norm = [&](const std::string& p, LlmDetDecoder::NormWeights& out, DataType dtype) -> lfs::Result<void> {
            auto w = load_t(p + ".weight", dtype);
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_t(p + ".bias", dtype);
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };
        auto load_lin = [&](const std::string& p, LlmDetDecoder::LinearWeights& out, DataType dtype) -> lfs::Result<void> {
            auto w = load_t(p + ".weight", dtype);
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_t(p + ".bias", dtype);
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };
        auto load_bbox = [&](const std::string& p, LlmDetDecoder::BboxHead& out) -> lfs::Result<void> {
            if (auto r = load_lin(p + ".layers.0", out.l0, DataType::Float32); !r)
                return lfs::Result<void>::failure(std::move(r.error()));
            if (auto r = load_lin(p + ".layers.1", out.l1, DataType::Float32); !r)
                return lfs::Result<void>::failure(std::move(r.error()));
            return load_lin(p + ".layers.2", out.l2, DataType::Float32);
        };
        auto load_mha = [&](const std::string& p, LlmDetDecoder::MhaWeights& out, DataType dtype) -> lfs::Result<void> {
            if (auto r = load_lin(p + ".query", out.q, dtype); !r)
                return lfs::Result<void>::failure(std::move(r.error()));
            if (auto r = load_lin(p + ".key", out.k, dtype); !r)
                return lfs::Result<void>::failure(std::move(r.error()));
            if (auto r = load_lin(p + ".value", out.v, dtype); !r)
                return lfs::Result<void>::failure(std::move(r.error()));
            return load_lin(p + ".out_proj", out.out, dtype);
        };

        if (auto r = load_lin("model.enc_output", model.enc_output_, compute_dtype); !r)
            return std::move(r.error());
        if (auto r = load_norm("model.enc_output_norm", model.enc_output_norm_, compute_dtype); !r)
            return std::move(r.error());
        if (auto r = load_bbox("model.encoder_output_bbox_embed", model.enc_bbox_); !r)
            return std::move(r.error());
        auto ecb = load_t("model.encoder_output_class_embed.bias", DataType::Float32);
        if (!ecb)
            return std::move(ecb.error());
        model.enc_class_bias_ = std::move(*ecb);
        auto fcb = load_t("model.decoder.class_embed.5.bias", DataType::Float32);
        if (!fcb)
            return std::move(fcb.error());
        model.final_class_bias_ = std::move(*fcb);
        auto qpe = load_t("model.query_position_embeddings.weight", compute_dtype);
        if (!qpe)
            return std::move(qpe.error());
        model.query_pos_embed_ = qpe->reshape({1, 900, 256});
        if (auto r = load_norm("model.decoder.layer_norm", model.final_norm_, compute_dtype); !r)
            return std::move(r.error());
        if (auto r = load_lin("model.decoder.reference_points_head.layers.0", model.ref_head_0_, compute_dtype); !r)
            return std::move(r.error());
        if (auto r = load_lin("model.decoder.reference_points_head.layers.1", model.ref_head_1_, compute_dtype); !r)
            return std::move(r.error());

        model.layers_.resize(6);
        for (int i = 0; i < 6; ++i) {
            auto& layer = model.layers_[size_t(i)];
            if (auto r = load_bbox(bbox_prefix(i), layer.bbox); !r)
                return std::move(r.error());
            const auto p = "model.decoder.layers." + std::to_string(i);
            if (auto r = load_mha(p + ".self_attn", layer.self_attn, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_mha(p + ".encoder_attn_text", layer.text_attn, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(p + ".self_attn_layer_norm", layer.self_norm, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(p + ".encoder_attn_text_layer_norm", layer.text_norm, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(p + ".encoder_attn_layer_norm", layer.deform_norm, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_norm(p + ".final_layer_norm", layer.final_norm, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(p + ".encoder_attn.value_proj", layer.deform_value, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(p + ".encoder_attn.output_proj", layer.deform_out, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(p + ".encoder_attn.sampling_offsets", layer.deform_offsets, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(p + ".encoder_attn.attention_weights", layer.deform_attn_weights, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(p + ".fc1", layer.fc1, compute_dtype); !r)
                return std::move(r.error());
            if (auto r = load_lin(p + ".fc2", layer.fc2, compute_dtype); !r)
                return std::move(r.error());
        }
        model.sine_divisors_ = make_sine_divisors(128, 10000.f, device);
        return model;
    }

    lfs::Result<LlmDetPredictions> LlmDetDecoder::forward(const LlmDetEncoded& encoded) const {
        const auto& vision_in = encoded.vision;
        const auto& text_in = encoded.text;
        const auto valid_feature = [](const Tensor& x) {
            return x.is_valid() && x.device() == Device::CUDA &&
                   (x.dtype() == DataType::Float32 || x.dtype() == DataType::Float16) &&
                   x.ndim() == 3 && x.size(0) == 1 && x.size(2) == 256;
        };
        if (!valid_feature(vision_in) || !valid_feature(text_in) || text_in.size(1) < 3 || text_in.size(1) > 256 || vision_in.size(1) < 900)
            return decoder_error("Invalid LLMDet decoder feature shape or type");
        size_t spatial = 0;
        for (const auto [h, width] : encoded.spatial_shapes) {
            if (h < 1 || width < 1 || h > 167 || width > 167)
                return decoder_error("Invalid LLMDet decoder spatial extent");
            spatial += size_t(h) * width;
        }
        if (spatial != vision_in.size(1) || !query_pos_embed_.is_valid() || layers_.size() != 6)
            return decoder_error("Invalid LLMDet decoder spatial geometry or missing weights");

        const bool is_fp16 = compute_dtype_ == DataType::Float16;
        const Tensor vision = vision_in.dtype() == compute_dtype_ ? vision_in : vision_in.to(compute_dtype_);
        const Tensor text = text_in.dtype() == compute_dtype_ ? text_in : text_in.to(compute_dtype_);
        const Tensor text_f32 = text_in.dtype() == DataType::Float32 ? text_in : text_in.to(DataType::Float32);

        const auto dense = [](const Tensor& x, const LinearWeights& lw, Activation act = Activation::None,
                              const Tensor* residual = nullptr) {
            return linear(x, lw.weight, &lw.bias, act, residual);
        };
        const auto norm = [](const Tensor& x, const NormWeights& nw) {
            return layer_norm(x, nw.weight, nw.bias, 1e-5f);
        };
        const auto bbox = [&](const Tensor& x, const BboxHead& bh) {
            const Tensor x_f32 = x.dtype() == DataType::Float32 ? x : x.to(DataType::Float32);
            return dense(dense(dense(x_f32, bh.l0, Activation::Relu), bh.l1, Activation::Relu), bh.l2);
        };
        const auto classify = [&](const Tensor& x, const Tensor& bias) {
            const Tensor x_f32 = x.dtype() == DataType::Float32 ? x : x.to(DataType::Float32);
            const Tensor scores = bmm(x_f32, text_f32, false, true) * (1.f / 16.f) + bias;
            return scores;
        };

        ActivationArena* const arena = ActivationArena::current();
        const cudaStream_t stream = getCurrentCUDAStream();
        const uint64_t key = spatial_key(encoded.spatial_shapes);
        auto& pcache = proposal_cache_[key];
        if (!pcache.proposal.is_valid() || pcache.spatial_shapes != encoded.spatial_shapes || pcache.stream != stream) {
            const llmdet_detail::ScopedArenaUnbind unbind(arena);
            std::vector<float> proposals, valid;
            proposals.reserve(spatial * 4);
            valid.reserve(spatial);
            for (size_t level = 0; level < encoded.spatial_shapes.size(); ++level) {
                const auto [h, width] = encoded.spatial_shapes[level];
                const float size = .05f * float(1 << level);
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < width; ++x) {
                        const float cx = (x + .5f) / width, cy = (y + .5f) / h;
                        const bool accepted = cx > .01f && cx < .99f && cy > .01f && cy < .99f;
                        valid.push_back(accepted ? 1.f : 0.f);
                        for (const float p : {cx, cy, size, size})
                            proposals.push_back(accepted ? std::log(p / (1.f - p)) : std::numeric_limits<float>::infinity());
                    }
            }
            pcache.spatial_shapes = encoded.spatial_shapes;
            pcache.proposal = Tensor::from_vector(proposals, {1, spatial, 4}, Device::CUDA);
            Tensor keep_t = Tensor::from_vector(valid, {1, spatial, 1}, Device::CUDA);
            pcache.keep = is_fp16 ? keep_t.to(DataType::Float16) : std::move(keep_t);
            pcache.stream = stream;
        }

        const size_t decoder_mark = arena ? arena->mark() : 0;
        Tensor reference;
        {
            const Tensor masked = vision * pcache.keep;
            const auto object_query = norm(dense(masked, enc_output_), enc_output_norm_);
            const auto encoder_logits = classify(object_query, enc_class_bias_);
            // The canonical 1D CUDA sort supplies the proposal ranking. No CPU top-k.
            const auto ranked = encoder_logits.max(-1).flatten().sort(-1, true).second.slice(0, 0, 900).to(DataType::Int32);
            // Select top-900 tokens before running the 3-layer bbox MLP (24.7x less compute, bitwise identical).
            const auto top_queries = object_query.index_select(1, ranked);
            const auto top_proposals = pcache.proposal.index_select(1, ranked);
            reference = sigmoid(bbox(top_queries, enc_bbox_) + top_proposals).contiguous(); // Float32 [1, 900, 4]
        }
        Tensor hidden_hold;
        std::array<Tensor, 2> ref_hold;
        int ref_slot = 0;
        if (arena) {
            reference = llmdet_detail::recapture_outside_arena(ref_hold[size_t(ref_slot)], reference, arena);
            arena->rewind(decoder_mark);
        }
        auto hidden = query_pos_embed_;
        Tensor last_reference;
        Tensor standalone_attended;
        if (!arena)
            standalone_attended = Tensor::empty({1, 900, 256}, Device::CUDA, compute_dtype_);
        kernels::DeformableLevels deform_levels;
        deform_levels.count = 4;
        long long level_off = 0;
        for (int s = 0; s < 4; ++s) {
            deform_levels.height[s] = encoded.spatial_shapes[size_t(s)].first;
            deform_levels.width[s] = encoded.spatial_shapes[size_t(s)].second;
            deform_levels.offset[s] = level_off;
            level_off += static_cast<long long>(deform_levels.height[s]) * deform_levels.width[s];
        }

        for (int i = 0; i < 6; ++i) {
            const auto& layer = layers_[size_t(i)];
            last_reference = reference;
            {
                Tensor attended = arena ? Tensor::empty({1, 900, 256}, Device::CUDA, compute_dtype_) : standalone_attended;
                // Official sine order is y,x,w,h, 128 features per coordinate (kept in Float32 for coordinate precision).
                const auto component = [&](int axis) { return sine_positions(reference.slice(2, axis, axis + 1), sine_divisors_); };
                Tensor ref_pe = Tensor::cat({component(1), component(0), component(2), component(3)}, -1);
                if (is_fp16)
                    ref_pe = ref_pe.to(DataType::Float16);
                const auto position = dense(dense(ref_pe, ref_head_0_, Activation::Relu), ref_head_1_);
                const auto mha = [&](const Tensor& queries, const Tensor& keys, const Tensor& values,
                                     const MhaWeights& mw, const Tensor& residual) {
                    const auto q = heads(dense(queries, mw.q), 8);
                    const auto k = heads(dense(keys, mw.k), 8);
                    const auto v = heads(dense(values, mw.v), 8);
                    return dense(merge_heads(attention(q, k, v)), mw.out, Activation::None, &residual);
                };
                const Tensor self_queries = hidden + position;
                hidden = norm(mha(self_queries, self_queries, hidden, layer.self_attn, hidden), layer.self_norm);
                hidden = norm(mha(hidden + position, text, text, layer.text_attn, hidden), layer.text_norm);
                const Tensor queries = hidden + position;
                const auto offsets = dense(queries, layer.deform_offsets).contiguous();
                const auto attn_logits = dense(queries, layer.deform_attn_weights).contiguous();
                const auto values = dense(vision, layer.deform_value).contiguous();
                const Tensor ref_c = reference.contiguous();
                kernels::llmdet_deformable_attention_fused(values.data_ptr(), offsets.data_ptr(), attn_logits.data_ptr(),
                                                           ref_c.ptr<float>(), attended.data_ptr(),
                                                           1, static_cast<long long>(spatial), 900,
                                                           deform_levels, true, compute_dtype_, stream);
                hidden = norm(dense(attended, layer.deform_out, Activation::None, &hidden), layer.deform_norm);
                hidden = norm(dense(dense(hidden, layer.fc1, Activation::Relu), layer.fc2, Activation::None, &hidden), layer.final_norm);
                reference = sigmoid(bbox(hidden, layer.bbox) + logit(reference)).contiguous();
            }
            if (arena) {
                hidden = llmdet_detail::recapture_outside_arena(hidden_hold, hidden, arena);
                ref_slot = 1 - ref_slot;
                reference = llmdet_detail::recapture_outside_arena(ref_hold[size_t(ref_slot)], reference, arena);
                arena->rewind(decoder_mark);
            }
        }
        const auto normalized = norm(hidden, final_norm_);
        const llmdet_detail::ScopedArenaUnbind unbind(arena);
        return LlmDetPredictions{sigmoid(bbox(normalized, layers_[5].bbox) + logit(last_reference)),
                                 classify(normalized, final_class_bias_)};
    }

    size_t LlmDetDecoder::weights_bytes() const {
        return weights_bytes_;
    }
} // namespace lfs::core::nn::models
