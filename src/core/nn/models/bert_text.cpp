/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn/models/bert_text.hpp"
#include "core/nn/ops.hpp"
#include <algorithm>
#include <cmath>
#include <map>

namespace lfs::core::nn::models {
    namespace {
        lfs::Error bert_error(std::string detail) {
            return lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                    .domain = lfs::ErrorDomain::Core,
                                    .user_message = "Text encoding failed",
                                    .detail = std::move(detail),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        }

        std::map<std::string, TensorShape> expected_weights() {
            std::map<std::string, TensorShape> result;
            const auto tensor = [&](std::string name, std::initializer_list<size_t> shape) {
                result.emplace(std::move(name), TensorShape(std::vector<size_t>(shape)));
            };
            const auto norm = [&](const std::string& p) {
                tensor(p + ".weight", {768});
                tensor(p + ".bias", {768});
            };
            const auto linear = [&](const std::string& p, size_t in, size_t out) {
                tensor(p + ".weight", {out, in});
                tensor(p + ".bias", {out});
            };
            tensor("embeddings.word_embeddings.weight", {30522, 768});
            tensor("embeddings.position_embeddings.weight", {512, 768});
            tensor("embeddings.token_type_embeddings.weight", {2, 768});
            norm("embeddings.LayerNorm");
            for (int i = 0; i < 12; ++i) {
                const auto p = "encoder.layer." + std::to_string(i);
                for (const auto* name : {"query", "key", "value"})
                    linear(p + ".attention.self." + name, 768, 768);
                linear(p + ".attention.output.dense", 768, 768);
                norm(p + ".attention.output.LayerNorm");
                linear(p + ".intermediate.dense", 768, 3072);
                linear(p + ".output.dense", 3072, 768);
                norm(p + ".output.LayerNorm");
            }
            return result;
        }
    } // namespace

    lfs::Result<BertText> BertText::load(const WeightFile& archive,
                                         const std::string_view prefix, const Device device) {
        if (device != Device::CUDA)
            return bert_error("BERT text inference requires CUDA");
        const auto expected = expected_weights();
        for (const auto& [name, shape] : expected) {
            const auto* info = archive.info(std::string(prefix) + name);
            if (!info || info->shape != shape ||
                (info->dtype != DataType::Float32 && info->dtype != DataType::Float16))
                return bert_error("Invalid BERT-base text weight: " + name);
        }
        BertText model;
        auto load_tensor = [&](const std::string& name) -> lfs::Result<Tensor> {
            auto value = archive.load(std::string(prefix) + name, device, DataType::Float32);
            if (value)
                model.weights_bytes_ += value->bytes();
            return value;
        };
        auto load_norm = [&](const std::string& p, BertText::NormWeights& out) -> lfs::Result<void> {
            auto w = load_tensor(p + ".weight");
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_tensor(p + ".bias");
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };
        auto load_linear = [&](const std::string& p, BertText::LinearWeights& out) -> lfs::Result<void> {
            auto w = load_tensor(p + ".weight");
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_tensor(p + ".bias");
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };
        auto we = load_tensor("embeddings.word_embeddings.weight");
        if (!we)
            return std::move(we.error());
        model.word_embeddings_ = std::move(*we);
        auto pe = load_tensor("embeddings.position_embeddings.weight");
        if (!pe)
            return std::move(pe.error());
        model.position_embeddings_ = std::move(*pe);
        auto tte = load_tensor("embeddings.token_type_embeddings.weight");
        if (!tte)
            return std::move(tte.error());
        model.token_type_zero_ = tte->slice(0, 0, 1).contiguous();
        if (auto r = load_norm("embeddings.LayerNorm", model.embed_norm_); !r)
            return std::move(r.error());
        model.layers_.resize(12);
        for (int i = 0; i < 12; ++i) {
            const auto p = "encoder.layer." + std::to_string(i);
            auto& layer = model.layers_[size_t(i)];
            BertText::LinearWeights q, k, v;
            if (auto r = load_linear(p + ".attention.self.query", q); !r)
                return std::move(r.error());
            if (auto r = load_linear(p + ".attention.self.key", k); !r)
                return std::move(r.error());
            if (auto r = load_linear(p + ".attention.self.value", v); !r)
                return std::move(r.error());
            layer.qkv.weight = Tensor::cat({q.weight, k.weight, v.weight}, 0);
            layer.qkv.bias = Tensor::cat({q.bias, k.bias, v.bias}, 0);
            if (auto r = load_linear(p + ".attention.output.dense", layer.attn_out); !r)
                return std::move(r.error());
            if (auto r = load_norm(p + ".attention.output.LayerNorm", layer.attn_norm); !r)
                return std::move(r.error());
            if (auto r = load_linear(p + ".intermediate.dense", layer.fc1); !r)
                return std::move(r.error());
            if (auto r = load_linear(p + ".output.dense", layer.fc2); !r)
                return std::move(r.error());
            if (auto r = load_norm(p + ".output.LayerNorm", layer.out_norm); !r)
                return std::move(r.error());
        }
        return model;
    }

    bool BertText::valid_attention(const std::span<const int> positions, const std::span<const float> attention_mask) {
        const auto length = positions.size();
        if (length < 3 || length > 256 || attention_mask.size() != length * length ||
            !std::ranges::all_of(positions, [](int id) { return id >= 0 && id < 512; }) ||
            !std::ranges::all_of(attention_mask, [](float v) { return v == 0 || v == -INFINITY; }))
            return false;
        for (size_t row = 0; row < length; ++row)
            if (attention_mask[row * length + row] != 0)
                return false;
        return true;
    }

    lfs::Result<Tensor> BertText::encode(const std::span<const int> tokens, const std::span<const int> positions,
                                         const std::span<const float> attention_mask) const {
        const auto length = tokens.size();
        if (length < 3 || length > 256 || tokens.front() != 101 || tokens.back() != 102 ||
            positions.size() != length || !valid_attention(positions, attention_mask) ||
            !std::ranges::all_of(tokens, [](int id) { return id >= 0 && id < 30522; }))
            return bert_error("Invalid or overlong BERT token, position or attention input");
        if (!word_embeddings_.is_valid() || layers_.size() != 12)
            return bert_error("BERT text weights are not loaded");
        const auto upload_ids = [](std::span<const int> ids) {
            return Tensor::from_vector(std::vector<int>(ids.begin(), ids.end()), {ids.size()}, Device::CUDA);
        };
        Tensor x = word_embeddings_.index_select(0, upload_ids(tokens));
        x = x + position_embeddings_.index_select(0, upload_ids(positions));
        x = x + token_type_zero_;
        x = layer_norm(x, embed_norm_.weight, embed_norm_.bias, 1e-12f).reshape({1, static_cast<int>(length), 768});
        const auto mask = Tensor::from_vector(std::vector<float>(attention_mask.begin(), attention_mask.end()),
                                              {1, 1, length, length}, Device::CUDA);
        for (const auto& layer : layers_) {
            const auto [q, k, v] = split_qkv(linear(x, layer.qkv.weight, &layer.qkv.bias), 12);
            const auto attn_out = linear(merge_heads(attention(q, k, v, &mask)),
                                         layer.attn_out.weight, &layer.attn_out.bias, Activation::None, &x);
            x = layer_norm(attn_out, layer.attn_norm.weight, layer.attn_norm.bias, 1e-12f);
            const auto ff_mid = linear(x, layer.fc1.weight, &layer.fc1.bias, Activation::GeluErf);
            const auto ff_out = linear(ff_mid, layer.fc2.weight, &layer.fc2.bias, Activation::None, &x);
            x = layer_norm(ff_out, layer.out_norm.weight, layer.out_norm.bias, 1e-12f);
        }
        return x;
    }

    size_t BertText::weights_bytes() const {
        return weights_bytes_;
    }
} // namespace lfs::core::nn::models
