/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn/models/swin_tiny.hpp"
#include "../nn_kernels.hpp"
#include "core/nn/activation_arena.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "llmdet_math.hpp"
#include <map>

namespace lfs::core::nn::models {
    namespace {
        constexpr int kDepths[]{2, 2, 6, 2};
        constexpr auto kPrefix = "model.backbone.conv_encoder.model.";

        lfs::Error swin_error(std::string detail) {
            return lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                    .domain = lfs::ErrorDomain::Core,
                                    .user_message = "Image encoding failed",
                                    .detail = std::move(detail),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        }

        std::map<std::string, TensorShape> expected_weights() {
            std::map<std::string, TensorShape> result;
            const auto add = [&](const std::string& name, std::initializer_list<size_t> shape) {
                result.emplace(name, TensorShape(std::vector<size_t>(shape)));
            };
            const auto norm = [&](const std::string& p, size_t c) {
                add(p + ".weight", {c});
                add(p + ".bias", {c});
            };
            const auto linear = [&](const std::string& p, size_t in, size_t out) {
                add(p + ".weight", {out, in});
                add(p + ".bias", {out});
            };
            add("embeddings.patch_embeddings.projection.weight", {96, 3, 4, 4});
            add("embeddings.patch_embeddings.projection.bias", {96});
            norm("embeddings.norm", 96);
            for (int s = 0; s < 4; ++s) {
                const size_t c = size_t(96) << s;
                const auto stage = "encoder.layers." + std::to_string(s);
                for (int b = 0; b < kDepths[s]; ++b) {
                    const auto p = stage + ".blocks." + std::to_string(b);
                    norm(p + ".layernorm_before", c);
                    norm(p + ".layernorm_after", c);
                    for (const auto* qkv : {"query", "key", "value"})
                        linear(p + ".attention.self." + qkv, c, c);
                    add(p + ".attention.self.relative_position_bias_table", {169, c / 32});
                    linear(p + ".attention.output.dense", c, c);
                    linear(p + ".intermediate.dense", c, c * 4);
                    linear(p + ".output.dense", c * 4, c);
                }
                if (s < 3) {
                    norm(stage + ".downsample.norm", c * 4);
                    add(stage + ".downsample.reduction.weight", {c * 2, c * 4});
                }
                if (s > 0)
                    norm("hidden_states_norms.stage" + std::to_string(s + 1), c);
            }
            return result;
        }

        Tensor pad_bhwc(const Tensor& x, int multiple) {
            const auto h = x.size(1), w = x.size(2);
            const auto hp = (h + multiple - 1) / multiple * multiple;
            const auto wp = (w + multiple - 1) / multiple * multiple;
            if (h == hp && w == wp)
                return x;
            auto padded = Tensor::zeros({x.size(0), hp, wp, x.size(3)}, x.device(), x.dtype());
            padded.slice(1, 0, h).slice(2, 0, w).copy_from(x);
            return padded;
        }

        Tensor upload_indices(const std::vector<int>& values) {
            return Tensor::from_vector(values, {values.size()}, Device::CUDA);
        }

        uint64_t shifted_cache_key(int hp, int wp) {
            return (uint64_t(uint32_t(hp)) << 32) | uint64_t(uint32_t(wp));
        }

        void build_shifted_windows(int hp, int wp, DataType dtype, cudaStream_t stream,
                                   Tensor& order, Tensor& restore, Tensor& mask_out, int& interior_count) {
            std::vector<int> inside, boundary, restore_vec((hp / 7) * (wp / 7));
            std::vector<float> mask;
            const auto region = [](int coordinate, int extent) {
                return coordinate < extent - 7 ? 0 : coordinate < extent - 3 ? 1
                                                                             : 2;
            };
            for (int y = 0; y < hp / 7; ++y)
                for (int x = 0; x < wp / 7; ++x) {
                    const int index = y * (wp / 7) + x;
                    if (y + 1 < hp / 7 && x + 1 < wp / 7) {
                        inside.push_back(index);
                        continue;
                    }
                    boundary.push_back(index);
                    int labels[49];
                    for (int i = 0; i < 49; ++i)
                        labels[i] = region(y * 7 + i / 7, hp) * 3 + region(x * 7 + i % 7, wp);
                    for (int i = 0; i < 49; ++i)
                        for (int j = 0; j < 49; ++j)
                            mask.push_back(labels[i] == labels[j] ? 0.f : -100.f);
                }
            interior_count = int(inside.size());
            for (size_t i = 0; i < inside.size(); ++i)
                restore_vec[inside[i]] = int(i);
            for (size_t i = 0; i < boundary.size(); ++i)
                restore_vec[boundary[i]] = int(inside.size() + i);
            if (!inside.empty()) {
                inside.insert(inside.end(), boundary.begin(), boundary.end());
                order = upload_indices(inside);
                restore = upload_indices(restore_vec);
            } else {
                order = Tensor{};
                restore = Tensor{};
            }
            Tensor m = Tensor::from_vector(mask, {boundary.size(), 1, 49, 49}, Device::CUDA);
            if (dtype != DataType::Float32)
                m = m.to(dtype);
            m.set_stream(stream);
            mask_out = std::move(m);
        }
    } // namespace

    lfs::Result<SwinTiny> SwinTiny::load(const WeightFile& archive, const Device device,
                                         const DataType compute_dtype) {
        if (device != Device::CUDA)
            return swin_error("Swin inference requires CUDA");
        if (compute_dtype != DataType::Float32 && compute_dtype != DataType::Float16)
            return swin_error("Swin compute dtype must be float32 or float16");
        const auto expected = expected_weights();
        for (const auto& [name, shape] : expected) {
            const auto* info = archive.info(std::string(kPrefix) + name);
            if (!info || info->shape != shape || info->dtype != DataType::Float32)
                return swin_error("Invalid Swin-T weight: " + name);
        }
        SwinTiny model;
        model.compute_dtype_ = compute_dtype;
        auto load_t = [&](const std::string& name, DataType dtype) -> lfs::Result<Tensor> {
            auto value = archive.load(std::string(kPrefix) + name, device, dtype);
            if (value)
                model.weights_bytes_ += value->bytes();
            return value;
        };
        auto load_norm = [&](const std::string& p, SwinTiny::NormWeights& out) -> lfs::Result<void> {
            auto w = load_t(p + ".weight", compute_dtype);
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_t(p + ".bias", compute_dtype);
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };
        auto load_lin = [&](const std::string& p, SwinTiny::LinearWeights& out) -> lfs::Result<void> {
            auto w = load_t(p + ".weight", compute_dtype);
            if (!w)
                return lfs::Result<void>::failure(std::move(w.error()));
            auto b = load_t(p + ".bias", compute_dtype);
            if (!b)
                return lfs::Result<void>::failure(std::move(b.error()));
            out = {std::move(*w), std::move(*b)};
            return {};
        };

        auto pw = load_t("embeddings.patch_embeddings.projection.weight", compute_dtype);
        if (!pw)
            return std::move(pw.error());
        model.patch_weight_ = std::move(*pw);
        auto pb = load_t("embeddings.patch_embeddings.projection.bias", compute_dtype);
        if (!pb)
            return std::move(pb.error());
        model.patch_bias_ = std::move(*pb);
        if (auto r = load_norm("embeddings.norm", model.embed_norm_); !r)
            return std::move(r.error());

        std::vector<int> relative;
        relative.reserve(49 * 49);
        for (int q = 0; q < 49; ++q)
            for (int k = 0; k < 49; ++k)
                relative.push_back((q / 7 - k / 7 + 6) * 13 + q % 7 - k % 7 + 6);
        const auto relative_indices = upload_indices(relative);

        model.stages_.resize(4);
        for (int s = 0; s < 4; ++s) {
            const int heads = (96 << s) / 32;
            const auto stage_name = "encoder.layers." + std::to_string(s);
            auto& st = model.stages_[size_t(s)];
            st.blocks.resize(size_t(kDepths[s]));
            for (int b = 0; b < kDepths[s]; ++b) {
                const auto p = stage_name + ".blocks." + std::to_string(b);
                auto& blk = st.blocks[size_t(b)];
                if (auto r = load_norm(p + ".layernorm_before", blk.norm_before); !r)
                    return std::move(r.error());
                if (auto r = load_norm(p + ".layernorm_after", blk.norm_after); !r)
                    return std::move(r.error());
                LinearWeights q, k, v;
                if (auto r = load_lin(p + ".attention.self.query", q); !r)
                    return std::move(r.error());
                if (auto r = load_lin(p + ".attention.self.key", k); !r)
                    return std::move(r.error());
                if (auto r = load_lin(p + ".attention.self.value", v); !r)
                    return std::move(r.error());
                blk.qkv.weight = Tensor::cat({q.weight, k.weight, v.weight}, 0);
                blk.qkv.bias = Tensor::cat({q.bias, k.bias, v.bias}, 0);
                auto table = load_t(p + ".attention.self.relative_position_bias_table", compute_dtype);
                if (!table)
                    return std::move(table.error());
                blk.rel_pos_bias = table->index_select(0, relative_indices)
                                       .reshape({49, 49, heads})
                                       .permute({2, 0, 1})
                                       .contiguous()
                                       .reshape({1, heads, 49, 49});
                model.weights_bytes_ += blk.rel_pos_bias.bytes();
                if (auto r = load_lin(p + ".attention.output.dense", blk.attn_out); !r)
                    return std::move(r.error());
                if (auto r = load_lin(p + ".intermediate.dense", blk.fc1); !r)
                    return std::move(r.error());
                if (auto r = load_lin(p + ".output.dense", blk.fc2); !r)
                    return std::move(r.error());
            }
            if (s < 3) {
                if (auto r = load_norm(stage_name + ".downsample.norm", st.downsample_norm); !r)
                    return std::move(r.error());
                auto red = load_t(stage_name + ".downsample.reduction.weight", compute_dtype);
                if (!red)
                    return std::move(red.error());
                st.downsample_reduction = std::move(*red);
            }
            if (s > 0) {
                if (auto r = load_norm("hidden_states_norms.stage" + std::to_string(s + 1), st.out_norm); !r)
                    return std::move(r.error());
            }
        }
        return model;
    }

    lfs::Result<std::array<Tensor, 3>> SwinTiny::encode(const Tensor& image) const {
        if (!image.is_valid() || image.device() != Device::CUDA ||
            (image.dtype() != DataType::Float32 && image.dtype() != DataType::Float16) ||
            image.ndim() != 4 || image.size(0) != 1 || image.size(1) != 3 ||
            image.size(2) < 1 || image.size(3) < 1 || image.size(2) > 1333 || image.size(3) > 1333)
            return swin_error("Invalid Swin RGB image shape or type");
        if (!patch_weight_.is_valid() || stages_.size() != 4)
            return swin_error("Swin weights are not loaded");

        const cudaStream_t stream = getCurrentCUDAStream();
        const auto get_shifted = [&](int hp, int wp) -> const ShiftedWindows& {
            const uint64_t key = shifted_cache_key(hp, wp);
            auto& entry = shifted_cache_[key];
            if (!entry.mask.is_valid() || entry.stream != stream) {
                ActivationArena* prev_arena = ActivationArena::current();
                ActivationArena::bind(nullptr);
                build_shifted_windows(hp, wp, compute_dtype_, stream,
                                      entry.order, entry.restore, entry.mask, entry.interior_count);
                entry.stream = stream;
                ActivationArena::bind(prev_arena);
            }
            return entry;
        };

        ActivationArena* const arena = ActivationArena::current();
        const size_t base_mark = arena ? arena->mark() : 0;
        Tensor x_hold;
        const auto hold_and_rewind = [&](Tensor& t) {
            if (arena) {
                t = llmdet_detail::recapture_outside_arena(x_hold, t, arena);
                arena->rewind(base_mark);
            }
        };

        Tensor x;
        {
            const Tensor img = image.dtype() == compute_dtype_ ? image : image.to(compute_dtype_);
            x = pad_bhwc(img.permute({0, 2, 3, 1}), 4).permute({0, 3, 1, 2}).contiguous();
            x = conv2d(x, patch_weight_, &patch_bias_, {.stride_h = 4, .stride_w = 4});
            x = layer_norm(x.permute({0, 2, 3, 1}).contiguous(), embed_norm_.weight, embed_norm_.bias, 1e-5f);
        }
        hold_and_rewind(x);

        std::array<Tensor, 3> output;
        for (int s = 0; s < 4; ++s) {
            const int height = int(x.size(1)), width = int(x.size(2)), c = 96 << s, heads = c / 32;
            const int hp = (height + 6) / 7 * 7, wp = (width + 6) / 7 * 7;
            const int n_win = (hp / 7) * (wp / 7);
            const auto& shifted = get_shifted(hp, wp);
            const auto& st = stages_[size_t(s)];
            for (int b = 0; b < kDepths[s]; ++b) {
                const auto& blk = st.blocks[size_t(b)];
                {
                    const Tensor shortcut = x;
                    const Tensor normed = layer_norm(x, blk.norm_before.weight, blk.norm_before.bias, 1e-5f).contiguous();
                    const bool reorder = (b % 2) && shifted.interior_count > 0;
                    const int* const order_ptr = reorder ? shifted.order.ptr<int>() : nullptr;
                    const int* const restore_ptr = reorder ? shifted.restore.ptr<int>() : nullptr;
                    Tensor windows = Tensor::empty({size_t(n_win), 49, size_t(c)}, Device::CUDA, compute_dtype_);
                    kernels::swin_shift_window_partition(normed.data_ptr(), windows.data_ptr(),
                                                         height, width, hp, wp, c, (b % 2) ? 3 : 0,
                                                         order_ptr, compute_dtype_, stream);
                    const int count = int(windows.size(0));
                    const auto [q, k, v] = split_qkv(linear(windows, blk.qkv.weight, &blk.qkv.bias), heads);
                    Tensor attended;
                    if (!(b % 2)) {
                        attended = attention(q, k, v, &blk.rel_pos_bias);
                    } else {
                        // Interior windows need only relative bias. Materialize the
                        // per-window separation mask exclusively for border windows.
                        const Tensor mask = shifted.mask + blk.rel_pos_bias;
                        if (!shifted.interior_count) {
                            attended = attention(q, k, v, &mask);
                        } else {
                            const auto run = [&](int first, int last, const Tensor& m) {
                                return attention(q.slice(0, first, last), k.slice(0, first, last),
                                                 v.slice(0, first, last), &m);
                            };
                            attended = Tensor::cat({run(0, shifted.interior_count, blk.rel_pos_bias),
                                                    run(shifted.interior_count, count, mask)},
                                                   0);
                        }
                    }
                    const Tensor proj = linear(merge_heads(attended), blk.attn_out.weight, &blk.attn_out.bias).contiguous();
                    const Tensor sc_c = shortcut.contiguous();
                    Tensor added = Tensor::empty({1, size_t(height), size_t(width), size_t(c)}, Device::CUDA, compute_dtype_);
                    kernels::swin_unwindow_shift_add(proj.data_ptr(), sc_c.data_ptr(), added.data_ptr(),
                                                     height, width, hp, wp, c, (b % 2) ? 3 : 0,
                                                     restore_ptr, compute_dtype_, stream);
                    x = std::move(added);
                }
                hold_and_rewind(x);
                {
                    const Tensor mlp_in = layer_norm(x, blk.norm_after.weight, blk.norm_after.bias, 1e-5f);
                    const Tensor mlp_mid = linear(mlp_in, blk.fc1.weight, &blk.fc1.bias, Activation::GeluErf);
                    x = linear(mlp_mid, blk.fc2.weight, &blk.fc2.bias, Activation::None, &x);
                }
                hold_and_rewind(x);
            }
            if (s > 0) {
                const Tensor normed_out = layer_norm(x, st.out_norm.weight, st.out_norm.bias, 1e-5f);
                {
                    const llmdet_detail::ScopedArenaUnbind unbind(arena);
                    output[s - 1] = normed_out.permute({0, 3, 1, 2}).contiguous();
                }
                if (arena)
                    arena->rewind(base_mark);
            }
            if (s < 3) {
                {
                    const Tensor x_c = x.contiguous();
                    const int h2 = (height + 1) / 2, w2 = (width + 1) / 2;
                    Tensor merged = Tensor::empty({1, size_t(h2), size_t(w2), size_t(c * 4)}, Device::CUDA, compute_dtype_);
                    kernels::swin_downsample_2x2(x_c.data_ptr(), merged.data_ptr(),
                                                 height, width, c, compute_dtype_, stream);
                    x = linear(layer_norm(merged, st.downsample_norm.weight, st.downsample_norm.bias, 1e-5f),
                               st.downsample_reduction);
                }
                hold_and_rewind(x);
            }
        }
        return output;
    }

    size_t SwinTiny::weights_bytes() const {
        return weights_bytes_;
    }
} // namespace lfs::core::nn::models
