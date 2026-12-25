/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/nn/models/da3.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/source_site.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_impl.hpp"
#include "nn_kernels.hpp"
#include "nn_nvtx.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::core::nn::models {
    namespace {

        using ExpectedShapes = std::unordered_map<std::string, std::vector<std::size_t>>;

        TensorShape shape_of(std::initializer_list<std::size_t> dims) {
            return TensorShape(std::vector<std::size_t>(dims));
        }

        void configure_nn_mempool() {
#if CUDART_VERSION >= 11020
            int device = 0;
            LFS_CUDA_CHECK(cudaGetDevice(&device));
            cudaMemPool_t pool = nullptr;
            LFS_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
            std::uint64_t zero = 0;
            LFS_CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &zero));
#endif
        }

        void recapture(Tensor& slot, const Tensor& src) {
            if (!slot.is_valid() || slot.dtype() != src.dtype() || slot.device() != src.device() ||
                slot.shape() != src.shape()) {
                slot = src.clone();
                return;
            }
            slot.set_stream(src.stream());
            if (src.bytes() > 0) {
                LFS_CUDA_CHECK(cudaMemcpyAsync(slot.data_ptr(), src.data_ptr(), src.bytes(),
                                               cudaMemcpyDeviceToDevice, src.stream()));
            }
        }

        Tensor concat_seq_b1(const Tensor& a, const Tensor& b) {
            LFS_ASSERT_MSG(a.is_valid() && b.is_valid(), "concat requires valid tensors");
            LFS_ASSERT_MSG(a.dtype() == b.dtype() && a.device() == b.device(),
                           "concat dtype/device mismatch");
            LFS_ASSERT_MSG(a.ndim() == 3 && b.ndim() == 3 && a.shape()[0] == 1 &&
                               b.shape()[0] == 1 && a.shape()[2] == b.shape()[2],
                           "DA3 sequence concat requires B=1 and matching embed_dim");
            auto a_c = a.contiguous();
            auto b_c = b.contiguous();
            auto out = Tensor::empty(
                shape_of({1, a_c.shape()[1] + b_c.shape()[1], a_c.shape()[2]}),
                a_c.device(), a_c.dtype());
            out.set_stream(a_c.stream());
            const cudaStream_t stream = out.stream();
            LFS_CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), a_c.data_ptr(), a_c.bytes(),
                                           cudaMemcpyDeviceToDevice, stream));
            LFS_CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(out.data_ptr()) + a_c.bytes(),
                                           b_c.data_ptr(), b_c.bytes(), cudaMemcpyDeviceToDevice,
                                           stream));
            return out;
        }

        std::string block_name(int block, std::string_view suffix) {
            return std::format("backbone.blocks.{}.{}", block, suffix);
        }

        lfs::Error da3_error(const lfs::ErrorCode code, std::string detail) {
            return lfs::make_error({
                .code = code,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "DA3 depth inference failed",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        Tensor as_compute(Tensor t, DataType dtype) {
            if (t.dtype() != dtype)
                t = t.to(dtype);
            return t;
        }

        template <std::size_t N>
        std::array<int, N> int_array(const nlohmann::json& value, const char* name) {
            if (!value.is_array() || value.size() != N)
                throw std::invalid_argument(std::format("{} must have {} entries", name, N));
            std::array<int, N> result{};
            for (std::size_t i = 0; i < N; ++i)
                result[i] = value.at(i).get<int>();
            return result;
        }

        std::vector<int> int_vector(const nlohmann::json& value, const char* name) {
            if (!value.is_array() || value.empty())
                throw std::invalid_argument(std::format("{} must be a nonempty array", name));
            std::vector<int> result;
            result.reserve(value.size());
            for (const auto& item : value)
                result.push_back(item.get<int>());
            return result;
        }

        lfs::Result<Da3Config> read_config(const WeightFile& file) {
            const auto& meta = file.meta();
            if (!meta.contains("architecture_schema"))
                return da3_error(lfs::ErrorCode::Unsupported,
                                 "unsupported DA3 archive: architecture_schema is required");
            try {
                Da3Config cfg;
                cfg.architecture_schema = meta.at("architecture_schema").get<int>();
                cfg.architecture = meta.at("architecture").get<std::string>();
                if (cfg.architecture_schema != 1 || cfg.architecture != "da3_metric")
                    throw std::invalid_argument("unsupported DA3 architecture schema");

                const auto& enc = meta.at("encoder");
                cfg.patch_size = enc.at("patch_size").get<int>();
                cfg.embed_dim = enc.at("embed_dim").get<int>();
                cfg.num_blocks = enc.at("num_blocks").get<int>();
                cfg.num_heads = enc.at("num_heads").get<int>();
                cfg.head_dim = enc.at("head_dim").get<int>();
                cfg.mlp_hidden_dim = enc.at("mlp_hidden_dim").get<int>();
                cfg.num_register_tokens = enc.at("num_register_tokens").get<int>();
                cfg.pos_grid = enc.at("pos_grid").get<int>();
                cfg.norm_eps = enc.at("norm_eps").get<float>();
                cfg.position_offset = enc.at("position_offset").get<float>();
                cfg.position_antialias = enc.at("position_antialias").get<bool>();
                cfg.tap_indices = int_vector(enc.at("tap_indices"), "encoder.tap_indices");
                if (enc.at("mlp_kind").get<std::string>() != "gelu_erf")
                    throw std::invalid_argument("only gelu_erf MLPs are supported");

                const auto& head = meta.at("head");
                if (head.at("kind").get<std::string>() != "dpt")
                    throw std::invalid_argument("only DPT heads are supported");
                cfg.head_features = head.at("features").get<int>();
                cfg.head_out_channels = int_array<4>(head.at("out_channels"), "head.out_channels");
                cfg.use_sky_head = head.at("use_sky_head").get<bool>();
                cfg.sky_threshold = head.at("sky_threshold").get<float>();
                cfg.canonical_focal = head.at("canonical_focal").get<float>();
                if (head.at("output_dim").get<int>() != 1 ||
                    head.at("activation").get<std::string>() != "exp" ||
                    !head.at("align_corners").get<bool>())
                    throw std::invalid_argument("unsupported DA3 DPT head policy");

                const auto& pre = meta.at("preprocess");
                cfg.image_antialias = pre.at("image_antialias").get<bool>();
                cfg.default_tokens = pre.at("default_tokens").get<int>();

                const auto& prec = meta.at("precision_policy");
                const std::string tstate = prec.at("transformer_state").get<std::string>();
                if (tstate != "float32" && tstate != "learned_compute")
                    throw std::invalid_argument("unsupported transformer precision policy");
                cfg.fp32_transformer_state = (tstate == "float32");

                const bool ok = std::isfinite(cfg.norm_eps) && cfg.norm_eps > 0.0f &&
                                std::isfinite(cfg.position_offset) && cfg.position_offset >= 0.0f &&
                                cfg.position_offset < 1.0f && std::isfinite(cfg.canonical_focal) &&
                                cfg.canonical_focal > 0.0f && std::isfinite(cfg.sky_threshold) &&
                                cfg.sky_threshold > 0.0f && cfg.patch_size == 14 &&
                                cfg.num_register_tokens == 0 && cfg.pos_grid == 37 &&
                                cfg.embed_dim > 0 && cfg.embed_dim <= 2048 && cfg.num_blocks > 0 &&
                                cfg.num_blocks <= 40 && cfg.num_heads > 0 && cfg.head_dim == 64 &&
                                cfg.num_heads * cfg.head_dim == cfg.embed_dim &&
                                cfg.mlp_hidden_dim == 4 * cfg.embed_dim &&
                                cfg.tap_indices.size() == 4 &&
                                std::is_sorted(cfg.tap_indices.begin(), cfg.tap_indices.end()) &&
                                cfg.tap_indices.back() < cfg.num_blocks &&
                                cfg.head_features > 0 && (cfg.head_features % 2) == 0 &&
                                !cfg.position_antialias;
                if (!ok)
                    throw std::invalid_argument("invalid DA3 configuration values");
                return cfg;
            } catch (const std::exception& error) {
                return lfs::make_error({
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::Core,
                    .user_message = "DA3 depth inference failed",
                    .detail = std::format("invalid DA3 archive config: {}", error.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }

        void expect(ExpectedShapes& expected, std::string name,
                    std::initializer_list<std::size_t> shape) {
            const auto [_, inserted] = expected.emplace(std::move(name), shape);
            LFS_ASSERT_MSG(inserted, "duplicate expected DA3 tensor");
        }

        void expect_rcu(ExpectedShapes& expected, const std::string& prefix, std::size_t feat) {
            expect(expected, prefix + ".conv1.weight", {feat, feat, 3, 3});
            expect(expected, prefix + ".conv1.bias", {feat});
            expect(expected, prefix + ".conv2.weight", {feat, feat, 3, 3});
            expect(expected, prefix + ".conv2.bias", {feat});
        }

        ExpectedShapes expected_shapes(const Da3Config& cfg) {
            ExpectedShapes expected;
            const std::size_t dim = static_cast<std::size_t>(cfg.embed_dim);
            const std::size_t mlp = static_cast<std::size_t>(cfg.mlp_hidden_dim);
            const std::size_t ps = static_cast<std::size_t>(cfg.patch_size);
            const std::size_t feat = static_cast<std::size_t>(cfg.head_features);

            expect(expected, "image_mean", {1, 3, 1, 1});
            expect(expected, "image_std", {1, 3, 1, 1});
            expect(expected, "backbone.cls_token", {1, 1, dim});
            expect(expected, "backbone.patch_embed.proj.weight", {dim, 3, ps, ps});
            expect(expected, "backbone.patch_embed.proj.bias", {dim});
            expect(expected, "backbone.pos_embed",
                   {1, static_cast<std::size_t>(cfg.pos_grid * cfg.pos_grid + 1), dim});
            for (int block = 0; block < cfg.num_blocks; ++block) {
                for (const char* suffix : {"norm1.weight", "norm1.bias", "attn.proj.bias",
                                           "ls1.gamma", "norm2.weight", "norm2.bias",
                                           "mlp.fc2.bias", "ls2.gamma"})
                    expect(expected, block_name(block, suffix), {dim});
                expect(expected, block_name(block, "attn.qkv.bias"), {3 * dim});
                expect(expected, block_name(block, "mlp.fc1.bias"), {mlp});
                expect(expected, block_name(block, "attn.qkv.weight"), {3 * dim, dim});
                expect(expected, block_name(block, "attn.proj.weight"), {dim, dim});
                expect(expected, block_name(block, "mlp.fc1.weight"), {mlp, dim});
                expect(expected, block_name(block, "mlp.fc2.weight"), {dim, mlp});
            }
            expect(expected, "backbone.norm.weight", {dim});
            expect(expected, "backbone.norm.bias", {dim});

            for (int s = 0; s < 4; ++s) {
                const std::size_t oc = static_cast<std::size_t>(cfg.head_out_channels[s]);
                expect(expected, std::format("head.projects.{}.weight", s), {oc, dim, 1, 1});
                expect(expected, std::format("head.projects.{}.bias", s), {oc});
                expect(expected, std::format("head.scratch.layer{}_rn.weight", s + 1),
                       {feat, oc, 3, 3});
            }
            const std::size_t c0 = static_cast<std::size_t>(cfg.head_out_channels[0]);
            const std::size_t c1 = static_cast<std::size_t>(cfg.head_out_channels[1]);
            const std::size_t c3 = static_cast<std::size_t>(cfg.head_out_channels[3]);
            expect(expected, "head.resize_layers.0.weight", {c0, c0, 4, 4});
            expect(expected, "head.resize_layers.0.bias", {c0});
            expect(expected, "head.resize_layers.1.weight", {c1, c1, 2, 2});
            expect(expected, "head.resize_layers.1.bias", {c1});
            expect(expected, "head.resize_layers.3.weight", {c3, c3, 3, 3});
            expect(expected, "head.resize_layers.3.bias", {c3});

            for (int r = 1; r <= 4; ++r) {
                const auto base = std::format("head.scratch.refinenet{}", r);
                if (r <= 3)
                    expect_rcu(expected, base + ".resConfUnit1", feat);
                expect_rcu(expected, base + ".resConfUnit2", feat);
                expect(expected, base + ".out_conv.weight", {feat, feat, 1, 1});
                expect(expected, base + ".out_conv.bias", {feat});
            }

            expect(expected, "head.scratch.output_conv1.weight", {feat / 2, feat, 3, 3});
            expect(expected, "head.scratch.output_conv1.bias", {feat / 2});
            expect(expected, "head.scratch.output_conv2.0.weight", {32, feat / 2, 3, 3});
            expect(expected, "head.scratch.output_conv2.0.bias", {32});
            expect(expected, "head.scratch.output_conv2.2.weight", {1, 32, 1, 1});
            expect(expected, "head.scratch.output_conv2.2.bias", {1});
            if (cfg.use_sky_head) {
                expect(expected, "head.scratch.sky_output_conv2.0.weight", {32, feat / 2, 3, 3});
                expect(expected, "head.scratch.sky_output_conv2.0.bias", {32});
                expect(expected, "head.scratch.sky_output_conv2.2.weight", {1, 32, 1, 1});
                expect(expected, "head.scratch.sky_output_conv2.2.bias", {1});
            }
            return expected;
        }

        lfs::Result<ExpectedShapes> validate_archive(const WeightFile& file,
                                                     const Da3Config& cfg) {
            try {
                auto expected = expected_shapes(cfg);
                const auto names = file.names();
                if (names.size() != expected.size())
                    throw std::invalid_argument(std::format(
                        "archive has {} tensors but configuration requires {}", names.size(),
                        expected.size()));
                for (const auto& name : names) {
                    const auto it = expected.find(name);
                    if (it == expected.end())
                        throw std::invalid_argument(std::format("unexpected tensor {}", name));
                    const auto* info = file.info(name);
                    LFS_ASSERT_MSG(info != nullptr, "WeightFile name has no TensorInfo");
                    if (info->shape.rank() != it->second.size())
                        throw std::invalid_argument(std::format("tensor {} has wrong rank", name));
                    for (std::size_t axis = 0; axis < it->second.size(); ++axis) {
                        if (info->shape[axis] != it->second[axis])
                            throw std::invalid_argument(std::format(
                                "tensor {} shape differs at axis {}", name, axis));
                    }
                    if (info->dtype != DataType::Float16 && info->dtype != DataType::Float32)
                        throw std::invalid_argument(std::format(
                            "tensor {} must use float16 or float32 storage", name));
                }
                return expected;
            } catch (const std::exception& error) {
                return lfs::make_error({
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::Core,
                    .user_message = "DA3 depth inference failed",
                    .detail = std::format("DA3 archive validation failed: {}", error.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }

    } // namespace

    void Da3Metric::token_grid(int image_h, int image_w, std::int64_t num_tokens, int& token_h,
                               int& token_w) {
        const double aspect = static_cast<double>(std::max(image_w, 1)) /
                              static_cast<double>(std::max(image_h, 1));
        const double nt = static_cast<double>(std::max<std::int64_t>(num_tokens, 1));
        token_h = std::max(1, static_cast<int>(std::nearbyint(std::sqrt(nt / aspect))));
        token_w = std::max(1, static_cast<int>(std::nearbyint(std::sqrt(nt * aspect))));
    }

    lfs::Result<Da3Metric> Da3Metric::load(const std::filesystem::path& weights, Device device,
                                           std::optional<DataType> compute) {
        auto file = WeightFile::open(weights);
        if (!file)
            return std::move(file.error());
        return load(*file, device, compute);
    }

    lfs::Result<Da3Metric> Da3Metric::load(const WeightFile& file, Device device,
                                           std::optional<DataType> compute) {
        if (device != Device::CUDA)
            return da3_error(lfs::ErrorCode::InvalidArgument, "DA3 requires a CUDA device");

        auto parsed = read_config(file);
        if (!parsed)
            return std::move(parsed.error());
        auto validated = validate_archive(file, *parsed);
        if (!validated)
            return std::move(validated.error());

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
        if (dtype != DataType::Float16 && dtype != DataType::Float32)
            return da3_error(lfs::ErrorCode::InvalidArgument,
                             "DA3 compute dtype must be float16 or float32");

        Da3Metric model;
        model.config_ = std::move(*parsed);
        model.device_ = device;
        model.compute_ = dtype;

        std::unordered_set<std::string> fp32_names;
        try {
            const auto& prec = file.meta().at("precision_policy");
            for (const auto& value : prec.at("fp32_tensors"))
                fp32_names.insert(value.get<std::string>());
            for (const char* req : {"image_mean", "image_std"}) {
                if (!fp32_names.contains(req))
                    return da3_error(lfs::ErrorCode::DataLoss,
                                     std::format("precision policy omits {}", req));
            }
        } catch (const std::exception& error) {
            return lfs::make_error({
                .code = lfs::ErrorCode::DataLoss,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "DA3 depth inference failed",
                .detail = std::format("invalid precision policy: {}", error.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        model.weights_.reserve(validated->size());
        for (const auto& [name, _] : *validated) {
            const DataType target =
                (dtype == DataType::Float32 || fp32_names.contains(name)) ? DataType::Float32
                                                                          : dtype;
            auto tensor = file.load(name, device, target);
            if (!tensor)
                return std::move(tensor.error());
            model.weights_.emplace(name, std::move(*tensor));
        }

        configure_nn_mempool();
        if (dtype == DataType::Float16 && kernels::conv3x3_mma_available()) {
            for (const auto& [name, tensor] : model.weights_) {
                if (tensor.ndim() != 4 || tensor.shape()[2] != 3 || tensor.shape()[3] != 3 ||
                    tensor.shape()[1] % 8 != 0 || tensor.dtype() != DataType::Float16 ||
                    name == "head.resize_layers.3.weight") {
                    continue;
                }
                auto taps = Tensor::empty(
                    shape_of({9, tensor.shape()[0], tensor.shape()[1]}), device, dtype);
                kernels::conv3x3_weight_taps(tensor.data_ptr(), taps.data_ptr(),
                                             static_cast<int>(tensor.shape()[0]),
                                             static_cast<int>(tensor.shape()[1]), taps.stream());
                model.weight_taps_.emplace(name, std::move(taps));
            }
            if (!model.weight_taps_.empty())
                LFS_CUDA_CHECK(cudaStreamSynchronize(model.weight_taps_.begin()->second.stream()));
        }
        return model;
    }

    std::size_t Da3Metric::weights_bytes() const {
        std::size_t bytes = 0;
        for (const auto& [name, tensor] : weights_) {
            (void)name;
            if (tensor.is_valid())
                bytes += tensor.bytes();
        }
        for (const auto& [name, tensor] : weight_taps_) {
            (void)name;
            if (tensor.is_valid())
                bytes += tensor.bytes();
        }
        return bytes;
    }

    const Tensor& Da3Metric::w(std::string_view name) const {
        const auto it = weights_.find(std::string(name));
        LFS_ASSERT_MSG(it != weights_.end(), std::format("DA3 weight {} is not loaded", name));
        return it->second;
    }

    Tensor Da3Metric::ensure_workspace(std::size_t bytes, const Tensor& like) {
        if (bytes == 0)
            return like;
        if (workspace_.is_valid() && workspace_.bytes() >= bytes &&
            workspace_.dtype() == like.dtype() && workspace_.device() == like.device()) {
            workspace_.set_stream(like.stream());
            return workspace_;
        }
        const std::size_t elem = dtype_size(like.dtype());
        const std::size_t count = (bytes + elem - 1) / elem;
        auto* bound = ActivationArena::current();
        ActivationArena::bind(nullptr);
        workspace_ = Tensor::empty(shape_of({count}), like.device(), like.dtype());
        ActivationArena::bind(bound);
        workspace_.set_stream(like.stream());
        return workspace_;
    }

    Tensor Da3Metric::conv1x1(const Tensor& x, std::string_view weight, std::string_view bias,
                              Activation activation) {
        Conv2dParams p;
        p.activation = activation;
        const auto& ww = w(weight);
        const Tensor* bb = bias.empty() ? nullptr : &w(bias);
        const auto bytes = conv2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        return conv2d(x, ww, bb, p, &ws);
    }

    Tensor Da3Metric::conv3x3(const Tensor& x, std::string_view weight, std::string_view bias,
                              Activation activation, int stride) {
        Conv2dParams p;
        p.stride_h = stride;
        p.stride_w = stride;
        p.pad_h = 1;
        p.pad_w = 1;
        p.pad_mode = ConvPadMode::Zeros;
        p.activation = activation;
        const auto& ww = w(weight);
        const Tensor* bb = bias.empty() ? nullptr : &w(bias);
        const Tensor* taps = nullptr;
        if (stride == 1) {
            const auto tap_it = weight_taps_.find(std::string(weight));
            if (tap_it != weight_taps_.end())
                taps = &tap_it->second;
        }
        const auto bytes = taps != nullptr ? 0 : conv2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        return conv2d(x, ww, bb, p, &ws, taps);
    }

    Tensor Da3Metric::conv_transpose(const Tensor& x, std::string_view weight, std::string_view bias,
                                     int stride) {
        Conv2dParams p;
        p.stride_h = stride;
        p.stride_w = stride;
        const auto& ww = w(weight);
        const Tensor* bb = bias.empty() ? nullptr : &w(bias);
        const auto bytes = conv_transpose2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        return conv_transpose2d(x, ww, bb, p, &ws);
    }

    Tensor Da3Metric::gemm_nn(const Tensor& x, std::string_view weight, std::string_view bias,
                              Activation activation) {
        return gemm(x, w(weight), false, true, &w(bias), activation);
    }

    Tensor Da3Metric::transformer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias) {
        if (!config_.fp32_transformer_state)
            return layer_norm(x, weight, bias, config_.norm_eps);
        LFS_ASSERT_MSG(x.ndim() == 3 && x.shape()[2] % 4 == 0 && x.dtype() == DataType::Float32 &&
                           weight.dtype() == DataType::Float32 && bias.dtype() == DataType::Float32,
                       "DA3 FP32 transformer norm shape or dtype mismatch");
        auto output = Tensor::empty(x.shape(), x.device(), x.dtype());
        output.set_stream(x.stream());
        kernels::layer_norm_fp32_welford(
            static_cast<const float*>(x.data_ptr()), static_cast<const float*>(weight.data_ptr()),
            static_cast<const float*>(bias.data_ptr()), static_cast<float*>(output.data_ptr()),
            static_cast<int>(x.shape()[0] * x.shape()[1]), static_cast<int>(x.shape()[2]),
            config_.norm_eps, x.stream());
        return output;
    }

    Tensor Da3Metric::res_conv_unit(const Tensor& x, std::string_view prefix) {
        auto y = relu(x);
        y = conv3x3(y, std::format("{}.conv1.weight", prefix),
                    std::format("{}.conv1.bias", prefix), Activation::Relu);
        y = conv3x3(y, std::format("{}.conv2.weight", prefix),
                    std::format("{}.conv2.bias", prefix), Activation::None);
        return x.add(y);
    }

    void Da3Metric::ensure_block_weights() {
        if (static_cast<int>(block_weights_.size()) == config_.num_blocks)
            return;
        block_weights_.resize(static_cast<std::size_t>(config_.num_blocks));
        for (int i = 0; i < config_.num_blocks; ++i) {
            auto& bw = block_weights_[static_cast<std::size_t>(i)];
            bw.norm1_w = &w(block_name(i, "norm1.weight"));
            bw.norm1_b = &w(block_name(i, "norm1.bias"));
            bw.qkv_w = &w(block_name(i, "attn.qkv.weight"));
            bw.qkv_b = &w(block_name(i, "attn.qkv.bias"));
            bw.proj_w = &w(block_name(i, "attn.proj.weight"));
            bw.proj_b = &w(block_name(i, "attn.proj.bias"));
            bw.ls1_gamma = &w(block_name(i, "ls1.gamma"));
            bw.norm2_w = &w(block_name(i, "norm2.weight"));
            bw.norm2_b = &w(block_name(i, "norm2.bias"));
            bw.fc1_w = &w(block_name(i, "mlp.fc1.weight"));
            bw.fc1_b = &w(block_name(i, "mlp.fc1.bias"));
            bw.fc2_w = &w(block_name(i, "mlp.fc2.weight"));
            bw.fc2_b = &w(block_name(i, "mlp.fc2.bias"));
            bw.ls2_gamma = &w(block_name(i, "ls2.gamma"));
        }
    }

    Tensor Da3Metric::vit_block(const Tensor& x, int index, Tensor* out_slot) {
        ensure_block_weights();
        const auto& bw = block_weights_[static_cast<std::size_t>(index)];
        const std::size_t batch = x.shape()[0];
        const std::size_t seq = x.shape()[1];
        const std::size_t dim = x.shape()[2];
        const int rows = static_cast<int>(batch * seq);
        const int cols = static_cast<int>(dim);
        const cudaStream_t stream = x.stream();

        if (config_.fp32_transformer_state && compute_ == DataType::Float16) {
            auto n1 = Tensor::empty(shape_of({batch * seq, dim}), x.device(), DataType::Float16);
            n1.set_stream(stream);
            kernels::layer_norm_fp32_welford_to_fp16(
                x.ptr<float>(), bw.norm1_w->ptr<float>(), bw.norm1_b->ptr<float>(), n1.data_ptr(),
                rows, cols, config_.norm_eps, stream);
            auto qkv = gemm(n1, *bw.qkv_w, false, true, bw.qkv_b)
                           .reshape(shape_of({batch, seq, 3 * dim}));
            auto split = split_qkv(qkv, config_.num_heads);
            auto attn = merge_heads(attention(split[0], split[1], split[2], nullptr, 0.0f, true))
                            .reshape(shape_of({batch * seq, dim}));
            auto proj = gemm(attn, *bw.proj_w, false, true, bw.proj_b);
            auto y = Tensor::empty(x.shape(), x.device(), DataType::Float32);
            y.set_stream(stream);
            kernels::residual_add_scaled_fp16_to_fp32(
                x.ptr<float>(), proj.data_ptr(), bw.ls1_gamma->ptr<float>(), y.ptr<float>(), rows,
                cols, stream);

            auto n2 = Tensor::empty(shape_of({batch * seq, dim}), y.device(), DataType::Float16);
            n2.set_stream(stream);
            kernels::layer_norm_fp32_welford_to_fp16(
                y.ptr<float>(), bw.norm2_w->ptr<float>(), bw.norm2_b->ptr<float>(), n2.data_ptr(),
                rows, cols, config_.norm_eps, stream);
            auto h = gemm(n2, *bw.fc1_w, false, true, bw.fc1_b, Activation::GeluErf);
            Tensor res;
            if (batch == 1 && (h.shape()[1] % 64) == 0) {
                res = Tensor::empty(shape_of({batch * seq, bw.fc2_w->shape()[0]}), h.device(),
                                    DataType::Float16);
                res.set_stream(stream);
                kernels::gemm_fp16_splitk2(h.data_ptr(), bw.fc2_w->data_ptr(), bw.fc2_b->data_ptr(),
                                           res.data_ptr(), rows,
                                           static_cast<int>(bw.fc2_w->shape()[0]),
                                           static_cast<int>(h.shape()[1]), stream);
            } else {
                res = gemm(h, *bw.fc2_w, false, true, bw.fc2_b);
            }

            Tensor out;
            if (out_slot != nullptr && out_slot->is_valid() && out_slot->dtype() == DataType::Float32 &&
                out_slot->device() == y.device() && out_slot->shape() == y.shape()) {
                out_slot->set_stream(stream);
                out = *out_slot;
            } else {
                out = Tensor::empty(y.shape(), y.device(), DataType::Float32);
                out.set_stream(stream);
            }
            kernels::residual_add_scaled_fp16_to_fp32(
                y.ptr<float>(), res.data_ptr(), bw.ls2_gamma->ptr<float>(), out.ptr<float>(), rows,
                cols, stream);
            return out;
        }

        auto n1 = transformer_norm(x, *bw.norm1_w, *bw.norm1_b);
        auto n1_in = (config_.fp32_transformer_state ? as_compute(std::move(n1), compute_) : n1)
                         .reshape(shape_of({batch * seq, dim}));
        auto qkv = gemm(n1_in, *bw.qkv_w, false, true, bw.qkv_b)
                       .reshape(shape_of({batch, seq, 3 * dim}));
        auto split = split_qkv(qkv, config_.num_heads);
        auto attn = merge_heads(attention(split[0], split[1], split[2], nullptr, 0.0f,
                                          config_.fp32_transformer_state))
                        .reshape(shape_of({batch * seq, dim}));
        Tensor y;
        if (config_.fp32_transformer_state) {
            auto res = gemm(attn, *bw.proj_w, false, true, bw.proj_b)
                           .reshape(x.shape())
                           .to(DataType::Float32)
                           .mul(*bw.ls1_gamma);
            y = x.add(res);
        } else {
            auto x_2d = x.reshape(shape_of({batch * seq, dim}));
            y = gemm(attn, *bw.proj_w, false, true, bw.proj_b, Activation::None, &x_2d,
                     bw.ls1_gamma)
                    .reshape(x.shape());
        }

        auto n2 = transformer_norm(y, *bw.norm2_w, *bw.norm2_b);
        auto n2_in = (config_.fp32_transformer_state ? as_compute(std::move(n2), compute_) : n2)
                         .reshape(shape_of({batch * seq, dim}));
        auto h = gemm(n2_in, *bw.fc1_w, false, true, bw.fc1_b, Activation::GeluErf);
        if (config_.fp32_transformer_state) {
            auto res = gemm(h, *bw.fc2_w, false, true, bw.fc2_b)
                           .reshape(y.shape())
                           .to(DataType::Float32)
                           .mul(*bw.ls2_gamma);
            return y.add(res);
        }
        auto y_2d = y.reshape(shape_of({batch * seq, dim}));
        return gemm(h, *bw.fc2_w, false, true, bw.fc2_b, Activation::None, &y_2d, bw.ls2_gamma)
            .reshape(y.shape());
    }

    Tensor Da3Metric::interpolate_pos_embed(int batch, int token_h, int token_w, DataType dtype,
                                            cudaStream_t stream) {
        (void)batch;
        if (position_cache_.is_valid() && position_cache_h_ == token_h &&
            position_cache_w_ == token_w &&
            position_cache_.dtype() == dtype) {
            position_cache_.set_stream(stream);
            return position_cache_;
        }
        const auto& pos = w("backbone.pos_embed");
        auto cls = pos.slice(1, 0, 1).contiguous();
        auto patches = pos.slice(1, 1, pos.shape()[1]).contiguous();
        const int src = config_.pos_grid;
        auto spatial = patches
                           .reshape(shape_of({1, static_cast<std::size_t>(src),
                                              static_cast<std::size_t>(src),
                                              static_cast<std::size_t>(config_.embed_dim)}))
                           .permute({0, 3, 1, 2})
                           .contiguous();
        spatial.set_stream(stream);
        Tensor resized;
        if (token_h == src && token_w == src) {
            resized = spatial;
        } else {
            resized = Tensor::empty(
                shape_of({1, static_cast<std::size_t>(config_.embed_dim),
                          static_cast<std::size_t>(token_h), static_cast<std::size_t>(token_w)}),
                spatial.device(), spatial.dtype());
            resized.set_stream(stream);
            const float inv_h = static_cast<float>(src) /
                                (static_cast<float>(token_h) + config_.position_offset);
            const float inv_w = static_cast<float>(src) /
                                (static_cast<float>(token_w) + config_.position_offset);
            kernels::resize2d_scaled(spatial.data_ptr(), resized.data_ptr(), 1, config_.embed_dim,
                                     src, src, token_h, token_w, static_cast<int>(ResizeMode::Cubic),
                                     inv_h, inv_w, spatial.dtype(), stream);
        }
        auto flat = resized.permute({0, 2, 3, 1})
                        .contiguous()
                        .reshape(shape_of({1, static_cast<std::size_t>(token_h * token_w),
                                           static_cast<std::size_t>(config_.embed_dim)}));
        auto pe = as_compute(concat_seq_b1(cls, flat), dtype);
        auto* bound = ActivationArena::current();
        ActivationArena::bind(nullptr);
        position_cache_ = pe.clone();
        ActivationArena::bind(bound);
        position_cache_h_ = token_h;
        position_cache_w_ = token_w;
        return position_cache_;
    }

    lfs::Result<Tensor> Da3Metric::encode_global_descriptor(const Tensor& image,
                                                            std::int64_t num_tokens) {
        if (!image.is_valid() || image.ndim() != 4 || image.shape()[0] != 1 || image.shape()[1] != 3)
            return da3_error(lfs::ErrorCode::InvalidArgument, "DA3 image must be [1, 3, H, W]");
        if (image.device() != Device::CUDA)
            return da3_error(lfs::ErrorCode::InvalidArgument, "DA3 image must be on CUDA");
        if (num_tokens <= 0 || num_tokens > 20000)
            return da3_error(lfs::ErrorCode::InvalidArgument, "DA3 num_tokens out of range");

        const int img_h = static_cast<int>(image.shape()[2]);
        const int img_w = static_cast<int>(image.shape()[3]);
        int token_h = 0, token_w = 0;
        token_grid(img_h, img_w, num_tokens, token_h, token_w);
        const int enc_h = token_h * config_.patch_size;
        const int enc_w = token_w * config_.patch_size;

        NvtxRange nvtx("da3/encode_global_descriptor");
        const cudaStream_t fwd_stream = image.stream();
        lfs::core::CUDAStreamGuard stream_guard(fwd_stream);
        if (!weights_stream_set_ || weights_stream_ != fwd_stream) {
            for (auto& [name, tensor] : weights_) {
                (void)name;
                tensor.set_stream(fwd_stream);
            }
            for (auto& [name, tensor] : weight_taps_) {
                (void)name;
                tensor.set_stream(fwd_stream);
            }
            if (workspace_.is_valid())
                workspace_.set_stream(fwd_stream);
            if (position_cache_.is_valid())
                position_cache_.set_stream(fwd_stream);
            for (auto& t : block_hold_)
                if (t.is_valid())
                    t.set_stream(fwd_stream);
            for (auto& t : encoder_hold_)
                if (t.is_valid())
                    t.set_stream(fwd_stream);
            for (auto& t : rn_hold_)
                if (t.is_valid())
                    t.set_stream(fwd_stream);
            weights_stream_ = fwd_stream;
            weights_stream_set_ = true;
        }
        ActivationArenaGuard arena_guard(arena_);
        arena_.begin(fwd_stream);
        struct ArenaCloser {
            ActivationArena& arena;
            bool& trimmed;
            ~ArenaCloser() {
                arena.end();
                if (!trimmed && arena.capacity() > 0) {
                    configure_nn_mempool();
                    trimmed = true;
                }
            }
        } arena_closer{arena_, mempool_trimmed_};

        Tensor img = image.contiguous();
        if (img.dtype() != DataType::Float32)
            img = img.to(DataType::Float32);
        if (img_h != enc_h || img_w != enc_w) {
            const std::size_t ws_bytes = 3ull * static_cast<std::size_t>(img_h) *
                                         static_cast<std::size_t>(enc_w) * sizeof(float);
            Tensor ws = ensure_workspace(ws_bytes, img);
            auto resized = Tensor::empty(
                shape_of({1, 3, static_cast<std::size_t>(enc_h), static_cast<std::size_t>(enc_w)}),
                img.device(), DataType::Float32);
            resized.set_stream(fwd_stream);
            kernels::resize_bilinear_aa(
                static_cast<const float*>(img.data_ptr()),
                static_cast<float*>(resized.data_ptr()),
                static_cast<float*>(ws.data_ptr()), 1, 3, img_h, img_w, enc_h, enc_w, fwd_stream);
            img = std::move(resized);
        }
        auto normalized = Tensor::empty(img.shape(), img.device(), compute_);
        normalized.set_stream(fwd_stream);
        kernels::normalize_rgb(static_cast<const float*>(img.data_ptr()),
                               static_cast<const float*>(w("image_mean").data_ptr()),
                               static_cast<const float*>(w("image_std").data_ptr()),
                               normalized.data_ptr(), enc_h * enc_w, compute_, fwd_stream);

        Conv2dParams patch;
        patch.stride_h = config_.patch_size;
        patch.stride_w = config_.patch_size;
        const auto& pw = w("backbone.patch_embed.proj.weight");
        const auto& pb = w("backbone.patch_embed.proj.bias");
        Tensor pws = ensure_workspace(
            conv2d_workspace_bytes(normalized.shape(), pw.shape(), patch, normalized.dtype()),
            normalized);
        auto conv = conv2d(normalized, pw, &pb, patch, &pws);
        auto tokens = conv.reshape(shape_of({1, static_cast<std::size_t>(config_.embed_dim),
                                             static_cast<std::size_t>(token_h * token_w)}))
                          .permute({0, 2, 1})
                          .contiguous();
        if (config_.fp32_transformer_state && tokens.dtype() != DataType::Float32)
            tokens = tokens.to(DataType::Float32);
        auto cls = config_.fp32_transformer_state ? w("backbone.cls_token")
                                                  : as_compute(w("backbone.cls_token"), compute_);
        Tensor x = concat_seq_b1(cls, tokens);
        auto pe = interpolate_pos_embed(
            1, token_h, token_w,
            config_.fp32_transformer_state ? DataType::Float32 : compute_, fwd_stream);
        x = x.add(pe);

        {
            ActivationArena::bind(nullptr);
            recapture(block_hold_[0], x);
            x = block_hold_[0];
            ActivationArena::bind(&arena_);
            arena_.rewind(0);
        }
        int active_slot = 0;
        for (int i = 0; i < config_.num_blocks; ++i) {
            auto next = vit_block(x, i);
            const int next_slot = 1 - active_slot;
            ActivationArena::bind(nullptr);
            recapture(block_hold_[next_slot], next);
            x = block_hold_[next_slot];
            ActivationArena::bind(&arena_);
            arena_.rewind(0);
            active_slot = next_slot;
        }

        auto normed = transformer_norm(x, w("backbone.norm.weight"), w("backbone.norm.bias"));
        auto cls_vec = normed.slice(1, 0, 1).squeeze(1).to(DataType::Float32);
        auto patch_mean = normed.slice(1, 1, normed.shape()[1]).mean(1).to(DataType::Float32);
        ActivationArena::bind(nullptr);
        Tensor combined = Tensor::cat({cls_vec, patch_mean}, 0).contiguous();
        ActivationArena::bind(&arena_);
        return combined;
    }

    lfs::Result<Da3Outputs> Da3Metric::forward(const Tensor& image,
                                               const Da3ForwardOptions& options) {
        if (!image.is_valid() || image.ndim() != 4 || image.shape()[0] == 0 || image.shape()[1] != 3)
            return da3_error(lfs::ErrorCode::InvalidArgument, "DA3 image must be [B, 3, H, W]");
        if (image.device() != Device::CUDA)
            return da3_error(lfs::ErrorCode::InvalidArgument, "DA3 image must be on CUDA");
        if (!options.batch_intrinsics.empty() &&
            options.batch_intrinsics.size() != image.shape()[0]) {
            return da3_error(lfs::ErrorCode::InvalidArgument,
                             "DA3 batch_intrinsics length must match image batch size");
        }

        const std::size_t batch_sz = image.shape()[0];
        const int batch = static_cast<int>(batch_sz);
        const int img_h = static_cast<int>(image.shape()[2]);
        const int img_w = static_cast<int>(image.shape()[3]);
        int token_h = 0, token_w = 0;
        if (options.exact_enc_h > 0 && options.exact_enc_w > 0) {
            if ((options.exact_enc_h % config_.patch_size) != 0 ||
                (options.exact_enc_w % config_.patch_size) != 0)
                return da3_error(lfs::ErrorCode::InvalidArgument,
                                 "exact encoder size must be divisible by patch_size");
            token_h = options.exact_enc_h / config_.patch_size;
            token_w = options.exact_enc_w / config_.patch_size;
        } else {
            const std::int64_t req_tokens =
                options.num_tokens > 0 ? options.num_tokens : config_.default_tokens;
            if (req_tokens <= 0 || req_tokens > 20000)
                return da3_error(lfs::ErrorCode::InvalidArgument, "DA3 num_tokens out of range");
            token_grid(img_h, img_w, req_tokens, token_h, token_w);
        }
        const int enc_h = token_h * config_.patch_size;
        const int enc_w = token_w * config_.patch_size;

        NvtxRange nvtx_all("da3/forward");
        const cudaStream_t fwd_stream = image.stream();
        lfs::core::CUDAStreamGuard stream_guard(fwd_stream);
        if (!weights_stream_set_ || weights_stream_ != fwd_stream) {
            for (auto& [name, tensor] : weights_) {
                (void)name;
                tensor.set_stream(fwd_stream);
            }
            for (auto& [name, tensor] : weight_taps_) {
                (void)name;
                tensor.set_stream(fwd_stream);
            }
            if (workspace_.is_valid())
                workspace_.set_stream(fwd_stream);
            if (position_cache_.is_valid())
                position_cache_.set_stream(fwd_stream);
            for (auto& t : block_hold_)
                if (t.is_valid())
                    t.set_stream(fwd_stream);
            for (auto& t : encoder_hold_)
                if (t.is_valid())
                    t.set_stream(fwd_stream);
            for (auto& t : rn_hold_)
                if (t.is_valid())
                    t.set_stream(fwd_stream);
            weights_stream_ = fwd_stream;
            weights_stream_set_ = true;
        }
        ActivationArenaGuard arena_guard(arena_);
        arena_.begin(fwd_stream);
        struct ArenaCloser {
            ActivationArena& arena;
            bool& trimmed;
            ~ArenaCloser() {
                arena.end();
                if (!trimmed && arena.capacity() > 0) {
                    configure_nn_mempool();
                    trimmed = true;
                }
            }
        } arena_closer{arena_, mempool_trimmed_};

        // 1. Preprocess: antialiased bilinear resize -> ImageNet normalize.
        Tensor img = image.contiguous();
        if (img.dtype() != DataType::Float32)
            img = img.to(DataType::Float32);
        if (img_h != enc_h || img_w != enc_w) {
            if (config_.image_antialias) {
                const std::size_t ws_bytes = batch_sz * 3ull * static_cast<std::size_t>(img_h) *
                                             static_cast<std::size_t>(enc_w) * sizeof(float);
                Tensor ws = ensure_workspace(ws_bytes, img);
                auto resized = Tensor::empty(
                    shape_of({batch_sz, 3, static_cast<std::size_t>(enc_h), static_cast<std::size_t>(enc_w)}),
                    img.device(), DataType::Float32);
                resized.set_stream(fwd_stream);
                kernels::resize_bilinear_aa(
                    static_cast<const float*>(img.data_ptr()),
                    static_cast<float*>(resized.data_ptr()),
                    static_cast<float*>(ws.data_ptr()), batch, 3, img_h, img_w, enc_h, enc_w,
                    fwd_stream);
                img = std::move(resized);
            } else {
                img = resize2d(img, enc_h, enc_w, ResizeMode::Bilinear, CoordTransform::HalfPixel);
            }
        }
        auto normalized = Tensor::empty(img.shape(), img.device(), compute_);
        normalized.set_stream(fwd_stream);
        kernels::normalize_rgb(static_cast<const float*>(img.data_ptr()),
                               static_cast<const float*>(w("image_mean").data_ptr()),
                               static_cast<const float*>(w("image_std").data_ptr()),
                               normalized.data_ptr(), enc_h * enc_w, compute_, fwd_stream, batch);

        // 2. Patch embedding + CLS + bicubic pos_embed.
        Conv2dParams patch;
        patch.stride_h = config_.patch_size;
        patch.stride_w = config_.patch_size;
        const auto& pw = w("backbone.patch_embed.proj.weight");
        const auto& pb = w("backbone.patch_embed.proj.bias");
        Tensor pws = ensure_workspace(
            conv2d_workspace_bytes(normalized.shape(), pw.shape(), patch, normalized.dtype()),
            normalized);
        auto conv = conv2d(normalized, pw, &pb, patch, &pws);
        const int num_patches = token_h * token_w;
        auto tokens = conv.reshape(shape_of({batch_sz, static_cast<std::size_t>(config_.embed_dim),
                                             static_cast<std::size_t>(num_patches)}))
                          .permute({0, 2, 1})
                          .contiguous();
        const DataType vit_dtype = config_.fp32_transformer_state ? DataType::Float32 : compute_;
        if (tokens.dtype() != vit_dtype)
            tokens = tokens.to(vit_dtype);
        auto cls = vit_dtype == DataType::Float32 ? w("backbone.cls_token")
                                                  : as_compute(w("backbone.cls_token"), compute_);
        auto pe = interpolate_pos_embed(1, token_h, token_w, vit_dtype, fwd_stream);

        // 3. DINOv2 ViT-L 24 blocks, capturing taps [4, 11, 17, 23].
        encoder_hold_.resize(config_.tap_indices.size());
        const auto vit_shape = shape_of({batch_sz, static_cast<std::size_t>(num_patches + 1),
                                         static_cast<std::size_t>(config_.embed_dim)});
        {
            ActivationArena::bind(nullptr);
            for (int slot = 0; slot < 2; ++slot) {
                if (!block_hold_[slot].is_valid() || block_hold_[slot].dtype() != vit_dtype ||
                    block_hold_[slot].device() != device_ || block_hold_[slot].shape() != vit_shape) {
                    block_hold_[slot] = Tensor::empty(vit_shape, device_, vit_dtype);
                }
                block_hold_[slot].set_stream(fwd_stream);
            }
            kernels::concat_cls_add_pe(cls.data_ptr(), tokens.data_ptr(), pe.data_ptr(),
                                       block_hold_[0].data_ptr(), batch, num_patches,
                                       config_.embed_dim, vit_dtype, fwd_stream);
            ActivationArena::bind(&arena_);
            arena_.rewind(0);
        }
        Tensor x = block_hold_[0];
        std::size_t tap_cursor = 0;
        int active_slot = 0;
        for (int i = 0; i < config_.num_blocks; ++i) {
            const int next_slot = 1 - active_slot;
            auto next = vit_block(x, i, &block_hold_[next_slot]);
            const bool keep = tap_cursor < config_.tap_indices.size() &&
                              config_.tap_indices[tap_cursor] == i;
            ActivationArena::bind(nullptr);
            if (next.data_ptr() != block_hold_[next_slot].data_ptr()) {
                recapture(block_hold_[next_slot], next);
            }
            if (keep) {
                recapture(encoder_hold_[tap_cursor], block_hold_[next_slot]);
                ++tap_cursor;
            }
            x = block_hold_[next_slot];
            ActivationArena::bind(&arena_);
            arena_.rewind(0);
            active_slot = next_slot;
        }
        LFS_ASSERT_MSG(tap_cursor == 4, "DA3 encoder tap configuration was not satisfied");

        // 4. Backbone LayerNorm + free global_desc + DPT stage projections & resizers -> layer{1..4}_rn.
        Tensor global_desc_hold;
        {
            NvtxRange nvtx("da3/dpt_stages");
            const auto& ln_w = w("backbone.norm.weight");
            const auto& ln_b = w("backbone.norm.bias");
            for (int s = 0; s < 4; ++s) {
                auto normed = transformer_norm(encoder_hold_[s], ln_w, ln_b);
                if (s == 3 && options.compute_global_desc) {
                    auto cls_f32 = normed.slice(1, 0, 1).squeeze(1).to(DataType::Float32);
                    auto mean_f32 =
                        normed.slice(1, 1, normed.shape()[1]).mean(1).to(DataType::Float32);
                    ActivationArena::bind(nullptr);
                    if (batch == 1) {
                        global_desc_hold = Tensor::cat({cls_f32, mean_f32}, 0).contiguous();
                    } else {
                        global_desc_hold = Tensor::cat({cls_f32.unsqueeze(1), mean_f32.unsqueeze(1)}, 1).contiguous();
                    }
                    ActivationArena::bind(&arena_);
                }
                auto spatial =
                    normed.slice(1, 1, normed.shape()[1])
                        .permute({0, 2, 1})
                        .contiguous()
                        .reshape(shape_of({batch_sz, static_cast<std::size_t>(config_.embed_dim),
                                           static_cast<std::size_t>(token_h),
                                           static_cast<std::size_t>(token_w)}));
                spatial = as_compute(std::move(spatial), compute_);
                auto proj = conv1x1(spatial, std::format("head.projects.{}.weight", s),
                                    std::format("head.projects.{}.bias", s));
                if (s == 0) {
                    proj = conv_transpose(proj, "head.resize_layers.0.weight",
                                          "head.resize_layers.0.bias", 4);
                } else if (s == 1) {
                    proj = conv_transpose(proj, "head.resize_layers.1.weight",
                                          "head.resize_layers.1.bias", 2);
                } else if (s == 3) {
                    proj = conv3x3(proj, "head.resize_layers.3.weight",
                                   "head.resize_layers.3.bias", Activation::None, 2);
                }
                auto rn = conv3x3(proj, std::format("head.scratch.layer{}_rn.weight", s + 1), {});
                ActivationArena::bind(nullptr);
                recapture(rn_hold_[static_cast<std::size_t>(s)], rn);
                ActivationArena::bind(&arena_);
                arena_.rewind(0);
            }
        }

        // 5. DPT top-down refinenet4 -> 3 -> 2 -> 1 -> output_conv1 -> upsample to (enc_h, enc_w).
        Tensor feat;
        {
            NvtxRange nvtx("da3/dpt_fuse");
            // refinenet4 (no residual input)
            Tensor y = res_conv_unit(rn_hold_[3], "head.scratch.refinenet4.resConfUnit2");
            y = resize2d(y, static_cast<int>(rn_hold_[2].shape()[2]),
                         static_cast<int>(rn_hold_[2].shape()[3]), ResizeMode::Bilinear,
                         CoordTransform::AlignCorners);
            y = conv1x1(y, "head.scratch.refinenet4.out_conv.weight",
                        "head.scratch.refinenet4.out_conv.bias");

            // refinenet3
            y = y.add(res_conv_unit(rn_hold_[2], "head.scratch.refinenet3.resConfUnit1"));
            y = res_conv_unit(y, "head.scratch.refinenet3.resConfUnit2");
            y = resize2d(y, static_cast<int>(rn_hold_[1].shape()[2]),
                         static_cast<int>(rn_hold_[1].shape()[3]), ResizeMode::Bilinear,
                         CoordTransform::AlignCorners);
            y = conv1x1(y, "head.scratch.refinenet3.out_conv.weight",
                        "head.scratch.refinenet3.out_conv.bias");

            // refinenet2
            y = y.add(res_conv_unit(rn_hold_[1], "head.scratch.refinenet2.resConfUnit1"));
            y = res_conv_unit(y, "head.scratch.refinenet2.resConfUnit2");
            y = resize2d(y, static_cast<int>(rn_hold_[0].shape()[2]),
                         static_cast<int>(rn_hold_[0].shape()[3]), ResizeMode::Bilinear,
                         CoordTransform::AlignCorners);
            y = conv1x1(y, "head.scratch.refinenet2.out_conv.weight",
                        "head.scratch.refinenet2.out_conv.bias");

            // refinenet1
            y = y.add(res_conv_unit(rn_hold_[0], "head.scratch.refinenet1.resConfUnit1"));
            y = res_conv_unit(y, "head.scratch.refinenet1.resConfUnit2");
            y = resize2d(y, static_cast<int>(y.shape()[2]) * 2,
                         static_cast<int>(y.shape()[3]) * 2, ResizeMode::Bilinear,
                         CoordTransform::AlignCorners);
            y = conv1x1(y, "head.scratch.refinenet1.out_conv.weight",
                        "head.scratch.refinenet1.out_conv.bias");

            feat = conv3x3(y, "head.scratch.output_conv1.weight",
                           "head.scratch.output_conv1.bias");
            feat = resize2d(feat, enc_h, enc_w, ResizeMode::Bilinear, CoordTransform::AlignCorners);
        }

        // 6. Depth head + Sky head + Postprocess (heap-allocated outputs outside arena).
        Tensor depth_out;
        Tensor sky_out;
        Tensor mask_out;
        Tensor normal_out;
        float metric_scale = 1.0f;
        {
            NvtxRange nvtx("da3/heads");
            auto d_mid = conv3x3(feat, "head.scratch.output_conv2.0.weight",
                                 "head.scratch.output_conv2.0.bias", Activation::Relu);
            auto d_logits = conv1x1(d_mid.to(DataType::Float32),
                                    "head.scratch.output_conv2.2.weight",
                                    "head.scratch.output_conv2.2.bias");
            auto d_enc = d_logits.exp();
            if (enc_h != img_h || enc_w != img_w) {
                d_enc = resize2d(d_enc, img_h, img_w, ResizeMode::Bilinear,
                                 CoordTransform::HalfPixel);
            }
            const auto item_intrinsics = [&](const int b) -> Da3Intrinsics {
                if (!options.batch_intrinsics.empty())
                    return options.batch_intrinsics[static_cast<std::size_t>(b)];
                return options.intrinsics;
            };
            const auto intrinsics_equal = [](const Da3Intrinsics& a, const Da3Intrinsics& b) {
                return a.fx == b.fx && a.fy == b.fy && a.cx == b.cx && a.cy == b.cy;
            };
            bool uniform_intrinsics = true;
            const Da3Intrinsics k0 = item_intrinsics(0);
            for (int b = 1; b < batch; ++b) {
                if (!intrinsics_equal(item_intrinsics(b), k0)) {
                    uniform_intrinsics = false;
                    break;
                }
            }

            if (uniform_intrinsics) {
                if (k0.valid()) {
                    const double sx = static_cast<double>(enc_w) / static_cast<double>(img_w);
                    const double sy = static_cast<double>(enc_h) / static_cast<double>(img_h);
                    const double f_proc =
                        0.5 * (static_cast<double>(k0.fx) * sx + static_cast<double>(k0.fy) * sy);
                    metric_scale = static_cast<float>(f_proc / static_cast<double>(config_.canonical_focal));
                    d_enc = d_enc.mul(metric_scale);
                }
            } else {
                const double sx = static_cast<double>(enc_w) / static_cast<double>(img_w);
                const double sy = static_cast<double>(enc_h) / static_cast<double>(img_h);
                std::vector<float> scales(batch_sz, 1.0f);
                bool any_scaled = false;
                for (int b = 0; b < batch; ++b) {
                    const auto kb = item_intrinsics(b);
                    if (kb.valid()) {
                        const double f_proc =
                            0.5 * (static_cast<double>(kb.fx) * sx + static_cast<double>(kb.fy) * sy);
                        scales[static_cast<std::size_t>(b)] =
                            static_cast<float>(f_proc / static_cast<double>(config_.canonical_focal));
                        any_scaled = true;
                    }
                }
                metric_scale = scales[0];
                if (any_scaled) {
                    d_enc = d_enc.contiguous();
                    auto d_scales = Tensor::empty(shape_of({batch_sz}), device_, DataType::Float32);
                    d_scales.set_stream(fwd_stream);
                    LFS_CUDA_CHECK(cudaMemcpyAsync(d_scales.data_ptr(), scales.data(),
                                                   scales.size() * sizeof(float),
                                                   cudaMemcpyHostToDevice, fwd_stream));
                    kernels::scale_batch_slices_f32(d_enc.ptr<float>(), d_scales.ptr<float>(),
                                                    batch, img_h * img_w, fwd_stream);
                }
            }

            Tensor s_enc;
            if (config_.use_sky_head) {
                auto s_mid = conv3x3(feat, "head.scratch.sky_output_conv2.0.weight",
                                     "head.scratch.sky_output_conv2.0.bias", Activation::Relu);
                auto s_logits = conv1x1(s_mid.to(DataType::Float32),
                                        "head.scratch.sky_output_conv2.2.weight",
                                        "head.scratch.sky_output_conv2.2.bias");
                s_enc = relu(s_logits);
                if (enc_h != img_h || enc_w != img_w) {
                    s_enc = resize2d(s_enc, img_h, img_w, ResizeMode::Bilinear,
                                     CoordTransform::HalfPixel);
                }
            }

            ActivationArena::bind(nullptr);
            depth_out = d_enc.squeeze(1).contiguous().clone();
            if (s_enc.is_valid()) {
                sky_out = s_enc.squeeze(1).contiguous().clone();
                // Non-sky mask in [0, 1]: 1.0 when sky <= threshold - 0.05 (keeps indoor scenes at 1.0),
                // smoothly transitioning to 0.0 at sky >= threshold + 0.05.
                const float hi = config_.sky_threshold + 0.05f;
                const float inv_width = 1.0f / 0.10f;
                mask_out = sky_out.mul(-inv_width).add(hi * inv_width).clamp(0.0f, 1.0f).contiguous();
            } else {
                mask_out = Tensor::ones(depth_out.shape(), Device::CUDA, DataType::Float32);
                mask_out.set_stream(fwd_stream);
            }

            if (options.compute_normal) {
                const float default_f =
                    0.85f * std::hypot(static_cast<float>(img_w), static_cast<float>(img_h));
                if (uniform_intrinsics) {
                    const float fx = k0.valid() ? k0.fx : default_f;
                    const float fy = k0.valid() ? k0.fy : default_f;
                    const float cx = (k0.valid() && k0.cx > 0.0f) ? k0.cx : 0.5f * static_cast<float>(img_w);
                    const float cy = (k0.valid() && k0.cy > 0.0f) ? k0.cy : 0.5f * static_cast<float>(img_h);
                    normal_out = depth_to_normal(depth_out, &mask_out, fx, fy, cx, cy,
                                                 options.normal_edge_rel_thresh);
                } else {
                    normal_out = Tensor::empty(
                        shape_of({batch_sz, static_cast<std::size_t>(img_h),
                                  static_cast<std::size_t>(img_w), 3}),
                        device_, DataType::Float32);
                    normal_out.set_stream(fwd_stream);
                    const std::size_t plane = static_cast<std::size_t>(img_h) * static_cast<std::size_t>(img_w);
                    for (int b = 0; b < batch; ++b) {
                        const auto kb = item_intrinsics(b);
                        const float fx = kb.valid() ? kb.fx : default_f;
                        const float fy = kb.valid() ? kb.fy : default_f;
                        const float cx = (kb.valid() && kb.cx > 0.0f) ? kb.cx : 0.5f * static_cast<float>(img_w);
                        const float cy = (kb.valid() && kb.cy > 0.0f) ? kb.cy : 0.5f * static_cast<float>(img_h);
                        kernels::depth_to_normal(
                            depth_out.ptr<float>() + static_cast<std::size_t>(b) * plane,
                            mask_out.ptr<float>() + static_cast<std::size_t>(b) * plane,
                            normal_out.ptr<float>() + static_cast<std::size_t>(b) * plane * 3,
                            img_h, img_w, fx, fy, cx, cy, options.normal_edge_rel_thresh,
                            fwd_stream, 1);
                    }
                }
            }
            if (options.suppress_depth_edges)
                mask_out = suppress_depth_edges(depth_out, mask_out, 0.06f, 0.12f);
            ActivationArena::bind(&arena_);
        }

        return Da3Outputs{
            .depth = std::move(depth_out),
            .mask = std::move(mask_out),
            .sky = std::move(sky_out),
            .normal = std::move(normal_out),
            .global_desc = std::move(global_desc_hold),
            .canonical_to_metric_scale = metric_scale,
            .enc_h = enc_h,
            .enc_w = enc_w,
        };
    }

    Da3Metric::~Da3Metric() {
        // Detach caller-owned CUDA streams before member destructors invoke cudaFreeAsync
        // so destroying a model after destroying its caller stream never dereferences a stale handle.
        for (auto& [name, tensor] : weights_) {
            (void)name;
            if (tensor.is_valid())
                tensor.set_stream(nullptr);
        }
        for (auto& [name, tensor] : weight_taps_) {
            (void)name;
            if (tensor.is_valid())
                tensor.set_stream(nullptr);
        }
        if (workspace_.is_valid())
            workspace_.set_stream(nullptr);
        if (position_cache_.is_valid())
            position_cache_.set_stream(nullptr);
        for (auto& t : block_hold_)
            if (t.is_valid())
                t.set_stream(nullptr);
        for (auto& t : encoder_hold_)
            if (t.is_valid())
                t.set_stream(nullptr);
        for (auto& t : rn_hold_)
            if (t.is_valid())
                t.set_stream(nullptr);
    }

} // namespace lfs::core::nn::models
