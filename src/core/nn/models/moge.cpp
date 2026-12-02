/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/nn/models/moge.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/source_site.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/tensor_impl.hpp"
#include "nn_kernels.hpp"
#include "nn_nvtx.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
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

        // Tensor::cat's middle-dim CUDA path always launches a float kernel, so
        // fp16 concatenations overrun the output. For N=1 the two layouts we
        // need (sequence and NCHW-channel) are contiguous, so a pair of
        // device copies is enough and dtype-correct.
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

        Tensor concat_contiguous(const Tensor& a, const Tensor& b, const int dim) {
            LFS_ASSERT_MSG(a.is_valid() && b.is_valid(), "concat requires valid tensors");
            LFS_ASSERT_MSG(a.dtype() == b.dtype() && a.device() == b.device(),
                           "concat dtype/device mismatch");
            LFS_ASSERT_MSG(a.ndim() == b.ndim() && a.ndim() >= 2, "concat rank mismatch");
            LFS_ASSERT_MSG(dim == 1 && a.shape()[0] == 1 && b.shape()[0] == 1,
                           "MoGe contiguous concat currently requires B=1 and dim=1");
            std::vector<std::size_t> out_dims;
            out_dims.reserve(a.ndim());
            for (std::size_t i = 0; i < a.ndim(); ++i) {
                if (static_cast<int>(i) == dim)
                    out_dims.push_back(a.shape()[i] + b.shape()[i]);
                else {
                    LFS_ASSERT_MSG(a.shape()[i] == b.shape()[i], "concat shape mismatch");
                    out_dims.push_back(a.shape()[i]);
                }
            }
            auto a_c = a.contiguous();
            auto b_c = b.contiguous();
            auto out = Tensor::empty(TensorShape(out_dims), a_c.device(), a_c.dtype());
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
            return std::format("encoder.backbone.blocks.{}.{}", block, suffix);
        }

        std::string linear_name(const int block, const std::string_view which) {
            if (which == "qkv")
                return block_name(block, "attn.qkv.weight");
            if (which == "proj")
                return block_name(block, "attn.proj.weight");
            if (which == "1")
                return block_name(block, "mlp.fc1.weight");
            return block_name(block, "mlp.fc2.weight");
        }

        lfs::Error moge_error(const lfs::ErrorCode code, std::string detail) {
            return lfs::make_error({
                .code = code,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "MoGe inference failed",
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

        Tensor l2_normalize_last(const Tensor& x, const float eps) {
            auto nrm = x.square().sum(-1, true).sqrt().clamp(eps, 1e30f);
            return x.div(nrm);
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

        void require_string_array(const nlohmann::json& value,
                                  const std::array<std::string_view, 4>& expected,
                                  const char* name) {
            if (!value.is_array() || value.size() != expected.size())
                throw std::invalid_argument(std::format("{} has the wrong length", name));
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (value.at(i).get<std::string>() != expected[i])
                    throw std::invalid_argument(std::format("{} has an unsupported entry", name));
        }

        lfs::Result<MogeConfig> read_config(const WeightFile& file) {
            const auto& meta = file.meta();
            if (!meta.contains("architecture_schema"))
                return moge_error(lfs::ErrorCode::Unsupported,
                                  "unsupported MoGe archive: architecture_schema is required");
            try {
                MogeConfig config;
                config.architecture_schema = meta.at("architecture_schema").get<int>();
                config.architecture = meta.at("architecture").get<std::string>();
                if (config.architecture_schema != 1 || config.architecture != "moge3")
                    throw std::invalid_argument("unsupported architecture schema");
                const auto& encoder = meta.at("encoder");
                config.patch_size = encoder.at("patch_size").get<int>();
                config.embed_dim = encoder.at("embed_dim").get<int>();
                config.num_blocks = encoder.at("num_blocks").get<int>();
                config.num_heads = encoder.at("num_heads").get<int>();
                config.head_dim = encoder.at("head_dim").get<int>();
                config.mlp_hidden_dim = encoder.at("mlp_hidden_dim").get<int>();
                config.tap_indices = int_vector(encoder.at("tap_indices"), "encoder.tap_indices");
                config.num_register_tokens = encoder.at("num_register_tokens").get<int>();
                config.pos_grid = encoder.at("pos_grid").get<int>();
                config.norm_eps = encoder.at("norm_eps").get<float>();
                config.position_offset = encoder.at("position_offset").get<float>();
                config.position_antialias = encoder.at("position_antialias").get<bool>();
                if (encoder.at("mlp_kind").get<std::string>() != "gelu_erf")
                    throw std::invalid_argument("only gelu_erf MLPs are supported");
                const auto& preprocess = meta.at("preprocess");
                config.image_antialias = preprocess.at("image_antialias").get<bool>();
                config.round_tokens_to_even =
                    preprocess.at("token_rounding").get<std::string>() == "round_even";
                if (!config.round_tokens_to_even ||
                    preprocess.at("image_resize").get<std::string>() != "bilinear_half_pixel" ||
                    preprocess.at("rgb_range") != nlohmann::json::array({0.0, 1.0}))
                    throw std::invalid_argument("unsupported preprocessing policy");
                const auto& neck = meta.at("neck");
                config.neck_widths = int_array<5>(neck.at("widths"), "neck.widths");
                config.neck_input_widths =
                    int_array<5>(neck.at("input_widths"), "neck.input_widths");
                config.neck_residual_counts =
                    int_array<5>(neck.at("residual_counts"), "neck.residual_counts");
                require_string_array(neck.at("resamplers"),
                                     {"conv_transpose", "conv_transpose", "conv_transpose",
                                      "bilinear"},
                                     "neck.resamplers");
                if (neck.at("padding").get<std::string>() != "replicate" ||
                    neck.at("activation").get<std::string>() != "relu")
                    throw std::invalid_argument("unsupported neck policy");
                const auto& heads = meta.at("heads");
                if (int_array<5>(heads.at("widths"), "heads.widths") != config.neck_widths ||
                    int_array<5>(heads.at("input_widths"), "heads.input_widths") !=
                        config.neck_widths)
                    throw std::invalid_argument("head widths must match neck widths");
                config.head_residual_counts =
                    int_array<5>(heads.at("residual_counts"), "heads.residual_counts");
                config.head_output_channels =
                    int_array<3>(heads.at("output_channels"), "heads.output_channels");
                config.fp32_output_projection = {
                    heads.at("fp32_output_projection").at(0).get<bool>(),
                    heads.at("fp32_output_projection").at(1).get<bool>(),
                    heads.at("fp32_output_projection").at(2).get<bool>()};
                config.output_norm_eps = heads.at("normal_eps").get<float>();
                require_string_array(heads.at("resamplers"),
                                     {"conv_transpose", "conv_transpose", "conv_transpose",
                                      "bilinear"},
                                     "heads.resamplers");
                config.default_tokens =
                    meta.at("inference_defaults").at("num_tokens").get<int>();
                const auto& precision = meta.at("precision_policy");
                const std::string transformer_state =
                    precision.at("transformer_state").get<std::string>();
                const std::string decoder_accumulation =
                    precision.at("decoder_accumulation").get<std::string>();
                if (transformer_state != "float32" && transformer_state != "learned_compute")
                    throw std::invalid_argument("unsupported transformer precision policy");
                if (decoder_accumulation != "float32" &&
                    decoder_accumulation != "learned_compute")
                    throw std::invalid_argument("unsupported decoder precision policy");
                config.fp32_transformer_state = transformer_state == "float32";
                config.fp32_decoder_accumulation = decoder_accumulation == "float32";

                const bool finite = std::isfinite(config.norm_eps) && config.norm_eps > 0.0f &&
                                    std::isfinite(config.output_norm_eps) &&
                                    config.output_norm_eps > 0.0f &&
                                    std::isfinite(config.position_offset) &&
                                    config.position_offset >= 0.0f && config.position_offset < 1.0f;
                if (!finite || config.patch_size != 14 || config.num_register_tokens != 0 ||
                    config.pos_grid != 37 || config.embed_dim <= 0 || config.embed_dim > 2048 ||
                    config.num_blocks <= 0 || config.num_blocks > 40 || config.num_heads <= 0 ||
                    config.head_dim != 64 ||
                    config.num_heads * config.head_dim != config.embed_dim ||
                    config.mlp_hidden_dim != 4 * config.embed_dim ||
                    config.default_tokens <= 0 || config.default_tokens > 20000 ||
                    config.tap_indices.back() >= config.num_blocks ||
                    !std::is_sorted(config.tap_indices.begin(), config.tap_indices.end()) ||
                    std::adjacent_find(config.tap_indices.begin(), config.tap_indices.end()) !=
                        config.tap_indices.end() ||
                    config.neck_input_widths[0] != config.embed_dim + 2 ||
                    config.neck_widths[0] != config.embed_dim ||
                    config.head_output_channels != std::array<int, 3>{3, 3, 1})
                    throw std::invalid_argument("invalid or unsupported MoGe configuration");
                for (std::size_t i = 0; i < 5; ++i) {
                    if (config.neck_widths[i] <= 0 || config.neck_input_widths[i] <= 0 ||
                        config.neck_residual_counts[i] < 0 ||
                        config.head_residual_counts[i] < 0)
                        throw std::invalid_argument("invalid decoder dimensions");
                }
                if (config.position_antialias)
                    throw std::invalid_argument("antialiased position interpolation is unsupported");
                return config;
            } catch (const std::exception& error) {
                return lfs::make_error({
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::Core,
                    .user_message = "MoGe inference failed",
                    .detail = std::format("invalid MoGe archive config: {}", error.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }

        void expect(ExpectedShapes& expected, std::string name,
                    std::initializer_list<std::size_t> shape) {
            const auto [_, inserted] = expected.emplace(std::move(name), shape);
            LFS_ASSERT_MSG(inserted, "duplicate expected MoGe tensor");
        }

        void expect_conv_stack(ExpectedShapes& expected, const std::string_view prefix,
                               const std::array<int, 5>& input_widths,
                               const std::array<int, 5>& widths,
                               const std::array<int, 5>& residual_counts,
                               const int output_channels) {
            for (int level = 0; level < 5; ++level) {
                const auto base = std::format("{}.input_blocks.{}", prefix, level);
                expect(expected, base + ".weight",
                       {static_cast<std::size_t>(widths[level]),
                        static_cast<std::size_t>(input_widths[level]), 1, 1});
                expect(expected, base + ".bias", {static_cast<std::size_t>(widths[level])});
                for (int block = 0; block < residual_counts[level]; ++block) {
                    const auto res = std::format("{}.res_blocks.{}.{}.layers", prefix, level, block);
                    expect(expected, res + ".2.weight",
                           {static_cast<std::size_t>(widths[level]),
                            static_cast<std::size_t>(widths[level]), 3, 3});
                    expect(expected, res + ".2.bias", {static_cast<std::size_t>(widths[level])});
                    expect(expected, res + ".5.weight",
                           {static_cast<std::size_t>(widths[level]),
                            static_cast<std::size_t>(widths[level]), 3, 3});
                    expect(expected, res + ".5.bias", {static_cast<std::size_t>(widths[level])});
                }
                if (level < 3) {
                    const auto resampler = std::format("{}.resamplers.{}", prefix, level);
                    expect(expected, resampler + ".0.weight",
                           {static_cast<std::size_t>(widths[level]),
                            static_cast<std::size_t>(widths[level + 1]), 2, 2});
                    expect(expected, resampler + ".0.bias",
                           {static_cast<std::size_t>(widths[level + 1])});
                    expect(expected, resampler + ".1.weight",
                           {static_cast<std::size_t>(widths[level + 1]),
                            static_cast<std::size_t>(widths[level + 1]), 3, 3});
                    expect(expected, resampler + ".1.bias",
                           {static_cast<std::size_t>(widths[level + 1])});
                } else if (level == 3) {
                    const auto resampler = std::format("{}.resamplers.3.1", prefix);
                    expect(expected, resampler + ".weight",
                           {static_cast<std::size_t>(widths[4]),
                            static_cast<std::size_t>(widths[3]), 3, 3});
                    expect(expected, resampler + ".bias", {static_cast<std::size_t>(widths[4])});
                }
            }
            if (output_channels > 0) {
                expect(expected, std::format("{}.output_blocks.4.weight", prefix),
                       {static_cast<std::size_t>(output_channels),
                        static_cast<std::size_t>(widths[4]), 1, 1});
                expect(expected, std::format("{}.output_blocks.4.bias", prefix),
                       {static_cast<std::size_t>(output_channels)});
            }
        }

        void expect_sparse_block(ExpectedShapes& expected, const std::string& prefix,
                                 const int channels) {
            expect(expected, prefix + ".norm1.weight", {static_cast<std::size_t>(channels)});
            expect(expected, prefix + ".norm1.bias", {static_cast<std::size_t>(channels)});
            for (const char* conv : {"conv1", "conv2"}) {
                expect(expected, std::format("{}.{}.weight", prefix, conv),
                       {static_cast<std::size_t>(channels), 3, 3, 3,
                        static_cast<std::size_t>(channels)});
                expect(expected, std::format("{}.{}.bias", prefix, conv),
                       {static_cast<std::size_t>(channels)});
            }
        }

        void expect_linear(ExpectedShapes& expected, const std::string& prefix, const int out,
                           const int in) {
            expect(expected, prefix + ".weight",
                   {static_cast<std::size_t>(out), static_cast<std::size_t>(in)});
            expect(expected, prefix + ".bias", {static_cast<std::size_t>(out)});
        }

        void expect_refiner(ExpectedShapes& expected, const nlohmann::json& refiner) {
            if (!refiner.is_object() || !refiner.value("enabled", false))
                throw std::invalid_argument("MoGe-3 archive is missing enabled refiner config");
            const auto channels = int_vector(refiner.at("channels"), "refiner.channels");
            const auto down_counts =
                int_vector(refiner.at("down_counts"), "refiner.down_counts");
            const auto up_counts = int_vector(refiner.at("up_counts"), "refiner.up_counts");
            const auto factors =
                int_vector(refiner.at("down_factors"), "refiner.down_factors");
            if (channels.size() < 2 || channels.size() != down_counts.size() ||
                up_counts.size() + 1 != channels.size() ||
                factors.size() + 1 != channels.size())
                throw std::invalid_argument("invalid refiner level counts");
            const int in_channels = refiner.at("input_channels").get<int>();
            const int out_channels = refiner.at("output_channels").get<int>();
            const int encoder_channels = refiner.at("encoder_channels").get<int>();
            const int bottleneck_count = refiner.at("bottleneck_count").get<int>();
            const int encoder_downsample = refiner.at("encoder_downsample").get<int>();
            const int product = std::accumulate(factors.begin(), factors.end(), 1,
                                                std::multiplies<>());
            if (in_channels <= 0 || out_channels <= 0 || encoder_channels <= 0 ||
                bottleneck_count < 0 || encoder_downsample != product)
                throw std::invalid_argument("invalid refiner dimensions");
            for (const int value : channels)
                if (value <= 0 || value > 2048)
                    throw std::invalid_argument("invalid refiner channel width");
            for (const int value : factors)
                if (value <= 1)
                    throw std::invalid_argument("invalid refiner downsample factor");

            expect_linear(expected, "refiner.input_proj", channels[0], in_channels);
            expect_linear(expected, "refiner.encoder_fuse", channels.back(), encoder_channels);
            expect_linear(expected, "refiner.fuse_proj.0", channels.back(), 2 * channels.back());
            expect_linear(expected, "refiner.fuse_proj.2", channels.back(), channels.back());
            for (std::size_t level = 0; level < channels.size(); ++level) {
                for (int block = 0; block < down_counts[level]; ++block)
                    expect_sparse_block(
                        expected,
                        std::format("refiner.down_stages.{}.{}", level, block), channels[level]);
                if (level + 1 < channels.size())
                    expect_linear(expected,
                                  std::format("refiner.downsample_blocks.{}.linear", level),
                                  channels[level + 1], channels[level]);
            }
            for (int block = 0; block < bottleneck_count; ++block)
                expect_sparse_block(expected,
                                    std::format("refiner.bottleneck_stage.{}", block),
                                    channels.back());
            for (std::size_t stage = 0; stage < up_counts.size(); ++stage) {
                const std::size_t source = channels.size() - 1 - stage;
                const std::size_t target = source - 1;
                expect_linear(expected,
                              std::format("refiner.upsample_blocks.{}.linear", stage),
                              channels[target], channels[source]);
                for (int block = 0; block < up_counts[stage]; ++block)
                    expect_sparse_block(
                        expected,
                        std::format("refiner.up_stages.{}.{}", stage, block), channels[target]);
            }
            expect_linear(expected, "refiner.out_proj", out_channels, channels[0]);
        }

        ExpectedShapes expected_shapes(const MogeConfig& config, const nlohmann::json& meta) {
            ExpectedShapes expected;
            const std::size_t dim = static_cast<std::size_t>(config.embed_dim);
            const std::size_t mlp = static_cast<std::size_t>(config.mlp_hidden_dim);
            expect(expected, "encoder.image_mean", {1, 3, 1, 1});
            expect(expected, "encoder.image_std", {1, 3, 1, 1});
            expect(expected, "encoder.backbone.cls_token", {1, 1, dim});
            expect(expected, "encoder.backbone.patch_embed.proj.weight",
                   {dim, 3, static_cast<std::size_t>(config.patch_size),
                    static_cast<std::size_t>(config.patch_size)});
            expect(expected, "encoder.backbone.patch_embed.proj.bias", {dim});
            expect(expected, "encoder.backbone.pos_embed",
                   {1, static_cast<std::size_t>(config.pos_grid * config.pos_grid + 1), dim});
            for (int block = 0; block < config.num_blocks; ++block) {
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
            expect(expected, "encoder.backbone.norm.weight", {dim});
            expect(expected, "encoder.backbone.norm.bias", {dim});
            for (std::size_t tap = 0; tap < config.tap_indices.size(); ++tap) {
                expect(expected, std::format("encoder.output_projections.{}.weight", tap),
                       {static_cast<std::size_t>(config.neck_widths[0]), dim, 1, 1});
                expect(expected, std::format("encoder.output_projections.{}.bias", tap),
                       {static_cast<std::size_t>(config.neck_widths[0])});
            }
            expect_conv_stack(expected, "neck", config.neck_input_widths, config.neck_widths,
                              config.neck_residual_counts, 0);
            expect_conv_stack(expected, "points_head", config.neck_widths, config.neck_widths,
                              config.head_residual_counts, config.head_output_channels[0]);
            expect_conv_stack(expected, "normal_head", config.neck_widths, config.neck_widths,
                              config.head_residual_counts, config.head_output_channels[1]);
            expect_conv_stack(expected, "mask_head", config.neck_widths, config.neck_widths,
                              config.head_residual_counts, config.head_output_channels[2]);
            expect_linear(expected, "scale_head.0", config.embed_dim, config.embed_dim);
            expect_linear(expected, "scale_head.2", config.embed_dim, config.embed_dim);
            expect_linear(expected, "scale_head.4", 1, config.embed_dim);
            if (meta.at("refiner").value("enabled", false))
                expect_refiner(expected, meta.at("refiner"));
            return expected;
        }

        lfs::Result<ExpectedShapes> validate_archive(const WeightFile& file,
                                                     const MogeConfig& config) {
            try {
                auto expected = expected_shapes(config, file.meta());
                const auto names = file.names();
                if (names.size() != expected.size())
                    throw std::invalid_argument(std::format(
                        "archive has {} tensors but configuration requires {}", names.size(),
                        expected.size()));
                for (const auto& name : names) {
                    const auto found = expected.find(name);
                    if (found == expected.end())
                        throw std::invalid_argument(std::format("unexpected tensor {}", name));
                    const auto* info = file.info(name);
                    LFS_ASSERT_MSG(info != nullptr, "WeightFile name has no TensorInfo");
                    if (info->shape.rank() != found->second.size())
                        throw std::invalid_argument(std::format("tensor {} has the wrong rank", name));
                    for (std::size_t axis = 0; axis < found->second.size(); ++axis)
                        if (info->shape[axis] != found->second[axis])
                            throw std::invalid_argument(std::format(
                                "tensor {} shape differs at axis {}", name, axis));
                    if (info->dtype != DataType::Float16 && info->dtype != DataType::Float32)
                        throw std::invalid_argument(std::format(
                            "tensor {} must use float16 or float32 storage", name));
                }
                return expected;
            } catch (const std::exception& error) {
                return lfs::make_error({
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::Core,
                    .user_message = "MoGe inference failed",
                    .detail = std::format("MoGe archive validation failed: {}", error.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }

    } // namespace

    void Moge::token_grid(int image_h, int image_w, std::int64_t num_tokens, int& token_h,
                          int& token_w) {
        const float aspect = static_cast<float>(image_w) / static_cast<float>(std::max(image_h, 1));
        const double nt = static_cast<double>(std::max<std::int64_t>(num_tokens, 1));
        token_h = static_cast<int>(std::round(std::sqrt(nt / static_cast<double>(aspect))));
        token_w = static_cast<int>(std::round(std::sqrt(nt * static_cast<double>(aspect))));
        token_h = std::max(token_h, 1);
        token_w = std::max(token_w, 1);
    }

    lfs::Result<Moge> Moge::load(const std::filesystem::path& weights, Device device,
                                 std::optional<DataType> compute) {
        auto file = WeightFile::open(weights);
        if (!file) {
            return std::move(file.error());
        }
        return load(*file, device, compute);
    }

    lfs::Result<Moge> Moge::load(const WeightFile& file, Device device,
                                 std::optional<DataType> compute) {
        if (device != Device::CUDA) {
            return moge_error(lfs::ErrorCode::InvalidArgument,
                              "MoGe-3 requires a CUDA device");
        }
        auto parsed_config = read_config(file);
        if (!parsed_config)
            return std::move(parsed_config.error());
        auto validated = validate_archive(file, *parsed_config);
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
        if (dtype != DataType::Float16 && dtype != DataType::Float32) {
            return moge_error(lfs::ErrorCode::InvalidArgument,
                              "MoGe-3 compute dtype must be float16 or float32");
        }
        Moge model;
        model.config_ = std::move(*parsed_config);
        model.device_ = device;
        model.compute_ = dtype;
        std::unordered_set<std::string> fp32_names;
        {
            try {
                const auto& precision = file.meta().at("precision_policy");
                if (precision.at("learned_compute").get<std::string>() != "float16_fp32_accumulate")
                    return moge_error(lfs::ErrorCode::Unsupported,
                                      "unsupported semantic archive precision policy");
                for (const auto& value : precision.at("fp32_tensors"))
                    fp32_names.insert(value.get<std::string>());
                for (const char* required : {"encoder.image_mean", "encoder.image_std"})
                    if (!fp32_names.contains(required))
                        return moge_error(lfs::ErrorCode::DataLoss,
                                          std::format("precision policy omits {}", required));
                if (model.config_.fp32_transformer_state &&
                    !fp32_names.contains("encoder.backbone.pos_embed"))
                    return moge_error(lfs::ErrorCode::DataLoss,
                                      "precision policy omits encoder.backbone.pos_embed");
                for (const auto& name : fp32_names)
                    if (!validated->contains(name))
                        return moge_error(lfs::ErrorCode::DataLoss,
                                          std::format("precision policy names unknown tensor {}", name));
            } catch (const std::exception& error) {
                return lfs::make_error({
                    .code = lfs::ErrorCode::DataLoss,
                    .domain = lfs::ErrorDomain::Core,
                    .user_message = "MoGe inference failed",
                    .detail = std::format("invalid precision policy: {}", error.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }
        model.weights_.reserve(validated->size());
        for (const auto& [name, _] : *validated) {
            const DataType target =
                dtype == DataType::Float32 || fp32_names.contains(name) ? DataType::Float32 : dtype;
            auto tensor = file.load(name, device, target);
            if (!tensor)
                return std::move(tensor.error());
            model.weights_.emplace(name, std::move(*tensor));
        }
        configure_nn_mempool();
        if (dtype == DataType::Float16 && kernels::conv3x3_mma_available()) {
            for (const auto& [name, tensor] : model.weights_) {
                if (tensor.ndim() != 4 || tensor.shape()[2] != 3 || tensor.shape()[3] != 3 ||
                    tensor.shape()[1] % 8 != 0 || tensor.dtype() != DataType::Float16) {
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

    std::size_t Moge::weights_bytes() const {
        std::size_t bytes = 0;
        for (const auto& [name, tensor] : weights_) {
            (void)name;
            if (tensor.is_valid()) {
                bytes += tensor.bytes();
            }
        }
        return bytes;
    }

    const Tensor& Moge::w(std::string_view name) const {
        const auto it = weights_.find(std::string(name));
        LFS_ASSERT_MSG(it != weights_.end(),
                       std::format("MoGe-3 weight {} is not loaded", name));
        return it->second;
    }

    Tensor Moge::ensure_workspace(std::size_t bytes, const Tensor& like) {
        if (bytes == 0) {
            return like;
        }
        if (workspace_.is_valid() && workspace_.bytes() >= bytes &&
            workspace_.dtype() == like.dtype() && workspace_.device() == like.device()) {
            workspace_.set_stream(like.stream());
            return workspace_;
        }
        const std::size_t elem = dtype_size(like.dtype());
        LFS_ASSERT_MSG(elem > 0 && bytes <= std::numeric_limits<std::size_t>::max() - (elem - 1),
                       "MoGe workspace size overflow");
        const std::size_t count = (bytes + elem - 1) / elem;
        LFS_ASSERT_MSG(count <= std::numeric_limits<std::size_t>::max() / elem,
                       "MoGe workspace element overflow");
        auto* bound_arena = ActivationArena::current();
        ActivationArena::bind(nullptr);
        workspace_ = Tensor::empty(shape_of({count}), like.device(), like.dtype());
        ActivationArena::bind(bound_arena);
        workspace_.set_stream(like.stream());
        return workspace_;
    }

    Tensor Moge::add_conv_bias(Tensor output, const Tensor& bias) {
        LFS_ASSERT_MSG(output.ndim() == 4 && output.shape()[0] == 1 &&
                           bias.numel() == output.shape()[1] && output.dtype() == bias.dtype(),
                       "MoGe convolution bias shape or dtype mismatch");
        if (output.dtype() == DataType::Float16) {
            bias.sync_to_stream(output.stream());
            kernels::add_channel_bias_half(output.data_ptr(), bias.data_ptr(),
                                           static_cast<int>(output.shape()[1]),
                                           static_cast<int>(output.shape()[2] * output.shape()[3]),
                                           output.stream());
            return output;
        }
        return output.add(bias.reshape(shape_of({1, output.shape()[1], 1, 1})));
    }

    Tensor Moge::conv1x1(const Tensor& x, std::string_view weight, std::string_view bias) {
        NvtxRange nvtx("moge/conv1x1");
        Conv2dParams p;
        const auto& ww = w(weight);
        LFS_ASSERT_MSG(x.ndim() == 4 && ww.ndim() == 4 && ww.shape()[2] == 1 &&
                           ww.shape()[3] == 1 && x.shape()[1] == ww.shape()[1] &&
                           x.dtype() == ww.dtype(),
                       "MoGe 1x1 convolution shape or dtype mismatch");
        const auto bytes = conv2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        if (config_.fp32_transformer_state && x.dtype() == DataType::Float16) {
            auto output = conv2d(x, ww, nullptr, p, &ws);
            return add_conv_bias(std::move(output), w(bias));
        }
        return conv2d(x, ww, &w(bias), p, &ws);
    }

    Tensor Moge::conv3x3(const Tensor& x, std::string_view weight, std::string_view bias) {
        NvtxRange nvtx("moge/conv3x3");
        Conv2dParams p;
        p.pad_h = 1;
        p.pad_w = 1;
        p.pad_mode = ConvPadMode::Replicate;
        const auto& ww = w(weight);
        LFS_ASSERT_MSG(x.ndim() == 4 && ww.ndim() == 4 && ww.shape()[2] == 3 &&
                           ww.shape()[3] == 3 && x.shape()[1] == ww.shape()[1] &&
                           x.dtype() == ww.dtype(),
                       "MoGe 3x3 convolution shape or dtype mismatch");
        const auto tap_it = weight_taps_.find(std::string(weight));
        const Tensor* taps = tap_it == weight_taps_.end() ? nullptr : &tap_it->second;
        const auto bytes = taps != nullptr ? 0 : conv2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        if (config_.fp32_transformer_state && x.dtype() == DataType::Float16) {
            auto output = conv2d(x, ww, nullptr, p, &ws, taps);
            return add_conv_bias(std::move(output), w(bias));
        }
        return conv2d(x, ww, &w(bias), p, &ws, taps);
    }

    Tensor Moge::conv_transpose2x(const Tensor& x, std::string_view weight,
                                  std::string_view bias) {
        NvtxRange nvtx("moge/conv_transpose2x");
        Conv2dParams p;
        p.stride_h = 2;
        p.stride_w = 2;
        const auto& ww = w(weight);
        LFS_ASSERT_MSG(x.ndim() == 4 && ww.ndim() == 4 && ww.shape()[2] == 2 &&
                           ww.shape()[3] == 2 && x.shape()[1] == ww.shape()[0] &&
                           x.dtype() == ww.dtype(),
                       "MoGe transpose convolution shape or dtype mismatch");
        const auto bytes = conv_transpose2d_workspace_bytes(x.shape(), ww.shape(), p, x.dtype());
        Tensor ws = ensure_workspace(bytes, x);
        if (config_.fp32_transformer_state && x.dtype() == DataType::Float16) {
            auto output = conv_transpose2d(x, ww, nullptr, p, &ws);
            return add_conv_bias(std::move(output), w(bias));
        }
        return conv_transpose2d(x, ww, &w(bias), p, &ws);
    }

    Tensor Moge::gemm_nn(const Tensor& x, std::string_view weight, std::string_view bias) {
        NvtxRange nvtx("moge/gemm");
        const auto& ww = w(weight);
        LFS_ASSERT_MSG(x.ndim() >= 2 && ww.ndim() == 2 &&
                           x.shape()[x.ndim() - 1] == ww.shape()[1] && x.dtype() == ww.dtype(),
                       "MoGe linear shape or dtype mismatch");
        return gemm(x, w(weight), false, true, &w(bias));
    }

    Tensor Moge::resize_model(const Tensor& x, int height, int width, ResizeMode mode) {
        if (!config_.fp32_transformer_state)
            return resize2d(x, height, width, mode, CoordTransform::HalfPixel);
        LFS_ASSERT_MSG(x.ndim() == 4 && height > 0 && width > 0,
                       "MoGe resize shape mismatch");
        auto output = Tensor::empty(shape_of({x.shape()[0], x.shape()[1],
                                              static_cast<std::size_t>(height),
                                              static_cast<std::size_t>(width)}),
                                    x.device(), x.dtype());
        output.set_stream(x.stream());
        kernels::resize2d_scaled(
            x.data_ptr(), output.data_ptr(), static_cast<int>(x.shape()[0]),
            static_cast<int>(x.shape()[1]), static_cast<int>(x.shape()[2]),
            static_cast<int>(x.shape()[3]), height, width, static_cast<int>(mode),
            static_cast<float>(static_cast<double>(x.shape()[2]) / height),
            static_cast<float>(static_cast<double>(x.shape()[3]) / width), x.dtype(), x.stream());
        return output;
    }

    Tensor Moge::transformer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias) {
        if (!config_.fp32_transformer_state)
            return layer_norm(x, weight, bias, config_.norm_eps);
        LFS_ASSERT_MSG(x.ndim() == 3 && x.shape()[2] % 4 == 0 &&
                           x.dtype() == DataType::Float32 && weight.dtype() == x.dtype() &&
                           bias.dtype() == x.dtype() && weight.numel() == x.shape()[2] &&
                           bias.numel() == x.shape()[2],
                       "MoGe FP32 transformer norm shape or dtype mismatch");
        auto output = Tensor::empty(x.shape(), x.device(), x.dtype());
        output.set_stream(x.stream());
        kernels::layer_norm_fp32_welford(
            static_cast<const float*>(x.data_ptr()), static_cast<const float*>(weight.data_ptr()),
            static_cast<const float*>(bias.data_ptr()), static_cast<float*>(output.data_ptr()),
            static_cast<int>(x.shape()[0] * x.shape()[1]), static_cast<int>(x.shape()[2]),
            config_.norm_eps, x.stream());
        return output;
    }

    Tensor Moge::res_block(const Tensor& x, std::string_view w1, std::string_view b1,
                           std::string_view w2, std::string_view b2) {
        NvtxRange nvtx("moge/res_block");
        auto y = relu(x);
        y = conv3x3(y, w1, b1);
        y = relu(y);
        y = conv3x3(y, w2, b2);
        return x.add(y);
    }

    std::pair<Tensor, std::unordered_map<std::string, Tensor>>
    Moge::forward_block_with_taps(const Tensor& input, const int index) {
        LFS_ASSERT_MSG(index >= 0 && index < config_.num_blocks,
                       "MoGe block replay index is out of range");
        std::unordered_map<std::string, Tensor> taps;
        auto output = vit_block(input, index, &taps);
        return {std::move(output), std::move(taps)};
    }

    Tensor Moge::vit_block(const Tensor& x, int index,
                           std::unordered_map<std::string, Tensor>* taps) {
        const auto capture = [&](const char* name, const Tensor& value) {
            if (taps != nullptr)
                taps->emplace(name, value.clone());
        };
        char tag[32];
        std::snprintf(tag, sizeof(tag), "moge/block%d", index);
        NvtxRange block_nvtx(tag);
        StageProfile op_profile(x.stream(), true);
        op_profile.mark("block_norm1");
        Tensor n1;
        Tensor qkv;
        {
            NvtxRange nvtx("moge/qkv");
            LFS_ASSERT_MSG(x.ndim() == 3 && x.shape()[2] == static_cast<std::size_t>(config_.embed_dim),
                           "MoGe transformer input shape mismatch");
            n1 = transformer_norm(x, w(block_name(index, "norm1.weight")),
                                  w(block_name(index, "norm1.bias")));
            capture("norm1", n1);
            op_profile.mark("block_qkv_gemm");
            qkv = gemm_nn(config_.fp32_transformer_state
                              ? as_compute(std::move(n1), compute_)
                              : n1,
                          linear_name(index, "qkv"),
                          block_name(index, "attn.qkv.bias"));
            capture("qkv", qkv);
        }
        Tensor q;
        Tensor k;
        Tensor v;
        {
            op_profile.mark("block_qkv_split");
            NvtxRange nvtx("moge/qkv_split");
            auto split = split_qkv(qkv, config_.num_heads);
            q = std::move(split[0]);
            k = std::move(split[1]);
            v = std::move(split[2]);
        }
        Tensor attn;
        {
            op_profile.mark("block_attention");
            NvtxRange nvtx("moge/attention");
            attn = merge_heads(attention(q, k, v, nullptr, 0.0f,
                                         config_.fp32_transformer_state));
        }
        capture("attention", attn);
        Tensor y;
        {
            op_profile.mark("block_projection_gemm");
            NvtxRange nvtx("moge/proj");
            if (config_.fp32_transformer_state) {
                auto residual = gemm(attn, w(linear_name(index, "proj")), false, true,
                                     &w(block_name(index, "attn.proj.bias")));
                capture("projection", residual);
                op_profile.mark("block_layerscale_residual1");
                residual = residual.to(DataType::Float32)
                               .mul(w(block_name(index, "ls1.gamma")));
                capture("layerscale1", residual);
                y = x.add(residual);
            } else {
                y = gemm(attn, w(linear_name(index, "proj")), false, true,
                         &w(block_name(index, "attn.proj.bias")), Activation::None, &x,
                         &w(block_name(index, "ls1.gamma")));
            }
        }
        capture("residual1", y);
        {
            op_profile.mark("block_norm2");
            NvtxRange nvtx("moge/mlp");
            auto n2 = transformer_norm(y, w(block_name(index, "norm2.weight")),
                                       w(block_name(index, "norm2.bias")));
            capture("norm2", n2);
            op_profile.mark("block_mlp_fc1_gelu");
            if (taps != nullptr && !config_.fp32_transformer_state) {
                auto fc1 = gemm(as_compute(n2, compute_), w(linear_name(index, "1")),
                                false, true, &w(block_name(index, "mlp.fc1.bias")));
                capture("fc1", fc1);
            }
            auto h = gemm(config_.fp32_transformer_state
                              ? as_compute(std::move(n2), compute_)
                              : n2,
                          w(linear_name(index, "1")), false, true,
                          &w(block_name(index, "mlp.fc1.bias")),
                          config_.fp32_transformer_state ? Activation::None : Activation::GeluErf);
            if (config_.fp32_transformer_state) {
                capture("fc1", h);
                h = gelu(h);
            }
            capture("gelu", h);
            op_profile.mark("block_mlp_fc2");
            if (config_.fp32_transformer_state) {
                Tensor residual;
                const auto& fc2_weight = w(linear_name(index, "2"));
                const auto& fc2_bias = w(block_name(index, "mlp.fc2.bias"));
                if (h.dtype() == DataType::Float16) {
                    LFS_ASSERT_MSG(h.ndim() == 3 && h.shape()[0] == 1 && h.shape()[2] % 64 == 0 &&
                                       fc2_weight.ndim() == 2 && fc2_weight.shape()[1] == h.shape()[2] &&
                                       fc2_bias.numel() == fc2_weight.shape()[0] &&
                                       fc2_weight.dtype() == h.dtype() && fc2_bias.dtype() == h.dtype(),
                                   "MoGe split-K MLP shape or dtype mismatch");
                    residual = Tensor::empty(shape_of({1, h.shape()[1], fc2_weight.shape()[0]}),
                                             h.device(), h.dtype());
                    residual.set_stream(h.stream());
                    kernels::gemm_fp16_splitk2(h.data_ptr(), fc2_weight.data_ptr(), fc2_bias.data_ptr(),
                                               residual.data_ptr(), static_cast<int>(h.shape()[1]),
                                               static_cast<int>(fc2_weight.shape()[0]),
                                               static_cast<int>(h.shape()[2]), h.stream());
                } else {
                    residual = gemm(h, fc2_weight, false, true, &fc2_bias);
                }
                capture("fc2", residual);
                op_profile.mark("block_layerscale_residual2");
                residual = residual.to(DataType::Float32)
                               .mul(w(block_name(index, "ls2.gamma")));
                capture("layerscale2", residual);
                auto output = y.add(residual);
                capture("output", output);
                op_profile.mark("end");
                op_profile.dump();
                return output;
            }
            auto output = gemm(h, w(linear_name(index, "2")), false, true,
                               &w(block_name(index, "mlp.fc2.bias")), Activation::None, &y,
                               &w(block_name(index, "ls2.gamma")));
            op_profile.mark("end");
            op_profile.dump();
            return output;
        }
    }

    Tensor Moge::interpolate_pos_embed(int batch, int token_h, int token_w, DataType dtype,
                                       cudaStream_t stream) {
        NvtxRange nvtx("moge/pos_embed");
        if (config_.fp32_transformer_state && position_cache_.is_valid() &&
            position_cache_h_ == token_h && position_cache_w_ == token_w &&
            position_cache_.shape()[0] == static_cast<std::size_t>(batch) &&
            position_cache_.dtype() == dtype) {
            position_cache_.set_stream(stream);
            return position_cache_;
        }
        Tensor patches;
        Tensor cls;
        const auto& position = w("encoder.backbone.pos_embed");
        LFS_ASSERT_MSG(position.ndim() == 3 && position.shape()[0] == 1 &&
                           position.shape()[1] ==
                               static_cast<std::size_t>(config_.pos_grid * config_.pos_grid + 1) &&
                           position.shape()[2] == static_cast<std::size_t>(config_.embed_dim),
                       "MoGe canonical position shape mismatch");
        cls = position.slice(1, 0, 1).contiguous();
        patches = position.slice(1, 1, position.shape()[1]).contiguous();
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
        } else if (config_.position_offset > 0.0f) {
            LFS_ASSERT_MSG(spatial.dtype() == DataType::Float32,
                           "offset position interpolation requires CUDA float32");
            resized = Tensor::empty(
                shape_of({1, static_cast<std::size_t>(config_.embed_dim),
                          static_cast<std::size_t>(token_h), static_cast<std::size_t>(token_w)}),
                spatial.device(), spatial.dtype());
            resized.set_stream(stream);
            const float inverse_h = static_cast<float>(src) /
                                    (static_cast<float>(token_h) + config_.position_offset);
            const float inverse_w = static_cast<float>(src) /
                                    (static_cast<float>(token_w) + config_.position_offset);
            kernels::resize2d_scaled(spatial.data_ptr(), resized.data_ptr(), 1,
                                     config_.embed_dim, src, src, token_h, token_w,
                                     static_cast<int>(ResizeMode::Cubic), inverse_h, inverse_w,
                                     spatial.dtype(), stream);
        } else {
            resized = resize_model(spatial, token_h, token_w, ResizeMode::Cubic);
        }
        auto flat = resized.permute({0, 2, 3, 1})
                        .contiguous()
                        .reshape(shape_of({1, static_cast<std::size_t>(token_h) * static_cast<std::size_t>(token_w),
                                           static_cast<std::size_t>(config_.embed_dim)}));
        auto pe = concat_contiguous(cls, flat, 1);
        if (batch > 1) {
            pe = pe.expand(shape_of({static_cast<std::size_t>(batch), pe.shape()[1], pe.shape()[2]}))
                     .contiguous();
        }
        pe = as_compute(std::move(pe), dtype);
        if (config_.fp32_transformer_state) {
            auto* bound_arena = ActivationArena::current();
            ActivationArena::bind(nullptr);
            position_cache_ = pe.clone();
            ActivationArena::bind(bound_arena);
            position_cache_h_ = token_h;
            position_cache_w_ = token_w;
            return position_cache_;
        }
        return pe;
    }

    Tensor Moge::uv_map(int height, int width, float aspect, DataType dtype, Device device,
                        cudaStream_t stream) const {
        NvtxRange nvtx("moge/uv_map");
        return uv_grid(height, width, aspect, dtype, device, stream);
    }

    lfs::Result<MogeOutputs> Moge::forward(const Tensor& image, std::int64_t num_tokens) {
        return run(image, num_tokens, nullptr);
    }

    lfs::Result<std::pair<MogeOutputs, MogeTaps>>
    Moge::forward_with_taps(const Tensor& image, std::int64_t num_tokens) {
        MogeTaps taps;
        auto out = run(image, num_tokens, &taps);
        if (!out) {
            return std::move(out.error());
        }
        return std::make_pair(std::move(*out), std::move(taps));
    }

    lfs::Result<MogeOutputs> Moge::run(const Tensor& image, std::int64_t num_tokens,
                                       MogeTaps* taps) {
        if (!image.is_valid() || image.ndim() != 4 || image.shape()[1] != 3) {
            return moge_error(lfs::ErrorCode::InvalidArgument,
                              "MoGe-3 image must be NCHW with 3 channels");
        }
        if (image.device() != Device::CUDA) {
            return moge_error(lfs::ErrorCode::InvalidArgument, "MoGe-3 image must be on CUDA");
        }
        if (num_tokens <= 0) {
            return moge_error(lfs::ErrorCode::InvalidArgument, "num_tokens must be positive");
        }

        const int batch = static_cast<int>(image.shape()[0]);
        if (batch != 1)
            return moge_error(lfs::ErrorCode::InvalidArgument,
                              "configured MoGe inference currently requires batch size 1");
        const int img_h = static_cast<int>(image.shape()[2]);
        const int img_w = static_cast<int>(image.shape()[3]);
        int token_h = 0;
        int token_w = 0;
        if (config_.round_tokens_to_even) {
            if (num_tokens > 20000)
                return moge_error(lfs::ErrorCode::InvalidArgument,
                                  "configured MoGe num_tokens exceeds the validated limit");
            const double aspect = static_cast<double>(img_w) /
                                  static_cast<double>(std::max(img_h, 1));
            const double requested = static_cast<double>(num_tokens);
            token_h = std::max(1, static_cast<int>(std::nearbyint(std::sqrt(requested / aspect))));
            token_w = std::max(1, static_cast<int>(std::nearbyint(std::sqrt(requested * aspect))));
        } else {
            token_grid(img_h, img_w, num_tokens, token_h, token_w);
        }
        if (token_h > std::numeric_limits<int>::max() / config_.patch_size ||
            token_w > std::numeric_limits<int>::max() / config_.patch_size)
            return moge_error(lfs::ErrorCode::InvalidArgument, "MoGe token grid overflows image size");
        const int enc_h = token_h * config_.patch_size;
        const int enc_w = token_w * config_.patch_size;
        const float aspect = static_cast<float>(img_w) / static_cast<float>(std::max(img_h, 1));

        NvtxRange forward_nvtx("moge/forward");
        const cudaStream_t fwd_stream = image.stream();
        lfs::core::CUDAStreamGuard stream_guard(fwd_stream);
        if (!weights_on_stream_) {
            for (auto& [name, tensor] : weights_) {
                (void)name;
                tensor.set_stream(fwd_stream);
            }
            weights_on_stream_ = true;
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
        StageProfile profile(fwd_stream, true);
        const auto capture_tap = [&](Tensor& destination, const Tensor& source) {
            const Tensor materialized = source.contiguous();
            ActivationArena::bind(nullptr);
            destination = materialized.to(DataType::Float32);
            ActivationArena::bind(&arena_);
        };

        Tensor img;
        {
            NvtxRange nvtx("moge/preprocess");
            profile.mark("preprocess");
            img = image.contiguous();
            if (img.dtype() != DataType::Float32) {
                img = img.to(DataType::Float32);
            }
            if (config_.image_antialias) {
                const std::size_t planes = img.shape()[0] * img.shape()[1];
                const std::size_t in_h = img.shape()[2];
                if (planes > std::numeric_limits<std::size_t>::max() / in_h ||
                    planes * in_h > std::numeric_limits<std::size_t>::max() /
                                        static_cast<std::size_t>(enc_w) ||
                    planes * in_h * static_cast<std::size_t>(enc_w) >
                        std::numeric_limits<std::size_t>::max() / sizeof(float))
                    return moge_error(lfs::ErrorCode::ResourceExhausted,
                                      "MoGe antialias workspace size overflow");
                const std::size_t workspace_bytes =
                    planes * in_h * static_cast<std::size_t>(enc_w) * sizeof(float);
                Tensor workspace = ensure_workspace(workspace_bytes, img);
                auto resized = Tensor::empty(
                    shape_of({img.shape()[0], img.shape()[1], static_cast<std::size_t>(enc_h),
                              static_cast<std::size_t>(enc_w)}),
                    img.device(), DataType::Float32);
                resized.set_stream(img.stream());
                kernels::resize_bilinear_aa(
                    static_cast<const float*>(img.data_ptr()),
                    static_cast<float*>(resized.data_ptr()),
                    static_cast<float*>(workspace.data_ptr()), static_cast<int>(img.shape()[0]),
                    static_cast<int>(img.shape()[1]), static_cast<int>(img.shape()[2]),
                    static_cast<int>(img.shape()[3]), enc_h, enc_w, img.stream());
                img = std::move(resized);
            } else {
                img = resize_model(img, enc_h, enc_w, ResizeMode::Bilinear);
            }
            const auto& mean = w("encoder.image_mean");
            const auto& stdv = w("encoder.image_std");
            if (config_.fp32_transformer_state) {
                LFS_ASSERT_MSG(img.dtype() == DataType::Float32 && img.shape()[0] == 1 &&
                                   img.shape()[1] == 3 && mean.dtype() == DataType::Float32 &&
                                   stdv.dtype() == DataType::Float32 && mean.numel() == 3 && stdv.numel() == 3,
                               "MoGe image normalization shape or dtype mismatch");
                auto normalized = Tensor::empty(img.shape(), img.device(), compute_);
                normalized.set_stream(img.stream());
                kernels::normalize_rgb(static_cast<const float*>(img.data_ptr()),
                                       static_cast<const float*>(mean.data_ptr()),
                                       static_cast<const float*>(stdv.data_ptr()), normalized.data_ptr(),
                                       enc_h * enc_w, compute_, img.stream());
                img = std::move(normalized);
            } else {
                img = img.sub(mean).div(stdv);
                img = as_compute(std::move(img), compute_);
            }
        }

        if (taps)
            capture_tap(taps->preprocess, img);
        Tensor tokens;
        {
            NvtxRange nvtx("moge/patch_embed");
            profile.mark("patch_embed");
            Conv2dParams patch;
            patch.stride_h = config_.patch_size;
            patch.stride_w = config_.patch_size;
            const auto& pw = w("encoder.backbone.patch_embed.proj.weight");
            const auto pbytes = conv2d_workspace_bytes(img.shape(), pw.shape(), patch, img.dtype());
            Tensor pws = ensure_workspace(pbytes, img);
            const auto& patch_bias = w("encoder.backbone.patch_embed.proj.bias");
            auto conv = conv2d(img, pw, config_.fp32_transformer_state ? nullptr : &patch_bias, patch, &pws);
            if (config_.fp32_transformer_state)
                conv = add_conv_bias(std::move(conv), patch_bias);
            tokens = conv.reshape(shape_of({static_cast<std::size_t>(batch),
                                            static_cast<std::size_t>(config_.embed_dim),
                                            static_cast<std::size_t>(token_h * token_w)}))
                         .permute({0, 2, 1})
                         .contiguous();
        }
        if (taps) {
            capture_tap(taps->patch_embed, tokens);
        }

        Tensor x;
        {
            NvtxRange nvtx("moge/pos_embed_add");
            profile.mark("pos_embed");
            auto cls = w("encoder.backbone.cls_token");
            if (batch > 1) {
                cls = cls.expand(shape_of({static_cast<std::size_t>(batch), 1,
                                           static_cast<std::size_t>(config_.embed_dim)}))
                          .contiguous();
            }
            if (config_.fp32_transformer_state && tokens.dtype() != DataType::Float32)
                tokens = tokens.to(DataType::Float32);
            x = concat_contiguous(cls, tokens, 1);
            auto pe = interpolate_pos_embed(
                batch, token_h, token_w,
                config_.fp32_transformer_state ? DataType::Float32 : compute_, img.stream());
            x = x.add(pe);
        }

        if (taps) {
            capture_tap(taps->input_tokens, x);
            taps->blocks.resize(static_cast<std::size_t>(config_.num_blocks));
        }
        encoder_hold_.resize(config_.tap_indices.size());
        {
            ActivationArena::bind(nullptr);
            recapture(block_hold_[0], x);
            x = block_hold_[0];
            ActivationArena::bind(&arena_);
            arena_.rewind(0);
        }
        std::size_t tap_cursor = 0;
        int active_block_slot = 0;
        for (int i = 0; i < config_.num_blocks; ++i) {
            char mark_name[16];
            std::snprintf(mark_name, sizeof(mark_name), "block%d", i);
            profile.mark(mark_name);
            auto next = vit_block(x, i);
            if (taps) {
                capture_tap(taps->blocks[static_cast<std::size_t>(i)], next);
            }
            const bool keep_encoder = tap_cursor < config_.tap_indices.size() &&
                                      config_.tap_indices[tap_cursor] == i;
            const int next_slot = 1 - active_block_slot;
            ActivationArena::bind(nullptr);
            recapture(block_hold_[next_slot], next);
            if (keep_encoder) {
                recapture(encoder_hold_[tap_cursor], next);
                ++tap_cursor;
            }
            x = block_hold_[next_slot];
            ActivationArena::bind(&arena_);
            arena_.rewind(0);
            active_block_slot = next_slot;
        }
        LFS_ASSERT_MSG(tap_cursor == config_.tap_indices.size(),
                       "MoGe encoder tap configuration was not satisfied");

        Tensor feat;
        Tensor cls_tok;
        {
            NvtxRange nvtx("moge/encoder_feat");
            profile.mark("encoder_feat");
            const auto& ln_w = w("encoder.backbone.norm.weight");
            const auto& ln_b = w("encoder.backbone.norm.bias");
            for (std::size_t tap = 0; tap < encoder_hold_.size(); ++tap) {
                auto normalized = transformer_norm(encoder_hold_[tap], ln_w, ln_b);
                if (tap + 1 == encoder_hold_.size())
                    cls_tok = normalized.slice(1, 0, 1).squeeze(1).contiguous();
                auto spatial = normalized.slice(1, 1, normalized.shape()[1])
                                   .permute({0, 2, 1})
                                   .contiguous()
                                   .reshape(shape_of({static_cast<std::size_t>(batch),
                                                      static_cast<std::size_t>(config_.embed_dim),
                                                      static_cast<std::size_t>(token_h),
                                                      static_cast<std::size_t>(token_w)}));
                if (config_.fp32_decoder_accumulation && spatial.dtype() != compute_)
                    spatial = spatial.to(compute_);
                auto projected = conv1x1(
                    spatial, std::format("encoder.output_projections.{}.weight", tap),
                    std::format("encoder.output_projections.{}.bias", tap));
                if (config_.fp32_decoder_accumulation && projected.dtype() != DataType::Float32)
                    projected = projected.to(DataType::Float32);
                feat = tap == 0 ? std::move(projected) : feat.add(projected);
            }
        }
        if (taps) {
            capture_tap(taps->encoder_feat, feat);
        }
        {
            ActivationArena::bind(nullptr);
            recapture(feat_hold_, feat);
            recapture(cls_hold_, cls_tok);
            feat = feat_hold_;
            cls_tok = cls_hold_;
            ActivationArena::bind(&arena_);
            arena_.rewind(0);
        }

        std::array<Tensor, 5> pyramid{};
        {
            NvtxRange nvtx("moge/uv_maps");
            profile.mark("uv_maps");
            const DataType uv_dtype =
                config_.fp32_decoder_accumulation ? DataType::Float32 : compute_;
            pyramid[0] = concat_contiguous(
                feat, uv_map(token_h, token_w, aspect, uv_dtype, device_, img.stream()), 1);
            for (int level = 1; level < 5; ++level) {
                const int hh = token_h << level;
                const int ww = token_w << level;
                pyramid[static_cast<std::size_t>(level)] =
                    uv_map(hh, ww, aspect, uv_dtype, device_, img.stream());
            }
        }

        Tensor neck_x;
        std::array<Tensor, 5> neck_out{};
        {
            NvtxRange neck_nvtx("moge/neck");
            profile.mark("neck");
            for (int i = 0; i < 5; ++i) {
                auto neck_input = pyramid[static_cast<std::size_t>(i)];
                if (config_.fp32_decoder_accumulation && neck_input.dtype() != compute_)
                    neck_input = neck_input.to(compute_);
                auto fin = conv1x1(
                    neck_input,
                    std::format("neck.input_blocks.{}.weight", i),
                    std::format("neck.input_blocks.{}.bias", i));
                neck_x = (i == 0) ? std::move(fin) : neck_x.add(fin);
                for (int block = 0; block < config_.neck_residual_counts[i]; ++block) {
                    neck_x = res_block(neck_x,
                                       std::format("neck.res_blocks.{}.{}.layers.2.weight", i,
                                                   block),
                                       std::format("neck.res_blocks.{}.{}.layers.2.bias", i,
                                                   block),
                                       std::format("neck.res_blocks.{}.{}.layers.5.weight", i,
                                                   block),
                                       std::format("neck.res_blocks.{}.{}.layers.5.bias", i,
                                                   block));
                }
                neck_out[static_cast<std::size_t>(i)] = neck_x;
                if (taps) {
                    capture_tap(taps->neck[static_cast<std::size_t>(i)], neck_x);
                }
                if (i < 3) {
                    neck_x = conv_transpose2x(neck_x,
                                              std::format("neck.resamplers.{}.0.weight", i),
                                              std::format("neck.resamplers.{}.0.bias", i));
                    neck_x = conv3x3(neck_x, std::format("neck.resamplers.{}.1.weight", i),
                                     std::format("neck.resamplers.{}.1.bias", i));
                } else if (i == 3) {
                    const int oh = static_cast<int>(neck_x.shape()[2]) * 2;
                    const int ow = static_cast<int>(neck_x.shape()[3]) * 2;
                    neck_x = resize_model(neck_x, oh, ow, ResizeMode::Bilinear);
                    neck_x = conv3x3(neck_x, "neck.resamplers.3.1.weight", "neck.resamplers.3.1.bias");
                }
            }
        }

        const std::size_t after_neck = arena_.mark();
        int persist_i = 0;
        auto persist_and_rewind = [&](Tensor t) {
            ActivationArena::bind(nullptr);
            Tensor& slot = head_hold_[persist_i++];
            recapture(slot, t);
            ActivationArena::bind(&arena_);
            arena_.rewind(after_neck);
            return slot;
        };

        auto run_head = [&](const char* prefix, const int head_index) {
            Tensor hx;
            for (int i = 0; i < 5; ++i) {
                auto fin = conv1x1(neck_out[static_cast<std::size_t>(i)],
                                   std::format("{}.input_blocks.{}.weight", prefix, i),
                                   std::format("{}.input_blocks.{}.bias", prefix, i));
                hx = (i == 0) ? std::move(fin) : hx.add(fin);
                for (int block = 0; block < config_.head_residual_counts[i]; ++block) {
                    hx = res_block(hx,
                                   std::format("{}.res_blocks.{}.{}.layers.2.weight", prefix, i,
                                               block),
                                   std::format("{}.res_blocks.{}.{}.layers.2.bias", prefix, i,
                                               block),
                                   std::format("{}.res_blocks.{}.{}.layers.5.weight", prefix, i,
                                               block),
                                   std::format("{}.res_blocks.{}.{}.layers.5.bias", prefix, i,
                                               block));
                }
                if (i < 3) {
                    hx = conv_transpose2x(hx,
                                          std::format("{}.resamplers.{}.0.weight", prefix, i),
                                          std::format("{}.resamplers.{}.0.bias", prefix, i));
                    hx = conv3x3(hx, std::format("{}.resamplers.{}.1.weight", prefix, i),
                                 std::format("{}.resamplers.{}.1.bias", prefix, i));
                } else if (i == 3) {
                    const int oh = static_cast<int>(hx.shape()[2]) * 2;
                    const int ow = static_cast<int>(hx.shape()[3]) * 2;
                    hx = resize_model(hx, oh, ow, ResizeMode::Bilinear);
                    hx = conv3x3(hx, std::format("{}.resamplers.3.1.weight", prefix),
                                 std::format("{}.resamplers.3.1.bias", prefix));
                }
            }
            LFS_ASSERT_MSG(head_index >= 0 && head_index < 3,
                           "MoGe output head index is out of range");
            if (config_.fp32_output_projection[static_cast<std::size_t>(head_index)] &&
                hx.dtype() != DataType::Float32)
                hx = hx.to(DataType::Float32);
            hx = conv1x1(hx, std::format("{}.output_blocks.4.weight", prefix),
                         std::format("{}.output_blocks.4.bias", prefix));
            LFS_ASSERT_MSG(
                hx.shape()[1] == static_cast<std::size_t>(
                                     config_.head_output_channels[static_cast<std::size_t>(head_index)]),
                "MoGe output head channel count mismatch");
            return hx;
        };

        Tensor points_nchw;
        Tensor normal_nchw;
        Tensor mask_nchw;
        {
            NvtxRange nvtx("moge/points_head");
            profile.mark("points_head");
            points_nchw = persist_and_rewind(run_head("points_head", 0));
            if (taps) {
                capture_tap(taps->points_head, points_nchw);
            }
        }
        {
            NvtxRange nvtx("moge/normal_head");
            profile.mark("normal_head");
            normal_nchw = persist_and_rewind(run_head("normal_head", 1));
            if (taps) {
                capture_tap(taps->normal_head, normal_nchw);
            }
        }
        {
            NvtxRange nvtx("moge/mask_head");
            profile.mark("mask_head");
            mask_nchw = persist_and_rewind(run_head("mask_head", 2));
            if (taps) {
                capture_tap(taps->mask_head, mask_nchw);
            }
        }

        Tensor points;
        Tensor normal;
        Tensor mask;
        Tensor scale;
        {
            NvtxRange nvtx("moge/postprocess");
            profile.mark("postprocess");
            points_nchw = resize_model(points_nchw, img_h, img_w, ResizeMode::Bilinear)
                              .to(DataType::Float32);
            normal_nchw = resize_model(normal_nchw, img_h, img_w, ResizeMode::Bilinear)
                              .to(DataType::Float32);
            mask_nchw = resize_model(mask_nchw, img_h, img_w, ResizeMode::Bilinear)
                            .to(DataType::Float32);

            points = points_nchw.permute({0, 2, 3, 1}).contiguous();
            auto xy = points.slice(3, 0, 2);
            auto z = points.slice(3, 2, 3).exp();
            points = Tensor::cat({xy.mul(z), z}, 3);

            normal = l2_normalize_last(normal_nchw.permute({0, 2, 3, 1}).contiguous(),
                                       config_.output_norm_eps);

            mask = mask_nchw;
            if (mask.ndim() == 4 && mask.shape()[1] == 1) {
                mask = mask.squeeze(1);
            }
            mask = mask.sigmoid();

            scale = linear(cls_tok.to(compute_), w("scale_head.0.weight"),
                           &w("scale_head.0.bias"));
            scale = relu(scale);
            scale = linear(scale, w("scale_head.2.weight"), &w("scale_head.2.bias"));
            scale = relu(scale);
            scale = linear(scale, w("scale_head.4.weight"), &w("scale_head.4.bias"));
            scale = scale.to(DataType::Float32);
            if (scale.ndim() >= 2 && scale.shape()[scale.ndim() - 1] == 1) {
                scale = scale.squeeze(static_cast<int>(scale.ndim() - 1));
            }
            scale = scale.exp();
        }

        profile.mark("end");
        profile.dump();
        if (profile.enabled()) {
            std::size_t free_b = 0;
            std::size_t total_b = 0;
            LFS_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const std::size_t used = total_b >= free_b ? total_b - free_b : 0;
            std::fprintf(stderr,
                         "[nn.profile] vram used=%.2f MiB  weights=%.2f MiB  arena=%.2f MiB  "
                         "workspace=%.2f MiB  arena_hw=%.2f MiB\n",
                         static_cast<double>(used) / (1024.0 * 1024.0),
                         static_cast<double>(weights_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(arena_.capacity()) / (1024.0 * 1024.0),
                         static_cast<double>(workspace_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(arena_.high_water()) / (1024.0 * 1024.0));
        }
        return MogeOutputs{
            .points = std::move(points),
            .normal = std::move(normal),
            .mask = std::move(mask),
            .metric_scale = std::move(scale),
        };
    }

} // namespace lfs::core::nn::models
