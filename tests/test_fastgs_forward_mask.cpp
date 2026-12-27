/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "backward.h"
#include "core/alloc_counter.hpp"
#include "core/camera.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "forward.h"
#include "lfs/training/sh_value_storage.hpp"
#include "lfs/training/signed_evidence.cuh"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {
    using namespace lfs::core;
    using namespace lfs::training;

    struct CullMode {
        const int previous = fast_lfs::rasterization::warp_cull_mode_for_testing();
        explicit CullMode(int mode) { fast_lfs::rasterization::set_warp_cull_mode_for_testing(mode); }
        ~CullMode() { fast_lfs::rasterization::set_warp_cull_mode_for_testing(previous); }
    };

    struct Capture {
        std::array<Tensor, 4> images;
        std::vector<unsigned> indices;
        std::vector<unsigned> last;
        std::vector<std::array<unsigned, 4>> contributors;
        std::vector<uint2> ranges;
    };

    void copy(void* to, const void* from, size_t bytes, cudaStream_t stream) {
        if (bytes && cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            throw std::runtime_error("Could not capture renderer indices");
    }

    Capture capture(Camera& camera, SplatData& model, int mode, bool mip, bool tile) {
        const CullMode culling(mode);
        const int width = tile ? 31 : 65;
        const int height = tile ? 29 : 63;
        const auto background = Tensor::full({3, static_cast<size_t>(height), static_cast<size_t>(width)}, 0.17f, Device::CUDA);
        auto background_color = Tensor::full({3}, 0.1f, Device::CUDA);
        auto result = fast_rasterize_forward(camera, model, background_color,
                                             tile ? 7 : 0, tile ? 5 : 0, tile ? width : 0, tile ? height : 0,
                                             mip, background, true, true);
        if (!result)
            throw std::runtime_error(lfs::format_for_developer(result.error()));
        auto& [output, context] = *result;
        Capture data;
        data.images = {output.image.to(Device::CPU), output.alpha.to(Device::CPU),
                       output.depth.to(Device::CPU), output.normal.to(Device::CPU)};
        const auto& raw = context.forward_ctx;
        const auto view = fast_lfs::rasterization::forward_capture_view(raw, width, height);
        data.indices.resize(raw.n_instances);
        data.last.resize(width * height);
        data.ranges.resize(((width + 15) / 16) * ((height + 15) / 16));
        copy(data.indices.data(), raw.sorted_primitive_indices, data.indices.size() * sizeof(unsigned), raw.stream);
        copy(data.last.data(), view.last_contributors, data.last.size() * sizeof(unsigned), raw.stream);
        copy(data.ranges.data(), view.tile_ranges, data.ranges.size() * sizeof(uint2), raw.stream);
        if (raw.contributor_masks) {
            std::vector<unsigned> positions;
            if (raw.contributor_positions) {
                positions.resize(raw.n_instances);
                copy(positions.data(), raw.contributor_positions, positions.size() * sizeof(unsigned), raw.stream);
            }
            std::vector<unsigned> visible_ids;
            if (raw.sorted_indices_are_work_indices && raw.visible_indices) {
                visible_ids.resize(raw.n_visible);
                copy(visible_ids.data(), raw.visible_indices, visible_ids.size() * sizeof(unsigned), raw.stream);
            }
            std::vector<unsigned char> masks(raw.n_instances);
            copy(masks.data(), raw.contributor_masks, masks.size(), raw.stream);
            if (cudaStreamSynchronize(raw.stream) != cudaSuccess)
                throw std::runtime_error("Could not synchronize contributor capture");
            for (size_t tile = 0; tile < data.ranges.size(); ++tile) {
                const auto range = data.ranges[tile];
                for (unsigned i = range.x; i < range.y; ++i) {
                    if (masks[i]) {
                        const unsigned pos = raw.contributor_positions ? positions[i] : (i - range.x);
                        const unsigned prim_id = (raw.sorted_indices_are_work_indices && !visible_ids.empty())
                                                     ? visible_ids[data.indices[i]]
                                                     : data.indices[i];
                        data.contributors.push_back({static_cast<unsigned>(tile), pos, prim_id, masks[i]});
                    }
                }
            }
        }
        if (cudaStreamSynchronize(raw.stream) != cudaSuccess)
            throw std::runtime_error("Could not synchronize renderer capture");
        return data;
    }

    TEST(FastGSForwardMask, CulledCompactedRenderMatchesUnculledRender) {
        constexpr size_t count = 259;
        auto means = Tensor::empty({count, 3}, Device::CPU);
        auto rotations = Tensor::zeros({count, 4}, Device::CPU);
        auto scales = Tensor::full({count, 3}, -3.2f, Device::CPU);
        for (size_t i = 0; i < count; ++i) {
            means.ptr<float>()[3 * i] = (static_cast<int>(i % 13) - 6) * 0.1f;
            means.ptr<float>()[3 * i + 1] = (static_cast<int>((i / 13) % 11) - 5) * 0.1f;
            means.ptr<float>()[3 * i + 2] = 0.001f * i;
            rotations.ptr<float>()[4 * i] = 1.0f;
            if (i % 17 == 0)
                scales.ptr<float>()[3 * i] = scales.ptr<float>()[3 * i + 1] = -0.2f;
        }
        SplatData model(0, means.cuda(), Tensor::full({count, 1, 3}, 0.3f, Device::CUDA),
                        Tensor::zeros({count, 0, 3}, Device::CUDA), scales.cuda(), rotations.cuda(),
                        Tensor::full({count}, 1.0f, Device::CUDA), 1.0f);
        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.0f;
        Camera camera(Tensor::eye(3, Device::CUDA), translation.cuda(), 60.0f, 61.0f, 32.0f, 31.0f,
                      Tensor{}, Tensor{}, CameraModelType::PINHOLE, "mask", "", std::filesystem::path{}, 65, 63, 0);
        for (bool mip : {false, true}) {
            for (bool tile : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "mip=" << mip << " tile=" << tile);
                const auto culled = capture(camera, model, 0, mip, tile);
                const auto reference = capture(camera, model, 1, mip, tile);
                ASSERT_FALSE(culled.contributors.empty());
                EXPECT_EQ(culled.last, reference.last);
                EXPECT_EQ(culled.contributors, reference.contributors);
                for (size_t channel = 0; channel < culled.images.size(); ++channel) {
                    ASSERT_EQ(culled.images[channel].numel(), reference.images[channel].numel());
                    EXPECT_EQ(std::memcmp(culled.images[channel].data_ptr(), reference.images[channel].data_ptr(),
                                          culled.images[channel].numel() * sizeof(float)),
                              0)
                        << "channel=" << channel;
                }
                // Compaction keeps each tile's surviving entries in their original order.
                for (size_t i = 1; i < culled.contributors.size(); ++i) {
                    const auto& previous = culled.contributors[i - 1];
                    const auto& entry = culled.contributors[i];
                    if (entry[0] == previous[0])
                        EXPECT_LT(previous[1], entry[1]);
                }
                for (const auto& entry : culled.contributors) {
                    ASSERT_LT(entry[2], count);
                    EXPECT_NE(entry[3], 0u);
                }
                const auto negative = capture(camera, model, 2, mip, tile);
                EXPECT_NE(culled.last, negative.last);
                EXPECT_TRUE(std::all_of(negative.last.begin(), negative.last.end(), [](unsigned value) { return value == 0; }));
            }
        }
    }

    TEST(FastGSForwardMask, LiveRenderPreservesIdsAboveTwentyFourBits) {
        constexpr size_t count = (size_t{1} << 24) + 3;
        auto means = Tensor::full({count, 3}, -100.0f, Device::CUDA);
        auto rotations = Tensor::zeros({count, 4}, Device::CUDA);
        const float visible_means[] = {-0.05f, 0.0f, 0.0f, 0.05f, 0.0f, 0.1f};
        const float visible_rotations[] = {1, 0, 0, 0, 1, 0, 0, 0};
        ASSERT_EQ(cudaMemcpy(means.ptr<float>() + 3 * (count - 2), visible_means, sizeof(visible_means), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(rotations.ptr<float>() + 4 * (count - 2), visible_rotations, sizeof(visible_rotations), cudaMemcpyHostToDevice), cudaSuccess);
        SplatData model(0, std::move(means), Tensor::full({count, 1, 3}, 0.3f, Device::CUDA),
                        Tensor::zeros({count, 0, 3}, Device::CUDA), Tensor::full({count, 3}, -2.0f, Device::CUDA), std::move(rotations),
                        Tensor::full({count}, 0.0f, Device::CUDA), 1.0f);
        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.0f;
        Camera camera(Tensor::eye(3, Device::CUDA), translation.cuda(), 60.0f, 61.0f, 32.0f, 31.0f,
                      Tensor{}, Tensor{}, CameraModelType::PINHOLE, "large_ids", "", std::filesystem::path{}, 65, 63, 0);
        const auto compact = capture(camera, model, 0, false, false);
        const auto reference = capture(camera, model, 1, false, false);
        ASSERT_FALSE(compact.contributors.empty());
        EXPECT_EQ(compact.contributors, reference.contributors);
        EXPECT_EQ(compact.last, reference.last);
        for (const auto& entry : compact.contributors)
            EXPECT_TRUE(entry[2] == count - 2 || entry[2] == count - 1);
    }

    TEST(FastGSForwardMask, HalfWarpBackwardMatchesUnculledGradients) {
        constexpr size_t count = 320;
        constexpr int width = 65;
        constexpr int height = 63;

        auto make_model = []() {
            auto means = Tensor::empty({count, 3}, Device::CPU);
            auto rotations = Tensor::zeros({count, 4}, Device::CPU);
            auto scales = Tensor::full({count, 3}, -3.6f, Device::CPU);
            auto sh0 = Tensor::empty({count, 1, 3}, Device::CPU);
            auto shN = Tensor::empty({count, 15, 3}, Device::CPU);
            auto opacity = Tensor::empty({count}, Device::CPU);
            for (size_t i = 0; i < count; ++i) {
                means.ptr<float>()[3 * i] = (static_cast<int>(i % 16) - 7.5f) * 0.09f;
                means.ptr<float>()[3 * i + 1] = (static_cast<int>((i / 16) % 20) - 9.5f) * 0.08f;
                means.ptr<float>()[3 * i + 2] = 0.002f * static_cast<float>(i);
                rotations.ptr<float>()[4 * i] = 1.0f;
                rotations.ptr<float>()[4 * i + 1] = 0.05f * std::sin(static_cast<float>(i));
                rotations.ptr<float>()[4 * i + 2] = 0.04f * std::cos(static_cast<float>(i));
                if (i % 9 == 0) {
                    scales.ptr<float>()[3 * i] = -2.2f;
                    scales.ptr<float>()[3 * i + 1] = -2.4f;
                }
                for (int c = 0; c < 3; ++c)
                    sh0.ptr<float>()[3 * i + c] = 0.1f + 0.05f * static_cast<float>((i + c) % 7);
                for (size_t k = 0; k < 45; ++k)
                    shN.ptr<float>()[45 * i + k] = 0.01f * std::sin(static_cast<float>(i * 7 + k));
                opacity.ptr<float>()[i] = -0.3f + 0.15f * static_cast<float>(i % 11);
            }
            SplatData model(3, means.cuda(), sh0.cuda(), shN.cuda(), scales.cuda(), rotations.cuda(), opacity.cuda(),
                            1.0f);
            model.set_active_sh_degree(3);
            model._densification_info = Tensor::zeros({2, count}, Device::CUDA);
            return model;
        };

        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.0f;
        Camera camera(Tensor::eye(3, Device::CUDA), translation.cuda(), 60.0f, 61.0f, 32.0f, 31.0f,
                      Tensor{}, Tensor{}, CameraModelType::PINHOLE, "bwd_parity", "", std::filesystem::path{},
                      width, height, 0);

        auto grad_image_cpu = Tensor::empty({3, static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        for (size_t i = 0; i < grad_image_cpu.numel(); ++i)
            grad_image_cpu.ptr<float>()[i] = 0.01f * std::sin(static_cast<float>(i) * 0.13f);
        const Tensor grad_image = grad_image_cpu.cuda();

        auto error_map_cpu = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        auto edge_map_cpu = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        for (size_t i = 0; i < error_map_cpu.numel(); ++i) {
            error_map_cpu.ptr<float>()[i] = 0.25f + 0.5f * std::abs(std::cos(static_cast<float>(i) * 0.07f));
            edge_map_cpu.ptr<float>()[i] = 0.1f + 0.9f * std::abs(std::sin(static_cast<float>(i) * 0.11f));
        }
        const Tensor error_map = error_map_cpu.cuda();
        const Tensor edge_map = edge_map_cpu.cuda();
        auto bg = Tensor::full({3}, 0.1f, Device::CUDA);

        struct BackwardCapture {
            std::array<Tensor, 6> param_grads;
            Tensor dens_info;
            Tensor edge_score;
            Tensor blend_peak;
        };

        auto run_backward = [&](const int mode, const bool with_edge) -> BackwardCapture {
            const CullMode culling(mode);
            SplatData model = make_model();
            AdamConfig cfg{.lr = 1e-3f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-15, .sh_warmup = false};
            AdamOptimizer opt(model, cfg);
            opt.allocate_gradients();
            for (const auto type : AdamOptimizer::all_param_types())
                (void)opt.get_grad(type);
            opt.zero_grad(0);

            auto fwd = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, false);
            if (!fwd)
                throw std::runtime_error(lfs::format_for_developer(fwd.error()));

            Tensor edge_score = Tensor::zeros({count}, Device::CUDA);
            Tensor blend_peak = Tensor::zeros({count}, Device::CUDA);
            FastGSFusedExtraGradients extra;
            extra.blend_peak = blend_peak.ptr<float>();
            if (with_edge) {
                extra.edge_weight_map = edge_map.ptr<float>();
                extra.edge_score_out = edge_score.ptr<float>();
            }
            fast_rasterize_backward(fwd->second, grad_image, model, opt, {}, error_map,
                                    DensificationType::MRNF, /*iteration=*/1, extra, {}, {},
                                    /*defer_optimizer_step=*/true);
            if (cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("cudaDeviceSynchronize failed");

            BackwardCapture out;
            const auto types = AdamOptimizer::all_param_types();
            for (size_t i = 0; i < types.size(); ++i)
                out.param_grads[i] = opt.get_grad(types[i]).to(Device::CPU).contiguous();
            out.dens_info = model._densification_info.to(Device::CPU).contiguous();
            out.edge_score = edge_score.to(Device::CPU).contiguous();
            out.blend_peak = blend_peak.to(Device::CPU).contiguous();
            return out;
        };

        auto expect_close = [](const Tensor& a, const Tensor& b, const char* label) {
            ASSERT_EQ(a.numel(), b.numel()) << label;
            const float* pa = a.ptr<float>();
            const float* pb = b.ptr<float>();
            float max_abs = 0.0f;
            float max_rel = 0.0f;
            float max_mag = 0.0f;
            for (size_t i = 0; i < a.numel(); ++i) {
                ASSERT_TRUE(std::isfinite(pa[i]) && std::isfinite(pb[i])) << label << " i=" << i;
                max_mag = std::max(max_mag, std::max(std::abs(pa[i]), std::abs(pb[i])));
            }
            const float rel_floor = std::max(1e-6f, 1e-2f * max_mag);
            for (size_t i = 0; i < a.numel(); ++i) {
                const float diff = std::abs(pa[i] - pb[i]);
                const float mag = std::max(std::abs(pa[i]), std::abs(pb[i]));
                max_abs = std::max(max_abs, diff);
                if (mag > rel_floor)
                    max_rel = std::max(max_rel, diff / mag);
            }
            EXPECT_GT(max_mag, 0.0f) << label << " must be non-trivial";
            EXPECT_LE(max_abs, 1e-5f * max_mag) << label << " max_abs=" << max_abs << " max_mag=" << max_mag;
            EXPECT_LE(max_rel, 1e-4f) << label << " max_rel=" << max_rel;
        };

        constexpr const char* kParamNames[6] = {"means", "sh0", "shN", "scaling", "rotation", "opacity"};
        for (const bool with_edge : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "with_edge=" << with_edge);
            const auto dual_issue = run_backward(0, with_edge);
            const auto reference = run_backward(1, with_edge);
            for (size_t i = 0; i < 6; ++i)
                expect_close(dual_issue.param_grads[i], reference.param_grads[i], kParamNames[i]);
            expect_close(dual_issue.dens_info, reference.dens_info, "densification_info");
            expect_close(dual_issue.blend_peak, reference.blend_peak, "blend_peak");
            if (with_edge)
                expect_close(dual_issue.edge_score, reference.edge_score, "edge_score");
        }
    }

    TEST(FastGSForwardMask, SparseRenderedOnlyBackwardMatchesDenseAndPreservesUntouched) {
        // 320 primitives span two 256-splat bound blocks: half in front of the camera
        // (contributing) and half behind the camera (invisible / untouched).
        constexpr int width = 64;
        constexpr int height = 64;
        constexpr size_t count = 320;

        struct GenericMode {
            const bool previous = fast_lfs::rasterization::force_generic_preprocess_for_testing();
            explicit GenericMode(bool force) {
                fast_lfs::rasterization::set_force_generic_preprocess_for_testing(force);
            }
            ~GenericMode() { fast_lfs::rasterization::set_force_generic_preprocess_for_testing(previous); }
        };

        auto make_model = [&](const bool zero_shN, const bool quantize_shN) {
            auto means = Tensor::zeros({count, 3}, Device::CPU);
            auto scales = Tensor::full({count, 3}, -2.8f, Device::CPU);
            auto rotations = Tensor::zeros({count, 4}, Device::CPU);
            auto sh0 = Tensor::zeros({count, 1, 3}, Device::CPU);
            auto shN = Tensor::zeros({count, 15, 3}, Device::CPU);
            auto opacity = Tensor::zeros({count}, Device::CPU);
            for (size_t i = 0; i < count; ++i) {
                const bool behind = (i % 2 == 1);
                means.ptr<float>()[3 * i] = -0.6f + 0.08f * static_cast<float>((i / 2) % 16);
                means.ptr<float>()[3 * i + 1] = -0.6f + 0.12f * static_cast<float>(((i / 2) / 16) % 10);
                means.ptr<float>()[3 * i + 2] = behind ? -6.0f : (0.1f + 0.005f * static_cast<float>(i % 20));
                rotations.ptr<float>()[4 * i] = 1.0f;
                for (int c = 0; c < 3; ++c)
                    sh0.ptr<float>()[3 * i + c] = 0.2f + 0.04f * static_cast<float>((i + c) % 5);
                if (!zero_shN) {
                    for (size_t k = 0; k < 45; ++k)
                        shN.ptr<float>()[45 * i + k] = 0.05f * std::sin(static_cast<float>(i * 5 + k));
                }
                opacity.ptr<float>()[i] = 0.8f;
            }
            SplatData model(3, means.cuda(), sh0.cuda(), shN.cuda(), scales.cuda(), rotations.cuda(), opacity.cuda(),
                            1.0f);
            model.set_active_sh_degree(3);
            if (quantize_shN)
                lfs::training::sh_value::apply_shN_value_quant(model);
            return model;
        };

        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.0f;
        Camera camera(Tensor::eye(3, Device::CUDA), translation.cuda(), 60.0f, 60.0f, 32.0f, 32.0f,
                      Tensor{}, Tensor{}, CameraModelType::PINHOLE, "sparse_bwd", "", std::filesystem::path{},
                      width, height, 0);
        auto grad_image_cpu = Tensor::empty({3, static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        for (size_t i = 0; i < grad_image_cpu.numel(); ++i)
            grad_image_cpu.ptr<float>()[i] = 0.02f * std::sin(static_cast<float>(i) * 0.17f);
        const Tensor grad_image = grad_image_cpu.cuda();
        auto bg = Tensor::full({3}, 0.1f, Device::CUDA);

        auto run_steps = [&](const bool force_generic, const bool zero_shN, const bool quantize_shN,
                             const float lr, const int n_steps, const bool check_zero_allocs) {
            const GenericMode mode(force_generic);
            SplatData model = make_model(zero_shN, quantize_shN);
            const Tensor init_means = model.means().to(Device::CPU).contiguous();
            const Tensor init_shN = model.shN_canonical().to(Device::CPU).contiguous();

            AdamConfig cfg{.lr = lr, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .sh_warmup = false};
            AdamOptimizer opt(model, cfg);
            opt.allocate_gradients();

            Tensor rendered_count = Tensor::zeros({count}, Device::CUDA);
            Tensor scale_loss = Tensor::zeros({1}, Device::CUDA);
            Tensor erank_loss = Tensor::zeros({1}, Device::CUDA);
            Tensor dc_loss = Tensor::zeros({1}, Device::CUDA);
            Tensor sh_rest_loss = Tensor::zeros({1}, Device::CUDA);

            for (int step = 1; step <= n_steps; ++step) {
                auto fwd = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, false);
                if (!fwd)
                    throw std::runtime_error(lfs::format_for_developer(fwd.error()));
                FastGSFusedExtraGradients extra;
                extra.reg_rendered_only = true;
                extra.rendered_count = rendered_count.ptr<float>();
                extra.scale_reg_weight = 0.01f;
                extra.scale_reg_log = true;
                extra.scale_reg_normalizer = 1.0f;
                extra.erank_reg_weight = 0.001f;
                extra.dc_reg_weight = 0.001f;
                extra.sh_rest_reg_weight = 0.1f;
                if (step == n_steps) {
                    scale_loss.zero_();
                    erank_loss.zero_();
                    dc_loss.zero_();
                    sh_rest_loss.zero_();
                    extra.scale_reg_loss_out = scale_loss.ptr<float>();
                    extra.erank_reg_loss_out = erank_loss.ptr<float>();
                    extra.dc_reg_loss_out = dc_loss.ptr<float>();
                    extra.sh_rest_reg_loss_out = sh_rest_loss.ptr<float>();
                }
                const auto snap = alloc_counter::snapshot();
                fast_rasterize_backward(fwd->second, grad_image, model, opt, {}, {},
                                        DensificationType::None, step, extra, {}, {}, false);
                if (check_zero_allocs && step == n_steps) {
                    EXPECT_EQ(alloc_counter::delta_since(snap), 0u);
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("cudaDeviceSynchronize failed");

            struct Out {
                Tensor means, sh0, shN, scaling, rotation, opacity, rendered_count, init_means, init_shN;
                Tensor shN_bounds;
                float scale_loss, erank_loss, dc_loss, sh_rest_loss;
            };
            Out out;
            out.means = model.means().to(Device::CPU).contiguous();
            out.sh0 = model.sh0().to(Device::CPU).contiguous();
            out.shN = model.shN_canonical().to(Device::CPU).contiguous();
            out.scaling = model.scaling_raw().to(Device::CPU).contiguous();
            out.rotation = model.rotation_raw().to(Device::CPU).contiguous();
            out.opacity = model.opacity_raw().to(Device::CPU).contiguous();
            out.rendered_count = rendered_count.to(Device::CPU).contiguous();
            out.init_means = init_means;
            out.init_shN = init_shN;
            if (model.shN_value_quantized())
                out.shN_bounds = model.shN_value_bounds().to(Device::CPU).contiguous();
            out.scale_loss = scale_loss.to(Device::CPU).item<float>();
            out.erank_loss = erank_loss.to(Device::CPU).item<float>();
            out.dc_loss = dc_loss.to(Device::CPU).item<float>();
            out.sh_rest_loss = sh_rest_loss.to(Device::CPU).item<float>();
            return out;
        };

        // 1. Step-1 parity against dense generic path on contributing splats, while
        //    untouched (behind-camera) splats stay exact and zero-alloc holds in steady state.
        const auto sparse = run_steps(/*force_generic=*/false, /*zero_shN=*/true, /*quantize_shN=*/true,
                                      /*lr=*/5e-3f, /*n_steps=*/3, /*check_zero_allocs=*/true);
        const auto dense = run_steps(/*force_generic=*/true, /*zero_shN=*/true, /*quantize_shN=*/true,
                                     /*lr=*/5e-3f, /*n_steps=*/1, /*check_zero_allocs=*/false);
        const auto sparse1 = run_steps(/*force_generic=*/false, /*zero_shN=*/true, /*quantize_shN=*/true,
                                       /*lr=*/5e-3f, /*n_steps=*/1, /*check_zero_allocs=*/false);

        int contributing = 0;
        int untouched = 0;
        for (size_t i = 0; i < count; ++i) {
            const float rc_s = sparse1.rendered_count.ptr<float>()[i];
            const float rc_d = dense.rendered_count.ptr<float>()[i];
            EXPECT_FLOAT_EQ(rc_s, rc_d) << "rendered_count mismatch at " << i;
            if (rc_s > 0.0f) {
                ++contributing;
                for (int c = 0; c < 3; ++c) {
                    EXPECT_NEAR(sparse1.means.ptr<float>()[3 * i + c], dense.means.ptr<float>()[3 * i + c], 2e-5f);
                    EXPECT_NEAR(sparse1.sh0.ptr<float>()[3 * i + c], dense.sh0.ptr<float>()[3 * i + c], 2e-5f);
                    EXPECT_NEAR(sparse1.scaling.ptr<float>()[3 * i + c], dense.scaling.ptr<float>()[3 * i + c], 2e-5f);
                }
                for (int c = 0; c < 4; ++c)
                    EXPECT_NEAR(sparse1.rotation.ptr<float>()[4 * i + c], dense.rotation.ptr<float>()[4 * i + c], 2e-5f);
                EXPECT_NEAR(sparse1.opacity.ptr<float>()[i], dense.opacity.ptr<float>()[i], 2e-5f);
                for (size_t k = 0; k < 45; ++k) {
                    EXPECT_NEAR(sparse1.shN.ptr<float>()[45 * i + k], dense.shN.ptr<float>()[45 * i + k], 1e-4f);
                }
            } else {
                ++untouched;
                for (int c = 0; c < 3; ++c)
                    EXPECT_FLOAT_EQ(sparse.means.ptr<float>()[3 * i + c], sparse.init_means.ptr<float>()[3 * i + c]);
                // Untouched zero-initialized q16 SH-rest cells stay at zero (within float32 ULP of decode).
                for (size_t k = 0; k < 45; ++k)
                    EXPECT_NEAR(sparse.shN.ptr<float>()[45 * i + k], 0.0f, 1e-8f);
            }
        }
        EXPECT_GT(contributing, 0);
        EXPECT_GT(untouched, 0);
        EXPECT_TRUE(std::isfinite(sparse.scale_loss) && std::isfinite(sparse.erank_loss));
        EXPECT_TRUE(std::isfinite(sparse.dc_loss) && std::isfinite(sparse.sh_rest_loss));

        // 2. Large LR forces q16 SH-value overflow beyond [-1, +1] and triggers post-rebound
        //    without corrupting untouched non-zero SH-rest splats in the same 256-splat block.
        const auto overflow = run_steps(/*force_generic=*/false, /*zero_shN=*/false, /*quantize_shN=*/true,
                                        /*lr=*/1.5f, /*n_steps=*/2, /*check_zero_allocs=*/false);
        ASSERT_TRUE(overflow.shN_bounds.is_valid());
        bool widened_past_one = false;
        for (size_t b = 0; b < overflow.shN_bounds.shape()[0]; ++b) {
            const float lo = overflow.shN_bounds.ptr<float>()[2 * b + 0];
            const float hi = overflow.shN_bounds.ptr<float>()[2 * b + 1];
            if (lo < -1.5f && hi > 1.5f)
                widened_past_one = true;
        }
        EXPECT_TRUE(widened_past_one) << "expected q16 sh_value_bounds to expand after overflow";
        for (size_t i = 0; i < count; ++i) {
            if (overflow.rendered_count.ptr<float>()[i] == 0.0f) {
                for (size_t k = 0; k < 45; ++k) {
                    EXPECT_NEAR(overflow.shN.ptr<float>()[45 * i + k],
                                overflow.init_shN.ptr<float>()[45 * i + k], 2e-4f)
                        << "untouched q16 SH-rest corrupted at prim=" << i << " k=" << k;
                }
            }
        }
    }

    TEST(FastGSForwardMask, SparseLazyCatchUpMatchesDenseAcrossAlternatingViews) {
        constexpr int width = 64;
        constexpr int height = 64;
        constexpr size_t count = 320;

        struct GenericMode {
            const bool previous = fast_lfs::rasterization::force_generic_preprocess_for_testing();
            explicit GenericMode(bool force) {
                fast_lfs::rasterization::set_force_generic_preprocess_for_testing(force);
            }
            ~GenericMode() { fast_lfs::rasterization::set_force_generic_preprocess_for_testing(previous); }
        };

        auto make_model = [&](const int sh_degree) {
            auto means = Tensor::zeros({count, 3}, Device::CPU);
            auto scales = Tensor::zeros({count, 3}, Device::CPU);
            auto rotations = Tensor::zeros({count, 4}, Device::CPU);
            auto sh0 = Tensor::zeros({count, 1, 3}, Device::CPU);
            auto shN = Tensor::zeros({count, 15, 3}, Device::CPU);
            auto opacity = Tensor::full({count}, 0.8f, Device::CPU);
            for (size_t i = 0; i < count; ++i) {
                const bool group_b = (i >= count / 2);
                const size_t local = i % (count / 2);
                means.ptr<float>()[3 * i] = (group_b ? 8.0f : -8.0f) - 0.5f + 0.07f * static_cast<float>(local % 16);
                means.ptr<float>()[3 * i + 1] = -0.5f + 0.1f * static_cast<float>((local / 16) % 10);
                means.ptr<float>()[3 * i + 2] = 0.1f + 0.005f * static_cast<float>(local % 20);
                // Non-degenerate anisotropic scales so rotation has genuine gradients
                // (exact spheres have zero analytical rotation gradient -> 0/0 noise at eps=1e-15).
                scales.ptr<float>()[3 * i + 0] = -2.8f;
                scales.ptr<float>()[3 * i + 1] = -2.5f;
                scales.ptr<float>()[3 * i + 2] = -3.1f;
                rotations.ptr<float>()[4 * i] = 1.0f;
                for (int c = 0; c < 3; ++c)
                    sh0.ptr<float>()[3 * i + c] = (i % 11 == 0) ? 2.1f : (0.2f + 0.04f * static_cast<float>((i + c) % 5));
                if (sh_degree > 0) {
                    for (size_t k = 0; k < 45; ++k)
                        shN.ptr<float>()[45 * i + k] = 0.08f * std::sin(static_cast<float>(i * 7 + k));
                }
            }
            SplatData model(sh_degree, means.cuda(), sh0.cuda(),
                            sh_degree > 0 ? shN.cuda() : Tensor::empty({count, 0, 3}, Device::CUDA),
                            scales.cuda(), rotations.cuda(), opacity.cuda(), 1.0f);
            model.set_active_sh_degree(sh_degree);
            if (sh_degree > 0)
                lfs::training::sh_value::apply_shN_value_quant(model);
            return model;
        };

        auto make_cam = [&](const float tx, const char* name) {
            auto translation = Tensor::zeros({3}, Device::CPU);
            translation.ptr<float>()[0] = tx;
            translation.ptr<float>()[2] = 3.0f;
            return Camera(Tensor::eye(3, Device::CUDA), translation.cuda(), 60.0f, 60.0f, 32.0f, 32.0f,
                          Tensor{}, Tensor{}, CameraModelType::PINHOLE, name, "", std::filesystem::path{},
                          width, height, 0);
        };
        Camera cam_a = make_cam(8.0f, "cam_a");
        Camera cam_b = make_cam(-8.0f, "cam_b");

        auto grad_image_cpu = Tensor::empty({3, static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        for (size_t i = 0; i < grad_image_cpu.numel(); ++i)
            grad_image_cpu.ptr<float>()[i] = 0.015f * std::sin(static_cast<float>(i) * 0.19f);
        const Tensor grad_image = grad_image_cpu.cuda();
        auto bg = Tensor::full({3}, 0.1f, Device::CUDA);

        // Schedule: cam_a (1), cam_b (2..6 -> 5 missed steps for group A), cam_a (7), cam_b (8), cam_a (9).
        constexpr std::array<int, 9> kCamSchedule = {0, 1, 1, 1, 1, 1, 0, 1, 0};

        struct RunOut {
            Tensor means, sh0, shN, scaling, rotation, opacity, rendered_a;
        };
        auto run_schedule = [&](const bool force_generic, const int sh_degree) -> RunOut {
            const GenericMode mode(force_generic);
            SplatData model = make_model(sh_degree);
            AdamConfig cfg{.lr = 1e-3f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-15, .sh_warmup = false};
            AdamOptimizer opt(model, cfg);
            opt.allocate_gradients();

            Tensor rendered_a = Tensor::zeros({count}, Device::CUDA);
            for (size_t s = 0; s < kCamSchedule.size(); ++s) {
                Camera& cam = (kCamSchedule[s] == 0) ? cam_a : cam_b;
                auto fwd = fast_rasterize_forward(cam, model, bg, 0, 0, 0, 0, false, {}, false, false);
                if (!fwd)
                    throw std::runtime_error(lfs::format_for_developer(fwd.error()));
                FastGSFusedExtraGradients extra;
                extra.reg_rendered_only = true;
                extra.dc_reg_weight = 0.001f;
                extra.sh_rest_reg_weight = sh_degree > 0 ? 0.375f : 0.0f;
                if (s == 0)
                    extra.rendered_count = rendered_a.ptr<float>();
                fast_rasterize_backward(fwd->second, grad_image, model, opt, {}, {},
                                        DensificationType::None, static_cast<int>(s + 1), extra, {}, {}, false);
            }
            if (!force_generic) {
                const float sh_rest_w = sh_degree > 0 ? 0.375f : 0.0f;
                fast_rasterize_flush_lazy_adam(model, opt, 0.001f, sh_rest_w);
                // Second flush at the same step must be an exact no-op.
                fast_rasterize_flush_lazy_adam(model, opt, 0.001f, sh_rest_w);
            }
            if (cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("cudaDeviceSynchronize failed");

            return RunOut{
                .means = model.means().to(Device::CPU).contiguous(),
                .sh0 = model.sh0().to(Device::CPU).contiguous(),
                .shN = sh_degree > 0 ? model.shN_canonical().to(Device::CPU).contiguous() : Tensor{},
                .scaling = model.scaling_raw().to(Device::CPU).contiguous(),
                .rotation = model.rotation_raw().to(Device::CPU).contiguous(),
                .opacity = model.opacity_raw().to(Device::CPU).contiguous(),
                .rendered_a = rendered_a.to(Device::CPU).contiguous(),
            };
        };

        // 1. SH-degree 0: geometry + sh0 (including invisible dc_reg + momentum decay) must match
        //    dense tightly across alternating views.
        {
            const auto sparse0 = run_schedule(/*force_generic=*/false, /*sh_degree=*/0);
            const auto dense0 = run_schedule(/*force_generic=*/true, /*sh_degree=*/0);
            float m_diff = 0.0f, sh0_diff = 0.0f, s_diff = 0.0f, r_diff = 0.0f, o_diff = 0.0f;
            for (size_t i = 0; i < count; ++i) {
                for (int c = 0; c < 3; ++c) {
                    m_diff = std::max(m_diff, std::abs(sparse0.means.ptr<float>()[3 * i + c] - dense0.means.ptr<float>()[3 * i + c]));
                    sh0_diff = std::max(sh0_diff, std::abs(sparse0.sh0.ptr<float>()[3 * i + c] - dense0.sh0.ptr<float>()[3 * i + c]));
                    s_diff = std::max(s_diff, std::abs(sparse0.scaling.ptr<float>()[3 * i + c] - dense0.scaling.ptr<float>()[3 * i + c]));
                }
                for (int c = 0; c < 4; ++c)
                    r_diff = std::max(r_diff, std::abs(sparse0.rotation.ptr<float>()[4 * i + c] - dense0.rotation.ptr<float>()[4 * i + c]));
                o_diff = std::max(o_diff, std::abs(sparse0.opacity.ptr<float>()[i] - dense0.opacity.ptr<float>()[i]));
            }
            EXPECT_LT(m_diff, 5e-5f) << "sh0-only max_means_diff=" << m_diff;
            EXPECT_LT(sh0_diff, 5e-5f) << "sh0-only max_sh0_diff=" << sh0_diff;
            EXPECT_LT(s_diff, 5e-5f) << "sh0-only max_scale_diff=" << s_diff;
            EXPECT_LT(r_diff, 5e-5f) << "sh0-only max_rot_diff=" << r_diff;
            EXPECT_LT(o_diff, 5e-5f) << "sh0-only max_opa_diff=" << o_diff;
        }

        // 2. SH-degree 3: shN uses lazy catch-up across the 5 missed steps while geometry + sh0
        //    stay exact every step.
        const auto sparse = run_schedule(/*force_generic=*/false, /*sh_degree=*/3);
        const auto dense = run_schedule(/*force_generic=*/true, /*sh_degree=*/3);

        int checked_a = 0;
        float max_means_diff = 0.0f;
        float max_sh0_diff = 0.0f;
        float max_shN_diff = 0.0f;
        float max_scale_diff = 0.0f;
        float max_rot_diff = 0.0f;
        float max_opa_diff = 0.0f;
        for (size_t i = 0; i < count / 2; ++i) {
            if (sparse.rendered_a.ptr<float>()[i] <= 0.0f)
                continue;
            ++checked_a;
            for (int c = 0; c < 3; ++c) {
                max_means_diff = std::max(max_means_diff,
                                          std::abs(sparse.means.ptr<float>()[3 * i + c] - dense.means.ptr<float>()[3 * i + c]));
                max_sh0_diff = std::max(max_sh0_diff,
                                        std::abs(sparse.sh0.ptr<float>()[3 * i + c] - dense.sh0.ptr<float>()[3 * i + c]));
                max_scale_diff = std::max(max_scale_diff,
                                          std::abs(sparse.scaling.ptr<float>()[3 * i + c] - dense.scaling.ptr<float>()[3 * i + c]));
            }
            for (int c = 0; c < 4; ++c) {
                max_rot_diff = std::max(max_rot_diff,
                                        std::abs(sparse.rotation.ptr<float>()[4 * i + c] - dense.rotation.ptr<float>()[4 * i + c]));
            }
            max_opa_diff = std::max(max_opa_diff,
                                    std::abs(sparse.opacity.ptr<float>()[i] - dense.opacity.ptr<float>()[i]));
            for (size_t k = 0; k < 45; ++k) {
                max_shN_diff = std::max(max_shN_diff,
                                        std::abs(sparse.shN.ptr<float>()[45 * i + k] - dense.shN.ptr<float>()[45 * i + k]));
            }
        }
        EXPECT_GT(checked_a, 20);
        // Geometry + sh0 are updated every step (minor second-order coupling through shN color
        // when group A re-enters view at step 7); shN uses closed-form lazy catch-up.
        EXPECT_LT(max_means_diff, 1e-3f) << "max_means_diff=" << max_means_diff;
        EXPECT_LT(max_sh0_diff, 1e-3f) << "max_sh0_diff=" << max_sh0_diff;
        EXPECT_LT(max_scale_diff, 1.5e-3f) << "max_scale_diff=" << max_scale_diff;
        EXPECT_LT(max_rot_diff, 1e-3f) << "max_rot_diff=" << max_rot_diff;
        EXPECT_LT(max_opa_diff, 2e-3f) << "max_opa_diff=" << max_opa_diff;
        EXPECT_LT(max_shN_diff, 3e-3f) << "max_shN_diff=" << max_shN_diff;
    }

    TEST(FastGSForwardMask, SubtileBackwardMatchesUnculledReferenceAcrossModes) {
        constexpr int width = 77;
        constexpr int height = 61;
        constexpr size_t count = 320;

        auto make_model = [&]() {
            auto means = Tensor::zeros({count, 3}, Device::CPU);
            auto scales = Tensor::zeros({count, 3}, Device::CPU);
            auto rotations = Tensor::zeros({count, 4}, Device::CPU);
            auto sh0 = Tensor::zeros({count, 1, 3}, Device::CPU);
            auto shN = Tensor::zeros({count, 0, 3}, Device::CPU);
            auto opacity = Tensor::zeros({count}, Device::CPU);
            for (size_t i = 0; i < count; ++i) {
                const float u = static_cast<float>(i % 20) / 19.0f;
                const float v = static_cast<float>((i / 20) % 16) / 15.0f;
                means.ptr<float>()[3 * i + 0] = (u - 0.5f) * 2.4f;
                means.ptr<float>()[3 * i + 1] = (v - 0.5f) * 2.0f;
                means.ptr<float>()[3 * i + 2] = 0.05f * static_cast<float>(i % 13);
                // Mix small single-subtile splats and large multi-subtile splats.
                const float s_base = (i % 7 == 0) ? -1.1f : -2.2f;
                scales.ptr<float>()[3 * i + 0] = s_base;
                scales.ptr<float>()[3 * i + 1] = s_base + 0.3f;
                scales.ptr<float>()[3 * i + 2] = s_base - 0.25f;
                rotations.ptr<float>()[4 * i + 0] = 1.0f;
                rotations.ptr<float>()[4 * i + 1] = 0.15f * std::sin(static_cast<float>(i));
                rotations.ptr<float>()[4 * i + 2] = 0.12f * std::cos(static_cast<float>(i));
                for (int c = 0; c < 3; ++c) {
                    const bool overbright = (i % 17 == 0) && (static_cast<size_t>(c) == (i % 3));
                    sh0.ptr<float>()[3 * i + c] = overbright ? 12.0f : (0.25f + 0.1f * static_cast<float>((i + c) % 6));
                }
                opacity.ptr<float>()[i] = 0.6f + 0.2f * static_cast<float>(i % 5);
            }
            return SplatData(0, means.cuda(), sh0.cuda(), shN.cuda(), scales.cuda(), rotations.cuda(), opacity.cuda(),
                             1.0f);
        };

        auto translation = Tensor::zeros({3}, Device::CPU);
        translation.ptr<float>()[2] = 3.2f;
        Camera camera(Tensor::eye(3, Device::CUDA), translation.cuda(), 90.0f, 90.0f,
                      width * 0.5f, height * 0.5f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                      "quad_bwd", "", std::filesystem::path{}, width, height, 0);

        auto grad_cpu = Tensor::empty({3, static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        auto err_cpu = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        auto edge_cpu = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU);
        for (size_t i = 0; i < grad_cpu.numel(); ++i)
            grad_cpu.ptr<float>()[i] = 0.03f * std::sin(static_cast<float>(i) * 0.13f);
        for (size_t i = 0; i < err_cpu.numel(); ++i) {
            err_cpu.ptr<float>()[i] = 0.5f + 0.4f * std::cos(static_cast<float>(i) * 0.11f);
            edge_cpu.ptr<float>()[i] = 0.2f + 0.8f * std::abs(std::sin(static_cast<float>(i) * 0.07f));
        }
        const Tensor grad_image = grad_cpu.cuda();
        const Tensor err_map = err_cpu.cuda();
        const Tensor edge_map = edge_cpu.cuda();
        Tensor bg = Tensor::full({3}, 0.15f, Device::CUDA);

        struct Out {
            Tensor means, sh0, scaling, rotation, opacity, dens, blend_peak, edge_score;
        };
        auto run_case = [&](const int bwd_mode, const DensificationType dens_type,
                            const bool use_blend_peak, const bool use_edge) -> Out {
            fast_lfs::rasterization::set_warp_cull_mode_for_testing(0);
            SplatData model = make_model();
            if (dens_type == DensificationType::MRNF)
                model._densification_info = Tensor::zeros({2, count}, Device::CUDA);
            else if (dens_type == DensificationType::MCMC)
                model._densification_info = Tensor::zeros({count}, Device::CUDA);
            auto fwd = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, false);
            if (!fwd)
                throw std::runtime_error(lfs::format_for_developer(fwd.error()));

            AdamConfig cfg{.lr = 1e-2f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .sh_warmup = false};
            AdamOptimizer opt(model, cfg);
            opt.allocate_gradients();
            for (const auto type : AdamOptimizer::all_param_types())
                (void)opt.get_grad(type);
            opt.zero_grad(0);

            Tensor blend_peak = use_blend_peak ? Tensor::zeros({count}, Device::CUDA) : Tensor{};
            Tensor edge_score = use_edge ? Tensor::zeros({count}, Device::CUDA) : Tensor{};
            FastGSFusedExtraGradients extra;
            extra.blend_peak = use_blend_peak ? blend_peak.ptr<float>() : nullptr;
            extra.edge_weight_map = use_edge ? edge_map.ptr<float>() : nullptr;
            extra.edge_score_out = use_edge ? edge_score.ptr<float>() : nullptr;

            fast_lfs::rasterization::set_warp_cull_mode_for_testing(bwd_mode);
            fast_rasterize_backward(fwd->second, grad_image, model, opt, {},
                                    dens_type != DensificationType::None ? err_map : Tensor{},
                                    dens_type, 1, extra, {}, {}, /*defer_optimizer_step=*/true);
            fast_lfs::rasterization::set_warp_cull_mode_for_testing(0);
            if (cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("cudaDeviceSynchronize failed");

            return Out{
                .means = opt.get_grad(ParamType::Means).to(Device::CPU).contiguous(),
                .sh0 = opt.get_grad(ParamType::Sh0).to(Device::CPU).contiguous(),
                .scaling = opt.get_grad(ParamType::Scaling).to(Device::CPU).contiguous(),
                .rotation = opt.get_grad(ParamType::Rotation).to(Device::CPU).contiguous(),
                .opacity = opt.get_grad(ParamType::Opacity).to(Device::CPU).contiguous(),
                .dens = model._densification_info.is_valid()
                            ? model._densification_info.to(Device::CPU).contiguous()
                            : Tensor{},
                .blend_peak = use_blend_peak ? blend_peak.to(Device::CPU).contiguous() : Tensor{},
                .edge_score = use_edge ? edge_score.to(Device::CPU).contiguous() : Tensor{},
            };
        };

        auto expect_norm_close = [](const Tensor& a, const Tensor& b, const float rel_tol, const char* tag) {
            ASSERT_EQ(a.numel(), b.numel()) << tag;
            float max_diff = 0.0f;
            float max_mag = 0.0f;
            for (size_t i = 0; i < a.numel(); ++i) {
                max_diff = std::max(max_diff, std::abs(a.ptr<float>()[i] - b.ptr<float>()[i]));
                max_mag = std::max(max_mag, std::max(std::abs(a.ptr<float>()[i]), std::abs(b.ptr<float>()[i])));
            }
            EXPECT_LE(max_diff, rel_tol * std::max(1.0f, max_mag)) << tag << " max_diff=" << max_diff << " max_mag=" << max_mag;
        };

        for (const auto dens_type : {DensificationType::MRNF, DensificationType::MCMC, DensificationType::None}) {
            for (const bool use_bp : {true, false}) {
                for (const bool use_edge : {true, false}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "dens=" << static_cast<int>(dens_type) << " bp=" << use_bp << " edge=" << use_edge);
                    const auto sub = run_case(/*bwd_mode=*/0, dens_type, use_bp, use_edge);
                    const auto ref = run_case(/*bwd_mode=*/1, dens_type, use_bp, use_edge);
                    expect_norm_close(sub.means, ref.means, 1e-5f, "means");
                    expect_norm_close(sub.sh0, ref.sh0, 1e-5f, "sh0");
                    expect_norm_close(sub.scaling, ref.scaling, 1e-5f, "scaling");
                    expect_norm_close(sub.rotation, ref.rotation, 1e-5f, "rotation");
                    expect_norm_close(sub.opacity, ref.opacity, 1e-5f, "opacity");
                    if (dens_type != DensificationType::None) {
                        expect_norm_close(sub.dens, ref.dens, 5e-6f, "dens");
                    }
                    if (use_bp) {
                        expect_norm_close(sub.blend_peak, ref.blend_peak, 1e-6f, "blend_peak");
                    }
                    if (use_edge) {
                        expect_norm_close(sub.edge_score, ref.edge_score, 5e-6f, "edge_score");
                    }
                }
            }
        }
    }

    struct GenericPreprocessGuard {
        const bool prev = fast_lfs::rasterization::force_generic_preprocess_for_testing();
        explicit GenericPreprocessGuard(const bool g) {
            fast_lfs::rasterization::set_force_generic_preprocess_for_testing(g);
        }
        ~GenericPreprocessGuard() { fast_lfs::rasterization::set_force_generic_preprocess_for_testing(prev); }
    };

    float logit_f(const float p) { return std::log(p / (1.0f - p)); }

    struct CapturedGrads {
        Tensor means, opacity, scaling, rotation, sh0, vis_w, alpha, depth;
    };

    CapturedGrads run_capture_backward(Camera& camera, SplatData& model, const FastGSFusedExtraGradients& extra,
                                       const bool mip_filter = false, const bool render_depth = false,
                                       const GsplatTemporalSample* sample = nullptr, float previous_coverage = 0.0f) {
        const size_t h = static_cast<size_t>(camera.image_height());
        const size_t w = static_cast<size_t>(camera.image_width());
        model._densification_info = Tensor::zeros({4, model.size()}, Device::CUDA);
        if (previous_coverage != 0.0f)
            model._densification_info.slice(0, 0, 1).fill_(previous_coverage);
        Tensor bg = Tensor::zeros({3}, Device::CUDA);
        auto fwd = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, mip_filter, {}, false, render_depth, 1.f, true, sample);
        if (!fwd)
            throw std::runtime_error(lfs::format_for_developer(fwd.error()));
        AdamOptimizer opt(model, {.lr = 1e-2f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .sh_warmup = false});
        opt.allocate_gradients();
        for (const auto type : AdamOptimizer::all_param_types())
            (void)opt.get_grad(type);
        opt.zero_grad(0);
        fast_rasterize_backward(fwd->second, Tensor::zeros({3, h, w}, Device::CUDA), model, opt, {},
                                Tensor::ones({h, w}, Device::CUDA), DensificationType::MRNF, 1, extra, {}, {}, true);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return {
            opt.get_grad(ParamType::Means).to(Device::CPU).contiguous(),
            opt.get_grad(ParamType::Opacity).to(Device::CPU).contiguous(),
            opt.get_grad(ParamType::Scaling).to(Device::CPU).contiguous(),
            opt.get_grad(ParamType::Rotation).to(Device::CPU).contiguous(),
            opt.get_grad(ParamType::Sh0).to(Device::CPU).contiguous(),
            model._densification_info.slice(0, 0, 1).squeeze(0).to(Device::CPU).contiguous(),
            fwd->first.alpha.is_valid() ? fwd->first.alpha.to(Device::CPU).contiguous() : Tensor{},
            fwd->first.depth.is_valid() ? fwd->first.depth.to(Device::CPU).contiguous() : Tensor{},
        };
    }

    SplatData run_fused_step(Camera& camera, SplatData model, const Tensor& grad_img, FastGSFusedExtraGradients extra,
                             const bool force_generic, const bool with_mrnf_fold, const bool render_depth = false) {
        const GenericPreprocessGuard guard(force_generic);
        const size_t n = model.size();
        const size_t h = static_cast<size_t>(camera.image_height());
        const size_t w = static_cast<size_t>(camera.image_width());
        model._densification_info = Tensor::zeros({4, n}, Device::CUDA);
        Tensor refine_weight = Tensor::zeros({n}, Device::CUDA);
        AdamOptimizer opt(model, {.lr = 5e-3f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-15, .sh_warmup = false});
        opt.allocate_gradients();
        Tensor bg = Tensor::zeros({3}, Device::CUDA);
        auto fwd = fast_rasterize_forward(camera, model, bg, 0, 0, 0, 0, false, {}, false, render_depth);
        if (!fwd)
            throw std::runtime_error(lfs::format_for_developer(fwd.error()));
        extra.reg_rendered_only = true;
        if (with_mrnf_fold) {
            extra.mrnf_fold.densification_info = model._densification_info.ptr<float>();
            extra.mrnf_fold.refine_weight = refine_weight.ptr<float>();
            extra.mrnf_fold.n_primitives = n;
        }
        fast_rasterize_backward(fwd->second, grad_img, model, opt, {}, Tensor::ones({h, w}, Device::CUDA),
                                DensificationType::MRNF, 1, extra, {}, {}, false);
        if (!force_generic)
            fast_rasterize_flush_lazy_adam(model, opt, 0.0f, extra.sh_rest_reg_weight);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return model;
    }

    SplatData make_test_splats(const std::vector<std::array<float, 3>>& pos, const std::vector<float>& log_s,
                               const std::vector<float>& raw_op, const std::vector<std::array<float, 3>>& sh0_vals,
                               const bool with_shn = false) {
        const size_t n = pos.size();
        auto means = Tensor::zeros({n, 3}, Device::CPU);
        auto scales = Tensor::zeros({n, 3}, Device::CPU);
        auto rots = Tensor::zeros({n, 4}, Device::CPU);
        auto sh0 = Tensor::zeros({n, 1, 3}, Device::CPU);
        auto shN = Tensor::zeros({n, 15, 3}, Device::CPU);
        auto op = Tensor::zeros({n}, Device::CPU);
        for (size_t i = 0; i < n; ++i) {
            for (int d = 0; d < 3; ++d) {
                means.ptr<float>()[3 * i + d] = pos[i][d];
                scales.ptr<float>()[3 * i + d] = log_s[i];
                sh0.ptr<float>()[3 * i + d] = sh0_vals[i][d];
            }
            rots.ptr<float>()[4 * i] = 1.0f;
            op.ptr<float>()[i] = raw_op[i];
            if (with_shn)
                for (size_t c = 0; c < 45; ++c)
                    shN.ptr<float>()[i * 45 + c] = 0.06f * std::sin(static_cast<float>(i * 19 + c * 7 + 1));
        }
        return SplatData(3, means.cuda(), sh0.cuda(), shN.cuda(), scales.cuda(), rots.cuda(), op.cuda(), 1.0f);
    }

    TEST(FastGSForwardMask, VisibleFootprintOpacityEntropyExactAndDenseSparseParity) {
        constexpr int W = 64, H = 64;
        constexpr float fx = 64.0f, tz = 4.0f, inv_hw = 1.0f / (W * H);
        // 0: o=0.15, 1: o=0.50, 2: o=0.85, 3..5: opaque walls occluding 6, 7: o=0.99, 8: behind camera.
        const std::vector<std::array<float, 3>> pos = {
            {-1.2f, -1.0f, 0},
            {0, -1.0f, 0},
            {1.2f, -1.0f, 0},
            {0, 0, 0},
            {0, 0, 0.05f},
            {0, 0, 0.10f},
            {0, 0, 0.6f},
            {1.2f, 1.0f, 0},
            {0, 0, -5.0f}};
        const std::vector<float> log_s = {-1.8f, -1.8f, -1.8f, -0.3f, -0.3f, -0.3f, -3.0f, -1.8f, -1.8f};
        const std::vector<float> raw_op = {logit_f(0.15f), logit_f(0.50f), logit_f(0.85f), 12, 12, 12,
                                           logit_f(0.20f), logit_f(0.99f), logit_f(0.20f)};
        std::vector<std::array<float, 3>> sh0(pos.size(), {0.5f, 0.5f, 0.5f});
        Camera cam(Tensor::eye(3, Device::CUDA), Tensor::from_vector({0.0f, 0.0f, tz}, {3}, Device::CUDA),
                   fx, fx, W * 0.5f, H * 0.5f, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "ve", "", {}, W, H, 0);

        // A previous camera contributes to refinement coverage but must not
        // change the opacity gradient of this same camera in a temporal batch.
        {
            std::vector<TemporalMotion> rows(pos.size());
            for (auto& row : rows)
                row.is_static = true;
            TemporalMotionState state(rows);
            const auto sample = state.sample(0);
            FastGSFusedExtraGradients ex;
            ex.vis_opacity_entropy_reg_weight = 5.f;
            auto model = make_test_splats(pos, log_s, raw_op, sh0);
            const auto first = run_capture_backward(cam, model, ex, false, false, &sample);
            const auto next = run_capture_backward(cam, model, ex, false, false, &sample, 64.f);
            EXPECT_GT(std::abs(first.opacity.ptr<float>()[0]), 0.f);
            for (size_t i = 0; i < pos.size(); ++i) {
                EXPECT_NEAR(next.opacity.ptr<float>()[i], first.opacity.ptr<float>()[i], 1e-6f);
                EXPECT_NEAR(next.vis_w.ptr<float>()[i], first.vis_w.ptr<float>()[i] + 64.f, 1e-3f);
            }
        }

        for (const bool mip : {false, true}) {
            auto m0 = make_test_splats(pos, log_s, raw_op, sh0);
            const auto g0 = run_capture_backward(cam, m0, {}, mip);
            for (size_t i = 0; i < pos.size(); ++i)
                EXPECT_EQ(g0.opacity.ptr<float>()[i], 0.0f);

            FastGSFusedExtraGradients ex;
            ex.vis_opacity_entropy_reg_weight = 5.0f;
            auto m = make_test_splats(pos, log_s, raw_op, sh0);
            const auto g = run_capture_backward(cam, m, ex, mip);
            EXPECT_EQ(g.vis_w.ptr<float>()[6], 0.0f);
            EXPECT_EQ(g.opacity.ptr<float>()[6], 0.0f);
            EXPECT_EQ(g.opacity.ptr<float>()[8], 0.0f);

            const double var2d = std::pow(fx * std::exp(-1.8) / tz, 2.0);
            for (const size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{7}}) {
                double comp = 1.0;
                if (mip) {
                    const double tx = pos[i][0] / tz, ty = pos[i][1] / tz;
                    const double a = var2d * (1 + tx * tx), b = var2d * tx * ty, c = var2d * (1 + ty * ty);
                    comp = std::sqrt((a * c - b * b) / ((a + 0.1) * (c + 0.1) - b * b));
                }
                const double w_norm = g.vis_w.ptr<float>()[i] * inv_hw;
                const double x = raw_op[i], op = 1.0 / (1.0 + std::exp(-x)), oe = comp * op;
                const double va = std::min(w_norm / std::max(oe, 1.0 / 255.0), 1.0);
                const auto loss = [&](const double rx) {
                    constexpr double kPivot = 0.30;
                    const double o = 1.0 / (1.0 + std::exp(-rx));
                    const double oe_v = comp * o;
                    if (oe_v >= kPivot)
                        return 0.0;
                    const double u = (kPivot - oe_v) / kPivot;
                    return -5.0 * kPivot *
                           (va * va * (u * u * u) / 3.0 +
                            1500.0 * va * va * va * (u * u * u * u) / 4.0);
                };
                const double fd = (loss(x + 1e-6) - loss(x - 1e-6)) / 2e-6;
                EXPECT_NEAR(g.opacity.ptr<float>()[i], fd, std::max(std::abs(fd) * 2e-4, 2e-6));
            }
            // Solid-wall brake: opaque rows (>= 0.30 effective opacity) receive exact zero pull.
            EXPECT_EQ(g.opacity.ptr<float>()[7], 0.0f);
            EXPECT_LT(g.opacity.ptr<float>()[7], g.opacity.ptr<float>()[0] * 1e-3f);
        }

        // Large-veil cubic boost vs small-edge splat + sub-1/255 safety.
        Camera cam128(Tensor::eye(3, Device::CUDA), Tensor::from_vector({0.0f, 0.0f, tz}, {3}, Device::CUDA),
                      128.0f, 128.0f, 64.0f, 64.0f, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "ve128", "", {}, 128, 128, 0);
        auto run1 = [&](const float ls, const float op_v) {
            auto m = make_test_splats({{0, 0, 0}}, {ls}, {logit_f(op_v)}, {{0.5f, 0.5f, 0.5f}});
            FastGSFusedExtraGradients ex;
            ex.vis_opacity_entropy_reg_weight = 5.0f;
            const auto g = run_capture_backward(cam128, m, ex);
            return std::pair{double(g.opacity.ptr<float>()[0]), double(g.vis_w.ptr<float>()[0])};
        };
        const auto [gs, ws] = run1(-3.25f, 0.15f);
        const auto [gb, wb] = run1(-0.05f, 0.15f);
        EXPECT_GT((gb / wb) / (gs / ws), 450.0);
        const auto [gt, wt] = run1(2.0f, 0.002f);
        EXPECT_TRUE(std::isfinite(gt) && gt >= 0.0);

        // Dense == Sparse == Sparse+MRNF-fold fused joint Adam parity.
        auto grad_cpu = Tensor::empty({3, H, W}, Device::CPU);
        for (size_t i = 0; i < grad_cpu.numel(); ++i)
            grad_cpu.ptr<float>()[i] = 0.02f * std::sin(static_cast<float>(i) * 0.17f);
        FastGSFusedExtraGradients ex;
        ex.vis_opacity_entropy_reg_weight = 5.0f;
        const auto dense = run_fused_step(cam, make_test_splats(pos, log_s, raw_op, sh0, true), grad_cpu.cuda(), ex, true, false);
        const auto sparse = run_fused_step(cam, make_test_splats(pos, log_s, raw_op, sh0, true), grad_cpu.cuda(), ex, false, false);
        const auto folded = run_fused_step(cam, make_test_splats(pos, log_s, raw_op, sh0, true), grad_cpu.cuda(), ex, false, true);
        const auto d_op = dense.opacity_raw().cpu(), s_op = sparse.opacity_raw().cpu(), f_op = folded.opacity_raw().cpu();
        for (size_t i = 0; i < pos.size(); ++i) {
            EXPECT_NEAR(s_op.ptr<float>()[i], d_op.ptr<float>()[i], 1e-5f);
            EXPECT_NEAR(f_op.ptr<float>()[i], d_op.ptr<float>()[i], 1e-5f);
        }
    }

    TEST(FastGSForwardMask, SkyNullspaceTieBreakerExactAndDenseSparseParity) {
        constexpr int W = 64, H = 64;
        constexpr float fx = 64.0f, tz = 4.0f, inv_hw = 1.0f / (W * H), kY0 = 0.28209479177387814f;
        std::array<float, kSkyboxShMaxCoeffs * 3> sky{};
        sky[0] = sky[1] = sky[2] = 0.05f / kY0;
        sky[3] = 3.8f;
        sky[4] = 4.0f;
        sky[5] = 4.2f;
        sky[12] = 0.15f;
        sky[30] = -0.12f;
        auto sky_gpu = Tensor::from_vector(std::vector<float>(sky.begin(), sky.end()), {kSkyboxShMaxCoeffs, 3}, Device::CUDA);

        // 0: exact match, 1: partial match, 2: dark twig, 3: super-bright clamped, 4: below-horizon dark, 5..7: walls, 8: occluded.
        const std::vector<std::array<float, 3>> pos = {
            {-1.3f, -0.5f, 0},
            {0, -0.7f, 0},
            {1.3f, -0.5f, 0},
            {-1.2f, -1.5f, 0},
            {1.2f, 1.5f, 0},
            {0, 0.5f, 0},
            {0, 0.5f, 0.05f},
            {0, 0.5f, 0.10f},
            {0, 0.575f, 0.6f}};
        auto bg_at = [&](const size_t i) {
            const float inv = 1.0f / std::sqrt(pos[i][0] * pos[i][0] + pos[i][1] * pos[i][1] + (pos[i][2] + tz) * (pos[i][2] + tz));
            float rgb[3];
            eval_skybox_sh_rgb_raw(sky.data(), 3, pos[i][0] * inv, pos[i][1] * inv, (pos[i][2] + tz) * inv, rgb);
            return std::array<float, 3>{rgb[0], rgb[1], rgb[2]};
        };
        const auto bg0 = bg_at(0), bg1 = bg_at(1);
        const std::vector<std::array<float, 3>> target_rgb = {
            bg0,
            {bg1[0] - 0.08f, bg1[1] - 0.06f, bg1[2] - 0.05f},
            {0.05f, 0.05f, 0.05f},
            {1.45f, 1.35f, 1.25f},
            {0.02f, 0.02f, 0.02f},
            {0.3f, 0.3f, 0.3f},
            {0.3f, 0.3f, 0.3f},
            {0.3f, 0.3f, 0.3f},
            bg0};
        std::vector<std::array<float, 3>> sh0(pos.size());
        for (size_t i = 0; i < pos.size(); ++i)
            for (int c = 0; c < 3; ++c)
                sh0[i][c] = (target_rgb[i][c] - 0.5f) / kY0;
        const std::vector<float> log_s = {-2, -2, -2, -2, -2, -1, -1, -1, -4};
        const std::vector<float> raw_op = {logit_f(0.45f), logit_f(0.50f), logit_f(0.70f), logit_f(0.60f),
                                           logit_f(0.50f), 12, 12, 12, logit_f(0.30f)};
        Camera cam(Tensor::eye(3, Device::CUDA), Tensor::from_vector({0.0f, 0.0f, tz}, {3}, Device::CUDA),
                   fx, fx, W * 0.5f, H * 0.5f, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "sn", "", {}, W, H, 0);

        for (const auto [lam, ptr] : std::array<std::pair<float, const float*>, 2>{{{0.0015f, nullptr}, {0.0f, sky_gpu.ptr<float>()}}}) {
            FastGSFusedExtraGradients ex;
            ex.sky_nullspace_reg_weight = lam;
            ex.sky_sh_coeffs = ptr;
            auto m = make_test_splats(pos, log_s, raw_op, sh0);
            const auto g = run_capture_backward(cam, m, ex);
            for (size_t i = 0; i < pos.size(); ++i)
                EXPECT_EQ(g.opacity.ptr<float>()[i], 0.0f);
        }

        constexpr float lam_sky = 0.0015f;
        FastGSFusedExtraGradients ex;
        ex.sky_nullspace_reg_weight = lam_sky;
        ex.sky_sh_coeffs = sky_gpu.ptr<float>();
        ex.sky_sh_degree = 3;
        auto m = make_test_splats(pos, log_s, raw_op, sh0);
        const auto g = run_capture_backward(cam, m, ex);
        auto op_of = [&](size_t i) { return 1.0 / (1.0 + std::exp(-double(raw_op[i]))); };
        EXPECT_NEAR(g.opacity.ptr<float>()[0], lam_sky * g.vis_w.ptr<float>()[0] * inv_hw * (1.0 - op_of(0)), 2e-7);
        const double m1 = std::exp(-(0.08 * 0.08 + 0.06 * 0.06 + 0.05 * 0.05) / (2.0 * 0.12 * 0.12));
        EXPECT_NEAR(g.opacity.ptr<float>()[1], lam_sky * g.vis_w.ptr<float>()[1] * inv_hw * m1 * (1.0 - op_of(1)), 2e-7);
        EXPECT_LT(g.opacity.ptr<float>()[2] / (lam_sky * g.vis_w.ptr<float>()[2] * inv_hw * (1.0 - op_of(2))), 1e-6);
        EXPECT_NEAR(g.opacity.ptr<float>()[3], lam_sky * g.vis_w.ptr<float>()[3] * inv_hw * (1.0 - op_of(3)), 2e-7);
        EXPECT_EQ(g.opacity.ptr<float>()[4], 0.0f);
        EXPECT_EQ(g.opacity.ptr<float>()[8], 0.0f);

        // Horizon hemisphere guard on bright uniform 4pi skybox: flipping sky_up swaps active hemisphere.
        std::vector<float> uni(kSkyboxShMaxCoeffs * 3, 0.0f);
        uni[0] = uni[1] = uni[2] = (0.60f - 0.50f) / kY0;
        const Tensor uni_gpu = Tensor::from_vector(uni, {kSkyboxShMaxCoeffs, 3}, Device::CUDA);
        for (const float up_y : {-1.0f, 1.0f}) {
            auto hm = make_test_splats({{-1.3f, -0.5f, 0}, {0, 0.2f, 0}, {1.2f, 1.5f, 0}}, {-2, -2, -2},
                                       {0, 0, 0}, std::vector<std::array<float, 3>>(3, {uni[0], uni[0], uni[0]}));
            FastGSFusedExtraGradients hex;
            hex.sky_nullspace_reg_weight = lam_sky;
            hex.sky_sh_coeffs = uni_gpu.ptr<float>();
            hex.sky_up_y = up_y;
            const auto hg = run_capture_backward(cam, hm, hex);
            EXPECT_EQ(hg.opacity.ptr<float>()[0] > 0.0f, up_y < 0.0f);
            EXPECT_EQ(hg.opacity.ptr<float>()[2] > 0.0f, up_y > 0.0f);
        }

        // Dense == Sparse == MRNF-fold combined parity.
        auto grad_cpu = Tensor::empty({3, H, W}, Device::CPU);
        for (size_t i = 0; i < grad_cpu.numel(); ++i)
            grad_cpu.ptr<float>()[i] = 0.02f * std::sin(static_cast<float>(i) * 0.13f);
        ex.vis_opacity_entropy_reg_weight = 0.9f;
        const auto dense = run_fused_step(cam, make_test_splats(pos, log_s, raw_op, sh0, true), grad_cpu.cuda(), ex, true, false);
        const auto sparse = run_fused_step(cam, make_test_splats(pos, log_s, raw_op, sh0, true), grad_cpu.cuda(), ex, false, false);
        const auto folded = run_fused_step(cam, make_test_splats(pos, log_s, raw_op, sh0, true), grad_cpu.cuda(), ex, false, true);
        const auto d_op = dense.opacity_raw().cpu(), s_op = sparse.opacity_raw().cpu(), f_op = folded.opacity_raw().cpu();
        for (size_t i = 0; i < pos.size(); ++i) {
            EXPECT_NEAR(s_op.ptr<float>()[i], d_op.ptr<float>()[i], 1e-5f);
            EXPECT_NEAR(f_op.ptr<float>()[i], d_op.ptr<float>()[i], 1e-5f);
        }
    }

    TEST(FastGSForwardMask, SkyNullspaceSfMCaptureAndTransmittanceGatesProtectForeground) {
        constexpr int W = 64, H = 64;
        constexpr float fx = 64.0f, tz = 4.0f, kY0 = 0.28209479177387814f;
        std::array<float, kSkyboxShMaxCoeffs * 3> sky{};
        sky[0] = sky[1] = sky[2] = (0.75f - 0.50f) / kY0;
        const auto sky_gpu = Tensor::from_vector(
            std::vector<float>(sky.begin(), sky.end()), {kSkyboxShMaxCoeffs, 3}, Device::CUDA);

        // Three sky-colored splats in the upper hemisphere (-y):
        //   0: inside capture volume (dist from origin ~1.0 < r_g = 2.0) -> protected (grad == 0)
        //   1: far outside capture volume (dist ~9.0 > 2*r_g = 4.0) on opaque FG pixel (alpha = 0.98) -> protected
        //   2: far outside capture volume (dist ~9.0 > 2*r_g = 4.0) on open sky pixel (alpha = 0.05) -> regularized
        const std::vector<std::array<float, 3>> pos = {
            {-0.6f, -0.8f, 0.0f},
            {0.0f, -3.5f, 8.3f},
            {3.5f, -3.5f, 8.3f},
        };
        const std::vector<float> log_s = {-2.0f, -1.6f, -1.6f};
        const std::vector<float> raw_op = {logit_f(0.55f), logit_f(0.55f), logit_f(0.55f)};
        const std::vector<std::array<float, 3>> sh0(3, {sky[0], sky[1], sky[2]});
        Camera cam(Tensor::eye(3, Device::CUDA), Tensor::from_vector({0.0f, 0.0f, tz}, {3}, Device::CUDA),
                   fx, fx, W * 0.5f, H * 0.5f, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "sn_gate", "", {},
                   W, H, 0);

        // Alpha map: left/center half opaque FG (0.98), right half open sky (0.05).
        std::vector<float> alpha_h(static_cast<size_t>(W * H), 0.05f);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W / 2 + 8; ++x)
                alpha_h[static_cast<size_t>(y * W + x)] = 0.98f;
        const Tensor alpha_gpu = Tensor::from_vector(alpha_h, {H, W}, Device::CUDA);

        FastGSFusedExtraGradients ex;
        ex.sky_nullspace_reg_weight = 0.025f;
        ex.sky_sh_coeffs = sky_gpu.ptr<float>();
        ex.sky_sh_degree = 3;
        ex.sky_up_y = -1.0f;
        ex.sky_cap_center_x = 0.0f;
        ex.sky_cap_center_y = 0.0f;
        ex.sky_cap_center_z = 0.0f;
        ex.sky_cap_radius = 2.0f;
        ex.sky_render_alpha = alpha_gpu.ptr<float>();
        ex.sky_render_alpha_w = W;
        ex.sky_render_alpha_h = H;

        auto m = make_test_splats(pos, log_s, raw_op, sh0);
        const auto g = run_capture_backward(cam, m, ex);
        EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);  // inside capture volume -> zero FG erosion
        EXPECT_EQ(g.opacity.ptr<float>()[1], 0.0f);  // opaque FG pixel -> zero FG erosion
        EXPECT_GT(g.opacity.ptr<float>()[2], 1e-6f); // distant open-sky floater -> regularized
    }

    TEST(FastGSForwardMask, DepthCoherenceConcentrationExactAndBoundaryGuards) {
        constexpr int W = 32, H = 32;
        constexpr float fx = 32.0f;
        const double cy = std::cos(0.45), sy = std::sin(0.45), cp = std::cos(-0.35), sp = std::sin(-0.35);
        const std::array<double, 9> r_d = {cy, 0, sy, sp * sy, cp, -sp * cy, -cp * sy, sp, cp * cy};
        const std::array<double, 3> t_d = {0.2, -0.15, 0.4};
        Camera cam(Tensor::from_vector(std::vector<float>(r_d.begin(), r_d.end()), {3, 3}, Device::CUDA),
                   Tensor::from_vector(std::vector<float>(t_d.begin(), t_d.end()), {3}, Device::CUDA),
                   fx, fx, W * 0.5f, H * 0.5f, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "zc", "", {}, W, H, 0);

        auto make_wall = [&](const std::vector<std::array<float, 3>>& cpts, const std::vector<float>& ls,
                             const std::vector<float>& ops) {
            std::vector<std::array<float, 3>> wpts(cpts.size());
            std::vector<float> rop(cpts.size());
            for (size_t i = 0; i < cpts.size(); ++i) {
                const double dx = cpts[i][0] - t_d[0], dy = cpts[i][1] - t_d[1], dz = cpts[i][2] - t_d[2];
                wpts[i] = {float(r_d[0] * dx + r_d[3] * dy + r_d[6] * dz),
                           float(r_d[1] * dx + r_d[4] * dy + r_d[7] * dz),
                           float(r_d[2] * dx + r_d[5] * dy + r_d[8] * dz)};
                rop[i] = logit_f(ops[i]);
            }
            return make_test_splats(wpts, ls, rop, std::vector<std::array<float, 3>>(cpts.size(), {0, 0, 0}));
        };
        auto z_proj = [&](const Tensor& gm, const size_t row) {
            return gm.ptr<float>()[3 * row] * r_d[6] + gm.ptr<float>()[3 * row + 1] * r_d[7] +
                   gm.ptr<float>()[3 * row + 2] * r_d[8];
        };

        // 1. Two-layer wall: exact FD on dL/dmeans, zero non-mean grads, restoring pull signs, dense == sparse parity.
        {
            constexpr float lam = 0.25f, z0 = 5.88f, z1 = 6.00f;
            FastGSFusedExtraGradients ex;
            ex.depth_coherence_reg_weight = lam;
            auto model = make_wall({{0, 0, z0}, {0, 0, z1}}, {3.5f, 3.5f}, {0.25f, 0.96f});
            const auto g = run_capture_backward(cam, model, ex, false, true);
            for (const Tensor* non_m : {&g.opacity, &g.scaling, &g.rotation, &g.sh0})
                for (size_t i = 0; i < non_m->numel(); ++i)
                    EXPECT_EQ(non_m->ptr<float>()[i], 0.0f);

            const float *ap = g.alpha.ptr<float>(), *dp = g.depth.ptr<float>();
            const auto m_cpu = model.means().cpu();
            std::array<std::array<double, 3>, 2> base_m{};
            for (int i = 0; i < 2; ++i)
                for (int d = 0; d < 3; ++d)
                    base_m[i][d] = m_cpu.ptr<float>()[3 * i + d];
            auto loss = [&](const std::array<std::array<double, 3>, 2>& m) {
                const double z[2] = {r_d[6] * m[0][0] + r_d[7] * m[0][1] + r_d[8] * m[0][2] + t_d[2],
                                     r_d[6] * m[1][0] + r_d[7] * m[1][1] + r_d[8] * m[1][2] + t_d[2]};
                double tot = 0.0;
                for (int y = 1; y < H - 1; ++y)
                    for (int x = 1; x < W - 1; ++x) {
                        const size_t p = static_cast<size_t>(y * W + x);
                        const double E = dp[p] / ap[p], tau = 0.035 * E;
                        const double w0 = (ap[p] * z1 - dp[p]) / (z1 - z0), w1 = (dp[p] - ap[p] * z0) / (z1 - z0);
                        const double u0 = (z[0] - E) / tau, u1 = (z[1] - E) / tau;
                        tot += w0 * 0.5 * u0 * u0 / (1 + u0 * u0) + w1 * 0.5 * u1 * u1 / (1 + u1 * u1);
                    }
                return lam * tot / (W * H);
            };
            for (int i = 0; i < 2; ++i)
                for (int d = 0; d < 3; ++d) {
                    auto p_m = base_m, n_m = base_m;
                    p_m[i][d] += 1e-5;
                    n_m[i][d] -= 1e-5;
                    const double fd = (loss(p_m) - loss(n_m)) / 2e-5;
                    EXPECT_NEAR(g.means.ptr<float>()[3 * i + d], fd, 1e-4 * std::abs(fd) + 1e-7);
                }
            EXPECT_LT(z_proj(g.means, 0), -1e-2);
            EXPECT_GT(z_proj(g.means, 1), 1e-2);

            const Tensor zg = Tensor::zeros({3, H, W}, Device::CUDA);
            const auto dm = run_fused_step(cam, make_wall({{0, 0, z0}, {0, 0, z1}}, {3.5f, 3.5f}, {0.25f, 0.96f}), zg, ex, true, false, true).means().cpu();
            const auto sm = run_fused_step(cam, make_wall({{0, 0, z0}, {0, 0, z1}}, {3.5f, 3.5f}, {0.25f, 0.96f}), zg, ex, false, false, true).means().cpu();
            for (size_t i = 0; i < dm.numel(); ++i)
                EXPECT_NEAR(sm.ptr<float>()[i], dm.ptr<float>()[i], 1e-5f);
        }

        // 2. Coplanar -> ~0; 3. Cauchy 50*tau/80*tau truncation; 4. Low-alpha & silhouette edge guards -> exact 0.
        FastGSFusedExtraGradients ex1;
        ex1.depth_coherence_reg_weight = 1.0f;
        auto coplanar = make_wall({{0, 0, 6}, {0, 0, 6}}, {3.5f, 3.5f}, {0.35f, 0.95f});
        const auto gc = run_capture_backward(cam, coplanar, ex1, false, true);
        for (size_t i = 0; i < gc.means.numel(); ++i)
            EXPECT_NEAR(gc.means.ptr<float>()[i], 0.0f, 2e-6f);

        auto pull_behind = [&](const float zb) {
            auto m = make_wall({{0, 0, 10.0f}, {0, 0, zb}}, {3.5f, 3.5f}, {0.90f, 0.02f});
            return std::abs(z_proj(run_capture_backward(cam, m, ex1, false, true).means, 1));
        };
        const double g_near = pull_behind(10.2f);
        EXPECT_LT(pull_behind(10.0f + 50.0f * 0.35f) / g_near, 4e-5);
        EXPECT_LT(pull_behind(10.0f + 80.0f * 0.35f) / g_near, 1e-5);

        auto low_a = make_wall({{0, 0, 5.8f}, {0, 0, 6.0f}}, {3.5f, 3.5f}, {0.20f, 0.20f});
        const auto gla = run_capture_backward(cam, low_a, ex1, false, true);
        for (size_t i = 0; i < gla.means.numel(); ++i)
            EXPECT_EQ(gla.means.ptr<float>()[i], 0.0f);

        auto twig = make_wall({{-0.5f * 3.0f / fx, -0.5f * 3.0f / fx, 3.0f}, {0, 0, 6.0f}}, {-5.0f, 3.5f}, {0.99f, 0.96f});
        const auto gt = run_capture_backward(cam, twig, ex1, false, true);
        EXPECT_EQ(gt.means.ptr<float>()[0], 0.0f);
        EXPECT_EQ(gt.means.ptr<float>()[1], 0.0f);
        EXPECT_EQ(gt.means.ptr<float>()[2], 0.0f);
    }

    TEST(FastGSForwardMask, ForegroundSpillCarvesBroadVeilAndSparesThinSolidAndTranslucentRear) {
        constexpr int W = 64, H = 64;
        constexpr float fx = 64.0f, fy = 64.0f, cx = 32.0f, cy = 32.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "fgspill", "", {}, W, H, 0);

        FastGSFusedExtraGradients ex;
        ex.foreground_spill_reg_weight = 0.25f;

        // 1. Broad translucent foreground veil (sigma ~ 10 px, op = 0.30) strictly in front (z=3.0)
        //    of a smooth opaque rear wall (z=6.0, op=0.98): MUST receive strictly positive opacity carve grad
        //    and ZERO mean/scale/rotation/sh0 gradients!
        {
            auto model = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 6.0f}},
                {std::log(0.50f), std::log(4.0f)},
                {logit_f(0.30f), logit_f(0.98f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g = run_capture_backward(cam, model, ex, false, true);
            EXPECT_GT(g.opacity.ptr<float>()[0], 1e-4f);
            EXPECT_NEAR(g.opacity.ptr<float>()[1], 0.0f, 1e-6f);
            for (const Tensor* non_op : {&g.means, &g.scaling, &g.rotation, &g.sh0})
                for (size_t i = 0; i < non_op->numel(); ++i)
                    EXPECT_EQ(non_op->ptr<float>()[i], 0.0f);
        }

        // 2. Thin foreground wire/twig (sigma ~ 1.0 px at z=3.0 -> world radius 3/64 = 0.047)
        //    in front of opaque wall: MUST receive exact 0.0f opacity carve grad (P0-1 regression test).
        {
            auto model = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 6.0f}},
                {std::log(0.045f), std::log(4.0f)},
                {logit_f(0.30f), logit_f(0.98f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g = run_capture_backward(cam, model, ex, false, true);
            EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);
        }

        // 3. Solid foreground occluder (op = 0.90 >= 0.80) in front of opaque wall: MUST receive exact 0.0f.
        {
            auto model = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 6.0f}},
                {std::log(0.50f), std::log(4.0f)},
                {logit_f(0.90f), logit_f(0.98f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g = run_capture_backward(cam, model, ex, false, true);
            EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);
        }

        // 4. Broad translucent veil backed ONLY by translucent haze (rear_opacity = 0.55 < 0.80):
        //    MUST receive exact 0.0f (P1-11 sky/haze guard regression test).
        {
            auto model = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 6.0f}},
                {std::log(0.50f), std::log(4.0f)},
                {logit_f(0.30f), logit_f(0.55f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g = run_capture_backward(cam, model, ex, false, true);
            EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);
        }

        // 5. Spill-to-SignedEvidence isolation (P1-1 regression test): with zero photometric image
        //    gradient and foreground_spill_reg_weight > 0, spill MUST carve veil opacity without
        //    polluting signed_evidence (which must observe strictly pure photometric gradients).
        {
            for (const bool defer : {true, false}) {
                SCOPED_TRACE(defer ? "deferred" : "fused");
                auto model = make_test_splats(
                    {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 6.0f}},
                    {std::log(0.50f), std::log(4.0f)},
                    {logit_f(0.30f), logit_f(0.98f)},
                    {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
                const float init_op0 = model.opacity_raw().cpu().to_vector()[0];
                model._densification_info = Tensor::zeros({4, model.size()}, Device::CUDA);
                Tensor bg = Tensor::zeros({3}, Device::CUDA);
                auto fwd = fast_rasterize_forward(cam, model, bg, 0, 0, 0, 0, false, {}, false, true);
                ASSERT_TRUE(fwd.has_value());
                AdamOptimizer opt(model, {.lr = 1e-2f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .sh_warmup = false});
                opt.allocate_gradients();
                for (const auto type : AdamOptimizer::all_param_types())
                    (void)opt.get_grad(type);
                opt.zero_grad(0);
                Tensor se = Tensor::zeros(
                    {model.size(), static_cast<size_t>(lfs::training::signed_evidence::kStateStride)},
                    Device::CUDA);
                opt.set_signed_evidence(se);
                fast_rasterize_backward(fwd->second, Tensor::zeros({3, size_t{H}, size_t{W}}, Device::CUDA), model, opt,
                                        {}, Tensor::ones({size_t{H}, size_t{W}}, Device::CUDA), DensificationType::MRNF,
                                        1, ex, {}, {}, defer);
                if (!defer)
                    fast_rasterize_flush_lazy_adam(model, opt);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                const auto se_cpu = se.cpu().to_vector();
                for (size_t i = 0; i < se_cpu.size(); ++i)
                    EXPECT_EQ(se_cpu[i], 0.0f) << "signed_evidence[" << i << "] polluted by spill";
                if (defer) {
                    const auto op_grad = opt.get_grad(ParamType::Opacity).cpu().to_vector();
                    EXPECT_GT(op_grad[0], 1e-4f);
                } else {
                    const float new_op0 = model.opacity_raw().cpu().to_vector()[0];
                    EXPECT_LT(new_op0, init_op0 - 1e-4f);
                }
            }
        }

        // 6. Masked-neighbor boundary guard (P1-11 regression test): a 4-neighbor masked out by
        //    valid_pixel_mask (e.g., sky/operator/aperture mask) MUST reject the 5-tap smoothness
        //    check so foreground spill does not carve across masked boundaries.
        {
            auto model = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 6.0f}},
                {std::log(0.50f), std::log(4.0f)},
                {logit_f(0.30f), logit_f(0.98f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            // Checkerboard valid_pixel_mask with 0.0f and NaN masked neighbors: every valid pixel
            // has all 4 cardinal neighbors masked out (0.0f or NaN) and must not carve!
            std::vector<float> mask_host(size_t{H} * size_t{W}, 0.0f);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    mask_host[size_t(y) * size_t(W) + size_t(x)] =
                        ((x + y) % 2 == 0) ? 1.0f : ((x % 2 == 0) ? 0.0f : std::numeric_limits<float>::quiet_NaN());
            Tensor mask_gpu = Tensor::from_vector(mask_host, {size_t{H}, size_t{W}}, Device::CUDA);

            Tensor bg = Tensor::zeros({3}, Device::CUDA);
            auto fwd = fast_rasterize_forward(cam, model, bg, 0, 0, 0, 0, false, {}, false, true);
            ASSERT_TRUE(fwd.has_value());
            AdamOptimizer opt(model, {.lr = 1e-2f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .sh_warmup = false});
            opt.allocate_gradients();
            for (const auto type : AdamOptimizer::all_param_types())
                (void)opt.get_grad(type);
            opt.zero_grad(0);
            FastGSFusedExtraGradients ex_masked = ex;
            ex_masked.valid_pixel_mask = mask_gpu.ptr<float>();
            fast_rasterize_backward(fwd->second, Tensor::zeros({3, size_t{H}, size_t{W}}, Device::CUDA), model, opt,
                                    {}, Tensor::ones({size_t{H}, size_t{W}}, Device::CUDA), DensificationType::MRNF,
                                    1, ex_masked, {}, {}, /*defer=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto op_grad = opt.get_grad(ParamType::Opacity).cpu().to_vector();
            EXPECT_EQ(op_grad[0], 0.0f);
        }

        // 7. Single-camera photometric backward records distinct_observers == 1 on GPU (P1-2 end-to-end).
        {
            auto model = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, 6.0f}},
                {std::log(0.50f), std::log(4.0f)},
                {logit_f(0.30f), logit_f(0.98f)},
                {{0.8f, 0.8f, 0.8f}, {0.1f, 0.1f, 0.1f}});
            model._densification_info = Tensor::zeros({4, model.size()}, Device::CUDA);
            Tensor bg = Tensor::zeros({3}, Device::CUDA);
            AdamOptimizer opt(model, {.lr = 1e-2f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .sh_warmup = false});
            opt.allocate_gradients();
            for (const auto type : AdamOptimizer::all_param_types())
                (void)opt.get_grad(type);
            Tensor se = Tensor::zeros(
                {model.size(), static_cast<size_t>(lfs::training::signed_evidence::kStateStride)},
                Device::CUDA);
            opt.set_signed_evidence(se);
            FastGSFusedExtraGradients no_ex;
            for (int step = 1; step <= 6; ++step) {
                opt.zero_grad(0);
                auto fwd = fast_rasterize_forward(cam, model, bg, 0, 0, 0, 0, false, {}, false, true);
                ASSERT_TRUE(fwd.has_value());
                fast_rasterize_backward(fwd->second, Tensor::full({3, size_t{H}, size_t{W}}, -0.05f, Device::CUDA),
                                        model, opt, {}, {}, DensificationType::MRNF, step, no_ex, {}, {}, /*defer=*/true);
            }
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto se_cpu = se.cpu().to_vector();
            const auto ev0 = lfs::training::signed_evidence::evaluate(se_cpu.data());
            EXPECT_GT(ev0.n_eff, 4.0f);
            EXPECT_EQ(ev0.distinct_observers, 1);
            EXPECT_FALSE(lfs::training::signed_evidence::has_strong_positive_consensus(ev0));
        }
    }

    TEST(FastGSForwardMaskTest, LidarLosRadialDepthConvertsToZAndCarvesOnlyFrontFloaters) {
        constexpr int W = 64, H = 64;
        constexpr float fx = 32.0f, fy = 32.0f, cx = 32.0f, cy = 32.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "los_rad", "", {}, W, H, 0);

        // Build radial LiDAR depth map for a flat wall at z = 5.0m:
        // at off-axis corner pixels (e.g. x=56, y=56), ray_len ~ 1.46 so r ~ 7.30m while z = 5.0m!
        constexpr float kWallZ = 5.0f;
        std::vector<float> radial_depth(static_cast<size_t>(W * H), 0.0f);
        for (int y = 0; y < H; ++y) {
            const float ny = (static_cast<float>(y) + 0.5f - cy) / fy;
            for (int x = 0; x < W; ++x) {
                const float nx = (static_cast<float>(x) + 0.5f - cx) / fx;
                radial_depth[static_cast<size_t>(y * W + x)] = kWallZ * std::sqrt(nx * nx + ny * ny + 1.0f);
            }
        }
        const Tensor lidar_depth_gpu = Tensor::from_vector(radial_depth, {H, W}, Device::CUDA);

        // Splat 0: real off-axis wall splat at (x_cam=3.75, y_cam=3.75, z_cam=5.0) -> projects near (56, 56), ray_len ~ 1.46.
        // Splat 1: front-of-wall floater at (x_cam=-2.4, y_cam=-2.4, z_cam=4.0) -> projects near (12.8, 12.8), 1.0m in front of wall!
        auto model = make_test_splats(
            {{3.75f, 3.75f, kWallZ}, {-2.4f, -2.4f, 4.0f}},
            {std::log(0.10f), std::log(0.10f)},
            {logit_f(0.85f), logit_f(0.50f)},
            {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});

        FastGSFusedExtraGradients ex;
        ex.depth_coherence_reg_weight = 0.30f;
        ex.lidar_depth_map = lidar_depth_gpu.ptr<float>();
        ex.lidar_los_weight = 1.2f;
        ex.lidar_depth_is_radial = true;
        ex.lidar_ray_fx = fx;
        ex.lidar_ray_fy = fy;
        ex.lidar_ray_cx = cx;
        ex.lidar_ray_cy = cy;

        const auto g = run_capture_backward(cam, model, ex, false, true);
        // Off-axis wall splat MUST receive zero LOS opacity penalty (no false carving!) and ~zero z-depth drift.
        EXPECT_NEAR(g.opacity.ptr<float>()[0], 0.0f, 1e-6f);
        EXPECT_NEAR(g.means.ptr<float>()[2], 0.0f, 1e-4f);
        // Front-of-wall floater MUST receive strictly positive opacity gradient (driving raw_opacity down).
        EXPECT_GT(g.opacity.ptr<float>()[1], 1e-4f);
    }

    TEST(FastGSForwardMaskTest, LidarSolidOpacityLossMatchesFiniteDiffAndIsOpacityOnly) {
        constexpr int W = 32, H = 32;
        constexpr float fx = 32.0f, fy = 32.0f, cx = 16.0f, cy = 16.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "solid_fd", "", {}, W, H, 0);

        constexpr float kSolidZ = 5.0f;
        const Tensor solid_depth = Tensor::full({H, W}, kSolidZ, Device::CUDA);

        // Splat 0: in-band at z = 5.0m (moderate opacity so A_p < 0.99 and unsaturated).
        // Splat 1: front-of-wall out-of-band at z = 3.5m (offset -1.5m < -front_margin).
        // Splat 2: behind-wall out-of-band at z = 6.5m (offset +1.5m > +back_margin).
        auto make_model = [&](const float raw_op0) {
            return make_test_splats(
                {{0.0f, 0.0f, kSolidZ}, {-0.6f, 0.0f, 3.5f}, {0.6f, 0.0f, 6.5f}},
                {std::log(0.20f), std::log(0.15f), std::log(0.15f)},
                {raw_op0, logit_f(0.45f), logit_f(0.45f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
        };

        auto eval_solid_loss = [&](SplatData& m, const float weight) -> double {
            Tensor bg = Tensor::zeros({3}, Device::CUDA);
            auto fwd = fast_rasterize_forward(cam, m, bg, 0, 0, 0, 0, false, {}, false, true);
            EXPECT_TRUE(fwd.has_value());
            const auto alpha_cpu = fwd->first.alpha.cpu().contiguous();
            const float* ap = alpha_cpu.ptr<float>();
            double sum = 0.0;
            constexpr double kTargetT = 0.005;
            const double kLogTargetT = std::log(kTargetT);
            constexpr double kDelta = 0.25;
            for (int i = 0; i < W * H; ++i) {
                const double a_p = static_cast<double>(ap[i]);
                if (a_p >= 1.0 - kTargetT)
                    continue;
                const double log_excess = std::max(0.0, std::log(std::max(1.0 - a_p, 1e-5)) - kLogTargetT);
                const double psi = (log_excess <= kDelta) ? (0.5 * log_excess * log_excess / kDelta)
                                                          : (log_excess - 0.5 * kDelta);
                sum += psi;
            }
            fwd->second.release_forward_context();
            return 0.15 * static_cast<double>(weight) * sum / static_cast<double>(W * H);
        };

        constexpr float kWeight = 2.0f;
        const float op0 = logit_f(0.40f);
        auto model = make_model(op0);
        FastGSFusedExtraGradients ex;
        ex.lidar_solid_depth_map = solid_depth.ptr<float>();
        ex.lidar_solid_weight = kWeight;
        ex.value_only_geometry_grad = true;

        const auto g = run_capture_backward(cam, model, ex, false, true);

        // 1. Finite-difference check on in-band splat 0 raw_opacity (< 1e-3 relative error).
        constexpr float kEps = 1e-3f;
        auto m_plus = make_model(op0 + kEps);
        auto m_minus = make_model(op0 - kEps);
        const double fd_grad = (eval_solid_loss(m_plus, kWeight) - eval_solid_loss(m_minus, kWeight)) / (2.0 * kEps);
        const double ana_grad = static_cast<double>(g.opacity.ptr<float>()[0]);
        EXPECT_LT(ana_grad, -1e-4);
        EXPECT_LT(std::abs(ana_grad - fd_grad) / std::max(std::abs(fd_grad), 1e-8), 2e-3);

        // 2. Out-of-band splats (front & back) receive exact zero opacity gradient.
        EXPECT_EQ(g.opacity.ptr<float>()[1], 0.0f);
        EXPECT_EQ(g.opacity.ptr<float>()[2], 0.0f);

        // 3. Pure opacity-only: zero gradient on means, scales, rotations, and sh0.
        for (size_t i = 0; i < g.means.numel(); ++i)
            EXPECT_EQ(g.means.ptr<float>()[i], 0.0f);
        for (size_t i = 0; i < g.scaling.numel(); ++i)
            EXPECT_EQ(g.scaling.ptr<float>()[i], 0.0f);
        for (size_t i = 0; i < g.rotation.numel(); ++i)
            EXPECT_EQ(g.rotation.ptr<float>()[i], 0.0f);

        // 4. Zero gradient when pixel alpha is already saturated >= 0.995 across every pixel
        //    (two overlapping opaque layers since max_fragment_alpha clamps any single splat at 0.99).
        auto sat_model = make_test_splats(
            {{0.0f, 0.0f, kSolidZ}, {0.0f, 0.0f, kSolidZ + 0.01f}},
            {std::log(40.0f), std::log(40.0f)},
            {logit_f(0.995f), logit_f(0.995f)},
            {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
        const auto g_sat = run_capture_backward(cam, sat_model, ex, false, true);
        EXPECT_EQ(g_sat.opacity.ptr<float>()[0], 0.0f);
        EXPECT_EQ(g_sat.opacity.ptr<float>()[1], 0.0f);

        // 5. Sentinel -1.0f (eroded sealed foreground without LiDAR depth) pushes ALL visible splats
        //    regardless of depth toward A_p >= 0.995 with exact log-barrier finite-difference match.
        {
            const Tensor seal_fg_map = Tensor::full({H, W}, -1.0f, Device::CUDA);
            FastGSFusedExtraGradients ex_fg;
            ex_fg.lidar_solid_depth_map = seal_fg_map.ptr<float>();
            ex_fg.lidar_solid_weight = kWeight;
            ex_fg.value_only_geometry_grad = true;
            const auto g_fg = run_capture_backward(cam, model, ex_fg, false, true);
            const double fg_ana = static_cast<double>(g_fg.opacity.ptr<float>()[0]);
            const double fg_fd = fd_grad * (0.12 / 0.15);
            EXPECT_LT(fg_ana, -1e-4);
            EXPECT_LT(std::abs(fg_ana - fg_fd) / std::max(std::abs(fg_fd), 1e-8), 2e-3);
            // Depth-unrestricted: splats at z=3.5m and z=6.5m also receive negative (opacity-increasing) pull.
            EXPECT_LT(g_fg.opacity.ptr<float>()[1], -1e-5f);
            EXPECT_LT(g_fg.opacity.ptr<float>()[2], -1e-5f);
        }

        // 6. Sentinel -2.0f (eroded verified OPEN_SKY) carves visible splats toward A_p -> 0
        //    with strictly positive opacity gradient (driving raw_opacity down) and honors lidar_solid_band_mask.
        {
            const Tensor sky_carve_map = Tensor::full({H, W}, -2.0f, Device::CUDA);
            FastGSFusedExtraGradients ex_sky;
            ex_sky.lidar_solid_depth_map = sky_carve_map.ptr<float>();
            ex_sky.lidar_solid_weight = kWeight;
            ex_sky.value_only_geometry_grad = true;
            const auto g_sky = run_capture_backward(cam, model, ex_sky, false, true);
            EXPECT_GT(g_sky.opacity.ptr<float>()[0], 1e-4f);
            EXPECT_GT(g_sky.opacity.ptr<float>()[1], 1e-5f);
            EXPECT_GT(g_sky.opacity.ptr<float>()[2], 1e-5f);

            // Protect splat 0 via lidar_solid_band_mask -> exact zero sky-carve gradient on splat 0.
            const Tensor prot = Tensor::from_vector(std::vector<bool>{true, false, false}, {3}, Device::CUDA);
            ex_sky.lidar_solid_band_mask = prot.ptr<bool>();
            ex_sky.lidar_solid_band_mask_n = 3;
            const auto g_prot = run_capture_backward(cam, model, ex_sky, false, true);
            EXPECT_EQ(g_prot.opacity.ptr<float>()[0], 0.0f);
            EXPECT_GT(g_prot.opacity.ptr<float>()[1], 1e-5f);

            // Capture-volume guard (SfM path): splats inside sky_carve_cap_radius get exact zero carve gradient
            // even without lidar_solid_band_mask, while splats outside the capture radius still get carved.
            FastGSFusedExtraGradients ex_cap;
            ex_cap.lidar_solid_depth_map = sky_carve_map.ptr<float>();
            ex_cap.lidar_solid_weight = kWeight;
            ex_cap.value_only_geometry_grad = true;
            ex_cap.sky_carve_cap_center_x = 0.0f;
            ex_cap.sky_carve_cap_center_y = 0.0f;
            ex_cap.sky_carve_cap_center_z = 0.0f;
            ex_cap.sky_carve_cap_radius = 5.2f; // encloses splat 0 (5.0m) & splat 1 (3.55m), excludes splat 2 (6.53m)
            const auto g_cap = run_capture_backward(cam, model, ex_cap, false, true);
            EXPECT_EQ(g_cap.opacity.ptr<float>()[0], 0.0f);
            EXPECT_EQ(g_cap.opacity.ptr<float>()[1], 0.0f);
            EXPECT_GT(g_cap.opacity.ptr<float>()[2], 1e-6f);

            // Confirmed multi-view free-space sky floater inside sky_carve_cap_radius (sky>=2 && sky>2*fg)
            // gets carved, while verified surface splats stay strictly protected inside r_cap.
            auto fg_votes = Tensor::from_vector(std::vector<int32_t>{4, 1, 0}, {3}, Device::CUDA);
            auto sky_votes = Tensor::from_vector(std::vector<int32_t>{2, 4, 0}, {3}, Device::CUDA);
            ex_cap.sfm_sky_vote_fg = fg_votes.ptr<int32_t>();
            ex_cap.sfm_sky_vote_sky = sky_votes.ptr<int32_t>();
            ex_cap.sfm_sky_vote_n = 3;
            const auto g_voted = run_capture_backward(cam, model, ex_cap, false, true);
            EXPECT_EQ(g_voted.opacity.ptr<float>()[0], 0.0f);
            EXPECT_GT(g_voted.opacity.ptr<float>()[1], 1e-5f);
            EXPECT_GT(g_voted.opacity.ptr<float>()[2], 1e-6f);
        }

        // 7. Zero-weight bit-identity check.
        FastGSFusedExtraGradients ex_off;
        ex_off.lidar_solid_depth_map = solid_depth.ptr<float>();
        ex_off.lidar_solid_weight = 0.0f;
        const auto g_off = run_capture_backward(cam, model, ex_off, false, true);
        const auto g_def = run_capture_backward(cam, model, FastGSFusedExtraGradients{}, false, true);
        for (size_t i = 0; i < g_off.opacity.numel(); ++i)
            EXPECT_EQ(g_off.opacity.ptr<float>()[i], g_def.opacity.ptr<float>()[i]);
    }

    TEST(FastGSForwardMaskTest, LidarLosFiveTapConsistencyAndSolidBandImmunity) {
        constexpr int W = 32, H = 32;
        constexpr float fx = 32.0f, fy = 32.0f, cx = 16.0f, cy = 16.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "los_safe", "", {}, W, H, 0);

        // Uniform wall at z = 6.0m everywhere except a 1-px X-ray jump near (24, 16) where neighbors sit at 2.0m.
        std::vector<float> depth_h(static_cast<size_t>(W * H), 6.0f);
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                if (dx == 0 && dy == 0)
                    continue;
                depth_h[static_cast<size_t>((16 + dy) * W + (24 + dx))] = 2.0f;
            }
        }
        const Tensor depth_gpu = Tensor::from_vector(depth_h, {H, W}, Device::CUDA);

        // Splat 0: protected solid-band splat at (-0.6, 0, 3.0) in front of uniform 6m wall.
        // Splat 1: unprotected floater at (0.0, 0, 3.0) in front of uniform 6m wall.
        auto model = make_test_splats(
            {{-0.6f, 0.0f, 3.0f}, {0.0f, 0.0f, 3.0f}},
            {std::log(0.08f), std::log(0.08f)},
            {logit_f(0.60f), logit_f(0.60f)},
            {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
        const Tensor solid_band = Tensor::from_vector(std::vector<bool>{true, false}, {2}, Device::CUDA);

        FastGSFusedExtraGradients ex;
        ex.lidar_depth_map = depth_gpu.ptr<float>();
        ex.lidar_los_weight = 1.0f;
        ex.lidar_solid_band_mask = solid_band.ptr<bool>();
        ex.lidar_solid_band_mask_n = 2;

        const auto g = run_capture_backward(cam, model, ex, false, true);
        EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);  // solid-band protected -> zero LOS
        EXPECT_GT(g.opacity.ptr<float>()[1], 1e-4f); // unprotected front floater -> carved
    }

    TEST(FastGSForwardMaskTest, V6WallBehindBarF4AndRecessedWindowSafeLos) {
        constexpr int W = 32, H = 32;
        constexpr float fx = 32.0f, fy = 32.0f, cx = 16.0f, cy = 16.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "los_v6", "", {}, W, H, 0);

        // Part 1 (F4): Center pixel (16, 16) sees back wall at 6.0m while left neighbor (15, 16) hits bar at 2.0m.
        // Splat 0: bar fragment at (0, 0, 2.0) -> protected by d_near bar band (zero LOS)!
        // Splat 1: mid-air puff at (0, 0, 4.0) between bar and wall -> CARVED by F4!
        {
            std::vector<float> depth_h(static_cast<size_t>(W * H), 0.0f);
            depth_h[16 * W + 16] = 6.0f;
            depth_h[16 * W + 15] = 2.0f;
            depth_h[16 * W + 17] = 6.0f;
            depth_h[15 * W + 16] = 6.0f;
            depth_h[17 * W + 16] = 6.0f;
            const Tensor depth_gpu = Tensor::from_vector(depth_h, {H, W}, Device::CUDA);

            auto model = make_test_splats(
                {{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, 4.0f}},
                {std::log(0.02f), std::log(0.05f)},
                {logit_f(0.40f), logit_f(0.40f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            FastGSFusedExtraGradients ex;
            ex.lidar_depth_map = depth_gpu.ptr<float>();
            ex.lidar_los_weight = 1.0f;

            const auto g = run_capture_backward(cam, model, ex, false, true);
            EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);  // on foreground bar -> spared!
            EXPECT_GT(g.opacity.ptr<float>()[1], 1e-5f); // mid-air puff behind bar -> carved!
        }

        // Part 2: Unmeasured rays (all LiDAR depth == 0, e.g. dark recessed tower windows) must NOT
        // apply blind LOS opacity carving against rendered back surfaces (prevents window holes!).
        {
            const Tensor zero_depth = Tensor::zeros({H, W}, Device::CUDA);
            auto model = make_test_splats(
                {{0.0f, 0.0f, 4.0f}, {0.0f, 0.0f, 8.0f}},
                {std::log(0.25f), std::log(6.0f)},
                {logit_f(0.25f), logit_f(0.99f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            FastGSFusedExtraGradients ex_on;
            ex_on.lidar_depth_map = zero_depth.ptr<float>();
            ex_on.lidar_los_weight = 1.0f;
            const auto g_on = run_capture_backward(cam, model, ex_on, false, true);

            EXPECT_EQ(g_on.opacity.ptr<float>()[0], 0.0f); // unmeasured ray -> no blind LOS hole-carving!
            EXPECT_EQ(g_on.opacity.ptr<float>()[1], 0.0f);
        }
    }

    TEST(FastGSForwardMaskTest, LidarSolidBandTauSealsFrontWallWithOpaqueRearAndRespectsFrontOccluder) {
        constexpr int W = 32, H = 32;
        constexpr float fx = 32.0f, fy = 32.0f, cx = 16.0f, cy = 16.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "solid_band_tau", "", {}, W, H, 0);

        constexpr float kSolidZ = 5.0f;
        constexpr float kWeight = 2.0f;
        const Tensor solid_depth = Tensor::full({H, W}, kSolidZ, Device::CUDA);
        FastGSFusedExtraGradients ex;
        ex.lidar_solid_depth_map = solid_depth.ptr<float>();
        ex.lidar_solid_weight = kWeight;
        ex.value_only_geometry_grad = true;

        // 1. Semi-transparent front wall at z=5.0m (op=0.45 -> T_band=0.55) backed by opaque rear wall at z=7.0m
        //    (total pixel alpha a_p >= 0.9999 > 0.995). Front wall MUST receive strong negative (sealing) gradient
        //    matching finite difference on L_band(T_band, 0.02), while rear wall receives exact zero gradient.
        {
            auto make_two_wall = [&](const float raw_op_front) {
                return make_test_splats(
                    {{0.0f, 0.0f, kSolidZ}, {0.0f, 0.0f, 7.0f}, {0.0f, 0.0f, 7.05f}},
                    {std::log(40.0f), std::log(40.0f), std::log(40.0f)},
                    {raw_op_front, logit_f(0.995f), logit_f(0.995f)},
                    {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            };
            const float op_front = logit_f(0.45f);
            auto model = make_two_wall(op_front);
            const auto g = run_capture_backward(cam, model, ex, false, true);

            // Verify total alpha really is saturated (>= 0.999) so total-alpha sealing alone would have done nothing.
            for (int i = 0; i < W * H; ++i)
                ASSERT_GT(g.alpha.ptr<float>()[i], 0.999f);

            // Analytic vs exact finite difference of band loss (front splat alone has T_band = 1 - a_front).
            auto eval_band_loss = [&](const float raw_op) -> double {
                auto front_only = make_test_splats(
                    {{0.0f, 0.0f, kSolidZ}}, {std::log(40.0f)}, {raw_op}, {{0.0f, 0.0f, 0.0f}});
                Tensor bg = Tensor::zeros({3}, Device::CUDA);
                auto fwd = fast_rasterize_forward(cam, front_only, bg, 0, 0, 0, 0, false, {}, false, true);
                EXPECT_TRUE(fwd.has_value());
                const auto a_cpu = fwd->first.alpha.cpu().contiguous();
                const float* ap = a_cpu.ptr<float>();
                constexpr double kTargetBandT = 0.02;
                const double kLogTargetBandT = std::log(kTargetBandT);
                constexpr double kDelta = 0.25;
                double sum = 0.0;
                for (int i = 0; i < W * H; ++i) {
                    const double tau = -std::log1p(-static_cast<double>(ap[i]));
                    const double log_excess = std::max(0.0, -tau - kLogTargetBandT);
                    const double psi = (log_excess <= kDelta) ? (0.5 * log_excess * log_excess / kDelta)
                                                              : (log_excess - 0.5 * kDelta);
                    sum += psi;
                }
                fwd->second.release_forward_context();
                return 0.15 * static_cast<double>(kWeight) * sum / static_cast<double>(W * H);
            };
            constexpr float kEps = 1e-3f;
            const double fd_grad = (eval_band_loss(op_front + kEps) - eval_band_loss(op_front - kEps)) / (2.0 * kEps);
            const double ana_grad = static_cast<double>(g.opacity.ptr<float>()[0]);
            EXPECT_LT(ana_grad, -1e-2);
            EXPECT_LT(std::abs(ana_grad - fd_grad) / std::max(std::abs(fd_grad), 1e-8), 2e-3);

            // Rear wall splats receive exact zero opacity gradient; all geometry gradients remain exact zero.
            EXPECT_EQ(g.opacity.ptr<float>()[1], 0.0f);
            EXPECT_EQ(g.opacity.ptr<float>()[2], 0.0f);
            for (size_t i = 0; i < g.means.numel(); ++i)
                EXPECT_EQ(g.means.ptr<float>()[i], 0.0f);
            for (size_t i = 0; i < g.scaling.numel(); ++i)
                EXPECT_EQ(g.scaling.ptr<float>()[i], 0.0f);
            for (size_t i = 0; i < g.rotation.numel(); ++i)
                EXPECT_EQ(g.rotation.ptr<float>()[i], 0.0f);
        }

        // 2. Non-pancaking target T_band <= 0.02: two moderate 0.87 layers inside the forgiving rough-surface band
        //    (at z=4.89m and z=5.14m -> T_band = 0.13^2 = 0.0169 < 0.02) MUST receive exact ZERO grad both
        //    with AND without an opaque rear wall (proving 98% target is NOT overridden by 99.5% total alpha!).
        {
            auto rough_solid_with_rear = make_test_splats(
                {{0.0f, 0.0f, kSolidZ - 0.11f}, {0.0f, 0.0f, kSolidZ + 0.14f}, {0.0f, 0.0f, 7.0f}},
                {std::log(40.0f), std::log(40.0f), std::log(40.0f)},
                {logit_f(0.87f), logit_f(0.87f), logit_f(0.995f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g = run_capture_backward(cam, rough_solid_with_rear, ex, false, true);
            EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);
            EXPECT_EQ(g.opacity.ptr<float>()[1], 0.0f);
            EXPECT_EQ(g.opacity.ptr<float>()[2], 0.0f);

            // 2b. Single-layer rough surface (NO rear wall): a_p = 1 - 0.0169 = 0.9831 < 0.995, yet
            //     T_band = 0.0169 <= 0.02 -> MUST still receive exact ZERO grad (zero grass pancaking!).
            auto rough_solid_no_rear = make_test_splats(
                {{0.0f, 0.0f, kSolidZ - 0.11f}, {0.0f, 0.0f, kSolidZ + 0.14f}},
                {std::log(40.0f), std::log(40.0f)},
                {logit_f(0.87f), logit_f(0.87f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g_norear = run_capture_backward(cam, rough_solid_no_rear, ex, false, true);
            ASSERT_LT(g_norear.alpha.ptr<float>()[W * H / 2], 0.99f);
            EXPECT_EQ(g_norear.opacity.ptr<float>()[0], 0.0f);
            EXPECT_EQ(g_norear.opacity.ptr<float>()[1], 0.0f);
        }

        // 3. Opaque foreground occluder at z=3.0m (front_T = 0.03 < 0.05) in front of semi-transparent wall at z=5.0m:
        //    band_tau must NOT falsely crank the occluded wall at z=5.0m (both WITH and WITHOUT an opaque rear wall).
        {
            auto occluded_with_rear = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, kSolidZ}, {0.0f, 0.0f, 7.0f}},
                {std::log(40.0f), std::log(40.0f), std::log(40.0f)},
                {logit_f(0.97f), logit_f(0.40f), logit_f(0.995f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g = run_capture_backward(cam, occluded_with_rear, ex, false, true);
            EXPECT_EQ(g.opacity.ptr<float>()[0], 0.0f);
            EXPECT_EQ(g.opacity.ptr<float>()[1], 0.0f);
            EXPECT_EQ(g.opacity.ptr<float>()[2], 0.0f);

            // 3b. Same occluder WITHOUT rear wall (a_p = 1 - 0.03*0.60 = 0.982 < 0.995):
            //     front_T < 0.05 guard MUST still prevent any gradient on the occluded wall!
            auto occluded_no_rear = make_test_splats(
                {{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, kSolidZ}},
                {std::log(40.0f), std::log(40.0f)},
                {logit_f(0.97f), logit_f(0.40f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
            const auto g_norear = run_capture_backward(cam, occluded_no_rear, ex, false, true);
            ASSERT_LT(g_norear.alpha.ptr<float>()[W * H / 2], 0.99f);
            EXPECT_EQ(g_norear.opacity.ptr<float>()[0], 0.0f);
            EXPECT_EQ(g_norear.opacity.ptr<float>()[1], 0.0f);
        }

        // 4. Separate lidar_band_depth_map alongside sentinel lidar_solid_depth_map (-1/-2/0, as in post-45% SfM
        //    sealing): seals measured front walls backed by an opaque rear wall, suppresses erroneous sky carve (-2)
        //    on measured solid pixels, and leaves unmeasured (band_depth == 0) pixels identical to sentinel-only.
        {
            // Left half: measured LiDAR solid wall (band_depth = 5.0m) with sentinel -2.0f;
            // Right half: unmeasured open sky (band_depth = 0.0f) with sentinel -2.0f.
            std::vector<float> band_h(static_cast<size_t>(W * H), 0.0f);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W / 2; ++x)
                    band_h[static_cast<size_t>(y * W + x)] = kSolidZ;
            const Tensor band_depth = Tensor::from_vector(band_h, {H, W}, Device::CUDA);
            const Tensor sky_sentinels = Tensor::full({H, W}, -2.0f, Device::CUDA);

            // Splat 0: left half front wall at z=5.0m (op=0.45) backed by opaque rear wall (splat 1 at z=7.0m);
            // Splat 2: right half sky floater at z=5.0m (op=0.45) on unmeasured pixels -> still sky-carved (> 0).
            auto model = make_test_splats(
                {{-1.5f, 0.0f, kSolidZ}, {0.0f, 0.0f, 7.0f}, {1.5f, 0.0f, kSolidZ}},
                {std::log(0.25f), std::log(40.0f), std::log(0.25f)},
                {logit_f(0.45f), logit_f(0.995f), logit_f(0.45f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});

            FastGSFusedExtraGradients ex_combo;
            ex_combo.lidar_solid_depth_map = sky_sentinels.ptr<float>();
            ex_combo.lidar_solid_weight = 0.7f;
            ex_combo.lidar_band_depth_map = band_depth.ptr<float>();
            ex_combo.lidar_band_weight = kWeight;
            ex_combo.value_only_geometry_grad = true;
            const auto g_combo = run_capture_backward(cam, model, ex_combo, false, true);

            FastGSFusedExtraGradients ex_sky_only;
            ex_sky_only.lidar_solid_depth_map = sky_sentinels.ptr<float>();
            ex_sky_only.lidar_solid_weight = 0.7f;
            ex_sky_only.value_only_geometry_grad = true;
            const auto g_sky_only = run_capture_backward(cam, model, ex_sky_only, false, true);

            // Left measured wall splat gets sealing (< 0) instead of sky carving (> 0).
            EXPECT_LT(g_combo.opacity.ptr<float>()[0], -1e-4f);
            EXPECT_GT(g_sky_only.opacity.ptr<float>()[0], 1e-4f);
            // Right unmeasured sky splat matches sentinel-only sky carving identically.
            EXPECT_GT(g_combo.opacity.ptr<float>()[2], 1e-4f);
            EXPECT_NEAR(g_combo.opacity.ptr<float>()[2], g_sky_only.opacity.ptr<float>()[2], 1e-6f);
        }

        // 5. Radial lidar_band_depth_map (multi-view undistorted pinhole sub-view): off-axis wall at
        //    (x=2.0, y=0.0, z=5.0) has radial depth sqrt(2^2 + 5^2) = 5.385m (> z + back_margin = 5.15m).
        //    With lidar_depth_is_radial=true and valid intrinsics, band_tau converts radial->z=5.0m and seals
        //    the front wall while leaving the opaque rear wall at exact zero; with lidar_depth_is_radial=false,
        //    the radial map would miss the z=5.0m front wall.
        {
            std::vector<float> radial_band_h(static_cast<size_t>(W * H), 0.0f);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const float rx = (static_cast<float>(x) + 0.5f - cx) / fx;
                    const float ry = (static_cast<float>(y) + 0.5f - cy) / fy;
                    radial_band_h[static_cast<size_t>(y * W + x)] =
                        kSolidZ * std::sqrt(1.0f + rx * rx + ry * ry);
                }
            }
            const Tensor radial_band = Tensor::from_vector(radial_band_h, {H, W}, Device::CUDA);

            // Off-axis small splat at (2.0, 0.0, 5.0) projects near x = 16 + 32*(2/5) = 28.8 -> radial ~5.385m.
            auto offaxis = make_test_splats(
                {{2.0f, 0.0f, kSolidZ}, {0.0f, 0.0f, 7.0f}},
                {std::log(0.18f), std::log(40.0f)},
                {logit_f(0.45f), logit_f(0.995f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});

            FastGSFusedExtraGradients ex_rad;
            ex_rad.lidar_band_depth_map = radial_band.ptr<float>();
            ex_rad.lidar_band_weight = kWeight;
            ex_rad.lidar_depth_is_radial = true;
            ex_rad.lidar_ray_fx = fx;
            ex_rad.lidar_ray_fy = fy;
            ex_rad.lidar_ray_cx = cx;
            ex_rad.lidar_ray_cy = cy;
            ex_rad.value_only_geometry_grad = true;
            const auto g_rad = run_capture_backward(cam, offaxis, ex_rad, false, true);
            EXPECT_LT(g_rad.opacity.ptr<float>()[0], -1e-4f);
            EXPECT_EQ(g_rad.opacity.ptr<float>()[1], 0.0f);

            // Without radial conversion, raw radial 5.385m puts z=5.0m outside the 5.385 - 0.135 = 5.25m band.
            FastGSFusedExtraGradients ex_nonrad = ex_rad;
            ex_nonrad.lidar_depth_is_radial = false;
            const auto g_nonrad = run_capture_backward(cam, offaxis, ex_nonrad, false, true);
            EXPECT_EQ(g_nonrad.opacity.ptr<float>()[0], 0.0f);
        }
    }

    TEST(FastGSForwardMaskTest, ZconcValidPixelMaskZeroesAllTermsOnIgnoredPixels) {
        constexpr int W = 32, H = 32;
        constexpr float fx = 32.0f, fy = 32.0f, cx = 16.0f, cy = 16.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "zconc_mask", "", {}, W, H, 0);

        // Left splat projects around x = 8, right splat projects around x = 24; both at z = 4.0m.
        auto make_pair = [&]() {
            return make_test_splats(
                {{-1.0f, 0.0f, 4.0f}, {1.0f, 0.0f, 4.0f}},
                {std::log(0.18f), std::log(0.18f)},
                {logit_f(0.55f), logit_f(0.55f)},
                {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}});
        };

        // Half-image mask: left half [0..15] ignored (0.0f or NaN), right half [16..31] valid (1.0f).
        std::vector<float> half_mask_h(static_cast<size_t>(W * H), 1.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W / 2; ++x) {
                half_mask_h[static_cast<size_t>(y * W + x)] =
                    (y == 0 && x == 0) ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
            }
        }
        const Tensor half_mask = Tensor::from_vector(half_mask_h, {H, W}, Device::CUDA);
        const Tensor zero_mask = Tensor::zeros({H, W}, Device::CUDA);

        // Test 1: measured solid wall + band_tau + conic + depth coherence + LOS carving on half-masked image.
        {
            const Tensor solid_depth = Tensor::full({H, W}, 4.0f, Device::CUDA);
            const Tensor lidar_depth = Tensor::full({H, W}, 6.0f, Device::CUDA); // behind splats -> LOS carve
            FastGSFusedExtraGradients ex;
            ex.depth_coherence_reg_weight = 1.0f;
            ex.lidar_depth_map = lidar_depth.ptr<float>();
            ex.lidar_los_weight = 1.5f;
            ex.lidar_solid_depth_map = solid_depth.ptr<float>();
            ex.lidar_solid_weight = 2.0f;
            ex.lidar_band_conic_scale = 0.5f;
            ex.valid_pixel_mask = zero_mask.ptr<float>();
            ex.value_only_geometry_grad = true;

            auto m_zero = make_pair();
            const auto g_zero = run_capture_backward(cam, m_zero, ex, false, true);
            for (size_t i = 0; i < g_zero.opacity.numel(); ++i)
                EXPECT_EQ(g_zero.opacity.ptr<float>()[i], 0.0f);
            for (size_t i = 0; i < g_zero.means.numel(); ++i)
                EXPECT_EQ(g_zero.means.ptr<float>()[i], 0.0f);
            for (size_t i = 0; i < g_zero.scaling.numel(); ++i)
                EXPECT_EQ(g_zero.scaling.ptr<float>()[i], 0.0f);
            for (size_t i = 0; i < g_zero.rotation.numel(); ++i)
                EXPECT_EQ(g_zero.rotation.ptr<float>()[i], 0.0f);

            // Half-mask: left splat (index 0) is strictly inside ignored half -> exact 0; right splat nonzero!
            ex.valid_pixel_mask = half_mask.ptr<float>();
            auto m_half = make_pair();
            const auto g_half = run_capture_backward(cam, m_half, ex, false, true);
            EXPECT_EQ(g_half.opacity.ptr<float>()[0], 0.0f);
            EXPECT_EQ(g_half.means.ptr<float>()[0 * 3 + 2], 0.0f);
            for (int a = 0; a < 3; ++a)
                EXPECT_EQ(g_half.scaling.ptr<float>()[0 * 3 + a], 0.0f);
            EXPECT_NE(g_half.opacity.ptr<float>()[1], 0.0f);
            EXPECT_LT(g_half.scaling.ptr<float>()[1 * 3 + 0], -1e-6f);
        }

        // Test 2: -1.0 sentinel sealing, -2.0 sky carving, and standalone lidar_band_depth_map all zero on mask=0.
        for (const float sentinel : {-1.0f, -2.0f}) {
            const Tensor seal_map = Tensor::full({H, W}, sentinel, Device::CUDA);
            FastGSFusedExtraGradients ex;
            ex.lidar_solid_depth_map = seal_map.ptr<float>();
            ex.lidar_solid_weight = 2.0f;
            ex.valid_pixel_mask = zero_mask.ptr<float>();
            ex.value_only_geometry_grad = true;
            auto m = make_pair();
            const auto g = run_capture_backward(cam, m, ex, false, true);
            for (size_t i = 0; i < g.opacity.numel(); ++i)
                EXPECT_EQ(g.opacity.ptr<float>()[i], 0.0f) << "sentinel=" << sentinel;
        }
        {
            const Tensor band_map = Tensor::full({H, W}, 4.0f, Device::CUDA);
            FastGSFusedExtraGradients ex;
            ex.lidar_band_depth_map = band_map.ptr<float>();
            ex.lidar_band_weight = 2.0f;
            ex.lidar_band_conic_scale = 0.5f;
            ex.valid_pixel_mask = zero_mask.ptr<float>();
            ex.value_only_geometry_grad = true;
            auto m = make_pair();
            const auto g = run_capture_backward(cam, m, ex, false, true);
            for (size_t i = 0; i < g.opacity.numel(); ++i)
                EXPECT_EQ(g.opacity.ptr<float>()[i], 0.0f);
            for (size_t i = 0; i < g.scaling.numel(); ++i)
                EXPECT_EQ(g.scaling.ptr<float>()[i], 0.0f);
        }
    }

    TEST(FastGSForwardMaskTest, BandTauConicGradMatchesFiniteDifferencesAndExpandsSaturatedWall) {
        constexpr int W = 32, H = 32;
        constexpr float fx = 32.0f, fy = 32.0f, cx = 16.0f, cy = 16.0f;
        const Tensor R = Tensor::eye(3, Device::CUDA);
        const Tensor T = Tensor::zeros({3}, Device::CUDA);
        Camera cam(R, T, fx, fy, cx, cy, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "band_conic_fd", "", {}, W, H, 0);

        constexpr float kSolidZ = 4.0f;
        constexpr float kWeight = 2.0f;
        const Tensor solid_depth = Tensor::full({H, W}, kSolidZ, Device::CUDA);

        auto make_aniso = [&](const std::array<float, 3>& ls, const std::array<float, 4>& q, const float raw_op) {
            Tensor means = Tensor::from_vector({0.05f, -0.04f, kSolidZ}, {1, 3}, Device::CUDA);
            Tensor sh0 = Tensor::zeros({1, 1, 3}, Device::CUDA);
            Tensor shN = Tensor::zeros({1, 0, 3}, Device::CUDA);
            Tensor scaling = Tensor::from_vector({ls[0], ls[1], ls[2]}, {1, 3}, Device::CUDA);
            Tensor rotation = Tensor::from_vector({q[0], q[1], q[2], q[3]}, {1, 4}, Device::CUDA);
            Tensor opacity = Tensor::from_vector({raw_op}, {1, 1}, Device::CUDA);
            return SplatData(0, std::move(means), std::move(sh0), std::move(shN),
                             std::move(scaling), std::move(rotation), std::move(opacity), 1.0f);
        };

        std::array<float, 4> base_q = {0.95f, 0.12f, -0.10f, 0.27f};
        const float qn = std::sqrt(base_q[0] * base_q[0] + base_q[1] * base_q[1] +
                                   base_q[2] * base_q[2] + base_q[3] * base_q[3]);
        for (float& v : base_q)
            v /= qn;
        const float base_op = logit_f(0.60f); // a <= 0.60 < 0.95 -> exact 1/(1 - a)

        // Part A: Compact anisotropic rotated splat (sigma_1 * sigma_2 <= 4 px^2 so area_norm == 1.0 exactly)
        // on a 4x4 frame (every pixel well above min_alpha_threshold = 1/255) -> exact finite-diff parity
        // across ALL 3 scale axes AND ALL 4 quaternion components!
        {
            constexpr int Wf = 4, Hf = 4;
            Camera cam_fd(R, T, 8.0f, 8.0f, 2.0f, 2.0f, Tensor{}, Tensor{},
                          CameraModelType::PINHOLE, "band_conic_exact", "", {}, Wf, Hf, 0);
            const Tensor sd_fd = Tensor::full({Hf, Wf}, kSolidZ, Device::CUDA);
            const std::array<float, 3> ls_fd = {std::log(1.0f), std::log(0.60f), std::log(0.20f)};

            auto eval_band_loss = [&](const std::array<float, 3>& ls, const std::array<float, 4>& q) -> double {
                auto m = make_aniso(ls, q, base_op);
                Tensor bg = Tensor::zeros({3}, Device::CUDA);
                auto fwd = fast_rasterize_forward(cam_fd, m, bg, 0, 0, 0, 0, false, {}, false, true);
                EXPECT_TRUE(fwd.has_value());
                const auto a_cpu = fwd->first.alpha.cpu().contiguous();
                const float* ap = a_cpu.ptr<float>();
                constexpr double kTargetBandT = 0.02;
                const double kLogTargetBandT = std::log(kTargetBandT);
                constexpr double kDelta = 0.25;
                double sum = 0.0;
                for (int i = 0; i < Wf * Hf; ++i) {
                    const double tau = -std::log1p(-static_cast<double>(ap[i]));
                    const double log_excess = std::max(0.0, -tau - kLogTargetBandT);
                    const double psi = (log_excess <= kDelta) ? (0.5 * log_excess * log_excess / kDelta)
                                                              : (log_excess - 0.5 * kDelta);
                    sum += psi;
                }
                fwd->second.release_forward_context();
                return 0.15 * static_cast<double>(kWeight) * sum / static_cast<double>(Wf * Hf);
            };

            auto model = make_aniso(ls_fd, base_q, base_op);
            FastGSFusedExtraGradients ex;
            ex.lidar_solid_depth_map = sd_fd.ptr<float>();
            ex.lidar_solid_weight = kWeight;
            ex.lidar_band_conic_scale = 1.0f;
            ex.value_only_geometry_grad = true;
            const auto g = run_capture_backward(cam_fd, model, ex, false, true);

            constexpr float kEps = 1e-3f;
            for (int a = 0; a < 3; ++a) {
                auto lp = ls_fd;
                auto lm = ls_fd;
                lp[a] += kEps;
                lm[a] -= kEps;
                const double fd = (eval_band_loss(lp, base_q) - eval_band_loss(lm, base_q)) / (2.0 * kEps);
                const double ana = static_cast<double>(g.scaling.ptr<float>()[a]);
                EXPECT_NEAR(ana, fd, std::max(1e-4, 3e-3 * std::abs(fd))) << "scale axis " << a;
            }
            EXPECT_LT(g.scaling.ptr<float>()[0], -1e-3f); // negative grad -> Adam widens splat!
            EXPECT_LT(g.scaling.ptr<float>()[1], -1e-3f);

            for (int k = 0; k < 4; ++k) {
                auto qp = base_q;
                auto qm = base_q;
                qp[k] += kEps;
                qm[k] -= kEps;
                const double fd = (eval_band_loss(ls_fd, qp) - eval_band_loss(ls_fd, qm)) / (2.0 * kEps);
                const double ana = static_cast<double>(g.rotation.ptr<float>()[k]);
                EXPECT_NEAR(ana, fd, std::max(1e-4, 5e-3 * std::abs(fd))) << "quat comp " << k;
            }
        }

        // Part B: Large screen-space pancake (sigma_1 * sigma_2 >> 4 px^2) is strongly damped by
        // area normalization so band_tau -> grad_conic cannot cause sigma^2 pancake runaway on lawns.
        {
            const std::array<float, 3> ls_big = {std::log(3.0f), std::log(2.0f), std::log(0.4f)};
            auto model = make_aniso(ls_big, base_q, base_op);
            FastGSFusedExtraGradients ex;
            ex.lidar_solid_depth_map = solid_depth.ptr<float>();
            ex.lidar_solid_weight = kWeight;
            ex.lidar_band_conic_scale = 1.0f;
            ex.value_only_geometry_grad = true;
            const auto g = run_capture_backward(cam, model, ex, false, true);
            // sigma_1 ~ 24px, sigma_2 ~ 16px -> area_norm ~ 4 / 384 ~ 0.0104 -> |grad_scale| << 1e-3!
            EXPECT_LT(g.scaling.ptr<float>()[0], 0.0f);
            EXPECT_LT(std::abs(g.scaling.ptr<float>()[0]), 5e-4f);
        }

        // Part C: Saturated o = 0.9999 rice-grain wall surfel -> opacity grad is nearly dead (~o(1-o)),
        // while tangential scale grad from band_tau -> grad_conic stays strong and negative (widening)!
        {
            auto sat_wall = make_aniso({std::log(0.25f), std::log(0.25f), std::log(0.01f)},
                                       {1.0f, 0.0f, 0.0f, 0.0f}, logit_f(0.9999f));
            FastGSFusedExtraGradients ex;
            ex.lidar_solid_depth_map = solid_depth.ptr<float>();
            ex.lidar_solid_weight = kWeight;
            ex.lidar_band_conic_scale = 0.5f;
            ex.value_only_geometry_grad = true;
            const auto g = run_capture_backward(cam, sat_wall, ex, false, true);
            EXPECT_GT(std::abs(g.scaling.ptr<float>()[0]), 10.0f * std::abs(g.opacity.ptr<float>()[0]));
            EXPECT_LT(g.scaling.ptr<float>()[0], -1e-3f);
            EXPECT_LT(g.scaling.ptr<float>()[1], -1e-3f);
        }

        // Part D: Sentinel -1.0f (depthless FG) and -2.0f (open sky) MUST NEVER emit conic gradients!
        const std::array<float, 3> base_ls = {std::log(0.45f), std::log(0.20f), std::log(0.05f)};
        for (const float sentinel : {-1.0f, -2.0f}) {
            const Tensor sent_map = Tensor::full({H, W}, sentinel, Device::CUDA);
            auto m = make_aniso(base_ls, base_q, base_op);
            FastGSFusedExtraGradients ex;
            ex.lidar_solid_depth_map = sent_map.ptr<float>();
            ex.lidar_solid_weight = kWeight;
            ex.lidar_band_conic_scale = 1.0f;
            ex.value_only_geometry_grad = true;
            const auto g = run_capture_backward(cam, m, ex, false, true);
            for (int a = 0; a < 3; ++a)
                EXPECT_EQ(g.scaling.ptr<float>()[a], 0.0f) << "sentinel=" << sentinel << " axis=" << a;
            for (int k = 0; k < 4; ++k)
                EXPECT_EQ(g.rotation.ptr<float>()[k], 0.0f) << "sentinel=" << sentinel << " q=" << k;
        }
    }

    TEST(FastGSForwardMask, SurfaceDepthSparseAndDensePreprocessBackwardMatch) {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0)
            GTEST_SKIP() << "CUDA not available";

        constexpr int W = 64, H = 48;
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU);
        auto T = Tensor::zeros({3}, Device::CPU);
        Camera cam(R, T, 70.0f, 70.0f, W * 0.5f, H * 0.5f, Tensor(), Tensor(),
                   CameraModelType::PINHOLE, "sparse_surface_depth", "", {}, W, H, 0);
        auto make_tilted = [&]() {
            constexpr size_t n = 4;
            auto means = Tensor::from_vector({
                                                 0.0f,
                                                 0.0f,
                                                 3.0f,
                                                 0.25f,
                                                 -0.15f,
                                                 3.4f,
                                                 -0.20f,
                                                 0.18f,
                                                 2.8f,
                                                 0.10f,
                                                 0.05f,
                                                 4.0f,
                                             },
                                             {n, 3}, Device::CUDA);
            auto scales = Tensor::from_vector({
                                                  -1.2f,
                                                  -1.3f,
                                                  -3.2f,
                                                  -1.1f,
                                                  -1.4f,
                                                  -3.0f,
                                                  -1.3f,
                                                  -1.2f,
                                                  -3.4f,
                                                  -1.0f,
                                                  -1.2f,
                                                  -2.9f,
                                              },
                                              {n, 3}, Device::CUDA);
            auto rots = Tensor::from_vector({
                                                0.90f,
                                                0.15f,
                                                0.38f,
                                                -0.12f,
                                                0.88f,
                                                -0.25f,
                                                0.30f,
                                                0.25f,
                                                0.92f,
                                                0.20f,
                                                -0.32f,
                                                0.10f,
                                                0.95f,
                                                -0.10f,
                                                0.28f,
                                                -0.10f,
                                            },
                                            {n, 4}, Device::CUDA);
            auto sh0 = Tensor::full({n, 1, 3}, 0.5f, Device::CUDA);
            auto shN = Tensor::zeros({n, 0, 3}, Device::CUDA);
            auto op = Tensor::full({n}, 1.5f, Device::CUDA);
            return SplatData(0, means, sh0, shN, scales, rots, op, 1.0f);
        };

        std::vector<float> gd_vals(W * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                gd_vals[static_cast<size_t>(y) * W + x] =
                    0.02f * static_cast<float>(x - W / 2) - 0.015f * static_cast<float>(y - H / 2) + 0.1f;
        const Tensor grad_depth = Tensor::from_vector(gd_vals, {size_t{H}, size_t{W}}, Device::CUDA);
        const Tensor grad_img = Tensor::zeros({size_t{3}, size_t{H}, size_t{W}}, Device::CUDA);
        Tensor bg = Tensor::zeros({3}, Device::CUDA);

        auto run_step = [&](const bool force_generic) {
            const GenericPreprocessGuard guard(force_generic);
            SplatData model = make_tilted();
            const size_t n = model.size();
            model._densification_info = Tensor::zeros({4, n}, Device::CUDA);
            AdamOptimizer opt(model, {.lr = 5e-3f, .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-15, .sh_warmup = false});
            opt.allocate_gradients();
            auto fwd = fast_rasterize_forward(cam, model, bg, 0, 0, 0, 0, false, {}, false, true, 1.0f, false, nullptr, true);
            if (!fwd)
                throw std::runtime_error(lfs::format_for_developer(fwd.error()));
            FastGSFusedExtraGradients extra;
            extra.reg_rendered_only = true;
            extra.value_only_geometry_grad = false;
            fast_rasterize_backward(fwd->second, grad_img, model, opt, {}, Tensor::ones({size_t{H}, size_t{W}}, Device::CUDA),
                                    DensificationType::MRNF, 1, extra, grad_depth, {}, false);
            if (!force_generic)
                fast_rasterize_flush_lazy_adam(model, opt);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return model;
        };

        const SplatData init_model = make_tilted();
        const SplatData dense_model = run_step(/*force_generic=*/true);
        const SplatData sparse_model = run_step(/*force_generic=*/false);

        const auto expect_close = [](const Tensor& a, const Tensor& b, const Tensor& orig, const char* name) {
            const auto av = a.cpu().to_vector();
            const auto bv = b.cpu().to_vector();
            const auto ov = orig.cpu().to_vector();
            double moved = 0.0;
            for (size_t i = 0; i < av.size(); ++i) {
                moved += std::abs(av[i] - ov[i]);
                EXPECT_NEAR(av[i], bv[i], 2e-5f) << name << "[" << i << "]";
            }
            EXPECT_GT(moved, 1e-3) << name << " did not move under surface depth loss";
        };
        expect_close(dense_model.means(), sparse_model.means(), init_model.means(), "means");
        expect_close(dense_model.scaling_raw(), sparse_model.scaling_raw(), init_model.scaling_raw(), "scaling");
        expect_close(dense_model.rotation_raw(), sparse_model.rotation_raw(), init_model.rotation_raw(), "rotation");
    }
} // namespace
