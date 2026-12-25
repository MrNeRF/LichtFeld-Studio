/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

/**
 * @file test_loss_workspace_union.cpp
 * @brief Mutually exclusive L1+SSIM workspaces share one arena
 *        region sized exactly to the active variant.
 */

#include <gtest/gtest.h>

#include "core/alloc_counter.hpp"
#include "core/tensor.hpp"
#include "cuda_backend_test.hpp"
#include "lfs/kernels/ssim.cuh"
#include "lfs/training/ops/photometric_cuda.hpp"
#include "lfs/training/ops/registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

using namespace lfs::core;
using namespace lfs::training::kernels;

namespace {

    size_t tensor_bytes(const Tensor& t) {
        if (!t.is_valid() || t.numel() == 0) {
            return 0;
        }
        return t.bytes();
    }

    size_t fused_bytes(const FusedL1SSIMWorkspace& w) {
        return tensor_bytes(w.ssim_map) + tensor_bytes(w.grad_img) + tensor_bytes(w.reduction_temp) +
               tensor_bytes(w.reduction_result);
    }

    size_t pure_ssim_bytes(const SSIMWorkspace& w) {
        return tensor_bytes(w.ssim_map) + tensor_bytes(w.dm_dmu1) + tensor_bytes(w.dm_dsigma1_sq) +
               tensor_bytes(w.dm_dsigma12) + tensor_bytes(w.dL_dmap) + tensor_bytes(w.dL_dimg1) +
               tensor_bytes(w.reduction_temp) + tensor_bytes(w.reduction_result);
    }

    size_t decoupled_bytes(const DecoupledFusedL1SSIMWorkspace& w) {
        return tensor_bytes(w.ssim_map) + tensor_bytes(w.app_dm_dmu1) + tensor_bytes(w.raw_dm_dmu1) +
               tensor_bytes(w.raw_dm_dsigma1_sq) + tensor_bytes(w.raw_dm_dsigma12) +
               tensor_bytes(w.grad_corrected) +
               tensor_bytes(w.reduction_temp) + tensor_bytes(w.reduction_result);
    }

    size_t masked_bytes(const MaskedFusedL1SSIMWorkspace& w) {
        return tensor_bytes(w.ssim_map) + tensor_bytes(w.dm_dmu1) + tensor_bytes(w.dm_dsigma1_sq) +
               tensor_bytes(w.dm_dsigma12) + tensor_bytes(w.grad_img) + tensor_bytes(w.reduction_temp) +
               tensor_bytes(w.masked_loss) + tensor_bytes(w.mask_sum);
    }

    size_t masked_decoupled_bytes(const MaskedDecoupledFusedL1SSIMWorkspace& w) {
        return tensor_bytes(w.ssim_map) + tensor_bytes(w.app_dm_dmu1) + tensor_bytes(w.raw_dm_dmu1) +
               tensor_bytes(w.raw_dm_dsigma1_sq) + tensor_bytes(w.raw_dm_dsigma12) +
               tensor_bytes(w.grad_corrected) +
               tensor_bytes(w.reduction_temp) + tensor_bytes(w.masked_loss) + tensor_bytes(w.mask_sum);
    }

    constexpr size_t align_arena_bytes(const size_t bytes) {
        constexpr size_t alignment = 256;
        return (bytes + alignment - 1) & ~(alignment - 1);
    }

    void expect_exact_active_allocation(const LossWorkspaceArena& arena,
                                        const size_t required) {
        EXPECT_EQ(arena.required_bytes(), required);
        EXPECT_EQ(arena.allocated_bytes(), align_arena_bytes(required));
    }

    // Corrected-image gradient plus the raw-render gradient, as the trainer adds them into the render gradient.
    template <typename Context>
    Tensor combined_gradient(const DecoupledGradients& grads, const Context& ctx) {
        auto combined = grads.grad_corrected.clone();
        accumulate_decoupled_raw_gradient(decoupled_raw_gradient(ctx), combined);
        return combined;
    }

    template <typename Context>
    Tensor raw_gradient(const DecoupledGradients& grads, const Context& ctx) {
        auto raw = Tensor::zeros(grads.grad_corrected.shape(), Device::CUDA);
        accumulate_decoupled_raw_gradient(decoupled_raw_gradient(ctx), raw);
        return raw;
    }

} // namespace

class CudaLossWorkspaceTest : public lfs::test::CudaBackendTest {};
class LossWorkspaceUnionTest : public lfs::test::CudaDeviceTest {};

// Five independent workspaces retain the sum of their allocations, while the
// production arena keeps only its active variant.
TEST_F(CudaLossWorkspaceTest, IndependentWorkspacesRetainSum) {
    const std::vector<size_t> shape = {1, 3, 64, 96};

    FusedL1SSIMWorkspace fused;
    SSIMWorkspace pure_ssim;
    DecoupledFusedL1SSIMWorkspace decoupled;
    MaskedFusedL1SSIMWorkspace masked;
    MaskedDecoupledFusedL1SSIMWorkspace masked_decoupled;

    fused.ensure_size(shape);
    pure_ssim.ensure_size(shape);
    decoupled.ensure_size(shape);
    masked.ensure_size(shape);
    masked_decoupled.ensure_size(shape);

    const size_t fb = fused_bytes(fused);
    const size_t pb = pure_ssim_bytes(pure_ssim);
    const size_t db = decoupled_bytes(decoupled);
    const size_t mb = masked_bytes(masked);
    const size_t mdb = masked_decoupled_bytes(masked_decoupled);

    const size_t total = fb + pb + db + mb + mdb;
    const size_t max_variant = std::max({fb, pb, db, mb, mdb});
    const size_t slack = 64 * 1024; // 64 KiB alignment / overhead budget

    EXPECT_GT(total, max_variant + slack)
        << "independent retention total=" << total << " max=" << max_variant;
    EXPECT_GE(total, 2 * max_variant)
        << "sum should be well above a single variant";
}

// Variant switches resize in both directions to the active layout exactly.
TEST_F(CudaLossWorkspaceTest, SequentialModesThroughArenaTrackActiveVariantExactly) {
    const std::vector<size_t> shape = {1, 3, 64, 96};

    LossWorkspaceArena arena;
    arena.ensure_fused(shape);
    expect_exact_active_allocation(arena, LossWorkspaceArena::fused_layout_bytes(shape));

    arena.ensure_pure_ssim(shape);
    expect_exact_active_allocation(arena, LossWorkspaceArena::pure_ssim_layout_bytes(shape));

    arena.ensure_decoupled(shape);
    expect_exact_active_allocation(arena, LossWorkspaceArena::decoupled_layout_bytes(shape));

    arena.ensure_masked_fused(shape);
    expect_exact_active_allocation(arena, LossWorkspaceArena::masked_fused_layout_bytes(shape));

    arena.ensure_masked_decoupled(shape);
    expect_exact_active_allocation(
        arena, LossWorkspaceArena::masked_decoupled_layout_bytes(shape));
}

TEST_F(CudaLossWorkspaceTest, MixedResolutionSameVariantIsGrowOnly) {
    const std::vector<size_t> small_shape = {1, 3, 32, 48};
    const std::vector<size_t> large_shape = {1, 3, 96, 128};

    LossWorkspaceArena arena;
    arena.ensure_fused(small_shape);
    expect_exact_active_allocation(
        arena, LossWorkspaceArena::fused_layout_bytes(small_shape));

    arena.ensure_fused(large_shape);
    const size_t large_required = LossWorkspaceArena::fused_layout_bytes(large_shape);
    const size_t high_water = align_arena_bytes(large_required);
    ASSERT_EQ(arena.required_bytes(), large_required);
    ASSERT_EQ(arena.allocated_bytes(), high_water);

    const auto alloc_snapshot = lfs::core::alloc_counter::snapshot();
    for (int i = 0; i < 16; ++i) {
        arena.ensure_fused(small_shape);
        EXPECT_EQ(arena.required_bytes(),
                  LossWorkspaceArena::fused_layout_bytes(small_shape));
        EXPECT_EQ(arena.allocated_bytes(), high_water);

        arena.ensure_fused(large_shape);
        EXPECT_EQ(arena.required_bytes(), large_required);
        EXPECT_EQ(arena.allocated_bytes(), high_water);
    }
    EXPECT_EQ(lfs::core::alloc_counter::delta_since(alloc_snapshot), 0u)
        << "same-variant mixed-resolution rebinding must not commit device memory";

    arena.ensure_fused(small_shape);
    ASSERT_LT(arena.required_bytes(), arena.allocated_bytes());
    arena.shrink_to_required();
    expect_exact_active_allocation(
        arena, LossWorkspaceArena::fused_layout_bytes(small_shape));

    arena.reset();
    EXPECT_EQ(arena.active_kind(), LossWorkspaceArena::Kind::None);
    EXPECT_EQ(arena.required_bytes(), 0u);
    EXPECT_EQ(arena.allocated_bytes(), 0u);
    arena.fused().ensure_size(small_shape);
    expect_exact_active_allocation(
        arena, LossWorkspaceArena::fused_layout_bytes(small_shape));
}

TEST_F(CudaLossWorkspaceTest, ActiveVariantAllocationMatchesRequiredAtTwoShapes) {
    const std::vector<std::vector<size_t>> shapes = {
        {1, 3, 17, 29},
        {2, 3, 64, 96},
    };

    LossWorkspaceArena arena;
    for (const auto& shape : shapes) {
        SCOPED_TRACE(::testing::Message() << "shape=" << shape[0] << "x" << shape[1]
                                          << "x" << shape[2] << "x" << shape[3]);

        arena.ensure_fused(shape);
        expect_exact_active_allocation(arena, LossWorkspaceArena::fused_layout_bytes(shape));

        arena.ensure_pure_ssim(shape);
        expect_exact_active_allocation(arena, LossWorkspaceArena::pure_ssim_layout_bytes(shape));

        arena.ensure_decoupled(shape);
        expect_exact_active_allocation(arena, LossWorkspaceArena::decoupled_layout_bytes(shape));

        arena.ensure_masked_fused(shape);
        expect_exact_active_allocation(arena, LossWorkspaceArena::masked_fused_layout_bytes(shape));

        arena.ensure_masked_decoupled(shape);
        expect_exact_active_allocation(
            arena, LossWorkspaceArena::masked_decoupled_layout_bytes(shape));
    }
}

// Loss values must match between arena-backed and independently-allocated fused workspaces.
TEST_F(CudaLossWorkspaceTest, ArenaFusedLossMatchesIndependent) {
    const int N = 1, C = 3, H = 48, W = 48;
    auto img1 = Tensor::randn({N, C, H, W}, Device::GPU);
    auto img2 = Tensor::randn({N, C, H, W}, Device::GPU);
    const float ssim_weight = 0.2f;
    const std::vector<size_t> shape = {static_cast<size_t>(N), static_cast<size_t>(C),
                                       static_cast<size_t>(H), static_cast<size_t>(W)};

    FusedL1SSIMWorkspace independent;
    auto [loss_a, ctx_a] = fused_l1_ssim_forward(img1, img2, ssim_weight, independent, true);
    auto grad_a = fused_l1_ssim_backward(ctx_a, independent);

    LossWorkspaceArena arena;
    // Touch a different mode first so views are rebuilt on mode switch.
    arena.ensure_decoupled(shape);
    auto& fused_ws = arena.ensure_fused(shape);
    auto [loss_b, ctx_b] = fused_l1_ssim_forward(img1, img2, ssim_weight, fused_ws, true);
    auto grad_b = fused_l1_ssim_backward(ctx_b, fused_ws);

    EXPECT_NEAR(loss_a.item<float>(), loss_b.item<float>(), 1e-5f);

    auto ga = grad_a.cpu().contiguous();
    auto gb = grad_b.cpu().contiguous();
    ASSERT_EQ(ga.numel(), gb.numel());
    const float* pa = ga.ptr<float>();
    const float* pb = gb.ptr<float>();
    double max_abs = 0.0;
    for (size_t i = 0; i < ga.numel(); ++i) {
        max_abs = std::max(max_abs, static_cast<double>(std::abs(pa[i] - pb[i])));
    }
    EXPECT_LT(max_abs, 1e-5) << "max |grad diff| = " << max_abs;
}

TEST_F(LossWorkspaceUnionTest, PhotometricOpsUsesSharedArena) {
    const std::vector<size_t> shape = {1, 3, 32, 48};
    auto rendered = Tensor::randn({1, 3, 32, 48}, Device::GPU);
    auto raw = Tensor::randn({1, 3, 32, 48}, Device::GPU);
    auto gt = Tensor::randn({1, 3, 32, 48}, Device::GPU);
    auto mask = Tensor::ones({32, 48}, Device::GPU);

    const auto& ops = *lfs::training::training_ops(default_gpu_backend()).photometric;
    lfs::gpu_ops::PhotoSaved saved{.backend = ops.create()};
    lfs::core::Tensor loss;
    lfs::core::Tensor grad;
    lfs::core::Tensor grad_raw;

    const auto run = [&](const lfs::gpu_ops::PhotoPath path, const lfs::core::Tensor& weight) {
        ops.evaluate(
            saved, rendered, raw, gt, weight,
            {.path = path, .ssim_weight = 0.2f, .valid_padding = true},
            loss, grad, grad_raw);
    };
    const auto expect_layout = [&](const size_t required) {
        const auto bytes = ops.workspace_bytes(saved);
        EXPECT_EQ(bytes.required, required);
        EXPECT_EQ(bytes.allocated, align_arena_bytes(required));
    };

    run(lfs::gpu_ops::PhotoPath::Fused, {});
    expect_layout(LossWorkspaceArena::fused_layout_bytes(shape));
    run(lfs::gpu_ops::PhotoPath::Decoupled, {});
    expect_layout(LossWorkspaceArena::decoupled_layout_bytes(shape));
    run(lfs::gpu_ops::PhotoPath::MaskedFused, mask);
    expect_layout(LossWorkspaceArena::masked_fused_layout_bytes(shape));
    run(lfs::gpu_ops::PhotoPath::SSIM, {});
    expect_layout(LossWorkspaceArena::pure_ssim_layout_bytes(shape));
}

// With a step allocator bound, the partials come from it each step and the arena keeps only the
// outputs; loss and gradients stay bit-identical to the owned layout, and steps allocate nothing.
TEST_F(CudaLossWorkspaceTest, StepScratchPartialsMatchOwnedLayout) {
    const std::vector<size_t> shape = {1, 3, 48, 64};
    const float ssim_weight = 0.22f;
    auto corrected = Tensor::randn({1, 3, 48, 64}, Device::CUDA);
    auto raw = Tensor::randn({1, 3, 48, 64}, Device::CUDA);
    auto gt = Tensor::randn({1, 3, 48, 64}, Device::CUDA);
    auto mask = Tensor::ones({48, 64}, Device::CUDA);

    const auto run = [&](LossWorkspaceArena& arena) {
        auto& ws = arena.masked_decoupled();
        auto [loss, ctx] = masked_decoupled_fused_l1_ssim_forward(corrected, raw, gt, mask, ssim_weight, ws);
        const auto grads = masked_decoupled_fused_l1_ssim_backward(ctx, ws);
        return std::pair{loss.cpu(), combined_gradient(grads, ctx).cpu()};
    };

    LossWorkspaceArena owned;
    const auto [owned_loss, owned_grad] = run(owned);

    auto scratch = Tensor::empty({size_t{1} << 20}, Device::CUDA, DataType::UInt8);
    char* const scratch_base = static_cast<char*>(scratch.data_ptr());
    size_t scratch_used = 0;
    const auto bump = [&](const size_t bytes) -> char* {
        char* const memory = scratch_base + scratch_used;
        scratch_used += align_arena_bytes(bytes);
        return scratch_used <= scratch.numel() ? memory : nullptr;
    };

    LossWorkspaceArena stepped;
    const auto run_step = [&] {
        scratch_used = 0;
        stepped.bind_step_scratch(bump);
        const auto result = run(stepped);
        const auto* partial = static_cast<const char*>(stepped.masked_decoupled().raw_dm_dmu1.data_ptr());
        EXPECT_TRUE(partial >= scratch_base && partial < scratch_base + scratch_used);
        stepped.release_step_scratch();
        EXPECT_FALSE(stepped.masked_decoupled().raw_dm_dmu1.is_valid());
        return result;
    };

    const auto [step_loss, step_grad] = run_step();
    expect_exact_active_allocation(stepped, LossWorkspaceArena::masked_decoupled_layout_bytes(shape, true));
    EXPECT_EQ(scratch_used, 4 * align_arena_bytes(3 * 48 * 64 * sizeof(std::uint16_t)));
    EXPECT_EQ(step_loss.item<float>(), owned_loss.item<float>());
    ASSERT_EQ(step_grad.numel(), owned_grad.numel());
    for (size_t i = 0; i < step_grad.numel(); ++i)
        ASSERT_EQ(step_grad.ptr<float>()[i], owned_grad.ptr<float>()[i]) << "at " << i;

    const auto alloc_snapshot = lfs::core::alloc_counter::snapshot();
    const auto [again_loss, again_grad] = run_step();
    EXPECT_EQ(lfs::core::alloc_counter::delta_since(alloc_snapshot), 0u)
        << "a bound step must not commit device memory for its partials";
    EXPECT_EQ(again_loss.item<float>(), owned_loss.item<float>());

    stepped.shrink_to_required();
    expect_exact_active_allocation(stepped, LossWorkspaceArena::masked_decoupled_layout_bytes(shape, true));
    const auto [unbound_loss, unbound_grad] = run(stepped);
    expect_exact_active_allocation(stepped, LossWorkspaceArena::masked_decoupled_layout_bytes(shape));
    EXPECT_EQ(unbound_loss.item<float>(), owned_loss.item<float>());
}

// The appearance branch omits sigma partials while preserving gradient results.
TEST_F(CudaLossWorkspaceTest, ZeroTermsDeletedAndDecoupledGradsStable) {
    const int N = 1, C = 3, H = 48, W = 48;
    const std::vector<size_t> shape = {1, 3, 48, 48};
    const float ssim_weight = 0.2f;

    // The reference budget includes a full-image zero_terms buffer; the current
    // layout omits it.
    DecoupledFusedL1SSIMWorkspace ws;
    ws.ensure_size(shape);
    const size_t live = decoupled_bytes(ws);
    const size_t image_f32 = static_cast<size_t>(N * C * H * W) * sizeof(float);
    // Reference fields: ssim_map(C1) + 4 dm + zero_terms + 1 grad + reduce
    // Current: map + four partials + one gradient + reduction.
    const size_t map_bytes = static_cast<size_t>(N * 1 * H * W) * sizeof(float);
    const size_t reduce = 1024 * sizeof(float) + sizeof(float);
    const size_t pre_6d2 = map_bytes + 6 * image_f32 + reduce;
    const size_t post_6d2 = map_bytes + 5 * image_f32 + reduce;
    EXPECT_LE(live, post_6d2 + 4096);
    EXPECT_LT(live, pre_6d2);
    EXPECT_GE(pre_6d2 - live, image_f32 - 4096)
        << "expected ~1 full image (~" << image_f32 << " B) drop from zero_terms";

    // Grad equivalence: two independent runs with different workspaces must match
    // (HasSigmaPartials=false is deterministic and replaces zeros).
    auto corrected = Tensor::randn({N, C, H, W}, Device::GPU);
    auto raw = Tensor::randn({N, C, H, W}, Device::GPU);
    auto gt = Tensor::randn({N, C, H, W}, Device::GPU);

    DecoupledFusedL1SSIMWorkspace a, b;
    auto [loss_a, ctx_a] = decoupled_fused_l1_ssim_forward(corrected, raw, gt, ssim_weight, a, true);
    auto grads_a = decoupled_fused_l1_ssim_backward(ctx_a, a);
    const float la = loss_a.item<float>();

    auto [loss_b, ctx_b] = decoupled_fused_l1_ssim_forward(corrected, raw, gt, ssim_weight, b, true);
    auto grads_b = decoupled_fused_l1_ssim_backward(ctx_b, b);
    const float lb = loss_b.item<float>();

    EXPECT_NEAR(la, lb, 1e-6f);

    auto ga = grads_a.grad_corrected.cpu().contiguous();
    auto gb = grads_b.grad_corrected.cpu().contiguous();
    auto ra = raw_gradient(grads_a, ctx_a).cpu().contiguous();
    auto rb = raw_gradient(grads_b, ctx_b).cpu().contiguous();
    double max_c = 0, max_r = 0;
    for (size_t i = 0; i < ga.numel(); ++i) {
        max_c = std::max(max_c, static_cast<double>(std::abs(ga.ptr<float>()[i] - gb.ptr<float>()[i])));
        max_r = std::max(max_r, static_cast<double>(std::abs(ra.ptr<float>()[i] - rb.ptr<float>()[i])));
    }
    EXPECT_LT(max_c, 1e-6);
    EXPECT_LT(max_r, 1e-6);

    // When corrected == raw, decoupled corrected+raw grads should match standard fused.
    FusedL1SSIMWorkspace fused;
    auto [floss, fctx] = fused_l1_ssim_forward(corrected, gt, ssim_weight, fused, true);
    auto fgrad = fused_l1_ssim_backward(fctx, fused);

    DecoupledFusedL1SSIMWorkspace dec;
    auto [dloss, dctx] = decoupled_fused_l1_ssim_forward(corrected, corrected, gt, ssim_weight, dec, true);
    auto dgrads = decoupled_fused_l1_ssim_backward(dctx, dec);

    EXPECT_NEAR(floss.item<float>(), dloss.item<float>(), 1e-4f);
    // Combined appearance path: corrected plus raw gradient ≈ fused grad when raw==corrected.
    auto combined = combined_gradient(dgrads, dctx).cpu().contiguous();
    auto fcpu = fgrad.cpu().contiguous();
    double max_combo = 0;
    for (size_t i = 0; i < fcpu.numel(); ++i) {
        max_combo = std::max(max_combo,
                             static_cast<double>(std::abs(combined.ptr<float>()[i] - fcpu.ptr<float>()[i])));
    }
    EXPECT_LT(max_combo, 5e-4) << "decoupled(corrected==raw) vs fused max abs " << max_combo;
}

// Pure-SSIM, decoupled, masked, and masked-decoupled paths use fp16 dm_* partials.
// Workspace byte bounds use fp32-partial layouts as reference ceilings.
TEST_F(CudaLossWorkspaceTest, Fp16PartialsWorkspaceBytesAndGradEquiv) {
    const int N = 1, C = 3, H = 48, W = 48;
    const std::vector<size_t> shape = {1, 3, 48, 48};
    const float ssim_weight = 0.2f;
    const size_t image_f32 = static_cast<size_t>(N * C * H * W) * sizeof(float);
    const size_t image_f16 = image_f32 / 2;
    const size_t map_bytes = static_cast<size_t>(N * 1 * H * W) * sizeof(float);

    // Verify partial dtypes and allocation ceilings.
    SSIMWorkspace pure_ws;
    pure_ws.ensure_size(shape);
    EXPECT_EQ(pure_ws.dm_dmu1.dtype(), DataType::Float16);
    EXPECT_EQ(pure_ws.dm_dsigma1_sq.dtype(), DataType::Float16);
    EXPECT_EQ(pure_ws.dm_dsigma12.dtype(), DataType::Float16);
    // Reference: six fp32 images plus reduction. Current: three fp16 partials,
    // three fp32 maps or gradients, and reduction.
    const size_t pure_pre = 6 * image_f32 + 1024 * sizeof(float) + sizeof(float);
    const size_t pure_post = 3 * image_f16 + 3 * image_f32 + 1024 * sizeof(float) + sizeof(float);
    EXPECT_LE(pure_ssim_bytes(pure_ws), pure_post + 4096);
    EXPECT_LT(pure_ssim_bytes(pure_ws), pure_pre);
    EXPECT_GE(pure_pre - pure_ssim_bytes(pure_ws), 3 * image_f16 - 4096);

    DecoupledFusedL1SSIMWorkspace dec_ws;
    dec_ws.ensure_size(shape);
    EXPECT_EQ(dec_ws.app_dm_dmu1.dtype(), DataType::Float16);
    EXPECT_EQ(dec_ws.raw_dm_dmu1.dtype(), DataType::Float16);
    EXPECT_EQ(dec_ws.raw_dm_dsigma1_sq.dtype(), DataType::Float16);
    EXPECT_EQ(dec_ws.raw_dm_dsigma12.dtype(), DataType::Float16);
    // Reference: map, four fp32 partials, one fp32 gradient, and reduction.
    // Current: map + four fp16 partials + one fp32 gradient + reduction.
    const size_t reduce = 1024 * sizeof(float) + sizeof(float);
    const size_t dec_pre = map_bytes + 4 * image_f32 + image_f32 + reduce;
    const size_t dec_post = map_bytes + 4 * image_f16 + image_f32 + reduce;
    EXPECT_LE(decoupled_bytes(dec_ws), dec_post + 4096);
    EXPECT_LT(decoupled_bytes(dec_ws), dec_pre);
    EXPECT_GE(dec_pre - decoupled_bytes(dec_ws), 4 * image_f16 - 4096);

    MaskedFusedL1SSIMWorkspace mask_ws;
    mask_ws.ensure_size(shape);
    EXPECT_EQ(mask_ws.dm_dmu1.dtype(), DataType::Float16);
    EXPECT_EQ(mask_ws.dm_dsigma1_sq.dtype(), DataType::Float16);
    EXPECT_EQ(mask_ws.dm_dsigma12.dtype(), DataType::Float16);
    const size_t mask_reduce = 2048 * sizeof(float) + 2 * sizeof(float);
    const size_t mask_pre = map_bytes + 3 * image_f32 + image_f32 + mask_reduce;
    const size_t mask_post = map_bytes + 3 * image_f16 + image_f32 + mask_reduce;
    EXPECT_LE(masked_bytes(mask_ws), mask_post + 4096);
    EXPECT_LT(masked_bytes(mask_ws), mask_pre);

    MaskedDecoupledFusedL1SSIMWorkspace mdec_ws;
    mdec_ws.ensure_size(shape);
    EXPECT_EQ(mdec_ws.app_dm_dmu1.dtype(), DataType::Float16);
    EXPECT_EQ(mdec_ws.raw_dm_dmu1.dtype(), DataType::Float16);
    EXPECT_EQ(mdec_ws.raw_dm_dsigma1_sq.dtype(), DataType::Float16);
    EXPECT_EQ(mdec_ws.raw_dm_dsigma12.dtype(), DataType::Float16);
    const size_t mdec_pre = map_bytes + 4 * image_f32 + image_f32 + mask_reduce;
    const size_t mdec_post = map_bytes + 4 * image_f16 + image_f32 + mask_reduce;
    EXPECT_LE(masked_decoupled_bytes(mdec_ws), mdec_post + 4096);
    EXPECT_LT(masked_decoupled_bytes(mdec_ws), mdec_pre);

    // The arena layouts hold the same fields, each padded to the 256-byte arena alignment.
    constexpr size_t field_padding = 10 * 256;
    EXPECT_LE(LossWorkspaceArena::decoupled_layout_bytes(shape), dec_post + field_padding);
    EXPECT_LE(LossWorkspaceArena::masked_decoupled_layout_bytes(shape), mdec_post + field_padding);

    // The arena maximum must reflect the compact layouts.
    const size_t arena_max = LossWorkspaceArena::max_variant_bytes(shape);
    // The largest compact variant remains below the six-fp32-image reference.
    EXPECT_LT(arena_max, pure_pre);

    // Gradients must match the fused path within fp16 tolerance.
    auto img1 = Tensor::randn({N, C, H, W}, Device::GPU);
    auto img2 = Tensor::randn({N, C, H, W}, Device::GPU);

    FusedL1SSIMWorkspace fused;
    auto [floss, fctx] = fused_l1_ssim_forward(img1, img2, ssim_weight, fused, true);
    auto fgrad = fused_l1_ssim_backward(fctx, fused).cpu().contiguous();

    // Decoupled when corrected==raw: combined grads ≈ fused (both fp16 partials).
    DecoupledFusedL1SSIMWorkspace dec;
    auto [dloss, dctx] = decoupled_fused_l1_ssim_forward(img1, img1, img2, ssim_weight, dec, true);
    auto dgrads = decoupled_fused_l1_ssim_backward(dctx, dec);
    EXPECT_NEAR(floss.item<float>(), dloss.item<float>(), 1e-4f);
    auto dcombo = combined_gradient(dgrads, dctx).cpu().contiguous();
    double max_dec = 0;
    for (size_t i = 0; i < fgrad.numel(); ++i) {
        max_dec = std::max(max_dec,
                           static_cast<double>(std::abs(dcombo.ptr<float>()[i] - fgrad.ptr<float>()[i])));
    }
    EXPECT_LT(max_dec, 2e-3) << "decoupled fp16 vs fused max abs " << max_dec;

    // Masked full-ones mask must match unmasked fused within fp16 tol.
    auto ones_mask = Tensor::ones({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::GPU);
    MaskedFusedL1SSIMWorkspace mws;
    auto [mloss, mctx] = masked_fused_l1_ssim_forward(img1, img2, ones_mask, ssim_weight, mws);
    auto mgrad = masked_fused_l1_ssim_backward(mctx, mws).cpu().contiguous();
    // Masked normalizes by mask_sum (=H*W) vs fused valid-padding mean — use no padding
    // path for a cleaner comparison.
    FusedL1SSIMWorkspace fused_np;
    auto [floss_np, fctx_np] = fused_l1_ssim_forward(img1, img2, ssim_weight, fused_np, false);
    auto fgrad_np = fused_l1_ssim_backward(fctx_np, fused_np).cpu().contiguous();
    EXPECT_NEAR(mloss.item<float>(), floss_np.item<float>(), 1e-4f);
    double max_mask = 0;
    for (size_t i = 0; i < fgrad_np.numel(); ++i) {
        max_mask = std::max(max_mask,
                            static_cast<double>(std::abs(mgrad.ptr<float>()[i] - fgrad_np.ptr<float>()[i])));
    }
    EXPECT_LT(max_mask, 2e-3) << "masked full fp16 vs fused(no pad) max abs " << max_mask;

    // Pure SSIM: deterministic across workspaces; loss finite.
    SSIMWorkspace pure_a, pure_b;
    auto [sloss_a, sctx_a] = ssim_forward(img1, img2, pure_a, true);
    auto sgrad_a = ssim_backward(sctx_a, pure_a, 1.0f);
    auto [sloss_b, sctx_b] = ssim_forward(img1, img2, pure_b, true);
    auto sgrad_b = ssim_backward(sctx_b, pure_b, 1.0f);
    EXPECT_NEAR(sloss_a.item<float>(), sloss_b.item<float>(), 1e-6f);
    auto sa = sgrad_a.cpu().contiguous();
    auto sb = sgrad_b.cpu().contiguous();
    double max_pure = 0;
    for (size_t i = 0; i < sa.numel(); ++i) {
        max_pure = std::max(max_pure,
                            static_cast<double>(std::abs(sa.ptr<float>()[i] - sb.ptr<float>()[i])));
    }
    EXPECT_LT(max_pure, 1e-6);
    EXPECT_TRUE(std::isfinite(sloss_a.item<float>()));
}

TEST_F(LossWorkspaceUnionTest, StepScratchPartialsMatchOwnedLayout) {
    using namespace lfs;
    using namespace lfs::gpu_ops;
    const auto& ops = *training::training_ops(core::default_gpu_backend()).photometric;
    ASSERT_TRUE(ops.bind_step_scratch);
    PhotoSaved saved{.backend = ops.create()};
    const auto shape = core::TensorShape{1, 3, 41, 73};
    auto render = Tensor::rand(shape, Device::GPU);
    auto target = Tensor::rand(shape, Device::GPU);
    auto raw = Tensor::rand(shape, Device::GPU);
    auto mask = Tensor::ones({41, 73}, Device::GPU);
    const auto evaluate = [&] {
        Tensor loss, gradient, raw_gradient;
        ops.evaluate(saved, render, raw, target, mask,
                     {.path = PhotoPath::MaskedDecoupled, .ssim_weight = .2f, .calibration_fit = true},
                     loss, gradient, raw_gradient);
        return std::pair{loss.item<float>(), (gradient + raw_gradient).cpu().to_vector()};
    };
    const auto reference = evaluate();
    const auto owned_bytes = ops.workspace_bytes(saved).allocated;
    auto scratch = Tensor::empty({size_t(1) << 19}, Device::GPU, DataType::UInt8);
    for (int step = 0; step < 2; ++step) {
        size_t used = 0;
        ops.bind_step_scratch(saved, [&](size_t bytes) {
            auto view = scratch.slice(0, used, used + bytes);
            used += align_arena_bytes(bytes);
            return StepScratch{.native = static_cast<char*>(view.data_ptr()), .storage = std::move(view)};
        });
        const auto result = evaluate();
        // Borrowing changes only the addresses of the same backend's partials.
        EXPECT_EQ(reference, result);
        EXPECT_GT(used, 0u);
        ops.shrink_to_required(saved);
        EXPECT_LT(ops.workspace_bytes(saved).allocated, owned_bytes);
        ops.bind_step_scratch(saved, {});
    }
    EXPECT_EQ(reference, evaluate());
}

namespace {
    using lfs::gpu_ops::PhotoParams;
    using lfs::gpu_ops::PhotoPath;
    constexpr std::array paths{PhotoPath::SSIM, PhotoPath::Fused, PhotoPath::Decoupled, PhotoPath::MaskedFused, PhotoPath::MaskedDecoupled};

    size_t expected_bytes(PhotoPath path, const std::vector<size_t>& dims) {
        switch (path) {
        case PhotoPath::SSIM: return LossWorkspaceArena::pure_ssim_layout_bytes(dims);
        case PhotoPath::Fused: return LossWorkspaceArena::fused_layout_bytes(dims);
        case PhotoPath::Decoupled: return LossWorkspaceArena::decoupled_layout_bytes(dims);
        case PhotoPath::MaskedFused: return LossWorkspaceArena::masked_fused_layout_bytes(dims);
        case PhotoPath::MaskedDecoupled: return LossWorkspaceArena::masked_decoupled_layout_bytes(dims);
        default: throw std::logic_error("This path has no SSIM workspace");
        }
    }

    struct LossImages {
        explicit LossImages(std::vector<size_t> dims) : shape(std::move(dims)),
                                                        render(Tensor::rand(TensorShape(shape), Device::GPU)),
                                                        target(Tensor::rand(TensorShape(shape), Device::GPU)),
                                                        mask(Tensor::ones({shape[2], shape[3]}, Device::GPU)) {}
        std::vector<size_t> shape;
        Tensor render, target, mask;
    };
    struct LossResult {
        float loss;
        Tensor gradient;
    };
    struct TestPhotoArena {
        const lfs::gpu_ops::PhotometricOps& ops = *lfs::training::training_ops(default_gpu_backend()).photometric;
        lfs::gpu_ops::PhotoSaved saved{.backend = ops.create()};
        LossResult run(const LossImages& images, PhotoPath path, bool padding = true) {
            const bool masked = path == PhotoPath::MaskedFused || path == PhotoPath::MaskedDecoupled;
            const bool decoupled = path == PhotoPath::Decoupled || path == PhotoPath::MaskedDecoupled;
            Tensor loss, gradient, raw;
            ops.evaluate(saved, images.render, decoupled ? images.render : Tensor{}, images.target, masked ? images.mask : Tensor{},
                         {.path = path, .ssim_weight = path == PhotoPath::SSIM ? 1.f : .2f, .valid_padding = padding, .maps = lfs::gpu_ops::PhotoMaps::Ssim}, // The contrast map has memory of its own.
                         loss, gradient, raw);
            // A backend that can add the raw gradient at the end keeps no memory for it.
            gradient = gradient.clone();
            if (raw.is_valid())
                gradient.add_(raw);
            else if (ops.add_raw_gradient)
                ops.add_raw_gradient(saved, gradient);
            return {loss.item<float>(), gradient.cpu().contiguous()};
        }
        auto bytes() const { return ops.workspace_bytes(saved); }
    };
} // namespace
TEST_F(LossWorkspaceUnionTest, IndependentWorkspacesRetainSum) {
    const LossImages image({1, 3, 41, 73});
    std::array<TestPhotoArena, 5> arenas;
    size_t total = 0, expected = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        arenas[i].run(image, paths[i]);
        expected += expected_bytes(paths[i], image.shape);
    }
    for (const auto& a : arenas)
        total += a.bytes().allocated;
    EXPECT_EQ(total, expected);
}
TEST_F(LossWorkspaceUnionTest, SequentialModesThroughArenaTrackActiveVariantExactly) {
    const LossImages image({1, 3, 41, 73});
    TestPhotoArena arena;
    for (auto mode : paths) {
        arena.run(image, mode);
        EXPECT_EQ(arena.bytes().required, expected_bytes(mode, image.shape));
        EXPECT_EQ(arena.bytes().allocated, arena.bytes().required);
    }
}
TEST_F(LossWorkspaceUnionTest, MixedResolutionSameVariantIsGrowOnly) {
    const LossImages small({1, 3, 17, 29}), large({1, 3, 64, 96});
    TestPhotoArena arena;
    arena.run(large, PhotoPath::Fused);
    const auto peak = arena.bytes().allocated;
    arena.run(small, PhotoPath::Fused);
    EXPECT_EQ(arena.bytes().allocated, peak);
    arena.ops.shrink_to_required(arena.saved);
    EXPECT_EQ(arena.bytes().allocated, expected_bytes(PhotoPath::Fused, small.shape));
    arena.ops.reset(arena.saved);
    EXPECT_EQ(arena.bytes().allocated, 0u);
}
TEST_F(LossWorkspaceUnionTest, ActiveVariantAllocationMatchesRequiredAtTwoShapes) {
    for (auto shape : {std::vector<size_t>{1, 3, 17, 29}, std::vector<size_t>{2, 3, 64, 96}}) {
        const LossImages image(shape);
        TestPhotoArena arena;
        for (auto path : paths) {
            arena.run(image, path);
            EXPECT_EQ(arena.bytes().allocated, expected_bytes(path, shape));
        }
    }
}
TEST_F(LossWorkspaceUnionTest, ArenaFusedLossMatchesIndependent) {
    const LossImages image({1, 3, 48, 48});
    TestPhotoArena first, second;
    first.run(image, PhotoPath::Decoupled);
    auto a = first.run(image, PhotoPath::Fused), b = second.run(image, PhotoPath::Fused);
    EXPECT_EQ(a.loss, b.loss);
    EXPECT_EQ(a.gradient.to_vector(), b.gradient.to_vector());
}
TEST_F(LossWorkspaceUnionTest, ZeroTermsDeletedAndDecoupledGradsStable) {
    const LossImages image({1, 3, 48, 48});
    TestPhotoArena arena;
    auto a = arena.run(image, PhotoPath::Fused), b = arena.run(image, PhotoPath::Decoupled);
    EXPECT_NEAR(a.loss, b.loss, 1e-4f);
    EXPECT_LT((a.gradient - b.gradient).abs().max().item<float>(), 5e-4f);
}
TEST_F(LossWorkspaceUnionTest, Fp16PartialsWorkspaceBytesAndGradEquiv) {
    const LossImages image({1, 3, 48, 48});
    TestPhotoArena arena;
    auto a = arena.run(image, PhotoPath::Fused, false);
    for (auto path : {PhotoPath::Decoupled, PhotoPath::MaskedFused, PhotoPath::MaskedDecoupled}) {
        const auto b = arena.run(image, path, false);
        // Layout helpers count packed half partials. The reconstruction sums separately rounded derivatives.
        EXPECT_EQ(arena.bytes().allocated, expected_bytes(path, image.shape));
        EXPECT_NEAR(a.loss, b.loss, 1e-4f);
        EXPECT_LT((a.gradient - b.gradient).abs().max().item<float>(), 2e-3f);
    }
}

TEST_F(LossWorkspaceUnionTest, OrdinaryCsMapToggleReleasesAndPreservesBitwiseParity) {
    const lfs::core::GpuBackendScope cuda(lfs::core::GpuBackend::CUDA); // Calls the CUDA kernels themselves.
    constexpr int H = 48, W = 64;
    auto img1 = Tensor::randn({1, 3, H, W}, Device::CUDA);
    auto raw = Tensor::randn({1, 3, H, W}, Device::CUDA);
    auto gt = Tensor::randn({1, 3, H, W}, Device::CUDA);
    auto mask = Tensor::ones({H, W}, Device::CUDA);

    auto expect_same = [](const Tensor& a, const Tensor& b) {
        auto ca = a.cpu().contiguous();
        auto cb = b.cpu().contiguous();
        ASSERT_EQ(ca.numel(), cb.numel());
        EXPECT_EQ(std::memcmp(ca.data_ptr(), cb.data_ptr(), ca.numel() * sizeof(float)), 0);
    };

    // Exercise false -> true -> false across all five ordinary SSIM workspaces.
    LossWorkspaceArena ref, arena;
    for (int variant = 0; variant < 5; ++variant) {
        SCOPED_TRACE(variant);
        auto run = [&](LossWorkspaceArena& a) -> std::pair<float, Tensor> {
            switch (variant) {
            case 0: {
                auto [l, c] = fused_l1_ssim_forward(img1, gt, 0.2f, a.fused(), true);
                return {l.item<float>(), fused_l1_ssim_backward(c, a.fused()).clone()};
            }
            case 1: {
                auto& ws = a.ensure_pure_ssim(img1.shape().dims());
                auto [l, c] = ssim_forward(img1, gt, ws, true);
                return {l.item<float>(), ssim_backward(c, ws, -1.0f).clone()};
            }
            case 2: {
                auto [l, c] = decoupled_fused_l1_ssim_forward(img1, raw, gt, 0.2f, a.decoupled(), true);
                auto g = decoupled_fused_l1_ssim_backward(c, a.decoupled());
                return {l.item<float>(), combined_gradient(g, c)};
            }
            case 3: {
                auto [l, c] = masked_fused_l1_ssim_forward(img1, gt, mask, 0.2f, a.masked_fused());
                return {l.item<float>(), masked_fused_l1_ssim_backward(c, a.masked_fused()).clone()};
            }
            default: {
                auto [l, c] = masked_decoupled_fused_l1_ssim_forward(img1, raw, gt, mask, 0.2f,
                                                                     a.masked_decoupled());
                auto g = masked_decoupled_fused_l1_ssim_backward(c, a.masked_decoupled());
                return {l.item<float>(), combined_gradient(g, c)};
            }
            }
        };

        const auto [ref_loss, ref_grad] = run(ref);
        EXPECT_GT(ref.independent_cs_bytes(), 0u);

        arena.set_want_cs_map(false);
        const auto [l0, g0] = run(arena);
        EXPECT_EQ(arena.independent_cs_bytes(), 0u);
        EXPECT_FALSE(arena.active_densify_map(true).is_valid());
        EXPECT_TRUE(arena.active_densify_map(false).is_valid());
        EXPECT_EQ(ref_loss, l0);
        expect_same(ref_grad, g0);

        arena.set_want_cs_map(true);
        const auto [l1, g1] = run(arena);
        EXPECT_GT(arena.independent_cs_bytes(), 0u);
        EXPECT_TRUE(arena.active_densify_map(true).is_valid());
        EXPECT_EQ(ref_loss, l1);
        expect_same(ref_grad, g1);

        arena.set_want_cs_map(false);
        EXPECT_EQ(arena.independent_cs_bytes(), 0u);
        const auto [l2, g2] = run(arena);
        EXPECT_EQ(arena.independent_cs_bytes(), 0u);
        EXPECT_FALSE(arena.active_densify_map(true).is_valid());
        EXPECT_EQ(ref_loss, l2);
        expect_same(ref_grad, g2);
    }

    // Blur owns its CS map inside storage_ and clears previous independent CS allocations.
    arena.set_want_cs_map(true);
    (void)masked_decoupled_fused_l1_ssim_forward(img1, raw, gt, mask, 0.2f, arena.masked_decoupled());
    EXPECT_GT(arena.independent_cs_bytes(), 0u);
    (void)blur_tolerant_loss(img1, raw, gt, mask, 0.2f, 1.0f, arena, 0.f, {}, 4, DensifyMap::ContrastStructure);
    EXPECT_EQ(arena.independent_cs_bytes(), 0u);
    EXPECT_TRUE(arena.active_densify_map(true).is_valid());
    EXPECT_FALSE(arena.active_densify_map(false).is_valid());

    // Move assignment and shrink_to_required preserve policy and active outputs,
    // and switching back from blur to ordinary SSIM rebinds cleanly.
    LossWorkspaceArena moved(std::move(arena));
    moved.shrink_to_required();
    EXPECT_EQ(moved.independent_cs_bytes(), 0u);
    EXPECT_TRUE(moved.active_densify_map(true).is_valid());
    EXPECT_FALSE(moved.active_densify_map(false).is_valid());

    moved.set_want_cs_map(false);
    auto [back_l, back_c] = fused_l1_ssim_forward(img1, gt, 0.2f, moved.fused(), true);
    auto back_g = fused_l1_ssim_backward(back_c, moved.fused());
    EXPECT_EQ(moved.independent_cs_bytes(), 0u);
    EXPECT_TRUE(moved.active_densify_map(false).is_valid());
    EXPECT_FALSE(moved.active_densify_map(true).is_valid());
    EXPECT_TRUE(std::isfinite(back_l.item<float>()) && back_g.is_valid());
}
