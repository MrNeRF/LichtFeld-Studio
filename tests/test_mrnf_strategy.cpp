/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

class MRNFStrategyTest_EdgeGuidanceFactorPrefersHigherPrecomputedEdgeScores_Test;
class MRNFStrategyTest_GrowAndSplitResetsOptimizerStateForParents_Test;
class MRNFStrategyTest_SHDegree0KeepsShNEmptyAndFusedAdamUsableAfterGrowth_Test;
class MRNFStrategyTest_GrowAndSplitUsesIgsPlusSplitRule_Test;
class MRNFStrategyTest_GrowAndSplitWithoutMaxCapExtendsBookkeepingMasks_Test;
class MRNFStrategyTest_DeletedMaskCapacityGrowthPreservesExistingRows_Test;
class MRNFStrategyTest_GrowAndSplitReplacementSkipsZeroWeightCandidates_Test;
class MRNFStrategyTest_GrowAndSplitReusesFreeSlotsBeforeAppending_Test;
class MRNFStrategyTest_SerializeRoundTripPreservesFreeMask_Test;
class MRNFStrategyTest_SerializeRoundTripPreservesLrScheduleState_Test;
class MRNFStrategyTest_DeserializeResizesTransientBuffersToLoadedModel_Test;
class MRNFStrategyTest_SetOptimizationParamsRecomputesDecayFromCurrentState_Test;
class MRNFStrategyTest_DegenerateBoundsStayInvalidAndKeepFiniteMeanLearningRate_Test;
class MRNFStrategyTest_LineBoundsUseFiniteSceneScaleForMeanLearningRate_Test;
class CropDampingStrategyTest_MrnfRejectedRowsAreNotRefineCandidatesAtZeroScale_Test;
class MRNFStrategyTest_ApplyDecaySkipsFrozenRows_Test;
class MRNFStrategyTest_DensificationInfoShapeIsFourRows_Test;
class MRNFStrategyTest_ZeroVisibilityProducesNoGrowth_Test;
class MRNFStrategyTest_DirectAuxiliaryGrowthPreservesPrefix_Test;
class MRNFStrategyTest_EdgeWindowNormalizesViewsAndClosesBeforeRefineBackward_Test;
class MRNFStrategyTest_GrowthExchangeSkipsNewbornsUntilScored_Test;
class MRNFStrategyTest_GrowthExchangeMarksSplitParentsAndChildrenNewborn_Test;
class MRNFStrategyTest_RemoveGaussiansKeepsGrowthExchangeStateAligned_Test;
class MRNFStrategyTest_GrowthExchangeRanksByCoverageWithoutViewCounts_Test;
class MRNFStrategyTest_GrowthExchangeMatchesDemandWithoutDeletingParents_Test;
class MRNFStrategyTest_GrowthExchangeCosineQuotaAtStartMiddleAndEnd_Test;
class MRNFStrategyTest_RayDepthStateFollowsItsSplats_Test;
class MRNFStrategyTest_NeedGuidedGrowthAtTheCap_Test;
class MRNFStrategyTest_RefineErrorIsTheCompressedViewMean_Test;
class MRNFStrategyTest_GrowthExchangeRanksByContributionPerView_Test;
class MRNFStrategyTest_SplitAtTheCapConservesTheOpacity_Test;
class MRNFStrategyTest_RetireQuotaTakesDeadThenLowestReachAndKeepsLargeCoveredSplats_Test;
class MRNFStrategyTest_SparseEdgeScoreAccumulationMatchesDense_Test;
class MRNFStrategyTest_SparseStepStatsFoldMatchesDenseAcrossSteps_Test;
class MRNFStrategyTest_CheckpointRoundTripPreservesPeakEvidenceAndSkyboxAfterSolid_Test;
class MRNFStrategyTest_PlanarSurfelMaskAlignedAcrossSlotReuseRemoveCompactMortonAndDeserialize_Test;

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_ops.hpp"
#include "io/formats/ply.hpp"
#include "io/project_document.hpp"
#include "lfs/training/camera_clearance.cuh"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/live_model_mutation_guard.hpp"
#include "lfs/training/mean_step_scale.cuh"
#include "lfs/training/morton_reorder.hpp"
#include "lfs/training/ray_depth_step.cuh"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "lfs/training/signed_evidence.cuh"
#include "training/checkpoint.hpp"
#include "training/components/background_sh.hpp"
#include "training/strategies/camera_clearance.hpp"

#include "training/components/temporal_motion_state.hpp"
#include "training/dataset.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/optimizer/render_output.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/strategies/improved_gs_plus.hpp"
#include "training/strategies/mrnf.hpp"
#include "training/strategies/strategy_utils.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

TEST(MRNFStrategyTest, ReplaceParentWeightsMatchesTensorProducts) {
    constexpr size_t n = 513;
    std::vector<float> opacity_values(n);
    std::vector<float> visibility_values(n);
    std::vector<float> edge_values(n);
    std::vector<bool> active_values(n);
    std::vector<bool> trainable_values(n);
    for (size_t i = 0; i < n; ++i) {
        opacity_values[i] = static_cast<float>(i % 17) / 16.0f;
        visibility_values[i] = i % 3 == 0 ? 0.0f : static_cast<float>(i % 5);
        edge_values[i] = 0.5f + static_cast<float>(i % 11) / 10.0f;
        active_values[i] = i % 7 != 0;
        trainable_values[i] = i % 13 != 0;
    }
    opacity_values[1] = std::numeric_limits<float>::quiet_NaN();
    opacity_values[2] = std::numeric_limits<float>::infinity();
    opacity_values[3] = -0.0f;
    edge_values[4] = std::numeric_limits<float>::quiet_NaN();
    edge_values[5] = -0.0f;
    edge_values[6] = -2.0f;

    const auto raw_opacities = Tensor::from_vector(opacity_values, TensorShape({n}), Device::CUDA);
    const auto visibility = Tensor::from_vector(visibility_values, TensorShape({n}), Device::CUDA);
    const auto active = Tensor::from_vector(active_values, TensorShape({n}), Device::CUDA);
    const auto trainable = Tensor::from_vector(trainable_values, TensorShape({n}), Device::CUDA);
    const auto edge = Tensor::from_vector(edge_values, TensorShape({n}), Device::CUDA);
    // Reference: the factor built from a normalized copy of the scores.
    auto edge_factor = edge.clone();
    kernels::launch_normalize_by_positive_median(edge_factor.ptr<float>(), n);
    edge_factor.mul_(0.25f).add_(1.0f);
    const mrnf_strategy::EdgeGuidance guidance{
        .scores = edge.ptr<float>(),
        .median = kernels::launch_select_positive_median(edge.ptr<float>(), n, nullptr),
        .weight = 0.25f,
    };

    for (int options = 0; options < 8; ++options) {
        auto expected = raw_opacities.sigmoid() * (visibility > 0.0f);
        if (options & 1)
            expected = expected * active;
        if (options & 2)
            expected = expected * trainable;
        if (options & 4)
            expected = expected * edge_factor;

        auto actual = Tensor::empty({n}, Device::CUDA);
        mrnf_strategy::launch_replace_parent_weights(
            raw_opacities.ptr<float>(), visibility.ptr<float>(),
            options & 1 ? active.ptr<bool>() : nullptr,
            options & 2 ? trainable.ptr<bool>() : nullptr,
            options & 4 ? guidance : mrnf_strategy::EdgeGuidance{},
            actual.ptr<float>(), n);
        const auto actual_host = actual.cpu();
        const auto expected_host = expected.cpu();
        EXPECT_EQ(std::memcmp(actual_host.ptr<float>(), expected_host.ptr<float>(), n * sizeof(float)), 0)
            << "options=" << options;
    }

    auto scaled = Tensor::full({n}, 3.0f, Device::CUDA);
    mrnf_strategy::launch_apply_edge_guidance(scaled.ptr<float>(), guidance, n);
    const auto scaled_host = scaled.cpu();
    const auto expected_scaled = (Tensor::full({n}, 3.0f, Device::CUDA) * edge_factor).cpu();
    EXPECT_EQ(std::memcmp(scaled_host.ptr<float>(), expected_scaled.ptr<float>(), n * sizeof(float)), 0);
}

// The growth exchange ranks rows by their position in the importance order. The
// radix selection must give up exactly the rows the comparator sort (Tensor::sort)
// did, in its order, with ties, NaN, -0 and +inf present: a single row, a share,
// every eligible row, and more rows than are eligible (ineligible ones by row).
TEST(MRNFStrategyTest, ExchangeRanksMatchComparatorSorts) {
    constexpr size_t n = 300007;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> palette{0.0f, -0.0f, 0.25f, 0.5f, 1.0f, 3.0f, inf, nan, 1e-30f};
    std::vector<float> primary(n), eligible(n);
    uint32_t state = 4321u;
    const auto next = [&state] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = next();
        primary[i] = r % 3 == 0 ? palette[r % palette.size()] : static_cast<float>(r % 997) * 0.01f;
        eligible[i] = next() % 5 != 0 ? 1.0f : 0.0f;
    }
    const auto primary_d = Tensor::from_vector(primary, TensorShape({n}), Device::CUDA);
    const auto eligible_d = Tensor::from_vector(eligible, TensorShape({n}), Device::CUDA) > 0.5f;

    const auto order = primary_d.masked_fill(eligible_d.logical_not(), inf).sort(0, false).second.to_vector_int64();
    std::vector<int64_t> ranks(n, 0);
    for (size_t position = 0; position < n; ++position)
        ranks[order[position]] = static_cast<int64_t>(position);
    std::vector<int64_t> expected(n);
    for (size_t i = 0; i < n; ++i)
        expected[i] = static_cast<int64_t>(i);
    std::stable_sort(expected.begin(), expected.end(), [&](const int64_t a, const int64_t b) {
        const int64_t rank_a = eligible[a] > 0.5f ? ranks[a] : INT_MAX;
        const int64_t rank_b = eligible[b] > 0.5f ? ranks[b] : INT_MAX;
        return rank_a < rank_b;
    });

    const auto n_eligible = static_cast<size_t>(std::count(eligible.begin(), eligible.end(), 1.0f));
    ASSERT_GT(n_eligible, n / 2);
    ASSERT_LT(n_eligible + 1000, n);
    for (const size_t count : {size_t{1}, n / 7, n_eligible, n_eligible + 1000}) {
        auto rows = Tensor::empty({count}, Device::CUDA, DataType::Int64);
        mrnf_strategy::launch_lowest_eligible_rows(
            primary_d.ptr<float>(), eligible_d.ptr<bool>(), n, count, rows.ptr<int64_t>());
        const std::vector<int64_t> want(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(count));
        EXPECT_EQ(rows.to_vector_int64(), want) << "count " << count;
    }
}

namespace {
    // The largest trained splat model in the test data folder.
    std::filesystem::path largest_scene_ply() {
        std::filesystem::path best;
        std::uintmax_t best_size = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(TEST_DATA_DIR, ec)) {
            if (entry.path().extension() != ".ply" || !entry.is_regular_file(ec))
                continue;
            const auto size = entry.file_size(ec);
            if (!ec && size > best_size) {
                best = entry.path();
                best_size = size;
            }
        }
        return best;
    }
} // namespace

TEST(MRNFStrategyTest, ShNBatchArenaMatchesCatFallbackOnRealScene) {
    struct QuantReset {
        ~QuantReset() { sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
    } reset;
    sh_value::set_sh_value_quant_enabled_for_testing(true);
    const auto scene = largest_scene_ply();
    if (scene.empty())
        GTEST_SKIP() << "no splat model in " << TEST_DATA_DIR;
    auto loaded = lfs::io::load_ply(scene);
    ASSERT_TRUE(loaded.has_value()) << lfs::format_for_developer(loaded.error());
    SplatData base = std::move(loaded->value);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(base));
    const size_t n = static_cast<size_t>(base.size());
    constexpr size_t kScatter = 3000;
    constexpr size_t kZero = 700;
    ASSERT_GT(n, kScatter);
    std::vector<int> src_host(kScatter), dest_host(kScatter), zero_host(kZero);
    for (size_t i = 0; i < kScatter; ++i) {
        src_host[i] = static_cast<int>((113 * i + 17) % n);
        dest_host[i] = static_cast<int>((67 * i + 5) % n);
    }
    for (size_t i = 0; i < kZero; ++i)
        zero_host[i] = static_cast<int>((67 * i + 6) % n);
    const auto src_indices = Tensor::from_vector(src_host, TensorShape({kScatter}), Device::CUDA)
                                 .to(DataType::Int64);
    const auto dest_indices = Tensor::from_vector(dest_host, TensorShape({kScatter}), Device::CUDA)
                                  .to(DataType::Int64);
    const auto zero_indices = Tensor::from_vector(zero_host, TensorShape({kZero}), Device::CUDA)
                                  .to(DataType::Int64);
    Tensor canonical;
    sh_value::gather_shN_to_canonical(base, src_indices, canonical);
    ASSERT_EQ(canonical.shape()[0], kScatter);

    auto arena_splat = base.clone();
    auto fallback_splat = base.clone();
    auto& arena = GlobalArenaManager::instance().get_arena();
    const cudaStream_t stream = getCurrentCUDAStream();
    const size_t rows = kScatter + kZero;
    const size_t bytes = ((rows * sizeof(int64_t) + 255) & ~size_t{255}) +
                         rows * static_cast<size_t>(base.max_sh_coeffs_rest()) * 3 * sizeof(float);
    {
        const auto frame = arena.begin_frame(stream);
        ASSERT_NE(arena.get_allocator(frame, "test.shN_batch")(bytes + 4096), nullptr);
        arena.end_frame(frame, stream);
    }
    ASSERT_GE(arena.get_memory_info().arena_capacity, bytes);

    const auto flush = [&](SplatData& splat) {
        LiveModelMutationGuard guard("test.shN_batch");
        sh_value::ShNMutationBatch batch(splat);
        batch.scatter(dest_indices, canonical);
        batch.zero(zero_indices);
        batch.flush();
    };
    flush(arena_splat);
    EXPECT_GT(arena.get_memory_info().current_usage, 0u);
    const auto held = arena.begin_frame(stream);
    flush(fallback_splat);
    arena.end_frame(held, stream);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto arena_codes = arena_splat.shN().cpu().contiguous();
    const auto fallback_codes = fallback_splat.shN().cpu().contiguous();
    const auto arena_bounds = arena_splat.shN_value_bounds().cpu().contiguous();
    const auto fallback_bounds = fallback_splat.shN_value_bounds().cpu().contiguous();
    ASSERT_EQ(arena_codes.bytes(), fallback_codes.bytes());
    ASSERT_EQ(arena_bounds.bytes(), fallback_bounds.bytes());
    EXPECT_EQ(std::memcmp(arena_codes.data_ptr(), fallback_codes.data_ptr(), arena_codes.bytes()), 0);
    EXPECT_EQ(std::memcmp(arena_bounds.data_ptr(), fallback_bounds.data_ptr(), arena_bounds.bytes()), 0);
}

namespace {

    SplatData create_mrnf_test_splat_data(const int n_gaussians = 10, const int sh_degree = 3) {
        const size_t n = static_cast<size_t>(n_gaussians);
        std::vector<float> means_data(n_gaussians * 3, 0.0f);
        for (int i = 0; i < n_gaussians; ++i) {
            means_data[i * 3 + 0] = static_cast<float>(i);
        }

        std::vector<float> sh0_data(n_gaussians * 3, 0.5f);
        std::vector<float> scaling_data(n_gaussians * 3, 0.0f);
        std::vector<float> rotation_data(n_gaussians * 4, 0.0f);
        std::vector<float> opacity_data(n_gaussians, 0.0f);
        const size_t sh_rest = sh_rest_coefficients_for_degree(sh_degree);

        for (int i = 0; i < n_gaussians; ++i) {
            rotation_data[i * 4 + 0] = 1.0f; // identity quaternion
        }

        auto means = Tensor::from_vector(means_data, TensorShape({n, 3}), Device::CUDA);
        auto sh0 = Tensor::from_vector(sh0_data, TensorShape({n, 1, 3}), Device::CUDA);
        auto shN = Tensor::zeros(TensorShape({n, sh_rest, 3}), Device::CUDA);
        auto scaling = Tensor::from_vector(scaling_data, TensorShape({n, 3}), Device::CUDA);
        auto rotation = Tensor::from_vector(rotation_data, TensorShape({n, 4}), Device::CUDA);
        auto opacity = Tensor::from_vector(opacity_data, TensorShape({n, 1}), Device::CUDA);

        return SplatData(sh_degree, means, sh0, shN, scaling, rotation, opacity, 1.0f);
    }

    param::OptimizationParameters vanilla_mrnf_params() {
        auto p = param::OptimizationParameters::mrnf_defaults();
        p.opacity_decay_rendered_only = false;
        p.densify_structure_weight = 0.0f;
        return p;
    }

    void decode_joint_g1g2(const uint8_t* packed, const int bits, const size_t cell,
                           const float umin, const float umax, const float smin, const float smax,
                           float& m, float& v) {
        if (bits == 16) {
            joint_adam::Codec16::decode_g1g2(packed, cell, umin, umax, smin, smax, m, v);
        } else {
            joint_adam::Codec8::decode_g1g2(packed, cell, umin, umax, smin, smax, m, v);
        }
    }

    // 1 LSB of (u, log_s) at the live block bounds, mapped through us_to_g1g2 at (0,0)+1LSB.
    void joint_zero_decode_tol(const float* bb, const int bits, float& m_tol, float& v_tol) {
        const float qmax = bits == 16 ? joint_adam::Codec16::kQMax : joint_adam::Codec8::kQMax;
        const float du = (bb[1] - bb[0]) / qmax;
        const float ds = (bb[3] - bb[2]) / qmax;
        float m = 0.0f;
        float v = 0.0f;
        joint_adam::Codec16::us_to_g1g2(du, ds, m, v);
        m_tol = std::max(std::abs(m) * 2.0f, 1e-6f);
        v_tol = std::max(std::abs(v) * 2.0f, 1e-12f);
    }

    void expect_contiguous_joint_row_zero(const AdamParamState& state, const size_t prim,
                                          const char* label) {
        ASSERT_TRUE(state.is_joint());
        ASSERT_TRUE(state.exp_avg.is_valid());
        ASSERT_TRUE(state.joint_bounds.is_valid());
        ASSERT_GE(state.exp_avg.shape().rank(), 2u);
        const auto packed = state.exp_avg.cpu();
        const auto bounds = state.joint_bounds.cpu();
        const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
        ASSERT_GT(bpc, 0);
        ASSERT_EQ(packed.shape()[1] % static_cast<size_t>(bpc), 0u);
        const size_t n_attr = packed.shape()[1] / static_cast<size_t>(bpc);
        const size_t bidx = prim / static_cast<size_t>(joint_adam::kBlockSize);
        ASSERT_LT(bidx, bounds.shape()[0]);
        const float* bb = bounds.ptr<float>() + bidx * 4;
        float m_tol = 0.0f;
        float v_tol = 0.0f;
        joint_zero_decode_tol(bb, state.joint_bits, m_tol, v_tol);
        const auto* bytes = packed.ptr<uint8_t>();
        for (size_t a = 0; a < n_attr; ++a) {
            float m = 0.0f;
            float v = 0.0f;
            decode_joint_g1g2(bytes, state.joint_bits, prim * n_attr + a,
                              bb[0], bb[1], bb[2], bb[3], m, v);
            EXPECT_NEAR(m, 0.0f, m_tol) << label << " prim=" << prim << " attr=" << a;
            EXPECT_NEAR(v, 0.0f, v_tol) << label << " prim=" << prim << " attr=" << a;
        }
    }

    bool contiguous_joint_row_has_nonzero(const AdamParamState& state, const size_t prim) {
        if (!state.is_joint() || !state.exp_avg.is_valid() || !state.joint_bounds.is_valid() ||
            state.exp_avg.shape().rank() < 2) {
            return false;
        }
        const auto packed = state.exp_avg.cpu();
        const auto bounds = state.joint_bounds.cpu();
        const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
        if (bpc <= 0 || packed.shape()[1] % static_cast<size_t>(bpc) != 0) {
            return false;
        }
        const size_t n_attr = packed.shape()[1] / static_cast<size_t>(bpc);
        const size_t bidx = prim / static_cast<size_t>(joint_adam::kBlockSize);
        if (bidx >= bounds.shape()[0]) {
            return false;
        }
        const float* bb = bounds.ptr<float>() + bidx * 4;
        const auto* bytes = packed.ptr<uint8_t>();
        for (size_t a = 0; a < n_attr; ++a) {
            float m = 0.0f;
            float v = 0.0f;
            decode_joint_g1g2(bytes, state.joint_bits, prim * n_attr + a,
                              bb[0], bb[1], bb[2], bb[3], m, v);
            if (std::abs(m) > 1e-12f || std::abs(v) > 1e-20f) {
                return true;
            }
        }
        return false;
    }

    void seed_shN_joint_nonzero(AdamParamState& state, const uint32_t layout_rest) {
        auto packed = state.exp_avg.cpu();
        auto bounds = state.joint_bounds.cpu();
        auto* bytes = packed.ptr<uint8_t>();
        auto* bb = bounds.ptr<float>();
        bb[0] = 0.5f;
        bb[1] = 1.5f;
        bb[2] = 0.25f;
        bb[3] = 1.0f;
        const uint32_t slots = sh_float4_slots_for_rest(layout_rest);
        for (const uint32_t prim : {0u, 1u}) {
            for (uint32_t k = 0; k < slots; ++k) {
                const size_t base =
                    static_cast<size_t>(sh_swizzled_index(prim, k, layout_rest)) * 4u;
                for (int c = 0; c < 4; ++c) {
                    const size_t cell = base + static_cast<size_t>(c);
                    bytes[cell * 2 + 0] = 200;
                    bytes[cell * 2 + 1] = 200;
                }
            }
        }
        state.exp_avg = packed.cuda();
        state.joint_bounds = bounds.cuda();
    }

    void expect_shN_joint_row_zero(const AdamParamState& state, const size_t prim,
                                   const uint32_t layout_rest, const char* label) {
        ASSERT_TRUE(state.is_joint());
        ASSERT_TRUE(state.exp_avg.is_valid());
        ASSERT_TRUE(state.joint_bounds.is_valid());
        const auto packed = state.exp_avg.cpu();
        const auto bounds = state.joint_bounds.cpu();
        const size_t bidx = prim / static_cast<size_t>(joint_adam::kBlockSize);
        ASSERT_LT(bidx, bounds.shape()[0]);
        const float* bb = bounds.ptr<float>() + bidx * 4;
        float m_tol = 0.0f;
        float v_tol = 0.0f;
        joint_zero_decode_tol(bb, state.joint_bits, m_tol, v_tol);
        const auto* bytes = packed.ptr<uint8_t>();
        const uint32_t slots = sh_float4_slots_for_rest(layout_rest);
        for (uint32_t k = 0; k < slots; ++k) {
            const size_t base =
                static_cast<size_t>(sh_swizzled_index(static_cast<uint32_t>(prim), k, layout_rest)) *
                4u;
            for (int c = 0; c < 4; ++c) {
                float m = 0.0f;
                float v = 0.0f;
                decode_joint_g1g2(bytes, state.joint_bits, base + static_cast<size_t>(c),
                                  bb[0], bb[1], bb[2], bb[3], m, v);
                EXPECT_NEAR(m, 0.0f, m_tol)
                    << label << " prim=" << prim << " slot=" << k << " c=" << c;
                EXPECT_NEAR(v, 0.0f, v_tol)
                    << label << " prim=" << prim << " slot=" << k << " c=" << c;
            }
        }
    }

} // namespace

TEST(MRNFStrategyTest, EdgeGuidanceFactorPrefersHigherPrecomputedEdgeScores) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    param::OptimizationParameters opt_params;
    opt_params.iterations = 10'000;
    opt_params.refine_every = 100;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    opt_params.use_edge_map = true;

    strategy.initialize(opt_params);

    std::vector<float> edge_scores_data(10, 0.0f);
    edge_scores_data[0] = 1.0f;
    edge_scores_data[1] = 10.0f;
    strategy._precomputed_edge_scores =
        Tensor::from_vector(edge_scores_data, TensorShape({10}), Device::CUDA);
    strategy._edge_precompute_valid = true;

    auto factors = Tensor::ones({10}, Device::CUDA);
    mrnf_strategy::launch_apply_edge_guidance(factors.ptr<float>(), strategy.edge_guidance(), 10);
    const auto guidance = factors.cpu();
    const float* guidance_ptr = guidance.ptr<float>();

    EXPECT_NEAR(guidance_ptr[2], 1.0f, 1e-5f);
    EXPECT_GT(guidance_ptr[0], 1.0f);
    EXPECT_GT(guidance_ptr[1], guidance_ptr[0]);
}

TEST(MRNFStrategyTest, EdgeWindowNormalizesViewsAndClosesBeforeRefineBackward) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 1'000;
    opt_params.start_refine = 0;
    opt_params.stop_refine = 800;
    opt_params.refine_every = 100;
    opt_params.max_cap = 32;
    opt_params.use_edge_map = true;
    strategy.initialize(opt_params);

    std::vector<float> raw_values(10);
    for (size_t i = 0; i < raw_values.size(); ++i) {
        raw_values[i] = static_cast<float>(i + 1);
    }
    const auto raw = Tensor::from_vector(
        raw_values, TensorShape({raw_values.size()}), Device::CUDA);

    const auto add_view = [&](const int iter, const float scale) {
        auto scratch = strategy.edge_score_scratch(iter);
        ASSERT_TRUE(scratch.is_valid());
        scratch.copy_(raw * scale);
        strategy.on_edge_score_accumulated(iter);
    };

    // Equal per-view weighting must survive an arbitrary raw score scale.
    add_view(1, 1.0f);
    add_view(99, 17.0f);
    RenderOutput unused;
    strategy.pre_step(100, unused);
    ASSERT_TRUE(strategy._edge_precompute_valid);
    EXPECT_FALSE(strategy._edge_score_sum.is_valid());
    EXPECT_EQ(strategy._edge_sample_count, 0);
    auto first_window = strategy._precomputed_edge_scores.cpu();
    const auto* first_ptr = first_window.ptr<float>();
    for (size_t i = 0; i < raw_values.size(); ++i) {
        EXPECT_NEAR(first_ptr[i], raw_values[i] / 6.0f, 1.0e-6f) << "index=" << i;
    }

    // Refinement at 100 closes before iteration 100's main backward. Its view
    // therefore starts the [100,200) window, and a mask active only for the
    // later sample affects only that sample.
    add_view(100, 3.0f);
    splat_data.set_frozen_ranges({SplatData::FrozenRange{.start = 0, .count = 1}});
    add_view(199, 11.0f);
    splat_data.clear_frozen_ranges();
    strategy.pre_step(200, unused);
    ASSERT_TRUE(strategy._edge_precompute_valid);
    auto second_window = strategy._precomputed_edge_scores.cpu();
    const auto* second_ptr = second_window.ptr<float>();
    EXPECT_NEAR(second_ptr[0], (raw_values[0] / 6.0f) * 0.5f, 1.0e-6f);
    for (size_t i = 1; i < raw_values.size(); ++i) {
        EXPECT_NEAR(second_ptr[i], raw_values[i] / 6.0f, 1.0e-6f) << "index=" << i;
    }
}

TEST(CropDampingStrategyTest, MrnfRejectedRowsAreNotRefineCandidatesAtZeroScale) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 100;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);
    strategy._refine_weight_max = Tensor::ones({10}, Device::CUDA);
    strategy.visibility_accumulator().fill_(1.0f);

    auto crop_mask = Tensor::zeros_bool({10}, Device::CPU);
    crop_mask.ptr<unsigned char>()[0] = 1;
    strategy.get_optimizer().set_crop_score_mask(crop_mask);
    strategy.get_optimizer().set_cropbox_lr_scale(0.0f);

    const auto damped_candidates =
        strategy.compute_refine_candidates().to(DataType::Int32).to_vector_int();
    ASSERT_EQ(damped_candidates.size(), 10u);
    EXPECT_EQ(damped_candidates[0], 0);
    for (size_t i = 1; i < damped_candidates.size(); ++i) {
        EXPECT_EQ(damped_candidates[i], 1);
    }

    strategy.get_optimizer().set_cropbox_lr_scale(1.0f);
    const auto unit_scale_candidates =
        strategy.compute_refine_candidates().to(DataType::Int32).to_vector_int();
    strategy.get_optimizer().set_crop_score_mask({});
    const auto unmasked_candidates =
        strategy.compute_refine_candidates().to(DataType::Int32).to_vector_int();
    EXPECT_EQ(unit_scale_candidates, unmasked_candidates);
}

namespace {
    Tensor roi_rows(const std::vector<int>& inside, const size_t n) {
        auto rows = Tensor::zeros_bool({n}, Device::CPU);
        for (const int i : inside)
            rows.ptr<unsigned char>()[i] = 1;
        return rows.cuda();
    }
} // namespace

// Catches growth that ignores the crop box share, or a strict 0 % / 100 % share that still grows on
// the excluded side when its own side runs out of candidates.
TEST(CropDampingStrategyTest, RoiGrowthShareSplitsPicksAndSpillsLeftovers) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);
    auto& optimizer = strategy.get_optimizer();
    const auto weights = Tensor::ones({10}, Device::CUDA);

    EXPECT_FALSE(split_growth_by_roi(optimizer, weights, 10).has_value()) << "no crop box, no split";

    const auto split = [&](const float share, const int64_t k) {
        optimizer.set_crop_roi_rows(roi_rows({0, 1, 2, 3}, 10), share);
        const auto result = split_growth_by_roi(optimizer, weights, k);
        EXPECT_TRUE(result.has_value());
        return std::pair{result->roi_count, result->rest_count};
    };
    EXPECT_EQ(split(0.5f, 4), (std::pair<int64_t, int64_t>{2, 2}));
    // Only four ROI rows: the other four ROI picks spill outside.
    EXPECT_EQ(split(0.8f, 10), (std::pair<int64_t, int64_t>{4, 6}));
    // Strict shares never spill.
    EXPECT_EQ(split(1.0f, 10), (std::pair<int64_t, int64_t>{4, 0}));
    EXPECT_EQ(split(0.0f, 10), (std::pair<int64_t, int64_t>{0, 6}));

    optimizer.set_crop_roi_rows(roi_rows({0, 1, 2, 3}, 10), 1.0f);
    const auto picks = strategy.sample_with_roi_share(weights, 4, 7).cpu().to_vector_int64();
    ASSERT_EQ(picks.size(), 4u);
    for (const auto index : picks)
        EXPECT_LT(index, 4) << "a 100 % share picked a row outside the box";
}

// Catches the crop box split counting NaN and negative weights as candidates (#3806): the sampler then
// read Gumbel scratch indices that compaction never wrote, which picked stale rows or faulted.
TEST(CropDampingStrategyTest, RoiGrowthSplitCountsOnlySelectableWeights) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);
    auto& optimizer = strategy.get_optimizer();
    optimizer.set_crop_roi_rows(roi_rows({0, 1, 2, 3}, 10), 1.0f);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto weights = Tensor::from_vector(
        std::vector<float>{nan, 1.0f, 2.0f, -1.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f}, TensorShape({10}), Device::CUDA);
    const auto split = split_growth_by_roi(optimizer, weights, 8);
    ASSERT_TRUE(split.has_value());
    EXPECT_EQ(split->roi_nnz, 2);
    EXPECT_EQ(split->rest_nnz, 6);
    EXPECT_EQ(split->roi_count, 2);

    auto picks = strategy.sample_with_roi_share(weights, 8, 11).cpu().to_vector_int64();
    std::sort(picks.begin(), picks.end());
    EXPECT_EQ(picks, (std::vector<int64_t>{1, 2}));
}

// Catches MCMC sampling weights that do not give the ROI its share of the probability mass.
TEST(CropDampingStrategyTest, RoiShareSamplingWeightsHoldTheShareOfTheMass) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);
    auto& optimizer = strategy.get_optimizer();
    const auto weights = Tensor::ones({10}, Device::CUDA);

    const auto masses = [&](const std::vector<int>& inside, const float share) {
        optimizer.set_crop_roi_rows(roi_rows(inside, 10), share);
        const auto values = roi_share_sampling_weights(optimizer, weights).cpu().to_vector();
        float roi = 0.0f, rest = 0.0f;
        for (size_t i = 0; i < values.size(); ++i)
            (std::find(inside.begin(), inside.end(), static_cast<int>(i)) != inside.end() ? roi : rest) += values[i];
        return std::pair{roi, rest};
    };
    const auto [roi, rest] = masses({0, 1, 2, 3}, 0.8f);
    EXPECT_NEAR(roi, 0.8f, 1e-5f);
    EXPECT_NEAR(rest, 0.2f, 1e-5f);
    EXPECT_EQ(masses({0, 1, 2, 3}, 1.0f).second, 0.0f);
    EXPECT_EQ(masses({}, 1.0f), (std::pair{0.0f, 0.0f})) << "a strict share with an empty ROI draws nothing";
    EXPECT_GT(masses({}, 0.8f).second, 0.0f) << "an empty ROI hands a partial share to the rest";
}

TEST(MRNFStrategyTest, PercentileRankStaysInsideTheSortedValues) {
    using mrnf_strategy::percentile_bounds_ranks;
    using Ranks = std::pair<size_t, size_t>;
    constexpr size_t past_float32 = (size_t{1} << 24) + 4;
    EXPECT_EQ(percentile_bounds_ranks(past_float32, 1.0f), (Ranks{0, past_float32 - 1}));
    EXPECT_EQ(percentile_bounds_ranks(20'000'000, 1.0f), (Ranks{0, 19'999'999}));
    EXPECT_EQ(percentile_bounds_ranks(20'000'000, std::nextafter(1.0f, 0.0f)), (Ranks{0, 19'999'998}));
    EXPECT_EQ(percentile_bounds_ranks(20'000'000, 0.0f), (Ranks{9'999'999, 9'999'999}));
    EXPECT_EQ(percentile_bounds_ranks(1, 1.0f), (Ranks{0, 0}));
    EXPECT_EQ(percentile_bounds_ranks(11, 0.5f), (Ranks{2, 7}));
}

TEST(MRNFStrategyTest, DegenerateBoundsStayInvalidAndKeepFiniteMeanLearningRate) {
    auto splat_data = create_mrnf_test_splat_data(1);
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);

    EXPECT_FALSE(strategy._bounds_valid);
    const float mean_lr = strategy.get_optimizer().get_param_lr(ParamType::Means);
    EXPECT_TRUE(std::isfinite(mean_lr));
    EXPECT_GT(mean_lr, 0.0f);
}

TEST(MRNFStrategyTest, RefinementPreservesThinSurfacesAndPrunesCollapsedSplats) {
    auto splat_data = create_mrnf_test_splat_data(8);
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 1'000;
    opt_params.start_refine = 0;
    opt_params.stop_refine = 900;
    opt_params.refine_every = 10;
    opt_params.grow_until_iter = 0;
    opt_params.grow_fraction = 0.0f;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);

    // Flattening may shrink any normal axis below the minimum extent while
    // leaving a useful surface. Only a splat tiny in every axis is collapsed.
    splat_data.scaling_raw().copy_(Tensor::from_vector(
        std::vector<float>{-30, 0, 0, 0, -30, 0, 0, 0, -30,
                           -30, -30, -30, 0, 0, 0, 0, 0, 0,
                           20, 20, 20, 0, 0, 0},
        TensorShape({8, 3}), Device::CUDA));
    splat_data.opacity_raw().copy_(Tensor::from_vector(
        std::vector<float>{0, 0, 0, 0, -20, 0, 0, 0},
        TensorShape({8, 1}), Device::CUDA));
    splat_data.rotation_raw().index_put_(
        Tensor::from_vector(std::vector<int>{5}, TensorShape({1}), Device::CUDA).to(DataType::Int64),
        Tensor::zeros({1, 4}, Device::CUDA));
    splat_data._densification_info.zero_();

    RenderOutput render_output;
    strategy.post_backward(10, render_output);

    ASSERT_EQ(splat_data.size(), 8u);
    ASSERT_TRUE(splat_data.deleted().is_valid());
    const auto deleted_cpu = splat_data.deleted().cpu();
    const bool* deleted = deleted_cpu.ptr<bool>();
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(deleted[i], i >= 3 && i <= 5) << "splat " << i;
    }
}

TEST(MRNFStrategyTest, DistantBackgroundSurvivesRefinement) {
    auto splat_data = create_mrnf_test_splat_data(8);
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 1'000;
    opt_params.start_refine = 0;
    opt_params.stop_refine = 900;
    opt_params.refine_every = 10;
    opt_params.grow_until_iter = 0;
    opt_params.grow_fraction = 0.0f;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);

    // Bounds for the initial scene are intentionally far behind this row.
    splat_data.means().slice(0, 0, 1).copy_(Tensor::from_vector(
        std::vector<float>{1.0e6f, 1.0e6f, 1.0e6f}, TensorShape({1, 3}), Device::CUDA));
    splat_data._densification_info.zero_();

    RenderOutput render_output;
    strategy.post_backward(10, render_output);

    ASSERT_EQ(splat_data.size(), 8u);
    ASSERT_TRUE(splat_data.deleted().is_valid());
    const auto deleted_cpu = splat_data.deleted().cpu();
    EXPECT_FALSE(deleted_cpu.ptr<bool>()[0]);
}

TEST(MRNFStrategyTest, LineBoundsUseFiniteSceneScaleForMeanLearningRate) {
    auto splat_data = create_mrnf_test_splat_data(10);
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);

    EXPECT_TRUE(strategy._bounds_valid);
    EXPECT_GT(strategy._bounds.median_size, 0.0f);
    const float mean_lr = strategy.get_optimizer().get_param_lr(ParamType::Means);
    EXPECT_TRUE(std::isfinite(mean_lr));
    EXPECT_GT(mean_lr, 0.0f);
}

TEST(MRNFStrategyTest, RemoveGaussiansKeepsOptimizerStateUsable) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;

    strategy.initialize(opt_params);
    splat_data._densification_info = Tensor::ones({2, static_cast<size_t>(splat_data.size())}, Device::CUDA);

    const auto mask = Tensor::from_vector(
        std::vector<bool>{false, true, false, true, false, false, false, false, false, false},
        TensorShape({10}),
        Device::CUDA);

    strategy.remove_gaussians(mask);

    ASSERT_EQ(splat_data.size(), 8u);
    ASSERT_TRUE(splat_data._densification_info.is_valid());
    EXPECT_EQ(splat_data._densification_info.shape()[1], 8u);

    EXPECT_NO_THROW({
        auto& means_grad = strategy.get_optimizer().get_grad(ParamType::Means);
        EXPECT_EQ(means_grad.shape()[0], 8u);
    });
    EXPECT_NO_THROW({
        auto& opacity_grad = strategy.get_optimizer().get_grad(ParamType::Opacity);
        EXPECT_EQ(opacity_grad.shape()[0], 8u);
    });
}

TEST(MRNFStrategyTest, QuantizedShNFirstMomentStartsAtSignedZeroPoint) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;

    strategy.initialize(opt_params);

    const auto* shN_state = strategy.get_optimizer().get_state(ParamType::ShN);
    ASSERT_NE(shN_state, nullptr);
    ASSERT_TRUE(shN_state->is_joint());
    ASSERT_TRUE(shN_state->exp_avg.is_valid());
    ASSERT_TRUE(shN_state->joint_bounds.is_valid());
    ASSERT_EQ(shN_state->exp_avg.dtype(), DataType::UInt8);
    // Joint: all-zero packed + bounds decode to (m,v)=(0,0) — free zero moments.
    const auto packed = shN_state->exp_avg.cpu();
    const auto* bytes = packed.ptr<std::uint8_t>();
    for (size_t i = 0; i < packed.numel(); ++i) {
        EXPECT_EQ(bytes[i], static_cast<std::uint8_t>(0));
    }
}

TEST(MRNFStrategyTest, RemoveGaussiansCompactsQuantizedAdamScalesAndPreservesShNDtype) {
    // Legacy per-primitive scale compaction removed with the legacy Adam codec.
    // Joint path: compact preserves joint packed moments + dtype.
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;

    strategy.initialize(opt_params);

    constexpr size_t initial_rows = 10;
    const auto remove_mask = Tensor::from_vector(
        std::vector<bool>{false, true, false, true, false, false, false, false, false, false},
        TensorShape({initial_rows}),
        Device::CUDA);

    strategy.remove_gaussians(remove_mask);

    const auto* means_state = strategy.get_optimizer().get_state(ParamType::Means);
    const auto* shN_state = strategy.get_optimizer().get_state(ParamType::ShN);
    ASSERT_NE(means_state, nullptr);
    ASSERT_NE(shN_state, nullptr);
    EXPECT_TRUE(means_state->is_joint());
    EXPECT_TRUE(shN_state->is_joint());
    EXPECT_TRUE(means_state->exp_avg.is_valid());
    EXPECT_TRUE(shN_state->exp_avg.is_valid());
    EXPECT_EQ(shN_state->exp_avg.dtype(), DataType::UInt8);
    constexpr size_t expected_rows = 8;
    EXPECT_EQ(shN_state->size,
              sh_swizzled_float_count(expected_rows, static_cast<uint32_t>(splat_data.max_sh_coeffs_rest())));
}

TEST(MRNFStrategyTest, GrowAndSplitResetsOptimizerStateForParents) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    opt_params.grow_fraction = 1.0f;
    opt_params.grow_until_iter = 10'000;

    strategy.initialize(opt_params);

    auto& optimizer = strategy.get_optimizer();
    auto* means_state = optimizer.get_state_mutable(ParamType::Means);
    ASSERT_NE(means_state, nullptr);
    ASSERT_TRUE(means_state->is_joint());

    const ParamType contiguous_types[] = {
        ParamType::Means, ParamType::Sh0, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};
    for (const auto type : contiguous_types) {
        optimizer.get_grad(type).fill_(7.0f);
    }
    auto* shN_state = optimizer.get_state_mutable(ParamType::ShN);
    ASSERT_NE(shN_state, nullptr);
    if (shN_state->is_joint() && shN_state->exp_avg.is_valid() && shN_state->size > 0) {
        optimizer.get_grad(ParamType::ShN);
    }
    optimizer.step(1);

    ASSERT_TRUE(contiguous_joint_row_has_nonzero(*means_state, 1))
        << "seeding failed: sibling row 1 Means (m,v) still decode to zero";

    const auto layout_rest = static_cast<uint32_t>(splat_data.max_sh_coeffs_rest());
    const bool check_shN = shN_state->is_joint() && shN_state->exp_avg.is_valid() &&
                           shN_state->joint_bounds.is_valid() && shN_state->size > 0 &&
                           layout_rest > 0;
    if (check_shN) {
        seed_shN_joint_nonzero(*shN_state, layout_rest);
    }

    optimizer.get_grad(ParamType::Means).fill_(7.0f);

    strategy._refine_weight_max = Tensor::zeros({static_cast<size_t>(splat_data.size())}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();

    const auto split_idx = Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    strategy._refine_weight_max.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));
    visibility.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));

    const size_t initial_size = splat_data.size();
    strategy.grow_and_split(1, 0);

    ASSERT_EQ(splat_data.size(), initial_size + 1);
    ASSERT_EQ(means_state->size, initial_size + 1);
    EXPECT_TRUE(means_state->is_joint());
    EXPECT_TRUE(means_state->exp_avg.is_valid());
    EXPECT_TRUE(means_state->joint_bounds.is_valid());

    // fails when grow_and_split only zeroes grads and leaves joint m/v on split parents
    expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Means), 0, "Means");
    expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Scaling), 0, "Scaling");
    expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Rotation), 0, "Rotation");
    expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Opacity), 0, "Opacity");
    expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Sh0), 0, "Sh0");
    if (check_shN) {
        expect_shN_joint_row_zero(*optimizer.get_state(ParamType::ShN), 0, layout_rest, "ShN");
    }

    const auto grad_cpu = means_state->grad.cpu();
    const float* grad_ptr = grad_cpu.ptr<float>();
    // Parent row 0 and new child have zeroed grads; sibling row 1 keeps prior fill.
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(grad_ptr[c], 0.0f);
    }
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(grad_ptr[3 + c], 7.0f);
    }
    const size_t child_offset = initial_size * 3;
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(grad_ptr[child_offset + c], 0.0f);
    }
}

TEST(MRNFStrategyTest, SHDegree0KeepsShNEmptyAndFusedAdamUsableAfterGrowth) {
    auto splat_data = create_mrnf_test_splat_data(10, 0);
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    opt_params.grow_fraction = 1.0f;
    opt_params.grow_until_iter = 10'000;

    strategy.initialize(opt_params);

    ASSERT_TRUE(splat_data.shN().is_valid());
    EXPECT_EQ(splat_data.shN().numel(), 0u);
    auto* shN_state = strategy.get_optimizer().get_state_mutable(ParamType::ShN);
    ASSERT_NE(shN_state, nullptr);
    EXPECT_EQ(shN_state->size, 0u);

    EXPECT_NO_THROW({
        const auto fused = strategy.get_optimizer().prepare_fastgs_fused_adam(457);
        EXPECT_TRUE(fused.means.enabled);
        EXPECT_FALSE(fused.shN.enabled);
    });

    strategy._refine_weight_max = Tensor::zeros({static_cast<size_t>(splat_data.size())}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();

    const auto split_idx = Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    strategy._refine_weight_max.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));
    visibility.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));

    const size_t initial_size = splat_data.size();
    strategy.grow_and_split(1, 0);

    EXPECT_EQ(splat_data.size(), initial_size + 1);
    EXPECT_EQ(splat_data.shN().numel(), 0u);
    EXPECT_EQ(shN_state->size, 0u);
    EXPECT_NO_THROW({
        const auto fused = strategy.get_optimizer().prepare_fastgs_fused_adam(457);
        EXPECT_TRUE(fused.means.enabled);
        EXPECT_FALSE(fused.shN.enabled);
    });
}

TEST(MRNFStrategyTest, ShNReservationTracksMaxDegreeAndMaxCap) {

    constexpr int n_gaussians = 10;
    constexpr size_t max_cap = 70;

    const auto make_params = [] {
        auto opt_params = vanilla_mrnf_params();
        opt_params.iterations = 10'000;
        opt_params.sh_degree_interval = 10'000;
        opt_params.max_cap = static_cast<int>(max_cap);
        return opt_params;
    };

    const auto expect_shN_capacity = [](const SplatData& splat_data,
                                        const AdamOptimizer& optimizer,
                                        const int max_degree) {
        const auto layout_rest = static_cast<uint32_t>(sh_rest_coefficients_for_degree(max_degree));
        // Adam moments always track float4-swizzle cell count (joint packed).
        const size_t expected_moment_logical =
            sh_swizzled_float_count(static_cast<size_t>(n_gaussians), layout_rest);
        const size_t expected_moment_capacity = sh_swizzled_float_count(max_cap, layout_rest);

        ASSERT_TRUE(splat_data.shN().is_valid());
        // Param storage may be q16 (production) or float4-swizzle (if quant forced off).
        if (splat_data.shN_value_quantized()) {
            const size_t expected_u16 =
                lfs::core::sh_value_quant::sh_value_u16_count(
                    static_cast<size_t>(n_gaussians), layout_rest);
            const size_t expected_u16_cap =
                lfs::core::sh_value_quant::sh_value_u16_count(max_cap, layout_rest);
            EXPECT_EQ(splat_data.shN().numel(), expected_u16);
            EXPECT_GE(splat_data.shN().capacity(), expected_u16_cap);
        } else {
            EXPECT_EQ(splat_data.shN().numel(), expected_moment_logical);
            EXPECT_EQ(splat_data.shN().capacity(), expected_moment_capacity);
        }

        const auto* state = optimizer.get_state(ParamType::ShN);
        ASSERT_NE(state, nullptr);
        EXPECT_EQ(state->size, expected_moment_logical);
        EXPECT_EQ(state->capacity, expected_moment_capacity);
        if (layout_rest == 0) {
            EXPECT_FALSE(state->exp_avg.is_valid());
        } else {
            ASSERT_TRUE(state->is_joint());
            ASSERT_TRUE(state->exp_avg.is_valid());
            ASSERT_TRUE(state->joint_bounds.is_valid());
            // Joint packed: 2 bytes/cell for 8-bit SH moments.
            const int bpc = joint_adam::bytes_per_cell(state->joint_bits);
            EXPECT_EQ(bpc, 2);
            EXPECT_EQ(state->exp_avg.numel(), expected_moment_logical * static_cast<size_t>(bpc));
        }
    };

    for (const int sh_degree : {0, 1, 2, 3}) {
        auto splat_data = create_mrnf_test_splat_data(n_gaussians, sh_degree);
        MRNF strategy(splat_data);

        strategy.initialize(make_params());

        expect_shN_capacity(splat_data, strategy.get_optimizer(), sh_degree);
    }

    auto scheduled_splat = create_mrnf_test_splat_data(n_gaussians, 1);
    scheduled_splat.set_active_sh_degree(0);
    MRNF scheduled_strategy(scheduled_splat);

    scheduled_strategy.initialize(make_params());
    expect_shN_capacity(scheduled_splat, scheduled_strategy.get_optimizer(), 1);
    EXPECT_FALSE(scheduled_strategy.get_optimizer().prepare_fastgs_fused_adam(1001).shN.enabled);

    scheduled_splat.increment_sh_degree();
    const auto fused = scheduled_strategy.get_optimizer().prepare_fastgs_fused_adam(1001);
    EXPECT_TRUE(fused.shN.enabled);
    expect_shN_capacity(scheduled_splat, scheduled_strategy.get_optimizer(), 1);
}

// Catches MRNF holding the higher SH coefficients back: its defaults raise the SH degree every step and its optimizer
// steps them from the first iteration, while the other strategies keep the 1,000-iteration warm-up.
TEST(MRNFStrategyTest, ShNTrainsFromTheFirstStep) {
    EXPECT_EQ(param::OptimizationParameters::mrnf_defaults().sh_degree_interval, 1);

    auto splat_data = create_mrnf_test_splat_data(10, 1);
    MRNF strategy(splat_data);
    auto params = vanilla_mrnf_params();
    params.iterations = 10'000;
    strategy.initialize(params);
    EXPECT_FALSE(strategy.get_optimizer().get_config().sh_warmup);
    EXPECT_TRUE(strategy.get_optimizer().prepare_fastgs_fused_adam(1).shN.enabled);

    auto other_splat = create_mrnf_test_splat_data(10, 1);
    auto other_params = param::OptimizationParameters::mcmc_defaults();
    const auto other = create_optimizer(other_splat, other_params);
    EXPECT_TRUE(other->get_config().sh_warmup);
    EXPECT_FALSE(other->prepare_fastgs_fused_adam(1).shN.enabled);
    EXPECT_TRUE(other->prepare_fastgs_fused_adam(1001).shN.enabled);
}

TEST(MRNFStrategyTest, DirectAuxiliaryGrowthPreservesPrefix) {
    constexpr size_t sfm_points = 8;
    constexpr size_t grown_points = sfm_points * 3;

    auto splat_data = create_mrnf_test_splat_data(static_cast<int>(sfm_points));
    MRNF strategy(splat_data);
    auto params = vanilla_mrnf_params();
    params.max_cap = 0;
    strategy.initialize(params);

    // Model the post-SfM state immediately before a reservation boundary:
    // every MRNF auxiliary is a direct-storage tensor with only SfM rows.
    strategy._free_mask = Tensor::zeros_direct(
        {sfm_points}, sfm_points, Device::CUDA, DataType::Bool);
    const auto direct_float = [](const size_t n, const float value) {
        auto tensor = Tensor::zeros_direct({n}, n, Device::CUDA, DataType::Float32);
        tensor.copy_from(Tensor::full({n}, value, Device::CUDA));
        return tensor;
    };
    strategy._refine_weight_max = direct_float(sfm_points, 1.25f);

    EXPECT_TRUE(strategy.get_optimizer().preflight_grow_capacity(grown_points - sfm_points));
    EXPECT_NO_THROW(strategy.ensure_auxiliary_capacity_for_growth(grown_points));

    const auto expect_grown = [grown_points](const Tensor& tensor) {
        EXPECT_EQ(tensor.numel(), grown_points);
        EXPECT_GE(tensor.capacity(), grown_points);
    };
    expect_grown(strategy._free_mask);
    expect_grown(strategy._refine_weight_max);

    const auto expect_prefix = [sfm_points](const Tensor& tensor, const float expected) {
        const auto prefix = tensor.slice(0, 0, sfm_points).cpu();
        const auto* values = prefix.ptr<float>();
        for (size_t i = 0; i < sfm_points; ++i) {
            EXPECT_FLOAT_EQ(values[i], expected);
        }
    };
    expect_prefix(strategy._refine_weight_max, 1.25f);
}

TEST(MRNFStrategyTest, GrowAndSplitUsesIgsPlusSplitRule) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    opt_params.grow_fraction = 1.0f;
    opt_params.grow_until_iter = 10'000;
    strategy.initialize(opt_params);

    strategy._refine_weight_max = Tensor::zeros({static_cast<size_t>(splat_data.size())}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();

    const auto split_idx = Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    strategy._refine_weight_max.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));
    visibility.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));

    const size_t initial_size = splat_data.size();
    strategy.grow_and_split(1, 0);

    ASSERT_EQ(splat_data.size(), initial_size + 1);

    const auto means_cpu = splat_data.means().cpu();
    const auto scales_cpu = splat_data.scaling_raw().cpu();
    const auto opacities_cpu = splat_data.opacity_raw().cpu();

    const float* means_ptr = means_cpu.ptr<float>();
    const float* scales_ptr = scales_cpu.ptr<float>();
    const float* opacities_ptr = opacities_cpu.ptr<float>();

    EXPECT_NEAR(means_ptr[0], 0.5f, 1e-5f);
    EXPECT_NEAR(means_ptr[1], 0.0f, 1e-5f);
    EXPECT_NEAR(means_ptr[2], 0.0f, 1e-5f);

    const size_t child_base = initial_size * 3;
    EXPECT_NEAR(means_ptr[child_base + 0], -0.5f, 1e-5f);
    EXPECT_NEAR(means_ptr[child_base + 1], 0.0f, 1e-5f);
    EXPECT_NEAR(means_ptr[child_base + 2], 0.0f, 1e-5f);

    EXPECT_NEAR(scales_ptr[0], std::log(0.5f), 1e-5f);
    EXPECT_NEAR(scales_ptr[1], std::log(0.85f), 1e-5f);
    EXPECT_NEAR(scales_ptr[2], std::log(0.85f), 1e-5f);

    const size_t child_scale_base = initial_size * 3;
    EXPECT_NEAR(scales_ptr[child_scale_base + 0], std::log(0.5f), 1e-5f);
    EXPECT_NEAR(scales_ptr[child_scale_base + 1], std::log(0.85f), 1e-5f);
    EXPECT_NEAR(scales_ptr[child_scale_base + 2], std::log(0.85f), 1e-5f);

    EXPECT_NEAR(opacities_ptr[0], std::log(0.3f / 0.7f), 1e-5f);
    EXPECT_NEAR(opacities_ptr[initial_size], std::log(0.3f / 0.7f), 1e-5f);
}

TEST(MRNFStrategyTest, StepScalingDoesNotScalePOPSpaSteps) {
    auto params = vanilla_mrnf_params();
    params.grow_until_iter = 15000;
    params.popspa_sparsify_steps = 15000;
    params.steps_scaler = 0.5f;

    params.apply_step_scaling();

    EXPECT_EQ(params.grow_until_iter, 7500u);
    EXPECT_EQ(params.popspa_sparsify_steps, 15000);
    EXPECT_EQ(params.refine_every, 82u);
    EXPECT_EQ(params.stop_refine, 14250u);
}

TEST(MRNFStrategyTest, StopRefineBoundaryRequestsExclusiveMutation) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto params = vanilla_mrnf_params();
    params.start_refine = 10;
    params.refine_every = 100;
    params.stop_refine = 150; // deliberately off the regular refine cadence
    params.max_cap = 32;
    strategy.initialize(params);

    EXPECT_TRUE(strategy.is_refining(100));
    EXPECT_FALSE(strategy.is_refining(149));
    EXPECT_TRUE(strategy.is_refining(150));
    EXPECT_FALSE(strategy.is_refining(151));
}

TEST(MRNFStrategyTest, GrowAndSplitWithoutMaxCapExtendsBookkeepingMasks) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 0;
    opt_params.grow_fraction = 1.0f;
    opt_params.grow_until_iter = 10'000;
    strategy.initialize(opt_params);

    strategy._refine_weight_max = Tensor::zeros({static_cast<size_t>(splat_data.size())}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();

    const auto split_idx = Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    strategy._refine_weight_max.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));
    visibility.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));

    const size_t initial_size = splat_data.size();
    ASSERT_NO_THROW(strategy.grow_and_split(1, 0));

    EXPECT_EQ(splat_data.size(), initial_size + 1);
    ASSERT_TRUE(splat_data.has_deleted_mask());
    EXPECT_EQ(splat_data.deleted().shape()[0], splat_data.size());
    EXPECT_EQ(strategy.free_count(), 0u);
}

TEST(MRNFStrategyTest, DeletedMaskCapacityGrowthPreservesExistingRows) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 0;
    opt_params.grow_fraction = 1.0f;
    opt_params.grow_until_iter = 10'000;
    strategy.initialize(opt_params);

    const size_t initial_size = splat_data.size();
    splat_data.deleted() = Tensor::zeros_direct(
        TensorShape({initial_size}), initial_size, Device::CUDA, DataType::Bool);
    const auto deleted_index =
        Tensor::from_vector(std::vector<int>{3}, TensorShape({1}), Device::CUDA)
            .to(DataType::Int64);
    splat_data.deleted().index_put_(deleted_index, Tensor::ones_bool({1}, Device::CUDA));

    strategy._refine_weight_max = Tensor::zeros({initial_size}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();
    const auto split_index =
        Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA)
            .to(DataType::Int64);
    strategy._refine_weight_max.index_put_(split_index, Tensor::full({1}, 1.0f, Device::CUDA));
    visibility.index_put_(split_index, Tensor::full({1}, 1.0f, Device::CUDA));

    strategy.grow_and_split(1, 0);

    ASSERT_EQ(splat_data.size(), initial_size + 1);
    const auto deleted_cpu = splat_data.deleted().cpu();
    const bool* values = deleted_cpu.ptr<bool>();
    EXPECT_TRUE(values[3]);
    EXPECT_FALSE(values[initial_size]);
}

TEST(MRNFStrategyTest, GrowAndSplitReplacementSkipsZeroWeightCandidates) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    opt_params.grow_fraction = 0.0f;
    opt_params.grow_until_iter = 0;
    strategy.initialize(opt_params);

    const auto free_indices = Tensor::from_vector(std::vector<int>{8, 9}, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    strategy.mark_as_free(free_indices);
    auto true_vals = Tensor::ones_bool({2}, Device::CUDA);
    strategy._splat_data->deleted().index_put_(free_indices, true_vals);

    // Refills are drawn by NEED: every row has error, only row 0 was seen.
    strategy._refine_weight_max = Tensor::ones({static_cast<size_t>(splat_data.size())}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();

    const auto visible_parent = Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    visibility.index_put_(visible_parent, Tensor::full({1}, 1.0f, Device::CUDA));

    const size_t initial_size = splat_data.size();
    strategy.grow_and_split(10'001, 2);

    EXPECT_EQ(splat_data.size(), initial_size);
    EXPECT_EQ(strategy.free_count(), 1u);
    EXPECT_EQ(strategy.active_count(), initial_size - 1);
}

TEST(MRNFStrategyTest, GrowAndSplitReusesFreeSlotsBeforeAppending) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    opt_params.grow_fraction = 1.0f;
    opt_params.grow_until_iter = 10'000;
    strategy.initialize(opt_params);
    std::vector<TemporalMotion> initial(splat_data.size());
    initial[0].center_seconds = 0.75;
    strategy.initialize_temporal_motion(initial);
    auto& motion = *strategy.temporal_motion();
    const auto* parameters = motion.sample(0).motion.ptr<std::int32_t>();
    motion.for_each_row_tensor([&](Tensor& rows) {
        if (rows.ptr<std::int32_t>() != parameters)
            rows.slice(0, 0, 1).fill_(7);
    });

    const auto free_indices = Tensor::from_vector(std::vector<int>{8, 9}, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    strategy.mark_as_free(free_indices);
    auto true_vals = Tensor::ones_bool({2}, Device::CUDA);
    strategy._splat_data->deleted().index_put_(free_indices, true_vals);

    strategy._refine_weight_max = Tensor::zeros({static_cast<size_t>(splat_data.size())}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();

    const auto split_idx = Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    strategy._refine_weight_max.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));
    visibility.index_put_(split_idx, Tensor::full({1}, 1.0f, Device::CUDA));

    const size_t initial_size = splat_data.size();
    strategy.grow_and_split(1, 0);

    EXPECT_EQ(splat_data.size(), initial_size);
    EXPECT_EQ(strategy.active_count(), initial_size - 1);
    EXPECT_EQ(strategy.free_count(), 1u);
    const auto host_motion = motion.sample(0).motion.cpu();
    TemporalMotion parent;
    std::memcpy(&parent, host_motion.ptr<std::int32_t>(), sizeof(parent));
    EXPECT_EQ(parent.center_seconds, initial[0].center_seconds);
    motion.for_each_row_tensor([&](Tensor& rows) {
        if (rows.ptr<std::int32_t>() != parameters)
            EXPECT_EQ(rows.slice(0, 0, 1).count_nonzero(), 0u);
    });
}

TEST(MRNFStrategyTest, TemporalMotionFollowsReusedAppendedAndCompactedRows) {
    auto splats = create_mrnf_test_splat_data();
    MRNF strategy(splats);
    auto params = vanilla_mrnf_params();
    params.max_cap = 32;
    strategy.initialize(params);

    const auto initial_size = static_cast<size_t>(splats.size());
    ASSERT_GE(initial_size, 3u);
    std::vector<lfs::training::TemporalMotion> initial(initial_size);
    for (size_t row = 0; row < initial.size(); ++row)
        initial[row].center_seconds = static_cast<double>(row + 1);
    strategy.initialize_temporal_motion(initial);

    const auto rows = [](std::vector<int> indices) {
        const auto count = indices.size();
        return Tensor::from_vector(indices, TensorShape({count}), Device::CUDA).to(DataType::Int64);
    };
    auto* motion_state = strategy.temporal_motion();
    strategy.soft_delete_rows(rows({2}));
    const auto motion_data = motion_state->sample(0).motion.ptr<std::int32_t>();
    motion_state->for_each_row_tensor([&](Tensor& buffer) {
        if (buffer.ptr<std::int32_t>() != motion_data) {
            for (size_t row = 0; row < initial_size; ++row)
                buffer.slice(0, row, row + 1).fill_(static_cast<float>(row + 1));
        }
    });

    const auto [reused, appended] = strategy.split_parents_into_children(rows({0, 1}), 2, false);
    ASSERT_EQ(reused, 1u);
    ASSERT_EQ(appended, 1u);

    const auto verify_motion = [&](const std::vector<double>& expected) {
        const auto motion = strategy.temporal_motion()->sample(0).motion.cpu();
        ASSERT_EQ(motion.size(0), expected.size());
        ASSERT_EQ(motion.size(0), static_cast<size_t>(splats.size()));
        const auto* values = motion.ptr<std::int32_t>();
        for (size_t row = 0; row < expected.size(); ++row) {
            lfs::training::TemporalMotion value;
            std::memcpy(&value, values + row * motion.size(1), sizeof(value));
            EXPECT_EQ(value.center_seconds, expected[row]) << row;
        }
    };

    std::vector<double> expected;
    for (const auto& row : initial)
        expected.push_back(row.center_seconds);
    expected[2] = expected[0];
    expected.push_back(expected[1]);
    verify_motion(expected);

    const auto verify_optimizer_rows = [&](const std::vector<int>& expected_rows) {
        const auto* motion_data = motion_state->sample(0).motion.ptr<std::int32_t>();
        motion_state->for_each_row_tensor([&](Tensor& buffer) {
            if (buffer.ptr<std::int32_t>() == motion_data)
                return;
            const auto host = buffer.cpu();
            ASSERT_EQ(host.size(0), expected_rows.size());
            for (size_t row = 0; row < expected_rows.size(); ++row)
                EXPECT_EQ(host.ptr<std::int32_t>()[row * host.size(1)], expected_rows[row]) << row;
        });
    };
    std::vector<int> optimizer_rows;
    for (size_t row = 0; row < initial_size; ++row)
        optimizer_rows.push_back(static_cast<int>(row + 1));
    optimizer_rows[2] = 0;
    optimizer_rows.push_back(0);
    verify_optimizer_rows(optimizer_rows);

    auto prune = Tensor::zeros_bool({initial_size + 1}, Device::CUDA);
    prune.index_put_(rows({0}), Tensor::ones_bool({1}, Device::CUDA));
    strategy.remove_gaussians(prune);
    expected.erase(expected.begin());
    verify_motion(expected);
    optimizer_rows.erase(optimizer_rows.begin());
    verify_optimizer_rows(optimizer_rows);
}

TEST(MRNFStrategyTest, FreeSlotCountIsExactPastFloat32Precision) {
    constexpr size_t b = size_t{1} << 24;
    const auto all_free = Tensor::ones_bool({b + 3}, Device::CUDA);
    auto splats = create_mrnf_test_splat_data(1);
    const auto one_mean = splats.means();
    MRNF mrnf(splats);
    ImprovedGSPlus igs(splats);
    mrnf._free_mask = all_free;
    igs._free_mask = all_free;
    for (const size_t rows : {b + 1, b + 3}) {
        SCOPED_TRACE(rows);
        // A broadcast view supplies the logical row count without allocating a large model.
        splats.means() = one_mean.expand(TensorShape{rows, 3});
        EXPECT_EQ(mrnf.free_count(), rows);
        EXPECT_EQ(mrnf.active_count(), 0u);
        EXPECT_EQ(igs.free_count(), rows);
        EXPECT_EQ(igs.active_count(), 0u);
    }
}

// A refine that runs out of VRAM at any allocation must be undone to the rows
// it started from, and the next refine must grow that model cleanly.
TEST(MRNFStrategyTest, RefineOutOfVramIsUndoneToTheRowsItStartedFrom) {
    auto& pressure = lfs::core::MemoryPressureCoordinator::instance();
    const auto prepare = [](MRNF& strategy, SplatData& splat) {
        strategy.ensure_densification_info_shape();
        strategy._refine_weight_max = Tensor::full({static_cast<size_t>(splat.size())}, 1.0f, Device::CUDA);
        auto visibility = strategy.visibility_accumulator();
        visibility.fill_(1.0f);
    };
    const auto expect_whole = [](MRNF& strategy, SplatData& splat) {
        const size_t n = splat.size();
        for (const auto* rows : {&splat.sh0(), &splat.scaling_raw(), &splat.rotation_raw(), &splat.opacity_raw()})
            EXPECT_EQ(rows->size(0), n);
        EXPECT_TRUE(!splat.has_deleted_mask() || splat.deleted_mask_matches_size());
        // The free mask spans the reserved capacity, not just the live rows.
        EXPECT_GE(strategy._free_mask.numel(), n);
        if (auto* motion = strategy.temporal_motion())
            motion->for_each_row_tensor([&](Tensor& rows) { EXPECT_EQ(rows.size(0), n); });
        for (const auto type : {ParamType::Means, ParamType::Sh0, ParamType::Scaling, ParamType::Rotation,
                                ParamType::Opacity}) {
            const auto* state = strategy.get_optimizer().get_state(type);
            ASSERT_NE(state, nullptr);
            EXPECT_EQ(state->size, n) << static_cast<int>(type);
        }
    };

    for (const bool temporal : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "temporal: " << temporal);
        bool completed = false;
        int undone = 0;
        for (int allowed = 0; !completed && allowed < 256; ++allowed) {
            SCOPED_TRACE(::testing::Message() << "allocations allowed: " << allowed);
            auto splat = create_mrnf_test_splat_data(300);
            MRNF strategy(splat);
            auto params = vanilla_mrnf_params();
            params.iterations = 10'000;
            params.sh_degree_interval = 10'000;
            params.max_cap = 1000;
            params.grow_fraction = 1.0f;
            params.grow_until_iter = 10'000;
            strategy.initialize(params);
            if (temporal) {
                const std::vector<lfs::training::TemporalMotion> initial_motion(splat.size());
                strategy.initialize_temporal_motion(initial_motion);
            }
            prepare(strategy, splat);
            const size_t before = splat.size();
            const auto shN_before = splat.shN().numel();
            const RefineRowSnapshot rows_before(
                splat, strategy.get_optimizer(),
                [&](const std::function<void(Tensor&)>& visit) { strategy.for_each_gaussian_row(visit); });

            int calls = 0;
            pressure.set_allocation_probe([&](const lfs::core::MemoryDomain domain, size_t) {
                return domain == lfs::core::MemoryDomain::CudaDevice && ++calls > allowed;
            });
            bool failed = false;
            try {
                strategy.grow_and_split(1, 0);
            } catch (const lfs::core::MemoryAllocationError&) {
                failed = true;
            }
            pressure.set_allocation_probe(nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            if (failed) {
                ++undone;
                ASSERT_TRUE(rows_before.restore());
                EXPECT_EQ(splat.size(), before);
                EXPECT_EQ(splat.shN().numel(), shN_before);
            } else {
                completed = true;
                EXPECT_GT(splat.size(), before);
            }
            expect_whole(strategy, splat);

            const size_t grown_from = splat.size();
            prepare(strategy, splat);
            ASSERT_NO_THROW(strategy.grow_and_split(2, 0));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_GT(splat.size(), grown_from);
            expect_whole(strategy, splat);
        }
        EXPECT_TRUE(completed);
        EXPECT_GT(undone, 0);
    }
}

TEST(MRNFStrategyTest, SerializeRoundTripPreservesFreeMask) {

    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);

    const auto free_indices = Tensor::from_vector(std::vector<int>{1, 3}, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    strategy.mark_as_free(free_indices);
    auto true_vals = Tensor::ones_bool({2}, Device::CUDA);
    strategy._splat_data->deleted().index_put_(free_indices, true_vals);

    std::stringstream ss;
    strategy.serialize(ss);

    auto splat_data_copy = create_mrnf_test_splat_data();
    MRNF restored(splat_data_copy);
    restored.initialize(opt_params);
    restored.deserialize(ss);

    const auto free_mask_cpu = restored._free_mask.cpu();
    const bool* free_mask_ptr = free_mask_cpu.ptr<bool>();

    EXPECT_TRUE(free_mask_ptr[1]);
    EXPECT_TRUE(free_mask_ptr[3]);
    EXPECT_FALSE(free_mask_ptr[0]);
    EXPECT_EQ(restored.free_count(), 2u);
}

TEST(MRNFStrategyTest, SerializeRoundTripPreservesLrScheduleState) {

    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);

    strategy._mean_lr_unscaled = 1.5e-6;
    strategy._scale_lr_current = 2.5e-4;
    strategy.refresh_decay_schedule_from_current_state();

    std::stringstream ss;
    strategy.serialize(ss);

    auto splat_data_copy = create_mrnf_test_splat_data();
    MRNF restored(splat_data_copy);
    restored.initialize(opt_params);
    restored.deserialize(ss);

    EXPECT_DOUBLE_EQ(restored._mean_lr_unscaled, strategy._mean_lr_unscaled);
    EXPECT_DOUBLE_EQ(restored._scale_lr_current, strategy._scale_lr_current);
    EXPECT_NEAR(restored.get_optimizer().get_param_lr(ParamType::Scaling), strategy._scale_lr_current, 1e-12);
    EXPECT_NEAR(restored.get_optimizer().get_param_lr(ParamType::Means),
                strategy._mean_lr_unscaled * restored._bounds.median_size,
                1e-12);
}

TEST(MRNFStrategyTest, DeserializeResizesTransientBuffersToLoadedModel) {

    auto splat_data = create_mrnf_test_splat_data(12);
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);
    strategy.ensure_densification_info_shape();
    splat_data._densification_info.slice(0, 2, 4).fill_(5.0f);

    std::stringstream ss;
    splat_data.serialize(ss);
    strategy.serialize(ss);
    ss.seekg(0);

    auto smaller_splat_data = create_mrnf_test_splat_data(5);
    MRNF restored(smaller_splat_data);
    restored.initialize(opt_params);
    smaller_splat_data.deserialize(ss);
    restored.deserialize(ss);

    EXPECT_EQ(restored._refine_weight_max.numel(), 12u);
    EXPECT_EQ(restored.visibility_accumulator().numel(), 12u);
    EXPECT_EQ(restored.visibility_accumulator().count_nonzero(), 0u);
    ASSERT_TRUE(restored.get_model()._densification_info.is_valid());
    EXPECT_EQ(restored.get_model()._densification_info.shape()[1], 12u);
    EXPECT_EQ(restored.get_model()._densification_info.slice(0, 2, 4).count_nonzero(), 0u);
    EXPECT_FALSE(restored._edge_precompute_valid);
}

TEST(MRNFStrategyTest, SetOptimizationParamsRecomputesDecayFromCurrentState) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);

    auto* means_state = strategy.get_optimizer().get_state_mutable(ParamType::Means);
    auto* scaling_state = strategy.get_optimizer().get_state_mutable(ParamType::Scaling);
    ASSERT_NE(means_state, nullptr);
    ASSERT_NE(scaling_state, nullptr);
    means_state->step_count = 1200;
    scaling_state->step_count = 1200;

    strategy._mean_lr_unscaled = 2.0e-6;
    strategy._scale_lr_current = 4.0e-4;
    strategy._exchange_importance_sum = Tensor::ones({splat_data.size()}, Device::CUDA);
    strategy._exchange_birth = Tensor::zeros({splat_data.size()}, Device::CUDA);
    strategy._exchange_windows = 3;

    auto resumed_params = opt_params;
    resumed_params.iterations = 3000;
    resumed_params.means_lr_end = 1.0e-7f;
    resumed_params.scaling_lr_end = 1.0e-4f;
    resumed_params.gut = !opt_params.gut;

    strategy.set_optimization_params(resumed_params);

    const double expected_mean_gamma =
        std::pow(resumed_params.means_lr_end / strategy._mean_lr_unscaled,
                 1.0 / static_cast<double>(resumed_params.iterations - means_state->step_count));
    const double expected_scale_gamma =
        std::pow(resumed_params.scaling_lr_end / strategy._scale_lr_current,
                 1.0 / static_cast<double>(resumed_params.iterations - scaling_state->step_count));

    EXPECT_NEAR(strategy._mean_lr_gamma, expected_mean_gamma, 1e-12);
    EXPECT_NEAR(strategy._scale_lr_gamma, expected_scale_gamma, 1e-12);
    EXPECT_NEAR(strategy.get_optimizer().get_param_lr(ParamType::Scaling), strategy._scale_lr_current, 1e-12);
    EXPECT_FALSE(strategy._exchange_importance_sum.is_valid());
    EXPECT_FALSE(strategy._exchange_birth.is_valid());
    EXPECT_EQ(strategy._exchange_windows, 0);
}

namespace {
    std::shared_ptr<Camera> make_hull_camera(float x, float y, float z, int uid) {
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {-x, -y, -z};
        auto R = Tensor::from_vector(R_data, TensorShape({3, 3}), Device::CPU).cuda();
        auto T = Tensor::from_vector(T_data, TensorShape({3}), Device::CPU).cuda();
        return std::make_shared<Camera>(
            R, T, 100.f, 100.f, 4.f, 4.f, Tensor(), Tensor(),
            CameraModelType::PINHOLE, "hull", "", std::filesystem::path{}, 8, 8, uid);
    }

    std::shared_ptr<CameraDataset> make_hull_dataset() {
        std::vector<std::shared_ptr<Camera>> cams;
        cams.push_back(make_hull_camera(-1.0f, 0.0f, 0.0f, 0));
        cams.push_back(make_hull_camera(1.0f, 0.0f, 0.0f, 1));
        DatasetConfig cfg;
        cfg.test_every = 1000;
        return std::make_shared<CameraDataset>(std::move(cams), cfg, CameraDataset::Split::ALL);
    }

    void place_deep_far_probe(SplatData& splat_data) {
        std::vector<float> means(8 * 3, 0.0f);
        for (int i = 0; i < 8; ++i) {
            means[i * 3 + 0] = static_cast<float>(i);
        }
        means[7 * 3 + 0] = 8.5f;
        auto fixed = Tensor::from_vector(means, TensorShape({8, 3}), Device::CUDA);
        splat_data.means().copy_(fixed);
    }

    void install_test_camera_hull(MRNF& strategy) {
        strategy.set_training_dataset(make_hull_dataset());
    }
} // namespace

TEST(MRNFStrategyTest, ApplyDecaySkipsFrozenRows) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);

    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 1'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);
    splat_data.set_frozen_ranges({SplatData::FrozenRange{.start = 0, .count = 1}});

    const auto opac_orig = splat_data.opacity_raw().clone();
    const auto scale_orig = splat_data.scaling_raw().clone();

    const auto expected_raw = [](const float raw, const float decay, const float train_t) {
        const float opac = 1.0f / (1.0f + std::exp(-raw));
        float next = opac - decay * (1.0f - train_t);
        next = std::min(std::max(next, 1e-12f), std::nextafter(1.0f, 0.0f));
        return std::log(next / (1.0f - next));
    };
    const auto expected_log_s = [](const float log_s, const float decay, const float train_t) {
        const float scale = std::exp(log_s) * (1.0f - decay * (1.0f - train_t));
        return std::log(std::max(scale, 1e-12f));
    };

    strategy.apply_decay(500);
    const auto opac = splat_data.opacity_raw().cpu();
    const auto scales = splat_data.scaling_raw().cpu();
    const float* o = opac.ptr<float>();
    const float* s = scales.ptr<float>();
    const float* o0 = opac_orig.cpu().ptr<float>();
    const float* s0 = scale_orig.cpu().ptr<float>();
    EXPECT_NEAR(o[0], o0[0], 1e-6f);
    EXPECT_NEAR(s[0], s0[0], 1e-6f);
    for (size_t i = 1; i < splat_data.size(); ++i) {
        EXPECT_NEAR(o[i], expected_raw(o0[i], opt_params.opacity_decay, 0.5f), 1e-5f) << i;
        EXPECT_NEAR(s[i * 3], expected_log_s(s0[i * 3], opt_params.scale_decay, 0.5f), 1e-5f) << i;
    }
}

TEST(MRNFStrategyTest, DecayProtectsThinDistantSurfacesAndStandaloneNoiseClampsDescent) {
    using namespace lfs::core;
    // Row 0: thin multi-level terrain surface below local h_cut (-3.01 < -3.00), rendered_count=0,
    //        strong positive multiview support (pos_obs=8, signed_ratio=+1.0), 30x med, smin/smax=0.01, op=0.99
    //        -> MUST retain 0.99 opacity (zero burial erosion, zero oversized-cloud decay).
    // Row 1: out-of-view oversized volumetric blob (window_vis=0, rendered_count=0, op=0.99)
    //        -> MUST remain untouched at 0.99 AND keep NEED growth in absent windows.
    // Row 2: actively contributing occluded oversized volumetric marshmallow (20x med, smin/smax=0.5,
    //        close to camera so sigma_min_px_lb = 500 * 0.5 / 5 = 50 px >> 1.5 px, window_vis=5.0,
    //        renders=40, true blend_peak=0.10 -> reach=0.10, even with covered_factor=1.0 from opp_err > views)
    //        -> takes plain 1x base opacity decay (0.97, NOT 4x!) + 14% scale tightening + zero NEED.
    // Row 3: unobstructed distant mip-attenuated sphere (D=500m, f=500, s=0.2m = 20x med=0.01 -> scaled
    //        here to D=2500m, s=1.0m=20x med=0.05 -> identical sigma_min_px_lb=0.20 px, blend_peak=0.282857,
    //        renders=40, window_vis=1.0, 2 positive observers)
    //        -> MUST remain completely untouched (zero decay, zero scale shrink, full cubic NEED).
    // Row 4: close volumetric blob (sigma_min_px_lb=50 px, blend_peak=0.20) with strong 8-observer positive
    //        consensus -> MUST remain protected (zero cloud decay, zero scale shrink, full NEED).
    const float med = 0.05f;
    const float covered_floor = std::log(6.0f * med);
    const float op99 = std::log(0.99f / 0.01f);
    auto raw_op = Tensor::from_vector({op99, op99, op99, op99, op99}, {5}, Device::CUDA);
    auto log_sc = Tensor::from_vector(
        {std::log(30.f * med), std::log(30.f * med), std::log(0.30f * med),
         std::log(20.f * med), std::log(15.f * med), std::log(10.f * med),
         std::log(20.f * med), std::log(15.f * med), std::log(10.f * med),
         std::log(20.f * med), std::log(20.f * med), std::log(20.f * med),
         std::log(20.f * med), std::log(15.f * med), std::log(10.f * med)},
        {5, 3}, Device::CUDA);
    auto rc = Tensor::from_vector({0.0f, 0.0f, 5.0f, 5.0f, 5.0f}, {5}, Device::CUDA);
    auto cf = Tensor::from_vector({0.05f, 0.05f, 1.0f, 0.0f, 0.0f}, {5}, Device::CUDA);
    auto bpeak = Tensor::from_vector({0.05f, 0.05f, 0.10f, 0.282857f, 0.20f}, {5}, Device::CUDA);
    auto rends = Tensor::from_vector({40.0f, 40.0f, 40.0f, 40.0f, 40.0f}, {5}, Device::CUDA);
    auto wvis = Tensor::from_vector({0.0f, 0.0f, 5.0f, 1.0f, 5.0f}, {5}, Device::CUDA);
    auto env_grid = Tensor::full({16}, -3.0f, Device::CUDA); // h_cut = -3 -> Y_max = +3.0m (up = -Y)
    mrnf_strategy::SupportEnvelopeParams env{};
    env.grid = env_grid.ptr<float>();
    env.nx = 4;
    env.ny = 4;
    env.n_y = -1.0f;
    env.e1_x = 1.0f;
    env.e2_z = 1.0f;
    env.u0 = -2.0f;
    env.v0 = -2.0f;
    env.inv_cell = 1.0f;
    env.floor_h = -3.0f;
    env.floor_margin = 5.0f;
    auto decay_means = Tensor::from_vector(
        {0.0f, 3.01f, 0.0f,
         0.0f, -5.0f, 0.0f,
         0.0f, -5.0f, 0.0f,
         0.0f, -2500.0f, 0.0f,
         0.0f, -5.0f, 0.0f},
        {5, 3}, Device::CUDA);
    // Row 0 & Row 4: strong 8-observer positive consensus. Row 3: 2 equal positive EMA observers (n_eff=1.9965).
    std::vector<float> se_h(5 * signed_evidence::kStateStride, 0.0f);
    for (const size_t r : {size_t{0}, size_t{4}}) {
        se_h[r * signed_evidence::kStateStride + 0] = 4.0f;
        se_h[r * signed_evidence::kStateStride + 1] = 4.0f;
        se_h[r * signed_evidence::kStateStride + 2] = 2.0f;
        se_h[r * signed_evidence::kStateStride + 4] = std::bit_cast<float>(0x3f800000u | 0xffu);
    }
    signed_evidence::observe_opacity_gradient(&se_h[3 * signed_evidence::kStateStride], -1.0f, 0);
    signed_evidence::observe_opacity_gradient(&se_h[3 * signed_evidence::kStateStride], -1.0f, 1);
    auto se_t = Tensor::from_vector(se_h, {5, static_cast<size_t>(signed_evidence::kStateStride)}, Device::CUDA);

    mrnf_strategy::OccludedCloudFilterParams cloud{};
    cloud.blend_peak = bpeak.ptr<float>();
    cloud.renders = rends.ptr<float>();
    cloud.window_vis = wvis.ptr<float>();
    cloud.window_vis_size = 5;
    cloud.cam_centroid_x = 0.0f;
    cloud.cam_centroid_y = 0.0f;
    cloud.cam_centroid_z = 0.0f;
    cloud.cam_max_radius = 0.0f;
    cloud.min_focal_px = 500.0f;

    mrnf_strategy::launch_mrnf_decay(
        raw_op.ptr<float>(), log_sc.ptr<float>(), nullptr, 0,
        /*opacity_decay=*/0.02f, /*scale_decay=*/0.02f, /*train_t=*/0.0f, /*N=*/5, nullptr,
        rc.ptr<float>(), cf.ptr<float>(),
        /*opaque_preserving=*/true, /*scale_decay_rendered_only=*/false, 0.0f,
        nullptr, 0, -1.0f, decay_means.ptr<float>(), nullptr, se_t.ptr<float>(), nullptr, &env, covered_floor,
        &cloud);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto op_after = raw_op.cpu().to_vector();
    const auto sc_after = log_sc.cpu().to_vector();
    const auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    // Row 0 (unseen positively supported surface below local h_cut): completely untouched!
    EXPECT_NEAR(op_after[0], op99, 1e-6f);
    // Row 1 (out-of-view volumetric blob): untouched at 0.99!
    EXPECT_NEAR(op_after[1], op99, 1e-6f);
    // Row 2 (actively occluded close volumetric marshmallow): plain 1x base opacity decay (0.97) + 14% scale shrink!
    EXPECT_NEAR(sig(op_after[2]), 0.97f, 1e-3f);
    EXPECT_NEAR(std::exp(sc_after[6]), 20.f * med * 0.86f, 1e-3f);
    // Row 3 (unobstructed distant mip-attenuated sphere): completely untouched!
    EXPECT_NEAR(op_after[3], op99, 1e-6f);
    EXPECT_NEAR(std::exp(sc_after[9]), 20.f * med, 1e-5f);
    // Row 4 (strongly positive-supported volumetric splat): completely untouched!
    EXPECT_NEAR(op_after[4], op99, 1e-6f);
    EXPECT_NEAR(std::exp(sc_after[12]), 20.f * med, 1e-5f);

    // Growth NEED folding must zero ONLY actively occluded non-positive close marshmallows while
    // preserving absent-window splats (Row 1), distant mip-attenuated geometry (Row 3), and positive surfaces (Row 0, 4).
    auto need_err = Tensor::from_vector({2.0f, 2.0f, 2.0f, 2.0f, 2.0f}, {5}, Device::CUDA);
    mrnf_strategy::SubsurfaceBurialGrowthArgs burial{};
    burial.env = env;
    burial.means = decay_means.ptr<float>();
    burial.log_scales = log_sc.ptr<float>();
    burial.raw_opacities = raw_op.ptr<float>();
    burial.signed_evidence = se_t.ptr<float>();
    burial.cloud_filter = cloud;
    burial.giant_log_size_floor = covered_floor;
    mrnf_strategy::launch_fold_need(need_err.ptr<float>(), 1.0f, 10.0f, 3.0f, 5, nullptr, &burial);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto need_after = need_err.cpu().to_vector();
    EXPECT_NEAR(need_after[0], 8.0f, 1e-4f) << "positively supported multi-level thin surface must keep growth";
    EXPECT_NEAR(need_after[1], 8.0f, 1e-4f) << "absent-window splat (window_vis=0) must NOT lose historical NEED";
    EXPECT_EQ(need_after[2], 0.0f) << "actively occluded oversized volumetric marshmallow must not breed";
    EXPECT_NEAR(need_after[3], 8.0f, 1e-4f) << "unobstructed distant mip-attenuated sphere must keep full NEED";
    EXPECT_NEAR(need_after[4], 8.0f, 1e-4f) << "positively supported splat must keep full NEED";

    // Distorted fisheye magnification regression (k1 = -0.14 at theta = 1.50 -> dr/dtheta = 0.055):
    // refresh_camera_hull() MUST account for exact lens Jacobian min singular value (<= 55 px at f=1000)
    // so an unobstructed distant 0.8 m sphere at 500 m (actual radial sigma = 0.088 px, reach = 0.263)
    // is NEVER misclassified as an occluded cloud.
    {
        auto dist_splats = create_mrnf_test_splat_data(4);
        MRNF dist_strat(dist_splats);
        auto dist_params = vanilla_mrnf_params();
        dist_params.iterations = 1000;
        dist_params.max_cap = 32;
        std::vector<std::shared_ptr<Camera>> dcams;
        const auto k1_t = Tensor::from_vector(std::vector<float>{-0.14f, 0.f, 0.f, 0.f}, {4}, Device::CPU);
        for (int k = 0; k < 2; ++k) {
            auto R = Tensor::from_vector(
                std::vector<float>{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
            auto T = Tensor::from_vector(std::vector<float>{-static_cast<float>(k), 0.f, 0.f}, {3}, Device::CUDA);
            dcams.push_back(std::make_shared<Camera>(
                R, T, 1000.f, 1000.f, 1500.f, 1500.f, k1_t, Tensor(),
                CameraModelType::FISHEYE, "fish_" + std::to_string(k) + ".png", "",
                std::filesystem::path{}, 3000, 3000, k, 1));
        }
        auto dataset = std::make_shared<CameraDataset>(dcams, lfs::training::DatasetConfig{});
        dist_strat._views = dataset;
        dist_strat.initialize(dist_params);
        dist_strat.refresh_camera_hull();
        // At f=1000, k1=-0.14, theta=1.50 (on-sensor since r(1.50) = 1.0275 -> 1027.5 px < 1500 px),
        // min Jacobian singular value is <= 55 px -> scaled min focal MUST be <= 55 px.
        EXPECT_GT(dist_strat._min_cam_focal, 0.0f);
        EXPECT_LE(dist_strat._min_cam_focal, 56.0f);
        // Verify the 500 m sphere (s=0.8 m, med=0.04 m, op=0.99, reach=0.263) stays 100% untouched!
        auto d_op = Tensor::from_vector({op99}, {1}, Device::CUDA);
        auto d_sc = Tensor::from_vector({std::log(0.8f), std::log(0.8f), std::log(0.8f)}, {1, 3}, Device::CUDA);
        auto d_m = Tensor::from_vector({0.f, 0.f, 500.f}, {1, 3}, Device::CUDA);
        auto d_bp = Tensor::from_vector({0.260658f}, {1}, Device::CUDA);
        auto d_ren = Tensor::from_vector({40.0f}, {1}, Device::CUDA);
        auto d_vis = Tensor::from_vector({1.0f}, {1}, Device::CUDA);
        auto d_cf = Tensor::from_vector({0.0f}, {1}, Device::CUDA);
        mrnf_strategy::OccludedCloudFilterParams d_cloud{};
        d_cloud.blend_peak = d_bp.ptr<float>();
        d_cloud.renders = d_ren.ptr<float>();
        d_cloud.window_vis = d_vis.ptr<float>();
        d_cloud.window_vis_size = 1;
        d_cloud.cam_centroid_x = 0.5f;
        d_cloud.cam_max_radius = 3.1f;
        d_cloud.min_focal_px = dist_strat._min_cam_focal;
        mrnf_strategy::launch_mrnf_decay(
            d_op.ptr<float>(), d_sc.ptr<float>(), nullptr, 0,
            0.02f, 0.02f, 0.0f, 1, nullptr, nullptr, d_cf.ptr<float>(),
            true, false, 0.0f, nullptr, 0, -1.0f, d_m.ptr<float>(), nullptr, nullptr, nullptr,
            nullptr, std::log(6.0f * 0.04f), &d_cloud);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(d_op.cpu().to_vector()[0], op99, 1e-6f);
        EXPECT_NEAR(std::exp(d_sc.cpu().to_vector()[0]), 0.8f, 1e-5f);
    }

    // Standalone noise injection must clamp downward steps against the ground support envelope.
    constexpr size_t kN = 64;
    std::vector<float> means_h(kN * 3, 0.0f);
    for (size_t i = 0; i < kN; ++i)
        means_h[i * 3 + 1] = 2.99f; // right above Y = +3.0m floor cutoff
    auto means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
    auto low_op = Tensor::full({kN}, -10.0f, Device::CUDA);
    auto vis = Tensor::ones({kN}, Device::CUDA);
    mrnf_strategy::launch_mrnf_noise_injection(
        means.ptr<float>(), low_op.ptr<float>(), vis.ptr<float>(), nullptr, 0,
        /*lr_mean=*/1.0f, /*noise_weight=*/10.0f, /*median_scale=*/2.0f, kN, 42u, nullptr, &env);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto means_after = means.cpu().to_vector();
    for (size_t i = 0; i < kN; ++i) {
        EXPECT_LE(means_after[i * 3 + 1], 3.0001f) << "standalone noise plunged below support envelope at row " << i;
    }
}

TEST(MRNFStrategyTest, DensificationInfoShapeIsFourRows) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 1'000;
    opt_params.max_cap = 32;
    strategy.initialize(opt_params);
    strategy.ensure_densification_info_shape();
    ASSERT_TRUE(splat_data._densification_info.is_valid());
    EXPECT_EQ(splat_data._densification_info.shape()[0], 4u);
    EXPECT_EQ(splat_data._densification_info.shape()[1], splat_data.size());
}

TEST(MRNFStrategyTest, LateLrAnnealDecaysOpacityAndColorAfterGrowth) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 200;
    opt_params.grow_until_iter = 100;
    opt_params.late_lr_anneal = 0.25f;
    strategy.initialize(opt_params);

    auto& optimizer = *strategy._optimizer;
    const double scaling = optimizer.get_param_lr(ParamType::Scaling);
    const double rotation = optimizer.get_param_lr(ParamType::Rotation);
    const double opacity = optimizer.get_param_lr(ParamType::Opacity);
    const double sh0 = optimizer.get_param_lr(ParamType::Sh0);
    const double shn = optimizer.get_param_lr(ParamType::ShN);

    strategy.apply_late_lr_anneal(99);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::Scaling), scaling);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::Rotation), rotation);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::Opacity), opacity);

    // Cosine midpoint: 0.25 + (1 - 0.25) * 0.5 * (1 + cos(pi * 0.5)) = 0.625.
    strategy.apply_late_lr_anneal(150);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Scaling), scaling * 0.625, scaling * 1e-12);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Rotation), rotation * 0.625, rotation * 1e-12);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Opacity), opacity * 0.625, opacity * 1e-12);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Sh0), sh0 * 0.625, sh0 * 1e-12);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::ShN), shn * 0.625, shn * 1e-12);

    strategy.apply_late_lr_anneal(200);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Scaling), scaling * 0.25, scaling * 1e-12);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Rotation), rotation * 0.25, rotation * 1e-12);
    EXPECT_NEAR(optimizer.get_param_lr(ParamType::Opacity), opacity * 0.25, opacity * 1e-12);

    opt_params.late_lr_anneal = 1.0f;
    strategy.set_optimization_params(opt_params);
    strategy.apply_late_lr_anneal(150);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::Scaling), scaling);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::Rotation), rotation);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::Opacity), opacity);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::Sh0), sh0);
    EXPECT_EQ(optimizer.get_param_lr(ParamType::ShN), shn);
}

TEST(MRNFStrategyTest, ZeroVisibilityProducesNoGrowth) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 32;
    opt_params.grow_fraction = 1.0f;
    opt_params.grow_until_iter = 10'000;
    strategy.initialize(opt_params);

    const size_t n = splat_data.size();
    const size_t active = strategy.active_count();
    strategy._refine_weight_max = Tensor::ones({n}, Device::CUDA);
    strategy.visibility_accumulator().zero_();
    strategy.grow_and_split(100, 0);
    EXPECT_EQ(strategy.active_count(), active);

    strategy._refine_weight_max = Tensor::ones({n}, Device::CUDA);
    strategy.visibility_accumulator().fill_(1.0f);
    strategy.grow_and_split(100, 0);
    EXPECT_GT(strategy.active_count(), active);
}

namespace {
    param::OptimizationParameters growth_exchange_test_params() {
        auto opt = vanilla_mrnf_params();
        opt.iterations = 10'000;
        opt.sh_degree_interval = 10'000;
        opt.max_cap = 32;
        opt.grow_fraction = 1.0f;
        opt.grow_until_iter = 10'000;
        return opt;
    }

    const std::vector<float> kExchangeSum{1000.0f, 0.1f, 0.5f, 0.6f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f};

    std::vector<int64_t> selected_rows(const Tensor& indices) {
        if (!indices.is_valid())
            return {};
        const auto cpu = indices.cpu();
        const auto* rows = cpu.ptr<int64_t>();
        std::vector<int64_t> result(rows, rows + cpu.numel());
        std::sort(result.begin(), result.end());
        return result;
    }
} // namespace

TEST(MRNFStrategyTest, GrowthExchangeSkipsNewbornsUntilScored) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    strategy.initialize(growth_exchange_test_params());

    const size_t n = splat_data.size();
    strategy._exchange_importance_sum = Tensor::from_vector(kExchangeSum, TensorShape({n}), Device::CUDA);
    strategy._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    strategy._exchange_windows = strategy.exchange_warmup_windows() + 1;

    const auto filled = Tensor::from_vector(std::vector<int>{2, 3}, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    strategy._exchange_free_before_growth = Tensor::zeros_bool({n}, Device::CUDA);
    strategy._exchange_free_before_growth.index_put_(filled, Tensor::ones_bool({2}, Device::CUDA));
    strategy.record_exchange_births();

    EXPECT_EQ(selected_rows(strategy.select_exchange_victims(2)),
              (std::vector<int64_t>{1, 4}));

    strategy._exchange_windows += strategy.exchange_warmup_windows() + 1;
    EXPECT_EQ(selected_rows(strategy.select_exchange_victims(2)),
              (std::vector<int64_t>{2, 3}));
}

TEST(MRNFStrategyTest, GrowthExchangeMarksSplitParentsAndChildrenNewborn) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    strategy.initialize(growth_exchange_test_params());

    const size_t n = splat_data.size();
    strategy._exchange_importance_sum = Tensor::from_vector(kExchangeSum, TensorShape({n}), Device::CUDA);
    strategy._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    strategy._exchange_windows = strategy.exchange_warmup_windows() + 3;
    strategy._exchange_free_before_growth = Tensor::zeros_bool({n}, Device::CUDA);
    const auto children = Tensor::from_vector(std::vector<int>{2, 3}, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    strategy._exchange_free_before_growth.index_put_(children, Tensor::ones_bool({2}, Device::CUDA));
    const auto parents = Tensor::from_vector(std::vector<int>{0}, TensorShape({1}), Device::CUDA).to(DataType::Int64);

    strategy.record_exchange_births(parents);

    const auto sum = strategy._exchange_importance_sum.cpu().to_vector();
    const auto birth = strategy._exchange_birth.cpu().to_vector();
    for (const size_t row : {0u, 2u, 3u}) {
        EXPECT_EQ(sum[row], 0.0f);
        EXPECT_EQ(birth[row], static_cast<float>(strategy._exchange_windows));
    }
    EXPECT_EQ(sum[1], kExchangeSum[1]);
}

TEST(MRNFStrategyTest, RemoveGaussiansKeepsGrowthExchangeStateAligned) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    strategy.initialize(growth_exchange_test_params());
    splat_data._densification_info = Tensor::ones({2, static_cast<size_t>(splat_data.size())}, Device::CUDA);

    const size_t n = splat_data.size();
    strategy._exchange_importance_sum = Tensor::from_vector(kExchangeSum, TensorShape({n}), Device::CUDA);
    strategy._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    strategy._exchange_windows = strategy.exchange_warmup_windows() + 1;

    const auto mask = Tensor::from_vector(
        std::vector<bool>{true, false, false, false, false, false, false, false, false, true},
        TensorShape({10}),
        Device::CUDA);
    strategy.remove_gaussians(mask);

    ASSERT_EQ(splat_data.size(), 8u);
    ASSERT_EQ(strategy._exchange_importance_sum.numel(), 8u);
    ASSERT_EQ(strategy._exchange_birth.numel(), 8u);
    EXPECT_EQ(strategy._exchange_importance_sum.cpu().to_vector(),
              std::vector<float>(kExchangeSum.begin() + 1, kExchangeSum.end() - 1));
    EXPECT_EQ(selected_rows(strategy.select_exchange_victims(2)),
              (std::vector<int64_t>{0, 1}));
}

TEST(MRNFStrategyTest, GrowthExchangeRanksByCoverageWithoutViewCounts) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    strategy.initialize(growth_exchange_test_params());

    const size_t n = splat_data.size();
    strategy.visibility_accumulator().copy_(
        Tensor::from_vector(kExchangeSum, TensorShape({n}), Device::CUDA));
    strategy.update_exchange_importance();

    EXPECT_EQ(strategy._exchange_importance_sum.cpu().to_vector(), kExchangeSum);
    strategy._exchange_windows = strategy.exchange_warmup_windows() + 1;
    EXPECT_EQ(selected_rows(strategy.select_exchange_victims(2)),
              (std::vector<int64_t>{1, 2}));
}

TEST(MRNFStrategyTest, GrowthExchangeMatchesDemandWithoutDeletingParents) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto params = growth_exchange_test_params();
    params.max_cap = static_cast<int>(splat_data.size());
    params.grow_fraction = 0.3f;
    strategy.initialize(params);

    const size_t n = splat_data.size();
    strategy._exchange_importance_sum = Tensor::from_vector(kExchangeSum, TensorShape({n}), Device::CUDA);
    strategy._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    strategy._exchange_windows = strategy.exchange_warmup_windows() + 1;
    strategy._refine_weight_max = Tensor::ones({n}, Device::CUDA);
    strategy.visibility_accumulator().fill_(1.0f);

    const auto pruned = Tensor::from_vector(std::vector<int>{9}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    strategy.soft_delete_rows(pruned);
    const auto result = strategy.grow_and_split(100, 1, Tensor::ones_bool({n}, Device::CUDA), 2);

    ASSERT_EQ(result.replacement_count, 1);
    ASSERT_EQ(result.growth_count, 2);
    ASSERT_EQ(result.exchange_victims, 2u);
    ASSERT_TRUE(result.split_indices.is_valid());
    ASSERT_TRUE(result.exchange_victim_indices.is_valid());
    EXPECT_LE(result.exchange_victims, static_cast<size_t>(result.growth_count));
    const auto parents = selected_rows(result.split_indices);
    const auto victims = selected_rows(result.exchange_victim_indices);
    std::vector<int64_t> overlap;
    std::set_intersection(parents.begin(), parents.end(), victims.begin(), victims.end(),
                          std::back_inserter(overlap));
    EXPECT_TRUE(overlap.empty());
    EXPECT_EQ(strategy.active_count(), n);
}

TEST(MRNFStrategyTest, GrowthExchangeCosineQuotaAtStartMiddleAndEnd) {
    auto splat_data = create_mrnf_test_splat_data();
    MRNF strategy(splat_data);
    auto params = growth_exchange_test_params();
    params.grow_until_iter = 1000;
    strategy.initialize(params);

    // 5% of 1010 active splats at the start, 2.5% halfway, none at grow_until_iter.
    EXPECT_EQ(strategy.exchange_quota(0, 1010, 0), 50u);
    EXPECT_EQ(strategy.exchange_quota(500, 1010, 0), 25u);
    EXPECT_EQ(strategy.exchange_quota(1000, 1010, 0), 0u);
    // Half of the rows the refine freed already (rounded down) come off the quota, which never goes below 0.
    EXPECT_EQ(strategy.exchange_quota(0, 1010, 20), 40u);
    EXPECT_EQ(strategy.exchange_quota(0, 1010, 21), 40u);
    EXPECT_EQ(strategy.exchange_quota(500, 1010, 49), 1u);
    EXPECT_EQ(strategy.exchange_quota(500, 1010, 50), 0u);
    EXPECT_EQ(strategy.exchange_quota(500, 1010, 1'000'000), 0u);
    EXPECT_EQ(strategy.exchange_quota(1000, 1010, 7), 0u);
}

namespace {
    void write_isotropic_log_scales(SplatData& splat, const std::vector<float>& log_s) {
        const size_t n = static_cast<size_t>(splat.size());
        ASSERT_EQ(log_s.size(), n);
        std::vector<float> packed(n * 3);
        for (size_t i = 0; i < n; ++i) {
            packed[i * 3 + 0] = log_s[i];
            packed[i * 3 + 1] = log_s[i];
            packed[i * 3 + 2] = log_s[i];
        }
        splat.scaling_raw() = Tensor::from_vector(packed, TensorShape({n, 3}), Device::CUDA);
    }

    std::vector<float> means_xyz(const SplatData& splat) {
        const auto cpu = splat.means().cpu();
        const float* p = cpu.ptr<float>();
        return {p, p + cpu.numel()};
    }

    param::OptimizationParameters mean_step_test_params() {
        auto opt = vanilla_mrnf_params();
        opt.iterations = 10'000;
        opt.sh_degree_interval = 10'000;
        opt.max_cap = 32;
        opt.means_lr = 0.1f;
        opt.means_lr_end = 0.1f;
        return opt;
    }
} // namespace

TEST(MRNFStrategyTest, PerSplatMeanStepScalesWithExtentAndClamps) {
    auto splat_p = create_mrnf_test_splat_data(8);
    place_deep_far_probe(splat_p);
    auto splat_g = create_mrnf_test_splat_data(8);
    place_deep_far_probe(splat_g);
    MRNF per_splat(splat_p);
    MRNF global(splat_g);
    per_splat.initialize(mean_step_test_params());
    global.initialize(mean_step_test_params());
    global.get_optimizer().set_per_splat_mean_step(false, 0.0f);
    install_test_camera_hull(per_splat);
    per_splat.refresh_far_field_mask(static_cast<size_t>(splat_p.size()));
    per_splat.sync_mean_learning_rate();
    ASSERT_TRUE(per_splat._bounds_valid);
    ASSERT_TRUE(per_splat._median_splat_extent_valid);
    const float med_e = per_splat._median_splat_extent;
    ASSERT_GT(med_e, 0.0f);
    const float r_min = kPerSplatMeanStepRatioMin;
    const float r_max = kPerSplatMeanStepRatioMax;
    ASSERT_NE(per_splat.get_optimizer().mean_step_far_mask(), nullptr);
    ASSERT_EQ(per_splat.get_optimizer().mean_step_far_mask_n(), 8);
    ASSERT_TRUE(per_splat._far_field_mask.is_valid());
    const auto mask_i = per_splat._far_field_mask.to(DataType::Int32).to_vector_int();
    ASSERT_EQ(mask_i.size(), 8u);
    EXPECT_EQ(mask_i[1], 0);
    EXPECT_EQ(mask_i[3], 1);

    splat_p.set_frozen_ranges({SplatData::FrozenRange{.start = 0, .count = 1}});
    splat_g.set_frozen_ranges({SplatData::FrozenRange{.start = 0, .count = 1}});
    apply_frozen_ranges_to_optimizer(splat_p, per_splat.get_optimizer());
    apply_frozen_ranges_to_optimizer(splat_g, global.get_optimizer());

    const float s_small = 0.5f * med_e;
    const float s_large = 2.0f * med_e;
    const std::vector<float> logs{
        std::log(s_large),
        std::log(s_large),
        std::log(s_small),
        std::log(s_large),
        std::log(1.0e-8f * med_e),
        std::log(1.0e4f * med_e),
        std::log(r_min * med_e),
        std::log(r_max * med_e),
    };
    write_isotropic_log_scales(splat_p, logs);
    write_isotropic_log_scales(splat_g, logs);

    const auto before_p = means_xyz(splat_p);
    const auto before_g = means_xyz(splat_g);
    ASSERT_EQ(before_p, before_g);
    per_splat.get_optimizer().get_grad(ParamType::Means).fill_(0.2f);
    global.get_optimizer().get_grad(ParamType::Means).fill_(0.2f);
    per_splat.get_optimizer().step(1);
    global.get_optimizer().step(1);
    const auto after_p = means_xyz(splat_p);
    const auto after_g = means_xyz(splat_g);

    auto dx = [](const std::vector<float>& after, const std::vector<float>& before, const size_t row) {
        return after[row * 3] - before[row * 3];
    };
    EXPECT_FLOAT_EQ(dx(after_p, before_p, 0), 0.0f);
    EXPECT_FLOAT_EQ(dx(after_g, before_g, 0), 0.0f);
    for (const size_t row : {size_t{1}, size_t{2}, size_t{4}, size_t{6}}) {
        for (size_t ax = 0; ax < 3; ++ax) {
            EXPECT_FLOAT_EQ(after_p[row * 3 + ax], after_g[row * 3 + ax])
                << "unmasked-or-sub-median row " << row << " axis " << ax;
        }
    }

    const float dx_near_large = dx(after_p, before_p, 1);
    const float dx_small = dx(after_p, before_p, 2);
    const float dx_far_large = dx(after_p, before_p, 3);
    const float dx_tiny = dx(after_p, before_p, 4);
    const float dx_huge = dx(after_p, before_p, 5);
    const float dx_med = dx(after_p, before_p, 6);
    const float dx_cap = dx(after_p, before_p, 7);
    EXPECT_FLOAT_EQ(dx_near_large, dx_med);
    EXPECT_FLOAT_EQ(dx_small, dx_med);
    EXPECT_FLOAT_EQ(dx_tiny, dx_med);
    EXPECT_GT(std::abs(dx_far_large), std::abs(dx_med));
    EXPECT_NEAR(dx_far_large / dx_med, s_large / med_e, 1.0e-3);
    EXPECT_NEAR(dx_huge, dx_cap, 1.0e-6);
    EXPECT_NEAR(dx_huge / dx_med, r_max / r_min, 0.02f * (r_max / r_min));
}

TEST(MRNFStrategyTest, MortonReorderKeepsFarMaskPublished) {
    auto splat = create_mrnf_test_splat_data(4, 0);
    auto params = vanilla_mrnf_params();
    params.max_cap = 8;
    MRNF strategy(splat);
    strategy.initialize(params);
    strategy._camera_hull_valid = true;
    strategy._far_field_mask = Tensor::from_vector(
                                   std::vector<int>{0, 1, 0, 1}, TensorShape({4}), Device::CUDA)
                                   .to(DataType::Bool);
    strategy.publish_mean_step_far_mask();
    auto& optimizer = strategy.get_optimizer();
    ASSERT_EQ(optimizer.mean_step_far_mask(), strategy._far_field_mask.ptr<bool>());
    ASSERT_EQ(optimizer.mean_step_far_mask_n(), 4);
    const auto before = strategy._far_field_mask.cpu();

    const auto result = morton::apply_morton_reorder(
        splat, &optimizer, nullptr, [&](const morton::RowVisitor& visit) { strategy.for_each_gaussian_row(visit); });
    ASSERT_TRUE(result.applied);

    EXPECT_EQ(optimizer.mean_step_far_mask(), strategy._far_field_mask.ptr<bool>());
    EXPECT_EQ(optimizer.mean_step_far_mask_n(), strategy._far_field_mask.numel());
    const auto permutation = result.permutation.cpu();
    const auto reordered = strategy._far_field_mask.cpu();
    for (size_t i = 0; i < 4; ++i)
        EXPECT_EQ(reordered.ptr<bool>()[i], before.ptr<bool>()[permutation.ptr<int64_t>()[i]]) << i;

    // A hull refresh with no cameras must clear the borrowed pointer immediately.
    strategy.refresh_camera_hull();
    EXPECT_EQ(optimizer.mean_step_far_mask(), nullptr);
    EXPECT_EQ(optimizer.mean_step_far_mask_n(), 0);
}

// Row r of the ray-depth state is tagged with the x coordinate of splat r; a reorder, a prune and a split must keep
// the tag on its splat, and children take their parent's anchor and spread with fresh moments.
TEST(MRNFStrategyTest, RayDepthStateFollowsItsSplats) {
    constexpr int n = 10;
    constexpr int stride = ray_depth::kStateStride;
    auto splat = create_mrnf_test_splat_data(n, 0);
    {
        std::vector<float> reversed(3 * n, 0.0f);
        for (int i = 0; i < n; ++i)
            reversed[3 * i] = static_cast<float>(n - 1 - i);
        splat.means().copy_from(Tensor::from_vector(reversed, TensorShape({size_t{n}, size_t{3}}), Device::CUDA));
    }
    auto params = vanilla_mrnf_params();
    params.iterations = 10'000;
    params.sh_degree_interval = 10'000;
    params.max_cap = 32;
    params.grow_fraction = 1.0f;
    params.grow_until_iter = 10'000;
    MRNF strategy(splat);
    strategy.initialize(params);
    auto& optimizer = strategy.get_optimizer();
    const auto expect_bound = [&] {
        ASSERT_EQ(strategy._ray_depth_state.shape()[0], static_cast<size_t>(splat.size()));
        EXPECT_EQ(optimizer.ray_depth_state().ptr<float>(), strategy._ray_depth_state.ptr<float>());
        EXPECT_EQ(optimizer.ray_depth_state().shape()[0], static_cast<size_t>(splat.size()));
    };
    ASSERT_TRUE(strategy._ray_depth_state.is_valid());
    expect_bound();
    for (const float value : strategy._ray_depth_state.cpu().to_vector())
        ASSERT_EQ(value, ray_depth::kUnobserved);

    const auto tag = [](const float x, const int k) { return x + 100.0f * static_cast<float>(k) + 1.0f; };
    {
        const auto means = splat.means().cpu().to_vector();
        std::vector<float> rows(n * stride);
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < stride; ++k)
                rows[r * stride + k] = tag(means[3 * r], k);
        strategy._ray_depth_state.copy_from(
            Tensor::from_vector(rows, TensorShape({size_t{n}, size_t{stride}}), Device::CUDA));
    }
    const auto expect_tags = [&](const char* stage) {
        SCOPED_TRACE(stage);
        expect_bound();
        const auto means = splat.means().cpu().to_vector();
        const auto rows = strategy._ray_depth_state.cpu().to_vector();
        for (size_t r = 0; r < static_cast<size_t>(splat.size()); ++r)
            for (int k = 0; k < stride; ++k)
                ASSERT_EQ(rows[r * stride + k], tag(means[3 * r], k)) << "row " << r << ", column " << k;
    };

    const auto reorder = morton::apply_morton_reorder(
        splat, &optimizer, nullptr, [&](const morton::RowVisitor& visit) { strategy.for_each_gaussian_row(visit); });
    ASSERT_TRUE(reorder.applied);
    ASSERT_NE(reorder.permutation.cpu().ptr<int64_t>()[0], 0) << "the reorder must move rows";
    expect_tags("reorder");

    const auto keep = Tensor::from_vector(std::vector<int>{1, 1, 0, 1, 1, 0, 1, 1, 1, 1}, TensorShape({size_t{n}}),
                                          Device::CUDA)
                          .to(DataType::Bool);
    strategy.compact_splats(keep);
    ASSERT_EQ(splat.size(), n - 2);
    expect_tags("prune");

    // Split rows 0 and 1: one child takes the freed row 7, the other is appended.
    const auto rows_before = strategy._ray_depth_state.cpu().to_vector();
    const auto freed = Tensor::from_vector(std::vector<int>{7}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    strategy.mark_as_free(freed);
    splat.deleted().index_put_(freed, Tensor::ones_bool({1}, Device::CUDA));
    strategy._refine_weight_max = Tensor::zeros({static_cast<size_t>(splat.size())}, Device::CUDA);
    auto visibility = strategy.visibility_accumulator();
    visibility.zero_();
    const auto parents = Tensor::from_vector(std::vector<int>{0, 1}, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    strategy._refine_weight_max.index_put_(parents, Tensor::full({2}, 1.0f, Device::CUDA));
    visibility.index_put_(parents, Tensor::full({2}, 1.0f, Device::CUDA));
    const size_t size_before = splat.size();
    strategy.grow_and_split(1, 0);
    ASSERT_EQ(splat.size(), size_before + 1);
    strategy.sync_ray_depth();
    expect_bound();
    const auto rows = strategy._ray_depth_state.cpu().to_vector();
    const auto row = [&](const std::vector<float>& v, const size_t r, const int k) { return v[r * stride + k]; };
    for (const size_t parent : {size_t{0}, size_t{1}}) {
        for (int k = 0; k < 4; ++k)
            EXPECT_EQ(row(rows, parent, k), row(rows_before, parent, k)) << "parent " << parent;
        EXPECT_EQ(row(rows, parent, 4), 0.0f);
        EXPECT_EQ(row(rows, parent, 5), 0.0f);
    }
    for (const size_t child : {size_t{7}, size_before}) {
        const size_t parent = row(rows, child, 0) == row(rows_before, 0, 0) ? 0 : 1;
        for (int k = 0; k < 4; ++k)
            EXPECT_EQ(row(rows, child, k), row(rows_before, parent, k)) << "child " << child;
        EXPECT_EQ(row(rows, child, 4), 0.0f);
        EXPECT_EQ(row(rows, child, 5), 0.0f);
    }
    EXPECT_NE(row(rows, 7, 0), row(rows, size_before, 0)) << "each parent has one child";
    for (size_t r = 2; r < size_before; ++r) {
        if (r == 7)
            continue;
        for (int k = 0; k < stride; ++k)
            EXPECT_EQ(row(rows, r, k), row(rows_before, r, k)) << "untouched row " << r;
    }

    auto off = vanilla_mrnf_params();
    off.ray_depth_lr = 0.0f;
    auto other = create_mrnf_test_splat_data(4, 0);
    MRNF disabled(other);
    disabled.initialize(off);
    EXPECT_FALSE(disabled._ray_depth_state.is_valid());
    EXPECT_FALSE(disabled.get_optimizer().ray_depth_state().is_valid());
}

// Built through a float32 arange, the four rows appended at B = 2^24 came out as B, B, B+2, B+4 and one row as none,
// so ray_depth_inherit wrote an existing splat's state and read child rows past the end of the list.
TEST(MRNFStrategyTest, SplitChildRowsAreExactPastFloat32Precision) {
    constexpr int64_t b = int64_t{1} << 24;
    const auto reused = Tensor::from_vector(std::vector<int>{7}, TensorShape({1}), Device::CUDA).to(DataType::Int64);
    const auto expect_rows = [](const Tensor& rows, const std::vector<int64_t>& expected) {
        ASSERT_EQ(rows.dtype(), DataType::Int64);
        ASSERT_EQ(rows.device(), Device::CUDA);
        ASSERT_EQ(rows.shape(), TensorShape({expected.size()}));
        EXPECT_EQ(rows.cpu().to_vector_int64(), expected);
    };
    expect_rows(split_child_rows(reused, static_cast<size_t>(b), 4), {7, b, b + 1, b + 2, b + 3});
    expect_rows(split_child_rows(Tensor(), static_cast<size_t>(b), 1), {b});
    expect_rows(split_child_rows(reused, static_cast<size_t>(b), 0), {7});
    expect_rows(split_child_rows(Tensor(), static_cast<size_t>(b), 0), {});
}

TEST(MRNFStrategyTest, SetTrainingDatasetBeforeInitialize) {
    auto splat_data = create_mrnf_test_splat_data(0);
    MRNF strategy(splat_data);

    // Trainer wires the dataset before initialize() binds params and creates the optimizer.
    EXPECT_NO_THROW(strategy.set_training_dataset(make_hull_dataset()));
}

TEST(MRNFStrategyTest, HardRemovalRepublishesFarMaskForDegenerateModel) {
    auto splat = create_mrnf_test_splat_data(4, 0);
    auto params = vanilla_mrnf_params();
    params.max_cap = 8;
    MRNF strategy(splat);
    strategy.initialize(params);
    install_test_camera_hull(strategy);
    auto& optimizer = strategy.get_optimizer();
    ASSERT_TRUE(optimizer.per_splat_mean_step());
    ASSERT_NE(optimizer.mean_step_far_mask(), nullptr);
    ASSERT_EQ(optimizer.mean_step_far_mask_n(), 4);

    // Keep the far row, whose label differs from the old first row.
    const auto remove = Tensor::from_vector(
                            std::vector<int>{1, 1, 1, 0}, TensorShape({4}), Device::CUDA)
                            .to(DataType::Bool);
    strategy.remove_gaussians(remove);
    ASSERT_EQ(splat.size(), 1);
    ASSERT_NE(optimizer.mean_step_far_mask(), nullptr);
    ASSERT_EQ(optimizer.mean_step_far_mask_n(), splat.means().shape()[0]);
    bool is_far = false;
    ASSERT_EQ(cudaMemcpy(&is_far, optimizer.mean_step_far_mask(), sizeof(is_far),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(is_far);

    optimizer.get_grad(ParamType::Means).fill_(0.2f);
    EXPECT_NO_THROW(optimizer.step(1));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(optimizer.mean_step_far_mask_n(), splat.means().shape()[0]);
    EXPECT_LT(splat.means().cpu().ptr<float>()[0], 3.0f);
    const auto fused = optimizer.prepare_fastgs_fused_adam(2, nullptr);
    EXPECT_EQ(fused.mean_step_far_mask, optimizer.mean_step_far_mask());
    EXPECT_EQ(fused.mean_step_far_mask_n, 1);
}

TEST(MRNFStrategyTest, DeserializeRepublishesFarMaskWithDegenerateBounds) {
    auto params = vanilla_mrnf_params();
    params.max_cap = 8;
    auto source_splat = create_mrnf_test_splat_data(1, 0);
    source_splat.means().fill_(3.0f);
    MRNF source(source_splat);
    source.initialize(params);
    install_test_camera_hull(source);
    std::stringstream checkpoint;
    source_splat.serialize(checkpoint);
    source.serialize(checkpoint);
    checkpoint.seekg(0);

    auto splat = create_mrnf_test_splat_data(1, 0);
    MRNF restored(splat);
    restored.initialize(params);
    install_test_camera_hull(restored);
    auto& optimizer = restored.get_optimizer();
    ASSERT_NE(optimizer.mean_step_far_mask(), nullptr);
    bool is_far = true;
    ASSERT_EQ(cudaMemcpy(&is_far, optimizer.mean_step_far_mask(), sizeof(is_far),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_FALSE(is_far);

    splat.deserialize(checkpoint);
    restored.deserialize(checkpoint);
    ASSERT_NE(optimizer.mean_step_far_mask(), nullptr);
    ASSERT_EQ(optimizer.mean_step_far_mask_n(), splat.means().shape()[0]);
    ASSERT_EQ(cudaMemcpy(&is_far, optimizer.mean_step_far_mask(), sizeof(is_far),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(is_far);
    optimizer.get_grad(ParamType::Means).fill_(0.2f);
    EXPECT_NO_THROW(optimizer.step(1));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

namespace {
    class FarMaskWarningCapture {
    public:
        FarMaskWarningCapture() : previous_level_(Logger::get().level()) {
            Logger::get().set_level(LogLevel::Warn);
            token_ = Logger::get().add_log_handler(
                [this](LogLevel level, const SourceSite&, std::string_view message) {
                    if (level == LogLevel::Warn &&
                        message.find("mean_step_far_mask row-count mismatch") != std::string_view::npos) {
                        messages.emplace_back(message);
                    }
                });
        }
        ~FarMaskWarningCapture() {
            Logger::get().remove_log_handler(token_);
            Logger::get().set_level(previous_level_);
        }
        std::vector<std::string> messages;

    private:
        LogLevel previous_level_;
        LogHandlerToken token_;
    };
} // namespace

TEST(MRNFStrategyTest, MeanStepFarMaskMismatchIsIgnoredByExplicitAdam) {
    for (const int mask_n : {1, 4}) {
        SCOPED_TRACE(mask_n);
        auto splat = create_mrnf_test_splat_data(2, 0);
        auto control_splat = create_mrnf_test_splat_data(2, 0);
        auto params = vanilla_mrnf_params();
        params.max_cap = 8;
        MRNF strategy(splat);
        MRNF control(control_splat);
        strategy.initialize(params);
        control.initialize(params);
        auto& optimizer = strategy.get_optimizer();
        auto& control_optimizer = control.get_optimizer();
        optimizer.set_per_splat_mean_step(true, 0.5f);
        control_optimizer.set_per_splat_mean_step(true, 0.5f);
        const auto mask = Tensor::ones({static_cast<size_t>(mask_n)}, Device::CUDA).to(DataType::Bool);
        optimizer.set_mean_step_far_mask(mask);
        optimizer.get_grad(ParamType::Means).fill_(0.2f);
        control_optimizer.get_grad(ParamType::Means).fill_(0.2f);
        FarMaskWarningCapture warnings;

        EXPECT_NO_THROW(optimizer.step(1));
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(optimizer.mean_step_far_mask(), nullptr);
        EXPECT_EQ(optimizer.mean_step_far_mask_n(), 0);
        control_optimizer.step(1);
        EXPECT_EQ(means_xyz(splat), means_xyz(control_splat));
        ASSERT_EQ(warnings.messages.size(), 1u);
        EXPECT_NE(warnings.messages[0].find("mask=" + std::to_string(mask_n) + ", means=2"), std::string::npos);
        optimizer.step(2);
        EXPECT_EQ(warnings.messages.size(), 1u);
    }
}

TEST(MRNFStrategyTest, MeanStepFarMaskMismatchIsIgnoredByFusedAdam) {
    for (const int mask_n : {1, 4}) {
        SCOPED_TRACE(mask_n);
        auto splat = create_mrnf_test_splat_data(2, 0);
        auto params = vanilla_mrnf_params();
        params.max_cap = 8;
        MRNF strategy(splat);
        strategy.initialize(params);
        auto& optimizer = strategy.get_optimizer();
        optimizer.set_per_splat_mean_step(true, 0.5f);
        const auto mask = Tensor::ones({static_cast<size_t>(mask_n)}, Device::CUDA).to(DataType::Bool);
        optimizer.set_mean_step_far_mask(mask);
        FarMaskWarningCapture warnings;

        const auto fused = optimizer.prepare_fastgs_fused_adam(1, nullptr);
        EXPECT_TRUE(fused.enabled);
        EXPECT_TRUE(fused.means.enabled);
        EXPECT_TRUE(fused.per_splat_mean_step);
        EXPECT_EQ(fused.mean_step_far_mask, nullptr);
        EXPECT_EQ(fused.mean_step_far_mask_n, 0);
        EXPECT_EQ(optimizer.mean_step_far_mask(), nullptr);
        EXPECT_EQ(optimizer.mean_step_far_mask_n(), 0);
        ASSERT_EQ(warnings.messages.size(), 1u);
        EXPECT_NE(warnings.messages[0].find("mask=" + std::to_string(mask_n) + ", means=2"), std::string::npos);
        optimizer.prepare_fastgs_fused_adam(2, nullptr);
        EXPECT_EQ(warnings.messages.size(), 1u);

        const auto current_mask = Tensor::zeros_bool({2}, Device::CUDA);
        optimizer.set_mean_step_far_mask(current_mask);
        const auto republished = optimizer.prepare_fastgs_fused_adam(3, nullptr);
        EXPECT_EQ(republished.mean_step_far_mask, current_mask.ptr<bool>());
        EXPECT_EQ(republished.mean_step_far_mask_n, 2);
        EXPECT_EQ(warnings.messages.size(), 1u);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
}

TEST(MRNFStrategyTest, MeanStepFarMaskUploadsHostStorageBeforeAdam) {
    for (const bool pinned : {false, true}) {
        SCOPED_TRACE(pinned);
        auto splat = create_mrnf_test_splat_data(2, 0);
        auto control_splat = create_mrnf_test_splat_data(2, 0);
        const auto params = vanilla_mrnf_params();
        MRNF strategy(splat);
        MRNF control(control_splat);
        strategy.initialize(params);
        control.initialize(params);
        auto& optimizer = strategy.get_optimizer();
        auto& control_optimizer = control.get_optimizer();
        optimizer.set_per_splat_mean_step(true, 0.5f);
        control_optimizer.set_per_splat_mean_step(true, 0.5f);
        {
            // A strided CPU view exercises both pageable/pinned upload and packing.
            auto host = Tensor::empty({2, 2}, Device::CPU, DataType::Bool, pinned);
            const bool values[] = {true, false, false, true};
            std::memcpy(host.ptr<bool>(), values, sizeof(values));
            auto mask = host.slice(1, 0, 1).squeeze(1);
            ASSERT_FALSE(mask.is_contiguous());
            optimizer.set_mean_step_far_mask(mask);
            control_optimizer.set_mean_step_far_mask(mask.cuda().contiguous());
            EXPECT_NE(optimizer.mean_step_far_mask(), mask.ptr<bool>());
        }
        cudaPointerAttributes attributes{};
        ASSERT_EQ(cudaPointerGetAttributes(&attributes, optimizer.mean_step_far_mask()), cudaSuccess);
        EXPECT_EQ(attributes.type, cudaMemoryTypeDevice);
        bool values[2] = {};
        ASSERT_EQ(cudaMemcpy(values, optimizer.mean_step_far_mask(), sizeof(values),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_TRUE(values[0]);
        EXPECT_FALSE(values[1]);
        const auto fused = optimizer.prepare_fastgs_fused_adam(1, nullptr);
        EXPECT_EQ(fused.mean_step_far_mask, optimizer.mean_step_far_mask());
        EXPECT_EQ(fused.mean_step_far_mask_n, 2);
        optimizer.get_grad(ParamType::Means).fill_(0.2f);
        control_optimizer.get_grad(ParamType::Means).fill_(0.2f);
        optimizer.step(1);
        control_optimizer.step(1);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(means_xyz(splat), means_xyz(control_splat));
    }
}

TEST(MRNFStrategyTest, MeanStepFarMaskRetainsAllocationUntilBindingIsCleared) {
    auto splat = create_mrnf_test_splat_data(2, 0);
    MRNF strategy(splat);
    strategy.initialize(vanilla_mrnf_params());
    auto& optimizer = strategy.get_optimizer();
    optimizer.set_per_splat_mean_step(true, 0.5f);
    std::weak_ptr<Tensor> allocation;
    {
        auto owner = std::make_shared<Tensor>(Tensor::ones_bool({2}, Device::CUDA));
        allocation = owner;
        auto mask = Tensor::from_external_owner(
            owner->ptr<bool>(), TensorShape({2}), Device::CUDA, DataType::Bool, owner);
        optimizer.set_mean_step_far_mask(mask);
        EXPECT_EQ(optimizer.mean_step_far_mask(), owner->ptr<bool>());
    }
    // This observes ownership directly, independent of allocator address reuse.
    ASSERT_FALSE(allocation.expired());
    optimizer.get_grad(ParamType::Means).fill_(0.2f);
    optimizer.step(1);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    optimizer.set_per_splat_mean_step(false, 0.0f);
    EXPECT_TRUE(allocation.expired());
    EXPECT_EQ(optimizer.mean_step_far_mask(), nullptr);
    EXPECT_EQ(optimizer.mean_step_far_mask_n(), 0);

    // A from_blob view has no allocation owner to retain, so the binding must copy it.
    for (const bool strided : {false, true}) {
        SCOPED_TRACE(strided);
        {
            auto source = Tensor::ones_bool({2, 2}, Device::CUDA);
            auto borrowed = strided
                                ? source.slice(1, 0, 1).squeeze(1)
                                : Tensor::from_blob(source.ptr<bool>(), TensorShape({2}), Device::CUDA, DataType::Bool);
            ASSERT_FALSE(borrowed.owns_memory());
            optimizer.set_mean_step_far_mask(borrowed);
            EXPECT_NE(optimizer.mean_step_far_mask(), source.ptr<bool>());
            // Also prove independence while the source is still allocated.
            source.zero_();
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        }
        bool values[2] = {};
        ASSERT_EQ(cudaMemcpy(values, optimizer.mean_step_far_mask(), sizeof(values),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_TRUE(values[0]);
        EXPECT_TRUE(values[1]);
    }
    optimizer.set_mean_step_far_mask({});
}

TEST(MRNFStrategyTest, MeanStepFarMaskEmptyBindingsClearExplicitAndFusedAdam) {
    auto splat = create_mrnf_test_splat_data(2, 0);
    MRNF strategy(splat);
    strategy.initialize(vanilla_mrnf_params());
    auto& optimizer = strategy.get_optimizer();
    optimizer.set_per_splat_mean_step(true, 0.5f);
    for (const auto device : {Device::CPU, Device::CUDA}) {
        optimizer.set_mean_step_far_mask(Tensor::ones_bool({2}, Device::CUDA));
        optimizer.set_mean_step_far_mask(Tensor::empty({0}, device, DataType::Bool));
        EXPECT_EQ(optimizer.mean_step_far_mask(), nullptr);
        EXPECT_EQ(optimizer.mean_step_far_mask_n(), 0);
        const auto fused = optimizer.prepare_fastgs_fused_adam(1, nullptr);
        EXPECT_EQ(fused.mean_step_far_mask, nullptr);
        EXPECT_EQ(fused.mean_step_far_mask_n, 0);
        optimizer.get_grad(ParamType::Means).fill_(0.2f);
        optimizer.step(1);
    }
    // External zero-size views may have non-null host storage. Do not query or upload it.
    auto owner = std::make_shared<bool>(true);
    auto empty = Tensor::from_external_owner(
        owner.get(), TensorShape({0}), Device::CPU, DataType::Bool, owner);
    ASSERT_NE(empty.data_ptr(), nullptr);
    optimizer.set_mean_step_far_mask(Tensor::ones_bool({2}, Device::CUDA));
    optimizer.set_mean_step_far_mask(empty);
    EXPECT_EQ(optimizer.mean_step_far_mask(), nullptr);
    EXPECT_EQ(optimizer.mean_step_far_mask_n(), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(MRNFStrategyTest, CheckpointLoadPreservesDatasetFarFieldProtection) {
    auto original_model = create_mrnf_test_splat_data(8);
    place_deep_far_probe(original_model);
    MRNF original(original_model);
    param::TrainingParameters params;
    params.optimization = mean_step_test_params();
    const auto dataset = make_hull_dataset();
    original.set_training_dataset(dataset);
    original.initialize(params.optimization);
    ASSERT_NE(original.get_optimizer().mean_step_far_mask(), nullptr);

    std::vector<uint8_t> expected_mask(8);
    ASSERT_EQ(cudaMemcpy(expected_mask.data(), original.get_optimizer().mean_step_far_mask(),
                         expected_mask.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(expected_mask[1], 0);
    ASSERT_EQ(expected_mask[7], 1);

    std::stringstream checkpoint(std::ios::in | std::ios::out | std::ios::binary);
    const auto saved = serialize_checkpoint(checkpoint, 100, original, params,
                                            nullptr, nullptr, nullptr);
    ASSERT_TRUE(saved);

    auto resumed_model = create_mrnf_test_splat_data(8);
    MRNF resumed(resumed_model);
    resumed.set_training_dataset(dataset);
    resumed.initialize(params.optimization);
    checkpoint.seekg(0);
    const auto loaded = load_checkpoint(checkpoint, saved->bytes, resumed, params,
                                        nullptr, nullptr, nullptr);
    ASSERT_TRUE(loaded) << loaded.error();
    ASSERT_EQ(*loaded, 100);
    ASSERT_NE(resumed.get_optimizer().mean_step_far_mask(), nullptr);
    ASSERT_EQ(resumed.get_optimizer().mean_step_far_mask_n(), 8);
    std::vector<uint8_t> actual_mask(8);
    ASSERT_EQ(cudaMemcpy(actual_mask.data(), resumed.get_optimizer().mean_step_far_mask(),
                         actual_mask.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(actual_mask, expected_mask);
}

TEST(MRNFDecayTest, ZeroDecayPreservesFiniteLogitsAndStillDecaysScales) {
    const std::vector<float> original{-80.0f, -20.0f, 0.0f, 16.85f, 20.0f, 80.0f};
    for (const auto [decay, train_t] : {std::pair{0.0f, 0.5f}, std::pair{0.004f, 1.0f}}) {
        auto opacity = Tensor::from_vector(original, {original.size()}, Device::CUDA);
        auto scales = Tensor::zeros({original.size(), 3}, Device::CUDA);
        for (int step = 0; step < 100; ++step) {
            mrnf_strategy::launch_mrnf_decay(opacity.ptr<float>(), scales.ptr<float>(),
                                             nullptr, 0, decay, 0.01f, train_t, original.size());
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto actual = opacity.cpu().to_vector();
        for (size_t i = 0; i < original.size(); ++i)
            EXPECT_FLOAT_EQ(actual[i], original[i]) << "row " << i;
        const auto actual_scales = scales.cpu().to_vector();
        EXPECT_NEAR(actual_scales[0], 100.0f * std::log(1.0f - 0.01f * (1.0f - train_t)), 1e-5f);
    }
}

TEST(MRNFDecayTest, SaturatedAndLegacyInfiniteLogitsStayFinite) {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> original{16.85f, 20.0f, 80.0f, inf, -inf};
    for (const float decay : {0.0f, 1e-12f, 0.004f}) {
        auto opacity = Tensor::from_vector(original, {original.size()}, Device::CUDA);
        auto scales = Tensor::zeros({original.size(), 3}, Device::CUDA);
        mrnf_strategy::launch_mrnf_decay(opacity.ptr<float>(), scales.ptr<float>(),
                                         nullptr, 0, decay, 0.0f, 0.5f, original.size());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto actual = opacity.cpu().to_vector();
        for (size_t i = 0; i < original.size(); ++i) {
            EXPECT_TRUE(std::isfinite(actual[i])) << "row " << i << ", decay " << decay;
            if (decay == 1e-12f && i + 1 < original.size()) {
                const float upper = std::nextafter(1.0f, 0.0f);
                EXPECT_NEAR(actual[i], std::log(upper / (1.0f - upper)), 1e-5f);
            }
            const double expected = i + 1 == original.size() ? 0.0 : 1.0 - decay * 0.5;
            EXPECT_NEAR(1.0 / (1.0 + std::exp(-double(actual[i]))), expected, 2e-7);
        }
    }
}

TEST(MRNFDecayTest, FrozenRowsRemainUnchangedWhileNaNsStayVisible) {
    const float inf = std::numeric_limits<float>::infinity();
    auto opacity = Tensor::from_vector(std::vector<float>{inf, std::nanf(""), 20.0f}, {3}, Device::CUDA);
    auto scales = Tensor::zeros({3, 3}, Device::CUDA);
    const auto frozen = Tensor::from_vector(std::vector<bool>{true, false, false}, {3}, Device::CUDA);
    mrnf_strategy::launch_mrnf_decay(opacity.ptr<float>(), scales.ptr<float>(),
                                     frozen.ptr<bool>(), 3, 0.004f, 0.01f, 0.5f, 3);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto values = opacity.cpu().to_vector();
    EXPECT_EQ(values[0], inf);
    EXPECT_TRUE(std::isnan(values[1]));
    EXPECT_NEAR(1.0 / (1.0 + std::exp(-double(values[2]))), 0.998, 2e-7);
    const auto actual_scales = scales.cpu().to_vector();
    EXPECT_FLOAT_EQ(actual_scales[0], 0.0f);
    EXPECT_LT(actual_scales[6], 0.0f);
}

namespace {
    SplatData create_distinct_mrnf_splat_data(const size_t n) {
        const size_t rest = sh_rest_coefficients_for_degree(3);
        std::vector<float> means(n * 3), sh0(n * 3), scaling(n * 3), rotation(n * 4, 0.0f), opacity(n);
        std::vector<float> shN(n * rest * 3);
        for (size_t i = 0; i < n; ++i) {
            for (size_t c = 0; c < 3; ++c) {
                means[i * 3 + c] = 0.1f * static_cast<float>(i) + 0.01f * static_cast<float>(c);
                sh0[i * 3 + c] = 0.02f * static_cast<float>(i % 17) - 0.1f * static_cast<float>(c);
                scaling[i * 3 + c] = -2.0f + 0.03f * static_cast<float>((i + c) % 11);
            }
            rotation[i * 4 + 0] = 1.0f;
            rotation[i * 4 + 1] = 0.01f * static_cast<float>(i % 7);
            opacity[i] = -1.0f + 0.02f * static_cast<float>(i % 13);
            for (size_t k = 0; k < rest * 3; ++k) {
                shN[i * rest * 3 + k] = 0.001f * static_cast<float>((i * 31 + k * 7) % 97) - 0.05f;
            }
        }
        return SplatData(3,
                         Tensor::from_vector(means, TensorShape({n, 3}), Device::CUDA),
                         Tensor::from_vector(sh0, TensorShape({n, 1, 3}), Device::CUDA),
                         Tensor::from_vector(shN, TensorShape({n, rest, 3}), Device::CUDA),
                         Tensor::from_vector(scaling, TensorShape({n, 3}), Device::CUDA),
                         Tensor::from_vector(rotation, TensorShape({n, 4}), Device::CUDA),
                         Tensor::from_vector(opacity, TensorShape({n, 1}), Device::CUDA),
                         1.0f);
    }
} // namespace

// Large growth events place children chunk by chunk. Fails if a chunk splits
// the wrong parents, a child lands in the wrong free slot or appended row, a
// chunk is skipped, or free-slot reuse does not continue across chunks.
TEST(MRNFStrategyTest, ChunkedChildPlacementMatchesSingleChunk) {
    constexpr size_t n = 64;
    auto single_data = create_distinct_mrnf_splat_data(n);
    auto chunked_data = create_distinct_mrnf_splat_data(n);
    MRNF single(single_data);
    MRNF chunked(chunked_data);
    auto opt_params = vanilla_mrnf_params();
    opt_params.iterations = 10'000;
    opt_params.sh_degree_interval = 10'000;
    opt_params.max_cap = 128;
    single.initialize(opt_params);
    chunked.initialize(opt_params);

    const auto free_rows =
        Tensor::from_vector(std::vector<int>{5, 17, 40}, TensorShape({3}), Device::CUDA).to(DataType::Int64);
    for (MRNF* strategy : {&single, &chunked}) {
        strategy->mark_as_free(free_rows);
        strategy->_splat_data->deleted().index_put_(free_rows, Tensor::ones_bool({3}, Device::CUDA));
    }

    const auto parents = Tensor::from_vector(std::vector<int>{0, 2, 3, 7, 9, 11, 20, 21, 30, 33, 50, 60},
                                             TensorShape({12}), Device::CUDA)
                             .to(DataType::Int64);
    const auto [single_reused, single_appended] = single.split_parents_into_children(parents, 12);
    const auto [chunked_reused, chunked_appended] = chunked.split_parents_into_children(parents, 5);

    EXPECT_EQ(single_reused, 3u);
    EXPECT_EQ(single_appended, 9u);
    EXPECT_EQ(chunked_reused, single_reused);
    EXPECT_EQ(chunked_appended, single_appended);
    ASSERT_EQ(chunked_data.size(), single_data.size());
    EXPECT_EQ(chunked.free_count(), single.free_count());

    EXPECT_EQ(chunked_data.means().cpu().to_vector(), single_data.means().cpu().to_vector());
    EXPECT_EQ(chunked_data.sh0().cpu().to_vector(), single_data.sh0().cpu().to_vector());
    EXPECT_EQ(chunked_data.scaling_raw().cpu().to_vector(), single_data.scaling_raw().cpu().to_vector());
    EXPECT_EQ(chunked_data.rotation_raw().cpu().to_vector(), single_data.rotation_raw().cpu().to_vector());
    EXPECT_EQ(chunked_data.opacity_raw().cpu().to_vector(), single_data.opacity_raw().cpu().to_vector());
    EXPECT_EQ(chunked_data.deleted().to(DataType::Float32).cpu().to_vector(),
              single_data.deleted().to(DataType::Float32).cpu().to_vector());

    const auto single_sh = single_data.shN_canonical().cpu().to_vector();
    const auto chunked_sh = chunked_data.shN_canonical().cpu().to_vector();
    ASSERT_EQ(chunked_sh.size(), single_sh.size());
    for (size_t i = 0; i < single_sh.size(); ++i) {
        ASSERT_NEAR(chunked_sh[i], single_sh[i], 1e-4f) << "SH value " << i;
    }
}

TEST(MRNFStrategyTest, LongAxisSplitPlacementIgnoresQuaternionMagnitudeOnRealRows) {
    const auto* path = std::getenv("LFS_SPLIT_TEST_MODEL");
    if (!path)
        GTEST_SKIP() << "set LFS_SPLIT_TEST_MODEL to a trained splat model";
    auto document = lfs::io::project::ProjectDocument::open(path);
    ASSERT_TRUE(document.has_value()) << lfs::format_for_developer(document.error());
    Scene scene;
    const auto hydration = document->hydrate(scene);
    ASSERT_TRUE(hydration.has_value()) << lfs::format_for_developer(hydration.error());
    const auto* model_ptr = scene.getCombinedModel();
    ASSERT_NE(model_ptr, nullptr);
    const auto& model = *model_ptr;
    ASSERT_EQ(model.rotation_raw().ndim(), 2);
    ASSERT_EQ(model.rotation_raw().shape()[1], 4);
    ASSERT_EQ(model.scaling_raw().shape(), TensorShape({model.rotation_raw().shape()[0], 3}));
    const auto source_rotations = model.rotation_raw().cpu().to_vector();
    const auto source_scales = model.scaling_raw().cpu().to_vector();
    std::vector<float> rotations, scales, expected_offsets;
    std::vector<float> expected_lengths;
    for (size_t row = 0; row < model.rotation_raw().shape()[0] && expected_lengths.size() < 192; ++row) {
        double squared_norm = 0.0;
        for (int c = 0; c < 4; ++c)
            squared_norm += double(source_rotations[4 * row + c]) * source_rotations[4 * row + c];
        const double norm = std::sqrt(squared_norm);
        if (!std::isfinite(norm) || norm < 1e-6 || std::abs(norm - 1.0) < 0.01)
            continue;
        double q[4];
        for (int c = 0; c < 4; ++c)
            q[c] = source_rotations[4 * row + c] / norm;
        const auto* scale = source_scales.data() + 3 * row;
        const int axis = static_cast<int>(std::max_element(scale, scale + 3) - scale);
        const float length = 0.5f * std::exp(scale[axis]);
        ASSERT_TRUE(std::isfinite(length));
        ASSERT_GT(length, 0.0f);
        for (const float multiplier : {1.0f, static_cast<float>(1.0 / norm), 2.0f}) {
            for (int c = 0; c < 4; ++c)
                rotations.push_back(source_rotations[4 * row + c] * multiplier);
            scales.insert(scales.end(), scale, scale + 3);
            for (int c = 0; c < 3; ++c) {
                const double cross = c == (axis + 1) % 3 ? q[1 + (axis + 2) % 3] : c == (axis + 2) % 3 ? -q[1 + (axis + 1) % 3]
                                                                                                       : 0.0;
                const double direction = (c == axis ? 2.0 * q[0] * q[0] - 1.0 : 0.0) +
                                         2.0 * q[1 + axis] * q[1 + c] + 2.0 * q[0] * cross;
                expected_offsets.push_back(static_cast<float>(length * direction));
            }
            expected_lengths.push_back(length);
        }
    }
    ASSERT_FALSE(expected_lengths.empty()) << "trained model must contain non-unit quaternion rows";
    const size_t n = expected_lengths.size();
    auto positions = Tensor::zeros({n, 3}, Device::CUDA);
    auto quaternions = Tensor::from_vector(rotations, {n, 4}, Device::CUDA);
    auto log_scales = Tensor::from_vector(scales, {n, 3}, Device::CUDA);
    auto sh0 = Tensor::zeros({n, 3}, Device::CUDA);
    auto opacities = Tensor::zeros({n}, Device::CUDA);
    auto children_positions = Tensor::empty({n, 3}, Device::CUDA);
    auto children_rotations = Tensor::empty({n, 4}, Device::CUDA);
    auto children_scales = Tensor::empty({n, 3}, Device::CUDA);
    auto children_sh0 = Tensor::empty({n, 3}, Device::CUDA);
    auto children_opacities = Tensor::empty({n}, Device::CUDA);
    std::vector<int> indices(n);
    for (size_t i = 0; i < n; ++i)
        indices[i] = static_cast<int>(i);
    const auto split_indices = Tensor::from_vector(indices, {n}, Device::CUDA).to(DataType::Int64);
    kernels::launch_long_axis_split_gaussians_inplace(
        positions.ptr<float>(), quaternions.ptr<float>(), log_scales.ptr<float>(),
        sh0.ptr<float>(), nullptr, opacities.ptr<float>(), children_positions.ptr<float>(),
        children_rotations.ptr<float>(), children_scales.ptr<float>(), children_sh0.ptr<float>(),
        nullptr, children_opacities.ptr<float>(), split_indices.ptr<int64_t>(), static_cast<int>(n), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto first = positions.cpu().to_vector();
    const auto second = children_positions.cpu().to_vector();
    EXPECT_EQ(quaternions.cpu().to_vector(), rotations);
    EXPECT_EQ(children_rotations.cpu().to_vector(), rotations);
    for (size_t row = 0; row < n; ++row) {
        SCOPED_TRACE(row);
        const float tolerance = std::max(1e-7f, expected_lengths[row] * 1e-4f);
        float squared_length = 0.0f;
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(first[3 * row + c], expected_offsets[3 * row + c], tolerance);
            EXPECT_NEAR(second[3 * row + c], -expected_offsets[3 * row + c], tolerance);
            squared_length += first[3 * row + c] * first[3 * row + c];
            if (row % 3 != 0)
                EXPECT_NEAR(first[3 * row + c], first[3 * (row - row % 3) + c], tolerance);
        }
        EXPECT_NEAR(std::sqrt(squared_length), expected_lengths[row], tolerance);
    }
}

namespace {
    param::OptimizationParameters recipe_test_params(const int max_cap) {
        auto p = vanilla_mrnf_params();
        p.iterations = 10'000;
        p.sh_degree_interval = 10'000;
        p.max_cap = max_cap;
        p.grow_fraction = 0.0f;
        p.start_refine = 0;
        p.refine_every = 100;
        p.stop_refine = 5'000;
        p.grow_until_iter = 5'000;
        return p;
    }

    Tensor row_range(const size_t from, const size_t to) {
        std::vector<int> rows;
        for (size_t i = from; i < to; ++i)
            rows.push_back(static_cast<int>(i));
        return Tensor::from_vector(rows, TensorShape({rows.size()}), Device::CUDA).to(DataType::Int64);
    }
} // namespace

// At the cap, the growth exchange (lowest contribution) funds growth drawn by NEED = (error / active mean)^3: the
// high-error half takes the splits, the victims are never parents, and the model stays at the cap.
TEST(MRNFStrategyTest, NeedGuidedGrowthAtTheCap) {
    constexpr size_t n = 200;
    auto data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    MRNF strategy(data);
    strategy.initialize(recipe_test_params(static_cast<int>(n)));
    std::vector<float> error(n, 0.1f), contribution(n, 10.0f);
    std::fill_n(error.begin(), 100, 1.0f);
    std::fill_n(contribution.begin() + 100, 3, 0.1f);
    strategy._refine_weight_max = Tensor::from_vector(error, TensorShape({n}), Device::CUDA);
    strategy.visibility_accumulator().fill_(1.0f);
    strategy.soft_delete_rows(row_range(n - 2, n)); // 198 of 200 active: at the cap
    strategy._exchange_importance_sum = Tensor::from_vector(contribution, TensorShape({n}), Device::CUDA);
    strategy._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    strategy._exchange_windows = strategy.exchange_warmup_windows() + 1;

    const auto result = strategy.grow_and_split(100, 2, strategy.compute_refine_candidates(), 3);
    EXPECT_EQ(result.replacement_count, 2);
    EXPECT_EQ(result.growth_count, 3);
    EXPECT_EQ(selected_rows(result.exchange_victim_indices), (std::vector<int64_t>{100, 101, 102}));
    size_t high = 0;
    for (const int64_t row : selected_rows(result.split_indices))
        high += row < 100 ? 1 : 0;
    EXPECT_GE(high, 4u);
    EXPECT_EQ(strategy.active_count(), n);
}

// The window error: per view the error sum s enters as s^0.2, averaged over the views with s > 0, so a
// view that saw the splat without error does not dilute it.
TEST(MRNFStrategyTest, RefineErrorIsTheCompressedViewMean) {
    auto data = create_mrnf_test_splat_data(3, 0);
    MRNF strategy(data);
    strategy.initialize(recipe_test_params(32));
    ASSERT_EQ(data._densification_info.shape()[0], 4u);
    const std::vector<std::vector<float>> error{{0.1f, 0.8f, 0.0f}, {0.4f, 0.0f, 0.0f}};
    RenderOutput output;
    for (int v = 0; v < 2; ++v) {
        data._densification_info.slice(0, 0, 1).fill_(1.0f);
        data._densification_info.slice(0, 1, 2).copy_(Tensor::from_vector(error[v], TensorShape({1, 3}), Device::CUDA));
        strategy.post_backward(96 + v, output);
    }
    auto mean = strategy._refine_weight_max.clone();
    mrnf_strategy::launch_refine_error_view_mean(mean.ptr<float>(), data._densification_info.ptr<float>(), 3);
    const auto got = mean.cpu().to_vector();
    EXPECT_NEAR(got[0], 0.5f * (std::pow(0.1f, 0.2f) + std::pow(0.4f, 0.2f)), 1e-5f);
    EXPECT_NEAR(got[1], std::pow(0.8f, 0.2f), 1e-5f);
    EXPECT_EQ(got[2], 0.0f);
}

TEST(MRNFStrategyTest, FastCapacityTracksCompletedFullResolutionDraws) {
    auto data = create_mrnf_test_splat_data(10, 0);
    MRNF strategy(data);
    auto params = recipe_test_params(3010);
    params.fast_schedule = true;
    params.sh_degree_interval = 1;
    std::vector<std::shared_ptr<Camera>> views(1000, make_hull_camera(0, 0, 0, 0));
    strategy.set_training_dataset(std::make_shared<CameraDataset>(std::move(views), DatasetConfig{}));
    strategy.initialize(params);
    ASSERT_TRUE(strategy.schedule().paced_growth);
    EXPECT_NEAR(strategy.get_optimizer().get_param_lr(ParamType::Opacity), 1.25 * params.opacity_lr, 1e-8);
    EXPECT_EQ(strategy.growth_capacity(1), 10);
    EXPECT_EQ(strategy.growth_capacity(1001), 1010);
    EXPECT_EQ(strategy.growth_capacity(3001), 3010);

    strategy.set_coarse_resolution_cap(0.15f);
    strategy.on_resolution_stage_change(1);
    strategy._refine_weight_max.fill_(16.f);
    strategy.visibility_accumulator().fill_(32.f);
    strategy._exchange_window_views = Tensor::full({10}, 4.f, Device::CUDA);
    strategy.update_exchange_importance();
    strategy._exchange_window_views = Tensor::full({10}, 2.f, Device::CUDA);
    strategy._exchange_birth.fill_(1.f);
    strategy._edge_sample_count = 7;
    strategy.set_coarse_resolution_cap(0.35f);
    strategy.on_resolution_stage_change(600);
    EXPECT_EQ(strategy._refine_weight_max.count_nonzero(), 0u);
    EXPECT_EQ(data._densification_info.count_nonzero(), 0u);
    EXPECT_FALSE(strategy._exchange_window_views.is_valid());
    EXPECT_EQ(strategy._edge_sample_count, 0);
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[0], 4.f);
    EXPECT_FLOAT_EQ(strategy._exchange_importance_sum.cpu().to_vector()[0], 8.f);

    strategy._free_mask.index_put_(row_range(0, 2), Tensor::ones_bool({2}, Device::CUDA));
    strategy.set_coarse_resolution_cap(1.f);
    strategy.on_resolution_stage_change(1500);
    strategy.on_resolution_stage_change(1501);
    EXPECT_EQ(strategy.growth_capacity(1500), 8);
    EXPECT_EQ(strategy.growth_capacity(3000), 1509);
    EXPECT_EQ(strategy.growth_capacity(4500), 3010);
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[0], 1.f);
    EXPECT_FLOAT_EQ(strategy._exchange_importance_sum.cpu().to_vector()[0], 2.f);
    EXPECT_FLOAT_EQ(strategy._exchange_view_count.cpu().to_vector()[0], 4.f);
    EXPECT_FLOAT_EQ(strategy._exchange_birth.cpu().to_vector()[0], 1.f);

    std::stringstream state(std::ios::in | std::ios::out | std::ios::binary);
    strategy.serialize_trailing_state(state);
    strategy.full_res_start_iter_ = 1;
    strategy.deserialize_trailing_state(state);
    EXPECT_EQ(strategy.growth_capacity(3000), 1509);
    strategy.update_exchange_importance();
    EXPECT_EQ(strategy._refine_weight_max.count_nonzero(), 0u);
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[3], 1.f);
    strategy.update_exchange_importance();
    EXPECT_FLOAT_EQ(strategy._refine_weight_max.cpu().to_vector()[3], 0.25f);
    params.grow_until_iter = 3600;
    strategy.set_optimization_params(params);
    EXPECT_EQ(strategy.growth_capacity(2500), 1509);
    EXPECT_EQ(strategy.growth_capacity(3500), 3010);

    for (int step = 1; step < 10000; ++step) {
        strategy._mean_lr_unscaled = strategy.next_mean_lr(step);
        if (step == 5000)
            EXPECT_GT(strategy._mean_lr_unscaled, 0.15 * params.means_lr);
    }
    EXPECT_DOUBLE_EQ(strategy._mean_lr_unscaled, params.means_lr_end);
    strategy.set_temporal_run(true);
    strategy.set_optimization_params(params);
    EXPECT_FALSE(strategy.schedule().paced_growth);
}

TEST(MRNFStrategyTest, OpportunityGrowthLifecycle) {
    auto data = create_mrnf_test_splat_data();
    MRNF strategy(data);
    auto params = recipe_test_params(1010);
    strategy.initialize(params);
    strategy.set_training_dataset(make_hull_dataset());
    EXPECT_EQ(strategy.growth_capacity(100), 1010);
    EXPECT_FALSE(strategy.persistent_growth());
    strategy.ensure_peak_rows();
    FastGSFusedMrnfHooks hooks;
    ASSERT_TRUE(strategy.prepare_fastgs_fused_mrnf_hooks(1, false, nullptr, hooks));
    EXPECT_FALSE(hooks.fold.hold_invisible_means);

    std::vector<std::shared_ptr<Camera>> views(1000, make_hull_camera(0, 0, 0, 0));
    strategy.set_training_dataset(std::make_shared<CameraDataset>(std::move(views), DatasetConfig{}));
    ASSERT_TRUE(strategy.persistent_growth());
    // Scaling refine_every via --steps-scaler must NOT turn persistent_growth off on large captures (#4881).
    {
        auto scaled_params = param::OptimizationParameters::mrnf_defaults();
        scaled_params.scale_steps(2.0f); // refine_every=326
        strategy.set_optimization_params(scaled_params);
        EXPECT_TRUE(strategy.persistent_growth());
        scaled_params.refine_every = 1304; // 8x classic cadence
        strategy.set_optimization_params(scaled_params);
        EXPECT_TRUE(strategy.persistent_growth());
        // Restore original recipe params for the rest of the lifecycle checks.
        strategy.set_optimization_params(params);
    }
    ASSERT_TRUE(strategy.prepare_fastgs_fused_mrnf_hooks(1, false, nullptr, hooks));
    EXPECT_TRUE(hooks.fold.hold_invisible_means);
    EXPECT_EQ(strategy.growth_capacity(100), 109);
    EXPECT_EQ(strategy.growth_capacity(1100), 1010);
    EXPECT_DOUBLE_EQ(strategy.peak_half_life_steps(), 1000.0);
    EXPECT_EQ(strategy.exchange_warmup_windows(), 2);

    const size_t n = data.size();
    const auto observe = [&](float error, float mass, float count) {
        strategy._refine_weight_max.fill_(error);
        strategy.visibility_accumulator().fill_(mass);
        strategy._exchange_window_views = Tensor::full({n}, count, Device::CUDA);
        strategy.update_exchange_importance();
    };
    observe(6, 8, 2);
    observe(0, 0, 0);
    EXPECT_FLOAT_EQ(strategy._refine_weight_max.cpu().to_vector()[0], 3);
    EXPECT_EQ(strategy.compute_refine_candidates().count_nonzero(), n);
    observe(0, 8, 2);
    EXPECT_FLOAT_EQ(strategy._refine_weight_max.cpu().to_vector()[0], 1.5f);
    EXPECT_FALSE(strategy.select_exchange_victims(1).is_valid());
    observe(0, 8, 8);
    EXPECT_EQ(strategy.select_exchange_victims(1).numel(), 1u);
    strategy._blend_peak.fill_(0.5f);
    EXPECT_FALSE(strategy.select_exchange_victims(1).is_valid());

    strategy._exchange_free_before_growth = Tensor::zeros_bool({n}, Device::CUDA);
    strategy.record_exchange_births(row_range(1, 2));
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[1], 0);
    EXPECT_FLOAT_EQ(strategy._exchange_view_count.cpu().to_vector()[1], 0);
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[0], 6);

    std::stringstream state(std::ios::in | std::ios::out | std::ios::binary);
    strategy.serialize_trailing_state(state);
    strategy.reset_exchange_state();
    strategy._initial_active = 0;
    strategy.deserialize_trailing_state(state);
    EXPECT_EQ(strategy.growth_capacity(100), 109);
    EXPECT_EQ(strategy._exchange_windows, 4);
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[0], 6);
    EXPECT_FLOAT_EQ(strategy._exchange_view_count.cpu().to_vector()[1], 0);
    auto keep = Tensor::ones_bool({n}, Device::CUDA);
    keep.index_put_(row_range(0, 1), Tensor::zeros_bool({1}, Device::CUDA));
    strategy.compact_splats(keep);
    ASSERT_EQ(strategy._opportunity_error.numel(), n - 1);
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[0], 0);
}

TEST(MRNFStrategyTest, PersistentGrowthIsInvariantToRefineCadenceAndPreservesHistory) {
    auto data = create_mrnf_test_splat_data();
    MRNF strategy(data);
    auto base_params = recipe_test_params(500'000);
    strategy.initialize(base_params);
    EXPECT_FALSE(strategy.persistent_growth()); // missing dataset

    const auto make_views = [](const size_t count) {
        std::vector<std::shared_ptr<Camera>> cams(count, make_hull_camera(0, 0, 0, 0));
        return std::make_shared<CameraDataset>(std::move(cams), DatasetConfig{}, CameraDataset::Split::ALL);
    };

    // Sweep capture sizes and cadences including the old 6027-view 5*refine_every discontinuity (1205 vs 1206 vs 1304).
    for (const size_t view_count : {size_t{50}, size_t{300}, size_t{800}, size_t{801}, size_t{979},
                                    size_t{980}, size_t{1000}, size_t{1500}, size_t{6027}}) {
        strategy.set_training_dataset(make_views(view_count));
        const bool expected_persistent = view_count > 800u;
        const std::array<size_t, 10> cadences{
            1u, 163u, 326u, 489u, 1000u, 1205u, 1206u, 1304u, view_count, 2u * view_count};
        for (const size_t every : cadences) {
            auto p = base_params;
            p.refine_every = every;
            strategy.set_optimization_params(p);
            EXPECT_EQ(strategy.persistent_growth(), expected_persistent)
                << "views=" << view_count << " refine_every=" << every;
            EXPECT_DOUBLE_EQ(strategy.peak_half_life_steps(),
                             expected_persistent ? static_cast<double>(view_count) : 800.0)
                << "views=" << view_count << " refine_every=" << every;
            strategy.ensure_peak_rows();
            FastGSFusedMrnfHooks hooks;
            ASSERT_TRUE(strategy.prepare_fastgs_fused_mrnf_hooks(1, false, nullptr, hooks));
            EXPECT_EQ(hooks.fold.hold_invisible_means, expected_persistent)
                << "views=" << view_count << " refine_every=" << every;
        }
    }

    // Verify exclusions remain intact on large captures (6027 views, refine_every=1304).
    const auto large_ds = make_views(6027u);
    strategy.set_training_dataset(large_ds);
    auto uncapped = base_params;
    uncapped.max_cap = 0;
    uncapped.refine_every = 1304;
    strategy.set_optimization_params(uncapped);
    EXPECT_FALSE(strategy.persistent_growth());

    auto surfel_params = base_params;
    surfel_params.refine_every = 1304;
    surfel_params.use_lidar_priors = true;
    surfel_params.max_flatness_ratio = 0.08f;
    strategy.set_optimization_params(surfel_params);
    EXPECT_FALSE(strategy.persistent_growth());

    // Live cadence change (1x -> 8x steps_scaler: refine_every 163 -> 1304 on 6027 views) must keep
    // persistent_growth ON and preserve accumulated opportunity history instead of resetting it.
    auto p1x = base_params;
    p1x.refine_every = 163;
    strategy.set_optimization_params(p1x);
    ASSERT_TRUE(strategy.persistent_growth());
    const size_t n = data.size();
    strategy._refine_weight_max.fill_(6.0f);
    strategy.visibility_accumulator().fill_(8.0f);
    strategy._exchange_window_views = Tensor::full({n}, 2.0f, Device::CUDA);
    strategy.update_exchange_importance();
    ASSERT_TRUE(strategy._opportunity_error.is_valid());
    ASSERT_EQ(strategy._exchange_windows, 1);
    const float opp_before = strategy._opportunity_error.cpu().to_vector()[0];
    const float imp_before = strategy._exchange_importance_sum.cpu().to_vector()[0];

    auto p8x = p1x;
    p8x.scale_steps(8.0f);
    ASSERT_EQ(p8x.refine_every, 1304u);
    strategy.set_optimization_params(p8x);
    EXPECT_TRUE(strategy.persistent_growth());
    EXPECT_EQ(strategy._exchange_windows, 1);
    ASSERT_TRUE(strategy._opportunity_error.is_valid());
    EXPECT_FLOAT_EQ(strategy._opportunity_error.cpu().to_vector()[0], opp_before);
    EXPECT_FLOAT_EQ(strategy._exchange_importance_sum.cpu().to_vector()[0], imp_before);

    // Full checkpoint round-trip WITH opportunity history at 6027 views, refine_every=1304.
    {
        std::stringstream rt_stream(std::ios::in | std::ios::out | std::ios::binary);
        strategy.serialize_trailing_state(rt_stream);
        auto loaded_data = create_mrnf_test_splat_data();
        MRNF loaded(loaded_data);
        loaded.initialize(p8x);
        loaded.set_training_dataset(large_ds);
        loaded.deserialize_trailing_state(rt_stream);
        auto adopted_data = create_mrnf_test_splat_data();
        MRNF adopted(adopted_data);
        adopted.set_training_dataset(large_ds);
        adopted.initialize(p8x);
        // Normal Trainer startup order (set_training_dataset before initialize) must resolve policy log.
        EXPECT_NE(adopted._last_growth_policy_log.find("views=6027"), std::string::npos);
        EXPECT_NE(adopted._last_growth_policy_log.find("refine_every=1304"), std::string::npos);
        EXPECT_NE(adopted._last_growth_policy_log.find("persistent=true"), std::string::npos);
        adopted.adopt_checkpoint_state(loaded);
        EXPECT_TRUE(adopted.persistent_growth());
        EXPECT_EQ(adopted._exchange_windows, 1);
        ASSERT_TRUE(adopted._opportunity_error.is_valid());
        EXPECT_FLOAT_EQ(adopted._opportunity_error.cpu().to_vector()[0], opp_before);
    }

    // Resuming a 6027-view / refine_every=1304 capture from a legacy v1 checkpoint without opportunity state
    // (as saved before #4881 when 5*refine_every disabled persistence) must cleanly activate persistent growth.
    {
        auto legacy_src_data = create_mrnf_test_splat_data();
        MRNF legacy_src(legacy_src_data);
        legacy_src.initialize(p8x);
        legacy_src.set_training_dataset(make_hull_dataset()); // non-persistent -> no opportunity block
        ASSERT_FALSE(legacy_src.persistent_growth());
        std::stringstream legacy_trailer(std::ios::in | std::ios::out | std::ios::binary);
        legacy_src.serialize_trailing_state(legacy_trailer);

        auto resumed_data = create_mrnf_test_splat_data();
        MRNF resumed(resumed_data);
        resumed.set_training_dataset(large_ds);
        resumed.initialize(p8x);
        resumed.deserialize_trailing_state(legacy_trailer);
        EXPECT_TRUE(resumed.persistent_growth());
        EXPECT_FALSE(resumed._opportunity_error.is_valid());
        resumed._refine_weight_max.fill_(4.0f);
        resumed.visibility_accumulator().fill_(6.0f);
        resumed._exchange_window_views = Tensor::full({resumed_data.size()}, 2.0f, Device::CUDA);
        resumed.update_exchange_importance();
        EXPECT_TRUE(resumed._opportunity_error.is_valid());
        EXPECT_EQ(resumed._exchange_windows, 1);
        EXPECT_FLOAT_EQ(resumed._opportunity_error.cpu().to_vector()[0], 4.0f);
    }

    // Reattaching a dataset after topology freeze must NOT recreate released densification/screen-share buffers.
    strategy._topology_frozen = true;
    data._densification_info = {};
    data._max_screen_share = {};
    strategy.set_training_dataset(large_ds);
    EXPECT_FALSE(data._densification_info.is_valid());
    EXPECT_FALSE(data._max_screen_share.is_valid());
}

// Exchange victims rank by contribution per covering view, floored at 5 % of the training views: 10 over 40
// views (0.25) outranks 20 over 200 (0.1), and 1 seen once ranks as 1 / 5.
TEST(MRNFStrategyTest, GrowthExchangeRanksByContributionPerView) {
    auto data = create_mrnf_test_splat_data();
    MRNF strategy(data);
    strategy.initialize(recipe_test_params(32));
    std::vector<std::shared_ptr<Camera>> cams;
    for (int i = 0; i < 100; ++i)
        cams.push_back(make_hull_camera(i % 2 == 0 ? -1.0f : 1.0f, 0.0f, 0.1f * static_cast<float>(i), i));
    DatasetConfig cfg;
    cfg.test_every = 100'000;
    strategy.set_training_dataset(std::make_shared<CameraDataset>(std::move(cams), cfg, CameraDataset::Split::ALL));
    const size_t n = data.size();
    const std::vector<float> sum{10.0f, 20.0f, 1.0f, 100.0f, 100.0f, 100.0f, 100.0f, 100.0f, 100.0f, 100.0f};
    const std::vector<float> views{40.0f, 200.0f, 1.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    strategy._exchange_importance_sum = Tensor::from_vector(sum, TensorShape({n}), Device::CUDA);
    strategy._exchange_view_count = Tensor::from_vector(views, TensorShape({n}), Device::CUDA);
    strategy._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    strategy._exchange_windows = strategy.exchange_warmup_windows() + 1;
    EXPECT_EQ(selected_rows(strategy.select_exchange_victims(1)), (std::vector<int64_t>{1}));
    EXPECT_EQ(selected_rows(strategy.select_exchange_victims(2)), (std::vector<int64_t>{1, 2}));
    EXPECT_FLOAT_EQ(strategy.exchange_view_floor(), 5.0f);

    // Multi-thousand-view linear walks must cap the view floor at 12 so once-visited walls aren't penalized.
    std::vector<std::shared_ptr<Camera>> walk_cams;
    walk_cams.reserve(600);
    for (int i = 0; i < 600; ++i)
        walk_cams.push_back(make_hull_camera(0.0f, 0.0f, 0.2f * static_cast<float>(i), i));
    strategy.set_training_dataset(
        std::make_shared<CameraDataset>(std::move(walk_cams), cfg, CameraDataset::Split::ALL));
    EXPECT_FLOAT_EQ(strategy.exchange_view_floor(), 12.0f);
}

// Keep covered scales both decays by the row's reach: reach 1 gives the plain decay bit for bit, reach 0
// keeps the scale and decays no opacity, reach 0.5 decays less than the plain decay.
TEST(MRNFStrategyTest, DecayScalesByReach) {
    constexpr size_t n = 4;
    const std::vector<float> opacity{0.3f, -1.2f, 2.0f, 0.0f};
    const std::vector<float> scale{-2.0f, -1.5f, -3.0f, -2.5f, -1.0f, -2.2f, -0.5f, -4.0f, -1.7f, -2.8f, -3.3f, -0.9f};
    const std::vector<float> reach{1.0f, 0.0f, 0.5f, 2.0f};
    auto decay = [&](const Tensor* reach_rows) {
        auto o = Tensor::from_vector(opacity, TensorShape({n}), Device::CUDA);
        auto s = Tensor::from_vector(scale, TensorShape({n, 3}), Device::CUDA);
        mrnf_strategy::launch_mrnf_decay(o.ptr<float>(), s.ptr<float>(), nullptr, 0, 0.01f, 0.02f, 0.2f, n, nullptr,
                                         nullptr, reach_rows != nullptr ? reach_rows->ptr<float>() : nullptr);
        return std::pair{o.cpu().to_vector(), s.cpu().to_vector()};
    };
    const auto reach_rows = Tensor::from_vector(reach, TensorShape({n}), Device::CUDA);
    const auto [plain_o, plain_s] = decay(nullptr);
    const auto [reach_o, reach_s] = decay(&reach_rows);
    for (const size_t row : {size_t{0}, size_t{3}}) {
        EXPECT_EQ(reach_o[row], plain_o[row]);
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(reach_s[row * 3 + d], plain_s[row * 3 + d]);
    }
    for (int d = 0; d < 3; ++d) {
        EXPECT_EQ(reach_s[3 + d], scale[3 + d]);
        EXPECT_LT(reach_s[6 + d], scale[6 + d]);
        EXPECT_GT(reach_s[6 + d], plain_s[6 + d]);
    }
    EXPECT_NEAR(reach_o[1], opacity[1], 1e-5f);
    EXPECT_LT(reach_o[2], opacity[2]);
    EXPECT_GT(reach_o[2], plain_o[2]);
}

// At the cap both children shrink the longest and the smallest axis by 0.60, keep the middle one, and
// take opacity 1 - sqrt(1 - o) so the two composite back to o; below the cap the split is the ordinary
// one (0.5 long, 0.85 width, 0.6x opacity).
TEST(MRNFStrategyTest, SplitAtTheCapConservesTheOpacity) {
    constexpr size_t n = 200;
    const auto raw_of = [](const float alpha) { return std::log(alpha / (1.0f - alpha)); };
    const float expected_cap_opacity = 1.0f - std::sqrt(0.5f);
    struct Case {
        int cap;
        std::array<float, 3> axes; // the unit parents' log scales after the split (longest first, ties by index)
        float opacity;
    };
    for (const auto& [cap, axes, opacity] :
         {Case{200, {std::log(0.60f), std::log(0.60f), 0.0f}, expected_cap_opacity},
          Case{1000, {std::log(0.5f), std::log(0.85f), std::log(0.85f)}, 0.3f}}) {
        SCOPED_TRACE(cap);
        auto data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
        MRNF strategy(data);
        strategy.initialize(recipe_test_params(cap));
        strategy._refine_weight_max = Tensor::ones({n}, Device::CUDA);
        strategy.visibility_accumulator().fill_(1.0f);
        strategy.soft_delete_rows(row_range(n - 2, n)); // 198 of 200 active
        const auto result = strategy.grow_and_split(100, 2, strategy.compute_refine_candidates(), 0);
        ASSERT_EQ(result.replacement_count, 2);
        const auto raw = data.opacity_raw().cpu().to_vector();
        const auto scales = data.scaling_raw().cpu().to_vector();
        size_t children = 0;
        for (size_t row = 0; row < n; ++row) {
            if (scales[3 * row] == 0.0f)
                continue;
            ++children;
            for (int axis = 0; axis < 3; ++axis)
                EXPECT_NEAR(scales[3 * row + axis], axes[axis], 1e-6f) << row << " axis " << axis;
            EXPECT_NEAR(raw[row], raw_of(opacity), 1e-5f) << row;
        }
        EXPECT_EQ(children, 4u);
    }
}

// The conserving split on single rows: the two children composite back to the parent's opacity within 1e-6
// from faint to nearly opaque, the middle axis is kept bit for bit, the longest and the smallest axis (in either
// order of the shorter two) take the factor. Without it the split is the ordinary one.
TEST(MRNFStrategyTest, ConservingSplitCompositesToTheParentOpacity) {
    const std::vector<float> alphas{0.001f, 0.05f, 0.3f, 0.5f, 0.9f, 0.999f};
    const size_t n = alphas.size();
    std::vector<float> raw(n), log_scales(3 * n), rotations(4 * n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        raw[i] = std::log(alphas[i] / (1.0f - alphas[i]));
        const std::array<float, 3> s = i % 2 == 0 ? std::array{-1.0f, -3.0f, -2.0f} : std::array{-2.5f, -0.5f, -4.0f};
        std::copy(s.begin(), s.end(), log_scales.begin() + 3 * i);
        rotations[4 * i] = 1.0f;
    }
    std::vector<int> indices(n);
    for (size_t i = 0; i < n; ++i)
        indices[i] = static_cast<int>(i);
    const auto split_indices = Tensor::from_vector(indices, {n}, Device::CUDA).to(DataType::Int64);
    const auto split = [&](const float conserve_axis_scale) {
        auto positions = Tensor::zeros({n, 3}, Device::CUDA);
        auto quaternions = Tensor::from_vector(rotations, {n, 4}, Device::CUDA);
        auto scales = Tensor::from_vector(log_scales, {n, 3}, Device::CUDA);
        auto sh0 = Tensor::zeros({n, 3}, Device::CUDA);
        auto opacities = Tensor::from_vector(raw, {n}, Device::CUDA);
        auto child_positions = Tensor::empty({n, 3}, Device::CUDA);
        auto child_rotations = Tensor::empty({n, 4}, Device::CUDA);
        auto child_scales = Tensor::empty({n, 3}, Device::CUDA);
        auto child_sh0 = Tensor::empty({n, 3}, Device::CUDA);
        auto child_opacities = Tensor::empty({n}, Device::CUDA);
        kernels::launch_long_axis_split_gaussians_inplace(
            positions.ptr<float>(), quaternions.ptr<float>(), scales.ptr<float>(), sh0.ptr<float>(), nullptr,
            opacities.ptr<float>(), child_positions.ptr<float>(), child_rotations.ptr<float>(),
            child_scales.ptr<float>(), child_sh0.ptr<float>(), nullptr, child_opacities.ptr<float>(),
            split_indices.ptr<int64_t>(), static_cast<int>(n), 0, nullptr, conserve_axis_scale);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(scales.cpu().to_vector(), child_scales.cpu().to_vector());
        EXPECT_EQ(opacities.cpu().to_vector(), child_opacities.cpu().to_vector());
        return std::pair{scales.cpu().to_vector(), opacities.cpu().to_vector()};
    };
    const auto sigmoid = [](const double x) { return 1.0 / (1.0 + std::exp(-x)); };

    const auto [conserved_scales, conserved_raw] = split(0.7f);
    const auto [ordinary_scales, ordinary_raw] = split(0.0f);
    for (size_t i = 0; i < n; ++i) {
        SCOPED_TRACE(alphas[i]);
        const double parent = sigmoid(raw[i]);
        const double child = sigmoid(conserved_raw[i]);
        EXPECT_NEAR(1.0 - (1.0 - child) * (1.0 - child), parent, 1e-6);
        EXPECT_NEAR(sigmoid(ordinary_raw[i]), 0.6 * parent, 1e-6);
        // Row 0, 2, 4: longest 0, smallest 1, middle 2. Row 1, 3, 5: longest 1, smallest 2, middle 0.
        const int longest = i % 2 == 0 ? 0 : 1;
        const int smallest = i % 2 == 0 ? 1 : 2;
        const int middle = i % 2 == 0 ? 2 : 0;
        const float* before = log_scales.data() + 3 * i;
        const float* conserved = conserved_scales.data() + 3 * i;
        const float* ordinary = ordinary_scales.data() + 3 * i;
        EXPECT_NEAR(conserved[longest], before[longest] + std::log(0.7f), 1e-6f);
        EXPECT_NEAR(conserved[smallest], before[smallest] + std::log(0.7f), 1e-6f);
        EXPECT_EQ(conserved[middle], before[middle]);
        EXPECT_NEAR(ordinary[longest], before[longest] + std::log(0.5f), 1e-6f);
        EXPECT_NEAR(ordinary[smallest], before[smallest] + std::log(0.85f), 1e-6f);
        EXPECT_NEAR(ordinary[middle], before[middle] + std::log(0.85f), 1e-6f);
    }
}

// The retire key ranks dead rows (peak < 0.01) first, by peak, then every other row by
// clamp(peak / max(opacity, 0.35), 0, 1): rows with opacity >= 0.35 rank by pure reach while
// fainter front-floating haze cannot outrank an occluded opaque surface behind it.
TEST(MRNFStrategyTest, RetireKeyRanksDeadRowsFirstThenByReach) {
    const auto raw_of = [](const float alpha) { return std::log(alpha / (1.0f - alpha)); };
    const std::vector<float> peak{0.0f, 0.009f, 0.01f, 0.05f, 0.10f, 0.40f, 0.6f};
    const std::vector<float> raw{raw_of(0.9f), raw_of(0.01f), raw_of(0.04f), raw_of(0.9f),
                                 raw_of(0.10f), raw_of(0.40f), raw_of(0.5f)};
    const size_t n = peak.size();
    const auto peak_rows = Tensor::from_vector(peak, TensorShape({n}), Device::CUDA);
    const auto raw_rows = Tensor::from_vector(raw, TensorShape({n}), Device::CUDA);
    auto key = Tensor::empty({n}, Device::CUDA);
    mrnf_strategy::launch_mrnf_retire_key(peak_rows.ptr<float>(), raw_rows.ptr<float>(), 0.01f, n, key.ptr<float>());
    const auto got = key.cpu().to_vector();
    EXPECT_EQ(got[0], -1.0f);
    EXPECT_NEAR(got[1], 0.009f - 1.0f, 1e-7f); // dead although its peak nearly matches its opacity
    EXPECT_NEAR(got[2], 0.01f / 0.35f, 1e-5f); // faint (<0.35) floored at 0.35
    EXPECT_NEAR(got[3], 0.05f / 0.9f, 1e-5f);  // opaque occluded surface ranks by reach
    EXPECT_NEAR(got[4], 0.10f / 0.35f, 1e-5f); // faint unoccluded haze (<0.35) stays below solid wall
    EXPECT_EQ(got[5], 1.0f);                   // semi-opaque (>=0.35) and fully visible keeps reach 1
    EXPECT_EQ(got[6], 1.0f);
}

// From the first refine at the cap, 1.5 % of the live splats retire, tapering to 0 at grow_until_iter:
// among the splats past the 30-render grace, the dead ones (peak blend weight below 0.01) first, then the
// lowest reach. A large splat whose peak stays far below its opacity (covered by others) is kept out of
// the pool; a small covered one is not.
TEST(MRNFStrategyTest, RetireQuotaTakesDeadThenLowestReachAndKeepsLargeCoveredSplats) {
    EXPECT_EQ(MRNF::retire_count(100, -1, 5'000, 1'000), 0u);
    EXPECT_EQ(MRNF::retire_count(100, 100, 5'000, 1'000), 15u);
    EXPECT_EQ(MRNF::retire_count(2'550, 100, 5'000, 1'000), 7u);
    EXPECT_EQ(MRNF::retire_count(5'000, 100, 5'000, 1'000), 0u);

    // Every row has opacity 0.5 and peak 0.5 (reach 1) unless set; `large` rows get a largest axis 7x the median.
    const auto retire_rows = [](const std::vector<std::pair<size_t, float>>& peaks, const std::vector<std::pair<size_t, float>>& alphas,
                                const std::vector<size_t>& large, const std::vector<size_t>& in_grace,
                                std::vector<float>* factor) {
        constexpr size_t n = 200;
        auto data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
        auto scales = data.scaling_raw().cpu().to_vector();
        for (const size_t row : large)
            scales[3 * row] = std::log(7.0f);
        data.scaling_raw().copy_(Tensor::from_vector(scales, TensorShape({n, 3}), Device::CUDA));
        std::vector<float> raw(n, 0.0f);
        for (const auto& [row, alpha] : alphas)
            raw[row] = std::log(alpha / (1.0f - alpha));
        data.opacity_raw().copy_(Tensor::from_vector(raw, TensorShape({n, 1}), Device::CUDA));
        MRNF strategy(data);
        strategy.initialize(recipe_test_params(static_cast<int>(n)));
        strategy.ensure_peak_rows();
        std::vector<float> peak(n, 0.5f), renders(n, 100.0f);
        for (const auto& [row, p] : peaks)
            peak[row] = p;
        for (const size_t row : in_grace)
            renders[row] = 29.0f;
        strategy._blend_peak.copy_(Tensor::from_vector(peak, TensorShape({n}), Device::CUDA));
        strategy._renders.copy_(Tensor::from_vector(renders, TensorShape({n}), Device::CUDA));
        auto prune = Tensor::zeros_bool({n}, Device::CUDA);
        strategy.update_covered_size_floor(prune);
        *factor = strategy.covered_factor().cpu().to_vector();
        EXPECT_EQ(strategy.mark_retirees(100, prune), 3u); // 1.5 % of 200
        EXPECT_EQ(strategy._retire_first_iter, 100);
        std::vector<int64_t> rows;
        const auto mask = prune.to(DataType::Float32).cpu().to_vector();
        for (size_t i = 0; i < n; ++i)
            if (mask[i] != 0.0f)
                rows.push_back(static_cast<int64_t>(i));
        return rows;
    };
    // Rows 50..79 have rising peaks (50 the faintest), rows 50..54 are within the grace.
    std::vector<std::pair<size_t, float>> rising;
    for (size_t i = 50; i < 80; ++i)
        rising.emplace_back(i, 0.001f * static_cast<float>(i - 49));
    const std::vector<size_t> grace{50, 51, 52, 53, 54};
    std::vector<float> factor;
    EXPECT_EQ(retire_rows(rising, {}, {}, grace, &factor), (std::vector<int64_t>{55, 56, 57}));
    EXPECT_EQ(retire_rows(rising, {}, {55}, grace, &factor), (std::vector<int64_t>{56, 57, 58}));
    EXPECT_LT(factor[55], 0.5f);
    EXPECT_EQ(factor[56], 1.0f);
    // Past the dead row 10, the lowest key goes (12: 0.05/0.9=0.0556, 11: 0.02/0.35=0.0571);
    // a visible row at or above the 0.35 floor (13: 0.35 of 0.35 -> key 1.0) stays.
    EXPECT_EQ(retire_rows({{10, 0.005f}, {11, 0.02f}, {12, 0.05f}, {13, 0.35f}}, {{11, 0.04f}, {12, 0.9f}, {13, 0.35f}},
                          {}, {}, &factor),
              (std::vector<int64_t>{10, 11, 12}));
    // Faint front haze (13: peak=0.10, op=0.10 -> key 0.286) retires ahead of a partially occluded
    // opaque surface behind it (14: peak=0.72, op=0.90 -> reach 0.80).
    EXPECT_EQ(retire_rows({{10, 0.005f}, {11, 0.02f}, {12, 0.05f}, {13, 0.10f}, {14, 0.72f}},
                          {{11, 0.04f}, {12, 0.9f}, {13, 0.10f}, {14, 0.9f}}, {}, {}, &factor),
              (std::vector<int64_t>{10, 11, 12}));
    EXPECT_EQ(retire_rows({{10, 0.005f}, {12, 0.05f}, {13, 0.10f}, {14, 0.72f}},
                          {{12, 0.9f}, {13, 0.10f}, {14, 0.9f}}, {}, {}, &factor),
              (std::vector<int64_t>{10, 12, 13}));
}

// MRNF asks for rendered-only shape regularizers.
TEST(MRNFStrategyTest, AsksForRenderedOnlyRegularizers) {
    auto data = create_mrnf_test_splat_data();
    MRNF strategy(data);
    strategy.initialize(recipe_test_params(32));
    EXPECT_TRUE(strategy.regularize_rendered_only());
}

TEST(MRNFStrategyTest, SparseEdgeScoreAccumulationMatchesDense) {
    constexpr size_t n = 4099;
    auto dense_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    auto sparse_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    dense_data.set_frozen_ranges({{100, 140}});
    sparse_data.set_frozen_ranges({{100, 140}});

    auto params = recipe_test_params(static_cast<int>(n));
    params.use_edge_map = true;
    params.start_refine = 10;
    params.stop_refine = 1000;

    MRNF dense_strat(dense_data);
    MRNF sparse_strat(sparse_data);
    dense_strat.initialize(params);
    sparse_strat.initialize(params);

    for (int step = 0; step < 3; ++step) {
        const int iter = 20 + step;
        auto dense_scratch = dense_strat.edge_score_scratch(iter);
        auto sparse_scratch = sparse_strat.edge_score_scratch(iter);
        ASSERT_TRUE(dense_scratch.is_valid());
        ASSERT_TRUE(sparse_scratch.is_valid());

        std::vector<float> host_scores(n, 0.0f);
        std::vector<int> visible;
        for (size_t i = 0; i < n; ++i) {
            if ((i + static_cast<size_t>(step) * 7) % 5 == 0) {
                visible.push_back(static_cast<int>(i));
                if (i % 15 == 0) {
                    host_scores[i] = 0.0f;
                } else if (i % 25 == 0) {
                    host_scores[i] = -0.25f;
                } else if (i == 50) {
                    host_scores[i] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    host_scores[i] = 0.05f + 0.01f * static_cast<float>((i * 13 + step * 3) % 97);
                }
            }
        }
        // Step 2: test all-zero visible scores (median == 0 branch)
        if (step == 2) {
            std::fill(host_scores.begin(), host_scores.end(), 0.0f);
        }

        const auto scores_gpu = Tensor::from_vector(host_scores, TensorShape({n}), Device::CUDA);
        dense_scratch.copy_(scores_gpu);
        sparse_scratch.copy_(scores_gpu);

        const auto vis_gpu = Tensor::from_vector(visible, TensorShape({visible.size()}), Device::CUDA);
        dense_strat.on_edge_score_accumulated(iter);
        sparse_strat.on_edge_score_accumulated_sparse(
            iter, reinterpret_cast<const uint32_t*>(vis_gpu.ptr<int32_t>()), visible.size(), nullptr);

        // Verify sparse path leaves scratch zeroed and marked clean.
        EXPECT_TRUE(sparse_strat._edge_view_scores_clean);
        const auto sparse_scratch_after = sparse_strat._edge_view_scores.cpu().to_vector();
        for (size_t i = 0; i < n; ++i) {
            EXPECT_EQ(sparse_scratch_after[i], 0.0f) << "step=" << step << " row=" << i;
        }

        const auto dense_sum = dense_strat._edge_score_sum.cpu().to_vector();
        const auto sparse_sum = sparse_strat._edge_score_sum.cpu().to_vector();
        ASSERT_EQ(dense_sum.size(), sparse_sum.size());
        for (size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(sparse_sum[i], dense_sum[i], 1e-6f) << "step=" << step << " row=" << i;
        }
    }
}

TEST(MRNFStrategyTest, SparseStepStatsFoldMatchesDenseAcrossSteps) {
    constexpr size_t n = 1029;
    auto dense_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    auto sparse_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    dense_data.set_frozen_ranges({{20, 45}});
    sparse_data.set_frozen_ranges({{20, 45}});

    auto params = recipe_test_params(static_cast<int>(n));
    params.start_refine = 10;
    params.stop_refine = 500;
    params.grow_until_iter = 500;

    MRNF dense_strat(dense_data);
    MRNF sparse_strat(sparse_data);
    dense_strat.initialize(params);
    sparse_strat.initialize(params);
    dense_strat.ensure_peak_rows();
    sparse_strat.ensure_peak_rows();
    dense_strat.ensure_densification_info_shape();
    sparse_strat.ensure_densification_info_shape();

    for (int step = 0; step < 12; ++step) {
        const int backward_iter = 20 + step;
        const int fold_iter = backward_iter + 1;

        std::vector<float> row0(n, 0.0f), row1(n, 0.0f), step_peak(n, 0.0f);
        std::vector<int> visible;
        if (step != 5) { // step 5 exercises zero-visible decay
            for (size_t i = 0; i < n; ++i) {
                if ((i + static_cast<size_t>(step) * 11) % 4 == 0) {
                    visible.push_back(static_cast<int>(i));
                    row0[i] = (i % 8 == 0) ? 0.0f : (0.1f + 0.02f * static_cast<float>((i + step) % 19));
                    row1[i] = (i % 12 == 0) ? 0.0f : (0.05f + 0.03f * static_cast<float>((i * 3 + step) % 23));
                    step_peak[i] = (i % 16 == 0) ? 0.0f : (0.01f * static_cast<float>((i * 5 + step * 7) % 91));
                }
            }
        }

        const auto row0_gpu = Tensor::from_vector(row0, TensorShape({1, n}), Device::CUDA);
        const auto row1_gpu = Tensor::from_vector(row1, TensorShape({1, n}), Device::CUDA);
        const auto peak_gpu = Tensor::from_vector(step_peak, TensorShape({n}), Device::CUDA);

        dense_data._densification_info.slice(0, 0, 1).copy_(row0_gpu);
        dense_data._densification_info.slice(0, 1, 2).copy_(row1_gpu);
        dense_strat._step_blend_peak.copy_(peak_gpu);

        sparse_data._densification_info.slice(0, 0, 1).copy_(row0_gpu);
        sparse_data._densification_info.slice(0, 1, 2).copy_(row1_gpu);
        sparse_strat._step_blend_peak.copy_(peak_gpu);

        // Dense sequence (as executed in post_backward(fold_iter))
        dense_strat.fold_step_stats_dense(fold_iter);

        // Sparse sequence
        const auto vis_gpu = visible.empty()
                                 ? Tensor::empty({1}, Device::CUDA, DataType::Int32)
                                 : Tensor::from_vector(visible, TensorShape({visible.size()}), Device::CUDA);
        const bool folded = sparse_strat.fold_step_stats_sparse(
            backward_iter,
            reinterpret_cast<const uint32_t*>(vis_gpu.ptr<int32_t>()),
            visible.size(),
            nullptr);
        ASSERT_TRUE(folded);
    }

    // Flush via for_each_gaussian_row (same contract as Morton reorder / refine)
    dense_strat.for_each_gaussian_row([](Tensor&) {});
    EXPECT_DOUBLE_EQ(dense_strat._blend_peak_scale, 1.0);
    sparse_strat.for_each_gaussian_row([](Tensor&) {});
    EXPECT_DOUBLE_EQ(sparse_strat._blend_peak_scale, 1.0);

    const auto dense_err = dense_strat._refine_weight_max.cpu().to_vector();
    const auto sparse_err = sparse_strat._refine_weight_max.cpu().to_vector();
    const auto dense_info = dense_data._densification_info.cpu().to_vector();
    const auto sparse_info = sparse_data._densification_info.cpu().to_vector();
    const auto dense_peak = dense_strat._blend_peak.cpu().to_vector();
    const auto sparse_peak = sparse_strat._blend_peak.cpu().to_vector();
    const auto dense_step_peak = dense_strat._step_blend_peak.cpu().to_vector();
    const auto sparse_step_peak = sparse_strat._step_blend_peak.cpu().to_vector();
    const auto dense_renders = dense_strat._renders.cpu().to_vector();
    const auto sparse_renders = sparse_strat._renders.cpu().to_vector();

    for (size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(sparse_err[i], dense_err[i], 1e-6f) << "err row=" << i;
        EXPECT_NEAR(sparse_peak[i], dense_peak[i], 1e-5f) << "peak row=" << i;
        EXPECT_EQ(sparse_step_peak[i], 0.0f) << "step_peak row=" << i;
        EXPECT_EQ(dense_step_peak[i], 0.0f);
        EXPECT_EQ(sparse_renders[i], dense_renders[i]) << "renders row=" << i;
    }
    ASSERT_EQ(dense_info.size(), sparse_info.size());
    for (size_t i = 0; i < dense_info.size(); ++i) {
        EXPECT_NEAR(sparse_info[i], dense_info[i], 1e-6f) << "info idx=" << i;
    }
    if (dense_strat._exchange_window_views.is_valid()) {
        ASSERT_TRUE(sparse_strat._exchange_window_views.is_valid());
        const auto d_ex = dense_strat._exchange_window_views.cpu().to_vector();
        const auto s_ex = sparse_strat._exchange_window_views.cpu().to_vector();
        ASSERT_EQ(d_ex.size(), s_ex.size());
        for (size_t i = 0; i < d_ex.size(); ++i) {
            EXPECT_EQ(s_ex[i], d_ex[i]) << "exchange_window_views row=" << i;
        }
    }
}

TEST(MRNFStrategyTest, NoiseInjectionEarlyExitMatchesThreshold) {
    constexpr size_t n = 256;
    const float lr_mean = 1.6e-4f;
    const float noise_weight = 5e5f;
    const float median_scale = 0.25f;
    const float scale = lr_mean * noise_weight;
    const float min_factor = 1e-12f / scale;
    const float max_p = 1.0f - std::pow(min_factor, 1.0f / 150.0f);
    const float max_logit = std::log(max_p / (1.0f - max_p));

    std::vector<float> raw_opac(n);
    std::vector<float> vis(n, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        if (i < 64) {
            raw_opac[i] = -6.0f + 0.1f * static_cast<float>(i);
        } else if (i < 128) {
            // Sweep tightly across the max_logit boundary
            raw_opac[i] = max_logit + (static_cast<float>(i) - 96.0f) * 1e-3f;
        } else if (i < 192) {
            // Well above max_logit (fast early exit)
            raw_opac[i] = max_logit + 0.5f + 0.1f * static_cast<float>(i - 128);
        } else {
            raw_opac[i] = -2.0f;
            vis[i] = 0.0f; // invisible
        }
    }
    raw_opac[0] = std::numeric_limits<float>::quiet_NaN();
    raw_opac[1] = std::numeric_limits<float>::infinity();
    raw_opac[2] = -std::numeric_limits<float>::infinity();

    auto means = Tensor::zeros({n, 3}, Device::CUDA);
    const auto opac_gpu = Tensor::from_vector(raw_opac, TensorShape({n}), Device::CUDA);
    const auto vis_gpu = Tensor::from_vector(vis, TensorShape({n}), Device::CUDA);

    mrnf_strategy::launch_mrnf_noise_injection(
        means.ptr<float>(), opac_gpu.ptr<float>(), vis_gpu.ptr<float>(),
        nullptr, 0, lr_mean, noise_weight, median_scale, n, 12345ULL);

    const auto out = means.cpu().to_vector();
    // Low-opacity visible rows must receive non-zero noise; high-opacity / invisible / NaN / +inf rows must stay 0.
    int nonzero_low = 0;
    for (size_t i = 0; i < n; ++i) {
        const float mag = std::abs(out[3 * i]) + std::abs(out[3 * i + 1]) + std::abs(out[3 * i + 2]);
        if (i == 0 || i == 1 || i >= 192 || (i >= 128 && i < 192)) {
            EXPECT_EQ(mag, 0.0f) << "row=" << i << " raw_opac=" << raw_opac[i];
        } else if (raw_opac[i] < max_logit - 0.05f && vis[i] > 0.0f) {
            if (mag > 0.0f) {
                ++nonzero_low;
            }
        }
    }
    EXPECT_GT(nonzero_low, 30);

    // Zero scale early return must leave means untouched.
    auto means_zero = Tensor::ones({n, 3}, Device::CUDA);
    mrnf_strategy::launch_mrnf_noise_injection(
        means_zero.ptr<float>(), opac_gpu.ptr<float>(), vis_gpu.ptr<float>(),
        nullptr, 0, 0.0f, noise_weight, median_scale, n, 12345ULL);
    const auto out_zero = means_zero.cpu().to_vector();
    for (float v : out_zero) {
        EXPECT_EQ(v, 1.0f);
    }
}

TEST(MRNFStrategyTest, KeepCoveredRequiresOpaqueBackingFloor) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    // Row 0: large translucent (op=0.20 < 0.35) -> NOT protected (1.0).
    // Row 1: large opaque covered backing (op=0.60 >= 0.35, reach < 0.5) -> protected (0.01/0.60).
    // Row 2: large opaque high reach -> 1.0.  Row 3: small opaque covered -> 1.0.
    const auto peak = Tensor::from_vector(std::vector<float>{0.01f, 0.01f, 0.50f, 0.01f}, {4}, Device::CUDA);
    const auto renders = Tensor::full({4}, 100.0f, Device::CUDA);
    const auto raw_op = Tensor::from_vector(
        std::vector<float>{raw_of(0.20f), raw_of(0.60f), raw_of(0.60f), raw_of(0.60f)}, {4}, Device::CUDA);
    const auto scales = Tensor::from_vector(
        std::vector<float>{std::log(7.0f), 0, 0, std::log(7.0f), 0, 0, std::log(7.0f), 0, 0, std::log(2.0f), 0, 0},
        {4, 3}, Device::CUDA);
    auto factor = Tensor::empty({4}, Device::CUDA);
    mrnf_strategy::launch_mrnf_covered_factor(
        peak.ptr<float>(), renders.ptr<float>(), raw_op.ptr<float>(), scales.ptr<float>(),
        30.0f, 0.5f, std::log(6.0f), 4, factor.ptr<float>());
    const auto f = factor.cpu().to_vector();
    EXPECT_FLOAT_EQ(f[0], 1.0f);
    EXPECT_NEAR(f[1], 0.01f / 0.60f, 1e-5f);
    EXPECT_FLOAT_EQ(f[2], 1.0f);
    EXPECT_FLOAT_EQ(f[3], 1.0f);
}

TEST(MRNFStrategyTest, StopRefineAndFinalIterationPruneSweeps) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    auto splat_data = create_mrnf_test_splat_data(8, 0);
    std::vector<float> o_host(8, raw_of(0.50f));
    o_host[0] = raw_of(0.002f); // < 1/255: pruned at stop_refine
    o_host[1] = raw_of(0.03f);  // in [1/255, 0.04): kept at stop_refine (renders=0) AND preserved at final polish
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {8, 1}, Device::CUDA));

    MRNF strategy(splat_data);
    auto opt = vanilla_mrnf_params();
    opt.iterations = 4000;
    opt.start_refine = 100;
    opt.stop_refine = 3500;
    opt.refine_every = 100;
    opt.max_cap = 32;
    strategy.initialize(opt);
    splat_data._densification_info.zero_();

    RenderOutput unused;
    strategy.post_backward(3500, unused);
    auto del = splat_data.deleted().cpu().to_vector_bool();
    EXPECT_TRUE(del[0]);
    for (size_t i = 1; i < 8; ++i)
        EXPECT_FALSE(del[i]);

    // A row that decays below hard sub-raster opacity (< 1/255) during polish is still pruned at final step,
    // while valid low-opacity backing splats [1/255, 0.04) are preserved because refill is no longer available.
    o_host[2] = raw_of(0.001f);
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {8, 1}, Device::CUDA));

    EXPECT_TRUE(strategy.is_refining(4000));
    strategy.post_backward(4000, unused);
    del = splat_data.deleted().cpu().to_vector_bool();
    EXPECT_TRUE(del[0]);
    EXPECT_FALSE(del[1]);
    EXPECT_TRUE(del[2]);
    for (size_t i = 3; i < 8; ++i)
        EXPECT_FALSE(del[i]);
}

TEST(MRNFStrategyTest, CheckpointRoundTripPreservesPeakEvidenceAndSkyboxAfterSolid) {
    constexpr int n = 8;
    auto splat = create_mrnf_test_splat_data(n, 0);
    param::TrainingParameters params;
    params.optimization = vanilla_mrnf_params();
    params.optimization.iterations = 3000;
    params.optimization.max_cap = 32;
    params.optimization.bg_mode = param::BackgroundMode::SolidColor;

    MRNF strategy(splat);
    strategy.initialize(params.optimization);
    strategy.ensure_peak_rows();
    const std::vector<float> raw_peaks = {0.10f, 0.20f, 0.30f, 0.40f, 0.50f, 0.60f, 0.70f, 0.80f};
    const std::vector<float> renders = {1.0f, 5.0f, 12.0f, 35.0f, 40.0f, 60.0f, 0.0f, 100.0f};
    strategy._blend_peak.copy_(Tensor::from_vector(raw_peaks, {size_t{n}}, Device::CUDA));
    strategy._renders.copy_(Tensor::from_vector(renders, {size_t{n}}, Device::CUDA));
    strategy._blend_peak_scale = 0.5;
    strategy._retire_first_iter = 1200;

    BackgroundSH skybox(3);
    std::vector<float> coeffs(48, 0.0f);
    coeffs[0] = 0.42f;
    coeffs[1] = -0.17f;
    coeffs[2] = 0.31f;
    skybox.set_coefficient_values(coeffs);
    skybox.step();
    skybox.step();
    const auto saved_sky_values = skybox.values().to_vector();

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    const auto saved = serialize_checkpoint(
        stream, 1500, strategy, params, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &skybox);
    ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

    // Appearance fast-skip cursor and fast skybox peek read the checkpoint even under SolidColor.
    stream.clear();
    stream.seekg(0);
    ASSERT_TRUE(load_checkpoint_appearance(stream, saved->bytes));
    stream.clear();
    stream.seekg(0);
    const auto header = load_checkpoint_header(stream, saved->bytes);
    ASSERT_TRUE(header);
    const auto sky_snap = load_checkpoint_skybox(stream, saved->bytes, *header);
    ASSERT_TRUE(sky_snap.has_value());
    EXPECT_FLOAT_EQ(sky_snap->coeffs[0], saved_sky_values[0]);

    // Full load restores flushed _blend_peak, _renders, _retire_first_iter, and skybox.
    auto restored_splat = create_mrnf_test_splat_data(n, 0);
    MRNF restored(restored_splat);
    restored.initialize(params.optimization);
    param::TrainingParameters restored_params = params;
    BackgroundSH restored_sky(0);
    stream.clear();
    stream.seekg(0);
    const auto loaded_iter = load_checkpoint(stream, saved->bytes, restored, restored_params, nullptr, nullptr, nullptr,
                                             {}, "mem_ckpt", nullptr, nullptr, nullptr, nullptr, &restored_sky);
    ASSERT_TRUE(loaded_iter);
    EXPECT_EQ(*loaded_iter, 1500);
    EXPECT_EQ(restored._retire_first_iter, 1200);
    EXPECT_DOUBLE_EQ(restored._blend_peak_scale, 1.0);
    const auto r_peaks = restored._blend_peak.cpu().to_vector();
    const auto r_renders = restored._renders.cpu().to_vector();
    for (size_t i = 0; i < size_t{n}; ++i) {
        EXPECT_NEAR(r_peaks[i], raw_peaks[i] * 0.5f, 1e-6f);
        EXPECT_FLOAT_EQ(r_renders[i], renders[i]);
    }
    EXPECT_EQ(restored_sky.step_count(), 2);
    EXPECT_EQ(restored_sky.values().to_vector(), saved_sky_values);

    // Oversized (>4096 B) trailing skybox block length is rejected safely.
    const uint64_t trail = header->params_json_offset + header->params_json_size;
    std::string oversized = stream.str();
    const uint64_t bogus_len = 8192;
    oversized.resize(trail + sizeof(uint32_t) + sizeof(uint64_t) + bogus_len, '\0');
    std::memcpy(oversized.data() + trail + sizeof(uint32_t), &bogus_len, sizeof(bogus_len));
    std::istringstream bad_stream(oversized, std::ios::binary);
    EXPECT_FALSE(load_checkpoint_skybox(bad_stream, oversized.size(), *header).has_value());
}

// Builds that predate the peak rows read MRNF sections up to version 3, and their appearance reader walks the
// section to reach the grid. The peak rows go in the trailing strategy block; version 4 sections still load.
TEST(MRNFStrategyTest, CheckpointSectionStaysReadableByOlderBuilds) {
    constexpr int n = 8;
    auto splat = create_mrnf_test_splat_data(n, 0);
    auto opt = vanilla_mrnf_params();
    opt.iterations = 3000;
    opt.max_cap = 32;

    MRNF strategy(splat);
    strategy.initialize(opt);
    strategy.ensure_peak_rows();
    const std::vector<float> peaks = {0.10f, 0.20f, 0.30f, 0.40f, 0.50f, 0.60f, 0.70f, 0.80f};
    const std::vector<float> renders = {1.0f, 5.0f, 12.0f, 35.0f, 40.0f, 60.0f, 0.0f, 100.0f};
    strategy._blend_peak.copy_(Tensor::from_vector(peaks, {size_t{n}}, Device::CUDA));
    strategy._renders.copy_(Tensor::from_vector(renders, {size_t{n}}, Device::CUDA));
    strategy._retire_first_iter = 1200;

    std::stringstream section(std::ios::in | std::ios::out | std::ios::binary);
    strategy.serialize(section);
    std::string bytes = section.str();
    uint32_t version = 0;
    std::memcpy(&version, bytes.data() + sizeof(uint32_t), sizeof(version));
    EXPECT_EQ(version, 3u);

    // A version 4 section ends with the trailing state's fields (without its version).
    std::stringstream trailing(std::ios::in | std::ios::out | std::ios::binary);
    strategy.serialize_trailing_state(trailing);
    bytes += trailing.str().substr(sizeof(uint32_t));
    const uint32_t legacy_version = 4;
    std::memcpy(bytes.data() + sizeof(uint32_t), &legacy_version, sizeof(legacy_version));

    auto restored_splat = create_mrnf_test_splat_data(n, 0);
    MRNF restored(restored_splat);
    restored.initialize(opt);
    std::istringstream legacy(bytes, std::ios::binary);
    restored.deserialize(legacy);
    EXPECT_EQ(legacy.peek(), std::char_traits<char>::eof());
    EXPECT_EQ(restored._retire_first_iter, 1200);
    EXPECT_EQ(restored._blend_peak.cpu().to_vector(), peaks);
    EXPECT_EQ(restored._renders.cpu().to_vector(), renders);

    // Non-zero SERV signed evidence round-trips through trailing state and rebinds to optimizer (P1-3).
    std::vector<float> se_vals(static_cast<size_t>(n) * lfs::training::signed_evidence::kStateStride, 0.0f);
    for (int k = 0; k < 5; ++k)
        lfs::training::signed_evidence::observe_opacity_gradient(se_vals.data(), -1e-3f, k);
    strategy._signed_evidence = Tensor::from_vector(
        se_vals, {size_t{n}, static_cast<size_t>(lfs::training::signed_evidence::kStateStride)}, Device::CUDA);
    std::stringstream trailing_se(std::ios::in | std::ios::out | std::ios::binary);
    strategy.serialize_trailing_state(trailing_se);
    auto restored_se_splat = create_mrnf_test_splat_data(n, 0);
    MRNF restored_se(restored_se_splat);
    restored_se.initialize(opt);
    std::istringstream trailing_in(trailing_se.str(), std::ios::binary);
    restored_se.deserialize_trailing_state(trailing_in);
    ASSERT_TRUE(restored_se._signed_evidence.is_valid());
    EXPECT_EQ(restored_se._signed_evidence.cpu().to_vector(), se_vals);
    EXPECT_TRUE(restored_se.get_optimizer().signed_evidence().is_valid());

    // Legacy v1 6-column signed evidence trailer must be ignored cleanly without throwing.
    {
        std::stringstream legacy_v1(std::ios::in | std::ios::out | std::ios::binary);
        strategy._signed_evidence = {};
        strategy.serialize_trailing_state(legacy_v1);
        const uint32_t tag = 0x53455631u; // "SEV1"
        const uint32_t v1 = 1u;
        const auto legacy_tensor = Tensor::ones({size_t{n}, size_t{6}}, Device::CPU);
        legacy_v1.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
        legacy_v1.write(reinterpret_cast<const char*>(&v1), sizeof(v1));
        legacy_v1 << legacy_tensor;

        auto restored_v1_splat = create_mrnf_test_splat_data(n, 0);
        MRNF restored_v1(restored_v1_splat);
        restored_v1.initialize(opt);
        std::istringstream v1_in(legacy_v1.str(), std::ios::binary);
        EXPECT_NO_THROW(restored_v1.deserialize_trailing_state(v1_in));
        EXPECT_FALSE(restored_v1._signed_evidence.is_valid());
    }
}

TEST(MRNFStrategyTest, DeadGhostRecyclingPrunesLowPeakGhostsAndSparesTwigsNewbornsAndWalls) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    constexpr size_t n = 8;
    auto splat_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    // 0,1: dead ghosts (op<0.04, eff_peak<0.04, renders>=30); 2,3: newborn/unrendered;
    // 4: faint AA twig (eff_peak=0.05>=0.04); 5,6: >=0.04 backing/wall; 7: <1/255 always pruned.
    splat_data.opacity_raw().copy_(Tensor::from_vector(
        std::vector<float>{raw_of(0.025f), raw_of(0.03f), raw_of(0.02f), raw_of(0.02f),
                           raw_of(0.03f), raw_of(0.05f), raw_of(0.80f), raw_of(0.002f)},
        {n, 1}, Device::CUDA));

    MRNF strategy(splat_data);
    auto opt = vanilla_mrnf_params();
    opt.iterations = 4000;
    opt.start_refine = 100;
    opt.stop_refine = 3500;
    opt.refine_every = 100;
    opt.max_cap = 32;
    strategy.initialize(opt);
    strategy.ensure_peak_rows();

    const std::vector<float> raw_peaks{0.02f, 0.06f, 0.01f, 0.0f, 0.10f, 0.002f, 0.80f, 0.0f};
    const std::vector<float> renders{35.0f, 30.0f, 29.0f, 0.0f, 80.0f, 80.0f, 80.0f, 0.0f};
    strategy._blend_peak.copy_(Tensor::from_vector(raw_peaks, {n}, Device::CUDA));
    strategy._renders.copy_(Tensor::from_vector(renders, {n}, Device::CUDA));
    strategy._blend_peak_scale = 0.5;

    EXPECT_EQ(strategy.build_prune_mask(2999).cpu().to_vector_bool(),
              (std::vector<bool>{false, false, false, false, false, false, false, true}));
    EXPECT_EQ(strategy.build_prune_mask(3000).cpu().to_vector_bool(),
              (std::vector<bool>{true, true, false, false, false, false, false, true}));
    EXPECT_DOUBLE_EQ(strategy._blend_peak_scale, 1.0);

    strategy._blend_peak.copy_(Tensor::from_vector(raw_peaks, {n}, Device::CUDA));
    strategy._blend_peak_scale = 0.5;
    RenderOutput dummy_out;
    strategy.post_backward(static_cast<int>(opt.stop_refine), dummy_out);
    EXPECT_EQ(splat_data.deleted().cpu().to_vector_bool(),
              (std::vector<bool>{true, true, false, false, false, false, false, true}));
}

TEST(MRNFStrategyTest, CellCoverageGuardProtectsOccupiedCellsAndAllowsFloaters) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    // 8 splats across 2 cells (one at origin, one 500m away to verify 21-bit packed cell keys):
    // Cell A (0,0,0):
    //   0, 1: opaque raw-support surfels (at floor K=2 -> NEITHER may be evicted)
    //   2:    off-surface floater (!raw_support) in Cell A -> MUST be accepted
    //   3:    transparent raw-support splat (op=0.05 < 0.15) in Cell A -> MUST be accepted
    // Cell B (500, 0, 0):
    //   4, 5, 6, 7: 4 opaque raw-support surfels (s_tan=0.05m -> area ~0.00785 m^2 each)
    //               With min_cell_count=2 and min_cell_area_m2=0.00736 (1.15 * 0.08^2),
    //               at most 2 of 4 may be accepted so >= 2 survive!
    constexpr size_t n = 8;
    const float ls_tan = std::log(0.05f);
    const float ls_nrm = std::log(0.004f);
    const std::vector<float> means_h = {
        0.02f,
        0.02f,
        0.02f,
        0.03f,
        0.03f,
        0.02f,
        0.02f,
        0.02f,
        0.03f,
        0.03f,
        0.02f,
        0.02f,
        500.02f,
        0.02f,
        0.02f,
        500.03f,
        0.02f,
        0.02f,
        500.02f,
        0.03f,
        0.02f,
        500.03f,
        0.03f,
        0.02f,
    };
    std::vector<float> scales_h;
    scales_h.reserve(n * 3);
    for (size_t i = 0; i < n; ++i) {
        scales_h.push_back(ls_tan);
        scales_h.push_back(ls_tan);
        scales_h.push_back(ls_nrm);
    }
    const std::vector<float> op_h = {
        raw_of(0.95f),
        raw_of(0.95f),
        raw_of(0.95f),
        raw_of(0.05f),
        raw_of(0.95f),
        raw_of(0.95f),
        raw_of(0.95f),
        raw_of(0.95f),
    };
    const std::vector<bool> raw_sup_h = {true, true, false, true, true, true, true, true};
    const std::vector<bool> free_h(n, false);
    const std::vector<bool> pruned_h(n, false);

    const Tensor means = Tensor::from_vector(means_h, {n, 3}, Device::CUDA);
    const Tensor log_scales = Tensor::from_vector(scales_h, {n, 3}, Device::CUDA);
    const Tensor raw_op = Tensor::from_vector(op_h, {n}, Device::CUDA);
    const Tensor raw_sup = Tensor::from_vector(raw_sup_h, {n}, Device::CUDA);
    const Tensor free_mask = Tensor::from_vector(free_h, {n}, Device::CUDA);
    const Tensor pruned = Tensor::from_vector(pruned_h, {n}, Device::CUDA);

    // Candidate victims: all 8 rows in order.
    Tensor cands_cpu = Tensor::empty({n}, Device::CPU, DataType::Int64);
    for (size_t i = 0; i < n; ++i)
        cands_cpu.ptr<int64_t>()[i] = static_cast<int64_t>(i);
    const Tensor cands = cands_cpu.cuda();
    Tensor accepted = Tensor::zeros({n}, Device::CUDA, DataType::Bool);

    mrnf_strategy::launch_filter_victims_by_cell_coverage(
        means.ptr<float>(), log_scales.ptr<float>(), raw_op.ptr<float>(),
        raw_sup.ptr<bool>(), free_mask.ptr<bool>(), pruned.ptr<bool>(),
        n, cands.ptr<int64_t>(), n,
        /*cell_size=*/0.08f, /*min_cell_count=*/2, /*min_cell_area_m2=*/1.15f * 0.08f * 0.08f,
        accepted.ptr<bool>());
    cudaDeviceSynchronize();

    const auto acc_h = accepted.cpu().to_vector_bool();
    // Cell A: rows 0 & 1 MUST be protected (at K=2 floor); rows 2 (floater) & 3 (transparent) accepted.
    EXPECT_FALSE(acc_h[0]);
    EXPECT_FALSE(acc_h[1]);
    EXPECT_TRUE(acc_h[2]);
    EXPECT_TRUE(acc_h[3]);

    // Cell B (500m away): at most 2 of 4 accepted so >= 2 opaque surfels always survive!
    int cell_b_accepted = 0;
    for (size_t i = 4; i < 8; ++i)
        cell_b_accepted += acc_h[i] ? 1 : 0;
    EXPECT_EQ(cell_b_accepted, 2);
}

TEST(MRNFStrategyTest, ReplaceLowestOpacityWithSeedsResetsPerRowStrategyState) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    constexpr size_t n = 8;
    auto splat_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    std::vector<float> o_host(n, raw_of(0.85f));
    o_host[1] = raw_of(0.04f); // earlier, but less expendable
    o_host[2] = raw_of(0.01f); // low-opacity victim
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {n, 1}, Device::CUDA));

    MRNF strategy(splat_data);
    auto opt = vanilla_mrnf_params();
    opt.max_cap = static_cast<int>(n);
    opt.fast_schedule = true;
    opt.refine_every = 100;
    std::vector<std::shared_ptr<Camera>> cameras(1000, make_hull_camera(0, 0, 0, 0));
    strategy.set_training_dataset(std::make_shared<CameraDataset>(std::move(cameras), DatasetConfig{}));
    strategy.initialize(opt);
    ASSERT_TRUE(strategy.schedule().paced_growth);
    strategy._exchange_window_views = Tensor::ones({n}, Device::CUDA);
    splat_data._densification_info.fill_(1.f);
    strategy.ensure_peak_rows();
    strategy._blend_peak.copy_(Tensor::full({n}, 0.005f, Device::CUDA));
    strategy._renders.copy_(Tensor::full({n}, 50.0f, Device::CUDA));
    strategy._exchange_windows = 7;
    strategy._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    strategy._exchange_importance_sum = Tensor::full({n}, 12.0f, Device::CUDA);
    strategy._exchange_view_count = Tensor::full({n}, 9.0f, Device::CUDA);
    strategy.set_raw_support_mask(Tensor::ones({n}, Device::CUDA, DataType::Bool));
    strategy.set_flat_class_mask(Tensor::ones({n}, Device::CUDA, DataType::Bool));
    // Also mark row 5 as a freed slot in _free_mask so BOTH the free-slot reuse path AND the
    // low-opacity recycle path are exercised and verified for full per-row state reset.
    {
        std::vector<bool> free_h(n, false);
        free_h[5] = true;
        strategy._free_mask = Tensor::from_vector(free_h, {n}, Device::CUDA);
    }

    const std::vector<float> means = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> colors = {0.4f, 0.5f, 0.6f, 0.2f, 0.3f, 0.4f};
    const std::vector<float> log_scales = {-3.0f, -2.5f};
    const size_t inserted = strategy.replace_lowest_opacity_with_seeds(means, colors, log_scales, /*opacity=*/0.25f);
    ASSERT_EQ(inserted, 2u);

    const auto window = strategy._exchange_window_views.cpu().to_vector();
    const auto info = splat_data._densification_info.cpu().to_vector();
    EXPECT_EQ(window[1], 1.f);
    EXPECT_EQ(info[1], 1.f);
    const auto peaks = strategy._blend_peak.cpu().to_vector();
    const auto renders = strategy._renders.cpu().to_vector();
    const auto births = strategy._exchange_birth.cpu().to_vector();
    const auto imp = strategy._exchange_importance_sum.cpu().to_vector();
    const auto views = strategy._exchange_view_count.cpu().to_vector();
    const auto raw_sup = strategy._raw_support_mask.cpu().to_vector_bool();
    const auto flat_cls = strategy._flat_class_mask.cpu().to_vector_bool();
    for (const size_t row : {size_t{2}, size_t{5}}) {
        EXPECT_EQ(window[row], 0.f);
        for (size_t i = row; i < info.size(); i += n)
            EXPECT_EQ(info[i], 0.f);
        EXPECT_FLOAT_EQ(peaks[row], 1.0f) << "row=" << row;
        EXPECT_FLOAT_EQ(renders[row], 0.0f) << "row=" << row;
        EXPECT_FLOAT_EQ(births[row], 7.0f) << "row=" << row;
        EXPECT_FLOAT_EQ(imp[row], 0.0f) << "row=" << row;
        EXPECT_FLOAT_EQ(views[row], 0.0f) << "row=" << row;
        EXPECT_FALSE(raw_sup[row]) << "row=" << row;
        EXPECT_FALSE(flat_cls[row]) << "row=" << row;
    }
    EXPECT_TRUE(raw_sup[0]);
    EXPECT_TRUE(flat_cls[0]);
}

TEST(MRNFStrategyTest, PlanarSurfelMaskAlignedAcrossSlotReuseRemoveCompactMortonAndDeserialize) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    const auto sigmoid = [](const float x) { return 1.0f / (1.0f + std::exp(-x)); };
    constexpr size_t n = 8;
    auto splat_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    // Distinct coordinates so Morton reorder produces a non-trivial permutation we can verify via x-coord.
    std::vector<float> means_h = {
        7.0f, 0.0f, 0.0f, // row 0: planar
        1.0f, 0.0f, 0.0f, // row 1: non-planar
        5.0f, 0.0f, 0.0f, // row 2: low-opacity victim -> overwritten by seed
        2.0f, 0.0f, 0.0f, // row 3: planar
        6.0f, 0.0f, 0.0f, // row 4: removed via remove_gaussians
        3.0f, 0.0f, 0.0f, // row 5: free slot -> overwritten by seed
        0.0f, 0.0f, 0.0f, // row 6: non-planar
        4.0f, 0.0f, 0.0f, // row 7: planar
    };
    splat_data.means().copy_(Tensor::from_vector(means_h, {n, 3}, Device::CUDA));
    std::vector<float> o_host(n, raw_of(0.999f));
    o_host[2] = raw_of(0.01f);
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {n, 1}, Device::CUDA));
    splat_data.scaling_raw().copy_(Tensor::full({n, 3}, std::log(0.10f), Device::CUDA));

    MRNF strategy(splat_data);
    auto opt = vanilla_mrnf_params();
    opt.max_cap = static_cast<int>(n);
    opt.flat_init = true;
    opt.max_flatness_ratio = 0.08f;
    opt.use_lidar_priors = true;
    opt.opacity_decay = 0.04f;
    opt.scale_decay = 0.10f;
    opt.opacity_decay_rendered_only = false;
    strategy.initialize(opt);

    std::vector<bool> planar_init = {true, false, true, true, true, true, false, true};
    strategy.set_planar_surfel_mask(Tensor::from_vector(planar_init, {n}, Device::CUDA));
    {
        std::vector<bool> free_h(n, false);
        free_h[5] = true;
        strategy._free_mask = Tensor::from_vector(free_h, {n}, Device::CUDA);
    }

    // 1. Seed replacement clears planar bit on both the recycled low-op row (2) and free slot (5).
    const size_t inserted = strategy.replace_lowest_opacity_with_seeds(
        {5.5f, 0.0f, 0.0f, 3.5f, 0.0f, 0.0f},
        {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f},
        {-2.3f, -2.3f},
        /*opacity=*/0.999f);
    ASSERT_EQ(inserted, 2u);
    {
        const auto pm = strategy._planar_surfel_mask.cpu().to_vector_bool();
        ASSERT_EQ(pm.size(), n);
        EXPECT_TRUE(pm[0]);
        EXPECT_FALSE(pm[1]);
        EXPECT_FALSE(pm[2]); // overwritten victim cleared
        EXPECT_TRUE(pm[3]);
        EXPECT_TRUE(pm[4]);
        EXPECT_FALSE(pm[5]); // overwritten free slot cleared
        EXPECT_FALSE(pm[6]);
        EXPECT_TRUE(pm[7]);
    }

    // 2. remove_gaussians (which calls compact_splats) preserves planar alignment on surviving rows.
    std::vector<bool> rem_h(n, false);
    rem_h[4] = true;
    strategy.remove_gaussians(Tensor::from_vector(rem_h, {n}, Device::CUDA));
    ASSERT_EQ(static_cast<size_t>(splat_data.size()), n - 1);
    ASSERT_EQ(strategy._planar_surfel_mask.numel(), n - 1);

    // 3. Morton reorder keeps _planar_surfel_mask aligned with each splat's x-coordinate.
    const auto morton_res = morton::apply_morton_reorder(
        splat_data, &strategy.get_optimizer(), nullptr,
        [&](const morton::RowVisitor& visit) { strategy.for_each_gaussian_row(visit); });
    ASSERT_TRUE(morton_res.applied);
    const auto means_reordered = splat_data.means().cpu().to_vector();
    const auto pm_reordered = strategy._planar_surfel_mask.cpu().to_vector_bool();
    ASSERT_EQ(pm_reordered.size(), n - 1);
    for (size_t i = 0; i < n - 1; ++i) {
        const float x = means_reordered[i * 3 + 0];
        const bool expected_planar = (std::fabs(x - 7.0f) < 1e-3f) ||
                                     (std::fabs(x - 2.0f) < 1e-3f) ||
                                     (std::fabs(x - 4.0f) < 1e-3f);
        EXPECT_EQ(pm_reordered[i], expected_planar) << "row=" << i << " x=" << x;
    }

    // 4. apply_decay grants opaque-preserving relief ONLY on planar rows after Morton reorder.
    splat_data.opacity_raw().copy_(Tensor::full({n - 1, 1}, raw_of(0.999f), Device::CUDA));
    strategy.apply_decay(/*iter=*/100);
    cudaDeviceSynchronize();
    const auto op_after = splat_data.opacity_raw().cpu().to_vector();
    for (size_t i = 0; i < n - 1; ++i) {
        const float op = sigmoid(op_after[i]);
        if (pm_reordered[i]) {
            EXPECT_NEAR(op, 0.999f, 1e-4f) << "planar row=" << i;
        } else {
            EXPECT_LT(op, 0.97f) << "non-planar row=" << i;
        }
    }

    // 5. deserialize() clears any stale _planar_surfel_mask.
    std::stringstream ss;
    strategy.serialize(ss);
    ASSERT_TRUE(strategy._planar_surfel_mask.is_valid());
    strategy.deserialize(ss);
    EXPECT_FALSE(strategy._planar_surfel_mask.is_valid());
}

TEST(MRNFStrategyTest, PersistentRefillDebtAndStopRefineRefillReachCapWithoutPostFreezeWipe) {
    constexpr size_t n = 32;
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    auto splat_data = create_mrnf_test_splat_data(static_cast<int>(n), /*sh_degree=*/3);
    std::vector<float> o_host(n, raw_of(0.60f));
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {n, 1}, Device::CUDA));

    MRNF strategy(splat_data);
    auto opt = vanilla_mrnf_params();
    opt.iterations = 4000;
    opt.start_refine = 100;
    opt.grow_until_iter = 3200;
    opt.stop_refine = 3500;
    opt.refine_every = 100;
    opt.max_cap = static_cast<int>(n);
    strategy.initialize(opt);

    auto& optimizer = strategy.get_optimizer();
    const ParamType contiguous_types[] = {
        ParamType::Means, ParamType::Sh0, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};
    for (const auto type : contiguous_types) {
        optimizer.get_grad(type).fill_(5.0f);
    }
    auto* shN_state = optimizer.get_state_mutable(ParamType::ShN);
    ASSERT_NE(shN_state, nullptr);
    const auto layout_rest = static_cast<uint32_t>(splat_data.max_sh_coeffs_rest());
    ASSERT_GT(layout_rest, 0u);
    optimizer.step(1);
    seed_shN_joint_nonzero(*shN_state, layout_rest);
    ASSERT_TRUE(contiguous_joint_row_has_nonzero(*optimizer.get_state(ParamType::Means), 10));

    // 1) Preexisting free holes are carried as persistent refill debt even when pruned_count == 0
    //    and iter >= grow_until_iter (replacement-only window).
    strategy.soft_delete_rows(row_range(0, 4));
    ASSERT_EQ(strategy.active_count(), n - 4);
    strategy._refine_weight_max = Tensor::zeros({n}, Device::CUDA);
    strategy.visibility_accumulator().zero_();
    // Only rows [20, 32) are eligible split parents so rows [4, 20) stay untouched in the same 256-row block.
    const auto parent_range = row_range(20, 32);
    strategy._refine_weight_max.index_put_(parent_range, Tensor::ones({12}, Device::CUDA));
    strategy.visibility_accumulator().index_put_(parent_range, Tensor::ones({12}, Device::CUDA));
    const auto mid_res = strategy.grow_and_split(3300, /*pruned_count=*/0, strategy.compute_refine_candidates(), 0);
    EXPECT_EQ(mid_res.replacement_count, 4);
    EXPECT_EQ(mid_res.growth_count, 0);
    EXPECT_EQ(strategy.active_count(), n);
    EXPECT_EQ(strategy.free_count(), 0u);
    EXPECT_EQ(static_cast<size_t>(splat_data.size()), n);
    for (size_t slot = 0; slot < 4; ++slot) {
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Means), slot, "Means");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Sh0), slot, "Sh0");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Scaling), slot, "Scaling");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Rotation), slot, "Rotation");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Opacity), slot, "Opacity");
        expect_shN_joint_row_zero(*optimizer.get_state(ParamType::ShN), slot, layout_rest, "ShN");
    }
    // Untouched neighbor row in the same 256-row codec block retains its non-zero moments.
    EXPECT_TRUE(contiguous_joint_row_has_nonzero(*optimizer.get_state(ParamType::Means), 10));

    // 2) At stop_refine, dead rows (< 1/255) are pruned AND immediately refilled back to max_cap
    //    before evidence is discarded, with zeroed joint Adam state on all 6 recycled groups.
    for (const auto type : contiguous_types) {
        optimizer.get_grad(type).fill_(3.0f);
    }
    optimizer.step(2);
    seed_shN_joint_nonzero(*shN_state, layout_rest);

    o_host.assign(n, raw_of(0.60f));
    o_host[0] = raw_of(0.001f);
    o_host[1] = raw_of(0.001f);
    o_host[2] = raw_of(0.03f); // valid low-opacity backing splat (renders == 0)
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {n, 1}, Device::CUDA));
    strategy._refine_weight_max = Tensor::zeros({n}, Device::CUDA);
    strategy.visibility_accumulator().zero_();
    strategy._refine_weight_max.index_put_(parent_range, Tensor::ones({12}, Device::CUDA));
    strategy.visibility_accumulator().index_put_(parent_range, Tensor::ones({12}, Device::CUDA));
    strategy._splat_data->_densification_info.slice(0, 3, 4).zero_();
    strategy._splat_data->_densification_info.slice(0, 3, 4).squeeze(0).index_put_(
        parent_range, Tensor::ones({12}, Device::CUDA));

    RenderOutput unused;
    strategy.post_backward(3500, unused);
    EXPECT_EQ(strategy.active_count(), n);
    EXPECT_EQ(strategy.free_count(), 0u);
    EXPECT_EQ(static_cast<size_t>(splat_data.size()), n);
    for (size_t slot : {0u, 1u}) {
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Means), slot, "Means");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Sh0), slot, "Sh0");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Scaling), slot, "Scaling");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Rotation), slot, "Rotation");
        expect_contiguous_joint_row_zero(*optimizer.get_state(ParamType::Opacity), slot, "Opacity");
        expect_shN_joint_row_zero(*optimizer.get_state(ParamType::ShN), slot, layout_rest, "ShN");
    }
    EXPECT_TRUE(contiguous_joint_row_has_nonzero(*optimizer.get_state(ParamType::Means), 10));

    // 3) At final polish iteration, valid low-opacity backing splats [1/255, 0.04) stay live,
    //    while every hard-invalid class (non-finite opacity/means/scales/quats) is pruned.
    o_host = splat_data.opacity_raw().cpu().to_vector();
    o_host[2] = raw_of(0.03f);
    o_host[3] = std::numeric_limits<float>::infinity();
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {n, 1}, Device::CUDA));

    auto means_h = splat_data.means().cpu().to_vector();
    means_h[4 * 3] = std::numeric_limits<float>::quiet_NaN();
    splat_data.means().copy_(Tensor::from_vector(means_h, {n, 3}, Device::CUDA));

    auto scales_h = splat_data.scaling_raw().cpu().to_vector();
    scales_h[5 * 3] = std::numeric_limits<float>::infinity();
    splat_data.scaling_raw().copy_(Tensor::from_vector(scales_h, {n, 3}, Device::CUDA));

    auto rot_h = splat_data.rotation_raw().cpu().to_vector();
    rot_h[6 * 4] = std::numeric_limits<float>::quiet_NaN();
    splat_data.rotation_raw().copy_(Tensor::from_vector(rot_h, {n, 4}, Device::CUDA));

    strategy.post_backward(4000, unused);
    const auto del = splat_data.deleted().cpu().to_vector_bool();
    EXPECT_FALSE(del[2]); // valid low-opacity backing splat preserved
    EXPECT_TRUE(del[3]);  // +Inf opacity pruned
    EXPECT_TRUE(del[4]);  // NaN mean pruned
    EXPECT_TRUE(del[5]);  // +Inf scale pruned
    EXPECT_TRUE(del[6]);  // NaN quaternion pruned
    EXPECT_EQ(strategy.active_count(), n - 4);
}

TEST(MRNFStrategyTest, ReplaceOnlyRefillNeverAppendsPastFrozenFreeSlots) {
    constexpr size_t n = 16;
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    auto splat_data = create_mrnf_test_splat_data(static_cast<int>(n), 0);
    std::vector<float> o_host(n, raw_of(0.60f));
    splat_data.opacity_raw().copy_(Tensor::from_vector(o_host, {n, 1}, Device::CUDA));

    MRNF strategy(splat_data);
    auto opt = vanilla_mrnf_params();
    opt.iterations = 4000;
    opt.start_refine = 100;
    opt.grow_until_iter = 3200;
    opt.stop_refine = 3500;
    opt.refine_every = 100;
    opt.max_cap = static_cast<int>(n);
    strategy.initialize(opt);

    // Free rows [0, 4), then freeze [0, 2) so only [2, 4) are trainable free slots.
    strategy.soft_delete_rows(row_range(0, 4));
    splat_data.set_frozen_ranges({{0, 2}});
    ASSERT_EQ(strategy.free_count(), 4u);
    ASSERT_EQ(strategy.trainable_free_count(), 2u);

    strategy._refine_weight_max = Tensor::ones({n}, Device::CUDA);
    strategy.visibility_accumulator().fill_(1.0f);
    const auto res = strategy.grow_and_split(
        3500, /*pruned_count=*/6, strategy.compute_refine_candidates(), /*exchange_quota=*/0, /*replace_only=*/true);
    // Strictly fills the 2 trainable free slots without appending past n or triggering compaction.
    EXPECT_EQ(res.replacement_count, 2);
    EXPECT_EQ(res.growth_count, 0);
    EXPECT_EQ(static_cast<size_t>(splat_data.size()), n);
    EXPECT_EQ(strategy.trainable_free_count(), 0u);
    EXPECT_EQ(strategy.free_count(), 2u);
}

TEST(MRNFStrategyTest, PeakSalienceProtectsHighPeakSmallSplats) {
    // Row 0: large faint blob (cov=4.0, peak=0.05) -> 4^0.75 * 0.05^0.75 = 0.299
    // Row 1: tiny crisp wire/detail splat (cov=0.5, peak=0.90) -> 0.5^0.75 * 0.9^0.75 = 0.549
    auto ranked = Tensor::from_vector(std::vector<float>{4.0f, 0.5f}, {2}, Device::CUDA);
    const auto peak = Tensor::from_vector(std::vector<float>{0.05f, 0.90f}, {2}, Device::CUDA);
    lfs::training::mrnf_strategy::launch_peak_salience_rank(
        ranked.ptr<float>(), peak.ptr<float>(), 0.75f, 0.75f, 2, ranked.stream());
    const auto scores = ranked.cpu().to_vector();
    EXPECT_NEAR(scores[0], std::pow(4.0f, 0.75f) * std::pow(0.05f, 0.75f), 1e-5f);
    EXPECT_NEAR(scores[1], std::pow(0.5f, 0.75f) * std::pow(0.90f, 0.75f), 1e-5f);
    EXPECT_GT(scores[1], scores[0]);
}

namespace {
    // Helper: constructs a pinhole camera at `eye` looking at `target` with world-up `world_up`.
    std::shared_ptr<Camera> make_oriented_camera(
        const std::array<float, 3>& eye,
        const std::array<float, 3>& target,
        const std::array<float, 3>& world_up,
        const int uid) {
        auto normalize = [](std::array<float, 3> v) {
            const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            return std::array<float, 3>{v[0] / len, v[1] / len, v[2] / len};
        };
        auto cross = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
            return std::array<float, 3>{
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            };
        };
        const auto fwd = normalize({target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]});
        // Camera convention: +Z forward, +X right, +Y down (-row1 = camera up).
        const auto right = normalize(cross(fwd, world_up));
        const auto down = normalize(cross(fwd, right));
        std::vector<float> R_data = {
            right[0],
            right[1],
            right[2],
            down[0],
            down[1],
            down[2],
            fwd[0],
            fwd[1],
            fwd[2],
        };
        std::vector<float> T_data = {
            -(right[0] * eye[0] + right[1] * eye[1] + right[2] * eye[2]),
            -(down[0] * eye[0] + down[1] * eye[1] + down[2] * eye[2]),
            -(fwd[0] * eye[0] + fwd[1] * eye[1] + fwd[2] * eye[2]),
        };
        auto R = Tensor::from_vector(R_data, TensorShape({3, 3}), Device::CPU).cuda();
        auto T = Tensor::from_vector(T_data, TensorShape({3}), Device::CPU).cuda();
        return std::make_shared<Camera>(
            R, T, 100.f, 100.f, 4.f, 4.f, Tensor(), Tensor(),
            CameraModelType::PINHOLE, "cam_" + std::to_string(uid), "", std::filesystem::path{}, 8, 8, uid);
    }

    // Builds a dense planar ground patch across [-2.3, 2.3]^2 (with optional overhead canopy points
    // and optional 3D rotation to test non-axis-aligned gravity frames) plus corner anchors at (+/-8, 0, +/-8).
    SplatData make_dense_ground_cloud(
        const int pts_per_cell = 5,
        const bool add_roof_over_center = false,
        const std::vector<std::array<float, 3>>& extra_points = {},
        const float tilt_z_rad = 0.0f) {
        constexpr int kGrid = 46;
        constexpr float kCell = 0.10f;
        constexpr float kHalf = 0.5f * static_cast<float>(kGrid) * kCell;
        constexpr int kCornerAnchors = 45;
        const int n = kGrid * kGrid * pts_per_cell + 4 * kCornerAnchors + static_cast<int>(extra_points.size());
        auto sd = create_mrnf_test_splat_data(n, 0);
        std::vector<float> means(static_cast<size_t>(n) * 3u, 0.0f);
        std::vector<float> scales(static_cast<size_t>(n) * 3u, std::log(0.15f));
        const float ct = std::cos(tilt_z_rad);
        const float st = std::sin(tilt_z_rad);
        auto rot = [&](const float x, const float y, const float z) -> std::array<float, 3> {
            return {ct * x - st * y, st * x + ct * y, z};
        };
        int idx = 0;
        for (int ix = 0; ix < kGrid; ++ix) {
            for (int iz = 0; iz < kGrid; ++iz) {
                const float bx = -kHalf + (static_cast<float>(ix) + 0.5f) * kCell;
                const float bz = -kHalf + (static_cast<float>(iz) + 0.5f) * kCell;
                const bool under_roof = add_roof_over_center && (std::abs(bx) <= 1.5f && std::abs(bz) <= 1.5f);
                for (int k = 0; k < pts_per_cell; ++k) {
                    const float jitter = 0.005f * static_cast<float>((k % 3) - 1);
                    const float y =
                        (under_roof && k >= pts_per_cell - 2) ? 12.0f : (0.005f * static_cast<float>(k));
                    const auto p = rot(bx + jitter, y, bz - jitter);
                    means[static_cast<size_t>(idx) * 3u + 0u] = p[0];
                    means[static_cast<size_t>(idx) * 3u + 1u] = p[1];
                    means[static_cast<size_t>(idx) * 3u + 2u] = p[2];
                    ++idx;
                }
            }
        }
        const float corners[4][2] = {{-8.0f, -8.0f}, {-8.0f, 8.0f}, {8.0f, -8.0f}, {8.0f, 8.0f}};
        for (int c = 0; c < 4; ++c) {
            for (int k = 0; k < kCornerAnchors; ++k) {
                const auto p = rot(corners[c][0], 0.0f, corners[c][1]);
                means[static_cast<size_t>(idx) * 3u + 0u] = p[0];
                means[static_cast<size_t>(idx) * 3u + 1u] = p[1];
                means[static_cast<size_t>(idx) * 3u + 2u] = p[2];
                ++idx;
            }
        }
        for (const auto& ep : extra_points) {
            const auto p = rot(ep[0], ep[1], ep[2]);
            means[static_cast<size_t>(idx) * 3u + 0u] = p[0];
            means[static_cast<size_t>(idx) * 3u + 1u] = p[1];
            means[static_cast<size_t>(idx) * 3u + 2u] = p[2];
            ++idx;
        }
        sd.means().copy_(Tensor::from_vector(means, {static_cast<size_t>(n), 3}, Device::CUDA));
        sd.scaling_raw().copy_(Tensor::from_vector(scales, {static_cast<size_t>(n), 3}, Device::CUDA));
        return sd;
    }

    std::shared_ptr<CameraDataset> make_orbit_above_ground_dataset(
        const int count,
        const float radius = 2.0f,
        const float height = 1.0f,
        const bool bilateral = false,
        const bool flipped_up = false,
        const float tilt_z_rad = 0.0f) {
        const float ct = std::cos(tilt_z_rad);
        const float st = std::sin(tilt_z_rad);
        auto rot = [&](const std::array<float, 3>& v) -> std::array<float, 3> {
            return {ct * v[0] - st * v[1], st * v[0] + ct * v[1], v[2]};
        };
        std::vector<std::shared_ptr<Camera>> cams;
        cams.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            const float ang = 2.0f * 3.14159265f * static_cast<float>(i) / static_cast<float>(count);
            const float sign_h = (bilateral && (i % 2 == 1)) ? -1.0f : 1.0f;
            const auto eye = rot({radius * std::cos(ang), sign_h * height, radius * std::sin(ang)});
            const auto up = rot((flipped_up && (i % 2 == 1)) ? std::array<float, 3>{0.0f, -1.0f, 0.0f}
                                                             : std::array<float, 3>{0.0f, 1.0f, 0.0f});
            cams.push_back(make_oriented_camera(eye, {0.0f, 0.0f, 0.0f}, up, i));
        }
        DatasetConfig cfg;
        cfg.test_every = 1000;
        return std::make_shared<CameraDataset>(std::move(cams), cfg, CameraDataset::Split::ALL);
    }
} // namespace

TEST(MRNFStrategyTest, SupportEnvelopeBuildsAndFailsOpenAcrossCaptureGeometries) {
    // 1) Level orbit with ~27 deg downward pitch builds an active envelope recovering +Y gravity.
    {
        auto sd = make_dense_ground_cloud(/*pts_per_cell=*/5);
        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        params.max_cap = static_cast<int>(sd.size());
        mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
        mrnf.initialize(params);
        EXPECT_TRUE(mrnf.subsurface_guard_active());
        const auto kp = mrnf._support_envelope.kernel_params();
        EXPECT_NEAR(kp.n_y, 1.0f, 0.02f);
        EXPECT_GT(kp.nx, 0);
        EXPECT_GT(kp.ny, 0);
    }

    // 2) Arbitrary tilted world gravity (35 deg around Z) is recovered accurately via lod_merge_math Jacobi.
    {
        constexpr float kTilt = 0.610865f; // 35 deg
        auto sd = make_dense_ground_cloud(/*pts_per_cell=*/5, false, {}, kTilt);
        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f, false, false, kTilt));
        mrnf.initialize(params);
        EXPECT_TRUE(mrnf.subsurface_guard_active());
        const auto kp = mrnf._support_envelope.kernel_params();
        EXPECT_NEAR(kp.n_x, -std::sin(kTilt), 0.02f);
        EXPECT_NEAR(kp.n_y, std::cos(kTilt), 0.02f);
        EXPECT_NEAR(kp.n_z, 0.0f, 0.02f);
    }

    // 3) Suppressed outlier seeds (opacity_raw <= -5.0f) are excluded so they cannot drag floor_h down.
    {
        std::vector<std::array<float, 3>> deep_outliers;
        for (int i = 0; i < 600; ++i) {
            const float x = -1.5f + 3.0f * static_cast<float>(i % 30) / 29.0f;
            const float z = -1.5f + 3.0f * static_cast<float>(i / 30) / 19.0f;
            deep_outliers.push_back({x, -12.0f, z});
        }
        auto sd = make_dense_ground_cloud(5, false, deep_outliers);
        const size_t n = static_cast<size_t>(sd.size());
        auto op_cpu = sd.opacity_raw().cpu().to_vector();
        for (size_t i = n - deep_outliers.size(); i < n; ++i) {
            op_cpu[i] = -10.0f;
        }
        sd.opacity_raw().copy_(Tensor::from_vector(op_cpu, {n, 1}, Device::CUDA));

        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
        mrnf.initialize(params);
        ASSERT_TRUE(mrnf.subsurface_guard_active());
        EXPECT_GT(mrnf._support_envelope.kernel_params().floor_h, -1.0f);
    }

    // 4) Spread rejection marks ambiguous multi-layer cells as NaN and NEVER re-imputes them from neighbors.
    {
        auto sd = make_dense_ground_cloud(5, /*add_roof_over_center=*/true);
        auto ds = make_orbit_above_ground_dataset(16, 2.0f, 1.0f);
        std::vector<SupportEnvelopeCameraSample> cams;
        for (const auto& cam : ds->get_cameras()) {
            const auto pos = cam->cam_position().cpu().contiguous();
            const float* p = pos.ptr<float>();
            cams.push_back({{p[0], p[1], p[2]}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, true});
        }
        SupportEnvelope env;
        ASSERT_TRUE(env.build(cams, sd.means(), sd.opacity_raw(), /*max_spread_mult=*/2.0));
        const auto kp = env.kernel_params();
        const auto grid = env.grid().cpu().to_vector();
        // Verify interior roof-over-ground cell at (0, 0) stays strictly NaN (not re-imputed),
        // while an unambiguous single-layer outer ground cell around (2.0, 0.0) stays finite.
        auto cell_at = [&](const float x, const float z) -> float {
            const float u = x * kp.e1_x + z * kp.e1_z;
            const float v = x * kp.e2_x + z * kp.e2_z;
            const int iu = static_cast<int>(std::floor((u - kp.u0) * kp.inv_cell));
            const int iv = static_cast<int>(std::floor((v - kp.v0) * kp.inv_cell));
            EXPECT_GE(iu, 0);
            EXPECT_LT(iu, kp.nx);
            EXPECT_GE(iv, 0);
            EXPECT_LT(iv, kp.ny);
            return grid[static_cast<size_t>(iu) * static_cast<size_t>(kp.ny) + static_cast<size_t>(iv)];
        };
        EXPECT_TRUE(std::isnan(cell_at(0.0f, 0.0f)));
        EXPECT_TRUE(std::isnan(cell_at(1.0f, 1.0f)));
        EXPECT_TRUE(std::isfinite(cell_at(2.0f, 0.0f)));
    }

    // 5) Fail-open cases: bilateral cameras, incoherent camera-up, pitched straight-line pass,
    //    and disabled modes (use_lidar_priors, --profile lidar, random, GUT, stop_refine == 0).
    //    Photographic SfM with flat_init=true must KEEP the ground support envelope active!
    {
        auto sd = make_dense_ground_cloud(5);
        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f, /*bilateral=*/true));
        mrnf.initialize(params);
        EXPECT_FALSE(mrnf.subsurface_guard_active());
    }
    {
        auto sd = make_dense_ground_cloud(5);
        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f, false, /*flipped_up=*/true));
        mrnf.initialize(params);
        EXPECT_FALSE(mrnf.subsurface_guard_active());
    }
    {
        // Straight-line pitched pass (degenerate right-axis fan with up_coherence < 0.90) must fail open.
        auto sd = make_dense_ground_cloud(5);
        std::vector<std::shared_ptr<Camera>> cams;
        for (int i = 0; i < 12; ++i) {
            const float x = -1.5f + 0.25f * static_cast<float>(i);
            cams.push_back(make_oriented_camera({x, 1.5f, 1.5f}, {x, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, i));
        }
        DatasetConfig cfg;
        cfg.test_every = 1000;
        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        mrnf.set_training_dataset(std::make_shared<CameraDataset>(std::move(cams), cfg, CameraDataset::Split::ALL));
        mrnf.initialize(params);
        EXPECT_FALSE(mrnf.subsurface_guard_active());
    }
    for (int mode = 0; mode < 5; ++mode) {
        auto sd = make_dense_ground_cloud(5);
        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        if (mode == 0)
            params.use_lidar_priors = true;
        else if (mode == 1)
            params.apply_training_profile(param::kTrainingProfileLidar);
        else if (mode == 2)
            params.random = true;
        else if (mode == 3)
            params.gut = true;
        else
            params.stop_refine = 0;
        mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
        mrnf.initialize(params);
        EXPECT_FALSE(mrnf.subsurface_guard_active()) << "mode=" << mode;
    }
    {
        // Photographic SfM with flat_init=true (e.g., surface_seeds / TSDF gap-fill) MUST build
        // and activate the ground support envelope so smooth roads never sink underground.
        auto sd = make_dense_ground_cloud(5);
        MRNF mrnf(sd);
        auto params = param::OptimizationParameters::mrnf_defaults();
        params.training_profile = std::string(param::kTrainingProfileSfm);
        params.flat_init = true;
        params.max_flatness_ratio = 0.18f;
        mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
        mrnf.initialize(params);
        EXPECT_TRUE(mrnf.subsurface_guard_active());
    }
}

TEST(MRNFStrategyTest, ObserverRayCrossingDDACatchesTrueCrossingAndRejectsAboveTerrain) {
    // Ground patch spans [-2.3, 2.3]^2 with h_cut ~ -0.30, min_depth = 0.5 * floor_margin.
    // All 6 rows are keep-covered oversized quiet dead rows; only geometry & observer validity differ:
    //  0: True descending DDA crossing: anchor (0,+1,0) -> outer deep (6,-4,0), crosses h_cut inside grid -> RETIRE (cat=2)
    //  1: Ray above terrain: anchor (0,+10,0) -> outer deep (6,-10,0), stays h>=+2.3 over grid -> PROTECTED
    //  2: Grazing horizon ray: anchor (0,+2,0) -> distant (100,+0.5,0), stays above h_cut -> PROTECTED
    //  3: Ascending ray (observer below ground): anchor (0,-2,0) -> (6,-1,0) -> PROTECTED
    //  4: Missing/unobserved anchor (v=-1): outer deep (6,-4,0) -> PROTECTED (rej_no_anchor++)
    //  5: True local burial inside grid: anchor (0,+1,0) -> local buried (0,-2,0) -> RETIRE (cat=1)
    auto sd = make_dense_ground_cloud(5);
    MRNF mrnf(sd);
    auto params = param::OptimizationParameters::mrnf_defaults();
    mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
    mrnf.initialize(params);
    ASSERT_TRUE(mrnf.subsurface_guard_active());

    constexpr size_t N = 6;
    const auto means = Tensor::from_vector(
        std::vector<float>{
            6.0f,
            -4.0f,
            0.0f,
            6.0f,
            -10.0f,
            0.0f,
            100.0f,
            +0.5f,
            0.0f,
            6.0f,
            -1.0f,
            0.0f,
            6.0f,
            -4.0f,
            0.0f,
            0.0f,
            -2.0f,
            0.0f,
        },
        {N, 3}, Device::CUDA);
    const auto ray_state = Tensor::from_vector(
        std::vector<float>{
            0.0f,
            +1.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            +10.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            +2.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            -2.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            +1.0f,
            0.0f,
            0.0f,
            0.0f,
            -1.0f,
            0.0f,
            +1.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
        },
        {N, 6}, Device::CUDA);
    const auto log_scales = Tensor::full({N, 3}, std::log(2.0f), Device::CUDA);
    const auto peak = Tensor::zeros({N}, Device::CUDA);
    const auto renders = Tensor::full({N}, 40.0f, Device::CUDA);
    const auto raw_op = Tensor::full({N}, 3.0f, Device::CUDA);
    const auto covered = Tensor::zeros({N}, Device::CUDA);
    const auto proj = Tensor::full({N}, 20.0f, Device::CUDA);
    const auto win_err = Tensor::zeros({N}, Device::CUDA);
    auto diag_dev = Tensor::zeros({5}, Device::CUDA, DataType::Int32);
    auto cat_dev = Tensor::zeros({N}, Device::CUDA, DataType::UInt8);

    lfs::training::mrnf_strategy::SubsurfaceEvidenceArgs subsurf{};
    subsurf.env = mrnf._support_envelope.kernel_params();
    subsurf.means = means.ptr<float>();
    subsurf.log_scales = log_scales.ptr<float>();
    subsurf.ray_depth_state = ray_state.ptr<float>();
    subsurf.rendered_count = proj.ptr<float>();
    subsurf.window_error = win_err.ptr<float>();
    subsurf.min_proj = 10.0f;
    subsurf.max_reach = 0.03f;
    subsurf.giant_log_size_floor = std::log(1.0f);
    subsurf.min_depth = 0.5f * subsurf.env.floor_margin;
    subsurf.enable_local = true;
    subsurf.enable_ray_crossing = true;
    subsurf.diag_counts = reinterpret_cast<uint32_t*>(diag_dev.ptr<int32_t>());
    subsurf.category_out = cat_dev.ptr<uint8_t>();

    auto eligible = Tensor::empty({N}, Device::CUDA, DataType::Bool);
    auto key = Tensor::empty({N}, Device::CUDA, DataType::Float32);
    lfs::training::mrnf_strategy::launch_mrnf_retire_candidates_and_key(
        peak.ptr<float>(), renders.ptr<float>(), raw_op.ptr<float>(),
        nullptr, nullptr, nullptr, 0, covered.ptr<float>(),
        30.0f, 0.5f, 0.01f, N, eligible.ptr<bool>(), key.ptr<float>(), nullptr, &subsurf);

    const auto elig_v = eligible.cpu().to_vector_bool();
    const auto key_v = key.cpu().to_vector();
    const auto cat_v = cat_dev.cpu().contiguous();
    const uint8_t* cats = cat_v.ptr<uint8_t>();
    const auto diag_v = diag_dev.cpu().contiguous();
    const int32_t* dc = diag_v.ptr<int32_t>();

    EXPECT_TRUE(elig_v[0]); // true descending DDA crossing
    EXPECT_EQ(cats[0], 2u);
    EXPECT_NEAR(key_v[0], -1.0f, 1e-5f);
    EXPECT_FALSE(elig_v[1]); // stays above terrain over entire supported grid
    EXPECT_FALSE(elig_v[2]); // horizon ray above terrain
    EXPECT_FALSE(elig_v[3]); // ascending ray
    EXPECT_FALSE(elig_v[4]); // missing observer anchor
    EXPECT_TRUE(elig_v[5]);  // local burial
    EXPECT_EQ(cats[5], 1u);
    EXPECT_NEAR(key_v[5], -1.0f, 1e-5f);
    EXPECT_EQ(dc[0], 1); // cand_local
    EXPECT_EQ(dc[1], 1); // cand_ray
    EXPECT_EQ(dc[2], 1); // rej_no_anchor
    EXPECT_EQ(dc[3], 0); // rej_high_reach
    EXPECT_EQ(dc[4], 0); // rej_win_err
}

TEST(MRNFStrategyTest, ConservativeSubsurfaceBurialOverridesKeepCoveredAndHonorsVetoes) {
    // Part A: Direct kernel verification of every conservative veto and preserved dead/live key order:
    //  0: buried giant, peak=0.0, reach=0.0, quiet -> ELIGIBLE (key=-1.000, cat=1)
    //  1: buried giant, peak=0.005, reach~0.005, quiet -> ELIGIBLE (key=-0.995, cat=1)
    //  2: buried giant, peak=0.02 >= dead_peak -> PROTECTED (rej_high_reach++)
    //  3: buried giant, peak=0.008, op=0.20 => reach=0.04 >= 0.03 -> PROTECTED (rej_high_reach++)
    //  4: buried giant, window_error=0.01 > 0 -> PROTECTED (rej_win_err++)
    //  5: buried giant, opp_error=10 > view_count=5 -> PROTECTED
    //  6: buried giant, proj=3 < min_proj=10 -> PROTECTED
    //  7: buried giant, renders=10 < grace=30 -> PROTECTED (no grace bypass)
    //  8: buried non-giant (log_scale < floor) -> PROTECTED
    //  9: ordinary above-ground dead row (peak=0.002, covered_factor=1.0) -> ELIGIBLE (key=-0.998, cat=0)
    auto sd_k = make_dense_ground_cloud(5);
    MRNF mrnf_k(sd_k);
    auto params_k = param::OptimizationParameters::mrnf_defaults();
    mrnf_k.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
    mrnf_k.initialize(params_k);
    ASSERT_TRUE(mrnf_k.subsurface_guard_active());

    constexpr size_t K = 10;
    std::vector<float> means_k(K * 3u, 0.0f);
    std::vector<float> ray_k(K * 6u, 0.0f);
    std::vector<float> scales_k(K * 3u, std::log(2.0f));
    for (size_t i = 0; i < K; ++i) {
        means_k[i * 3u + 1u] = (i == 9) ? +0.2f : -1.5f;
        ray_k[i * 6u + 1u] = +1.0f;
        ray_k[i * 6u + 5u] = 1.0f;
    }
    scales_k[8 * 3u + 0u] = std::log(0.2f);
    scales_k[8 * 3u + 1u] = std::log(0.2f);
    scales_k[8 * 3u + 2u] = std::log(0.2f);

    const auto means_t = Tensor::from_vector(means_k, {K, 3}, Device::CUDA);
    const auto ray_t = Tensor::from_vector(ray_k, {K, 6}, Device::CUDA);
    const auto scales_t = Tensor::from_vector(scales_k, {K, 3}, Device::CUDA);
    const auto peak_t = Tensor::from_vector(
        std::vector<float>{0.0f, 0.005f, 0.02f, 0.008f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.002f},
        {K}, Device::CUDA);
    const auto renders_t = Tensor::from_vector(
        std::vector<float>{40.0f, 40.0f, 40.0f, 40.0f, 40.0f, 40.0f, 40.0f, 10.0f, 40.0f, 40.0f},
        {K}, Device::CUDA);
    // Row 3 has logit(-1.386294) => sigmoid=0.20, so peak 0.008 => reach 0.04 >= 0.03.
    const auto raw_op_t = Tensor::from_vector(
        std::vector<float>{4.0f, 4.0f, 4.0f, -1.386294f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f},
        {K}, Device::CUDA);
    const auto covered_t = Tensor::from_vector(
        std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f},
        {K}, Device::CUDA);
    const auto proj_t = Tensor::from_vector(
        std::vector<float>{20.0f, 20.0f, 20.0f, 20.0f, 20.0f, 20.0f, 3.0f, 20.0f, 20.0f, 20.0f},
        {K}, Device::CUDA);
    const auto win_err_t = Tensor::from_vector(
        std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {K}, Device::CUDA);
    const auto opp_err_t = Tensor::from_vector(
        std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {K}, Device::CUDA);
    const auto view_cnt_t = Tensor::full({K}, 5.0f, Device::CUDA);
    auto diag_t = Tensor::zeros({5}, Device::CUDA, DataType::Int32);
    auto cat_t = Tensor::zeros({K}, Device::CUDA, DataType::UInt8);

    lfs::training::mrnf_strategy::SubsurfaceEvidenceArgs subsurf{};
    subsurf.env = mrnf_k._support_envelope.kernel_params();
    subsurf.means = means_t.ptr<float>();
    subsurf.log_scales = scales_t.ptr<float>();
    subsurf.ray_depth_state = ray_t.ptr<float>();
    subsurf.rendered_count = proj_t.ptr<float>();
    subsurf.window_error = win_err_t.ptr<float>();
    subsurf.opp_error = opp_err_t.ptr<float>();
    subsurf.view_count = view_cnt_t.ptr<float>();
    subsurf.min_proj = 10.0f;
    subsurf.max_reach = 0.03f;
    subsurf.giant_log_size_floor = std::log(1.0f);
    subsurf.min_depth = 0.5f * subsurf.env.floor_margin;
    subsurf.enable_local = true;
    subsurf.enable_ray_crossing = true;
    subsurf.diag_counts = reinterpret_cast<uint32_t*>(diag_t.ptr<int32_t>());
    subsurf.category_out = cat_t.ptr<uint8_t>();

    auto elig_t = Tensor::empty({K}, Device::CUDA, DataType::Bool);
    auto key_t = Tensor::empty({K}, Device::CUDA, DataType::Float32);
    lfs::training::mrnf_strategy::launch_mrnf_retire_candidates_and_key(
        peak_t.ptr<float>(), renders_t.ptr<float>(), raw_op_t.ptr<float>(),
        nullptr, nullptr, nullptr, 0, covered_t.ptr<float>(),
        30.0f, 0.5f, 0.01f, K, elig_t.ptr<bool>(), key_t.ptr<float>(), nullptr, &subsurf);

    const auto ev = elig_t.cpu().to_vector_bool();
    const auto kv = key_t.cpu().to_vector();
    const auto dv = diag_t.cpu().contiguous();
    const int32_t* dc = dv.ptr<int32_t>();
    EXPECT_TRUE(ev[0]);
    EXPECT_TRUE(ev[1]);
    EXPECT_FALSE(ev[2]);
    EXPECT_FALSE(ev[3]);
    EXPECT_FALSE(ev[4]);
    EXPECT_FALSE(ev[5]);
    EXPECT_FALSE(ev[6]);
    EXPECT_FALSE(ev[7]);
    EXPECT_FALSE(ev[8]);
    EXPECT_TRUE(ev[9]);
    // Exact original dead key ordering: row 0 (-1.0) < row 9 (-0.998) < row 1 (-0.995).
    EXPECT_LT(kv[0], kv[9]);
    EXPECT_LT(kv[9], kv[1]);
    EXPECT_NEAR(kv[0], -1.0f, 1e-5f);
    EXPECT_NEAR(kv[9], -0.998f, 1e-5f);
    EXPECT_NEAR(kv[1], -0.995f, 1e-5f);
    EXPECT_EQ(dc[0], 2); // cand_local
    EXPECT_EQ(dc[1], 0); // cand_ray
    EXPECT_EQ(dc[2], 0); // rej_no_anchor
    EXPECT_EQ(dc[3], 2); // rej_high_reach (rows 2 and 3)
    EXPECT_EQ(dc[4], 1); // rej_win_err (row 4)

    // Part B: End-to-end MRNF::covered_factor() and MRNF::retire_lowest_reach() verification:
    //  - Normal covered_factor() decay shelter stays intact (< 0.05) for buried and above-ground rows.
    //  - Only retirement overrides keep_covered for row A, honoring frozen/free/pruned exclusions and budget.
    std::vector<std::array<float, 3>> extra(5, {0.0f, 0.0f, 0.0f});
    auto sd = make_dense_ground_cloud(5, false, extra);
    const size_t n = static_cast<size_t>(sd.size());
    const size_t row_a = n - 5;
    const size_t row_b = n - 4;
    const size_t row_c = n - 3;
    const size_t row_d = n - 2;
    const size_t row_e = n - 1;

    MRNF mrnf(sd);
    auto params = param::OptimizationParameters::mrnf_defaults();
    params.max_cap = static_cast<int>(n);
    params.start_refine = 100;
    params.refine_every = 50;
    params.grow_until_iter = 2000;
    params.stop_refine = 2500;
    params.iterations = 3000;
    mrnf.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
    mrnf.initialize(params);
    ASSERT_TRUE(mrnf.subsurface_guard_active());

    // Move rows A, C, D, E below the built support envelope (simulating post-init subsurface drift)
    // while placing row B above the ground.
    auto means_cpu = sd.means().cpu().to_vector();
    means_cpu[row_a * 3u + 1u] = -1.5f;
    means_cpu[row_b * 3u + 1u] = +0.2f;
    means_cpu[row_c * 3u + 1u] = -1.5f;
    means_cpu[row_d * 3u + 1u] = -1.5f;
    means_cpu[row_e * 3u + 1u] = -1.5f;
    sd.means().copy_(Tensor::from_vector(means_cpu, {n, 3}, Device::CUDA));

    auto scales_cpu = sd.scaling_raw().cpu().to_vector();
    auto op_cpu = sd.opacity_raw().cpu().to_vector();
    for (size_t r : {row_a, row_b, row_c, row_d, row_e}) {
        scales_cpu[r * 3 + 0] = std::log(2.0f);
        scales_cpu[r * 3 + 1] = std::log(2.0f);
        scales_cpu[r * 3 + 2] = std::log(2.0f);
        op_cpu[r] = 3.0f;
    }
    sd.scaling_raw().copy_(Tensor::from_vector(scales_cpu, {n, 3}, Device::CUDA));
    sd.opacity_raw().copy_(Tensor::from_vector(op_cpu, {n, 1}, Device::CUDA));
    sd.set_frozen_ranges({{row_c, 1u}});

    mrnf.ensure_peak_rows();
    std::vector<float> peak_h(n, 0.9f);
    std::vector<float> renders_h(n, 40.0f);
    std::vector<float> proj_h(n, 20.0f);
    std::vector<float> win_err_h(n, 0.0f);
    std::vector<float> ray_h(n * 6u, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        ray_h[i * 6u + 1u] = +1.0f;
        ray_h[i * 6u + 5u] = 1.0f;
    }
    for (size_t r : {row_a, row_b, row_c, row_d, row_e}) {
        peak_h[r] = 0.005f;
    }
    mrnf._blend_peak.copy_(Tensor::from_vector(peak_h, {n}, Device::CUDA));
    mrnf._renders.copy_(Tensor::from_vector(renders_h, {n}, Device::CUDA));
    mrnf._rendered_count.copy_(Tensor::from_vector(proj_h, {n}, Device::CUDA));
    mrnf._refine_weight_max = Tensor::from_vector(win_err_h, {n}, Device::CUDA);
    mrnf._ray_depth_state = Tensor::from_vector(ray_h, {n, 6}, Device::CUDA);

    mrnf._free_mask.index_put_(
        Tensor::from_vector(std::vector<int>{static_cast<int>(row_d)}, {1}, Device::CUDA).to(DataType::Int64),
        Tensor::ones_bool({1}, Device::CUDA));
    auto prune_mask = Tensor::zeros_bool({n}, Device::CUDA);
    prune_mask.index_put_(
        Tensor::from_vector(std::vector<int>{static_cast<int>(row_e)}, {1}, Device::CUDA).to(DataType::Int64),
        Tensor::ones_bool({1}, Device::CUDA));

    // Normal covered_factor() remains completely unchanged (both row_a and row_b keep < 0.05 decay factor).
    mrnf.update_covered_size_floor(prune_mask);
    const auto cf = mrnf.covered_factor().cpu().to_vector();
    EXPECT_LT(cf[row_a], 0.05f);
    EXPECT_LT(cf[row_b], 0.05f);

    mrnf.retire_lowest_reach(300, prune_mask);
    const auto pm = prune_mask.cpu().to_vector_bool();
    EXPECT_TRUE(pm[row_a]);  // buried quiet dead giant retired
    EXPECT_FALSE(pm[row_b]); // above-ground covered giant protected
    EXPECT_FALSE(pm[row_c]); // frozen excluded
    EXPECT_FALSE(pm[row_d]); // free excluded
    EXPECT_TRUE(pm[row_e]);  // remains already-pruned

    const size_t active = mrnf.active_count();
    const size_t expected_budget = MRNF::retire_count(300, 300, static_cast<int>(params.grow_until_iter), active - 1);
    EXPECT_LE(mrnf._last_retired, expected_budget);
}

TEST(MRNFStrategyTest, SupportEnvelopeCheckpointRoundTripAndAppendOnlyCompat) {
    auto sd = make_dense_ground_cloud(5);
    MRNF src(sd);
    auto params = param::OptimizationParameters::mrnf_defaults();
    src.set_training_dataset(make_orbit_above_ground_dataset(16, 2.0f, 1.0f));
    src.initialize(params);
    ASSERT_TRUE(src.subsurface_guard_active());

    const auto src_kp = src._support_envelope.kernel_params();
    const auto src_grid = src._support_envelope.grid().cpu().to_vector();

    // 1) Round-trip without _opportunity_error: trailing version stays 1 (append-only for older builds!).
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    src.serialize(ss);
    src.serialize_trailing_state(ss);

    {
        std::stringstream ss_hdr(ss.str(), std::ios::in | std::ios::binary);
        auto sd_chk = make_dense_ground_cloud(5);
        MRNF chk(sd_chk);
        chk.initialize(params);
        chk.deserialize(ss_hdr);
        uint32_t trailing_ver = 0;
        ss_hdr.read(reinterpret_cast<char*>(&trailing_ver), sizeof(trailing_ver));
        EXPECT_EQ(trailing_ver, 1u);
        // Legacy v1 reader parses peak state and lands directly on the "SENV" trailer tag.
        chk.read_peak_state(ss_hdr);
        uint32_t tag = 0;
        ss_hdr.read(reinterpret_cast<char*>(&tag), sizeof(tag));
        EXPECT_EQ(tag, 0x53454E56u);
    }

    auto sd_dst = make_dense_ground_cloud(5);
    MRNF dst(sd_dst);
    dst.initialize(params); // no dataset -> no envelope before load
    EXPECT_FALSE(dst.subsurface_guard_active());
    ss.seekg(0);
    dst.deserialize(ss);
    EXPECT_FALSE(dst._support_envelope.valid());
    EXPECT_TRUE(dst._support_envelope_attempted);
    dst.deserialize_trailing_state(ss);
    ASSERT_TRUE(dst.subsurface_guard_active());

    const auto dst_kp = dst._support_envelope.kernel_params();
    const auto dst_grid = dst._support_envelope.grid().cpu().to_vector();
    EXPECT_EQ(dst_kp.nx, src_kp.nx);
    EXPECT_EQ(dst_kp.ny, src_kp.ny);
    EXPECT_FLOAT_EQ(dst_kp.n_y, src_kp.n_y);
    EXPECT_FLOAT_EQ(dst_kp.floor_h, src_kp.floor_h);
    EXPECT_FLOAT_EQ(dst_kp.floor_margin, src_kp.floor_margin);
    ASSERT_EQ(dst_grid.size(), src_grid.size());
    for (size_t i = 0; i < src_grid.size(); ++i) {
        if (std::isnan(src_grid[i])) {
            EXPECT_TRUE(std::isnan(dst_grid[i]));
        } else {
            EXPECT_FLOAT_EQ(dst_grid[i], src_grid[i]);
        }
    }

    // 2) Round-trip WITH _opportunity_error: trailing version stays 2 (append-only after opp payload).
    const size_t n = static_cast<size_t>(sd.size());
    src._opportunity_error = Tensor::zeros({n}, Device::CUDA);
    src._exchange_importance_sum = Tensor::zeros({n}, Device::CUDA);
    src._exchange_view_count = Tensor::ones({n}, Device::CUDA);
    src._exchange_birth = Tensor::zeros({n}, Device::CUDA);
    src._exchange_windows = 3;
    src._initial_active = n;

    std::stringstream ss_v2(std::ios::in | std::ios::out | std::ios::binary);
    src.serialize_trailing_state(ss_v2);
    {
        uint32_t ver2 = 0;
        ss_v2.seekg(0);
        ss_v2.read(reinterpret_cast<char*>(&ver2), sizeof(ver2));
        EXPECT_EQ(ver2, 2u);
    }
    ss_v2.seekg(0);
    dst.deserialize_trailing_state(ss_v2);
    EXPECT_TRUE(dst.subsurface_guard_active());
    EXPECT_EQ(dst._exchange_windows, 3);

    // 3) adopt_checkpoint_state transfers the loaded envelope cleanly.
    auto sd_live = make_dense_ground_cloud(5);
    MRNF live(sd_live);
    live.initialize(params);
    EXPECT_FALSE(live.subsurface_guard_active());
    ASSERT_TRUE(live.can_adopt_checkpoint_state(dst));
    live.adopt_checkpoint_state(dst);
    EXPECT_TRUE(live.subsurface_guard_active());

    // 4) Legacy v1 trailing state without SENV trailer loads cleanly without rebuilding from trained means.
    std::stringstream ss_v1(std::ios::in | std::ios::out | std::ios::binary);
    const uint32_t v1 = 1u;
    ss_v1.write(reinterpret_cast<const char*>(&v1), sizeof(v1));
    src.write_peak_state(ss_v1);
    ss_v1.seekg(0);
    live.deserialize_trailing_state(ss_v1);
    EXPECT_FALSE(live._support_envelope.valid());
    EXPECT_TRUE(live._support_envelope_attempted);

    // 5) Corrupt envelope format version throws cleanly.
    std::stringstream bad(std::ios::in | std::ios::out | std::ios::binary);
    const uint32_t bad_fmt = 999u;
    bad.write(reinterpret_cast<const char*>(&bad_fmt), sizeof(bad_fmt));
    std::vector<char> pad(128, 0);
    bad.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    bad.seekg(0);
    SupportEnvelope bad_env;
    EXPECT_THROW(bad_env.read(bad), std::runtime_error);
}

TEST(MRNFStrategyTest, ClearanceMeasuresRotatedDirectionalExtent) {
    using namespace lfs::training::mrnf_strategy;
    const CameraClearanceSphere sphere{0.f, 0.f, 0.f, 1.f};
    const CameraClearanceParams field{.spheres = &sphere, .num_spheres = 1};
    const float scales[] = {std::log(0.4f), std::log(0.02f), std::log(0.02f)};
    const float identity[] = {1.f, 0.f, 0.f, 0.f};
    const float quarter_turn[] = {2.f, 0.f, 0.f, 2.f};
    EXPECT_EQ(eval_camera_clearance_penetration(field, 1.3f, 0.f, 0.f), 0.f);
    EXPECT_NEAR(eval_camera_clearance_penetration(field, 1.3f, 0.f, 0.f, scales, identity), 0.3f, 1.e-6f);
    EXPECT_EQ(eval_camera_clearance_penetration(field, 1.3f, 0.f, 0.f, scales, quarter_turn), 0.f);
    EXPECT_NEAR(eval_camera_clearance_penetration(field, 0.f, 1.3f, 0.f, scales, quarter_turn), 0.3f, 1.e-6f);
    EXPECT_EQ(eval_camera_clearance_penetration(field, 0.f, 0.f, 0.f, scales, identity), 1.f);
}

TEST(MRNFStrategyTest, ServCameraClearanceHashExactnessTranslatedCoordsAndPerCameraMonotonicity) {
    using namespace lfs::training::mrnf_strategy;

    // 1. Multiscale spatial hash vs brute-force exactness across 180 spheres translated to large
    //    UTM-like coordinates (P0-2 overflow-safety regression test).
    constexpr float kOffX = 350000.0f;
    constexpr float kOffY = -420000.0f;
    constexpr float kOffZ = 125000.0f;
    std::vector<CameraClearanceSphere> spheres;
    spheres.reserve(180);
    for (int i = 0; i < 180; ++i) {
        const float angle = 0.19f * static_cast<float>(i);
        const float rad_orbit = 4.0f + 0.08f * static_cast<float>(i);
        const float r = 0.25f * std::pow(2.0f, static_cast<float>(i % 5) * 0.85f);
        spheres.push_back(CameraClearanceSphere{
            kOffX + rad_orbit * std::cos(angle),
            kOffY + 0.3f * std::sin(0.5f * static_cast<float>(i)),
            kOffZ + rad_orbit * std::sin(angle),
            1.0f / r});
    }

    CameraClearance cc;
    ASSERT_TRUE(cc.build_from_spheres(spheres));
    EXPECT_EQ(cc.num_spheres(), 180);
    EXPECT_GE(cc.num_levels(), 2);

    const auto hp = cc.host_params();
    auto direct = hp;
    direct.num_levels = 0;
    const float identity[] = {1.f, 0.f, 0.f, 0.f};
    for (float sigma : {0.25f, 4.f}) {
        const float scales[] = {std::log(sigma), -4.f, -4.f};
        for (const auto& s : spheres) {
            const float x = s.x + 1.3f / s.inv_r;
            EXPECT_NEAR(eval_camera_clearance_penetration(hp, x, s.y, s.z, scales, identity),
                        eval_camera_clearance_penetration(direct, x, s.y, s.z, scales, identity), 1.e-6f);
        }
    }
    auto brute_pen = [&](const float x, const float y, const float z) {
        float m = 0.0f;
        for (const auto& s : spheres) {
            const float dx = x - s.x, dy = y - s.y, dz = z - s.z;
            const float nr2 = (dx * dx + dy * dy + dz * dz) * (s.inv_r * s.inv_r);
            if (nr2 < 1.0f)
                m = std::max(m, 1.0f - std::sqrt(nr2));
        }
        return m;
    };
    for (int q = 0; q < 240; ++q) {
        const float t = 0.13f * static_cast<float>(q);
        const float qx = kOffX + (2.0f + 0.07f * q) * std::cos(t);
        const float qy = kOffY + 0.2f * std::sin(t);
        const float qz = kOffZ + (2.0f + 0.07f * q) * std::sin(t);
        EXPECT_NEAR(eval_camera_clearance_penetration(hp, qx, qy, qz), brute_pen(qx, qy, qz), 1e-5f);
    }

    // 2. Checkpoint write/read round-trip preserves exact queries.
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    cc.write(ss);
    ss.seekg(0);
    CameraClearance cc2;
    cc2.read(ss);
    ASSERT_TRUE(cc2.valid());
    EXPECT_EQ(cc2.num_spheres(), 180);
    EXPECT_NEAR(
        eval_camera_clearance_penetration(cc2.host_params(), spheres[10].x, spheres[10].y, spheres[10].z),
        1.0f, 1e-5f);

    // 3. Per-camera monotonicity catches overlapping-sphere entry where global max decreases (P1-8).
    CameraClearance overlap;
    ASSERT_TRUE(overlap.build_from_spheres({
        CameraClearanceSphere{0.0f, 0.0f, 0.0f, 1.0f}, // sphere A: center 0, r=1
        CameraClearanceSphere{1.2f, 0.0f, 0.0f, 1.0f}, // sphere B: center 1.2, r=1
    }));
    const auto op = overlap.host_params();
    // Old pos x=0.15: pen_A = 0.85, pen_B = 0.0.
    // New pos x=0.45: pen_A = 0.55, pen_B = 0.25 -> global max dropped (0.85 -> 0.55) but B increased!
    EXPECT_TRUE(any_camera_clearance_penetration_increases(op, 0.15f, 0.0f, 0.0f, 0.45f, 0.0f, 0.0f));
    // Moving outward away from both spheres (x=0.15 -> x=-0.50): pen_A drops 0.85->0.50, pen_B stays 0.0.
    EXPECT_FALSE(any_camera_clearance_penetration_increases(op, 0.15f, 0.0f, 0.0f, -0.50f, 0.0f, 0.0f));

    // 4. Fail-open on too few cameras or landmarks.
    CameraClearance empty_cc;
    EXPECT_FALSE(empty_cc.build({}, Tensor::zeros({100, 3}, Device::CPU)));
    EXPECT_FALSE(empty_cc.valid());
}

TEST(MRNFStrategyTest, ServSignedEvidenceInvariantsAndSymmetricRayDepthGuard) {
    using namespace lfs::training::signed_evidence;

    // 1. Single sighting: C == 0, n_eff ~= 1, |v| ~= 1, distinct_observers == 1.
    float st[kStateStride] = {};
    const int b0 = compute_observer_bucket(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f);
    ASSERT_GE(b0, 0);
    ASSERT_LT(b0, kNumObserverBuckets);
    observe_opacity_gradient(st, -1e-3f, b0); // negative grad -> positive vote (+1)
    auto ev = evaluate(st);
    EXPECT_GT(ev.signed_ratio, 0.99f);
    EXPECT_NEAR(ev.coherence, 0.0f, 1e-5f);
    EXPECT_NEAR(ev.n_eff, 1.0f, 1e-2f);
    EXPECT_EQ(ev.distinct_observers, 1);
    EXPECT_FALSE(has_strong_positive_consensus(ev));

    // 1b. Single-camera repetition (and concentric dual-fisheye pair in the same cell):
    //     even after 10 unanimous sightings from the same physical position (high n_eff & C),
    //     distinct_observers stays 1 and MUST NOT satisfy any multi-view predicate (P1-2).
    const int b0_concentric = compute_observer_bucket(0.01f, 0.01f, 0.01f, 0.0f, 0.0f, 0.0f, 10.0f);
    EXPECT_EQ(b0_concentric, b0);
    for (int k = 0; k < 10; ++k)
        observe_opacity_gradient(st, -1e-3f, (k % 2 == 0) ? b0 : b0_concentric);
    ev = evaluate(st);
    EXPECT_GT(ev.n_eff, 5.0f);
    EXPECT_GT(ev.coherence, 0.99f);
    EXPECT_EQ(ev.distinct_observers, 1);
    EXPECT_FALSE(has_strong_positive_consensus(ev));
    EXPECT_FALSE(is_multiview_carved(ev));
    EXPECT_FALSE(is_multiview_conflicted(ev));

    // 2. Unanimous positive sightings from >= 4 distinct physical observers satisfy consensus & invariants.
    float st_pos[kStateStride] = {};
    for (int k = 0; k < 6; ++k)
        observe_opacity_gradient(st_pos, -1e-3f, k);
    ev = evaluate(st_pos);
    EXPECT_LE(std::abs(st_pos[0]), st_pos[1] + 1e-5f);
    EXPECT_LE(st_pos[2], st_pos[1] * st_pos[1] + 1e-5f);
    EXPECT_GT(ev.coherence, 0.99f);
    EXPECT_GT(ev.n_eff, 5.0f);
    EXPECT_EQ(ev.distinct_observers, 6);
    EXPECT_TRUE(has_strong_positive_consensus(ev));
    EXPECT_FALSE(is_multiview_carved(ev));

    // 3. Alternating conflicting sightings across distinct observers (both positive & negative buckets)
    //    yield low C ~ 0 and multiview conflict, whereas alternating conflict from ONE single observer
    //    MUST NOT trigger multiview conflict.
    float st_conf_1cam[kStateStride] = {};
    for (int k = 0; k < 10; ++k)
        observe_opacity_gradient(st_conf_1cam, (k % 2 == 0) ? 1e-3f : -1e-3f, b0);
    EXPECT_FALSE(is_multiview_conflicted(evaluate(st_conf_1cam)));

    float st_conf[kStateStride] = {};
    for (int k = 0; k < 10; ++k)
        observe_opacity_gradient(st_conf, (k % 2 == 0) ? 1e-3f : -1e-3f, k % 6);
    const auto ev_conf = evaluate(st_conf);
    EXPECT_LT(ev_conf.coherence, 0.05f);
    EXPECT_EQ(ev_conf.distinct_observers, 6);
    EXPECT_EQ(ev_conf.pos_observers, 3);
    EXPECT_EQ(ev_conf.neg_observers, 3);
    EXPECT_TRUE(is_multiview_conflicted(ev_conf));
    EXPECT_FALSE(has_strong_positive_consensus(ev_conf));
    EXPECT_FALSE(is_multiview_carved(ev_conf));

    // 3b. Polarity isolation (Astra P1-1): 3 distinct positive observers followed by 10 negative votes
    //     from ONE single camera must NOT trigger multiview carve (neg_observers == 1 < 3) or conflict.
    float st_mixed[kStateStride] = {};
    for (int k = 0; k < 3; ++k)
        observe_opacity_gradient(st_mixed, -1e-3f, k);
    for (int k = 0; k < 10; ++k)
        observe_opacity_gradient(st_mixed, 1e-3f, 3);
    const auto ev_mixed = evaluate(st_mixed);
    EXPECT_EQ(ev_mixed.neg_observers, 1);
    EXPECT_FALSE(is_multiview_carved(ev_mixed));
    EXPECT_FALSE(has_strong_positive_consensus(ev_mixed));
    EXPECT_FALSE(is_multiview_conflicted(ev_mixed));

    // 3c. Stale opposite-polarity AND same-polarity expiry (Astra P1-1):
    //     (i) Strong positive consensus expires stale negative mask.
    float st_expire[kStateStride] = {};
    for (int k = 0; k < 3; ++k)
        observe_opacity_gradient(st_expire, 1e-3f, k);
    ASSERT_EQ(evaluate(st_expire).neg_observers, 3);
    for (int k = 0; k < 16; ++k)
        observe_opacity_gradient(st_expire, -1e-3f, 4 + (k % 6));
    EXPECT_EQ(evaluate(st_expire).neg_observers, 0);
    observe_opacity_gradient(st_expire, 1e-3f, 9);
    EXPECT_EQ(evaluate(st_expire).neg_observers, 1);

    //     (ii) Same-polarity expiry under Astra's 210-sighting single-camera attack:
    //          3 early negative observers followed by 200 alternating votes + 10 negative votes
    //          from one camera MUST expire the 3 old observers so neg_observers == 1 and carved == false!
    float st_same_exp[kStateStride] = {};
    for (int k = 0; k < 3; ++k)
        observe_opacity_gradient(st_same_exp, 1e-3f, k);
    for (int j = 1; j <= 210; ++j)
        observe_opacity_gradient(st_same_exp, (j > 200 || j % 2 == 0) ? 1e-3f : -1e-3f, 3);
    const auto ev_same_exp = evaluate(st_same_exp);
    EXPECT_EQ(ev_same_exp.neg_observers, 1);
    EXPECT_FALSE(is_multiview_carved(ev_same_exp));

    // 4. Unanimous negative sightings (positive opacity grad -> loss wants opacity lower) across
    //    distinct observers trigger carve, while 1 observer does not.
    float st_neg_1cam[kStateStride] = {};
    for (int k = 0; k < 6; ++k)
        observe_opacity_gradient(st_neg_1cam, 1e-3f, b0);
    EXPECT_FALSE(is_multiview_carved(evaluate(st_neg_1cam)));

    float st_neg[kStateStride] = {};
    for (int k = 0; k < 6; ++k)
        observe_opacity_gradient(st_neg, 1e-3f, k + 4); // spans bits 4..9 of obs_neg
    const auto ev_neg = evaluate(st_neg);
    EXPECT_EQ(ev_neg.distinct_observers, 6);
    EXPECT_EQ(ev_neg.neg_observers, 6);
    EXPECT_TRUE(is_multiview_carved(ev_neg));
    EXPECT_FALSE(has_strong_positive_consensus(ev_neg));

    // 4b. All 21 observer buckets per polarity remain finite normal floats in {0.0f} U (1.0f, 2.0f)
    //     and decode exact observer cardinality; a 1-supporting vs 2-carving single-view floater
    //     is detected as conflicted (while 3-pos + 1-neg above remains protected).
    float st_all[kStateStride] = {};
    for (int b = 0; b < kNumObserverBuckets; ++b) {
        observe_opacity_gradient(st_all, -1e-3f, b);
        for (int s = 4; s < kStateStride; ++s) {
            EXPECT_TRUE(std::isfinite(st_all[s]));
            EXPECT_TRUE(st_all[s] == 0.0f || (st_all[s] > 1.0f && st_all[s] < 2.0f));
        }
        EXPECT_EQ(evaluate(st_all).pos_observers, b + 1);
        EXPECT_EQ(evaluate(st_all).distinct_observers, b + 1);
    }
    float st_1v2[kStateStride] = {};
    for (int k = 0; k < 6; ++k) {
        observe_opacity_gradient(st_1v2, -1e-3f, 0);          // 1 supporting camera
        observe_opacity_gradient(st_1v2, 1e-3f, 1 + (k % 2)); // 2 distinct carving cameras
    }
    const auto ev_1v2 = evaluate(st_1v2);
    EXPECT_EQ(ev_1v2.pos_observers, 1);
    EXPECT_EQ(ev_1v2.neg_observers, 2);
    EXPECT_EQ(ev_1v2.distinct_observers, 3);
    EXPECT_TRUE(is_multiview_conflicted(ev_1v2));
    EXPECT_EQ(compute_observer_bucket(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f), -1);
    EXPECT_EQ(compute_observer_bucket(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), -1);

    // 4c. Concentric rig cameras straddling a quantization cell boundary with float32 jitter
    //     around (0, 0, 1) must cluster order-independently into the exact same observer bucket,
    //     even when nearby non-concentric cameras at 0.0015 precede them.
    {
        auto splat_cc = create_mrnf_test_splat_data(4, 0);
        MRNF strat_cc(splat_cc);
        auto opt_cc = vanilla_mrnf_params();
        opt_cc.max_cap = 8;
        strat_cc.initialize(opt_cc);
        std::vector<std::shared_ptr<Camera>> cams;
        cams.push_back(make_hull_camera(-0.0015f, 0.0f, 1.0f, 1));
        cams.push_back(make_hull_camera(0.0f, -0.0015f, 1.0f, 2));
        cams.push_back(make_hull_camera(0.0015f, 0.0f, 1.0f, 3));
        cams.push_back(make_hull_camera(0.0f, 0.0f, 1.0f, 10));
        cams.push_back(make_hull_camera(-5e-8f, 4e-8f, 1.0f - 6e-8f, 11));
        cams.push_back(make_hull_camera(5e-8f, -4e-8f, 1.0f + 6e-8f, 12));
        cams.push_back(make_hull_camera(-3e-8f, -3e-8f, 1.0f - 2e-8f, 13));
        cams.push_back(make_hull_camera(5.0f, 0.0f, 1.0f, 14));
        DatasetConfig cfg;
        cfg.test_every = 1000;
        strat_cc.set_training_dataset(std::make_shared<CameraDataset>(std::move(cams), cfg, CameraDataset::Split::ALL));
        const auto& opt_ref = strat_cc.get_optimizer();
        const int b10 = opt_ref.signed_evidence_observer_bucket(10);
        ASSERT_GE(b10, 0);
        EXPECT_EQ(opt_ref.signed_evidence_observer_bucket(11), b10);
        EXPECT_EQ(opt_ref.signed_evidence_observer_bucket(12), b10);
        EXPECT_EQ(opt_ref.signed_evidence_observer_bucket(13), b10);
    }

    // 5. Symmetric ray_depth::propose gives exact odd symmetry under zero-mean gradient flip,
    //    and commit blocks inward move deeper into camera clearance while allowing outward move.
    float row_pos[ray_depth::kStateStride] = {0, 0, 0, 0.5f, 0, 0};
    float row_neg[ray_depth::kStateStride] = {0, 0, 0, 0.5f, 0, 0};
    float mean[3] = {0.0f, 0.0f, 4.0f};
    float scale[3] = {-2.0f, -2.0f, -2.0f};
    float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float cam[3] = {0.0f, 0.0f, 0.0f};
    float gp[3] = {0.0f, 0.0f, 0.05f};
    float gn[3] = {0.0f, 0.0f, -0.05f};
    const auto pp = ray_depth::propose(row_pos, mean, scale, rot, cam, gp, 0.01f, 0.01f, /*symmetric=*/true);
    const auto pn = ray_depth::propose(row_neg, mean, scale, rot, cam, gn, 0.01f, 0.01f, /*symmetric=*/true);
    EXPECT_NEAR(pp.dt, -pn.dt, 1e-6f);

    CameraClearance guard_cc;
    ASSERT_TRUE(guard_cc.build_from_spheres({mrnf_strategy::CameraClearanceSphere{0.0f, 0.0f, 0.0f, 1.0f / 5.0f}}));
    const auto gp_cc = guard_cc.host_params();
    float m_in[3] = {0.0f, 0.0f, 3.0f};
    float s_in[3] = {-2.0f, -2.0f, -2.0f};
    float r_in[ray_depth::kStateStride] = {0, 0, 0, 0, 0, 0};
    ray_depth::commit(r_in, m_in, s_in, cam, -0.2f, true, 100.0f, &gp_cc);
    EXPECT_NEAR(m_in[2], 3.0f, 1e-6f); // inward move blocked by clearance!
    ray_depth::commit(r_in, m_in, s_in, cam, 0.2f, true, 100.0f, &gp_cc);
    EXPECT_GT(m_in[2], 3.5f); // outward move allowed!
}

TEST(MRNFStrategyTest, ServCameraClearanceBuildResistsCloseOutliersAndCoversNearDomes) {
    using namespace lfs::training::mrnf_strategy;

    // 1. Multi-camera trajectory (cam_extent = 35m) with 4 isolated close outlier landmarks at 0.15m
    //    around camera 0 and real surface shells at 2.2m and 3.2m. The robust lower quantile (~p10,
    //    >= 5th nearest) must resist the close outliers and build a radius covering 0.5-1.2m domes
    //    while staying strictly clear of the 2.2m real surface.
    std::vector<SupportEnvelopeCameraSample> cams;
    cams.reserve(8);
    for (int i = 0; i < 8; ++i) {
        SupportEnvelopeCameraSample sample{};
        sample.position = {5.0f * static_cast<float>(i), 0.0f, 0.0f};
        cams.push_back(sample);
    }

    std::vector<float> pts;
    auto push_pt = [&](const float x, const float y, const float z) {
        pts.push_back(x);
        pts.push_back(y);
        pts.push_back(z);
    };
    // 4 close noise outliers at 0.15m from camera 0.
    push_pt(0.15f, 0.0f, 0.0f);
    push_pt(-0.15f, 0.0f, 0.0f);
    push_pt(0.0f, 0.15f, 0.0f);
    push_pt(0.0f, -0.15f, 0.0f);
    // 20 real landmarks at 2.2m around camera 0.
    for (int i = 0; i < 20; ++i) {
        const float a = 6.2831853f * static_cast<float>(i) / 20.0f;
        push_pt(2.2f * std::cos(a), 0.0f, 2.2f * std::sin(a));
    }
    // 40 real landmarks at 3.2m around camera 0.
    for (int i = 0; i < 40; ++i) {
        const float a = 6.2831853f * static_cast<float>(i) / 40.0f;
        const float y = (i % 2 == 0) ? 0.5f : -0.5f;
        const float rad = std::sqrt(3.2f * 3.2f - y * y);
        push_pt(rad * std::cos(a), y, rad * std::sin(a));
    }
    // Landmarks around the remaining cameras at 2.5m.
    for (int c = 1; c < 8; ++c) {
        for (int i = 0; i < 8; ++i) {
            const float a = 6.2831853f * static_cast<float>(i) / 8.0f;
            push_pt(5.0f * static_cast<float>(c), 2.5f * std::cos(a), 2.5f * std::sin(a));
        }
    }

    const size_t n_pts = pts.size() / 3u;
    const auto means = Tensor::from_vector(pts, {n_pts, 3}, Device::CPU);
    CameraClearance cc;
    ASSERT_TRUE(cc.build(cams, means));
    ASSERT_TRUE(cc.valid());
    EXPECT_EQ(cc.num_spheres(), 8);

    const auto hp = cc.host_params();
    // World-in-world dome zone (0.5m and 1.0m from camera 0) sits well inside clearance.
    EXPECT_GT(eval_camera_clearance_penetration(hp, 0.0f, 0.5f, 0.0f), 0.50f);
    EXPECT_GT(eval_camera_clearance_penetration(hp, 0.0f, 1.0f, 0.0f), 0.20f);
    // Real surface at 2.2m stays completely outside clearance.
    EXPECT_FLOAT_EQ(eval_camera_clearance_penetration(hp, 0.0f, 2.2f, 0.0f), 0.0f);

    // 2. Existing sanity bound: radius stays capped at kMaxExtentFraction (0.15) * cam_extent.
    std::vector<SupportEnvelopeCameraSample> small_cams(4);
    small_cams[0].position = {0.0f, 0.0f, 0.0f};
    small_cams[1].position = {4.0f, 0.0f, 0.0f};
    small_cams[2].position = {2.0f, 0.0f, 0.0f};
    small_cams[3].position = {1.0f, 0.0f, 0.0f};
    std::vector<float> far_pts;
    for (int i = 0; i < 80; ++i) {
        const float a = 6.2831853f * static_cast<float>(i) / 80.0f;
        far_pts.push_back(2.0f + 20.0f * std::cos(a));
        far_pts.push_back(20.0f * std::sin(a));
        far_pts.push_back(0.0f);
    }
    CameraClearance capped_cc;
    ASSERT_TRUE(capped_cc.build(small_cams, Tensor::from_vector(far_pts, {80, 3}, Device::CPU)));
    const auto hp_cap = capped_cc.host_params();
    // cam_extent = 4.0 -> max_r_cap = 0.60.
    EXPECT_NEAR(eval_camera_clearance_penetration(hp_cap, 0.0f, 0.30f, 0.0f), 0.50f, 1e-4f);
    EXPECT_FLOAT_EQ(eval_camera_clearance_penetration(hp_cap, 0.0f, 0.65f, 0.0f), 0.0f);
}

TEST(MRNFStrategyTest, ServSignedEvidenceBroadenedDecayRetireAndGlobalGrowthModeration) {
    using namespace lfs::training::signed_evidence;
    constexpr size_t N = 5;
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };

    // Build 5 distinct signed-evidence rows (all tested OUTSIDE camera clearance):
    //   0: clean strong positive consensus (6 pos observers)
    //   1: multiview carved (6 neg observers)
    //   2: strongly multiview conflicted (3 pos + 3 neg observers, 10 alternating sightings)
    //   3: weakly multiview conflicted (1 pos + 2 neg observers -> conflicted, but not strong)
    //   4: neutral / single observer (1 pos sighting)
    std::vector<float> se_host(N * static_cast<size_t>(kStateStride), 0.0f);
    auto row_ptr = [&](const size_t idx) { return se_host.data() + idx * static_cast<size_t>(kStateStride); };

    for (int k = 0; k < 6; ++k)
        observe_opacity_gradient(row_ptr(0), -1e-3f, k);
    for (int k = 0; k < 6; ++k)
        observe_opacity_gradient(row_ptr(1), 1e-3f, k);
    for (int k = 0; k < 10; ++k)
        observe_opacity_gradient(row_ptr(2), (k % 2 == 0) ? 1e-3f : -1e-3f, k % 6);
    for (int k = 0; k < 6; ++k) {
        observe_opacity_gradient(row_ptr(3), -1e-3f, 0);
        observe_opacity_gradient(row_ptr(3), 1e-3f, 1 + (k % 2));
    }
    observe_opacity_gradient(row_ptr(4), -1e-3f, 0);

    ASSERT_TRUE(has_strong_positive_consensus(evaluate(row_ptr(0))));
    ASSERT_TRUE(is_multiview_carved(evaluate(row_ptr(1))));
    ASSERT_TRUE(is_multiview_conflicted(evaluate(row_ptr(2))));
    ASSERT_GE(evaluate(row_ptr(2)).neg_observers, 3);
    ASSERT_TRUE(is_multiview_conflicted(evaluate(row_ptr(3))));
    ASSERT_EQ(evaluate(row_ptr(3)).neg_observers, 2);

    const auto se_dev = Tensor::from_vector(
        se_host, {N, static_cast<size_t>(kStateStride)}, Device::CUDA);

    // The positive row is centred outside the sphere but its near support is at 0.7 r.
    {
        CameraClearance clearance;
        ASSERT_TRUE(clearance.build_from_spheres({mrnf_strategy::CameraClearanceSphere{0.f, 0.f, 0.f, 1.f}}));
        const auto field = clearance.kernel_params();
        auto means = Tensor::from_vector(std::vector<float>{1.3f, 0.f, 0.f}, {1, 3}, Device::CUDA);
        auto q = Tensor::from_vector(std::vector<float>{1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::full({1, 3}, std::log(0.4f), Device::CUDA);
        auto op = Tensor::full({1}, raw_of(0.85f), Device::CUDA);
        auto reach = Tensor::full({1}, 0.05f, Device::CUDA);
        mrnf_strategy::launch_mrnf_decay(
            op.ptr<float>(), scales.ptr<float>(), nullptr, 0, 0.01f, 0.f, 0.f, 1, nullptr,
            nullptr, reach.ptr<float>(), true, false, 0.f, nullptr, 0, -1.f,
            means.ptr<float>(), &field, se_dev.ptr<float>(), q.ptr<float>());
        EXPECT_NEAR(op.cpu().to_vector()[0], raw_of(0.828f), 1.e-5f);
        auto peak = Tensor::full({1}, 0.2f, Device::CUDA);
        auto renders = Tensor::full({1}, 40.f, Device::CUDA);
        auto eligible = Tensor::empty({1}, Device::CUDA, DataType::Bool);
        auto key = Tensor::empty({1}, Device::CUDA);
        mrnf_strategy::SubsurfaceEvidenceArgs evidence{};
        evidence.camera_clearance = field;
        evidence.means = means.ptr<float>();
        evidence.rotations = q.ptr<float>();
        evidence.log_scales = scales.ptr<float>();
        evidence.signed_evidence = se_dev.ptr<float>();
        mrnf_strategy::launch_mrnf_retire_candidates_and_key(
            peak.ptr<float>(), renders.ptr<float>(), op.ptr<float>(), nullptr, nullptr, nullptr, 0,
            reach.ptr<float>(), 30.f, 0.5f, 0.04f, 1, eligible.ptr<bool>(), key.ptr<float>(), nullptr, &evidence);
        EXPECT_TRUE(eligible.cpu().to_vector_bool()[0]);
        EXPECT_LT(key.cpu().to_vector()[0], -0.6f);
    }

    // 1. Outside-clearance opacity decay: carved (1) and strongly conflicted (2) receive accelerated
    //    decay and lose reach/solid-opacity shelter, while clean positive (0), weakly conflicted (3),
    //    and neutral (4) preserve identical clean-surface decay.
    {
        auto op_dev = Tensor::full({N}, raw_of(0.85f), Device::CUDA);
        auto sc_dev = Tensor::full({N, 3}, std::log(0.2f), Device::CUDA);
        const auto reach_dev = Tensor::full({N}, 0.1f, Device::CUDA);
        mrnf_strategy::launch_mrnf_decay(
            op_dev.ptr<float>(), sc_dev.ptr<float>(), nullptr, 0,
            /*opacity_decay=*/0.01f, /*scale_decay=*/0.0f, /*train_t=*/0.0f, N, nullptr,
            /*rendered_count=*/nullptr, reach_dev.ptr<float>(),
            /*opaque_preserving=*/false, /*scale_decay_rendered_only=*/false,
            /*max_elongation_ratio=*/0.0f, /*planar_surfel_mask=*/nullptr, 0,
            /*opacity_decay_solid=*/0.0005f, /*means=*/nullptr, /*camera_clearance=*/nullptr,
            se_dev.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto raw_after = op_dev.cpu().to_vector();
        auto sig = [](const float x) { return 1.0f / (1.0f + std::exp(-x)); };
        EXPECT_FLOAT_EQ(raw_after[0], raw_after[4]);
        EXPECT_FLOAT_EQ(raw_after[3], raw_after[4]);
        EXPECT_GT(sig(raw_after[0]), 0.849f);
        EXPECT_LT(sig(raw_after[1]), 0.830f);
        EXPECT_LT(sig(raw_after[2]), 0.840f);
    }

    // 2. Covered factor & retirement eligibility outside clearance: carved (1) and strongly conflicted (2)
    //    drop `kept` shelter and become retirement-eligible; clean positive (0), weakly conflicted (3),
    //    and neutral (4) stay kept.
    {
        const auto peak_dev = Tensor::full({N}, 0.02f, Device::CUDA);
        const auto renders_dev = Tensor::full({N}, 100.0f, Device::CUDA);
        const auto raw_op_dev = Tensor::full({N}, raw_of(0.80f), Device::CUDA);
        const auto scales_dev = Tensor::full({N, 3}, std::log(7.0f), Device::CUDA);
        auto factor_dev = Tensor::empty({N}, Device::CUDA);
        mrnf_strategy::launch_mrnf_covered_factor(
            peak_dev.ptr<float>(), renders_dev.ptr<float>(), raw_op_dev.ptr<float>(),
            scales_dev.ptr<float>(), 30.0f, 0.5f, std::log(6.0f), N, factor_dev.ptr<float>(),
            nullptr, nullptr, nullptr, se_dev.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto f = factor_dev.cpu().to_vector();
        EXPECT_LT(f[0], 0.05f);
        EXPECT_FLOAT_EQ(f[1], 1.0f);
        EXPECT_FLOAT_EQ(f[2], 1.0f);
        EXPECT_LT(f[3], 0.05f);
        EXPECT_LT(f[4], 0.05f);

        const auto pre_kept = Tensor::full({N}, 0.025f, Device::CUDA);
        auto eligible_dev = Tensor::empty({N}, Device::CUDA, DataType::Bool);
        auto key_dev = Tensor::empty({N}, Device::CUDA, DataType::Float32);
        mrnf_strategy::SubsurfaceEvidenceArgs subsurf{};
        subsurf.signed_evidence = se_dev.ptr<float>();
        mrnf_strategy::launch_mrnf_retire_candidates_and_key(
            peak_dev.ptr<float>(), renders_dev.ptr<float>(), raw_op_dev.ptr<float>(),
            nullptr, nullptr, nullptr, 0, pre_kept.ptr<float>(),
            30.0f, 0.5f, 0.01f, N, eligible_dev.ptr<bool>(), key_dev.ptr<float>(), nullptr, &subsurf);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto elig = eligible_dev.cpu().to_vector_bool();
        EXPECT_FALSE(elig[0]);
        EXPECT_TRUE(elig[1]);
        EXPECT_TRUE(elig[2]);
        EXPECT_FALSE(elig[3]);
        EXPECT_FALSE(elig[4]);
    }

    // 3. Global signed_evidence growth moderation: non-giant splats outside clearance still receive
    //    linear NEED capping (w = min(x^3, x) = x) whenever carved (1) or conflicted (2, 3), while
    //    clean positive (0) and neutral (4) preserve full cubic growth (w = x^3 = 64).
    {
        auto err_dev = Tensor::full({N}, 4.0f, Device::CUDA);
        const auto small_scales_dev = Tensor::full({N, 3}, std::log(0.2f), Device::CUDA);
        mrnf_strategy::SubsurfaceBurialGrowthArgs burial{};
        burial.log_scales = small_scales_dev.ptr<float>();
        burial.signed_evidence = se_dev.ptr<float>();
        burial.giant_log_size_floor = std::log(6.0f);
        mrnf_strategy::launch_fold_need(
            err_dev.ptr<float>(), /*error_scale=*/1.0f, /*error_max=*/10.0f, /*power=*/3.0f,
            N, nullptr, &burial);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto w = err_dev.cpu().to_vector();
        EXPECT_NEAR(w[0], 64.0f, 1e-4f);
        EXPECT_NEAR(w[1], 4.0f, 1e-4f);
        EXPECT_NEAR(w[2], 4.0f, 1e-4f);
        EXPECT_NEAR(w[3], 4.0f, 1e-4f);
        EXPECT_NEAR(w[4], 64.0f, 1e-4f);
    }
}

TEST(MRNFStrategyTest, ObserverBucketingCollapsesNonConcentricDualLensPairsWithoutMergingWalkPoses) {
    using namespace lfs::training::signed_evidence;

    const auto make_named_cam = [](float x, float y, float z, int uid, const std::string& name, int camera_id = 1,
                                   std::optional<double> capture_s = std::nullopt) {
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {-x, -y, -z};
        auto R = Tensor::from_vector(R_data, TensorShape({3, 3}), Device::CPU).cuda();
        auto T = Tensor::from_vector(T_data, TensorShape({3}), Device::CPU).cuda();
        auto cam = std::make_shared<Camera>(
            R, T, 100.f, 100.f, 4.f, 4.f, Tensor(), Tensor(),
            CameraModelType::FISHEYE, name, "", std::filesystem::path{}, 8, 8, uid, camera_id);
        if (capture_s)
            cam->set_capture_seconds(*capture_s);
        return cam;
    };

    // Scene scale = 10 m -> concentric_r = 1 mm, observer_cell = 2 cm.
    // A physical 3 cm Osmo 360 lens separation exceeds both concentric_r (30x) and observer_cell (1.5x).
    constexpr float kSceneScale = 10.0f;
    constexpr float kObserverInvCell = 1.0f / (2e-3f * kSceneScale);
    constexpr float kBaseline = 0.03f;

    const auto build_cameras = [&]() {
        std::vector<std::shared_ptr<Camera>> cams;
        // 8 walking rig poses spaced 0.5 m apart along +X, each with a 3 cm Z-axis lens pair.
        for (int k = 0; k < 8; ++k) {
            const float x = 0.5f * static_cast<float>(k);
            const std::string prefix = "rig_0000000000" + std::to_string(k);
            cams.push_back(make_named_cam(x, 0.0f, 0.0f, 100 + 2 * k, prefix + "_lens1.jpg", 1));
            cams.push_back(make_named_cam(x, 0.0f, -kBaseline, 100 + 2 * k + 1, prefix + "_lens2.jpg", 2));
        }
        // Pinhole cubemap faces cut from a dual-lens pair at 3 cm separation.
        cams.push_back(make_named_cam(5.0f, 1.0f, 0.0f, 200, "clip01_rig_000099_lens1_px.jpg", 1));
        cams.push_back(make_named_cam(5.0f, 1.0f, -kBaseline, 201, "clip01_rig_000099_lens2_f.jpg", 2));
        // Generic names sharing capture_seconds() across distinct camera_ids at 3 cm separation.
        cams.push_back(make_named_cam(6.0f, -1.0f, 0.0f, 300, "camA_0010.jpg", 1, 12.345));
        cams.push_back(make_named_cam(6.0f, -1.0f, -kBaseline, 301, "camB_0010.jpg", 2, 12.345));
        return cams;
    };

    const auto run_bucketing = [&](std::vector<std::shared_ptr<Camera>> cams) {
        auto splat = create_mrnf_test_splat_data(4, 0);
        splat.set_scene_scale(kSceneScale);
        MRNF strat(splat);
        auto opt = vanilla_mrnf_params();
        opt.max_cap = 8;
        strat.initialize(opt);
        DatasetConfig cfg;
        cfg.test_every = 1000;
        strat.set_training_dataset(std::make_shared<CameraDataset>(std::move(cams), cfg, CameraDataset::Split::ALL));
        std::unordered_map<int, int> buckets;
        const auto& opt_ref = strat.get_optimizer();
        for (int k = 0; k < 8; ++k) {
            buckets[100 + 2 * k] = opt_ref.signed_evidence_observer_bucket(100 + 2 * k);
            buckets[100 + 2 * k + 1] = opt_ref.signed_evidence_observer_bucket(100 + 2 * k + 1);
        }
        for (const int uid : {200, 201, 300, 301})
            buckets[uid] = opt_ref.signed_evidence_observer_bucket(uid);
        return buckets;
    };

    auto cams_fwd = build_cameras();
    auto cams_rev = build_cameras();
    std::reverse(cams_rev.begin(), cams_rev.end());

    const auto buckets_fwd = run_bucketing(std::move(cams_fwd));
    const auto buckets_rev = run_bucketing(std::move(cams_rev));

    // Order-independence: reversed insertion order must yield identical buckets for every UID.
    EXPECT_EQ(buckets_fwd, buckets_rev);

    // Every 3 cm dual-lens pair collapses into ONE observer bucket computed at its midpoint.
    std::unordered_set<int> walk_buckets;
    for (int k = 0; k < 8; ++k) {
        const int b1 = buckets_fwd.at(100 + 2 * k);
        const int b2 = buckets_fwd.at(100 + 2 * k + 1);
        const int expected = compute_observer_bucket(
            0.5f * static_cast<float>(k), 0.0f, -0.5f * kBaseline, 0.0f, 0.0f, 0.0f, kObserverInvCell);
        ASSERT_GE(b1, 0);
        EXPECT_EQ(b1, b2) << "walking pose " << k;
        EXPECT_EQ(b1, expected) << "walking pose " << k;
        walk_buckets.insert(b1);
    }
    // Distinct walking poses must NOT be merged into a single observer bucket.
    EXPECT_GE(walk_buckets.size(), 5u);

    // Pinhole-view suffix pair and capture-timestamp pair must each collapse to one bucket.
    EXPECT_GE(buckets_fwd.at(200), 0);
    EXPECT_EQ(buckets_fwd.at(200), buckets_fwd.at(201));
    EXPECT_GE(buckets_fwd.at(300), 0);
    EXPECT_EQ(buckets_fwd.at(300), buckets_fwd.at(301));
}

TEST(MRNFStrategyTest, SplitParentsResetsPeakAndRenderHistoryOnBothChildren) {
    auto splats = create_mrnf_test_splat_data(4, 0);
    MRNF strategy(splats);
    auto params = vanilla_mrnf_params();
    params.max_cap = 16;
    strategy.initialize(params);

    const size_t n = static_cast<size_t>(splats.size());
    ASSERT_EQ(n, 4u);
    strategy._blend_peak = Tensor::full({n}, 0.8f, Device::CUDA);
    strategy._step_blend_peak = Tensor::full({n}, 0.6f, Device::CUDA);
    strategy._renders = Tensor::full({n}, 250.0f, Device::CUDA);
    strategy._blend_peak_scale = 0.5;

    const auto parents = Tensor::from_vector(std::vector<int>{0, 1}, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    const auto [reused, appended] = strategy.split_parents_into_children(parents, 2, false);
    ASSERT_EQ(reused, 0u);
    ASSERT_EQ(appended, 2u);
    ASSERT_EQ(static_cast<size_t>(splats.size()), 6u);

    EXPECT_DOUBLE_EQ(strategy._blend_peak_scale, 1.0);
    // Peak/render tensors extend lazily on the next step; in-place split parents (0, 1)
    // must be cleared immediately while untouched parents (2, 3) retain flushed history.
    const auto peak = strategy._blend_peak.cpu().to_vector();
    const auto step_peak = strategy._step_blend_peak.cpu().to_vector();
    const auto renders = strategy._renders.cpu().to_vector();
    ASSERT_EQ(peak.size(), 4u);
    ASSERT_EQ(step_peak.size(), 4u);
    ASSERT_EQ(renders.size(), 4u);

    for (const size_t child : {size_t{0}, size_t{1}}) {
        EXPECT_FLOAT_EQ(peak[child], 0.0f) << "child " << child;
        EXPECT_FLOAT_EQ(step_peak[child], 0.0f) << "child " << child;
        EXPECT_FLOAT_EQ(renders[child], 0.0f) << "child " << child;
    }
    // Untouched parents (rows 2, 3) retain flushed peak and render history.
    for (const size_t untouched : {size_t{2}, size_t{3}}) {
        EXPECT_NEAR(peak[untouched], 0.4f, 1e-5f) << "row " << untouched;
        EXPECT_NEAR(step_peak[untouched], 0.6f, 1e-5f) << "row " << untouched;
        EXPECT_NEAR(renders[untouched], 250.0f, 1e-4f) << "row " << untouched;
    }
}

TEST(MRNFStrategyTest, CoverageConserving3DSplitPreservesCenterOpacity) {
    const std::vector<float> alphas{0.3f, 0.5f, 0.75f, 0.90f, 0.99f};
    const size_t n = alphas.size();
    std::vector<float> raw(n), log_scales(3 * n), rotations(4 * n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        raw[i] = std::log(alphas[i] / (1.0f - alphas[i]));
        log_scales[3 * i + 0] = -1.0f;
        log_scales[3 * i + 1] = -2.0f;
        log_scales[3 * i + 2] = -3.0f;
        rotations[4 * i + 0] = 1.0f;
    }
    std::vector<int> idx_host(n);
    std::iota(idx_host.begin(), idx_host.end(), 0);
    const auto split_indices = Tensor::from_vector(idx_host, {n}, Device::CUDA).to(DataType::Int64);

    auto positions = Tensor::zeros({n, 3}, Device::CUDA);
    auto quaternions = Tensor::from_vector(rotations, {n, 4}, Device::CUDA);
    auto scales = Tensor::from_vector(log_scales, {n, 3}, Device::CUDA);
    auto sh0 = Tensor::zeros({n, 3}, Device::CUDA);
    auto opacities = Tensor::from_vector(raw, {n}, Device::CUDA);
    auto child_positions = Tensor::empty({n, 3}, Device::CUDA);
    auto child_rotations = Tensor::empty({n, 4}, Device::CUDA);
    auto child_scales = Tensor::empty({n, 3}, Device::CUDA);
    auto child_sh0 = Tensor::empty({n, 3}, Device::CUDA);
    auto child_opacities = Tensor::empty({n}, Device::CUDA);

    kernels::launch_long_axis_split_gaussians_inplace(
        positions.ptr<float>(), quaternions.ptr<float>(), scales.ptr<float>(), sh0.ptr<float>(), nullptr,
        opacities.ptr<float>(), child_positions.ptr<float>(), child_rotations.ptr<float>(),
        child_scales.ptr<float>(), child_sh0.ptr<float>(), nullptr, child_opacities.ptr<float>(),
        split_indices.ptr<int64_t>(), static_cast<int>(n), 0, nullptr,
        /*conserve_axis_scale=*/0.0f, /*preserve_opacity=*/false, nullptr, 0, nullptr, nullptr,
        /*coverage_conserving_3d=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto out_op = opacities.cpu().to_vector();
    const auto out_s = scales.cpu().to_vector();
    const auto sigmoid = [](const double x) { return 1.0 / (1.0 + std::exp(-x)); };
    constexpr double kG = 0.75483960;
    for (size_t i = 0; i < n; ++i) {
        const double o_child = sigmoid(out_op[i]);
        const double composite_center = 1.0 - (1.0 - o_child * kG) * (1.0 - o_child * kG);
        if (alphas[i] <= 0.85f) {
            EXPECT_NEAR(composite_center, alphas[i], 1e-3) << "alpha=" << alphas[i];
        } else {
            EXPECT_GE(composite_center, 0.88) << "alpha=" << alphas[i];
            EXPECT_LE(o_child, 0.9001) << "alpha=" << alphas[i];
        }
        EXPECT_NEAR(out_s[3 * i + 0], log_scales[3 * i + 0] + std::log(kernels::SURFEL_SPLIT_LONG_SCALE), 1e-5f);
        EXPECT_NEAR(out_s[3 * i + 1], log_scales[3 * i + 1] + std::log(kernels::SURFEL_SPLIT_MID_SCALE), 1e-5f);
        EXPECT_NEAR(out_s[3 * i + 2], log_scales[3 * i + 2] + std::log(kernels::SURFEL_SPLIT_MID_SCALE), 1e-5f);
    }
}

TEST(MRNFStrategyTest, CompletelyOccludedGiantCloudCaughtAndVisibleDistantSpared) {
    // 5 rows:
    // 0: completely occluded giant backing cloud (projected_count=28, window_vis=0, peak=0, win_err=0)
    // 1: partially occluded giant backing cloud (window_vis=1, renders=40, proj=40, peak=0.02, op=0.9, win_err=0)
    // 2: visible large distant building (window_vis=1, renders=40, proj=40, peak=0.75, op=0.9, win_err=0)
    // 3: sub-pixel far landmark (tiny sigma_min_px < 0.75, peak=0.02, op=0.9, win_err=0)
    // 4: active-error occluded giant (win_err=0.5 > 0) -> must be spared!
    constexpr size_t n = 5;
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    const auto means = Tensor::from_vector(
        {20.0f, 0.0f, 0.0f,
         20.0f, 0.0f, 0.0f,
         20.0f, 0.0f, 0.0f,
         2000.0f, 0.0f, 0.0f,
         20.0f, 0.0f, 0.0f},
        {n, 3}, Device::CUDA);
    const auto log_scales = Tensor::from_vector(
        {std::log(3.0f), std::log(3.0f), std::log(3.0f),
         std::log(3.0f), std::log(3.0f), std::log(3.0f),
         std::log(3.0f), std::log(3.0f), std::log(3.0f),
         std::log(1.0f), std::log(1.0f), std::log(1.0f),
         std::log(3.0f), std::log(3.0f), std::log(3.0f)},
        {n, 3}, Device::CUDA);
    const auto raw_op = Tensor::full({n}, raw_of(0.9f), Device::CUDA);
    const auto peak = Tensor::from_vector({0.0f, 0.02f, 0.75f, 0.02f, 0.0f}, {n}, Device::CUDA);
    const auto renders = Tensor::from_vector({0.0f, 40.0f, 40.0f, 40.0f, 0.0f}, {n}, Device::CUDA);
    const auto win_vis = Tensor::from_vector({0.0f, 1.0f, 1.0f, 1.0f, 0.0f}, {n}, Device::CUDA);
    const auto proj = Tensor::from_vector({28.0f, 40.0f, 40.0f, 40.0f, 28.0f}, {n}, Device::CUDA);
    const auto win_err = Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.5f}, {n}, Device::CUDA);

    mrnf_strategy::OccludedCloudFilterParams cloud{};
    cloud.blend_peak = peak.ptr<float>();
    cloud.renders = renders.ptr<float>();
    cloud.window_vis = win_vis.ptr<float>();
    cloud.window_vis_size = n;
    cloud.projected_count = proj.ptr<float>();
    cloud.projected_count_size = n;
    cloud.cam_max_radius = 10.0f;
    cloud.min_focal_px = 700.0f;
    cloud.min_sigma_px = 0.75f;

    auto out_mask = Tensor::zeros_bool({n}, Device::CUDA);
    mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
        means.ptr<float>(), log_scales.ptr<float>(), raw_op.ptr<float>(),
        peak.ptr<float>(), renders.ptr<float>(), proj.ptr<float>(), win_err.ptr<float>(),
        nullptr, nullptr, 0, nullptr, &cloud, std::log(0.6f), /*final_audit=*/false, n, out_mask.ptr<bool>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto mask = out_mask.cpu().to_vector_bool();
    EXPECT_TRUE(mask[0]) << "Completely occluded giant backing cloud must be pruned";
    EXPECT_TRUE(mask[1]) << "Partially occluded giant backing cloud must be pruned";
    EXPECT_FALSE(mask[2]) << "Visible distant building must be spared";
    EXPECT_FALSE(mask[3]) << "Sub-pixel distant landmark must be spared";
    EXPECT_FALSE(mask[4]) << "Active-error row must be spared";
}

TEST(MRNFStrategyTest, SupportEnvelopeProtrusionAndOutOfBoxPlunge) {
    mrnf_strategy::SupportEnvelopeParams env{};
    std::vector<float> grid(16, -0.5f); // 4x4 grid covering [0,4]x[0,4] with h_cut = -0.5
    env.grid = grid.data();
    env.nx = 4;
    env.ny = 4;
    env.n_y = 1.0f;
    env.e1_x = 1.0f;
    env.e2_z = 1.0f;
    env.u0 = 0.0f;
    env.v0 = 0.0f;
    env.inv_cell = 1.0f;
    env.floor_h = 0.0f;
    env.floor_margin = 0.5f;

    // Flat road splat at y=0.0, sigma_y=0.05: does NOT protrude > 0.5m below h_cut=-0.5
    const float flat_ls[3] = {std::log(0.3f), std::log(0.05f), std::log(0.3f)};
    const float id_q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    EXPECT_FALSE(mrnf_strategy::protrudes_below_support_envelope(env, 2.0f, 0.0f, 2.0f, flat_ls, id_q));

    // Giant surface splat at y=0.2, sigma_y=3.0: 0.2 - 2*3.0 = -5.8 < -1.0 -> protrudes!
    const float giant_ls[3] = {std::log(3.0f), std::log(3.0f), std::log(3.0f)};
    EXPECT_TRUE(mrnf_strategy::protrudes_below_support_envelope(env, 2.0f, 0.2f, 2.0f, giant_ls, id_q));

    // Deep underground blob 2m outside supported grid box at y=-5.0 -> caught!
    EXPECT_TRUE(mrnf_strategy::is_buried_below_support_envelope(env, 6.0f, -5.0f, 2.0f));
    // Gentle valley 20m outside supported grid box at y=-2.0 (drop=1.5 < 0.30*20=6.0) -> spared!
    EXPECT_FALSE(mrnf_strategy::is_buried_below_support_envelope(env, 24.0f, -2.0f, 2.0f));
}

TEST(MRNFStrategyTest, CloudRetireRespectsActiveErrorAndTiltedVerticalContractionWorks) {
    // 1) Retirement cloud_retire must veto rows with active window_error > 0, and
    //    compute_mrnf_unsupported_cloud_mask must fail closed if projected_count or window_error is null.
    constexpr size_t n = 2;
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    const auto means = Tensor::from_vector({20.0f, 0.0f, 0.0f, 20.0f, 0.0f, 0.0f}, {n, 3}, Device::CUDA);
    const auto log_scales = Tensor::from_vector(
        {std::log(3.0f), std::log(3.0f), std::log(3.0f),
         std::log(3.0f), std::log(3.0f), std::log(3.0f)},
        {n, 3}, Device::CUDA);
    const auto raw_op = Tensor::full({n}, raw_of(0.9f), Device::CUDA);
    const auto peak = Tensor::from_vector({0.0f, 0.0f}, {n}, Device::CUDA);
    const auto renders = Tensor::from_vector({0.0f, 0.0f}, {n}, Device::CUDA);
    const auto win_vis = Tensor::from_vector({0.0f, 0.0f}, {n}, Device::CUDA);
    const auto proj = Tensor::from_vector({28.0f, 28.0f}, {n}, Device::CUDA);
    const auto win_err = Tensor::from_vector({0.0f, 0.25f}, {n}, Device::CUDA);
    const auto factor = Tensor::from_vector({0.0f, 0.0f}, {n}, Device::CUDA);

    mrnf_strategy::SubsurfaceEvidenceArgs subsurf{};
    subsurf.means = means.ptr<float>();
    subsurf.log_scales = log_scales.ptr<float>();
    subsurf.window_error = win_err.ptr<float>();
    subsurf.giant_log_size_floor = std::log(0.6f);
    subsurf.cloud_filter.blend_peak = peak.ptr<float>();
    subsurf.cloud_filter.renders = renders.ptr<float>();
    subsurf.cloud_filter.window_vis = win_vis.ptr<float>();
    subsurf.cloud_filter.window_vis_size = n;
    subsurf.cloud_filter.projected_count = proj.ptr<float>();
    subsurf.cloud_filter.projected_count_size = n;
    subsurf.cloud_filter.cam_max_radius = 10.0f;
    subsurf.cloud_filter.min_focal_px = 700.0f;
    subsurf.cloud_filter.min_sigma_px = 0.75f;

    auto eligible = Tensor::zeros_bool({n}, Device::CUDA);
    auto key = Tensor::zeros({n}, Device::CUDA);
    mrnf_strategy::launch_mrnf_retire_candidates_and_key(
        peak.ptr<float>(), renders.ptr<float>(), raw_op.ptr<float>(),
        nullptr, nullptr, nullptr, 0, factor.ptr<float>(),
        /*grace=*/10.0f, /*keep_reach=*/0.2f, /*dead_peak=*/0.01f, n,
        eligible.ptr<bool>(), key.ptr<float>(), nullptr, &subsurf);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto elig_host = eligible.cpu().to_vector_bool();
    EXPECT_TRUE(elig_host[0]) << "Quiet occluded giant cloud must become retire-eligible";
    EXPECT_FALSE(elig_host[1]) << "Active-error occluded giant must stay protected from cloud retirement";

    auto fail_closed_mask = Tensor::ones_bool({n}, Device::CUDA);
    mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
        means.ptr<float>(), log_scales.ptr<float>(), raw_op.ptr<float>(),
        peak.ptr<float>(), renders.ptr<float>(), /*projected_count=*/nullptr, win_err.ptr<float>(),
        nullptr, nullptr, 0, nullptr, &subsurf.cloud_filter, std::log(0.6f), false, n, fail_closed_mask.ptr<bool>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto fc_host = fail_closed_mask.cpu().to_vector_bool();
    EXPECT_FALSE(fc_host[0]);
    EXPECT_FALSE(fc_host[1]);

    // 2) Tilted elongated Gaussian protruding below support envelope: local up projections
    //    (0.30, 0, 0.954) with scales (3.0, 0.1, 0.1) has dominant vertical variance on axis 0.
    //    launch_mrnf_decay must contract axis 0 while preserving opacity.
    const auto env_grid = Tensor::full({16}, -0.5f, Device::CUDA);
    mrnf_strategy::SupportEnvelopeParams env{};
    env.grid = env_grid.ptr<float>();
    env.nx = 4;
    env.ny = 4;
    env.n_z = 1.0f;
    env.e1_x = 1.0f;
    env.e2_y = 1.0f;
    env.u0 = 0.0f;
    env.v0 = 0.0f;
    env.inv_cell = 1.0f;
    env.floor_h = 0.0f;
    env.floor_margin = 0.5f;

    // Rotation around Y by -asin(0.30) puts R[:,0].z = +0.30, R[:,1].z = 0, R[:,2].z = +sqrt(1-0.09).
    const float theta = -std::asin(0.30f);
    const auto tilt_means = Tensor::from_vector({2.0f, 2.0f, 0.0f}, {1, 3}, Device::CUDA);
    auto tilt_ls = Tensor::from_vector({std::log(3.0f), std::log(0.1f), std::log(0.1f)}, {1, 3}, Device::CUDA);
    auto tilt_op = Tensor::full({1}, raw_of(0.95f), Device::CUDA);
    const auto tilt_rot = Tensor::from_vector(
        {std::cos(0.5f * theta), 0.0f, std::sin(0.5f * theta), 0.0f}, {1, 4}, Device::CUDA);
    const auto zero_ren = Tensor::zeros({1}, Device::CUDA);
    mrnf_strategy::launch_mrnf_decay(
        tilt_op.ptr<float>(), tilt_ls.ptr<float>(), nullptr, 0,
        /*opacity_decay=*/0.01f, /*scale_decay=*/0.01f, /*train_t=*/0.5f, 1, nullptr,
        /*rendered_count=*/zero_ren.ptr<float>(), /*reach=*/nullptr,
        /*opaque_preserving=*/true, /*scale_decay_rendered_only=*/true,
        /*max_elongation_ratio=*/0.0f, nullptr, 0, -1.0f,
        tilt_means.ptr<float>(), nullptr, nullptr, tilt_rot.ptr<float>(), &env,
        std::numeric_limits<float>::infinity(), nullptr, /*extent_clearance=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out_ls = tilt_ls.cpu().to_vector();
    const auto out_op = tilt_op.cpu().to_vector();
    EXPECT_LT(std::exp(out_ls[0]), 2.6f) << "Tilted dominant vertical-variance axis must contract";
    EXPECT_NEAR(std::exp(out_ls[1]), 0.1f, 1e-4f) << "Horizontal axis must remain intact";
    EXPECT_NEAR(out_op[0], raw_of(0.95f), 1e-5f) << "Protrusion flattening must not decay opacity";
}

TEST(MRNFStrategyTest, SlabSplitConservesCenterOpacitySplitsRodMidAxisAndExteriorSheetFilterUsesRawOrbit) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };
    const auto sig = [](const float x) { return 1.0f / (1.0f + std::exp(-x)); };

    // 1) Slab split analytical center-opacity & mass conservation + rod mid-axis alternation + non-slab passthrough.
    // Row 0: opaque flat cobblestone slab (p=0.99, s=[0.15, 0.12, 0.008]) -> slab split along axis 0
    // Row 1: faint floater (p=0.20, s=[0.20, 0.15, 0.01]) -> slab split, child opacity must NOT inflate > 0.20
    // Row 2: thin rod-like pole (p=0.90, s=[0.0085, 0.0783, 0.0127]) -> alternate_rod_mid_axis splits axis 2!
    // Row 3: non-slab row (slab_mask=false, p=0.50, s=[0.20, 0.10, 0.05]) -> exact cap conserve split (0.60, 1.0, 0.60)
    constexpr size_t n = 4;
    auto pos = Tensor::zeros({n, 3}, Device::CUDA);
    std::vector<float> rot_h(n * 4, 0.0f);
    for (size_t i = 0; i < n; ++i)
        rot_h[i * 4] = 1.0f;
    auto rot = Tensor::from_vector(rot_h, {n, 4}, Device::CUDA);
    auto scales = Tensor::from_vector(
        {std::log(0.15f), std::log(0.12f), std::log(0.008f),
         std::log(0.20f), std::log(0.15f), std::log(0.010f),
         std::log(0.0085f), std::log(0.0783f), std::log(0.0127f),
         std::log(0.20f), std::log(0.10f), std::log(0.05f)},
        {n, 3}, Device::CUDA);
    auto sh0 = Tensor::zeros({n, 3}, Device::CUDA);
    auto raw_op = Tensor::from_vector(
        {raw_of(0.99f), raw_of(0.20f), raw_of(0.90f), raw_of(0.50f)}, {n}, Device::CUDA);
    auto slab_mask = Tensor::from_vector(std::vector<int>{1, 1, 1, 0}, {n}, Device::CUDA).to(DataType::Bool);
    auto idx = Tensor::from_vector(std::vector<int>{0, 1, 2, 3}, {n}, Device::CUDA).to(DataType::Int64);

    auto c_pos = Tensor::empty({n, 3}, Device::CUDA);
    auto c_rot = Tensor::empty({n, 4}, Device::CUDA);
    auto c_scales = Tensor::empty({n, 3}, Device::CUDA);
    auto c_sh0 = Tensor::empty({n, 3}, Device::CUDA);
    auto c_op = Tensor::empty({n}, Device::CUDA);

    kernels::launch_slab_split_gaussians_inplace(
        pos.ptr<float>(), rot.ptr<float>(), scales.ptr<float>(), sh0.ptr<float>(), nullptr,
        raw_op.ptr<float>(), c_pos.ptr<float>(), c_rot.ptr<float>(), c_scales.ptr<float>(),
        c_sh0.ptr<float>(), nullptr, c_op.ptr<float>(), idx.ptr<int64_t>(), static_cast<int>(n), 0,
        slab_mask.ptr<bool>(), n, /*alternate_rod_mid_axis=*/true, nullptr, /*conserve_axis_scale=*/0.60f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto p0_h = pos.cpu().to_vector();
    const auto p1_h = c_pos.cpu().to_vector();
    const auto s0_h = scales.cpu().to_vector();
    const auto op0_h = raw_op.cpu().to_vector();

    // Row 0: center composite alpha = 1 - (1 - q * exp(-0.5 * (dx / s_child)^2))^2 ~= 0.99
    //        AND integrated alpha mass ratio a * b * (2q - 0.5*t^2) / p ~= 1.00
    {
        const float p = 0.99f;
        const float t = 1.0f - std::sqrt(1.0f - p);
        const float q = sig(op0_h[0]);
        const float sx = std::exp(s0_h[0]);
        const float sy = std::exp(s0_h[1]);
        const float dx = std::abs(p0_h[0]);
        const float g = std::exp(-0.5f * (dx / sx) * (dx / sx));
        const float center_alpha = 1.0f - (1.0f - q * g) * (1.0f - q * g);
        const float mass_ratio = (sx / 0.15f) * (sy / 0.12f) * (2.0f * q - 0.5f * t * t) / p;
        EXPECT_NEAR(center_alpha, 0.99f, 5e-3f);
        EXPECT_NEAR(mass_ratio, 1.0f, 2e-2f);
        EXPECT_NEAR(sy, 0.12f * 0.90f, 1e-4f);
        EXPECT_NEAR(std::exp(s0_h[2]), 0.008f, 1e-5f);
        EXPECT_NEAR(p0_h[0], -p1_h[0], 1e-6f);
    }
    // Row 1: faint floater does NOT inflate opacity above 0.20
    EXPECT_LE(sig(op0_h[1]), 0.201f);
    // Row 2: rod-like pole splits along middle axis (axis 2: 12.7 mm), NOT longest axis (axis 1: 78.3 mm)
    EXPECT_NEAR(std::exp(s0_h[2 * 3 + 1]), 0.0783f, 1e-5f);
    EXPECT_LT(std::exp(s0_h[2 * 3 + 2]), 0.009f);
    EXPECT_GT(std::abs(p0_h[2 * 3 + 2]), 0.003f);
    EXPECT_NEAR(p0_h[2 * 3 + 1], 0.0f, 1e-6f);
    // Row 3: non-slab passthrough uses exact conserve_axis_scale=0.60
    EXPECT_NEAR(std::exp(s0_h[3 * 3 + 0]), 0.20f * 0.60f, 1e-5f);
    EXPECT_NEAR(std::exp(s0_h[3 * 3 + 1]), 0.10f, 1e-5f);
    EXPECT_NEAR(std::exp(s0_h[3 * 3 + 2]), 0.05f * 0.60f, 1e-5f);
    EXPECT_NEAR(sig(op0_h[3]), 1.0f - std::sqrt(0.5f), 1e-5f);

    // 2) Exterior flat sheet filter uses raw orbit_radius (no double-padding blind band),
    //    spares interior walls, AND spares edge-on razor-thin visible exterior walls (mip-safe).
    const auto means = Tensor::from_vector(
        {60.0f, 0.0f, 0.0f,   // row 0: occluded exterior sheet past 1.10*50=55m -> caught!
         40.0f, 0.0f, 0.0f,   // row 1: interior wall inside orbit_radius -> spared!
         100.0f, 0.0f, 0.0f}, // row 2: razor-thin exterior wall (s_min=0.001) viewed edge-on -> spared!
        {3, 3}, Device::CUDA);
    const auto ls = Tensor::from_vector(
        {std::log(3.0f), std::log(2.5f), std::log(0.05f),
         std::log(3.0f), std::log(2.5f), std::log(0.05f),
         std::log(3.0f), std::log(2.0f), std::log(0.001f)},
        {3, 3}, Device::CUDA);
    const auto op_s = Tensor::full({3}, raw_of(0.95f), Device::CUDA);
    const auto peak = Tensor::from_vector({0.01f, 0.01f, 0.021f}, {3}, Device::CUDA);
    const auto rend = Tensor::from_vector({10.0f, 10.0f, 40.0f}, {3}, Device::CUDA); // row 0: <30 renders, proj=30 >= 24!
    const auto vis = Tensor::from_vector({1.0f, 1.0f, 1.0f}, {3}, Device::CUDA);
    const auto proj = Tensor::from_vector({30.0f, 30.0f, 30.0f}, {3}, Device::CUDA);
    const auto werr = Tensor::from_vector({0.0f, 0.0f, 0.0f}, {3}, Device::CUDA);

    mrnf_strategy::OccludedCloudFilterParams cf{};
    cf.blend_peak = peak.ptr<float>();
    cf.renders = rend.ptr<float>();
    cf.window_vis = vis.ptr<float>();
    cf.window_vis_size = 3;
    cf.projected_count = proj.ptr<float>();
    cf.projected_count_size = 3;
    cf.orbit_radius = 50.0f;
    cf.cam_max_radius = 57.0f; // 1.10 * 50 + 2
    cf.min_focal_px = 700.0f;
    cf.min_sigma_px = 0.75f;

    auto out = Tensor::zeros_bool({3}, Device::CUDA);
    mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
        means.ptr<float>(), ls.ptr<float>(), op_s.ptr<float>(),
        peak.ptr<float>(), rend.ptr<float>(), proj.ptr<float>(), werr.ptr<float>(),
        nullptr, nullptr, 0, nullptr, &cf, std::log(0.6f), /*final_audit=*/false, 3, out.ptr<bool>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out_h = out.cpu().to_vector_bool();
    EXPECT_TRUE(out_h[0]) << "Exterior flat sheet past 1.10*orbit_radius must be caught without double-padding";
    EXPECT_FALSE(out_h[1]) << "Interior flat wall inside orbit_radius must remain protected";
    EXPECT_FALSE(out_h[2]) << "Edge-on razor-thin visible exterior wall must be spared by minor-axis mip reach guard";

    // 3) Persistent screen share exponential decay + max + NaN hygiene.
    auto pss = Tensor::from_vector({0.10f, std::numeric_limits<float>::quiet_NaN(), 0.02f}, {3}, Device::CUDA);
    const auto wmax = Tensor::from_vector({0.01f, 0.04f, 0.08f}, {3}, Device::CUDA);
    mrnf_strategy::launch_update_persistent_screen_share(pss.ptr<float>(), wmax.ptr<float>(), 0.88f, 3);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto pss_h = pss.cpu().to_vector();
    EXPECT_NEAR(pss_h[0], 0.088f, 1e-6f);
    EXPECT_NEAR(pss_h[1], 0.040f, 1e-6f);
    EXPECT_NEAR(pss_h[2], 0.080f, 1e-6f);
}

TEST(MRNFStrategyTest, FootprintOcclusionNonMipSheetMultiObserverBurialAndRibbonSplit) {
    const auto raw_of = [](const float a) { return std::log(a / (1.0f - a)); };

    // 1) Multi-observer underground burial:
    //    Supported ground patch covers u in [0, 20], v in [0, 10] with h_cut = -0.5.
    //    floor_h = 0.0, floor_margin = 1.0 -> floor_cut = -1.0.
    //    Six spatially distinct observers sit at u in [1, 3, 5, 7, 9, 11], v = 5, h = +1.5.
    //    - Row 0: (u=24, v=5, h=-2.2) — outside box (d_out=4, max(2*cell, 0.40*d_out)=2.0 > drop=1.2),
    //             so is_steeply_below_global_floor() is FALSE; rays from all 6 observers cross h=-0.5
    //             at u in [13.4..18.0], strictly inside supported [0, 20] -> MUST BE CAUGHT!
    //    - Row 1: (u=-12, v=5, h=-2.2) — unobstructed valley on the opposite side where all 6 rays
    //             cross h=-0.5 at u in [-6.0..-1.4], strictly outside [0, 20] -> MUST BE SPARED!
    {
        constexpr int nx = 20, ny = 10;
        std::vector<float> grid_h(nx * ny, -0.5f);
        auto grid_dev = Tensor::from_vector(grid_h, {static_cast<size_t>(nx * ny)}, Device::CUDA);
        std::vector<float> obs_h;
        for (int k = 0; k < 6; ++k) {
            obs_h.push_back(1.0f + 2.0f * static_cast<float>(k)); // u in [1, 3, 5, 7, 9, 11]
            obs_h.push_back(5.0f);                                // v = 5.0
            obs_h.push_back(1.5f);                                // h = 1.5
        }
        auto obs_dev = Tensor::from_vector(obs_h, {obs_h.size()}, Device::CUDA);

        mrnf_strategy::SupportEnvelopeParams env{};
        env.grid = grid_dev.ptr<float>();
        env.nx = nx;
        env.ny = ny;
        env.e1_x = 1.0f;
        env.e2_y = 1.0f;
        env.n_z = 1.0f;
        env.u0 = 0.0f;
        env.v0 = 0.0f;
        env.inv_cell = 1.0f;
        env.floor_h = 0.0f;
        env.floor_margin = 1.0f;
        env.observer_uvh = obs_dev.ptr<float>();
        env.num_observers = 6;

        // Verify both rows escape is_steeply_below_global_floor on host
        EXPECT_FALSE(mrnf_strategy::is_steeply_below_global_floor(env, 24.0f, 5.0f, -2.2f));
        EXPECT_FALSE(mrnf_strategy::is_steeply_below_global_floor(env, -12.0f, 5.0f, -2.2f));

        const auto means = Tensor::from_vector(
            {24.0f, 5.0f, -2.2f,
             -12.0f, 5.0f, -2.2f},
            {2, 3}, Device::CUDA);
        const auto ls = Tensor::full({2, 3}, std::log(1.0f), Device::CUDA);
        const auto op = Tensor::full({2}, raw_of(0.95f), Device::CUDA);
        const auto peak = Tensor::full({2}, 0.01f, Device::CUDA);
        const auto rend = Tensor::full({2}, 10.0f, Device::CUDA);
        const auto proj = Tensor::full({2}, 20.0f, Device::CUDA);
        const auto werr = Tensor::zeros({2}, Device::CUDA);
        auto out = Tensor::zeros_bool({2}, Device::CUDA);

        mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
            means.ptr<float>(), ls.ptr<float>(), op.ptr<float>(),
            peak.ptr<float>(), rend.ptr<float>(), proj.ptr<float>(), werr.ptr<float>(),
            nullptr, nullptr, 0, &env, nullptr, std::log(0.6f), /*final_audit=*/true, 2, out.ptr<bool>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto out_h = out.cpu().to_vector_bool();
        EXPECT_TRUE(out_h[0]) << "Shallow-slope multi-observer buried underground blob must be caught";
        EXPECT_FALSE(out_h[1]) << "Unobstructed lower valley whose rays never cross below supported ground must be spared";
    }

    // 2) Non-mip sheet reach bound + footprint visibility (wing-peek giant + quiet wisp vs interior wall & visible building):
    {
        constexpr size_t n = 5;
        const auto means = Tensor::from_vector(
            {100.0f, 0.0f, 0.0f, // row 0: razor-thin exterior sheet (s_min=0.001) caught when mip_filter=false
             70.0f, 0.0f, 0.0f,  // row 1: giant wing-peek exterior cloud (peak=0.30, fp_ratio=0.005, contrib=0.10)
             40.0f, 0.0f, 0.0f,  // row 2: quiet perimeter wisp INSIDE orbit_radius (peak=0.05, fp_ratio=0.005, contrib=0.10)
             40.0f, 0.0f, 0.0f,  // row 3: visible building INSIDE orbit_radius (fp_ratio=0.60)
             40.0f, 0.0f, 0.0f}, // row 4: interior wall with visible peak=0.30 (must NEVER be deleted despite low fp_ratio)
            {n, 3}, Device::CUDA);
        const auto ls = Tensor::from_vector(
            {std::log(3.0f), std::log(2.0f), std::log(0.001f),
             std::log(3.0f), std::log(2.5f), std::log(1.5f),
             std::log(1.0f), std::log(0.8f), std::log(0.05f),
             std::log(1.0f), std::log(0.8f), std::log(0.05f),
             std::log(1.0f), std::log(0.8f), std::log(0.05f)},
            {n, 3}, Device::CUDA);
        const auto op = Tensor::full({n}, raw_of(0.95f), Device::CUDA);
        const auto peak = Tensor::from_vector({0.021f, 0.30f, 0.05f, 0.85f, 0.30f}, {n}, Device::CUDA);
        const auto rend = Tensor::from_vector({40.0f, 40.0f, 40.0f, 40.0f, 40.0f}, {n}, Device::CUDA);
        const auto proj = Tensor::from_vector({30.0f, 40.0f, 40.0f, 40.0f, 40.0f}, {n}, Device::CUDA);
        const auto cv = Tensor::from_vector({2.0f, 4.0f, 4.0f, 35.0f, 4.0f}, {n}, Device::CUDA);
        const auto vis = Tensor::from_vector({1.0f, 50.0f, 10.0f, 1200.0f, 10.0f}, {n}, Device::CUDA);
        const auto exp_a = Tensor::from_vector({200.0f, 10000.0f, 2000.0f, 2000.0f, 2000.0f}, {n}, Device::CUDA);
        const auto werr = Tensor::zeros({n}, Device::CUDA);

        mrnf_strategy::OccludedCloudFilterParams cf{};
        cf.blend_peak = peak.ptr<float>();
        cf.renders = rend.ptr<float>();
        cf.window_vis = vis.ptr<float>();
        cf.window_vis_size = n;
        cf.projected_count = proj.ptr<float>();
        cf.projected_count_size = n;
        cf.window_contrib_views = cv.ptr<float>();
        cf.window_contrib_views_size = n;
        cf.window_expected_alpha = exp_a.ptr<float>();
        cf.window_expected_alpha_size = n;
        cf.orbit_radius = 50.0f;
        cf.cam_max_radius = 57.0f;
        cf.min_focal_px = 700.0f;
        cf.min_sigma_px = 0.75f;
        cf.mip_filter = false;
        cf.terminal_audit = false;

        auto out = Tensor::zeros_bool({n}, Device::CUDA);
        mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
            means.ptr<float>(), ls.ptr<float>(), op.ptr<float>(),
            peak.ptr<float>(), rend.ptr<float>(), proj.ptr<float>(), werr.ptr<float>(),
            nullptr, nullptr, 0, nullptr, &cf, std::log(0.6f), /*final_audit=*/true, n, out.ptr<bool>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto out_h = out.cpu().to_vector_bool();
        EXPECT_TRUE(out_h[0]) << "Non-mip exterior sheet must be caught with exact 0.3 I dilation reach bound";
        EXPECT_TRUE(out_h[1]) << "Wing-peek giant cloud (>99% footprint occluded) must be caught when recovery steps remain";
        EXPECT_TRUE(out_h[2]) << "Quiet heavily footprint-occluded perimeter wisp inside 1.10*R must be caught";
        EXPECT_FALSE(out_h[3]) << "Real visible building inside 1.10*R must remain protected";
        EXPECT_FALSE(out_h[4]) << "Interior wall with active peak=0.30 must NEVER be deleted by footprint ratio alone";

        // At terminal_audit=true (0 recovery steps remaining), peak=0.30 >= 0.20 wing-peek cloud
        // must be spared so removing it cannot open a bright hole without recovery.
        cf.terminal_audit = true;
        auto out_term = Tensor::zeros_bool({n}, Device::CUDA);
        mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
            means.ptr<float>(), ls.ptr<float>(), op.ptr<float>(),
            peak.ptr<float>(), rend.ptr<float>(), proj.ptr<float>(), werr.ptr<float>(),
            nullptr, nullptr, 0, nullptr, &cf, std::log(0.6f), /*final_audit=*/true, n, out_term.ptr<bool>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto term_h = out_term.cpu().to_vector_bool();
        EXPECT_TRUE(term_h[0]);
        EXPECT_FALSE(term_h[1]) << "Terminal audit must spare peak>=0.20 rows to avoid opening unrecoverable holes";
        EXPECT_TRUE(term_h[2]);
        EXPECT_FALSE(term_h[3]);
        EXPECT_FALSE(term_h[4]);
    }

    // 3) Elongated flat ribbon (pole edge: 3.4 x 1.55 x 0.29 cm) splits along middle axis on odd refines.
    {
        auto pos = Tensor::zeros({1, 3}, Device::CUDA);
        auto rot = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::from_vector(
            {std::log(0.034f), std::log(0.0155f), std::log(0.0029f)}, {1, 3}, Device::CUDA);
        auto sh0 = Tensor::zeros({1, 3}, Device::CUDA);
        auto raw_op = Tensor::from_vector({raw_of(0.95f)}, {1}, Device::CUDA);
        auto slab_mask = Tensor::ones_bool({1}, Device::CUDA);
        auto idx = Tensor::zeros({1}, Device::CUDA, DataType::Int64);
        auto c_pos = Tensor::empty({1, 3}, Device::CUDA);
        auto c_rot = Tensor::empty({1, 4}, Device::CUDA);
        auto c_scales = Tensor::empty({1, 3}, Device::CUDA);
        auto c_sh0 = Tensor::empty({1, 3}, Device::CUDA);
        auto c_op = Tensor::empty({1}, Device::CUDA);

        kernels::launch_slab_split_gaussians_inplace(
            pos.ptr<float>(), rot.ptr<float>(), scales.ptr<float>(), sh0.ptr<float>(), nullptr,
            raw_op.ptr<float>(), c_pos.ptr<float>(), c_rot.ptr<float>(), c_scales.ptr<float>(),
            c_sh0.ptr<float>(), nullptr, c_op.ptr<float>(), idx.ptr<int64_t>(), 1, 0,
            slab_mask.ptr<bool>(), 1, /*alternate_rod_mid_axis=*/true, nullptr, /*conserve_axis_scale=*/0.60f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto p0 = pos.cpu().to_vector();
        const auto s0 = scales.cpu().to_vector();
        EXPECT_NEAR(std::exp(s0[0]), 0.034f, 1e-5f) << "Longest axis stays fixed on middle-axis ribbon split";
        EXPECT_LT(std::exp(s0[1]), 0.012f) << "Middle axis shrinks on odd-refine ribbon split";
        EXPECT_GT(std::abs(p0[1]), 0.003f) << "Children separate along middle axis";
        EXPECT_NEAR(p0[0], 0.0f, 1e-6f);
    }
}

TEST(MRNFStrategyTest, ExteriorEwaLinearizationBoundContractsOnlyOversizedExterior) {
    using namespace lfs::core;
    constexpr size_t n = 4;
    // Row 0: exterior (r=100 > 1.1*50=55), window_share=0.20 > ewa=0.05 (4x excess) -> contracts major/mid only
    // Row 1: interior (r=30 <= 55), window_share=0.20 > ewa=0.05 -> untouched (slab_reserve owns interior)
    // Row 2: exterior (r=100 > 55), window_share=0.04 <= ewa=0.05 -> untouched (within EWA 1-px bound)
    // Row 3: exterior (r=100 > 55), window_share=0.20, planar_wall=true (LiDAR) -> untouched
    auto means = Tensor::from_vector(
        {100.0f, 0.0f, 0.0f,
         30.0f, 0.0f, 0.0f,
         100.0f, 0.0f, 0.0f,
         100.0f, 0.0f, 0.0f},
        {n, 3}, Device::CUDA);
    const std::vector<float> init_scales = {
        std::log(8.0f), std::log(4.0f), std::log(0.02f),
        std::log(8.0f), std::log(4.0f), std::log(0.02f),
        std::log(2.0f), std::log(1.5f), std::log(0.02f),
        std::log(8.0f), std::log(4.0f), std::log(0.02f)};
    auto log_scales = Tensor::from_vector(init_scales, {n, 3}, Device::CUDA);
    const std::vector<float> init_op = {6.0f, 6.0f, 6.0f, 6.0f};
    auto raw_op = Tensor::from_vector(init_op, {n}, Device::CUDA);
    auto reach = Tensor::zeros({n}, Device::CUDA); // keep_covered (reach=0)
    auto rend_cnt = Tensor::ones({n}, Device::CUDA);
    auto planar = Tensor::from_vector({false, false, false, true}, {n}, Device::CUDA);
    auto pss = Tensor::from_vector({0.20f, 0.20f, 0.04f, 0.20f}, {n}, Device::CUDA);

    mrnf_strategy::OccludedCloudFilterParams cf{};
    cf.orbit_radius = 50.0f;

    mrnf_strategy::launch_mrnf_decay(
        raw_op.ptr<float>(), log_scales.ptr<float>(), nullptr, 0,
        /*opacity_decay=*/0.0f, /*scale_decay=*/0.0f, /*train_t=*/0.5f, n, nullptr,
        rend_cnt.ptr<float>(), reach.ptr<float>(), /*opaque_preserving=*/true,
        /*scale_decay_rendered_only=*/false, /*max_elongation_ratio=*/0.0f,
        planar.ptr<bool>(), n, -1.0f, means.ptr<float>(), nullptr, nullptr, nullptr,
        nullptr, std::numeric_limits<float>::infinity(), &cf, false, pss.ptr<float>(),
        /*exterior_ewa_limit=*/0.05f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto s_out = log_scales.cpu().to_vector();
    const auto op_out = raw_op.cpu().to_vector();
    const auto pss_out = pss.cpu().to_vector();
    // Row 0: exact opacity-adjusted screen-share inverse q = 2s / (1 + s^2):
    //   q_cur = 0.40 / 1.04, q_lim_eff = q_lim * sqrt(log(255 * sigmoid(6)) / log(255)),
    //   50% contraction in log(q): q_new = sqrt(q_cur * q_lim_eff).
    const float op0 = 1.0f / (1.0f + std::exp(-init_op[0]));
    const float q_cur = (2.0f * 0.20f) / (1.0f + 0.20f * 0.20f);
    const float q_lim = (2.0f * 0.05f) / (1.0f + 0.05f * 0.05f);
    const float q_lim_eff = q_lim * std::sqrt(std::log(255.0f * op0) / std::log(255.0f));
    const float target_major = 8.0f * (q_lim_eff / q_cur);
    const float q_new = std::sqrt(q_cur * q_lim_eff);
    const float expected_s_new = q_new / (1.0f + std::sqrt(1.0f - q_new * q_new));
    EXPECT_NEAR(std::exp(s_out[0]), std::sqrt(8.0f * target_major), 1e-4f);
    EXPECT_NEAR(std::exp(s_out[1]), std::sqrt(4.0f * target_major), 1e-4f);
    EXPECT_NEAR(std::exp(s_out[2]), 0.02f, 1e-5f);
    EXPECT_NEAR(op_out[0], init_op[0], 1e-6f);
    EXPECT_NEAR(pss_out[0], expected_s_new, 1e-6f);
    // Rows 1, 2, 3 untouched bit-for-bit.
    EXPECT_FLOAT_EQ(pss_out[1], 0.20f);
    EXPECT_FLOAT_EQ(pss_out[2], 0.04f);
    EXPECT_FLOAT_EQ(pss_out[3], 0.20f);
    for (size_t row : {size_t{1}, size_t{2}, size_t{3}}) {
        for (int d = 0; d < 3; ++d)
            EXPECT_FLOAT_EQ(s_out[row * 3 + d], init_scales[row * 3 + d]) << "row=" << row << " d=" << d;
    }

    // Combined scale_decay + exterior EWA contraction: persistent_screen_share must track the
    // ACTUAL post-decay + post-EWA major-axis change (ls_max_after - ls_max_before), not ignore decay.
    auto log_scales2 = Tensor::from_vector(init_scales, {n, 3}, Device::CUDA);
    auto raw_op2 = Tensor::from_vector(init_op, {n}, Device::CUDA);
    auto pss2 = Tensor::from_vector({0.20f, 0.20f, 0.04f, 0.20f}, {n}, Device::CUDA);
    mrnf_strategy::launch_mrnf_decay(
        raw_op2.ptr<float>(), log_scales2.ptr<float>(), nullptr, 0,
        /*opacity_decay=*/0.0f, /*scale_decay=*/0.20f, /*train_t=*/0.0f, n, nullptr,
        rend_cnt.ptr<float>(), reach.ptr<float>(), /*opaque_preserving=*/true,
        /*scale_decay_rendered_only=*/false, /*max_elongation_ratio=*/0.0f,
        planar.ptr<bool>(), n, -1.0f, means.ptr<float>(), nullptr, nullptr, nullptr,
        nullptr, std::numeric_limits<float>::infinity(), &cf, false, pss2.ptr<float>(),
        /*exterior_ewa_limit=*/0.05f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto s_out2 = log_scales2.cpu().to_vector();
    const auto pss_out2 = pss2.cpu().to_vector();
    const float ls_max_after = std::max({s_out2[0], s_out2[1], s_out2[2]});
    const float q_new_combined = std::clamp(q_cur * std::exp(ls_max_after - init_scales[0]), 0.0f, 1.0f);
    const float expected_s_combined = q_new_combined / (1.0f + std::sqrt(1.0f - q_new_combined * q_new_combined));
    EXPECT_LT(s_out2[0], s_out[0]);
    EXPECT_LT(pss_out2[0], pss_out[0]);
    EXPECT_NEAR(pss_out2[0], expected_s_combined, 1e-6f);

    // Opacity-exact EWA bound (f = 1000 px, op = 0.01, sigma/d = 0.05 -> 2.5 px perspective error):
    // Even though raw angular share s_c = 0.03425 < s_l(op=1) = 0.05278, the opacity-exact bound
    // MUST activate and contract major/mid axes by sqrt(1 / sqrt(2.5)) = 2.5^(-1/4) while
    // ScaleRenderedOnly + rendered_count==0 MUST protect unrendered LiDAR surfels bit-for-bit.
    constexpr float kF = 1000.0f;
    const float r_lim = std::sqrt(2.0f * std::log(255.0f) / kF);
    const float ewa_lim_f1000 = r_lim / (1.0f + std::sqrt(1.0f - r_lim * r_lim));
    const float op_low = 0.01f;
    const float op_low_logit = std::log(op_low / (1.0f - op_low));
    const float q_low = 0.05f * std::sqrt(2.0f * std::log(255.0f * op_low));
    const float s_low = q_low / (1.0f + std::sqrt(1.0f - q_low * q_low));
    ASSERT_LT(s_low, ewa_lim_f1000);

    auto means_t = Tensor::from_vector({100.0f, 0.0f, 0.0f, 100.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);
    const std::vector<float> init_s_t = {
        std::log(5.0f), std::log(5.0f), std::log(0.02f),
        std::log(5.0f), std::log(5.0f), std::log(0.02f)};
    auto ls_t = Tensor::from_vector(init_s_t, {2, 3}, Device::CUDA);
    auto op_t = Tensor::from_vector({op_low_logit, op_low_logit}, {2}, Device::CUDA);
    auto reach_t = Tensor::zeros({2}, Device::CUDA);
    auto rend_t = Tensor::from_vector({1.0f, 0.0f}, {2}, Device::CUDA); // row 0 rendered, row 1 unrendered
    auto pss_t = Tensor::from_vector({s_low, s_low}, {2}, Device::CUDA);

    mrnf_strategy::launch_mrnf_decay(
        op_t.ptr<float>(), ls_t.ptr<float>(), nullptr, 0,
        /*opacity_decay=*/0.0f, /*scale_decay=*/0.0f, /*train_t=*/0.5f, 2, nullptr,
        rend_t.ptr<float>(), reach_t.ptr<float>(), /*opaque_preserving=*/true,
        /*scale_decay_rendered_only=*/true, /*max_elongation_ratio=*/0.0f,
        nullptr, 0, -1.0f, means_t.ptr<float>(), nullptr, nullptr, nullptr,
        nullptr, std::numeric_limits<float>::infinity(), &cf, false, pss_t.ptr<float>(),
        ewa_lim_f1000);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto s_t_out = ls_t.cpu().to_vector();
    const auto pss_t_out = pss_t.cpu().to_vector();
    // Row 0 (rendered, op=0.01): excess ratio = sqrt(2.5), 50% log contraction -> factor 2.5^(-0.25).
    const float expected_s0 = 5.0f * std::pow(2.5f, -0.25f);
    EXPECT_NEAR(std::exp(s_t_out[0]), expected_s0, 1e-4f);
    EXPECT_NEAR(std::exp(s_t_out[1]), expected_s0, 1e-4f);
    EXPECT_NEAR(std::exp(s_t_out[2]), 0.02f, 1e-5f);
    EXPECT_LT(pss_t_out[0], s_low);
    // Row 1 (unrendered under ScaleRenderedOnly): untouched bit-for-bit.
    EXPECT_FLOAT_EQ(s_t_out[3], init_s_t[3]);
    EXPECT_FLOAT_EQ(s_t_out[4], init_s_t[4]);
    EXPECT_FLOAT_EQ(s_t_out[5], init_s_t[5]);
    EXPECT_FLOAT_EQ(pss_t_out[1], s_low);
}

TEST(MRNFStrategyTest, FinalAuditBuriedGiantPrunesUnsupportedAtLeastAsReadilyAsSupported) {
    using namespace lfs::core;
    // Ground envelope at h = 0 (up normal = (0, -1, 0), so y = 0 is ground and y > 0 is underground).
    // Grid covers u,v in [-10, 10] with h_cut = -0.5 (y_cut = +0.5), except an unsupported NaN
    // interior courtyard cell at the origin (u=0, v=0). A giant buried blob at (0, +5.0, 0) triggers
    // BOTH is_steeply_below_global_floor AND is_multi_observer_buried_below_support_envelope_dev.
    constexpr int kGrid = 10;
    std::vector<float> grid_host(kGrid * kGrid, -0.5f);
    grid_host[5 * kGrid + 5] = std::numeric_limits<float>::quiet_NaN();
    auto grid = Tensor::from_vector(grid_host, {kGrid, kGrid}, Device::CUDA);
    // 4 spatially separated observers above ground at y = -2.0 (h = +2.0) surrounding the origin,
    // each ray crossing supported cells before reaching (0, +5.0, 0).
    auto observers = Tensor::from_vector(
        {-8.0f, 0.0f, 2.0f,
         8.0f, 0.0f, 2.0f,
         0.0f, -8.0f, 2.0f,
         0.0f, 8.0f, 2.0f},
        {4, 3}, Device::CUDA);
    mrnf_strategy::SupportEnvelopeParams env{};
    env.grid = grid.ptr<float>();
    env.nx = kGrid;
    env.ny = kGrid;
    env.n_x = 0.0f;
    env.n_y = -1.0f;
    env.n_z = 0.0f;
    env.e1_x = 1.0f;
    env.e2_z = 1.0f;
    env.u0 = -10.0f;
    env.v0 = -10.0f;
    env.inv_cell = 0.5f; // 2m cells covering [-10, 10]; cell (5,5) is [0,2)x[0,2)
    env.floor_h = 0.0f;
    env.floor_margin = 0.5f;
    env.observer_uvh = observers.ptr<float>();
    env.num_observers = 4;

    // Two identical giant buried splats at (1.0, +5.0, 1.0) inside unsupported cell (5,5):
    // Row 0: NO positive support (signed_evidence = 0)
    // Row 1: strong positive support (signed_evidence positive across observers)
    // Both have peak = 0.25 (above peak_cap = 0.08), so final_audit must prune BOTH via buried_giant_candidate.
    constexpr size_t n = 2;
    auto means = Tensor::from_vector({1.0f, 5.0f, 1.0f, 1.0f, 5.0f, 1.0f}, {n, 3}, Device::CUDA);
    auto log_scales = Tensor::from_vector(
        {std::log(6.0f), std::log(6.0f), std::log(1.0f),
         std::log(6.0f), std::log(6.0f), std::log(1.0f)},
        {n, 3}, Device::CUDA);
    auto raw_op = Tensor::from_vector({4.0f, 4.0f}, {n}, Device::CUDA);
    auto peak = Tensor::from_vector({0.25f, 0.25f}, {n}, Device::CUDA);
    auto renders = Tensor::from_vector({20.0f, 20.0f}, {n}, Device::CUDA);
    auto proj = Tensor::from_vector({20.0f, 20.0f}, {n}, Device::CUDA);
    auto win_err = Tensor::from_vector({0.0f, 0.0f}, {n}, Device::CUDA);
    std::vector<float> se_vec(n * static_cast<size_t>(signed_evidence::kStateStride), 0.0f);
    // Give row 1 strong positive multiview support across 3 observer buckets.
    const size_t r1 = static_cast<size_t>(signed_evidence::kStateStride);
    se_vec[r1 + 0] = 10.0f; // pos sum
    se_vec[r1 + 1] = 0.0f;  // neg sum
    se_vec[r1 + 2] = 10.0f; // abs sum
    se_vec[r1 + 3] = 25.0f; // w_sq -> n_eff = 100/25 = 4
    se_vec[r1 + 4] = 7.0f;  // bitmask of 3 observers
    auto se = Tensor::from_vector(se_vec, {n, static_cast<size_t>(signed_evidence::kStateStride)}, Device::CUDA);
    auto out_mask = Tensor::zeros_bool({n}, Device::CUDA);

    mrnf_strategy::launch_compute_mrnf_unsupported_cloud_mask(
        means.ptr<float>(), log_scales.ptr<float>(), raw_op.ptr<float>(),
        peak.ptr<float>(), renders.ptr<float>(), proj.ptr<float>(), win_err.ptr<float>(),
        se.ptr<float>(), nullptr, 0, &env, nullptr,
        /*covered_log_size_floor=*/std::log(1.0f), /*final_audit=*/true, n, out_mask.ptr<bool>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto mask_cpu = out_mask.cpu();
    const bool* mp = mask_cpu.ptr<bool>();
    EXPECT_TRUE(mp[0]) << "unsupported buried giant must be pruned in final_audit";
    EXPECT_TRUE(mp[1]) << "supported buried giant must be pruned in final_audit";
}
