/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "blob_seeding.hpp"
#include "camera_clearance.hpp"
#include "core/schedule_policy.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "istrategy.hpp"
#include "kernels/mrnf_kernels.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/scheduler.hpp"
#include "strategy_utils.hpp"
#include "support_envelope.hpp"
#include <cassert>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <thread>
#include <unordered_set>

namespace lfs::training::sh_value {
    class ShNMutationBatch;
}

class MRNFStrategyTest_TemporalMotionFollowsReusedAppendedAndCompactedRows_Test;
class MRNFStrategyTest_PlanarSurfelMaskAlignedAcrossSlotReuseRemoveCompactMortonAndDeserialize_Test;
class MRNFStrategyTest_PersistentRefillDebtAndStopRefineRefillReachCapWithoutPostFreezeWipe_Test;
class MRNFStrategyTest_ReplaceOnlyRefillNeverAppendsPastFrozenFreeSlots_Test;
class MRNFStrategyTest_SupportEnvelopeBuildsAndFailsOpenAcrossCaptureGeometries_Test;
class MRNFStrategyTest_ObserverRayCrossingDDACatchesTrueCrossingAndRejectsAboveTerrain_Test;
class MRNFStrategyTest_ConservativeSubsurfaceBurialOverridesKeepCoveredAndHonorsVetoes_Test;
class MRNFStrategyTest_SupportEnvelopeCheckpointRoundTripAndAppendOnlyCompat_Test;
class MRNFStrategyTest_MortonReorderKeepsFarMaskPublished_Test;
class MRNFStrategyTest_RefineOutOfVramIsUndoneToTheRowsItStartedFrom_Test;
class MRNFStrategyTest_GrowthExchangeSkipsNewbornsUntilScored_Test;
class MRNFStrategyTest_GrowthExchangeMarksSplitParentsAndChildrenNewborn_Test;
class MRNFStrategyTest_RemoveGaussiansKeepsGrowthExchangeStateAligned_Test;
class MRNFStrategyTest_GrowthExchangeRanksByCoverageWithoutViewCounts_Test;
class MRNFStrategyTest_GrowthExchangeMatchesDemandWithoutDeletingParents_Test;
class MRNFStrategyTest_GrowthExchangeCosineQuotaAtStartMiddleAndEnd_Test;
class MRNFStrategyTest_NeedGuidedGrowthAtTheCap_Test;
class MRNFStrategyTest_RefineErrorIsTheCompressedViewMean_Test;
class MRNFStrategyTest_OpportunityGrowthLifecycle_Test;
class MRNFStrategyTest_PersistentGrowthIsInvariantToRefineCadenceAndPreservesHistory_Test;
class MRNFStrategyTest_FastCapacityTracksCompletedFullResolutionDraws_Test;
class MRNFStrategyTest_GrowthExchangeRanksByContributionPerView_Test;
class MRNFStrategyTest_SplitAtTheCapConservesTheOpacity_Test;
class MRNFStrategyTest_RetireQuotaTakesDeadThenLowestReachAndKeepsLargeCoveredSplats_Test;
class MRNFStrategyTest_LateLrAnnealDecaysOpacityAndColorAfterGrowth_Test;
class MrnfAutomaticScheduleTest_FastLrCompressionRaisesOnlyMrnfOpacityAndScaleRates_Test;
class MRNFStrategyTest_EdgeGuidanceFactorPrefersHigherPrecomputedEdgeScores_Test;
class MRNFStrategyTest_GrowAndSplitResetsOptimizerStateForParents_Test;
class MRNFStrategyTest_SHDegree0KeepsShNEmptyAndFusedAdamUsableAfterGrowth_Test;
class MRNFStrategyTest_GrowAndSplitUsesIgsPlusSplitRule_Test;
class MRNFStrategyTest_GrowAndSplitWithoutMaxCapExtendsBookkeepingMasks_Test;
class MRNFStrategyTest_DeletedMaskCapacityGrowthPreservesExistingRows_Test;
class MRNFStrategyTest_GrowAndSplitReplacementSkipsZeroWeightCandidates_Test;
class MRNFStrategyTest_GrowAndSplitReusesFreeSlotsBeforeAppending_Test;
class MRNFStrategyTest_FreeSlotCountIsExactPastFloat32Precision_Test;
class MRNFStrategyTest_ChunkedChildPlacementMatchesSingleChunk_Test;
class MRNFStrategyTest_SerializeRoundTripPreservesFreeMask_Test;
class MRNFStrategyTest_SerializeRoundTripPreservesLrScheduleState_Test;
class MRNFStrategyTest_DeserializeResizesTransientBuffersToLoadedModel_Test;
class MRNFStrategyTest_SetOptimizationParamsRecomputesDecayFromCurrentState_Test;
class MRNFStrategyTest_DegenerateBoundsStayInvalidAndKeepFiniteMeanLearningRate_Test;
class MRNFStrategyTest_LineBoundsUseFiniteSceneScaleForMeanLearningRate_Test;
class CropDampingStrategyTest_MrnfRejectedRowsAreNotRefineCandidatesAtZeroScale_Test;
class CropDampingStrategyTest_RoiGrowthShareSplitsPicksAndSpillsLeftovers_Test;
class CropDampingStrategyTest_RoiGrowthSplitCountsOnlySelectableWeights_Test;
class MRNFStrategyTest_CompactSplatsCorrectAndPeakBelowThreeX_Test;
class MRNFStrategyTest_DecayProtectsThinDistantSurfacesAndStandaloneNoiseClampsDescent_Test;
class MRNFStrategyTest_CompactSplatsFusedPathLeavesGradsEmpty_Test;
class MRNFStrategyTest_ApplyDecaySkipsFrozenRows_Test;
class MRNFStrategyTest_DensificationInfoShapeIsFourRows_Test;
class MRNFStrategyTest_ZeroVisibilityProducesNoGrowth_Test;
class MRNFStrategyTest_DirectAuxiliaryGrowthPreservesPrefix_Test;
class MRNFStrategyTest_PerSplatMeanStepScalesWithExtentAndClamps_Test;
class MRNFStrategyTest_EdgeWindowNormalizesViewsAndClosesBeforeRefineBackward_Test;
class MRNFStrategyTest_CheckpointRoundTripPreservesPeakEvidenceAndSkyboxAfterSolid_Test;
class MRNFStrategyTest_CheckpointSectionStaysReadableByOlderBuilds_Test;
class MRNFStrategyTest_DeadGhostRecyclingPrunesLowPeakGhostsAndSparesTwigsNewbornsAndWalls_Test;
class MRNFStrategyTest_RayDepthStateFollowsItsSplats_Test;
class MRNFStrategyTest_SparseEdgeScoreAccumulationMatchesDense_Test;
class MRNFStrategyTest_SparseStepStatsFoldMatchesDenseAcrossSteps_Test;
class MRNFStrategyTest_ReplaceLowestOpacityWithSeedsResetsPerRowStrategyState_Test;
class MRNFStrategyTest_SplitParentsResetsPeakAndRenderHistoryOnBothChildren_Test;

namespace lfs::training {

    inline constexpr float kBlobSeedOpacity = 0.5f;
    inline constexpr double kBlobSeedCapacityFraction = 0.01;
    inline constexpr float kFarMaskOrbits = 2.0f;

    // Child rows of one split chunk in parent order: the reused free slots, then the appended rows.
    lfs::core::Tensor split_child_rows(const lfs::core::Tensor& reused_rows, size_t first_appended_row, size_t appended);

    class MRNF : public IStrategy, public ICheckpointStateAdopter, public ITemporalTrainingStrategy {
    public:
        MRNF() = delete;
        explicit MRNF(lfs::core::SplatData& splat_data);
        ~MRNF() override;
        void initialize_temporal_motion(std::span<const TemporalMotion> motion) override;
        [[nodiscard]] TemporalMotionState* temporal_motion() const override { return _temporal_motion.get(); }
        void restore_temporal_motion(std::unique_ptr<TemporalMotionState> motion) override;

        MRNF(const MRNF&) = delete;
        MRNF& operator=(const MRNF&) = delete;
        MRNF(MRNF&&) = delete;
        MRNF& operator=(MRNF&&) = delete;

        void initialize(const lfs::core::param::OptimizationParameters& optimParams) override;
        void pre_step(int iter, RenderOutput& render_output) override;
        void post_render(int iter, RenderOutput& render_output) override;
        void post_backward(int iter, RenderOutput& render_output) override;
        bool is_refining(int iter) const override;
        void step(int iter) override;
        [[nodiscard]] lfs::core::Tensor rendered_support_counts() const override { return _rendered_count; }

        void for_each_gaussian_row(const std::function<void(lfs::core::Tensor&)>& visit) override;

        lfs::core::SplatData& get_model() override { return *_splat_data; }
        const lfs::core::SplatData& get_model() const override { return *_splat_data; }

        void remove_gaussians(const lfs::core::Tensor& mask) override;

        AdamOptimizer& get_optimizer() override {
            assert(_optimizer);
            return *_optimizer;
        }
        const AdamOptimizer& get_optimizer() const override {
            assert(_optimizer);
            return *_optimizer;
        }

        void serialize(std::ostream& os) const override;
        void deserialize(std::istream& is) override;
        [[nodiscard]] bool has_trailing_state() const override { return true; }
        void serialize_trailing_state(std::ostream& os) const override;
        void deserialize_trailing_state(std::istream& is) override;
        bool has_checkpoint_runtime_state() const noexcept override { return static_cast<bool>(_optimizer); }
        bool can_adopt_checkpoint_state(const IStrategy& loaded) const noexcept override;
        void adopt_checkpoint_state(IStrategy& loaded) noexcept override;
        const char* strategy_type() const override { return "mrnf"; }

        void reserve_optimizer_capacity(size_t capacity) override;
        void set_optimization_params(const lfs::core::param::OptimizationParameters& params) override;
        void restart_mean_lr() override;
        void set_training_dataset(std::shared_ptr<CameraDataset> views) override;
        std::shared_ptr<CameraDataset> get_training_dataset() const override { return _views; }
        lfs::core::Tensor edge_score_scratch(int iter) override;
        void on_edge_score_accumulated(int iter) override;
        void on_edge_score_accumulated_sparse(
            int iter, const uint32_t* visible_indices, size_t n_visible, void* stream) override;
        bool fold_step_stats_sparse(
            int backward_iter, const uint32_t* visible_indices, size_t n_visible, void* stream) override;
        bool prepare_fastgs_fused_mrnf_hooks(
            int backward_iter, bool allow_noise, void* stream, FastGSFusedMrnfHooks& out) override;
        void commit_fastgs_fused_mrnf_hooks(const FastGSFusedMrnfHooks& prepared, void* stream) override;
        lfs::core::Tensor blend_peak_scratch(int iter) override;
        lfs::core::Tensor window_contrib_views_scratch(int iter) override;
        lfs::core::Tensor window_expected_alpha_scratch(int iter) override;
        lfs::core::Tensor polish_window_vis_scratch(int iter) override;
        void set_raw_support_mask(lfs::core::Tensor mask) override { _raw_support_mask = std::move(mask); }
        void set_flat_class_mask(lfs::core::Tensor mask) override { _flat_class_mask = std::move(mask); }
        void set_planar_surfel_mask(lfs::core::Tensor mask) override;
        size_t append_external_zone_b_seeds(const std::vector<float>& means,
                                            const std::vector<float>& colors,
                                            const std::vector<float>& log_scales) override;
        size_t replace_lowest_opacity_with_seeds(const std::vector<float>& means,
                                                 const std::vector<float>& colors,
                                                 const std::vector<float>& log_scales,
                                                 float opacity = 0.25f) override;
        void set_blob_seed_reject_filter(std::function<bool(const float[3], const float[3])> fn) override {
            _blob_seed_reject_fn = std::move(fn);
        }
        void set_coarse_resolution_cap(float cap_fraction) override;
        void on_resolution_stage_change(int iter);
        void set_temporal_run(bool temporal) {
            temporal_run_ = temporal;
            refresh_capture_schedule();
            log_growth_policy();
        }
        // True once the blob seeder has seen what the sampler will show it.
        [[nodiscard]] bool blob_views_complete() const noexcept;
        [[nodiscard]] const lfs::core::param::SchedulePolicy& schedule() const noexcept { return _schedule; }
        // What the schedule makes of the private state at `iter`, read by tests only.
        struct DebugState {
            float coarse_resolution_cap;
            int blob_views_seen;        // full-resolution draws
            int blob_unique_views_seen; // different views among them
            bool persistent_growth;
            int growth_capacity;
            size_t exchange_quota; // with `live` rows and none freed yet
        };
        [[nodiscard]] DebugState debug_state(int iter = 0, size_t live = 0) const {
            return {.coarse_resolution_cap = _coarse_resolution_cap,
                    .blob_views_seen = _full_res_blob_views_seen,
                    .blob_unique_views_seen = static_cast<int>(_full_res_blob_view_uids.size()),
                    .persistent_growth = persistent_growth(),
                    .growth_capacity = growth_capacity(iter),
                    .exchange_quota = exchange_quota(iter, live, 0)};
        }
        // MRNF_RETIRE_SHARE x rate x live at iter, tapering linearly from first_iter (the first refine at the
        // cap) to 0 at stop; 0 before the cap.
        [[nodiscard]] static size_t retire_count(int iter, int first_iter, int stop, size_t live, double rate = 1.0);
        // The shape regularisers act on rendered splats only.
        bool regularize_rendered_only() const override { return true; }

    private:
        std::unique_ptr<TemporalMotionState> _temporal_motion;
        friend class ::MRNFStrategyTest_TemporalMotionFollowsReusedAppendedAndCompactedRows_Test;
        friend class ::MRNFStrategyTest_MortonReorderKeepsFarMaskPublished_Test;
        friend class ::MRNFStrategyTest_RefineOutOfVramIsUndoneToTheRowsItStartedFrom_Test;
        friend class ::MRNFStrategyTest_EdgeWindowNormalizesViewsAndClosesBeforeRefineBackward_Test;
        friend class ::MRNFStrategyTest_EdgeGuidanceFactorPrefersHigherPrecomputedEdgeScores_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitResetsOptimizerStateForParents_Test;
        friend class ::MRNFStrategyTest_SHDegree0KeepsShNEmptyAndFusedAdamUsableAfterGrowth_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitUsesIgsPlusSplitRule_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitWithoutMaxCapExtendsBookkeepingMasks_Test;
        friend class ::MRNFStrategyTest_DeletedMaskCapacityGrowthPreservesExistingRows_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitReplacementSkipsZeroWeightCandidates_Test;
        friend class ::MRNFStrategyTest_GrowAndSplitReusesFreeSlotsBeforeAppending_Test;
        friend class ::MRNFStrategyTest_FreeSlotCountIsExactPastFloat32Precision_Test;
        friend class ::MRNFStrategyTest_ChunkedChildPlacementMatchesSingleChunk_Test;
        friend class ::MRNFStrategyTest_SerializeRoundTripPreservesFreeMask_Test;
        friend class ::MRNFStrategyTest_SerializeRoundTripPreservesLrScheduleState_Test;
        friend class ::MRNFStrategyTest_DeserializeResizesTransientBuffersToLoadedModel_Test;
        friend class ::MRNFStrategyTest_SetOptimizationParamsRecomputesDecayFromCurrentState_Test;
        friend class ::MRNFStrategyTest_DegenerateBoundsStayInvalidAndKeepFiniteMeanLearningRate_Test;
        friend class ::MRNFStrategyTest_LineBoundsUseFiniteSceneScaleForMeanLearningRate_Test;
        friend class ::CropDampingStrategyTest_MrnfRejectedRowsAreNotRefineCandidatesAtZeroScale_Test;
        friend class ::CropDampingStrategyTest_RoiGrowthShareSplitsPicksAndSpillsLeftovers_Test;
        friend class ::CropDampingStrategyTest_RoiGrowthSplitCountsOnlySelectableWeights_Test;
        friend class ::MRNFStrategyTest_CompactSplatsCorrectAndPeakBelowThreeX_Test;
        friend class ::MRNFStrategyTest_CompactSplatsFusedPathLeavesGradsEmpty_Test;
        friend class ::MRNFStrategyTest_ApplyDecaySkipsFrozenRows_Test;
        friend class ::MRNFStrategyTest_DecayProtectsThinDistantSurfacesAndStandaloneNoiseClampsDescent_Test;
        friend class ::MRNFStrategyTest_DensificationInfoShapeIsFourRows_Test;
        friend class ::MRNFStrategyTest_ZeroVisibilityProducesNoGrowth_Test;
        friend class ::MRNFStrategyTest_DirectAuxiliaryGrowthPreservesPrefix_Test;
        friend class ::MRNFStrategyTest_PerSplatMeanStepScalesWithExtentAndClamps_Test;
        friend class ::MRNFStrategyTest_RayDepthStateFollowsItsSplats_Test;
        friend class ::MRNFStrategyTest_LateLrAnnealDecaysOpacityAndColorAfterGrowth_Test;
        friend class ::MrnfAutomaticScheduleTest_FastLrCompressionRaisesOnlyMrnfOpacityAndScaleRates_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeSkipsNewbornsUntilScored_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeMarksSplitParentsAndChildrenNewborn_Test;
        friend class ::MRNFStrategyTest_RemoveGaussiansKeepsGrowthExchangeStateAligned_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeRanksByCoverageWithoutViewCounts_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeMatchesDemandWithoutDeletingParents_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeCosineQuotaAtStartMiddleAndEnd_Test;
        friend class ::MRNFStrategyTest_NeedGuidedGrowthAtTheCap_Test;
        friend class ::MRNFStrategyTest_RefineErrorIsTheCompressedViewMean_Test;
        friend class ::MRNFStrategyTest_OpportunityGrowthLifecycle_Test;
        friend class ::MRNFStrategyTest_PersistentGrowthIsInvariantToRefineCadenceAndPreservesHistory_Test;
        friend class ::MRNFStrategyTest_FastCapacityTracksCompletedFullResolutionDraws_Test;
        friend class ::MRNFStrategyTest_GrowthExchangeRanksByContributionPerView_Test;
        friend class ::MRNFStrategyTest_SplitAtTheCapConservesTheOpacity_Test;
        friend class ::MRNFStrategyTest_RetireQuotaTakesDeadThenLowestReachAndKeepsLargeCoveredSplats_Test;
        friend class ::MRNFStrategyTest_SparseEdgeScoreAccumulationMatchesDense_Test;
        friend class ::MRNFStrategyTest_SparseStepStatsFoldMatchesDenseAcrossSteps_Test;
        friend class ::MRNFStrategyTest_CheckpointRoundTripPreservesPeakEvidenceAndSkyboxAfterSolid_Test;
        friend class ::MRNFStrategyTest_CheckpointSectionStaysReadableByOlderBuilds_Test;
        friend class ::MRNFStrategyTest_DeadGhostRecyclingPrunesLowPeakGhostsAndSparesTwigsNewbornsAndWalls_Test;
        friend class ::MRNFStrategyTest_ReplaceLowestOpacityWithSeedsResetsPerRowStrategyState_Test;
        friend class ::MRNFStrategyTest_PlanarSurfelMaskAlignedAcrossSlotReuseRemoveCompactMortonAndDeserialize_Test;
        friend class ::MRNFStrategyTest_PersistentRefillDebtAndStopRefineRefillReachCapWithoutPostFreezeWipe_Test;
        friend class ::MRNFStrategyTest_ReplaceOnlyRefillNeverAppendsPastFrozenFreeSlots_Test;
        friend class ::MRNFStrategyTest_SupportEnvelopeBuildsAndFailsOpenAcrossCaptureGeometries_Test;
        friend class ::MRNFStrategyTest_ObserverRayCrossingDDACatchesTrueCrossingAndRejectsAboveTerrain_Test;
        friend class ::MRNFStrategyTest_ConservativeSubsurfaceBurialOverridesKeepCoveredAndHonorsVetoes_Test;
        friend class ::MRNFStrategyTest_SupportEnvelopeCheckpointRoundTripAndAppendOnlyCompat_Test;
        friend class ::MRNFStrategyTest_SplitParentsResetsPeakAndRenderHistoryOnBothChildren_Test;

        void clear_rendered_support(const lfs::core::Tensor& indices);
        void clear_peak_history(const lfs::core::Tensor& indices);
        void clear_planar_surfel_mask(const lfs::core::Tensor& indices);
        // Frees rows the way refine() prunes them: free mask, deleted mask, zero
        // quaternion (early exit in preprocessing) and fresh optimizer state.
        void soft_delete_rows(const lfs::core::Tensor& indices);

        // Growth at the cap (mrnf_growth.cpp).
        void fold_step_stats_dense(int iter);
        void average_refine_error_over_views();
        [[nodiscard]] bool growth_exchange_active(int iter) const;
        [[nodiscard]] bool at_cap(size_t active) const;
        [[nodiscard]] bool is_lidar_isolated() const noexcept {
            return _params &&
                   (_params->use_lidar_priors ||
                    _params->lidar_solid_field ||
                    _params->lidar_depth_weight > 0.0f ||
                    lfs::core::param::canonical_training_profile_name(_params->training_profile) ==
                        lfs::core::param::kTrainingProfileLidar);
        }
        [[nodiscard]] bool surfel_mode() const noexcept {
            return _params && _params->use_lidar_priors &&
                   _params->max_flatness_ratio > 0.0f && _params->max_flatness_ratio < 1.0f;
        }
        [[nodiscard]] bool subsurface_guard_active() const noexcept {
            return _support_envelope.valid() && _params && !_temporal_motion && !is_lidar_isolated() &&
                   !surfel_mode() && !_params->random && !_params->gut &&
                   !_topology_frozen;
        }
        [[nodiscard]] bool should_build_support_envelope() const noexcept;
        void build_support_envelope(const std::vector<SupportEnvelopeCameraSample>& cameras);
        [[nodiscard]] static bool serv_stage1_enabled() noexcept {
            static const bool enabled = []() {
                const char* v = std::getenv("LFS_SERV_STAGE1");
                return !(v && v[0] == '0' && v[1] == '\0');
            }();
            return enabled;
        }
        [[nodiscard]] static bool serv_stage2_enabled() noexcept {
            static const bool enabled = []() {
                const char* v = std::getenv("LFS_SERV_STAGE2");
                return !(v && v[0] == '0' && v[1] == '\0');
            }();
            return enabled;
        }
        [[nodiscard]] bool camera_clearance_guard_active() const noexcept {
            return serv_stage1_enabled() && _camera_clearance.valid() && _params &&
                   _params->stop_refine > 0 && !_temporal_motion && !is_lidar_isolated() &&
                   !surfel_mode() && !_params->random && !_params->gut && !_topology_frozen;
        }
        [[nodiscard]] bool should_build_camera_clearance() const noexcept;
        void build_camera_clearance(const std::vector<SupportEnvelopeCameraSample>& cameras);
        void sync_signed_evidence();
        void ensure_signed_evidence_rows(size_t n);
        void reset_signed_evidence_rows(const lfs::core::Tensor& indices);
        [[nodiscard]] const float* signed_evidence_ptr(size_t n) const noexcept;
        [[nodiscard]] bool make_subsurface_evidence(
            size_t n,
            float max_reach,
            mrnf_strategy::SubsurfaceEvidenceArgs& out) const;
        // Grow across windows if a pass outlasts the base peak half-life.
        static constexpr size_t base_peak_half_life = 800;
        static constexpr float MRNF_GHOST_PEAK_THRESHOLD = 0.04f;
        [[nodiscard]] bool persistent_growth() const;
        [[nodiscard]] bool detail_growth_active() const noexcept;
        [[nodiscard]] lfs::core::Tensor growth_visibility() const;
        [[nodiscard]] int growth_capacity(int iter) const;
        void fold_need_into_refine_weights();
        [[nodiscard]] int exchange_warmup_windows() const;
        [[nodiscard]] size_t exchange_quota(int iter, size_t active, size_t freed) const;
        void update_exchange_importance();
        [[nodiscard]] float exchange_view_floor() const;
        [[nodiscard]] lfs::core::Tensor select_exchange_victims(
            size_t count,
            const lfs::core::Tensor& excluded = {});
        [[nodiscard]] static float cap_split_axis_scale(bool at_cap);
        // Both halves need fresh evidence after a split.
        void record_exchange_births(const lfs::core::Tensor& split_parents = {});
        void reset_exchange_window_outputs();
        void reset_exchange_state();

        // Retire quota and keep covered (mrnf_retire.cpp).
        [[nodiscard]] bool peak_rows_on() const;
        [[nodiscard]] double peak_half_life_steps() const;
        [[nodiscard]] int min_retire_iter() const;
        // Sizes the peak rows to the model (new rows zero), or drops them without peak rows.
        void ensure_peak_rows();
        // The retire start and the peak rows: version 4 sections end with them, the trailing state holds them since.
        void write_peak_state(std::ostream& os) const;
        void read_peak_state(std::istream& is);
        void flush_blend_peak_scale();
        void fold_blend_peak();
        void retire_lowest_reach(int iter, lfs::core::Tensor& prune_mask);
        // Adds the retirees to prune_mask and returns their count.
        size_t mark_retirees(int iter, lfs::core::Tensor& prune_mask);
        void update_covered_size_floor(const lfs::core::Tensor& prune_mask);
        [[nodiscard]] lfs::core::Tensor covered_factor() const;
        [[nodiscard]] lfs::core::Tensor build_prune_mask(int iter);
        size_t prune_at_step(int iter, bool flush_peaks);

        void refine(int iter);
        struct GrowthResult {
            lfs::core::Tensor split_indices;
            lfs::core::Tensor exchange_victim_indices;
            int replacement_count = 0;
            int growth_count = 0;
            size_t exchange_victims = 0;
        };
        // refine_candidates defaults to compute_refine_candidates().
        GrowthResult grow_and_split(
            int iter,
            int pruned_count,
            lfs::core::Tensor refine_candidates = {},
            size_t exchange_quota = 0,
            bool replace_only = false);
        // Splits the given parents and places their children (free slots first,
        // then appended rows) in chunks of at most chunk_rows children.
        // Returns {children placed in free slots, children appended}. split_at_cap selects the split at
        // the cap (cap_split_axis_scale).
        std::pair<size_t, size_t> split_parents_into_children(
            const lfs::core::Tensor& split_indices,
            size_t chunk_rows,
            bool split_at_cap = false,
            const lfs::core::Tensor& slab_split_mask = {},
            bool alternate_rod_mid_axis = false);
        [[nodiscard]] bool screen_share_shrink_active(int iter) const;
        void update_persistent_screen_share(size_t n, void* stream);
        [[nodiscard]] lfs::core::Tensor compute_refine_candidates() const;
        void apply_decay(int iter);
        void inject_noise(int iter);
        void compact_splats(const lfs::core::Tensor& keep_mask);
        void compute_bounds();
        void sync_mean_learning_rate();
        void apply_late_lr_anneal(int iter);
        void ensure_densification_info_shape();
        void enforce_max_cap();
        void refresh_decay_schedule_from_current_state();
        void refresh_capture_schedule();
        void log_growth_policy();
        [[nodiscard]] double next_mean_lr(int iter) const;
        void reset_edge_accumulator();
        void start_blob_seeding();
        void cancel_blob_seeding();
        size_t append_blob_seeds(BlobSeeds seeds, int iter = -1);
        [[nodiscard]] lfs::core::Tensor visibility_accumulator() const;
        [[nodiscard]] bool make_cloud_filter_params(
            size_t n, mrnf_strategy::OccludedCloudFilterParams& out) const;
        [[nodiscard]] bool make_polish_cloud_filter_params(
            size_t n, bool terminal_audit, mrnf_strategy::OccludedCloudFilterParams& out) const;
        [[nodiscard]] int polish_midpoint_iter() const noexcept;
        void reset_polish_audit_buffers();
        void refresh_camera_hull(std::vector<SupportEnvelopeCameraSample>* out_samples = nullptr);
        void refresh_far_field_mask(size_t n);
        void publish_mean_step_far_mask();
        void ensure_mean_step_far_mask();
        // Keeps one ray-depth row per splat (new rows unobserved) and hands it to the optimizer
        // with the current step bound; releases it when ray_depth_lr is 0.
        [[nodiscard]] float compute_ray_depth_scene_far_limit(
            const mrnf_strategy::SupportEnvelopeParams& ep) const noexcept;
        void sync_ray_depth();
        void ensure_ray_depth_rows(size_t n);
        [[nodiscard]] size_t densification_row_count() const;
        // Gumbel top-k picks split between the crop box ROI and the rest by the growth share.
        [[nodiscard]] lfs::core::Tensor sample_with_roi_share(
            const lfs::core::Tensor& weights,
            int k,
            uint64_t seed);
        [[nodiscard]] lfs::core::Tensor sample_gumbel_topk(
            const lfs::core::Tensor& weights,
            int k,
            uint64_t seed);
        size_t append_child_rows(
            const lfs::core::Tensor& child_means,
            const lfs::core::Tensor& child_rotations,
            const lfs::core::Tensor& child_log_scales,
            const lfs::core::Tensor& child_sh0,
            const lfs::core::Tensor& child_shN,
            const lfs::core::Tensor& child_raw_opacities,
            size_t append_start,
            size_t K,
            lfs::training::sh_value::ShNMutationBatch* shn_batch = nullptr);
        void publish_vram_attribution() noexcept;
        size_t active_count() const;
        size_t free_count() const;
        size_t trainable_free_count() const;
        void mark_as_free(const lfs::core::Tensor& indices);
        // Writes child shN linear rows directly into resident swizzled splat_data.shN().
        std::pair<lfs::core::Tensor, int64_t> fill_free_slots_with_data(
            const lfs::core::Tensor& positions,
            const lfs::core::Tensor& rotations,
            const lfs::core::Tensor& scales,
            const lfs::core::Tensor& sh0,
            const lfs::core::Tensor& shN,
            const lfs::core::Tensor& opacities,
            int64_t count,
            lfs::training::sh_value::ShNMutationBatch* shn_batch = nullptr,
            const lfs::core::Tensor* precomputed_free_indices = nullptr,
            size_t* precomputed_free_offset = nullptr);
        [[nodiscard]] mrnf_strategy::EdgeGuidance edge_guidance();

        std::unique_ptr<AdamOptimizer> _optimizer;
        std::unique_ptr<ExponentialLR> _scheduler;
        lfs::core::SplatData* _splat_data = nullptr;
        std::unique_ptr<const lfs::core::param::OptimizationParameters> _params;
        lfs::core::param::SchedulePolicy _schedule; // of _params

        std::shared_ptr<CameraDataset> _views;

        lfs::core::Tensor _rendered_count;
        lfs::core::Tensor _window_contrib_views;
        lfs::core::Tensor _window_expected_alpha;
        lfs::core::Tensor _polish_window_vis;
        lfs::core::Tensor _polish_blend_peak;
        int _polish_audit_steps = 0;
        // Window error per splat: the compressed sum over views, the view mean from the start of refine().
        lfs::core::Tensor _refine_weight_max;
        lfs::core::Tensor _precomputed_edge_scores;
        bool _edge_precompute_valid = false;
        lfs::core::Tensor _edge_score_sum;
        lfs::core::Tensor _edge_view_scores;
        int _edge_sample_count = 0;
        bool _edge_view_scores_clean = false;
        std::unique_ptr<BlobSeeder> _blob_seeder;
        // Triangulation runs off the training thread; its seeds join at the first refine after it finishes.
        std::future<BlobSeeds> _blob_seeds;
        std::jthread _blob_seed_worker;
        lfs::core::Tensor _far_field_mask;
        // [N, ray_depth::kStateStride] ray-depth rows; transient (fresh after a resume).
        lfs::core::Tensor _ray_depth_state;
        // [N, signed_evidence::kStateStride] SERV-inspired signed multiview opacity-gradient evidence; transient.
        lfs::core::Tensor _signed_evidence;
        float _cam_centroid[3] = {0.0f, 0.0f, 0.0f};
        float _orbit_radius = 0.0f;
        float _min_cam_focal = 0.0f;
        float _rs_omega_shear = 0.0f;
        float _rs_dt_shear = 0.0f;
        float _projection_limit = 1.0f;
        bool _has_wide_lens = false;
        std::optional<bool> _restored_detail_growth;
        bool _camera_hull_valid = false;
        lfs::core::Tensor _free_mask;
        bool _topology_frozen = false;

        // Long passes retain completed windows in the optional checkpoint block.
        size_t _initial_active = 0;
        bool temporal_run_ = false;
        int full_res_start_iter_ = 1;
        size_t full_res_entry_active_ = 0;
        float previous_resolution_cap_ = 1.0f;
        bool first_window_at_resolution_ = false;
        lfs::core::Tensor _opportunity_error;           // [N] compressed error sum, weighted like the view count
        lfs::core::Tensor _exchange_importance_sum;     // [N] faded summed blend weight over about one pass
        lfs::core::Tensor _exchange_birth;              // [N] window in which the row was last filled
        lfs::core::Tensor _exchange_view_count;         // [N] faded count of covering views
        lfs::core::Tensor _exchange_window_views;       // [N] window count of covering views
        lfs::core::Tensor _exchange_free_before_growth; // free slots right before growth
        int _exchange_windows = 0;                      // windows in the current importance memory

        // Peak rows of the retire quota and keep covered; transient (fresh after a resume).
        lfs::core::Tensor _blend_peak;                                          // [N] running peak blend weight (scaled by _blend_peak_scale)
        lfs::core::Tensor _step_blend_peak;                                     // [N] largest blend weight of this step (backward)
        lfs::core::Tensor _renders;                                             // [N] steps rendered since birth
        lfs::core::Tensor _persistent_screen_share;                             // [N] exponentially decayed max angular screen share across refine windows
        SupportEnvelope _support_envelope;                                      // immutable camera-oriented ground envelope
        bool _support_envelope_attempted = false;                               // built or rejected once at init/resume
        bool _support_envelope_seed_synced = false;                             // rebuilt once at iter 1 after sky seed filter
        std::string _last_support_envelope_log;                                 // deduplicates identical iter-1 rebuild logs
        CameraClearance _camera_clearance;                                      // immutable multiscale camera free-space clearance
        bool _camera_clearance_attempted = false;                               // built or rejected once at init/resume
        bool _camera_clearance_seed_synced = false;                             // rebuilt once at iter 1 after sky seed filter
        std::string _last_camera_clearance_log;                                 // deduplicates identical iter-1 rebuild logs
        std::string _last_growth_policy_log;                                    // deduplicates resolved growth-policy logs
        double _blend_peak_scale = 1.0;                                         // deferred global decay factor applied on flush
        bool _step_stats_folded_sparse = false;                                 // set when sparse hook folded the prior backward step
        bool _noise_injected_fused = false;                                     // set when the sparse backward applied this step's mean noise
        int _retire_first_iter = -1;                                            // first refine at the cap
        size_t _last_retired = 0;                                               // retirees of the current refine
        float _covered_log_size_floor = std::numeric_limits<float>::infinity(); // log of the keep-covered size floor
        lfs::core::Tensor _raw_support_mask;                                    // [N] bool raw LiDAR sub-voxel mask
        lfs::core::Tensor _flat_class_mask;                                     // [N] bool planar SOLID surfel mask
        lfs::core::Tensor _planar_surfel_mask;                                  // [N] bool persistent planar wall mask for decay relief
        std::function<bool(const float[3], const float[3])> _blob_seed_reject_fn;

        DensifyNScratch _densify_n_scratch;
        lfs::core::Tensor _refine_counts_dev;

        std::size_t _strategy_required_peak_bytes = 0;
        std::size_t _strategy_allocated_peak_bytes = 0;
        std::size_t _densify_n_required_peak_bytes = 0;
        std::size_t _densify_n_allocated_peak_bytes = 0;
        std::size_t _densify_child_required_peak_bytes = 0;
        std::size_t _densify_child_allocated_peak_bytes = 0;

        mrnf_strategy::MRNFBounds _bounds = {};
        bool _bounds_valid = false;
        int _refine_windows_since_bounds = 0;
        float _median_splat_extent = 0.0f;
        bool _median_splat_extent_valid = false;

        // need (optional, [n]) multiplies the weights: need-guided refill.
        [[nodiscard]] lfs::core::Tensor build_replace_parent_weights(
            size_t n,
            const lfs::core::Tensor& active_mask,
            const lfs::core::Tensor& trainable_mask,
            const mrnf_strategy::EdgeGuidance& edge_guidance,
            const lfs::core::Tensor& need = {}) const;

        // Grow MRNF bookkeeping after parameter preflight and before any
        // parameter append. This is intentionally grow-only: refine resets
        // the buffers after the append, while this step preserves their live
        // prefix across a reservation boundary.
        void ensure_auxiliary_capacity_for_growth(size_t target_size);

        // MRNF uses independent exponential schedules for mean and scale learning rates.
        double _mean_lr_unscaled = 0.0;
        double _scale_lr_current = 0.0;
        double _mean_lr_gamma = 1.0;
        double _scale_lr_gamma = 1.0;

        // Set by the trainer during the fast schedule's coarse stage; 1 at full resolution.
        float _coarse_resolution_cap = 1.0f;
        int _full_res_blob_views_seen = 0;                // full-resolution draws, repeats included
        std::unordered_set<int> _full_res_blob_view_uids; // the distinct views among them
    };

} // namespace lfs::training
