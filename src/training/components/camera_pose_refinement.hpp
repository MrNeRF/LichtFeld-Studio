/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_views.hpp"
#include "core/error.hpp"
#include "core/image_loader.hpp"
#include "core/parameters.hpp"
#include "core/tensor.hpp"
#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lfs::core {
    class Scene;
    class SplatData;
} // namespace lfs::core

namespace lfs::training {

    struct FastGSFusedExtraGradients;

    // Group multi-lens exposures sharing a directory-qualified stem with suffix `_lens<N>` (N >= 1),
    // ordered ascending by lens index. Duplicate lens indices within a frame reject that frame.
    [[nodiscard]] std::vector<std::vector<size_t>> rig_exposure_groups(
        size_t count, const std::function<std::string_view(size_t)>& image_name);

    // Pair the first _lens1 and _lens2 for each directory-qualified frame stem.
    [[nodiscard]] std::vector<std::pair<size_t, size_t>> dual_lens_pairs(
        size_t count, const std::function<std::string_view(size_t)>& image_name);

    // Secondary-lens extrinsics policy for coupled dual-lens rigs:
    // - Auto: elastic (slot 1) for undistorted/pinhole views, locked (slot 2) for native calibrated lenses.
    // - Elastic: learn global shared_rho + shared_trans plus bounded per-frame sec_trans (slot 1).
    // - RigidSharedOnly: learn global 6-DoF shared_rho + shared_trans (<= 0.05 m), keeping per-frame sec_trans == 0 (slot 3).
    // - Locked: freeze inter-lens extrinsics at measured poses, ignoring shared_rho/shared_trans/sec_trans (slot 2).
    enum class RigExtrinsicsMode : uint8_t {
        Auto = 0,
        Elastic = 1,
        RigidSharedOnly = 2,
        Locked = 3,
    };

    // Fixed-schema checkpoint payload for shared multi-lens rig calibration state (LFRG trailing block).
    struct CameraPoseSharedCheckpointState {
        static constexpr uint32_t kVersion = 2u;
        static constexpr uint64_t kSerializedBytes = 148u;

        uint32_t version = kVersion;
        uint8_t rig_extrinsics_mode = static_cast<uint8_t>(RigExtrinsicsMode::Auto);
        uint8_t poses_committed = 0u;
        uint16_t reserved = 0u;
        uint32_t coupled_rig_count = 0u;
        uint64_t pair_fingerprint = 0u;
        std::array<float, 9> ref_R_21{1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::array<float, 3> ref_o_2{0, 0, 0};
        std::array<float, 3> shared_rho{0, 0, 0};
        std::array<float, 3> shared_m{0, 0, 0};
        std::array<float, 3> shared_v{0, 0, 0};
        float shared_step = 0.0f;
        std::array<float, 3> shared_trans{0, 0, 0};
        std::array<float, 3> shared_trans_m{0, 0, 0};
        std::array<float, 3> shared_trans_v{0, 0, 0};
        float shared_trans_step = 0.0f;
    };

    // Canonical physical rig topology constraint propagated from training to held-out
    // evaluation and private row refitting so missing lenses or per-row subsets never
    // reassign physical lens slots or independently flip the opposing-rig constraint.
    struct RigLayoutConstraint {
        int owner_lens_num = -1;
        int learnable_lens_num = -1;
        std::optional<bool> force_opposing_z_bound;
    };

    // A pose offset per photograph (or coupled rigid multi-lens rig) from its pose at construction, refined by Adam from
    // the rasterizer's camera gradient (kernels/camera_pose_math.hpp). After each step the camera draws its refined pose;
    // commit() also writes it into the cameras' R and T, which saves, exports and the viewer read.
    class CameraPoseOffsets {
    public:
        struct MemberPhoto {
            std::shared_ptr<core::Camera> photograph;
            std::vector<std::shared_ptr<core::Camera>> drawn;
            std::array<float, 16> start_pose{};
            std::array<float, 3> start_center{};
            std::array<float, 9> lens_to_owner{1, 0, 0, 0, 1, 0, 0, 0, 1};
            std::array<float, 3> offset_in_owner{0, 0, 0};
            uint8_t lens_slot = 0; // 0 = owner, 1 = elastic secondary, 2 = locked secondary, 3 = rigid-shared-only secondary
        };

        explicit CameraPoseOffsets(std::vector<core::CameraViewGroup> groups,
                                   bool couple_rigs = false,
                                   std::array<float, 3> initial_shared_rho = {0.0f, 0.0f, 0.0f},
                                   std::array<float, 3> initial_shared_trans = {0.0f, 0.0f, 0.0f},
                                   RigExtrinsicsMode rig_extrinsics_mode = RigExtrinsicsMode::Auto,
                                   RigLayoutConstraint rig_layout = {});

        [[nodiscard]] const std::vector<core::CameraViewGroup>& groups() const { return groups_; }
        [[nodiscard]] const std::vector<std::vector<MemberPhoto>>& row_members() const { return members_; }
        [[nodiscard]] bool is_rig_coupled() const { return rigid_coupled_; }
        [[nodiscard]] bool all_rows_rigid_shared() const { return all_rows_rigid_shared_; }
        [[nodiscard]] bool is_rigid_shared_camera(const core::Camera& camera) const;
        [[nodiscard]] bool all_rows_locked_rig() const { return all_rows_locked_rig_; }
        [[nodiscard]] bool is_locked_rig_camera(const core::Camera& camera) const;
        [[nodiscard]] RigExtrinsicsMode rig_extrinsics_mode() const { return rig_extrinsics_mode_; }
        [[nodiscard]] int owner_lens_number() const { return owner_lens_num_; }
        [[nodiscard]] int learnable_lens_number() const { return learnable_lens_num_; }
        [[nodiscard]] bool has_opposing_z_bound() const { return has_opposing_z_bound_; }
        [[nodiscard]] RigLayoutConstraint rig_layout_constraint() const {
            return RigLayoutConstraint{
                .owner_lens_num = owner_lens_num_,
                .learnable_lens_num = learnable_lens_num_,
                .force_opposing_z_bound = has_opposing_z_bound_,
            };
        }
        [[nodiscard]] size_t coupled_rig_count() const { return coupled_rig_count_; }
        [[nodiscard]] size_t photograph_count() const { return photograph_count_; }
        [[nodiscard]] uint64_t pair_fingerprint() const { return pair_fingerprint_; }
        struct PreparedSharedRestore {
            std::vector<std::pair<size_t, std::pair<std::array<float, 9>, std::array<float, 3>>>> member_geometry;
            std::vector<float> lens_to_owner_host;
            std::vector<float> draw_offset_host;
            core::Tensor lens_to_owner;
            core::Tensor draw_offset;
            core::Tensor shared_rho;
            core::Tensor shared_m;
            core::Tensor shared_v;
            core::Tensor shared_step;
            core::Tensor shared_trans;
            core::Tensor shared_trans_m;
            core::Tensor shared_trans_v;
            core::Tensor shared_trans_step;
            core::Tensor sec_trans;
            core::Tensor sec_trans_m;
            core::Tensor sec_trans_v;
            core::Tensor sec_trans_step;
            core::Tensor z_bound_tree;
            int z_bound_tree_pow2 = 0;
            bool has_opposing_z_bound = false;
            float shared_z_upper = 1e30f;
            float max_shared_trans = 0.015f;
            float max_sec_trans = 0.0f;
            bool replace_geometry = false;
            bool bump_revision = false;
            bool reset_revision = false;
            CameraPoseSharedCheckpointState summary{};
            bool log_restore = false;
            bool already_baked = false;
        };
        [[nodiscard]] CameraPoseSharedCheckpointState export_shared_checkpoint_state(bool poses_committed) const;
        [[nodiscard]] std::optional<PreparedSharedRestore> prepare_shared_checkpoint_restore(
            const CameraPoseSharedCheckpointState& state, bool scene_poses_from_checkpoint) const;
        [[nodiscard]] PreparedSharedRestore prepare_default_shared_restore() const;
        void adopt_shared_checkpoint_state(PreparedSharedRestore&& prepared) noexcept;
        [[nodiscard]] bool restore_shared_checkpoint_state(
            const CameraPoseSharedCheckpointState& state, bool scene_poses_from_checkpoint = true);
        // Where the next backward writes the camera gradient.
        [[nodiscard]] float* grad_w2c() { return grad_w2c_.ptr<float>(); }
        [[nodiscard]] float* grad_cam_position() { return grad_cam_position_.ptr<float>(); }

        // Refresh the whole rig on the render stream when another row changed calibration.
        void sync_camera_pose(const core::Camera& camera, cudaStream_t stream);
        // One Adam step of the drawn camera's photograph (or coupled rig), on the backward's stream.
        void step(const core::Camera& camera, float lr_rotation, float lr_translation, cudaStream_t stream,
                  float lr_shared_rot = 0.0f, float lr_shared_trans = 0.0f, float lr_sec_trans = 0.0f,
                  float body_spring = 0.0f, float max_body_rot = 0.0f, float max_body_trans = 0.0f);
        // Removes coherent low-frequency local neighborhood drift along a continuous capture
        // trajectory while preserving high-frequency per-frame pose jitter corrections.
        void project_local_trajectory_drift(float damping, float max_rot, float max_trans, cudaStream_t stream);
        // Test-only helper to upload explicit device offsets and step counts directly.
        void upload_offsets_for_testing(const std::vector<float>& offsets, const std::vector<float>& steps);
        // R and T (and the device pose) to the refined poses, or back to the start poses. The caller keeps other
        // readers of the cameras' R and T out.
        void commit();
        void restore_start_poses();

        struct HostState {
            std::vector<float> offsets;   // [N, 6]: r (radians), d (scene units), in the start camera's axes
            std::vector<float> steps;     // [N]
            std::vector<float> sec_trans; // [N, 3]: bounded per-rig secondary-lens translation slack in owner frame
            std::array<float, 3> shared_rho{0.0f, 0.0f, 0.0f};
            std::array<float, 3> shared_trans{0.0f, 0.0f, 0.0f};
            float shared_step = 0.0f;
        };
        [[nodiscard]] HostState download() const;
        [[nodiscard]] std::array<float, 3> shared_rho() const;
        [[nodiscard]] std::array<float, 3> shared_trans() const;
        // R and T to the poses `state` (a download() of offsets on the same groups) holds, as commit() does.
        void commit(const HostState& state);
        // Start pose of `row`, row-major 4x4 world-to-camera.
        [[nodiscard]] const float* start_pose(int row) const { return start_host_.data() + 16 * row; }

    private:
        struct DrawIndex {
            int row;
            int draw;
        };
        std::vector<core::CameraViewGroup> groups_;
        std::vector<std::vector<MemberPhoto>> members_;
        bool rigid_coupled_ = false;
        bool all_rows_rigid_shared_ = false;
        bool all_rows_locked_rig_ = false;
        bool any_elastic_ = false;
        RigExtrinsicsMode rig_extrinsics_mode_ = RigExtrinsicsMode::Auto;
        int owner_lens_num_ = -1;
        int learnable_lens_num_ = -1;
        float max_shared_trans_ = 0.015f;
        size_t coupled_rig_count_ = 0;
        size_t photograph_count_ = 0;
        uint64_t pair_fingerprint_ = 0;
        std::vector<std::pair<size_t, std::pair<std::array<float, 9>, std::array<float, 3>>>> initial_member_geometry_;
        std::vector<float> initial_lens_to_owner_host_;
        std::vector<float> initial_draw_offset_host_;
        std::unordered_map<int, DrawIndex> draw_of_uid_;
        std::vector<int> first_draw_;
        std::vector<float> rotations_host_;
        core::Tensor rotations_;
        std::vector<float> lens_to_owner_host_;
        core::Tensor lens_to_owner_;
        std::vector<float> draw_offset_host_;
        core::Tensor draw_offset_;
        std::vector<uint8_t> draw_lens_slot_host_;
        core::Tensor draw_lens_slot_;
        std::vector<int> draw_member_idx_;
        std::vector<int> row_canonical_secondary_idx_;
        bool has_opposing_z_bound_ = false;
        float shared_z_upper_ = 1e30f;
        float max_sec_trans_ = 0.0f;
        int z_bound_tree_pow2_ = 0;
        core::Tensor z_bound_tree_;
        std::uint64_t shared_revision_ = 0;
        std::vector<std::uint64_t> last_synced_revision_;
        void publish_row(int row, cudaStream_t stream);
        void set_row_pose(size_t row, const float* owner_pose, const float* owner_center,
                          const float* shared_rho, const float* shared_trans, const float* sec_trans);
        void restore_row_pose(size_t row);
        std::vector<float> start_host_;
        lfs::core::Tensor start_;             // [N, 16]
        lfs::core::Tensor offsets_;           // [N, 6]
        lfs::core::Tensor adam_m_;            // [N, 6]
        lfs::core::Tensor adam_v_;            // [N, 6]
        lfs::core::Tensor steps_;             // [N]
        lfs::core::Tensor shared_rho_;        // [3]
        lfs::core::Tensor shared_m_;          // [3]
        lfs::core::Tensor shared_v_;          // [3]
        lfs::core::Tensor shared_step_;       // [1]
        lfs::core::Tensor shared_trans_;      // [3]
        lfs::core::Tensor shared_trans_m_;    // [3]
        lfs::core::Tensor shared_trans_v_;    // [3]
        lfs::core::Tensor shared_trans_step_; // [1]
        lfs::core::Tensor sec_trans_;         // [N, 3]
        lfs::core::Tensor sec_trans_m_;       // [N, 3]
        lfs::core::Tensor sec_trans_v_;       // [N, 3]
        lfs::core::Tensor sec_trans_step_;    // [N]
        lfs::core::Tensor grad_w2c_;
        lfs::core::Tensor grad_cam_position_;
        lfs::core::Tensor refined_w2c_;
        lfs::core::Tensor refined_cam_position_;
        cudaStream_t stream_ = nullptr; // where the steps run
    };

    // --pose-opt: refines every training camera's pose during the run. No offset moves for the first 10% of the run
    // (or 1/15 for coupled rigs); the rate is full until hold, then halves smoothly to the end.
    class CameraPoseRefinement {
    public:
        // Every drawn view must have a resolved FastGS lens.
        static lfs::Result<std::unique_ptr<CameraPoseRefinement>> create(
            std::vector<core::CameraViewGroup> groups, int iterations, bool couple_rigs = false,
            RigExtrinsicsMode rig_extrinsics_mode = RigExtrinsicsMode::Auto);
        CameraPoseRefinement(std::vector<core::CameraViewGroup> groups, int iterations, bool couple_rigs = false,
                             RigExtrinsicsMode rig_extrinsics_mode = RigExtrinsicsMode::Auto);

        // Asks the coming backward for the camera gradient while the rate is above zero.
        void bind_gradients(FastGSFusedExtraGradients& extra, int iteration);
        void sync_camera_pose(const core::Camera& camera, cudaStream_t stream) {
            offsets_.sync_camera_pose(camera, stream);
        }
        // After the backward of `camera`; `stream` is the backward's.
        void step(const lfs::core::Camera& camera, int iteration, cudaStream_t stream);
        void commit() { offsets_.commit(); }
        void restore() { offsets_.restore_start_poses(); }

        [[nodiscard]] bool is_rig_coupled() const { return offsets_.is_rig_coupled(); }
        [[nodiscard]] RigExtrinsicsMode rig_extrinsics_mode() const { return offsets_.rig_extrinsics_mode(); }
        [[nodiscard]] RigLayoutConstraint rig_layout_constraint() const { return offsets_.rig_layout_constraint(); }
        [[nodiscard]] std::array<float, 3> shared_rho() const { return offsets_.shared_rho(); }
        [[nodiscard]] std::array<float, 3> shared_trans() const { return offsets_.shared_trans(); }
        [[nodiscard]] CameraPoseSharedCheckpointState export_shared_checkpoint_state(bool poses_committed) const {
            return offsets_.export_shared_checkpoint_state(poses_committed);
        }
        [[nodiscard]] std::optional<CameraPoseOffsets::PreparedSharedRestore> prepare_shared_checkpoint_restore(
            const CameraPoseSharedCheckpointState& state, bool scene_poses_from_checkpoint) const {
            return offsets_.prepare_shared_checkpoint_restore(state, scene_poses_from_checkpoint);
        }
        [[nodiscard]] CameraPoseOffsets::PreparedSharedRestore prepare_default_shared_restore() const {
            return offsets_.prepare_default_shared_restore();
        }
        void adopt_shared_checkpoint_state(CameraPoseOffsets::PreparedSharedRestore&& prepared) noexcept {
            offsets_.adopt_shared_checkpoint_state(std::move(prepared));
        }
        [[nodiscard]] bool restore_shared_checkpoint_state(
            const CameraPoseSharedCheckpointState& state, bool scene_poses_from_checkpoint = true) {
            return offsets_.restore_shared_checkpoint_state(state, scene_poses_from_checkpoint);
        }
        [[nodiscard]] bool reports_at(int iteration) const;
        [[nodiscard]] std::string summary(int iteration) const;
        // One row per photograph: updates, move and turn, with their world-axis components.
        [[nodiscard]] lfs::Status write_table(const std::filesystem::path& path) const;

    private:
        [[nodiscard]] float rate(int iteration) const;
        [[nodiscard]] float rate_for_camera(const lfs::core::Camera& camera, int iteration) const;

        CameraPoseOffsets offsets_;
        int iterations_;
        int start_;
        int hold_;
        float halvings_;
        bool couple_rigs_ = false;
        float locked_max_trans_ = 0.004f;
        int last_drift_proj_iter_ = -1;
        bool final_drift_proj_done_ = false;
    };

    class BackgroundSH;
    class CalibrationCorrection;

    // Fits each held-out photograph to the frozen model, cycling through its views for a fixed number of steps, so a model trained
    // with --pose-opt is scored from where its views fit. The fit draws private copies of the cameras and compares them
    // with the pixels training would use (the dataset's masks applied); the cameras themselves move only in apply() and
    // restore(), which move R and T as commit() does.
    class RefittedCameraPoses {
    public:
        struct Settings {
            int resize_factor = 1;
            int max_width = 0;
            float lambda_dssim = 0.2f;
            bool mip_filter = false;
            // The dataset's masks, as training applies them.
            lfs::core::param::MaskMode mask_mode = lfs::core::param::MaskMode::None;
            bool invert_masks = false;
            float mask_threshold = 0.5f;
            bool use_alpha_as_mask = false;
            const BackgroundSH* skybox = nullptr;
            const CalibrationCorrection* calibration_correction = nullptr;
            bool couple_rigs = false;
            RigExtrinsicsMode rig_extrinsics_mode = RigExtrinsicsMode::Auto;
            RigLayoutConstraint rig_layout{};
            std::array<float, 3> shared_rho{0.0f, 0.0f, 0.0f};
            std::array<float, 3> shared_trans{0.0f, 0.0f, 0.0f};
            std::shared_ptr<const lfs::io::video::CubeLut> input_lut; // the photos' color conversion
        };

        RefittedCameraPoses(std::vector<core::CameraViewGroup> groups,
                            lfs::core::SplatData& model,
                            lfs::core::Tensor& background,
                            const Settings& settings);
        void apply() { offsets_.commit(fitted_); }
        void restore() { offsets_.restore_start_poses(); }

    private:
        // The fitted offset of one row (one photograph, or one coupled dual-lens rig).
        [[nodiscard]] static CameraPoseOffsets::HostState refit(
            const std::vector<CameraPoseOffsets::MemberPhoto>& members,
            lfs::core::SplatData& model,
            lfs::core::Tensor& background,
            const Settings& settings);

        CameraPoseOffsets offsets_;
        CameraPoseOffsets::HostState fitted_;
    };

    // Export refined poses using the on-disk COLMAP model or the original image cameras from a SLAM handoff.
    [[nodiscard]] lfs::Status write_scene_cameras_colmap(
        const lfs::core::Scene& scene,
        const std::filesystem::path& dataset_path,
        const std::filesystem::path& output_sparse_path,
        bool colmap_from_scene = false);

} // namespace lfs::training
