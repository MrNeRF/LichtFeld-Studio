/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/training/ops/pose.hpp"

#include "core/camera_views.hpp"
#include "core/error.hpp"
#include "core/image_loader.hpp"
#include "core/parameters.hpp"
#include "core/tensor.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::core {
    class Scene;
    class SplatData;
} // namespace lfs::core

namespace lfs::training {

    struct FastGSFusedExtraGradients;

    // A pose offset per photograph (or coupled rigid multi-lens rig) from its pose at construction, refined by Adam from
    // the rasterizer's camera gradient (lfs/training/camera_pose_math.hpp). After each step the camera draws its refined pose;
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
            uint8_t lens_slot = 0; // 0 = owner, 1 = elastic secondary, 2 = fixed secondary
        };

        explicit CameraPoseOffsets(std::vector<core::CameraViewGroup> groups,
                                   bool couple_rigs = false,
                                   std::array<float, 3> initial_shared_rho = {0.0f, 0.0f, 0.0f},
                                   std::array<float, 3> initial_shared_trans = {0.0f, 0.0f, 0.0f});

        [[nodiscard]] const std::vector<core::CameraViewGroup>& groups() const { return groups_; }
        [[nodiscard]] const std::vector<std::vector<MemberPhoto>>& row_members() const { return members_; }
        [[nodiscard]] bool is_rig_coupled() const { return rigid_coupled_; }
        [[nodiscard]] size_t coupled_rig_count() const { return coupled_rig_count_; }
        [[nodiscard]] size_t photograph_count() const { return photograph_count_; }
        // Where the next backward writes the camera gradient.
        [[nodiscard]] auto& grad_w2c() { return grad_w2c_; }
        [[nodiscard]] auto& grad_cam_position() { return grad_cam_position_; }

        // One Adam step of the drawn camera's photograph (or coupled rig).
        void step(const core::Camera& camera, float lr_rotation, float lr_translation,
                  float lr_shared_rot = 0.0f, float lr_shared_trans = 0.0f, float lr_sec_trans = 0.0f);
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
        size_t coupled_rig_count_ = 0;
        size_t photograph_count_ = 0;
        std::unordered_map<int, DrawIndex> draw_of_uid_;
        std::vector<int> first_draw_;
        std::vector<float> rotations_host_;
        std::vector<float> lens_to_owner_host_;
        std::vector<float> draw_offset_host_;
        std::vector<uint8_t> draw_lens_slot_host_;
        std::vector<int> draw_member_idx_;
        void set_row_pose(size_t row, const float* owner_pose, const float* owner_center,
                          const float* shared_rho, const float* sec_delta);
        void restore_row_pose(size_t row);
        std::vector<float> start_host_;
        const gpu_ops::PoseOps* pose_ops_ = nullptr;
        gpu_ops::PoseTensors device_;
        gpu_ops::PoseRigTensors rig_; // bound when rigid_coupled_
        // State of the host path, for devices without PoseOps.
        std::vector<float> offsets_, adam_m_, adam_v_, steps_;
        lfs::core::Tensor grad_w2c_;
        lfs::core::Tensor grad_cam_position_;
    };

    // --pose-opt: refines every training camera's pose during the run. No offset moves for the first 10% of the run
    // (or 1/15 for coupled rigs); the rate is full until hold, then halves smoothly to the end.
    class CameraPoseRefinement {
    public:
        // Every drawn view must have a resolved FastGS lens.
        static lfs::Result<std::unique_ptr<CameraPoseRefinement>> create(
            std::vector<core::CameraViewGroup> groups, int iterations, bool couple_rigs = false);
        CameraPoseRefinement(std::vector<core::CameraViewGroup> groups, int iterations, bool couple_rigs = false);

        // Asks the coming backward for the camera gradient while the rate is above zero.
        void bind_gradients(FastGSFusedExtraGradients& extra, int iteration);
        // After the backward of `camera`.
        void step(const lfs::core::Camera& camera, int iteration);
        void commit() { offsets_.commit(); }
        void restore() { offsets_.restore_start_poses(); }

        [[nodiscard]] bool is_rig_coupled() const { return offsets_.is_rig_coupled(); }
        [[nodiscard]] std::array<float, 3> shared_rho() const { return offsets_.shared_rho(); }
        [[nodiscard]] std::array<float, 3> shared_trans() const { return offsets_.shared_trans(); }
        [[nodiscard]] bool reports_at(int iteration) const;
        [[nodiscard]] std::string summary(int iteration) const;
        // One row per photograph: updates, move and turn, with their world-axis components.
        [[nodiscard]] lfs::Status write_table(const std::filesystem::path& path) const;

    private:
        [[nodiscard]] float rate(int iteration) const;

        CameraPoseOffsets offsets_;
        int iterations_;
        int start_;
        int hold_;
        float halvings_;
        bool couple_rigs_ = false;
    };

    class BackgroundSH;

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
            bool couple_rigs = false;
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
