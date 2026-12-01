/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "camera_pose_refinement.hpp"
#include "background_sh.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "io/cache_image_loader.hpp"
#include "io/formats/colmap.hpp"
#include "kernels/camera_pose.hpp"
#include "kernels/camera_pose_math.hpp"
#include "kernels/image_kernels.hpp"
#include "losses/photometric_loss.hpp"
#include "metrics/eval_mask.hpp"
#include "rasterization/fast_rasterizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <stdexcept>

namespace lfs::training {

    namespace {
        using lfs::core::Device;
        using lfs::core::Tensor;

        constexpr double kRadToDeg = 57.295779513082321;
        // Adam step size per camera update at full rate.
        constexpr float kRotationLr = static_cast<float>(0.01 / kRadToDeg);
        constexpr float kTranslationLr = 5e-4f;
        constexpr float kHalvings = 7.0f;
        constexpr int kRefitSteps = 200;

        float pose_rate(const int iteration, const int start, const int hold, const int last) {
            if (iteration < start || iteration > last)
                return 0.0f;
            if (iteration <= hold)
                return 1.0f;
            const float half_life = std::max(1.0f, static_cast<float>(last - hold) / kHalvings);
            return std::exp2(-static_cast<float>(iteration - hold) / half_life);
        }

        // W0^T v: a vector in the start camera's axes, in world axes.
        std::array<double, 3> to_world(const float* w2c0, const float* v) {
            std::array<double, 3> out{};
            for (int j = 0; j < 3; ++j)
                out[j] = double(w2c0[j]) * v[0] + double(w2c0[4 + j]) * v[1] + double(w2c0[8 + j]) * v[2];
            return out;
        }

        double norm3(const float* v) {
            return std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + double(v[2]) * v[2]);
        }

        lfs::Error pose_error(const lfs::ErrorCode code, std::string message, const lfs::core::SourceSite site) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Training,
                .user_message = message,
                .detail = std::move(message),
                .detection = site,
            });
        }

        // Moves the camera to the row-major 4x4 world-to-camera pose w2c.
        void set_camera_pose(lfs::core::Camera& camera, const float* w2c, cudaStream_t stream, const float* centre) {
            camera.set_pose(
                Tensor::from_vector({w2c[0], w2c[1], w2c[2], w2c[4], w2c[5], w2c[6], w2c[8], w2c[9], w2c[10]}, {3, 3},
                                    Device::CPU),
                Tensor::from_vector({w2c[3], w2c[7], w2c[11]}, {3}, Device::CPU), stream, centre);
        }

        // The photograph of `camera` as training fits it: the target on the drawn grid, and a [H, W] weight that is zero
        // where the dataset's masks (mask files, or alpha as mask) leave pixels out. With alpha and no mask mode the
        // target is composited over the background, as the training target is.
        std::pair<Tensor, Tensor> load_target(lfs::core::Camera& camera, const Tensor& background,
                                              const RefittedCameraPoses::Settings& settings) {
            using lfs::core::param::MaskMode;
            const bool undistort = camera.is_undistort_prepared();
            auto target = lfs::io::CacheLoader::getInstance().load_cached_image(
                camera.image_path(),
                lfs::io::LoadParams{
                    .resize_factor = settings.resize_factor,
                    .max_width = settings.max_width,
                    .cuda_stream = lfs::core::getCurrentCUDAStream(),
                    .undistort = undistort ? &camera.undistort_params() : nullptr,
                    // Held-out photographs stay out of the image cache the training images use.
                    .skip_blob_cache = true,
                });
            if (target.device() != Device::CUDA)
                target = target.to(Device::CUDA);
            const MetricsMaskLoadConfig masks{
                .resize_factor = settings.resize_factor,
                .max_width = settings.max_width,
                .invert_masks = settings.invert_masks,
                .mask_threshold = settings.mask_threshold,
                .mask_mode = settings.mask_mode,
                .apply_undistortion = undistort,
                .replace_gt_image = false,
            };
            const bool alpha = settings.use_alpha_as_mask && camera.has_alpha();
            Tensor weight;
            if (settings.mask_mode == MaskMode::Segment || settings.mask_mode == MaskMode::Ignore ||
                settings.mask_mode == MaskMode::SegmentAndIgnore) {
                weight = load_eval_mask(&camera, target, alpha, masks);
                if (weight.is_valid())
                    weight = weight.to(lfs::core::DataType::Float32);
            } else if (settings.mask_mode == MaskMode::None && alpha) {
                target = kernels::composite_over_background(target, load_eval_alpha(camera, masks), background);
            }
            return {std::move(target), std::move(weight)};
        }

        struct Spread {
            double median = 0.0, p90 = 0.0, max = 0.0;
        };
        Spread spread(std::vector<double> v) {
            if (v.empty())
                return {};
            std::sort(v.begin(), v.end());
            return {v[v.size() / 2], v[std::min(v.size() - 1, v.size() * 9 / 10)], v.back()};
        }
    } // namespace

    CameraPoseOffsets::CameraPoseOffsets(std::vector<core::CameraViewGroup> groups)
        : groups_(std::move(groups)) {
        const size_t rows = groups_.size();
        size_t max_draws = 0;
        start_host_.reserve(rows * 16);
        constexpr std::array<float, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
        for (size_t row = 0; row < rows; ++row) {
            const auto& [owner, drawn] = groups_[row];
            const auto w2c = owner->world_view_transform().cpu().contiguous().to_vector();
            if (w2c.size() != 16)
                throw std::runtime_error(std::format("camera '{}' has no 4x4 world-to-camera transform", owner->image_name()));
            start_host_.insert(start_host_.end(), w2c.begin(), w2c.end());
            first_draw_.push_back(static_cast<int>(rotations_host_.size() / 9));
            max_draws = std::max(max_draws, drawn.size());
            for (const auto& camera : drawn) {
                draw_of_uid_.emplace(camera->uid(), DrawIndex{static_cast<int>(row), static_cast<int>(rotations_host_.size() / 9)});
                const float* rotation = camera == owner ? identity.data() : camera->undistort_params().view_rotation;
                rotations_host_.insert(rotations_host_.end(), rotation, rotation + 9);
            }
        }
        start_ = Tensor::from_vector(start_host_, {rows, 16}, Device::CUDA);
        rotations_ = Tensor::from_vector(rotations_host_, {rotations_host_.size() / 9, 9}, Device::CUDA);
        offsets_ = Tensor::zeros({rows, 6}, Device::CUDA);
        adam_m_ = Tensor::zeros({rows, 6}, Device::CUDA);
        adam_v_ = Tensor::zeros({rows, 6}, Device::CUDA);
        steps_ = Tensor::zeros({rows}, Device::CUDA);
        grad_w2c_ = Tensor::zeros({16}, Device::CUDA);
        grad_cam_position_ = Tensor::zeros({3}, Device::CUDA);
        refined_w2c_ = Tensor::zeros({max_draws, 16}, Device::CUDA);
        refined_cam_position_ = Tensor::zeros({3}, Device::CUDA);
    }

    void CameraPoseOffsets::step(const core::Camera& camera, const float lr_rotation, const float lr_translation,
                                 cudaStream_t stream) {
        const auto it = draw_of_uid_.find(camera.uid());
        if (it == draw_of_uid_.end())
            throw std::logic_error(std::format("camera '{}' has no pose offset", camera.image_name()));
        const auto [row, draw] = it->second;
        const auto& drawn = groups_[row].drawn;
        kernels::CameraPoseAdamStep adam;
        adam.row = row;
        adam.draw = draw;
        adam.first_draw = first_draw_[row];
        adam.draw_count = static_cast<int>(drawn.size());
        adam.lr_rotation = lr_rotation;
        adam.lr_translation = lr_translation;
        stream = stream ? stream : core::getCurrentCUDAStream();
        kernels::launch_camera_pose_adam_step(
            start_.ptr<float>(), offsets_.ptr<float>(), adam_m_.ptr<float>(), adam_v_.ptr<float>(), steps_.ptr<float>(),
            rotations_.ptr<float>(), grad_w2c_.ptr<float>(), grad_cam_position_.ptr<float>(), refined_w2c_.ptr<float>(),
            refined_cam_position_.ptr<float>(), adam, stream);
        for (size_t i = 0; i < drawn.size(); ++i)
            drawn[i]->set_device_pose(refined_w2c_.ptr<float>() + 16 * i, refined_cam_position_.ptr<float>(), stream);
        stream_ = stream;
    }

    CameraPoseOffsets::HostState CameraPoseOffsets::download() const {
        LFS_CUDA_TRY(cudaStreamSynchronize(stream_), stream_, "camera pose download");
        HostState state{offsets_.cpu().to_vector(), steps_.cpu().to_vector()};
        state.offsets.resize(groups_.size() * 6);
        state.steps.resize(groups_.size());
        return state;
    }

    void CameraPoseOffsets::set_row_pose(size_t row, const float* pose) {
        const auto& [owner, drawn] = groups_[row];
        float centre[3];
        for (int j = 0; j < 3; ++j)
            centre[j] = -(pose[j] * pose[3] + pose[4 + j] * pose[7] + pose[8 + j] * pose[11]);
        set_camera_pose(*owner, pose, stream_, centre);
        for (size_t i = 0; i < drawn.size(); ++i) {
            if (drawn[i] == owner)
                continue;
            float view_pose[16];
            camera_pose::rotate_rows<true>(rotations_host_.data() + 9 * (first_draw_[row] + i), pose, view_pose);
            set_camera_pose(*drawn[i], view_pose, stream_, centre);
        }
    }

    void CameraPoseOffsets::commit() {
        commit(download());
    }

    void CameraPoseOffsets::commit(const HostState& state) {
        for (size_t row = 0; row < groups_.size(); ++row) {
            const float* off = state.offsets.data() + 6 * row;
            if (state.steps[row] == 0.0f)
                continue;
            float w2c[16], centre[3];
            camera_pose::compose(start_pose(static_cast<int>(row)), off, w2c, centre);
            set_row_pose(row, w2c);
        }
    }

    void CameraPoseOffsets::restore_start_poses() {
        LFS_CUDA_TRY(cudaStreamSynchronize(stream_), stream_, "camera pose restore");
        for (size_t row = 0; row < groups_.size(); ++row)
            set_row_pose(row, start_pose(static_cast<int>(row)));
    }

    lfs::Result<std::unique_ptr<CameraPoseRefinement>> CameraPoseRefinement::create(
        std::vector<core::CameraViewGroup> groups, const int iterations) {
        if (groups.empty())
            return pose_error(lfs::ErrorCode::FailedPrecondition, "--pose-opt: there are no training cameras",
                              LFS_SOURCE_SITE_CURRENT());
        for (const auto& group : groups) {
            for (const auto& camera : group.drawn) {
                if (camera->camera_model_type() != core::CameraModelType::PINHOLE && !camera->is_undistort_prepared())
                    return pose_error(lfs::ErrorCode::Unsupported,
                                      std::format("--pose-opt needs pinhole cameras or --undistort ('{}' is not a pinhole camera)",
                                                  camera->image_name()),
                                      LFS_SOURCE_SITE_CURRENT());
            }
        }
        return std::make_unique<CameraPoseRefinement>(std::move(groups), iterations);
    }

    CameraPoseRefinement::CameraPoseRefinement(std::vector<core::CameraViewGroup> groups,
                                               const int iterations)
        : offsets_(std::move(groups)),
          iterations_(iterations),
          start_(iterations / 10),
          hold_(iterations / 2) {
        LOG_INFO("Pose refinement: {} training cameras, from iteration {}, full rate until {}, 1/128 of it at {}",
                 offsets_.groups().size(), start_, hold_, iterations_);
    }

    float CameraPoseRefinement::rate(const int iteration) const {
        return pose_rate(iteration, start_, hold_, iterations_);
    }

    void CameraPoseRefinement::bind_gradients(FastGSFusedExtraGradients& extra, const int iteration) {
        if (rate(iteration) <= 0.0f)
            return;
        extra.grad_w2c = offsets_.grad_w2c();
        extra.grad_cam_position = offsets_.grad_cam_position();
    }

    void CameraPoseRefinement::step(const lfs::core::Camera& camera, const int iteration, cudaStream_t stream) {
        const float r = rate(iteration);
        if (r <= 0.0f)
            return;
        offsets_.step(camera, kRotationLr * r, kTranslationLr * r, stream);
    }

    bool CameraPoseRefinement::reports_at(const int iteration) const {
        return iteration >= start_ && (iteration == iterations_ || iteration % std::max(1, iterations_ / 15) == 0);
    }

    std::string CameraPoseRefinement::summary(const int iteration) const {
        const auto state = offsets_.download();
        std::vector<double> moves, turns;
        for (size_t row = 0; row < offsets_.groups().size(); ++row) {
            if (state.steps[row] <= 0.0f)
                continue;
            const float* off = state.offsets.data() + 6 * row;
            turns.push_back(norm3(off) * kRadToDeg);
            moves.push_back(norm3(off + 3));
        }
        const auto move = spread(moves);
        const auto turn = spread(turns);
        return std::format("Pose refinement at {}: rate x{:.3g}, {} of {} cameras updated; move median {:.5f} / p90 {:.5f} / "
                           "max {:.5f} units, turn median {:.4f} / p90 {:.4f} / max {:.4f} deg",
                           iteration, rate(iteration), moves.size(), offsets_.groups().size(), move.median, move.p90,
                           move.max, turn.median, turn.p90, turn.max);
    }

    lfs::Status CameraPoseRefinement::write_table(const std::filesystem::path& path) const {
        const auto state = offsets_.download();
        if (path.has_parent_path()) {
            std::error_code dir_ec;
            lfs::core::native_fs::create_directories(path.parent_path(), dir_ec);
        }
        std::ofstream out;
        if (!lfs::core::open_file_for_write(path, std::ios::out | std::ios::binary, out))
            return lfs::Status::failure(pose_error(lfs::ErrorCode::PermissionDenied,
                                                   std::format("cannot write '{}'", lfs::core::path_to_utf8(path)),
                                                   LFS_SOURCE_SITE_CURRENT()));
        out << "name\tupdates\tmove_units\tturn_deg\tmove_x\tmove_y\tmove_z\tturn_x_deg\tturn_y_deg\tturn_z_deg\n";
        for (size_t row = 0; row < offsets_.groups().size(); ++row) {
            const float* off = state.offsets.data() + 6 * row;
            const float* start = offsets_.start_pose(static_cast<int>(row));
            const auto move = to_world(start, off + 3);
            const auto turn = to_world(start, off);
            out << std::format("{}\t{:.0f}\t{:.7f}\t{:.6f}\t{:.7f}\t{:.7f}\t{:.7f}\t{:.6f}\t{:.6f}\t{:.6f}\n",
                               offsets_.groups()[row].photograph->image_name(), state.steps[row], norm3(off + 3),
                               norm3(off) * kRadToDeg, move[0], move[1], move[2], turn[0] * kRadToDeg,
                               turn[1] * kRadToDeg, turn[2] * kRadToDeg);
        }
        if (!out)
            return lfs::Status::failure(pose_error(lfs::ErrorCode::DataLoss,
                                                   std::format("writing '{}' failed", lfs::core::path_to_utf8(path)),
                                                   LFS_SOURCE_SITE_CURRENT()));
        return {};
    }

    RefittedCameraPoses::RefittedCameraPoses(std::vector<core::CameraViewGroup> groups,
                                             lfs::core::SplatData& model,
                                             lfs::core::Tensor& background,
                                             const Settings& settings)
        : offsets_(std::move(groups)) {
        for (const auto& group : offsets_.groups()) {
            const auto row = refit(group, model, background, settings);
            fitted_.offsets.insert(fitted_.offsets.end(), row.offsets.begin(), row.offsets.end());
            fitted_.steps.insert(fitted_.steps.end(), row.steps.begin(), row.steps.end());
        }
    }

    CameraPoseOffsets::HostState RefittedCameraPoses::refit(const core::CameraViewGroup& group,
                                                            lfs::core::SplatData& model,
                                                            lfs::core::Tensor& background,
                                                            const Settings& settings) {
        // The steps move the device pose of the cameras they draw, so they draw private copies: the scene's cameras,
        // which the viewer reads, keep their poses until apply().
        core::CameraViewGroup copies{.photograph = group.photograph, .drawn = {}};
        std::vector<Tensor> targets, weights;
        for (const auto& camera : group.drawn) {
            auto copy = std::make_shared<lfs::core::Camera>(*camera, camera->world_view_transform().clone());
            if (!copy->image_size_loaded())
                copy->load_image_size(settings.resize_factor, settings.max_width);
            auto [target, weight] = load_target(*camera, background, settings);
            if (weight.is_valid() && (weight.ndim() != 2 || weight.shape()[0] != target.shape()[1] ||
                                      weight.shape()[1] != target.shape()[2]))
                throw std::runtime_error(std::format("the mask of '{}' does not match its image", camera->image_name()));
            targets.push_back(std::move(target));
            weights.push_back(std::move(weight));
            if (camera == group.photograph)
                copies.photograph = copy;
            copies.drawn.push_back(std::move(copy));
        }
        CameraPoseOffsets offsets({std::move(copies)});
        const auto& drawn = offsets.groups().front().drawn;
        losses::PhotometricLoss loss;
        Tensor skybox_bg;
        for (int k = 0; k < kRefitSteps; ++k) {
            const auto draw = k % drawn.size();
            auto& camera = *drawn[draw];
            const auto& target = targets[draw];
            const auto& weight = weights[draw];
            Tensor bg_image;
            if (settings.skybox &&
                !(settings.mask_mode == lfs::core::param::MaskMode::None &&
                  settings.use_alpha_as_mask && camera.has_alpha())) {
                settings.skybox->render(camera, skybox_bg);
                bg_image = skybox_bg;
            }
            auto forward = fast_rasterize_forward(camera, model, background, 0, 0, 0, 0, settings.mip_filter, bg_image,
                                                  /*render_normal=*/false, /*render_depth=*/false,
                                                  /*dilation_scale=*/1.0f, /*update_screen_share=*/false);
            if (!forward)
                throw std::runtime_error(std::format("refit render of '{}' failed: {}", camera.image_name(),
                                                     lfs::format_for_developer(forward.error())));
            auto& [output, ctx] = *forward;
            Tensor grad_image;
            if (weight.is_valid()) {
                // Pixels the masks leave out carry no weight, as in training.
                output.image.sync_to_stream(lfs::core::getCurrentCUDAStream());
                auto& workspace = loss.arena().masked_fused();
                auto [value, loss_ctx] = kernels::masked_fused_l1_ssim_forward(output.image, target, weight,
                                                                               settings.lambda_dssim, workspace);
                grad_image = kernels::masked_fused_l1_ssim_backward(loss_ctx, workspace);
                if (grad_image.ndim() == 4)
                    grad_image = grad_image.squeeze(0);
            } else {
                auto photometric = loss.forward(output.image, target, {.lambda_dssim = settings.lambda_dssim});
                if (!photometric)
                    throw std::runtime_error(std::format("refit loss of '{}' failed: {}", camera.image_name(),
                                                         photometric.error()));
                grad_image = photometric->second.grad_image;
            }
            const cudaStream_t backward_stream = ctx.forward_ctx.stream;
            fast_rasterize_camera_backward(ctx, grad_image, model, offsets.grad_w2c(), offsets.grad_cam_position());
            const float r = pose_rate(k, 0, kRefitSteps / 2, kRefitSteps - 1);
            offsets.step(camera, kRotationLr * r, kTranslationLr * r, backward_stream);
        }
        return offsets.download();
    }

    lfs::Status write_scene_cameras_colmap(const lfs::core::Scene& scene,
                                           const std::filesystem::path& dataset_path,
                                           const std::filesystem::path& output_sparse_path) {
        std::vector<lfs::io::ColmapCameraWriteData> cameras;
        for (const auto& camera : scene.getAllCameras()) {
            if (camera)
                cameras.push_back({.camera = camera,
                                   .data_world_transform =
                                       scene.getCameraSceneTransformByUid(camera->uid()).value_or(glm::mat4(1.0f))});
        }
        glm::mat4 points_transform(1.0f);
        for (const auto* node : scene.getNodes()) {
            if (node && node->type == lfs::core::NodeType::DATASET) {
                points_transform = scene.getWorldTransform(node->id);
                break;
            }
        }
        auto written = lfs::io::write_colmap_reconstruction(dataset_path, output_sparse_path, cameras, nullptr,
                                                            points_transform);
        if (!written)
            return lfs::Status::failure(lfs::io::to_lfs_error(written.error(), LFS_SOURCE_SITE_CURRENT()));
        return {};
    }

} // namespace lfs::training
