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
#include <cstring>
#include <format>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace lfs::training {

    namespace {
        using lfs::core::Device;
        using lfs::core::Tensor;

        constexpr double kRadToDeg = 57.295779513082321;
        // Adam step size per camera update at full rate.
        constexpr float kRotationLr = static_cast<float>(0.01 / kRadToDeg);
        constexpr float kTranslationLr = 5e-4f;
        constexpr float kSharedRotLr = static_cast<float>(0.0002 / kRadToDeg);
        constexpr float kRigidSharedRotLr = static_cast<float>(0.001 / kRadToDeg);
        constexpr float kMaxSharedRotRad = static_cast<float>(0.5 / kRadToDeg);
        constexpr float kSharedTransLr = 1.5e-5f;
        constexpr float kRigidSharedTransLr = 1.0e-4f;
        constexpr float kMaxSharedTransMeters = 0.015f;
        constexpr float kMaxRigidSharedTransMeters = 0.05f;
        constexpr float kSecTransLrScale = 0.5f;
        constexpr float kMaxSecTransMeters = 0.006f;
        constexpr float kSecTransSpring = 0.005f;
        // Per shared calibration update at full rate. Keep equilibrium (LR / spring) well above
        // the 50 mm / 0.5 deg hard clamps so physical rig recovery converges cleanly without bias.
        constexpr float kRigidSharedSpring = 2.0e-5f;
        constexpr float kDefaultHalvings = 7.0f;
        constexpr int kRefitSteps = 200;
        constexpr double kMaxRigBaselineMeters = 0.5;
        constexpr double kMaxRigOffsetDeviationMeters = 0.005;
        constexpr double kMaxRigRotDeviationDeg = 0.25;

        float pose_rate(const int iteration, const int start, const int hold, const int last,
                        const float halvings = kDefaultHalvings) {
            if (iteration < start || iteration > last)
                return 0.0f;
            if (iteration <= hold)
                return 1.0f;
            const float half_life = std::max(1.0f, static_cast<float>(last - hold) / halvings);
            return std::exp2(-static_cast<float>(iteration - hold) / half_life);
        }

        std::array<float, 3> pose_center(const float* w2c) {
            std::array<float, 3> c{};
            for (int j = 0; j < 3; ++j)
                c[j] = -(w2c[j] * w2c[3] + w2c[4 + j] * w2c[7] + w2c[8 + j] * w2c[11]);
            return c;
        }

        // Log map of SO(3): returns theta such that exp(+[theta]x) = R (row-major 3x3).
        std::array<double, 3> so3_log(const double R[9]) {
            const double cos_th = std::clamp((R[0] + R[4] + R[8] - 1.0) * 0.5, -1.0, 1.0);
            const double th = std::acos(cos_th);
            const double v[3] = {R[7] - R[5], R[2] - R[6], R[3] - R[1]};
            if (th < 1e-6) {
                const double s = 0.5 * (1.0 + th * th / 6.0);
                return {s * v[0], s * v[1], s * v[2]};
            }
            const double sin_th = std::sin(th);
            if (sin_th > 1e-6) {
                const double s = th / (2.0 * sin_th);
                return {s * v[0], s * v[1], s * v[2]};
            }
            // Fallback near pi.
            const double ax = std::sqrt(std::max(0.0, (R[0] + 1.0) * 0.5));
            const double ay = std::sqrt(std::max(0.0, (R[4] + 1.0) * 0.5));
            const double az = std::sqrt(std::max(0.0, (R[8] + 1.0) * 0.5));
            return {th * (v[0] < 0.0 ? -ax : ax), th * (v[1] < 0.0 ? -ay : ay), th * (v[2] < 0.0 ? -az : az)};
        }

        // Computes R_21 = W1 W2^T (lens2 -> lens1) and o_2 = W1 (c2 - c1) in lens1 frame.
        bool compute_relative_lens_transform(const float w2c1[16], const float w2c2[16],
                                             std::array<float, 9>& R_21_out, std::array<float, 3>& o_2_out) {
            double W1[9], W2[9], b1[3], b2[3];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    W1[r * 3 + c] = static_cast<double>(w2c1[r * 4 + c]);
                    W2[r * 3 + c] = static_cast<double>(w2c2[r * 4 + c]);
                }
                b1[r] = static_cast<double>(w2c1[r * 4 + 3]);
                b2[r] = static_cast<double>(w2c2[r * 4 + 3]);
            }
            double c1[3] = {0.0, 0.0, 0.0};
            double c2[3] = {0.0, 0.0, 0.0};
            for (int j = 0; j < 3; ++j) {
                for (int r = 0; r < 3; ++r) {
                    c1[j] -= W1[r * 3 + j] * b1[r];
                    c2[j] -= W2[r * 3 + j] * b2[r];
                }
            }
            double dc[3] = {c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]};
            double o[3] = {0.0, 0.0, 0.0};
            for (int r = 0; r < 3; ++r)
                o[r] = W1[r * 3 + 0] * dc[0] + W1[r * 3 + 1] * dc[1] + W1[r * 3 + 2] * dc[2];
            const double baseline = std::sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
            if (!std::isfinite(baseline) || baseline > kMaxRigBaselineMeters)
                return false;

            double R[9];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    R[r * 3 + c] = W1[r * 3 + 0] * W2[c * 3 + 0] +
                                   W1[r * 3 + 1] * W2[c * 3 + 1] +
                                   W1[r * 3 + 2] * W2[c * 3 + 2];
                }
            }
            // Check raw orthogonality before Gram-Schmidt polish.
            double ortho_err = 0.0;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const double dot = R[i * 3 + 0] * R[j * 3 + 0] + R[i * 3 + 1] * R[j * 3 + 1] +
                                       R[i * 3 + 2] * R[j * 3 + 2];
                    const double diff = dot - (i == j ? 1.0 : 0.0);
                    ortho_err += diff * diff;
                }
            }
            if (!std::isfinite(ortho_err) || ortho_err > 1e-3)
                return false;

            // Row-wise Gram-Schmidt polish for exact SO(3).
            double r0[3] = {R[0], R[1], R[2]};
            const double n0 = std::sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
            if (n0 < 1e-8)
                return false;
            for (int j = 0; j < 3; ++j)
                r0[j] /= n0;
            const double d01 = R[3] * r0[0] + R[4] * r0[1] + R[5] * r0[2];
            double r1[3] = {R[3] - d01 * r0[0], R[4] - d01 * r0[1], R[5] - d01 * r0[2]};
            const double n1 = std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
            if (n1 < 1e-8)
                return false;
            for (int j = 0; j < 3; ++j)
                r1[j] /= n1;
            const double r2[3] = {
                r0[1] * r1[2] - r0[2] * r1[1],
                r0[2] * r1[0] - r0[0] * r1[2],
                r0[0] * r1[1] - r0[1] * r1[0],
            };
            for (int j = 0; j < 3; ++j) {
                R_21_out[j] = static_cast<float>(r0[j]);
                R_21_out[3 + j] = static_cast<float>(r1[j]);
                R_21_out[6 + j] = static_cast<float>(r2[j]);
                o_2_out[j] = static_cast<float>(o[j]);
            }
            return true;
        }

        double rotation_diff_deg(const std::array<float, 9>& A, const std::array<float, 9>& B) {
            double tr = 0.0;
            for (int i = 0; i < 9; ++i)
                tr += static_cast<double>(A[i]) * static_cast<double>(B[i]);
            return std::acos(std::clamp((tr - 1.0) * 0.5, -1.0, 1.0)) * kRadToDeg;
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
                    .input_lut = settings.input_lut,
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

    std::vector<std::pair<size_t, size_t>> dual_lens_pairs(
        size_t count, const std::function<std::string_view(size_t)>& image_name) {
        struct Slots {
            std::optional<size_t> first, second;
        };
        std::unordered_map<std::string_view, Slots> frames;
        for (size_t i = 0; i < count; ++i) {
            auto stem = image_name(i);
            const auto start = stem.find_last_of("/\\") + 1;
            const auto dot = stem.find_last_of('.');
            if (dot > start)
                stem = stem.substr(0, dot);
            constexpr size_t suffix = std::string_view("_lens1").size();
            if (stem.size() <= start + suffix || !(stem.ends_with("_lens1") || stem.ends_with("_lens2")))
                continue;
            auto& frame = frames[stem.substr(0, stem.size() - suffix)];
            auto& slot = stem.back() == '1' ? frame.first : frame.second;
            if (!slot)
                slot = i;
        }
        std::vector<std::pair<size_t, size_t>> pairs;
        for (const auto& [name, frame] : frames)
            if (frame.first && frame.second)
                pairs.emplace_back(*frame.first, *frame.second);
        return pairs;
    }

    CameraPoseOffsets::CameraPoseOffsets(std::vector<core::CameraViewGroup> groups,
                                         const bool couple_rigs,
                                         const std::array<float, 3> initial_shared_rho,
                                         const std::array<float, 3> initial_shared_trans,
                                         const RigExtrinsicsMode rig_extrinsics_mode)
        : rig_extrinsics_mode_(rig_extrinsics_mode) {
        constexpr std::array<float, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
        photograph_count_ = groups.size();

        // Extract verbatim start poses for every input photograph.
        std::vector<std::array<float, 16>> input_poses(groups.size());
        std::vector<std::array<float, 3>> input_centers(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto& owner = groups[i].photograph;
            const auto w2c = owner->world_view_transform().cpu().contiguous().to_vector();
            if (w2c.size() != 16)
                throw std::runtime_error(std::format("camera '{}' has no 4x4 world-to-camera transform", owner->image_name()));
            std::copy_n(w2c.begin(), 16, input_poses[i].begin());
            input_centers[i] = pose_center(input_poses[i].data());
        }

        // Optional rigid dual-lens pairing (strictly within the provided groups — never cross-split).
        struct CandidatePair {
            size_t idx1 = 0;
            size_t idx2 = 0;
            std::array<float, 9> R_21{};
            std::array<float, 3> o_2{};
        };
        std::vector<int> paired_partner(groups.size(), -1);
        std::vector<bool> absorbed_as_secondary(groups.size(), false);
        std::unordered_map<size_t, CandidatePair> accepted_pairs;

        if (couple_rigs && groups.size() >= 2) {
            const auto pairs = dual_lens_pairs(groups.size(), [&](size_t i) -> std::string_view {
                return groups[i].photograph->image_name();
            });
            std::vector<CandidatePair> candidates;
            for (auto [first, second] : pairs) {
                CandidatePair cand{.idx1 = first, .idx2 = second};
                if (compute_relative_lens_transform(input_poses[cand.idx1].data(), input_poses[cand.idx2].data(),
                                                    cand.R_21, cand.o_2)) {
                    candidates.push_back(cand);
                }
            }

            if (candidates.size() == 1) {
                const auto& c = candidates.front();
                paired_partner[c.idx1] = static_cast<int>(c.idx2);
                absorbed_as_secondary[c.idx2] = true;
                accepted_pairs.emplace(c.idx1, c);
            } else if (candidates.size() >= 2) {
                std::array<double, 3> med_o{};
                for (int axis = 0; axis < 3; ++axis) {
                    std::vector<double> vals;
                    vals.reserve(candidates.size());
                    for (const auto& c : candidates)
                        vals.push_back(c.o_2[axis]);
                    std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
                    med_o[axis] = vals[vals.size() / 2];
                }
                size_t ref_idx = 0;
                double best_dist2 = 1e30;
                for (size_t k = 0; k < candidates.size(); ++k) {
                    const double dx = candidates[k].o_2[0] - med_o[0];
                    const double dy = candidates[k].o_2[1] - med_o[1];
                    const double dz = candidates[k].o_2[2] - med_o[2];
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_dist2) {
                        best_dist2 = d2;
                        ref_idx = k;
                    }
                }
                const auto ref_R = candidates[ref_idx].R_21;
                for (const auto& c : candidates) {
                    const double dx = c.o_2[0] - med_o[0];
                    const double dy = c.o_2[1] - med_o[1];
                    const double dz = c.o_2[2] - med_o[2];
                    const double o_dev = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double r_dev = rotation_diff_deg(c.R_21, ref_R);
                    if (o_dev <= kMaxRigOffsetDeviationMeters && r_dev <= kMaxRigRotDeviationDeg) {
                        paired_partner[c.idx1] = static_cast<int>(c.idx2);
                        absorbed_as_secondary[c.idx2] = true;
                        accepted_pairs.emplace(c.idx1, c);
                    }
                }
            }
        }

        coupled_rig_count_ = accepted_pairs.size();
        rigid_coupled_ = (coupled_rig_count_ > 0);

        // Build final rows (preserving deterministic order of primary photographs).
        groups_.reserve(groups.size() - coupled_rig_count_);
        members_.reserve(groups.size() - coupled_rig_count_);
        for (size_t i = 0; i < groups.size(); ++i) {
            if (absorbed_as_secondary[i])
                continue;
            core::CameraViewGroup row_group;
            row_group.photograph = groups[i].photograph;
            row_group.drawn = groups[i].drawn;

            std::vector<MemberPhoto> row_members;
            row_members.push_back(MemberPhoto{
                .photograph = groups[i].photograph,
                .drawn = groups[i].drawn,
                .start_pose = input_poses[i],
                .start_center = input_centers[i],
                .lens_to_owner = identity,
                .offset_in_owner = {0.0f, 0.0f, 0.0f},
                .lens_slot = 0u,
            });

            if (paired_partner[i] >= 0) {
                const size_t j = static_cast<size_t>(paired_partner[i]);
                const auto& pair = accepted_pairs.at(i);
                const auto native = [](const auto& group) {
                    return std::ranges::any_of(group.drawn, [](const auto& camera) {
                        return renders_through_calibrated_lens(*camera);
                    });
                };
                const bool is_native = native(groups[i]) || native(groups[j]);
                uint8_t sec_slot = 1u;
                switch (rig_extrinsics_mode_) {
                case RigExtrinsicsMode::Locked:
                    sec_slot = 2u;
                    break;
                case RigExtrinsicsMode::RigidSharedOnly:
                    sec_slot = 3u;
                    break;
                case RigExtrinsicsMode::Elastic:
                    sec_slot = 1u;
                    break;
                case RigExtrinsicsMode::Auto:
                default:
                    sec_slot = is_native ? 2u : 1u;
                    break;
                }
                row_group.drawn.insert(row_group.drawn.end(), groups[j].drawn.begin(), groups[j].drawn.end());
                row_members.push_back(MemberPhoto{
                    .photograph = groups[j].photograph,
                    .drawn = groups[j].drawn,
                    .start_pose = input_poses[j],
                    .start_center = input_centers[j],
                    .lens_to_owner = pair.R_21,
                    .offset_in_owner = pair.o_2,
                    .lens_slot = sec_slot,
                });
            }

            groups_.push_back(std::move(row_group));
            members_.push_back(std::move(row_members));
        }

        const size_t rows = groups_.size();
        last_synced_revision_.resize(rows);
        if (initial_shared_rho != std::array<float, 3>{} || initial_shared_trans != std::array<float, 3>{})
            ++shared_revision_;
        size_t max_draws = 1;
        start_host_.reserve(rows * 16);
        for (size_t row = 0; row < rows; ++row) {
            const auto& row_members = members_[row];
            const auto& owner_pose = row_members[0].start_pose;
            start_host_.insert(start_host_.end(), owner_pose.begin(), owner_pose.end());
            first_draw_.push_back(static_cast<int>(rotations_host_.size() / 9));
            max_draws = std::max(max_draws, groups_[row].drawn.size());

            for (size_t m_idx = 0; m_idx < row_members.size(); ++m_idx) {
                const auto& member = row_members[m_idx];
                for (const auto& camera : member.drawn) {
                    const int draw_idx = static_cast<int>(rotations_host_.size() / 9);
                    draw_of_uid_.emplace(camera->uid(), DrawIndex{static_cast<int>(row), draw_idx});
                    const float* rotation =
                        camera == member.photograph ? identity.data() : camera->undistort_params().view_rotation;
                    rotations_host_.insert(rotations_host_.end(), rotation, rotation + 9);
                    lens_to_owner_host_.insert(lens_to_owner_host_.end(), member.lens_to_owner.begin(),
                                               member.lens_to_owner.end());
                    draw_offset_host_.insert(draw_offset_host_.end(), member.offset_in_owner.begin(),
                                             member.offset_in_owner.end());
                    draw_lens_slot_host_.push_back(member.lens_slot);
                    draw_member_idx_.push_back(static_cast<int>(m_idx));
                }
            }
        }

        const size_t total_draws = rotations_host_.size() / 9;
        start_ = Tensor::from_vector(start_host_, {rows, 16}, Device::CUDA);
        rotations_ = Tensor::from_vector(rotations_host_, {total_draws, 9}, Device::CUDA);
        if (rigid_coupled_) {
            lens_to_owner_ = Tensor::from_vector(lens_to_owner_host_, {total_draws, 9}, Device::CUDA);
            draw_offset_ = Tensor::from_vector(draw_offset_host_, {total_draws, 3}, Device::CUDA);
            auto slot_cpu = Tensor::empty({total_draws}, Device::CPU, lfs::core::DataType::UInt8);
            if (!draw_lens_slot_host_.empty()) {
                auto* dst = slot_cpu.ptr<uint8_t>();
                for (size_t k = 0; k < draw_lens_slot_host_.size(); ++k) {
                    // CUDA kernel applies shared_rho/shared_trans on slot == 1 and freezes on slot == 2;
                    // rigid-shared-only (host slot 3) runs on GPU slot 1 with lr_sec_trans == 0.
                    dst[k] = (draw_lens_slot_host_[k] == 3u) ? 1u : draw_lens_slot_host_[k];
                }
            }
            draw_lens_slot_ = slot_cpu.to(Device::CUDA);
            shared_rho_ = Tensor::from_vector(
                {initial_shared_rho[0], initial_shared_rho[1], initial_shared_rho[2]}, {3}, Device::CUDA);
            shared_m_ = Tensor::zeros({3}, Device::CUDA);
            shared_v_ = Tensor::zeros({3}, Device::CUDA);
            shared_step_ = Tensor::zeros({1}, Device::CUDA);
            shared_trans_ = Tensor::from_vector(
                {initial_shared_trans[0], initial_shared_trans[1], initial_shared_trans[2]}, {3}, Device::CUDA);
            shared_trans_m_ = Tensor::zeros({3}, Device::CUDA);
            shared_trans_v_ = Tensor::zeros({3}, Device::CUDA);
            shared_trans_step_ = Tensor::zeros({1}, Device::CUDA);
            sec_trans_ = Tensor::zeros({rows, 3}, Device::CUDA);
            sec_trans_m_ = Tensor::zeros({rows, 3}, Device::CUDA);
            sec_trans_v_ = Tensor::zeros({rows, 3}, Device::CUDA);
            sec_trans_step_ = Tensor::zeros({rows}, Device::CUDA);
        }
        offsets_ = Tensor::zeros({rows, 6}, Device::CUDA);
        all_rows_rigid_shared_ =
            rigid_coupled_ && !members_.empty() &&
            std::ranges::all_of(members_, [](const auto& row_members) {
                return row_members.size() >= 2 && row_members[1].lens_slot == 3u;
            });
        if (rigid_coupled_) {
            std::vector<std::string> pair_keys;
            pair_keys.reserve(members_.size());
            initial_member_geometry_.reserve(members_.size());
            for (size_t r = 0; r < members_.size(); ++r) {
                if (members_[r].size() >= 2 &&
                    (members_[r][1].lens_slot == 1u || members_[r][1].lens_slot == 3u)) {
                    initial_member_geometry_.emplace_back(
                        r, std::pair{members_[r][1].lens_to_owner, members_[r][1].offset_in_owner});
                    pair_keys.push_back(members_[r][0].photograph->image_name() + "\x1f" +
                                        members_[r][1].photograph->image_name());
                }
            }
            std::sort(pair_keys.begin(), pair_keys.end());
            uint64_t h = 14695981039346656037ull;
            for (const auto& k : pair_keys) {
                for (unsigned char c : k) {
                    h ^= static_cast<uint64_t>(c);
                    h *= 1099511628211ull;
                }
                h ^= 0xffull;
                h *= 1099511628211ull;
            }
            pair_fingerprint_ = h;
            initial_lens_to_owner_host_ = lens_to_owner_host_;
            initial_draw_offset_host_ = draw_offset_host_;
        }
        adam_m_ = Tensor::zeros({rows, 6}, Device::CUDA);
        adam_v_ = Tensor::zeros({rows, 6}, Device::CUDA);
        steps_ = Tensor::zeros({rows}, Device::CUDA);
        grad_w2c_ = Tensor::zeros({16}, Device::CUDA);
        grad_cam_position_ = Tensor::zeros({3}, Device::CUDA);
        refined_w2c_ = Tensor::zeros({max_draws, 16}, Device::CUDA);
        refined_cam_position_ = Tensor::zeros({max_draws, 3}, Device::CUDA);
        stream_ = core::getCurrentCUDAStream();
    }

    void CameraPoseOffsets::publish_row(const int row, cudaStream_t stream) {
        const auto& drawn = groups_[row].drawn;
        for (size_t i = 0; i < drawn.size(); ++i)
            drawn[i]->set_device_pose(refined_w2c_.ptr<float>() + 16 * i,
                                      refined_cam_position_.ptr<float>() + 3 * i, stream);
        last_synced_revision_[row] = shared_revision_;
        stream_ = stream;
    }

    void CameraPoseOffsets::sync_camera_pose(const core::Camera& camera, cudaStream_t stream) {
        stream = stream ? stream : core::getCurrentCUDAStream();
        if (stream != stream_)
            core::waitForCUDAStream(stream, stream_);
        if (!rigid_coupled_ || shared_revision_ == 0)
            return;
        const int row = draw_of_uid_.at(camera.uid()).row;
        if (last_synced_revision_[row] == shared_revision_ || members_[row].size() < 2 ||
            members_[row][1].lens_slot == 2u)
            return;
        kernels::launch_camera_pose_recompose(
            start_.ptr<float>(), offsets_.ptr<float>(), rotations_.ptr<float>(), lens_to_owner_.ptr<float>(),
            draw_offset_.ptr<float>(), draw_lens_slot_.ptr<uint8_t>(), shared_rho_.ptr<float>(),
            shared_trans_.ptr<float>(), sec_trans_.ptr<float>(), refined_w2c_.ptr<float>(),
            refined_cam_position_.ptr<float>(), row, first_draw_[row], static_cast<int>(groups_[row].drawn.size()), stream);
        publish_row(row, stream);
    }

    void CameraPoseOffsets::step(const core::Camera& camera, const float lr_rotation, const float lr_translation,
                                 cudaStream_t stream, const float lr_shared_rot, const float lr_shared_trans,
                                 const float lr_sec_trans) {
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
        const uint8_t slot = draw_lens_slot_host_[draw];
        const bool allow_shared = (slot == 1u || slot == 3u);
        const bool allow_sec_trans = (slot == 1u);
        adam.lr_shared_rot = allow_shared ? lr_shared_rot : 0.0f;
        adam.max_shared_rot = kMaxSharedRotRad;
        adam.lr_shared_trans = allow_shared ? lr_shared_trans : 0.0f;
        adam.max_shared_trans = (slot == 3u) ? kMaxRigidSharedTransMeters : kMaxSharedTransMeters;
        adam.lr_sec_trans = allow_sec_trans ? lr_sec_trans : 0.0f;
        adam.max_sec_trans = kMaxSecTransMeters;
        adam.sec_trans_spring = kSecTransSpring;
        if (slot == 3u) {
            const float rate = std::max(adam.lr_shared_rot / kRigidSharedRotLr,
                                        adam.lr_shared_trans / kRigidSharedTransLr);
            adam.shared_spring = kRigidSharedSpring * std::clamp(rate, 0.f, 1.f);
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        if (stream != stream_)
            core::waitForCUDAStream(stream, stream_);
        kernels::launch_camera_pose_adam_step(
            start_.ptr<float>(), offsets_.ptr<float>(), adam_m_.ptr<float>(), adam_v_.ptr<float>(), steps_.ptr<float>(),
            rotations_.ptr<float>(), grad_w2c_.ptr<float>(), grad_cam_position_.ptr<float>(), refined_w2c_.ptr<float>(),
            refined_cam_position_.ptr<float>(), adam, stream,
            rigid_coupled_ ? lens_to_owner_.ptr<float>() : nullptr,
            rigid_coupled_ ? draw_offset_.ptr<float>() : nullptr,
            rigid_coupled_ ? draw_lens_slot_.ptr<uint8_t>() : nullptr,
            rigid_coupled_ ? shared_rho_.ptr<float>() : nullptr,
            rigid_coupled_ ? shared_m_.ptr<float>() : nullptr,
            rigid_coupled_ ? shared_v_.ptr<float>() : nullptr,
            rigid_coupled_ ? shared_step_.ptr<float>() : nullptr,
            rigid_coupled_ ? shared_trans_.ptr<float>() : nullptr,
            rigid_coupled_ ? shared_trans_m_.ptr<float>() : nullptr,
            rigid_coupled_ ? shared_trans_v_.ptr<float>() : nullptr,
            rigid_coupled_ ? shared_trans_step_.ptr<float>() : nullptr,
            rigid_coupled_ ? sec_trans_.ptr<float>() : nullptr,
            rigid_coupled_ ? sec_trans_m_.ptr<float>() : nullptr,
            rigid_coupled_ ? sec_trans_v_.ptr<float>() : nullptr,
            rigid_coupled_ ? sec_trans_step_.ptr<float>() : nullptr);
        // Conservatively invalidate on an eligible launch. A rejected nonfinite gradient
        // costs only a redundant refresh, without a device-to-host synchronization.
        if (adam.lr_shared_rot > 0.f || adam.lr_shared_trans > 0.f)
            ++shared_revision_;
        publish_row(row, stream);
    }

    CameraPoseOffsets::HostState CameraPoseOffsets::download() const {
        LFS_CUDA_TRY(cudaStreamSynchronize(stream_), stream_, "camera pose download");
        HostState state;
        state.offsets = offsets_.cpu().to_vector();
        state.steps = steps_.cpu().to_vector();
        state.offsets.resize(groups_.size() * 6);
        state.steps.resize(groups_.size());
        if (rigid_coupled_ && shared_rho_.is_valid()) {
            const auto rho_vec = shared_rho_.cpu().to_vector();
            if (rho_vec.size() >= 3)
                state.shared_rho = {rho_vec[0], rho_vec[1], rho_vec[2]};
            const auto step_vec = shared_step_.cpu().to_vector();
            if (!step_vec.empty())
                state.shared_step = step_vec[0];
            if (shared_trans_.is_valid()) {
                const auto trans_vec = shared_trans_.cpu().to_vector();
                if (trans_vec.size() >= 3)
                    state.shared_trans = {trans_vec[0], trans_vec[1], trans_vec[2]};
            }
            if (sec_trans_.is_valid()) {
                state.sec_trans = sec_trans_.cpu().to_vector();
                state.sec_trans.resize(groups_.size() * 3, 0.0f);
            }
        }
        return state;
    }

    std::array<float, 3> CameraPoseOffsets::shared_rho() const {
        if (!rigid_coupled_ || !shared_rho_.is_valid())
            return {0.0f, 0.0f, 0.0f};
        LFS_CUDA_TRY(cudaStreamSynchronize(stream_), stream_, "camera pose shared rho download");
        const auto rho_vec = shared_rho_.cpu().to_vector();
        if (rho_vec.size() < 3)
            return {0.0f, 0.0f, 0.0f};
        return {rho_vec[0], rho_vec[1], rho_vec[2]};
    }

    std::array<float, 3> CameraPoseOffsets::shared_trans() const {
        if (!rigid_coupled_ || !shared_trans_.is_valid())
            return {0.0f, 0.0f, 0.0f};
        LFS_CUDA_TRY(cudaStreamSynchronize(stream_), stream_, "camera pose shared trans download");
        const auto t_vec = shared_trans_.cpu().to_vector();
        if (t_vec.size() < 3)
            return {0.0f, 0.0f, 0.0f};
        return {t_vec[0], t_vec[1], t_vec[2]};
    }

    bool CameraPoseOffsets::is_rigid_shared_camera(const core::Camera& camera) const {
        if (!rigid_coupled_)
            return false;
        const auto it = draw_of_uid_.find(camera.uid());
        if (it == draw_of_uid_.end())
            return false;
        const auto& row_members = members_[static_cast<size_t>(it->second.row)];
        return row_members.size() >= 2 && row_members[1].lens_slot == 3u;
    }

    CameraPoseSharedCheckpointState CameraPoseOffsets::export_shared_checkpoint_state(const bool poses_committed) const {
        CameraPoseSharedCheckpointState state{};
        state.rig_extrinsics_mode = static_cast<uint8_t>(rig_extrinsics_mode_);
        state.poses_committed = poses_committed ? 1u : 0u;
        state.coupled_rig_count = static_cast<uint32_t>(coupled_rig_count_);
        state.pair_fingerprint = pair_fingerprint_;
        if (!rigid_coupled_)
            return state;

        std::vector<size_t> active_rows;
        active_rows.reserve(members_.size());
        for (size_t r = 0; r < members_.size(); ++r) {
            if (members_[r].size() >= 2 && (members_[r][1].lens_slot == 1u || members_[r][1].lens_slot == 3u))
                active_rows.push_back(r);
        }
        if (!active_rows.empty()) {
            std::array<double, 3> med_o{};
            for (int axis = 0; axis < 3; ++axis) {
                std::vector<double> vals;
                vals.reserve(active_rows.size());
                for (size_t r : active_rows)
                    vals.push_back(static_cast<double>(members_[r][1].offset_in_owner[axis]));
                std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
                med_o[axis] = vals[vals.size() / 2];
            }
            size_t ref_row = active_rows.front();
            double best_d2 = 1e30;
            for (size_t r : active_rows) {
                const double dx = members_[r][1].offset_in_owner[0] - med_o[0];
                const double dy = members_[r][1].offset_in_owner[1] - med_o[1];
                const double dz = members_[r][1].offset_in_owner[2] - med_o[2];
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    ref_row = r;
                }
            }
            state.ref_R_21 = members_[ref_row][1].lens_to_owner;
            state.ref_o_2 = {static_cast<float>(med_o[0]), static_cast<float>(med_o[1]), static_cast<float>(med_o[2])};
        }

        LFS_CUDA_TRY(cudaStreamSynchronize(stream_), stream_, "camera pose shared checkpoint download");
        auto copy3 = [](const Tensor& t, std::array<float, 3>& dst) {
            if (!t.is_valid())
                return;
            const auto v = t.cpu().to_vector();
            if (v.size() >= 3)
                dst = {v[0], v[1], v[2]};
        };
        auto copy1 = [](const Tensor& t, float& dst) {
            if (!t.is_valid())
                return;
            const auto v = t.cpu().to_vector();
            if (!v.empty())
                dst = v[0];
        };
        copy3(shared_rho_, state.shared_rho);
        copy3(shared_m_, state.shared_m);
        copy3(shared_v_, state.shared_v);
        copy1(shared_step_, state.shared_step);
        copy3(shared_trans_, state.shared_trans);
        copy3(shared_trans_m_, state.shared_trans_m);
        copy3(shared_trans_v_, state.shared_trans_v);
        copy1(shared_trans_step_, state.shared_trans_step);
        return state;
    }

    std::optional<CameraPoseOffsets::PreparedSharedRestore> CameraPoseOffsets::prepare_shared_checkpoint_restore(
        const CameraPoseSharedCheckpointState& state,
        const bool scene_poses_from_checkpoint) const {
        if (!rigid_coupled_ || state.version != CameraPoseSharedCheckpointState::kVersion ||
            state.coupled_rig_count != static_cast<uint32_t>(coupled_rig_count_) ||
            state.pair_fingerprint != pair_fingerprint_ ||
            state.rig_extrinsics_mode != static_cast<uint8_t>(rig_extrinsics_mode_) ||
            state.rig_extrinsics_mode == static_cast<uint8_t>(RigExtrinsicsMode::Locked)) {
            LOG_WARN("Shared rig checkpoint metadata mismatch (mode={} vs {}, rigs={} vs {}, fingerprint={:#x} vs {:#x}); "
                     "ignoring LFRG block",
                     state.rig_extrinsics_mode, static_cast<uint8_t>(rig_extrinsics_mode_),
                     state.coupled_rig_count, coupled_rig_count_,
                     state.pair_fingerprint, pair_fingerprint_);
            return std::nullopt;
        }
        auto all_finite = [](const auto& arr) {
            return std::ranges::all_of(arr, [](float x) { return std::isfinite(x); });
        };
        if (!all_finite(state.ref_R_21) || !all_finite(state.ref_o_2) ||
            !all_finite(state.shared_rho) || !all_finite(state.shared_m) || !all_finite(state.shared_v) ||
            !all_finite(state.shared_trans) || !all_finite(state.shared_trans_m) || !all_finite(state.shared_trans_v) ||
            !std::isfinite(state.shared_step) || !std::isfinite(state.shared_trans_step) ||
            state.shared_step < 0.0f || state.shared_trans_step < 0.0f ||
            state.shared_v[0] < 0.0f || state.shared_v[1] < 0.0f || state.shared_v[2] < 0.0f ||
            state.shared_trans_v[0] < 0.0f || state.shared_trans_v[1] < 0.0f || state.shared_trans_v[2] < 0.0f) {
            return std::nullopt;
        }
        if (initial_member_geometry_.empty())
            return std::nullopt;

        // Always verify against the initial (as-loaded) relative rig geometry so repeated loads
        // onto a reused Trainer remain deterministic and order-independent.
        std::array<double, 3> med_o{};
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<double> vals;
            vals.reserve(initial_member_geometry_.size());
            for (const auto& [r, geom] : initial_member_geometry_)
                vals.push_back(static_cast<double>(geom.second[axis]));
            std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
            med_o[axis] = vals[vals.size() / 2];
        }
        size_t ref_idx = 0;
        double best_d2 = 1e30;
        for (size_t k = 0; k < initial_member_geometry_.size(); ++k) {
            const auto& o = initial_member_geometry_[k].second.second;
            const double dx = o[0] - med_o[0];
            const double dy = o[1] - med_o[1];
            const double dz = o[2] - med_o[2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) {
                best_d2 = d2;
                ref_idx = k;
            }
        }
        const std::array<float, 9> loaded_R = initial_member_geometry_[ref_idx].second.first;
        const std::array<float, 3> loaded_o = {
            static_cast<float>(med_o[0]), static_cast<float>(med_o[1]), static_cast<float>(med_o[2])};

        const double rho_d[3] = {state.shared_rho[0], state.shared_rho[1], state.shared_rho[2]};
        double S[9];
        camera_pose::exp_so3(rho_d, S); // S = exp(+[rho]x)
        std::array<float, 9> R_committed{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R_committed[r * 3 + c] = static_cast<float>(
                    static_cast<double>(state.ref_R_21[r * 3 + 0]) * S[0 * 3 + c] +
                    static_cast<double>(state.ref_R_21[r * 3 + 1]) * S[1 * 3 + c] +
                    static_cast<double>(state.ref_R_21[r * 3 + 2]) * S[2 * 3 + c]);
            }
        }
        const float o_committed_diff[3] = {
            loaded_o[0] - (state.ref_o_2[0] + state.shared_trans[0]),
            loaded_o[1] - (state.ref_o_2[1] + state.shared_trans[1]),
            loaded_o[2] - (state.ref_o_2[2] + state.shared_trans[2]),
        };
        const float o_orig_diff[3] = {
            loaded_o[0] - state.ref_o_2[0],
            loaded_o[1] - state.ref_o_2[1],
            loaded_o[2] - state.ref_o_2[2],
        };
        const double rot_err_committed = rotation_diff_deg(loaded_R, R_committed);
        const double pos_err_committed = norm3(o_committed_diff);
        const double rot_err_orig = rotation_diff_deg(loaded_R, state.ref_R_21);
        const double pos_err_orig = norm3(o_orig_diff);

        // Use explicit camera-pose provenance rather than heuristic tolerance disambiguation:
        // project-checkpoint loads supply already-committed camera poses; standalone checkpoint loads
        // against original dataset poses do not.
        const bool already_baked = scene_poses_from_checkpoint && (state.poses_committed != 0u);
        const double expected_rot_err = already_baked ? rot_err_committed : rot_err_orig;
        const double expected_pos_err = already_baked ? pos_err_committed : pos_err_orig;
        if (expected_rot_err > kMaxRigRotDeviationDeg || expected_pos_err > kMaxRigOffsetDeviationMeters) {
            LOG_WARN("Shared rig checkpoint geometry mismatch (baked={}, err={:.3f} deg / {:.2f} mm); ignoring LFRG block",
                     already_baked ? "yes" : "no", expected_rot_err, expected_pos_err * 1000.0);
            return std::nullopt;
        }

        PreparedSharedRestore prepared;
        prepared.member_geometry = initial_member_geometry_;
        prepared.lens_to_owner_host = initial_lens_to_owner_host_;
        prepared.draw_offset_host = initial_draw_offset_host_;
        prepared.replace_geometry = true;
        prepared.already_baked = already_baked;
        prepared.summary = state;
        prepared.log_restore = true;

        if (already_baked) {
            for (auto& [r, geom] : prepared.member_geometry) {
                auto& R_cur = geom.first;
                auto& o_cur = geom.second;
                double R_orig[9];
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        R_orig[i * 3 + j] =
                            static_cast<double>(R_cur[i * 3 + 0]) * S[j * 3 + 0] +
                            static_cast<double>(R_cur[i * 3 + 1]) * S[j * 3 + 1] +
                            static_cast<double>(R_cur[i * 3 + 2]) * S[j * 3 + 2];
                    }
                }
                double r0[3] = {R_orig[0], R_orig[1], R_orig[2]};
                const double n0 = std::sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
                if (n0 > 1e-8) {
                    for (int j = 0; j < 3; ++j)
                        r0[j] /= n0;
                    const double d01 = R_orig[3] * r0[0] + R_orig[4] * r0[1] + R_orig[5] * r0[2];
                    double r1[3] = {R_orig[3] - d01 * r0[0], R_orig[4] - d01 * r0[1], R_orig[5] - d01 * r0[2]};
                    const double n1 = std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
                    if (n1 > 1e-8) {
                        for (int j = 0; j < 3; ++j)
                            r1[j] /= n1;
                        const double r2[3] = {
                            r0[1] * r1[2] - r0[2] * r1[1],
                            r0[2] * r1[0] - r0[0] * r1[2],
                            r0[0] * r1[1] - r0[1] * r1[0],
                        };
                        for (int j = 0; j < 3; ++j) {
                            R_cur[j] = static_cast<float>(r0[j]);
                            R_cur[3 + j] = static_cast<float>(r1[j]);
                            R_cur[6 + j] = static_cast<float>(r2[j]);
                        }
                    }
                }
                for (int axis = 0; axis < 3; ++axis)
                    o_cur[axis] -= state.shared_trans[axis];

                const int base_draw = first_draw_[r];
                const size_t draw_count = groups_[r].drawn.size();
                for (size_t i = 0; i < draw_count; ++i) {
                    const int d = base_draw + static_cast<int>(i);
                    if (draw_member_idx_[static_cast<size_t>(d)] != 1)
                        continue;
                    std::copy_n(R_cur.begin(), 9, prepared.lens_to_owner_host.begin() + 9 * d);
                    std::copy_n(o_cur.begin(), 3, prepared.draw_offset_host.begin() + 3 * d);
                }
            }
            prepared.reset_revision = true;
        } else if (state.shared_rho != std::array<float, 3>{0.0f, 0.0f, 0.0f} ||
                   state.shared_trans != std::array<float, 3>{0.0f, 0.0f, 0.0f}) {
            prepared.bump_revision = true;
        }

        const size_t total_draws = rotations_host_.size() / 9;
        prepared.lens_to_owner = Tensor::from_vector(prepared.lens_to_owner_host, {total_draws, 9}, Device::CUDA);
        prepared.draw_offset = Tensor::from_vector(prepared.draw_offset_host, {total_draws, 3}, Device::CUDA);
        prepared.shared_rho = Tensor::from_vector(
            {state.shared_rho[0], state.shared_rho[1], state.shared_rho[2]}, {3}, Device::CUDA);
        prepared.shared_m = Tensor::from_vector(
            {state.shared_m[0], state.shared_m[1], state.shared_m[2]}, {3}, Device::CUDA);
        prepared.shared_v = Tensor::from_vector(
            {state.shared_v[0], state.shared_v[1], state.shared_v[2]}, {3}, Device::CUDA);
        prepared.shared_step = Tensor::from_vector({state.shared_step}, {1}, Device::CUDA);
        prepared.shared_trans = Tensor::from_vector(
            {state.shared_trans[0], state.shared_trans[1], state.shared_trans[2]}, {3}, Device::CUDA);
        prepared.shared_trans_m = Tensor::from_vector(
            {state.shared_trans_m[0], state.shared_trans_m[1], state.shared_trans_m[2]}, {3}, Device::CUDA);
        prepared.shared_trans_v = Tensor::from_vector(
            {state.shared_trans_v[0], state.shared_trans_v[1], state.shared_trans_v[2]}, {3}, Device::CUDA);
        prepared.shared_trans_step = Tensor::from_vector({state.shared_trans_step}, {1}, Device::CUDA);
        return prepared;
    }

    CameraPoseOffsets::PreparedSharedRestore CameraPoseOffsets::prepare_default_shared_restore() const {
        PreparedSharedRestore prepared;
        if (!rigid_coupled_)
            return prepared;
        prepared.member_geometry = initial_member_geometry_;
        prepared.lens_to_owner_host = initial_lens_to_owner_host_;
        prepared.draw_offset_host = initial_draw_offset_host_;
        prepared.replace_geometry = true;
        prepared.reset_revision = false;
        prepared.bump_revision = true;
        const size_t total_draws = rotations_host_.size() / 9;
        prepared.lens_to_owner = Tensor::from_vector(prepared.lens_to_owner_host, {total_draws, 9}, Device::CUDA);
        prepared.draw_offset = Tensor::from_vector(prepared.draw_offset_host, {total_draws, 3}, Device::CUDA);
        prepared.shared_rho = Tensor::zeros({3}, Device::CUDA);
        prepared.shared_m = Tensor::zeros({3}, Device::CUDA);
        prepared.shared_v = Tensor::zeros({3}, Device::CUDA);
        prepared.shared_step = Tensor::zeros({1}, Device::CUDA);
        prepared.shared_trans = Tensor::zeros({3}, Device::CUDA);
        prepared.shared_trans_m = Tensor::zeros({3}, Device::CUDA);
        prepared.shared_trans_v = Tensor::zeros({3}, Device::CUDA);
        prepared.shared_trans_step = Tensor::zeros({1}, Device::CUDA);
        return prepared;
    }

    void CameraPoseOffsets::adopt_shared_checkpoint_state(PreparedSharedRestore&& prepared) noexcept {
        if (!rigid_coupled_ || !prepared.replace_geometry)
            return;
        for (const auto& [r, geom] : prepared.member_geometry) {
            if (r < members_.size() && members_[r].size() >= 2) {
                members_[r][1].lens_to_owner = geom.first;
                members_[r][1].offset_in_owner = geom.second;
            }
        }
        lens_to_owner_host_.swap(prepared.lens_to_owner_host);
        draw_offset_host_.swap(prepared.draw_offset_host);
        std::swap(lens_to_owner_, prepared.lens_to_owner);
        std::swap(draw_offset_, prepared.draw_offset);
        std::swap(shared_rho_, prepared.shared_rho);
        std::swap(shared_m_, prepared.shared_m);
        std::swap(shared_v_, prepared.shared_v);
        std::swap(shared_step_, prepared.shared_step);
        std::swap(shared_trans_, prepared.shared_trans);
        std::swap(shared_trans_m_, prepared.shared_trans_m);
        std::swap(shared_trans_v_, prepared.shared_trans_v);
        std::swap(shared_trans_step_, prepared.shared_trans_step);
        if (prepared.reset_revision) {
            // If cameras were never modified by a prior shared revision, loaded baked poses already match;
            // on a reused trainer with a prior revision, bump so every row recomposes cleanly.
            if (shared_revision_ > 0) {
                ++shared_revision_;
            } else {
                std::fill(last_synced_revision_.begin(), last_synced_revision_.end(), 0);
            }
        } else {
            // Non-baked standalone restores (including zero-correction and default resets) must always
            // invalidate published camera poses so sync_camera_pose() and commit() recompose every row.
            ++shared_revision_;
        }
    }

    bool CameraPoseOffsets::restore_shared_checkpoint_state(const CameraPoseSharedCheckpointState& state,
                                                            const bool scene_poses_from_checkpoint) {
        auto prepared = prepare_shared_checkpoint_restore(state, scene_poses_from_checkpoint);
        if (!prepared)
            return false;
        const bool already_baked = prepared->already_baked;
        adopt_shared_checkpoint_state(std::move(*prepared));
        LOG_INFO("Restored shared rig extrinsics (baked={}, rot=[{:+.4f}, {:+.4f}, {:+.4f}] deg, "
                 "trans=[{:+.2f}, {:+.2f}, {:+.2f}] mm, step={:.0f})",
                 already_baked ? "yes" : "no",
                 state.shared_rho[0] * kRadToDeg, state.shared_rho[1] * kRadToDeg, state.shared_rho[2] * kRadToDeg,
                 state.shared_trans[0] * 1000.0f, state.shared_trans[1] * 1000.0f, state.shared_trans[2] * 1000.0f,
                 state.shared_step);
        return true;
    }

    void CameraPoseOffsets::set_row_pose(const size_t row, const float* owner_pose, const float* owner_center,
                                         const float* shared_rho, const float* shared_trans, const float* sec_trans) {
        constexpr std::array<float, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
        const auto& row_members = members_[row];
        const auto& drawn = groups_[row].drawn;

        for (const auto& member : row_members) {
            if (!rigid_coupled_) {
                set_camera_pose(*member.photograph, owner_pose, stream_, owner_center);
            } else {
                const bool uses_shared = (member.lens_slot == 1u || member.lens_slot == 3u);
                const bool uses_sec = (member.lens_slot == 1u);
                float off_eff[3] = {member.offset_in_owner[0], member.offset_in_owner[1], member.offset_in_owner[2]};
                if (uses_shared && shared_trans != nullptr) {
                    off_eff[0] += shared_trans[0];
                    off_eff[1] += shared_trans[1];
                    off_eff[2] += shared_trans[2];
                }
                if (uses_sec && sec_trans != nullptr) {
                    off_eff[0] += sec_trans[0];
                    off_eff[1] += sec_trans[1];
                    off_eff[2] += sec_trans[2];
                }
                float member_pose[16], member_center[3];
                camera_pose::compose_rigid_draw(
                    owner_pose, owner_center, identity.data(), member.lens_to_owner.data(),
                    off_eff, shared_rho, uses_shared, member_pose, member_center);
                set_camera_pose(*member.photograph, member_pose, stream_, member_center);
            }
        }

        for (size_t i = 0; i < drawn.size(); ++i) {
            const int d = first_draw_[row] + static_cast<int>(i);
            const auto& member = row_members[static_cast<size_t>(draw_member_idx_[d])];
            if (drawn[i] == member.photograph)
                continue;
            if (!rigid_coupled_) {
                float view_pose[16];
                camera_pose::rotate_rows<true>(rotations_host_.data() + 9 * d, owner_pose, view_pose);
                set_camera_pose(*drawn[i], view_pose, stream_, owner_center);
            } else {
                const uint8_t d_slot = draw_lens_slot_host_[d];
                const bool uses_shared = (d_slot == 1u || d_slot == 3u);
                const bool uses_sec = (d_slot == 1u);
                float off_eff[3] = {draw_offset_host_[3 * d + 0], draw_offset_host_[3 * d + 1],
                                    draw_offset_host_[3 * d + 2]};
                if (uses_shared && shared_trans != nullptr) {
                    off_eff[0] += shared_trans[0];
                    off_eff[1] += shared_trans[1];
                    off_eff[2] += shared_trans[2];
                }
                if (uses_sec && sec_trans != nullptr) {
                    off_eff[0] += sec_trans[0];
                    off_eff[1] += sec_trans[1];
                    off_eff[2] += sec_trans[2];
                }
                float view_pose[16], view_center[3];
                camera_pose::compose_rigid_draw(
                    owner_pose, owner_center, rotations_host_.data() + 9 * d,
                    lens_to_owner_host_.data() + 9 * d, off_eff,
                    shared_rho, uses_shared, view_pose, view_center);
                set_camera_pose(*drawn[i], view_pose, stream_, view_center);
            }
        }
    }

    void CameraPoseOffsets::restore_row_pose(const size_t row) {
        const auto& row_members = members_[row];
        const auto& drawn = groups_[row].drawn;
        for (const auto& member : row_members) {
            set_camera_pose(*member.photograph, member.start_pose.data(), stream_, member.start_center.data());
        }
        for (size_t i = 0; i < drawn.size(); ++i) {
            const int d = first_draw_[row] + static_cast<int>(i);
            const auto& member = row_members[static_cast<size_t>(draw_member_idx_[d])];
            if (drawn[i] == member.photograph)
                continue;
            float view_pose[16];
            camera_pose::rotate_rows<true>(rotations_host_.data() + 9 * d, member.start_pose.data(), view_pose);
            set_camera_pose(*drawn[i], view_pose, stream_, member.start_center.data());
        }
    }

    void CameraPoseOffsets::commit() {
        commit(download());
        std::ranges::fill(last_synced_revision_, shared_revision_);
    }

    void CameraPoseOffsets::commit(const HostState& state) {
        // An arbitrary host snapshot need not match the live device optimizer.
        std::ranges::fill(last_synced_revision_, 0);
        const bool has_shared =
            rigid_coupled_ && (shared_revision_ > 0 ||
                               state.shared_rho[0] != 0.0f || state.shared_rho[1] != 0.0f ||
                               state.shared_rho[2] != 0.0f || state.shared_trans[0] != 0.0f ||
                               state.shared_trans[1] != 0.0f || state.shared_trans[2] != 0.0f ||
                               state.shared_step > 0.0f);
        for (size_t row = 0; row < groups_.size(); ++row) {
            const float* off = state.offsets.data() + 6 * row;
            if (state.steps[row] == 0.0f && (!has_shared || members_[row].size() < 2))
                continue;
            float w2c[16], centre[3];
            camera_pose::compose(start_pose(static_cast<int>(row)), off, w2c, centre);
            const float* sec_ptr = (rigid_coupled_ && state.sec_trans.size() >= (row + 1) * 3)
                                       ? (state.sec_trans.data() + row * 3)
                                       : nullptr;
            set_row_pose(row, w2c, centre,
                         rigid_coupled_ ? state.shared_rho.data() : nullptr,
                         rigid_coupled_ ? state.shared_trans.data() : nullptr,
                         sec_ptr);
        }
    }

    void CameraPoseOffsets::restore_start_poses() {
        std::ranges::fill(last_synced_revision_, 0);
        LFS_CUDA_TRY(cudaStreamSynchronize(stream_), stream_, "camera pose restore");
        for (size_t row = 0; row < groups_.size(); ++row)
            restore_row_pose(row);
    }

    lfs::Result<std::unique_ptr<CameraPoseRefinement>> CameraPoseRefinement::create(
        std::vector<core::CameraViewGroup> groups, const int iterations, const bool couple_rigs,
        const RigExtrinsicsMode rig_extrinsics_mode) {
        if (groups.empty())
            return pose_error(lfs::ErrorCode::FailedPrecondition, "--pose-opt: there are no training cameras",
                              LFS_SOURCE_SITE_CURRENT());
        for (const auto& group : groups) {
            for (const auto& camera : group.drawn) {
                if (const auto lens = resolve_fastgs_lens(*camera); !lens)
                    return lens.error();
            }
        }
        return std::make_unique<CameraPoseRefinement>(std::move(groups), iterations, couple_rigs, rig_extrinsics_mode);
    }

    CameraPoseRefinement::CameraPoseRefinement(std::vector<core::CameraViewGroup> groups,
                                               const int iterations,
                                               const bool couple_rigs,
                                               const RigExtrinsicsMode rig_extrinsics_mode)
        : offsets_(std::move(groups), couple_rigs, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, rig_extrinsics_mode),
          iterations_(iterations),
          start_(offsets_.is_rig_coupled() ? iterations / 15 : iterations / 10),
          hold_(iterations / 2),
          halvings_(kDefaultHalvings),
          couple_rigs_(couple_rigs) {
        if (offsets_.is_rig_coupled()) {
            const char* mode_name = "auto";
            switch (offsets_.rig_extrinsics_mode()) {
            case RigExtrinsicsMode::Elastic:
                mode_name = "elastic";
                break;
            case RigExtrinsicsMode::RigidSharedOnly:
                mode_name = "rigid-shared";
                break;
            case RigExtrinsicsMode::Locked:
                mode_name = "locked";
                break;
            case RigExtrinsicsMode::Auto:
            default:
                mode_name = "auto";
                break;
            }
            LOG_INFO("Pose refinement (rigid dual-lens, mode={}): {} photographs -> {} pose groups ({} coupled dual-lens rigs), "
                     "from iteration {}, full rate until {}, 1/{:.0f} of it at {}",
                     mode_name, offsets_.photograph_count(), offsets_.groups().size(), offsets_.coupled_rig_count(),
                     start_, hold_, std::exp2(halvings_), iterations_);
        } else {
            LOG_INFO("Pose refinement: {} training cameras, from iteration {}, full rate until {}, 1/{:.0f} of it at {}",
                     offsets_.groups().size(), start_, hold_, std::exp2(halvings_), iterations_);
        }
    }

    float CameraPoseRefinement::rate(const int iteration) const {
        if (offsets_.all_rows_rigid_shared() &&
            iterations_ >= 100 && iteration > (iterations_ * 3) / 4) {
            return 0.0f;
        }
        return pose_rate(iteration, start_, hold_, iterations_, halvings_);
    }

    float CameraPoseRefinement::rate_for_camera(const lfs::core::Camera& camera, const int iteration) const {
        if (offsets_.is_rigid_shared_camera(camera) &&
            iterations_ >= 100 && iteration > (iterations_ * 3) / 4) {
            return 0.0f;
        }
        return pose_rate(iteration, start_, hold_, iterations_, halvings_);
    }

    void CameraPoseRefinement::bind_gradients(FastGSFusedExtraGradients& extra, const int iteration) {
        if (rate(iteration) <= 0.0f)
            return;
        extra.grad_w2c = offsets_.grad_w2c();
        extra.grad_cam_position = offsets_.grad_cam_position();
    }

    void CameraPoseRefinement::step(const lfs::core::Camera& camera, const int iteration, cudaStream_t stream) {
        const float r = rate_for_camera(camera, iteration);
        if (r <= 0.0f)
            return;
        const bool coupled = offsets_.is_rig_coupled();
        const bool rigid_shared_row = offsets_.is_rigid_shared_camera(camera);
        float lr_shared_rot = coupled ? (kSharedRotLr * r) : 0.0f;
        float lr_shared_trans = coupled ? (kSharedTransLr * r) : 0.0f;
        float lr_sec_trans = coupled ? (kTranslationLr * kSecTransLrScale * r) : 0.0f;
        if (rigid_shared_row) {
            // Converge the 6 global physical rig parameters early and freeze them before mid-run
            // so the second half of training optimizes geometry against a stationary rig.
            const int shared_hold = std::max(start_, (iterations_ * 30) / 100);
            const int shared_freeze = std::max(shared_hold + 1, (iterations_ * 45) / 100);
            float shared_rate = 0.0f;
            if (iteration >= start_ && iteration < shared_freeze) {
                if (iteration <= shared_hold) {
                    shared_rate = 1.0f;
                } else {
                    const double u = std::clamp(
                        static_cast<double>(shared_freeze - iteration) /
                            static_cast<double>(shared_freeze - shared_hold),
                        0.0, 1.0);
                    shared_rate = static_cast<float>(u * u * (3.0 - 2.0 * u));
                }
            }
            lr_shared_rot = kRigidSharedRotLr * shared_rate;
            lr_shared_trans = kRigidSharedTransLr * shared_rate;
            lr_sec_trans = 0.0f;
        }
        offsets_.step(camera, kRotationLr * r, kTranslationLr * r, stream, lr_shared_rot, lr_shared_trans,
                      lr_sec_trans);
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
        if (offsets_.is_rig_coupled()) {
            const double rho_deg = norm3(state.shared_rho.data()) * kRadToDeg;
            const double do_mm = norm3(state.shared_trans.data()) * 1000.0;
            std::vector<double> sec_mm;
            if (state.sec_trans.size() >= offsets_.groups().size() * 3) {
                for (size_t row = 0; row < offsets_.groups().size(); ++row) {
                    if (offsets_.row_members()[row].size() >= 2)
                        sec_mm.push_back(norm3(state.sec_trans.data() + 3 * row) * 1000.0);
                }
            }
            const auto sec_sp = spread(sec_mm);
            std::string out = std::format(
                "Pose refinement at {}: rate x{:.3g}, {} of {} pose groups updated ({} coupled rigs); "
                "move median {:.5f} / p90 {:.5f} / max {:.5f} units, turn median {:.4f} / p90 {:.4f} / max {:.4f} deg",
                iteration, rate(iteration), moves.size(), offsets_.groups().size(), offsets_.coupled_rig_count(),
                move.median, move.p90, move.max, turn.median, turn.p90, turn.max);
            std::string extras;
            if (state.shared_step > 0.0f || rho_deg > 1e-5) {
                extras += std::format(
                    "shared rot [{:+.4f}, {:+.4f}, {:+.4f}] deg ({:.4f} deg, {:.0f} steps)",
                    state.shared_rho[0] * kRadToDeg, state.shared_rho[1] * kRadToDeg, state.shared_rho[2] * kRadToDeg,
                    rho_deg, state.shared_step);
            }
            if (do_mm > 1e-3) {
                if (!extras.empty())
                    extras += ", ";
                extras += std::format(
                    "shared trans [{:+.2f}, {:+.2f}, {:+.2f}] mm ({:.2f} mm)",
                    state.shared_trans[0] * 1000.0, state.shared_trans[1] * 1000.0, state.shared_trans[2] * 1000.0,
                    do_mm);
            }
            if (!sec_mm.empty() && sec_sp.p90 > 1e-3) {
                if (!extras.empty())
                    extras += ", ";
                extras += std::format("sec slack med {:.2f} / p90 {:.2f} mm", sec_sp.median, sec_sp.p90);
            }
            if (!extras.empty()) {
                out += "; ";
                out += extras;
            }
            return out;
        }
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
        constexpr std::array<float, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
        const auto& all_members = offsets_.row_members();
        for (size_t row = 0; row < offsets_.groups().size(); ++row) {
            const float* off = state.offsets.data() + 6 * row;
            const float* start = offsets_.start_pose(static_cast<int>(row));
            if (!offsets_.is_rig_coupled()) {
                const auto move = to_world(start, off + 3);
                const auto turn = to_world(start, off);
                out << std::format("{}\t{:.0f}\t{:.7f}\t{:.6f}\t{:.7f}\t{:.7f}\t{:.7f}\t{:.6f}\t{:.6f}\t{:.6f}\n",
                                   offsets_.groups()[row].photograph->image_name(), state.steps[row], norm3(off + 3),
                                   norm3(off) * kRadToDeg, move[0], move[1], move[2], turn[0] * kRadToDeg,
                                   turn[1] * kRadToDeg, turn[2] * kRadToDeg);
                continue;
            }
            float owner_pose[16], owner_center[3];
            camera_pose::compose(start, off, owner_pose, owner_center);
            for (const auto& member : all_members[row]) {
                const bool uses_shared = (member.lens_slot == 1u || member.lens_slot == 3u);
                const bool uses_sec = (member.lens_slot == 1u);
                float off_eff[3] = {member.offset_in_owner[0], member.offset_in_owner[1], member.offset_in_owner[2]};
                if (uses_shared) {
                    off_eff[0] += state.shared_trans[0];
                    off_eff[1] += state.shared_trans[1];
                    off_eff[2] += state.shared_trans[2];
                    if (uses_sec && state.sec_trans.size() >= (row + 1) * 3) {
                        off_eff[0] += state.sec_trans[row * 3 + 0];
                        off_eff[1] += state.sec_trans[row * 3 + 1];
                        off_eff[2] += state.sec_trans[row * 3 + 2];
                    }
                }
                float member_pose[16], member_center[3];
                camera_pose::compose_rigid_draw(
                    owner_pose, owner_center, identity.data(), member.lens_to_owner.data(),
                    off_eff, state.shared_rho.data(), uses_shared,
                    member_pose, member_center);
                const std::array<double, 3> move{
                    static_cast<double>(member_center[0]) - static_cast<double>(member.start_center[0]),
                    static_cast<double>(member_center[1]) - static_cast<double>(member.start_center[1]),
                    static_cast<double>(member_center[2]) - static_cast<double>(member.start_center[2]),
                };
                // World-axis rotation delta R_world = W_m^T W_m0 = exp(+[turn_world]x).
                double R_delta[9];
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        R_delta[i * 3 + j] =
                            static_cast<double>(member_pose[0 * 4 + i]) * static_cast<double>(member.start_pose[0 * 4 + j]) +
                            static_cast<double>(member_pose[1 * 4 + i]) * static_cast<double>(member.start_pose[1 * 4 + j]) +
                            static_cast<double>(member_pose[2 * 4 + i]) * static_cast<double>(member.start_pose[2 * 4 + j]);
                    }
                }
                const auto turn = so3_log(R_delta);
                const double move_norm = std::sqrt(move[0] * move[0] + move[1] * move[1] + move[2] * move[2]);
                const double turn_norm = std::sqrt(turn[0] * turn[0] + turn[1] * turn[1] + turn[2] * turn[2]);
                out << std::format("{}\t{:.0f}\t{:.7f}\t{:.6f}\t{:.7f}\t{:.7f}\t{:.7f}\t{:.6f}\t{:.6f}\t{:.6f}\n",
                                   member.photograph->image_name(), state.steps[row], move_norm,
                                   turn_norm * kRadToDeg, move[0], move[1], move[2], turn[0] * kRadToDeg,
                                   turn[1] * kRadToDeg, turn[2] * kRadToDeg);
            }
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
        : offsets_(std::move(groups), settings.couple_rigs, settings.shared_rho, settings.shared_trans,
                   settings.rig_extrinsics_mode) {
        fitted_.shared_rho = settings.shared_rho;
        fitted_.shared_trans = settings.shared_trans;
        fitted_.shared_step = 0.0f;
        for (const auto& members : offsets_.row_members()) {
            const auto row = refit(members, model, background, settings);
            fitted_.offsets.insert(fitted_.offsets.end(), row.offsets.begin(), row.offsets.end());
            fitted_.steps.insert(fitted_.steps.end(), row.steps.begin(), row.steps.end());
            if (row.sec_trans.size() >= 3) {
                fitted_.sec_trans.insert(fitted_.sec_trans.end(), row.sec_trans.begin(), row.sec_trans.begin() + 3);
            } else {
                fitted_.sec_trans.insert(fitted_.sec_trans.end(), {0.0f, 0.0f, 0.0f});
            }
        }
    }

    CameraPoseOffsets::HostState RefittedCameraPoses::refit(
        const std::vector<CameraPoseOffsets::MemberPhoto>& members,
        lfs::core::SplatData& model,
        lfs::core::Tensor& background,
        const Settings& settings) {
        // The steps move the device pose of the cameras they draw, so they draw private copies: the scene's cameras,
        // which the viewer reads, keep their poses until apply().
        std::vector<core::CameraViewGroup> copy_groups;
        copy_groups.reserve(members.size());
        std::vector<Tensor> targets, weights;
        for (const auto& member : members) {
            core::CameraViewGroup copies{.photograph = nullptr, .drawn = {}};
            for (const auto& camera : member.drawn) {
                auto copy = std::make_shared<lfs::core::Camera>(*camera, camera->world_view_transform().clone());
                if (!copy->image_size_loaded())
                    copy->load_image_size(settings.resize_factor, settings.max_width);
                auto [target, weight] = load_target(*camera, background, settings);
                if (weight.is_valid() && (weight.ndim() != 2 || weight.shape()[0] != target.shape()[1] ||
                                          weight.shape()[1] != target.shape()[2]))
                    throw std::runtime_error(std::format("the mask of '{}' does not match its image", camera->image_name()));
                const auto lens = resolve_fastgs_lens(*copy);
                if (!lens)
                    throw std::runtime_error(lfs::format_for_developer(lens.error()));
                if (lens->kind != core::ProjectionKind::Pinhole) {
                    auto valid = native_lens_validity(*copy, *lens, target.stream()).to(core::DataType::Float32);
                    weight = weight.is_valid() ? (weight * valid).contiguous() : std::move(valid);
                }
                targets.push_back(std::move(target));
                weights.push_back(std::move(weight));
                if (camera == member.photograph)
                    copies.photograph = copy;
                copies.drawn.push_back(std::move(copy));
            }
            if (!copies.photograph) {
                copies.photograph = std::make_shared<lfs::core::Camera>(
                    *member.photograph, member.photograph->world_view_transform().clone());
            }
            copy_groups.push_back(std::move(copies));
        }
        CameraPoseOffsets offsets(std::move(copy_groups), settings.couple_rigs && members.size() > 1,
                                  settings.shared_rho, settings.shared_trans, settings.rig_extrinsics_mode);
        const auto& drawn = offsets.groups().front().drawn;
        const int refit_steps = std::max(kRefitSteps, static_cast<int>(30 * drawn.size()));
        losses::PhotometricLoss loss;
        Tensor skybox_bg;
        for (int k = 0; k < refit_steps; ++k) {
            const auto draw = k % drawn.size();
            auto& camera = *drawn[draw];
            offsets.sync_camera_pose(camera, core::getCurrentCUDAStream());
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
            const float r = pose_rate(k, 0, refit_steps / 2, refit_steps - 1, kDefaultHalvings);
            offsets.step(camera, kRotationLr * r, kTranslationLr * r, backward_stream, /*lr_shared_rot=*/0.0f);
        }
        return offsets.download();
    }

    lfs::Status write_scene_cameras_colmap(const lfs::core::Scene& scene,
                                           const std::filesystem::path& dataset_path,
                                           const std::filesystem::path& output_sparse_path,
                                           const bool colmap_from_scene) {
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
                                                            points_transform, {.from_scene = colmap_from_scene});
        if (!written)
            return lfs::Status::failure(lfs::io::to_lfs_error(written.error(), LFS_SOURCE_SITE_CURRENT()));
        return {};
    }

} // namespace lfs::training
